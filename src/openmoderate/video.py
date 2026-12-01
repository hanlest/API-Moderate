"""Video moderation: sample frames, score them, and report timestamped violation segments.

Requires ``pip install "openmoderate[video]"`` (OpenCV).

Decoding untrusted video exercises a large native codebase (FFmpeg via OpenCV), so this
module enforces limits while decoding, not just from the file's metadata, which an
attacker controls: maximum duration, frame size and number of decoded frames.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from collections import deque
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from collections.abc import Callable
from typing import IO, TYPE_CHECKING, Any, Literal, Union

SampleStrategy = Literal["linear", "tree"]

import numpy as np
from PIL import Image

from openmoderate.explain_es import moderation_summary_es, segment_reason_es_from_match
from openmoderate.io import trim_borders
from openmoderate.matching import PromptMatch
from openmoderate.result import Label

if TYPE_CHECKING:
    from openmoderate.moderator import Moderator

VideoInput = Union[str, os.PathLike, bytes, bytearray, IO[bytes]]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv"}

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.split("#", 1)[0].strip().split()[0])


MAX_VIDEO_BYTES = _env_int("OPENMODERATE_MAX_VIDEO_BYTES", 500 * 1024 * 1024)
MAX_DIMENSION = 8192
# Upper bound on frames decoded (not just sampled), so a file claiming an absurd frame rate
# cannot make us decode forever.
MAX_DECODED_FRAMES = 500_000

# Muestreo de moderación (no confundir con fps nativo del contenedor).
SAMPLE_INTERVAL_MIN_S = 0.2  # hasta 5 muestras por segundo
SAMPLE_INTERVAL_MAX_S = 120.0  # como mucho 1 muestra cada 2 minutos
SAMPLE_FPS_MAX = 1.0 / SAMPLE_INTERVAL_MIN_S
SAMPLE_FPS_MIN = 1.0 / SAMPLE_INTERVAL_MAX_S


def normalize_sample_strategy(value: str | None) -> SampleStrategy:
    key = (value or "linear").strip().lower()
    if key in ("linear", "secuencial", "sequential"):
        return "linear"
    if key in ("tree", "arbol", "árbol"):
        return "tree"
    raise ValueError("sample_strategy must be 'linear' or 'tree'")


def resolve_sample_fps(
    *,
    fps: float | None = None,
    sample_interval: float | None = None,
) -> float:
    """FPS efectivo para ``iter_frames`` (muestras por segundo de vídeo).

  Si ``sample_interval`` está definido, gana sobre ``fps`` (p. ej. ``5`` → una
    muestra cada 5 s, equivalente a ``fps=0.2``).
    """
    if sample_interval is not None:
        if sample_interval < SAMPLE_INTERVAL_MIN_S or sample_interval > SAMPLE_INTERVAL_MAX_S:
            raise ValueError(
                f"sample_interval must be between {SAMPLE_INTERVAL_MIN_S:g} and "
                f"{SAMPLE_INTERVAL_MAX_S:g} seconds"
            )
        return 1.0 / sample_interval
    rate = 1.0 if fps is None else fps
    if rate <= 0 or rate > SAMPLE_FPS_MAX:
        raise ValueError(
            f"fps must be between {SAMPLE_FPS_MIN:g} and {SAMPLE_FPS_MAX:g} "
            f"(or use sample_interval up to {SAMPLE_INTERVAL_MAX_S:g}s)"
        )
    return rate


class VideoLoadError(ValueError):
    pass


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - only without the extra
        raise ImportError('Video support needs OpenCV: pip install "openmoderate[video]"') from exc
    return cv2


def is_video_path(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


@contextmanager
def _as_path(video: VideoInput) -> Iterator[str]:
    """OpenCV only reads from paths, so spill bytes and file objects to a temp file."""
    if isinstance(video, (str, os.PathLike)):
        yield str(video)
        return
    if isinstance(video, (bytes, bytearray)):
        data = bytes(video)
    elif hasattr(video, "read"):
        data = video.read(MAX_VIDEO_BYTES + 1)
    else:
        raise VideoLoadError(f"Unsupported video input type: {type(video).__name__}")
    if len(data) > MAX_VIDEO_BYTES:
        raise VideoLoadError(f"Video exceeds {MAX_VIDEO_BYTES} bytes")
    suffix = Path(getattr(video, "name", "") or "").suffix or ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix, prefix="openmoderate-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        yield tmp
    finally:
        os.unlink(tmp)


@dataclass
class VideoInfo:
    duration: float  # seconds actually decoded (or until the duration limit)
    native_fps: float | None
    width: int
    height: int
    truncated: bool = False  # stopped at max_duration


def _prefer_seek_sampling(
    native_fps: float | None, fps: float, max_duration: float | None, frame_count: float
) -> bool:
    if not native_fps or native_fps <= 0:
        return False
    file_duration = frame_count / native_fps if frame_count > 0 else None
    duration = max_duration
    if file_duration is not None:
        duration = min(duration, file_duration) if duration is not None else file_duration
    if duration is None or duration <= 0:
        return False
    samples = duration * fps
    decoded = duration * native_fps
    # Seek por timestamp solo en vídeos muy largos: en clips de 5–15 min es más lento que grab().
    return decoded > max(80_000.0, samples * 25.0)


def _yield_frame(
    cv2, cap, t: float, *, info: VideoInfo | None, frame_duration: float
) -> Image.Image | None:
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    if info is not None:
        info.duration = max(info.duration, t + frame_duration)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _iter_frames_seek(
    cap,
    cv2,
    *,
    fps: float,
    max_frames: int | None,
    max_duration: float | None,
    info: VideoInfo | None,
    native_fps: float | None,
    frame_count: float,
) -> Generator[tuple[float, Image.Image], None, None]:
    interval = 1.0 / fps
    frame_duration = 1.0 / native_fps if native_fps else 0.0
    file_duration = frame_count / native_fps if native_fps and frame_count > 0 else None
    if max_duration is not None and file_duration is not None:
        total = min(max_duration, file_duration)
        truncated = max_duration < file_duration
    elif max_duration is not None:
        total = max_duration
        truncated = True
    elif file_duration is not None:
        total = file_duration
        truncated = False
    else:
        total = interval
        truncated = False
    if info is not None and truncated:
        info.truncated = True

    next_t, emitted = 0.0, 0
    misses = 0
    while next_t <= total + 1e-6 and emitted < (max_frames or 10**9):
        cap.set(cv2.CAP_PROP_POS_MSEC, next_t * 1000.0)
        im = _yield_frame(cv2, cap, next_t, info=info, frame_duration=frame_duration)
        if im is not None:
            yield next_t, im
            emitted += 1
            misses = 0
        else:
            misses += 1
            if misses >= 3 and emitted > 0:
                break
        next_t += interval


def _sample_end_time(
    *,
    native_fps: float | None,
    frame_count: float,
    max_duration: float | None,
    info: VideoInfo | None,
) -> float:
    file_duration = frame_count / native_fps if native_fps and frame_count > 0 else None
    if max_duration is not None and file_duration is not None:
        end = min(max_duration, file_duration)
        if info is not None and max_duration < file_duration:
            info.truncated = True
    elif max_duration is not None:
        end = max_duration
        if info is not None:
            info.truncated = True
    elif file_duration is not None:
        end = file_duration
    else:
        end = max_duration if max_duration is not None else 0.0
    return max(0.0, float(end))


def linear_sample_times(end: float, interval: float) -> list[float]:
    if interval <= 0:
        raise ValueError("interval must be positive")
    times: list[float] = []
    t = 0.0
    while t <= end + 1e-6:
        times.append(round(t, 6))
        t += interval
    return times or [0.0]


def _tree_bfs_indices(n: int) -> list[int]:
    if n <= 0:
        return []
    order: list[int] = []
    seen: set[int] = set()
    queue: deque[tuple[int, int]] = deque([(0, n - 1)])
    while queue:
        lo, hi = queue.popleft()
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        if mid not in seen:
            seen.add(mid)
            order.append(mid)
        if lo < mid:
            queue.append((lo, mid - 1))
        if mid < hi:
            queue.append((mid + 1, hi))
    for i in range(n):
        if i not in seen:
            order.append(i)
    return order


def tree_sample_times(end: float, interval: float) -> list[float]:
    """Same grid as linear sampling, pero en orden de bisectriz (centro → mitades)."""
    grid = linear_sample_times(end, interval)
    if len(grid) <= 2:
        return grid
    order = _tree_bfs_indices(len(grid))
    return [grid[i] for i in order]


def _iter_frames_tree(
    cap,
    cv2,
    *,
    fps: float,
    max_frames: int | None,
    max_duration: float | None,
    info: VideoInfo | None,
    native_fps: float | None,
    frame_count: float,
) -> Generator[tuple[float, Image.Image], None, None]:
    interval = 1.0 / fps
    end = _sample_end_time(
        native_fps=native_fps,
        frame_count=frame_count,
        max_duration=max_duration,
        info=info,
    )
    if end <= 0:
        end = interval
    schedule = tree_sample_times(end, interval)
    if max_frames is not None:
        schedule = schedule[:max_frames]
    frame_duration = 1.0 / native_fps if native_fps else 0.0
    emitted = 0
    for t in schedule:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        im = _yield_frame(cv2, cap, t, info=info, frame_duration=frame_duration)
        if im is not None:
            yield t, im
            emitted += 1
    if emitted == 0:
        raise VideoLoadError("Video contains no decodable frames")


def _iter_frames_scan(
    cap,
    cv2,
    *,
    fps: float,
    max_frames: int | None,
    max_duration: float | None,
    info: VideoInfo | None,
    native_fps: float | None,
) -> Generator[tuple[float, Image.Image], None, None]:
    interval = 1.0 / fps
    frame_duration = 1.0 / native_fps if native_fps else 0.0
    next_t, decoded, emitted = 0.0, 0, 0
    while decoded < MAX_DECODED_FRAMES:
        if not cap.grab():
            break
        t = decoded / native_fps if native_fps else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        decoded += 1
        if max_duration is not None and t > max_duration:
            if info is not None:
                info.truncated = True
            break
        if info is not None:
            info.duration = t + frame_duration
        if t + 1e-6 < next_t:
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            continue
        yield t, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        emitted += 1
        while next_t <= t + 1e-6:
            next_t += interval
        if max_frames is not None and emitted >= max_frames:
            break
    if decoded == 0:
        raise VideoLoadError("Video contains no decodable frames")


def iter_frames(
    path: str,
    fps: float = 1.0,
    max_frames: int | None = None,
    max_duration: float | None = None,
    info: VideoInfo | None = None,
    *,
    sample_strategy: SampleStrategy = "linear",
) -> Generator[tuple[float, Image.Image], None, None]:
    """Yield ``(timestamp_seconds, RGB image)`` sampled at roughly ``fps`` frames per second.

    The first frame is always included. Fills ``info`` (if given) as decoding proceeds.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    cv2 = _cv2()
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise VideoLoadError("Could not open video (unsupported or corrupt file)")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width > MAX_DIMENSION or height > MAX_DIMENSION:
            raise VideoLoadError(f"Video frames are too large ({width}x{height})")
        native = cap.get(cv2.CAP_PROP_FPS) or 0.0
        native_fps = native if 0 < native <= 1000 else None
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if info is not None:
            info.native_fps, info.width, info.height = native_fps, width, height

        if sample_strategy == "tree":
            yield from _iter_frames_tree(
                cap,
                cv2,
                fps=fps,
                max_frames=max_frames,
                max_duration=max_duration,
                info=info,
                native_fps=native_fps,
                frame_count=frame_count,
            )
            return

        use_seek = _prefer_seek_sampling(native_fps, fps, max_duration, frame_count)
        if use_seek:
            yield from _iter_frames_seek(
                cap,
                cv2,
                fps=fps,
                max_frames=max_frames,
                max_duration=max_duration,
                info=info,
                native_fps=native_fps,
                frame_count=frame_count,
            )
        else:
            yield from _iter_frames_scan(
                cap,
                cv2,
                fps=fps,
                max_frames=max_frames,
                max_duration=max_duration,
                info=info,
                native_fps=native_fps,
            )
    finally:
        cap.release()


@dataclass(frozen=True)
class VideoSegment:
    """A stretch of video where one label stayed above its threshold."""

    name: str
    start: float
    end: float
    max_confidence: float
    frames: int
    parent: str | None = None
    peak_time: float | None = None
    thumbnail_base64: str | None = None
    matched_prompt_es: str | None = None
    contrast_prompt_es: str | None = None
    contrast_kind: str | None = None
    visible_text: str | None = None


@dataclass
class VideoModerationResult:
    source: str | None
    duration: float
    sample_fps: float
    frames_analyzed: int
    labels: list[Label] = field(default_factory=list)  # peak confidence per label
    segments: list[VideoSegment] = field(default_factory=list)
    truncated: bool = False
    stopped_early: bool = False
    sample_strategy: SampleStrategy = "linear"
    frame_scores: list[dict[str, Any]] | None = None

    @property
    def is_safe(self) -> bool:
        return not self.segments

    @property
    def violations(self) -> list[Label]:
        flagged = {s.name for s in self.segments}
        return [label for label in self.labels if label.name in flagged]

    def to_dict(self) -> dict[str, Any]:
        thresholds = {label.name: label.threshold for label in self.labels}
        segments_out = []
        for seg in self.segments:
            seg_dict = _segment_to_dict(seg)
            seg_dict["reason_es"] = segment_reason_es_from_match(
                seg.name,
                seg.max_confidence,
                thresholds.get(seg.name),
                matched_prompt_es=seg.matched_prompt_es,
                contrast_prompt_es=seg.contrast_prompt_es,
                contrast_kind=seg.contrast_kind,
                visible_text=seg.visible_text,
            )
            if seg.matched_prompt_es:
                seg_dict["match"] = {
                    "matched_prompt_es": seg.matched_prompt_es,
                    "contrast_prompt_es": seg.contrast_prompt_es,
                    "contrast_kind": seg.contrast_kind,
                }
            if seg.visible_text:
                seg_dict["visible_text"] = seg.visible_text
            segments_out.append(seg_dict)
        violations_out = []
        from openmoderate.explain_es import label_reason_es_detailed

        violations_out = []
        for v in self.violations:
            row = asdict(v)
            if v.name in {s.name for s in self.segments}:
                row["reason_es"] = label_reason_es_detailed(v)
            violations_out.append(row)
        labels_out = []
        for label in self.labels:
            row = asdict(label)
            if label.name in {s.name for s in self.segments}:
                row["reason_es"] = label_reason_es_detailed(label)
            labels_out.append(row)
        out = {
            "source": self.source,
            "is_safe": self.is_safe,
            "summary_es": moderation_summary_es(
                is_safe=self.is_safe,
                violation_labels=self.violations,
                subject="El vídeo",
            ),
            "duration": round(self.duration, 3),
            "sample_fps": self.sample_fps,
            "sample_interval_seconds": round(1.0 / self.sample_fps, 3)
            if self.sample_fps > 0
            else None,
            "sample_strategy": self.sample_strategy,
            "frames_analyzed": self.frames_analyzed,
            "truncated": self.truncated,
            "stopped_early": self.stopped_early,
            "segments": segments_out,
            "violations": violations_out,
            "labels": labels_out,
        }
        if self.frame_scores is not None:
            out["frames"] = self.frame_scores
        return out

    def __repr__(self) -> str:
        segs = ", ".join(f"{s.name}@{s.start:.1f}-{s.end:.1f}s" for s in self.segments)
        return f"VideoModerationResult(is_safe={self.is_safe}, segments=[{segs}])"


def _segment_to_dict(seg: VideoSegment) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": seg.name,
        "start": seg.start,
        "end": seg.end,
        "max_confidence": seg.max_confidence,
        "frames": seg.frames,
    }
    if seg.parent is not None:
        out["parent"] = seg.parent
    if seg.peak_time is not None:
        out["peak_time"] = seg.peak_time
    if seg.thumbnail_base64:
        out["thumbnail_base64"] = seg.thumbnail_base64
        out["thumbnail_mime"] = "image/jpeg"
    return out


def _thumbnail_image(image: Image.Image, max_px: int) -> Image.Image:
    thumb = image.copy()
    thumb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    return thumb


def _jpeg_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_segments(
    times: np.ndarray,
    scores: np.ndarray,
    names: list[str],
    parents: list[str | None],
    thresholds: list[float],
    interval: float,
    duration: float,
    min_frames: int = 1,
    frame_thumbs: list[Image.Image] | None = None,
    thumbnail_max_px: int = 320,
    frame_matches: list[dict[str, PromptMatch]] | None = None,
    frame_texts: list[str | None] | None = None,
) -> list[VideoSegment]:
    """Merge consecutive flagged samples (allowing one missed sample) into segments."""
    segments: list[VideoSegment] = []
    max_gap = 2 * interval + 1e-6
    for j, name in enumerate(names):
        flagged = np.where(scores[:, j] >= thresholds[j])[0]
        if not len(flagged):
            continue
        groups: list[list[int]] = [[int(flagged[0])]]
        for i in flagged[1:]:
            if times[i] - times[groups[-1][-1]] <= max_gap:
                groups[-1].append(int(i))
            else:
                groups.append([int(i)])
        for g in groups:
            if len(g) < min_frames:
                continue
            start = float(times[g[0]])
            end = float(min(times[g[-1]] + interval, max(duration, times[g[-1]])))
            peak_i = int(g[int(np.argmax(scores[g, j]))])
            thumb_b64 = None
            peak_time = None
            match_es = None
            contrast_es = None
            contrast_kind = None
            visible = None
            if frame_thumbs is not None and 0 <= peak_i < len(frame_thumbs):
                peak_time = round(float(times[peak_i]), 3)
                thumb_b64 = _jpeg_base64(frame_thumbs[peak_i])
            if frame_matches is not None and 0 <= peak_i < len(frame_matches):
                peak_match = frame_matches[peak_i].get(name)
                if peak_match is not None:
                    match_es = peak_match.matched_prompt_es
                    contrast_es = peak_match.contrast_prompt_es
                    contrast_kind = peak_match.contrast_kind
            if frame_texts is not None and 0 <= peak_i < len(frame_texts):
                visible = frame_texts[peak_i]
            segments.append(
                VideoSegment(
                    name=name,
                    start=round(start, 3),
                    end=round(end, 3),
                    max_confidence=round(float(scores[g, j].max()), 4),
                    frames=len(g),
                    parent=parents[j],
                    peak_time=peak_time,
                    thumbnail_base64=thumb_b64,
                    matched_prompt_es=match_es,
                    contrast_prompt_es=contrast_es,
                    contrast_kind=contrast_kind,
                    visible_text=visible,
                )
            )
    segments.sort(key=lambda s: (s.start, s.name))
    return segments


def _sorted_sample_rows(
    times: list[float],
    rows: list[np.ndarray],
    frame_matches: list[dict[str, PromptMatch]],
    frame_texts: list[str | None],
    thumbs: list[Image.Image] | None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, PromptMatch]], list[str | None], list[Image.Image] | None]:
    if not times:
        return np.array([]), np.zeros((0, 0)), [], [], thumbs
    idx = np.argsort(times)
    sorted_times = np.array(times)[idx]
    sorted_matrix = np.stack(rows)[idx]
    sorted_matches = [frame_matches[i] for i in idx]
    sorted_texts = [frame_texts[i] for i in idx]
    sorted_thumbs = [thumbs[i] for i in idx] if thumbs is not None else None
    return sorted_times, sorted_matrix, sorted_matches, sorted_texts, sorted_thumbs


def analyze_video(
    moderator: Moderator,
    video: VideoInput,
    *,
    fps: float = 1.0,
    max_frames: int | None = None,
    max_duration: float | None = None,
    min_frames: int = 1,
    stop_on_violation: bool = False,
    batch_size: int = 16,
    keep_frame_scores: bool = False,
    segment_thumbnails: bool = True,
    thumbnail_max_px: int = 320,
    sample_strategy: SampleStrategy = "linear",
    on_progress: Callable[[float, str], None] | None = None,
) -> VideoModerationResult:
    """Implementation of `openmoderate.Moderator.analyze_video`."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    specs = moderator.label_specs
    names = [s.name for s in specs]
    parents = [s.parent for s in specs]
    thresholds = [s.threshold for s in specs]
    interval = 1.0 / fps
    info = VideoInfo(duration=0.0, native_fps=None, width=0, height=0)
    times: list[float] = []
    rows: list[np.ndarray] = []
    frame_matches: list[dict[str, PromptMatch]] = []
    frame_texts: list[str | None] = []
    thumbs: list[Image.Image] | None = [] if segment_thumbnails else None

    def segments_so_far() -> list[VideoSegment]:
        st, matrix, sm, stext, sthumbs = _sorted_sample_rows(
            times, rows, frame_matches, frame_texts, thumbs
        )
        return build_segments(
            st,
            matrix,
            names,
            parents,
            thresholds,
            interval,
            info.duration,
            min_frames,
            frame_thumbs=sthumbs,
            thumbnail_max_px=thumbnail_max_px,
            frame_matches=sm,
            frame_texts=stext,
        )

    # With early stopping, score in small batches so a violation is caught sooner.
    step = min(batch_size, 4) if stop_on_violation else batch_size
    stopped = False
    source = str(video) if isinstance(video, (str, os.PathLike)) else getattr(video, "name", None)
    from openmoderate.log_progress import (
        log_video_batch,
        log_video_done,
        log_video_sample,
        log_video_start,
    )

    est_frames = int((max_duration or 600.0) * fps) + 1
    if max_frames is not None:
        est_frames = min(est_frames, max_frames)
    label = source or "video"
    log_video_start(
        label=label[:120],
        fps=fps,
        max_duration=max_duration,
        est_frames=est_frames,
        sample_strategy=sample_strategy,
    )

    def emit_progress(percent: float, message: str) -> None:
        if on_progress is not None:
            on_progress(min(100.0, max(0.0, percent)), message)

    emit_progress(1.0, "Iniciando análisis de video")
    from openmoderate.ocr import ocr_on_video, tesseract_available

    if ocr_on_video() and not tesseract_available():
        from openmoderate.log_progress import log_info

        log_info(
            "OCR en video activo pero Tesseract no está instalado; se omite texto en frames"
        )

    with _as_path(video) as path:
        batch_t: list[float] = []
        batch_im: list[Image.Image] = []
        batch_thumbs: list[Image.Image] = []
        frames = iter_frames(
            path, fps, max_frames, max_duration, info, sample_strategy=sample_strategy
        )
        while True:
            item = next(frames, None)
            if item is not None:
                sample_index = len(times) + len(batch_t) + 1
                log_video_sample(
                    index=sample_index,
                    est_total=est_frames,
                    time_s=float(item[0]),
                    sample_strategy=sample_strategy,
                )
                batch_t.append(item[0])
                batch_im.append(item[1])
                if thumbs is not None:
                    batch_thumbs.append(_thumbnail_image(item[1], thumbnail_max_px))
            if batch_im and (item is None or len(batch_im) >= step):
                times.extend(batch_t)
                work = batch_im
                if moderator.config.trim_borders:
                    work = [trim_borders(im) for im in work]
                from openmoderate.ocr import extract_visible_text, ocr_on_video

                embeddings = moderator.engine.encode_images(work)
                rows.extend(moderator.score_all(embeddings))
                run_ocr = ocr_on_video()
                for emb, im in zip(embeddings, batch_im):
                    frame_matches.append(moderator.prompt_matches_for_embedding(emb))
                    frame_texts.append(extract_visible_text(im) if run_ocr else None)
                if thumbs is not None:
                    thumbs.extend(batch_thumbs)
                batch_t, batch_im, batch_thumbs = [], [], []
                if times and (len(times) % max(step * 2, 8) == 0 or item is None):
                    log_video_batch(
                        frames_done=len(times),
                        time_s=float(max(times)),
                        max_duration=max_duration,
                    )
                    if est_frames > 0:
                        pct = min(99.0, 100.0 * len(times) / est_frames)
                    elif max_duration and max_duration > 0:
                        pct = min(99.0, 100.0 * float(max(times)) / max_duration)
                    else:
                        pct = min(99.0, len(times) * 2.0)
                    emit_progress(
                        pct,
                        f"Analizando muestra {len(times)}/{est_frames}",
                    )
                if stop_on_violation and item is not None and segments_so_far():
                    stopped = True
                    frames.close()
                    break
            if item is None:
                break

    sorted_times, score_matrix, sorted_matches, sorted_texts, _ = _sorted_sample_rows(
        times, rows, frame_matches, frame_texts, thumbs
    )
    segments = segments_so_far()
    log_video_done(frames_done=len(times), duration=info.duration, stopped_early=stopped)
    emit_progress(100.0, "Análisis de video completado")
    peaks = score_matrix.max(axis=0) if len(rows) else np.zeros(len(names))
    labels: list[Label] = []
    for j, (s, p) in enumerate(zip(specs, peaks)):
        match = None
        visible = None
        if len(rows):
            peak_i = int(np.argmax(score_matrix[:, j]))
            if 0 <= peak_i < len(sorted_matches):
                match = sorted_matches[peak_i].get(s.name)
            if 0 <= peak_i < len(sorted_texts):
                visible = sorted_texts[peak_i]
        labels.append(
            Label(
                s.name,
                round(float(p), 4),
                parent=s.parent,
                threshold=s.threshold,
                matched_prompt_en=match.matched_prompt_en if match else None,
                matched_prompt_es=match.matched_prompt_es if match else None,
                contrast_prompt_en=match.contrast_prompt_en if match else None,
                contrast_prompt_es=match.contrast_prompt_es if match else None,
                contrast_kind=match.contrast_kind if match else None,
                visible_text=visible,
            )
        )
    labels.sort(key=lambda label: label.confidence, reverse=True)
    frame_scores = None
    if keep_frame_scores:
        frame_scores = [
            {"time": round(float(t), 3), "scores": dict(zip(names, map(float, row)))}
            for t, row in zip(sorted_times, score_matrix)
        ]
    return VideoModerationResult(
        source=source,
        duration=info.duration,
        sample_fps=fps,
        frames_analyzed=len(times),
        labels=labels,
        segments=segments,
        truncated=info.truncated,
        stopped_early=stopped,
        sample_strategy=sample_strategy,
        frame_scores=frame_scores,
    )
