"""REST API for openmoderate.

Run with ``openmoderate serve`` or ``uvicorn openmoderate.server.app:app``.

Endpoints:

* ``GET  /health``               liveness and readiness
* ``GET  /v1/categories``        labels, parents and thresholds
* ``POST /v1/moderate``          multipart upload, field ``file`` (alias: ``/v1/moderate/image``)
* ``POST /v1/moderate/image/local``  JSON ``{"path": "C:\\\\photos\\\\a.jpg"}`` (same machine)
* ``POST /v1/moderate/batch``    multipart upload, field ``files`` (repeatable)
* ``POST /v1/moderate/json``     JSON ``{"image_base64": ...}`` or ``{"url": ...}``
* ``POST /v1/moderate/video/youtube``  query ``url=`` (enlace YouTube)
* ``POST /v1/moderate/image/stream`` / ``POST /v1/moderate/video/stream``  SSE con ``percent`` y resultado en ``event: done``

Configuration comes from environment variables (see `ServerSettings`).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import enum
import hmac
import os
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Optional

from openmoderate import __version__
from openmoderate.io import MAX_BYTES, ImageLoadError
from openmoderate.moderator import Moderator

try:
    from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "The openmoderate server needs extra dependencies: pip install 'openmoderate[server]'"
    ) from exc

from openmoderate.explain_es import category_reason_es
from openmoderate.server.fetch import UnsafeURLError, fetch_image_bytes
from openmoderate.server.sse import SSE_HEADERS, sse_data


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


def _env_number(name: str, default, cast):
    """Parse numeric env vars (strips accidental ``# comments`` from .bat files)."""
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    token = str(raw).split("#", 1)[0].strip().split()[0]
    return cast(token)


@dataclass
class ServerSettings:
    #: Require this key in the ``X-API-Key`` header. Unset = no auth (bind to localhost!).
    api_key: str | None = field(default_factory=lambda: os.getenv("OPENMODERATE_API_KEY") or None)
    #: Allow ``{"url": ...}`` requests. Off by default because of SSRF risk.
    allow_urls: bool = field(default_factory=lambda: _env_bool("OPENMODERATE_ALLOW_URLS", False))
    #: Allow ``POST /v1/moderate/video/youtube`` (only youtube.com / youtu.be links).
    allow_youtube: bool = field(
        default_factory=lambda: _env_bool("OPENMODERATE_ALLOW_YOUTUBE", True)
    )
    #: Allow ``POST /v1/moderate/image/local`` to read paths on the server host (dev only).
    allow_local_paths: bool = field(
        default_factory=lambda: _env_bool("OPENMODERATE_ALLOW_LOCAL_PATHS", False)
    )
    max_batch: int = field(default_factory=lambda: int(os.getenv("OPENMODERATE_MAX_BATCH", "16")))
    max_bytes: int = MAX_BYTES
    max_video_bytes: int = field(
        default_factory=lambda: _env_number(
            "OPENMODERATE_MAX_VIDEO_BYTES", 200 * 1024 * 1024, int
        )
    )
    max_video_seconds: float = field(
        default_factory=lambda: _env_number("OPENMODERATE_MAX_VIDEO_SECONDS", 600.0, float)
    )
    config_path: str | None = field(default_factory=lambda: os.getenv("OPENMODERATE_CONFIG"))
    head_path: str | None = field(default_factory=lambda: os.getenv("OPENMODERATE_HEAD"))
    #: Model preset ("fast", "balanced", "accurate"); read by ModerationConfig.default()
    #: and by policy files without their own ``preset:`` key.
    preset: str | None = field(default_factory=lambda: os.getenv("OPENMODERATE_PRESET"))
    #: Load the model at startup instead of on the first request.
    preload: bool = field(default_factory=lambda: _env_bool("OPENMODERATE_PRELOAD", False))
    #: Seconds without moderation requests before unloading the model (0 = never).
    idle_unload_seconds: float = field(
        default_factory=lambda: _env_number("OPENMODERATE_IDLE_UNLOAD_SECONDS", 60.0, float)
    )
    device: str = field(default_factory=lambda: os.getenv("OPENMODERATE_DEVICE", "auto"))


class JsonImageRequest(BaseModel):
    # Optional[...] rather than ``str | None``: pydantic evaluates these at runtime (3.9).
    image_base64: Optional[str] = None  # noqa: UP045
    url: Optional[str] = None  # noqa: UP045


class VideoSampleStrategy(str, enum.Enum):
    linear = "linear"
    tree = "tree"


class LocalImageRequest(BaseModel):
    path: str


def create_app(
    moderator: Moderator | None = None, settings: ServerSettings | None = None
) -> FastAPI:
    settings = settings or ServerSettings()
    state: dict[str, Moderator] = {}
    # Torch already parallelises one forward pass across cores; serialising requests avoids
    # thread oversubscription and keeps memory flat.
    lock = threading.Lock()
    last_model_use = 0.0
    idle_stop = threading.Event()

    def touch_model_use() -> None:
        nonlocal last_model_use
        last_model_use = time.monotonic()

    def try_unload_idle() -> None:
        if settings.idle_unload_seconds <= 0:
            return
        idle_for = time.monotonic() - last_model_use
        if idle_for < settings.idle_unload_seconds:
            return
        with lock:
            idle_for = time.monotonic() - last_model_use
            if idle_for < settings.idle_unload_seconds:
                return
            mod = state.get("mod")
            if mod is None or not mod.is_model_loaded():
                return
            mod.unload_model()
            import logging

            logging.getLogger("openmoderate").info(
                "Modelo descargado tras %.0fs sin uso (VRAM/RAM liberada)",
                settings.idle_unload_seconds,
            )

    def get_moderator() -> Moderator:
        if "mod" not in state:
            with lock:
                if "mod" not in state:
                    state["mod"] = moderator or Moderator(
                        settings.config_path, head=settings.head_path, device=settings.device
                    )
        return state["mod"]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import logging

        from openmoderate.log_progress import progress_enabled

        if progress_enabled() and not logging.getLogger("openmoderate").handlers:
            logging.basicConfig(
                level=logging.INFO,
                format="%(levelname)s:     [openmoderate] %(message)s",
            )
        poll = 0.5
        if settings.idle_unload_seconds > 0:
            poll = min(5.0, max(0.5, settings.idle_unload_seconds / 3))

            def _idle_watcher() -> None:
                while not idle_stop.wait(poll):
                    try_unload_idle()

            threading.Thread(
                target=_idle_watcher, daemon=True, name="openmoderate-idle-unload"
            ).start()
        if settings.preload:
            mod = get_moderator()
            with lock:
                mod._text_embeddings()  # loads the model and embeds the prompts once
                touch_model_use()
        yield
        idle_stop.set()

    app = FastAPI(
        title="openmoderate",
        version=__version__,
        description="Open-source image content moderation.",
        lifespan=lifespan,
    )

    def require_key(request: Request) -> None:
        if settings.api_key is None:
            return
        given = request.headers.get("x-api-key", "")
        if not hmac.compare_digest(given.encode(), settings.api_key.encode()):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")

    def analyze(
        images: list[bytes],
        names: list[str | None],
        on_progress: Callable[[float, str], None] | None = None,
    ) -> list[dict]:
        mod = get_moderator()
        with lock:
            if on_progress:
                on_progress(15, "Analizando imagen")
            touch_model_use()
            results = mod.analyze_batch(images)
            touch_model_use()
            if on_progress:
                on_progress(95, "Finalizando")
        out = []
        for res, name in zip(results, names):
            res.source = name
            out.append(res.to_dict())
        return out

    def read_upload(upload: UploadFile) -> bytes:
        data = upload.file.read(settings.max_bytes + 1)
        if len(data) > settings.max_bytes:
            raise HTTPException(
                413, f"{upload.filename or 'file'} exceeds {settings.max_bytes} bytes"
            )
        if not data:
            raise HTTPException(422, f"{upload.filename or 'file'} is empty")
        return data

    def save_uploaded_video(upload: UploadFile) -> str:
        """Stream multipart upload to a temp file (``max_video_bytes``, not image ``max_bytes``)."""
        suffix = os.path.splitext(upload.filename or "")[1] or ".mp4"
        fd, path = tempfile.mkstemp(suffix=suffix, prefix="openmoderate-")
        written = 0
        try:
            with os.fdopen(fd, "wb") as out:
                while chunk := upload.file.read(1024 * 1024):
                    written += len(chunk)
                    if written > settings.max_video_bytes:
                        raise HTTPException(413, f"Video exceeds {settings.max_video_bytes} bytes")
                    out.write(chunk)
            if written == 0:
                raise HTTPException(422, "Video is empty")
            return path
        except HTTPException:
            if os.path.exists(path):
                os.unlink(path)
            raise

    def resolve_video_sample_fps(
        fps: float,
        sample_interval: float | None,
    ) -> float:
        from openmoderate.video import resolve_sample_fps

        try:
            return resolve_sample_fps(fps=fps, sample_interval=sample_interval)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def resolve_video_sample_strategy(sample_strategy: str) -> str:
        from openmoderate.video import normalize_sample_strategy

        try:
            return normalize_sample_strategy(sample_strategy)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def moderate_video_at_path(
        path: str,
        source: str | None,
        *,
        fps: float,
        min_frames: int,
        stop_on_violation: bool,
        segment_thumbnails: bool,
        thumbnail_max_px: int,
        sample_interval: float | None = None,
        sample_strategy: str = "linear",
        on_progress: Callable[[float, str], None] | None = None,
    ) -> dict:
        from openmoderate.video import VideoLoadError

        effective_fps = resolve_video_sample_fps(fps, sample_interval)
        strategy = resolve_video_sample_strategy(sample_strategy)
        mod = get_moderator()
        try:
            with lock:
                touch_model_use()
                result = mod.analyze_video(
                    path,
                    fps=effective_fps,
                    min_frames=min_frames,
                    stop_on_violation=stop_on_violation,
                    max_duration=settings.max_video_seconds,
                    segment_thumbnails=segment_thumbnails,
                    thumbnail_max_px=thumbnail_max_px,
                    sample_strategy=strategy,
                    on_progress=on_progress,
                )
                touch_model_use()
        except ImportError as exc:
            raise HTTPException(
                501, 'Video support is not installed: pip install "openmoderate[video]"'
            ) from exc
        except VideoLoadError as exc:
            raise HTTPException(422, str(exc)) from exc
        if result.truncated:
            raise HTTPException(
                413, f"Video is longer than {settings.max_video_seconds:g} seconds"
            )
        result.source = source
        return result.to_dict()

    def moderation_sse_response(
        work: Callable[[Callable[[float, str], None]], dict],
    ) -> StreamingResponse:
        """Ejecuta moderación en un hilo y emite progreso por SSE hasta el resultado."""

        progress_q: queue.Queue = queue.Queue()

        def on_progress(percent: float, message: str) -> None:
            progress_q.put(
                {"event": "progress", "percent": round(percent, 1), "message": message}
            )

        def runner() -> None:
            try:
                payload = work(on_progress)
                progress_q.put({"event": "done", "result": payload})
            except HTTPException as exc:
                progress_q.put(
                    {"event": "error", "detail": exc.detail, "status": exc.status_code}
                )
            except Exception as exc:  # pragma: no cover
                progress_q.put({"event": "error", "detail": str(exc), "status": 500})
            finally:
                progress_q.put(None)

        threading.Thread(target=runner, daemon=True, name="openmoderate-sse").start()

        async def event_stream():
            yield sse_data({"event": "progress", "percent": 0, "message": "Iniciando"})
            while True:
                item = await asyncio.to_thread(progress_q.get)
                if item is None:
                    break
                yield sse_data(item)
                if item.get("event") in ("done", "error"):
                    break

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers=SSE_HEADERS,
        )

    @app.exception_handler(ImageLoadError)
    async def _bad_image(request: Request, exc: ImageLoadError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict:
        mod = state.get("mod")
        loaded = mod.is_model_loaded() if mod is not None else False
        return {
            "status": "ok",
            "version": __version__,
            "model_loaded": loaded,
            "idle_unload_seconds": settings.idle_unload_seconds,
        }

    @app.get("/v1/categories", dependencies=[Depends(require_key)])
    def categories() -> dict:
        mod = get_moderator()
        return {
            "categories": [
                {
                    "name": s.name,
                    "parent": s.parent,
                    "threshold": s.threshold,
                    "description_es": category_reason_es(s.name),
                }
                for s in mod.label_specs
            ]
        }

    def moderate_uploaded_image(file: UploadFile) -> dict:
        return analyze([read_upload(file)], [file.filename])[0]

    def moderate_image_path(path: str) -> dict:
        if not settings.allow_local_paths:
            raise HTTPException(
                403,
                "Local paths are disabled on this server (OPENMODERATE_ALLOW_LOCAL_PATHS)",
            )
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise HTTPException(404, f"No such file: {path}")
        if resolved.stat().st_size > settings.max_bytes:
            raise HTTPException(413, f"Image exceeds {settings.max_bytes} bytes")
        mod = get_moderator()
        try:
            with lock:
                touch_model_use()
                result = mod.analyze(resolved)
                touch_model_use()
        except ImageLoadError as exc:
            raise HTTPException(422, str(exc)) from exc
        result.source = str(resolved)
        return result.to_dict()

    @app.post("/v1/moderate", dependencies=[Depends(require_key)])
    def moderate(file: Annotated[UploadFile, File()]) -> dict:
        return moderate_uploaded_image(file)

    @app.post("/v1/moderate/image", dependencies=[Depends(require_key)])
    def moderate_image(file: Annotated[UploadFile, File()]) -> dict:
        """Moderate one image uploaded from your computer (multipart field ``file``)."""
        return moderate_uploaded_image(file)

    @app.post("/v1/moderate/image/local", dependencies=[Depends(require_key)])
    def moderate_image_local(body: LocalImageRequest) -> dict:
        """Moderate an image already on disk on the same machine as the server."""
        return moderate_image_path(body.path)

    @app.post("/v1/moderate/batch", dependencies=[Depends(require_key)])
    def moderate_batch(files: Annotated[list[UploadFile], File()]) -> dict:
        if len(files) > settings.max_batch:
            raise HTTPException(413, f"At most {settings.max_batch} files per request")
        try:
            results = analyze([read_upload(f) for f in files], [f.filename for f in files])
        except ImageLoadError:
            # Report per-file errors instead of failing the whole batch.
            results = []
            for f in files:
                f.file.seek(0)
                try:
                    results.append(analyze([read_upload(f)], [f.filename])[0])
                except ImageLoadError as exc:
                    results.append({"source": f.filename, "error": str(exc)})
        return {"results": results}

    @app.post("/v1/moderate/json", dependencies=[Depends(require_key)])
    def moderate_json(body: JsonImageRequest) -> dict:
        if (body.image_base64 is None) == (body.url is None):
            raise HTTPException(422, "Provide exactly one of 'image_base64' or 'url'")
        if body.url is not None:
            if not settings.allow_urls:
                raise HTTPException(
                    403, "URL fetching is disabled on this server (OPENMODERATE_ALLOW_URLS)"
                )
            try:
                data = fetch_image_bytes(body.url, settings.max_bytes)
            except UnsafeURLError as exc:
                raise HTTPException(422, str(exc)) from exc
            return analyze([data], [body.url])[0]
        encoded = body.image_base64 or ""  # non-None: exactly one field was checked above
        if len(encoded) > settings.max_bytes * 4 // 3 + 4:
            raise HTTPException(413, f"Image exceeds {settings.max_bytes} bytes")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(422, "image_base64 is not valid base64") from exc
        return analyze([data], [None])[0]

    @app.post("/v1/moderate/image/stream", dependencies=[Depends(require_key)])
    def moderate_image_stream(file: Annotated[UploadFile, File()]) -> StreamingResponse:
        """Como ``/v1/moderate/image`` pero con progreso por SSE (``event``: progress|done|error)."""

        data = read_upload(file)

        def work(on_progress: Callable[[float, str], None]) -> dict:
            on_progress(5, "Cargando modelo")
            results = analyze([data], [file.filename], on_progress=on_progress)
            on_progress(100, "Listo")
            return results[0]

        return moderation_sse_response(work)

    @app.post("/v1/moderate/video", dependencies=[Depends(require_key)])
    def moderate_video(
        file: Annotated[UploadFile, File()],
        fps: Annotated[
            float,
            Query(
                ge=0.00834,
                le=5,
                description="Muestras por segundo (p. ej. 0.2 = 1 frame cada 5 s). Ignorado si pasas sample_interval.",
            ),
        ] = 1.0,
        sample_interval: Annotated[
            float | None,
            Query(
                ge=0.2,
                le=120,
                description="Segundos entre muestras (p. ej. 5 = revisar cada 5 s). Tiene prioridad sobre fps.",
            ),
        ] = None,
        min_frames: Annotated[int, Query(ge=1, le=100)] = 3,
        stop_on_violation: bool = False,
        sample_strategy: Annotated[
            VideoSampleStrategy,
            Query(description="Orden de muestreo del vídeo."),
        ] = VideoSampleStrategy.linear,
        segment_thumbnails: bool = True,
        thumbnail_max_px: Annotated[int, Query(ge=64, le=720)] = 320,
    ) -> dict:
        """Moderate a video by sampling frames over time.

        Use ``sample_interval`` (seconds between checks) or ``fps`` (samples per second).
        ``sample_strategy=tree`` revisa primero el centro del vídeo (útil con
        ``stop_on_violation=true``). Returns timestamped ``segments`` per violated label.
        """
        path = save_uploaded_video(file)
        try:
            return moderate_video_at_path(
                path,
                file.filename,
                fps=fps,
                sample_interval=sample_interval,
                min_frames=min_frames,
                stop_on_violation=stop_on_violation,
                sample_strategy=sample_strategy.value,
                segment_thumbnails=segment_thumbnails,
                thumbnail_max_px=thumbnail_max_px,
            )
        finally:
            if os.path.exists(path):
                os.unlink(path)

    @app.post("/v1/moderate/video/stream", dependencies=[Depends(require_key)])
    def moderate_video_stream(
        file: Annotated[UploadFile, File()],
        fps: Annotated[float, Query(ge=0.00834, le=5)] = 1.0,
        sample_interval: Annotated[float | None, Query(ge=0.2, le=120)] = None,
        min_frames: Annotated[int, Query(ge=1, le=100)] = 3,
        stop_on_violation: bool = False,
        sample_strategy: Annotated[VideoSampleStrategy, Query()] = VideoSampleStrategy.linear,
        segment_thumbnails: bool = True,
        thumbnail_max_px: Annotated[int, Query(ge=64, le=720)] = 320,
    ) -> StreamingResponse:
        """Como ``/v1/moderate/video`` con progreso por SSE hasta el JSON final en ``event: done``."""

        path = save_uploaded_video(file)

        def work(on_progress: Callable[[float, str], None]) -> dict:
            try:
                on_progress(2, "Preparando video")
                return moderate_video_at_path(
                    path,
                    file.filename,
                    fps=fps,
                    sample_interval=sample_interval,
                    min_frames=min_frames,
                    stop_on_violation=stop_on_violation,
                    sample_strategy=sample_strategy.value,
                    segment_thumbnails=segment_thumbnails,
                    thumbnail_max_px=thumbnail_max_px,
                    on_progress=on_progress,
                )
            finally:
                if os.path.exists(path):
                    os.unlink(path)

        return moderation_sse_response(work)

    @app.post("/v1/moderate/video/youtube", dependencies=[Depends(require_key)])
    def moderate_youtube_video(
        url: Annotated[
            str,
            Query(description="URL del vídeo (youtube.com o youtu.be)."),
        ],
        fps: Annotated[
            float,
            Query(
                ge=0.00834,
                le=5,
                description="Muestras por segundo. Ignorado si pasas sample_interval.",
            ),
        ] = 1.0,
        sample_interval: Annotated[
            float | None,
            Query(
                ge=0.2,
                le=120,
                description="Segundos entre muestras (tiene prioridad sobre fps).",
            ),
        ] = None,
        min_frames: Annotated[int, Query(ge=1, le=100)] = 3,
        stop_on_violation: bool = False,
        sample_strategy: Annotated[
            VideoSampleStrategy,
            Query(description="Orden de muestreo del vídeo."),
        ] = VideoSampleStrategy.linear,
        segment_thumbnails: bool = True,
        thumbnail_max_px: Annotated[int, Query(ge=64, le=720)] = 320,
    ) -> dict:
        """Download a YouTube video, then moderate it like ``POST /v1/moderate/video``."""
        if not settings.allow_youtube:
            raise HTTPException(
                403,
                "YouTube downloads are disabled on this server (OPENMODERATE_ALLOW_YOUTUBE)",
            )
        from openmoderate.server.youtube import YouTubeURLError, download_youtube_video

        try:
            path, source, tmpdir = download_youtube_video(
                url, max_bytes=settings.max_video_bytes
            )
        except ImportError as exc:
            raise HTTPException(
                501, 'YouTube support is not installed: pip install "openmoderate[youtube]"'
            ) from exc
        except YouTubeURLError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            return moderate_video_at_path(
                path,
                source,
                fps=fps,
                sample_interval=sample_interval,
                min_frames=min_frames,
                stop_on_violation=stop_on_violation,
                sample_strategy=sample_strategy.value,
                segment_thumbnails=segment_thumbnails,
                thumbnail_max_px=thumbnail_max_px,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    return app


def __getattr__(name: str):
    # ``uvicorn openmoderate.server.app:app`` builds the app lazily from the environment.
    if name == "app":
        return create_app()
    raise AttributeError(name)
