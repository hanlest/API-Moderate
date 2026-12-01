"""Download a single YouTube video for server-side moderation (yt-dlp)."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse
from pathlib import Path

_YOUTUBE_SUFFIXES = (".youtube.com",)
_YOUTUBE_EXACT = frozenset(
    {
        "youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtube.com",
        "www.youtu.be",
    }
)


class YouTubeURLError(ValueError):
    pass


def validate_youtube_url(url: str) -> str:
    """Return a normalized URL or raise if it is not an allowed YouTube link."""
    cleaned = url.strip()
    if not cleaned:
        raise YouTubeURLError("URL is empty")
    parts = urllib.parse.urlsplit(cleaned)
    if parts.scheme not in ("http", "https"):
        raise YouTubeURLError("Only http and https URLs are allowed")
    host = (parts.hostname or "").lower()
    if not host:
        raise YouTubeURLError("URL has no host")
    if parts.username or parts.password:
        raise YouTubeURLError("URLs with credentials are not allowed")
    allowed = host in _YOUTUBE_EXACT or any(host.endswith(s) for s in _YOUTUBE_SUFFIXES)
    if not allowed:
        raise YouTubeURLError("URL must be a YouTube link (youtube.com or youtu.be)")
    if not parts.path and not parts.query:
        raise YouTubeURLError("URL does not look like a video link")
    return cleaned


def _browser_cookie_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "cookie" in msg and (
        "copy" in msg or "database" in msg or "could not copy" in msg
    )


def _ytdlp_base_opts(tmpdir: str) -> dict:
    from openmoderate.log_progress import progress_enabled, ytdlp_progress_hook

    opts: dict = {
        "outtmpl": str(Path(tmpdir) / "video.%(ext)s"),
        # Moderation only needs readable frames; prefer <=480p to stay under byte limits.
        "format": (
            "bestvideo[height<=480][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo[height<=480]+bestaudio/"
            "best[height<=480]/"
            "worst"
        ),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 120,
    }
    if progress_enabled():
        opts["progress_hooks"] = [ytdlp_progress_hook]
        # Evita el spam línea a línea de yt-dlp; el hook resume en logs INFO.
        opts["noprogress"] = True
    return opts


def _ytdlp_opts(
    tmpdir: str, *, browser: str, cookies_file: str, use_browser_cookies: bool
) -> dict:
    opts = _ytdlp_base_opts(tmpdir)
    if use_browser_cookies and browser:
        opts["cookiesfrombrowser"] = (browser,)
    if cookies_file:
        opts["cookiefile"] = cookies_file
    return opts


def _extract_youtube_file(
    url: str, ydl_opts: dict, tmpdir: str, max_bytes: int
) -> tuple[str, str]:
    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    if not info:
        raise YouTubeURLError("Could not fetch video metadata")
    if info.get("_type") in ("playlist", "multi_video"):
        raise YouTubeURLError("Playlists are not supported; pass a single video URL")
    candidates = sorted(Path(tmpdir).glob("video.*"))
    if not candidates:
        raise YouTubeURLError("Download finished but no video file was found")
    path = str(candidates[0])
    size = os.path.getsize(path)
    if size > max_bytes:
        raise YouTubeURLError(f"Video exceeds {max_bytes} bytes")
    if size == 0:
        raise YouTubeURLError("Downloaded video is empty")
    title = info.get("title") or info.get("id") or url
    source = f"{title} ({url})"
    return path, source


def download_youtube_video(url: str, *, max_bytes: int) -> tuple[str, str, str]:
    """Download one video into a temp directory.

    Returns ``(path, source_label, temp_dir)``. The caller must remove ``temp_dir``.
    """
    url = validate_youtube_url(url)
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - without the extra
        raise ImportError(
            'YouTube support needs yt-dlp: pip install "openmoderate[youtube]"'
        ) from exc

    browser = os.getenv("OPENMODERATE_YTDLP_COOKIES_FROM_BROWSER", "").strip()
    cookies_file = os.getenv("OPENMODERATE_YTDLP_COOKIES_FILE", "").strip()
    attempts: list[bool] = [True, False] if browser else [False]

    cookie_read_failed = False
    last_exc: BaseException | None = None

    from openmoderate.log_progress import log_info

    log_info("YouTube: obteniendo metadatos y descargando %s", url)
    for use_browser in attempts:
        tmpdir = tempfile.mkdtemp(prefix="openmoderate-yt-")
        ydl_opts = _ytdlp_opts(
            tmpdir, browser=browser, cookies_file=cookies_file, use_browser_cookies=use_browser
        )
        try:
            path, source = _extract_youtube_file(url, ydl_opts, tmpdir, max_bytes)
            log_info("YouTube: listo (%s)", source[:100])
            return path, source, tmpdir
        except YouTubeURLError:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        except yt_dlp.utils.DownloadError as exc:
            shutil.rmtree(tmpdir, ignore_errors=True)
            last_exc = exc
            if use_browser and _browser_cookie_error(exc) and len(attempts) > 1:
                cookie_read_failed = True
                continue
            raise YouTubeURLError(_format_ytdlp_error(exc, cookie_read_failed)) from exc
        except Exception:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise

    assert last_exc is not None  # pragma: no cover
    raise YouTubeURLError(_format_ytdlp_error(last_exc, cookie_read_failed)) from last_exc


def _format_ytdlp_error(exc: BaseException, tried_without_browser: bool) -> str:
    msg = str(exc)
    if tried_without_browser:
        msg += (
            " Browser cookies were skipped after the cookie database could not be read "
            "(common under PM2 or while Chrome/Edge is open). For age-restricted videos "
            "set OPENMODERATE_YTDLP_COOKIES_FILE to a Netscape cookies.txt export, "
            "or close the browser and retry OPENMODERATE_YTDLP_COOKIES_FROM_BROWSER."
        )
    return msg