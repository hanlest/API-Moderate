"""Logging de progreso opcional (consola / PM2) para descargas y moderación de video."""

from __future__ import annotations

import logging
import os

LOG = logging.getLogger("openmoderate")


def progress_enabled() -> bool:
    raw = os.getenv("OPENMODERATE_LOG_PROGRESS", "true")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def log_info(msg: str, *args) -> None:
    if progress_enabled():
        LOG.info(msg, *args)


def ytdlp_progress_hook(data: dict) -> None:
    status = data.get("status")
    if status == "downloading":
        log_info(
            "YouTube: descargando %s — %s — ETA %s",
            (data.get("_percent_str") or "").strip(),
            (data.get("_speed_str") or "").strip(),
            (data.get("_eta_str") or "").strip(),
        )
    elif status == "finished":
        log_info("YouTube: archivo descargado, uniendo pistas si hace falta…")


def log_video_start(
    *,
    label: str,
    fps: float,
    max_duration: float | None,
    est_frames: int,
    sample_strategy: str = "linear",
) -> None:
    dur = f"{max_duration:g}s" if max_duration is not None else "sin límite"
    interval = 1.0 / fps if fps > 0 else 0.0
    mode = "árbol (centro → mitades)" if sample_strategy == "tree" else "secuencial"
    log_info(
        "Video: iniciando moderación (%s) — modo %s — 1 muestra cada %.2fs, máx. %s (~%d frames)",
        label,
        mode,
        interval,
        dur,
        est_frames,
    )


def log_video_sample(
    *,
    index: int,
    est_total: int,
    time_s: float,
    sample_strategy: str = "linear",
) -> None:
    mode = "árbol" if sample_strategy == "tree" else "sec."
    log_info(
        "Video: verificando muestra %d/%d — t=%.2fs (%s)",
        index,
        est_total,
        time_s,
        mode,
    )


def log_video_batch(
    *,
    frames_done: int,
    time_s: float,
    max_duration: float | None,
) -> None:
    if max_duration and max_duration > 0:
        pct = min(100.0, 100.0 * time_s / max_duration)
        log_info("Video: %d frames — t=%.1fs (~%.0f%%)", frames_done, time_s, pct)
    else:
        log_info("Video: %d frames — t=%.1fs", frames_done, time_s)


def log_video_done(*, frames_done: int, duration: float, stopped_early: bool) -> None:
    extra = " (corte anticipado)" if stopped_early else ""
    log_info(
        "Video: moderación terminada — %d frames, duración ~%.1fs%s",
        frames_done,
        duration,
        extra,
    )