"""OCR opcional para texto visible (requiere pytesseract + binario Tesseract)."""

from __future__ import annotations

import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


def ocr_enabled() -> bool:
    return _env_bool("OPENMODERATE_OCR", False)


def ocr_on_video() -> bool:
    """OCR por frame en vídeo es caro; requiere OPENMODERATE_OCR_VIDEO=true además de OCR global."""
    return ocr_enabled() and _env_bool("OPENMODERATE_OCR_VIDEO", False)


_tesseract_resolved: bool | None = None


def _resolve_tesseract_cmd() -> str | None:
    cmd = os.getenv("OPENMODERATE_TESSERACT_CMD", "").strip()
    if cmd and os.path.isfile(cmd):
        return cmd
    found = shutil.which("tesseract")
    if found:
        return found
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ):
            if os.path.isfile(candidate):
                return candidate
    return None


def tesseract_available() -> bool:
    global _tesseract_resolved
    if _tesseract_resolved is None:
        _tesseract_resolved = _resolve_tesseract_cmd() is not None
    return _tesseract_resolved


def extract_visible_text(image) -> str | None:
    """Devuelve texto leído en la imagen o ``None`` si OCR está off o no hay texto."""
    if not ocr_enabled():
        return None
    if not tesseract_available():
        return None
    try:
        import pytesseract
    except ImportError:
        return None
    cmd = _resolve_tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    lang = os.getenv("OPENMODERATE_OCR_LANG", "spa+eng")
    timeout = float(os.getenv("OPENMODERATE_OCR_TIMEOUT_SEC", "3"))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(pytesseract.image_to_string, image, lang=lang)
            raw = fut.result(timeout=timeout)
    except (FuturesTimeoutError, OSError, RuntimeError, pytesseract.TesseractError):
        return None
    text = re.sub(r"\s+", " ", raw).strip()
    if len(text) < 2:
        return None
    max_len = int(os.getenv("OPENMODERATE_OCR_MAX_CHARS", "400"))
    return text[:max_len]