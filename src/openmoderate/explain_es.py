"""Textos en español para explicar decisiones de moderación en la API."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openmoderate.result import Label


def _method_note(*, include_ocr_hint: bool) -> str:
    from openmoderate.ocr import ocr_enabled

    base = "Clasificación por similitud semántica (CLIP), no detección literal de objetos."
    if not ocr_enabled() and include_ocr_hint:
        return f"{base} Texto visible: OPENMODERATE_OCR=true."
    return base


def label_reason_es_detailed(label: Label) -> str:
    """Explicación concreta: qué descripción ganó y frente a qué se contrastó."""
    parts: list[str] = []
    if label.matched_prompt_es:
        parts.append(
            f"Categoría «{label.name}»: la escena se pareció más a "
            f"«{label.matched_prompt_es}»"
        )
        if label.matched_prompt_en and label.matched_prompt_en != label.matched_prompt_es:
            parts.append(f"(prompt del modelo: «{label.matched_prompt_en}»)")
        if label.contrast_prompt_es:
            if label.contrast_kind == "safe":
                parts.append(
                    f"por encima de un referente de contenido habitual: "
                    f"«{label.contrast_prompt_es}»"
                )
            elif label.contrast_kind == "negative":
                parts.append(
                    f"por encima del contraste «{label.contrast_prompt_es}» "
                    f"(contenido benigno parecido)"
                )
    else:
        parts.append(
            f"Categoría «{label.name}»: puntuación alta sin detalle de prompt "
            f"(puede ser cabecera entrenada .omh)."
        )
    if label.visible_text:
        parts.append(f"Texto visible leído (OCR): «{label.visible_text}».")
    if label.threshold is not None:
        parts.append(
            f"Confianza {label.confidence * 100:.1f}% frente al umbral {label.threshold * 100:.1f}%."
        )
    return " ".join(parts)


def label_reason_es(
    name: str, confidence: float, threshold: float | None = None
) -> str:
    if threshold is None:
        return f"Categoría «{name}»."
    return (
        f"Categoría «{name}». Confianza {confidence * 100:.1f}% "
        f"(umbral {threshold * 100:.1f}%)."
    )


def segment_reason_es_from_match(
    name: str,
    confidence: float,
    threshold: float | None,
    *,
    matched_prompt_es: str | None,
    contrast_prompt_es: str | None,
    contrast_kind: str | None,
    visible_text: str | None,
) -> str:
    fake = _FakeLabel(
        name,
        confidence,
        threshold,
        matched_prompt_es,
        contrast_prompt_es,
        contrast_kind,
        visible_text,
    )
    text = label_reason_es_detailed(fake)
    return text.replace("La escena", "En el frame más representativo del tramo, la escena")


class _FakeLabel:
    """Solo para reutilizar label_reason_es_detailed en segmentos de vídeo."""

    def __init__(
        self,
        name: str,
        confidence: float,
        threshold: float | None,
        matched_prompt_es: str | None,
        contrast_prompt_es: str | None,
        contrast_kind: str | None,
        visible_text: str | None,
    ) -> None:
        self.name = name
        self.confidence = confidence
        self.threshold = threshold
        self.matched_prompt_es = matched_prompt_es
        self.matched_prompt_en = None
        self.contrast_prompt_es = contrast_prompt_es
        self.contrast_kind = contrast_kind
        self.visible_text = visible_text


def category_reason_es(name: str) -> str:
    return (
        f"Referencia de la categoría «{name}» en la política de moderación."
    )


def moderation_summary_es(
    *,
    is_safe: bool,
    violation_labels: list[Label],
    subject: str = "La imagen",
) -> str:
    note = _method_note(include_ocr_hint=True)
    if is_safe or not violation_labels:
        return (
            "No se detectó contenido delicado por encima de los umbrales configurados. " + note
        )
    names = ", ".join(v.name for v in violation_labels)
    intro = f"{subject} podría ser delicada por: {names}. "
    details = " ".join(label_reason_es_detailed(v) for v in violation_labels)
    return intro + details + " " + note