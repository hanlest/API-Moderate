"""Detalle de qué prompt CLIP ganó por categoría."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openmoderate.prompt_es import prompt_to_es


@dataclass(frozen=True)
class PromptMatch:
    matched_prompt_en: str
    matched_prompt_es: str
    contrast_prompt_en: str
    contrast_prompt_es: str
    contrast_kind: str  # "safe" | "negative"


def prompt_match_to_dict(match: PromptMatch | None) -> dict[str, str] | None:
    if match is None:
        return None
    return {
        "matched_prompt_en": match.matched_prompt_en,
        "matched_prompt_es": match.matched_prompt_es,
        "contrast_prompt_en": match.contrast_prompt_en,
        "contrast_prompt_es": match.contrast_prompt_es,
        "contrast_kind": match.contrast_kind,
    }


def build_prompt_match(
    logits: np.ndarray,
    texts: tuple[str, ...],
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    safe_idx: np.ndarray,
) -> PromptMatch:
    pos_logits = logits[pos_idx]
    best_pos_local = int(np.argmax(pos_logits))
    matched_en = texts[int(pos_idx[best_pos_local])]

    safe_logits = logits[safe_idx]
    best_safe_local = int(np.argmax(safe_logits))
    best_safe_val = float(safe_logits[best_safe_local])
    contrast_en = texts[int(safe_idx[best_safe_local])]
    contrast_kind = "safe"

    if len(neg_idx):
        neg_logits = logits[neg_idx]
        best_neg_local = int(np.argmax(neg_logits))
        best_neg_val = float(neg_logits[best_neg_local])
        if best_neg_val > best_safe_val:
            contrast_en = texts[int(neg_idx[best_neg_local])]
            contrast_kind = "negative"

    return PromptMatch(
        matched_prompt_en=matched_en,
        matched_prompt_es=prompt_to_es(matched_en),
        contrast_prompt_en=contrast_en,
        contrast_prompt_es=prompt_to_es(contrast_en),
        contrast_kind=contrast_kind,
    )