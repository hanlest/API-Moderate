"""Result types returned by `openmoderate.Moderator`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from openmoderate.explain_es import label_reason_es_detailed, moderation_summary_es


@dataclass(frozen=True)
class Label:
    """A single moderation label with its confidence score in ``[0, 1]``."""

    name: str
    confidence: float
    parent: str | None = None
    threshold: float | None = None
    matched_prompt_en: str | None = None
    matched_prompt_es: str | None = None
    contrast_prompt_en: str | None = None
    contrast_prompt_es: str | None = None
    contrast_kind: str | None = None
    visible_text: str | None = None

    @property
    def flagged(self) -> bool:
        return self.threshold is not None and self.confidence >= self.threshold


@dataclass
class ModerationResult:
    """Outcome of analysing one image.

    ``labels`` holds a score for every configured category (sorted by confidence),
    ``violations`` holds only the labels whose score crossed their threshold.
    """

    labels: list[Label] = field(default_factory=list)
    source: str | None = None

    @property
    def violations(self) -> list[Label]:
        return [label for label in self.labels if label.flagged]

    @property
    def is_safe(self) -> bool:
        return not self.violations

    def score(self, name: str) -> float:
        for label in self.labels:
            if label.name == name:
                return label.confidence
        raise KeyError(name)

    def _label_dict(self, label: Label) -> dict[str, Any]:
        out = asdict(label)
        if label.matched_prompt_en:
            out["match"] = {
                "matched_prompt_en": label.matched_prompt_en,
                "matched_prompt_es": label.matched_prompt_es,
                "contrast_prompt_en": label.contrast_prompt_en,
                "contrast_prompt_es": label.contrast_prompt_es,
                "contrast_kind": label.contrast_kind,
            }
        if label.visible_text:
            out["visible_text"] = label.visible_text
        if label.flagged:
            out["reason_es"] = label_reason_es_detailed(label)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "is_safe": self.is_safe,
            "summary_es": moderation_summary_es(
                is_safe=self.is_safe, violation_labels=self.violations
            ),
            "violations": [self._label_dict(v) for v in self.violations],
            "labels": [self._label_dict(label) for label in self.labels],
        }

    def __repr__(self) -> str:
        names = ", ".join(f"{v.name}={v.confidence:.2f}" for v in self.violations)
        return f"ModerationResult(is_safe={self.is_safe}, violations=[{names}])"
