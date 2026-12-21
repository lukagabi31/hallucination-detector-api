"""Data types shared by the detectors, the API and the evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Label = Literal["supported", "unsupported", "contradicted", "skipped"]
HALLUCINATED = ("unsupported", "contradicted")


@dataclass
class Evidence:
    source_index: int
    text: str
    start: int
    end: int
    score: float = 0.0


@dataclass
class SentenceResult:
    index: int
    text: str
    start: int | None
    end: int | None
    label: Label
    hallucination_score: float
    support: float | None = None
    reasons: list[str] = field(default_factory=list)
    evidence: Evidence | None = None

    @property
    def hallucinated(self) -> bool:
        return self.label in HALLUCINATED


@dataclass
class Report:
    detector: str
    sentences: list[SentenceResult]
    threshold: float | None = None

    @property
    def summary(self) -> dict:
        checked = [s for s in self.sentences if s.label != "skipped"]
        counts = {k: sum(s.label == k for s in self.sentences) for k in ("supported", "unsupported", "contradicted")}
        counts["skipped"] = len(self.sentences) - len(checked)
        bad = counts["unsupported"] + counts["contradicted"]
        return {
            "sentences": len(self.sentences),
            "checked": len(checked),
            **counts,
            "hallucination_rate": round(bad / len(checked), 3) if checked else 0.0,
            "max_hallucination_score": max((s.hallucination_score for s in checked), default=0.0),
            "verdict": "fail" if bad else "pass",
        }

    def to_dict(self) -> dict:
        return {
            "detector": self.detector,
            "threshold": self.threshold,
            "summary": self.summary,
            "sentences": [asdict(s) for s in self.sentences],
        }
