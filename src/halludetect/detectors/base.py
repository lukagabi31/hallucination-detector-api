"""Common detector interface and claim extraction."""

from __future__ import annotations

import re
from typing import Protocol

from ..text import Span, content_tokens, numbers, split_sentences
from ..types import Report, SentenceResult

# Sentences that carry no factual claim: questions, offers, greetings and sign-offs.
_FILLER = re.compile(
    r"^(?:sure|of course|certainly|great question|thanks?|thank you|hope (?:this|that) helps|i hope|let me know"
    r"|feel free|please (?:let|feel|contact)|is there anything|happy to help|here(?:'s| is| are) (?:a|an|the|what|some)"
    r"|გმადლობ|იმედი მაქვს|თუ გაქვს)\b",
    re.I,
)


def is_claim(sentence: str) -> bool:
    s = sentence.strip()
    if not s or s.endswith("?") or _FILLER.match(s):
        return False
    return bool(content_tokens(s) or numbers(s))


class Detector(Protocol):
    name: str
    default_threshold: float | None

    def check(self, claims: list[Span], sources: list[str], threshold: float | None) -> list[SentenceResult]: ...


def skipped(i: int, span: Span) -> SentenceResult:
    return SentenceResult(i, span.text, span.start, span.end, "skipped", 0.0, reasons=["not a factual claim"])


def detect(
    detector: Detector,
    sources: list[str],
    answer: str | None = None,
    claims: list[str] | None = None,
    threshold: float | None = None,
) -> Report:
    """Run a detector on an answer (split into sentences here) or on a list of pre-split claims."""
    if (answer is None) == (claims is None):
        raise ValueError("pass exactly one of `answer` or `claims`")
    if answer is not None:
        spans = split_sentences(answer)
    else:
        spans = [Span(c, None, None) for c in claims]  # type: ignore[arg-type]
    sources = [s for s in sources if s and s.strip()]
    if not sources:
        raise ValueError("at least one non-empty source is required")
    thr = detector.default_threshold if threshold is None else threshold
    to_check = [(i, sp) for i, sp in enumerate(spans) if is_claim(sp.text)]
    checked = detector.check([sp for _, sp in to_check], sources, thr) if to_check else []
    results: list[SentenceResult] = [skipped(i, sp) for i, sp in enumerate(spans)]
    for (i, _), res in zip(to_check, checked, strict=True):
        res.index = i
        results[i] = res
    return Report(detector.name, results, thr)
