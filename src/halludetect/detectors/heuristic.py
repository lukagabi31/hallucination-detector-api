"""Offline detectors: a plain word-overlap baseline and a rule-augmented heuristic.

Both run in milliseconds, need no model and no network, and explain every decision. They are the default
so the API works out of the box and so CI can measure them on every push.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..retrieval import SourceIndex, to_evidence
from ..text import Span, antonym_conflicts, capitalised_terms, content_tokens, negated, numbers
from ..types import SentenceResult


@dataclass
class OverlapDetector:
    """Baseline: a claim is supported when enough of its content words appear in one source passage.

    This is the grounding check from llm-eval-harness, with IDF weighting. It catches invented facts that
    use new words, and it misses everything that reuses the source's words with a different meaning.
    """

    name: str = "overlap"
    default_threshold: float | None = 0.8

    def check(self, claims: list[Span], sources: list[str], threshold: float | None) -> list[SentenceResult]:
        thr = self.default_threshold if threshold is None else threshold
        index = SourceIndex(sources)
        out = []
        for i, span in enumerate(claims):
            window, score = index.best(span.text)[0]
            label = "supported" if score >= thr else "unsupported"
            reasons = [] if label == "supported" else [f"only {score:.0%} of the claim's key words are in the sources"]
            out.append(
                SentenceResult(
                    i, span.text, span.start, span.end, label, round(1 - score, 3), round(score, 3), reasons,
                    to_evidence(window, score),
                )
            )  # fmt: skip
        return out


@dataclass
class HeuristicDetector:
    """Word overlap plus four rules that catch the most common factual slips:

    1. Numbers, dates and times in the claim must appear in the sources. A different number in the best
       matching sentence is a contradiction ("15 rooms" vs "12 rooms").
    2. Polarity: a claim that matches a sentence well but flips its negation contradicts it.
    3. Antonyms: "allowed" where the source says "prohibited", "before" where it says "after".
    4. Names and acronyms that never appear in the sources are unsupported.
    """

    name: str = "heuristic"
    default_threshold: float | None = 0.45
    conflict_min_support: float = 0.5

    def check(self, claims: list[Span], sources: list[str], threshold: float | None) -> list[SentenceResult]:
        thr = self.default_threshold if threshold is None else threshold
        index = SourceIndex(sources)
        source_numbers = set().union(*(numbers(s) for s in sources))
        out = []
        for i, span in enumerate(claims):
            out.append(self._one(i, span, index, source_numbers, thr))
        return out

    def _one(self, i: int, span: Span, index: SourceIndex, source_numbers: set[str], thr: float) -> SentenceResult:
        claim = span.text
        window, support = index.best(claim)[0]
        sentence = index.best_sentence(claim, window)
        contradictions: list[str] = []
        gaps: list[str] = []

        # 1. numbers
        claim_nums = numbers(claim)
        missing = sorted(claim_nums - source_numbers)
        if missing:
            near = sorted(numbers(sentence.text) - claim_nums)
            if near and support >= self.conflict_min_support:
                contradictions.append(
                    f"number conflict: claim says {', '.join(missing)}, source says {', '.join(near)}"
                )
            else:
                gaps.append(f"number not in sources: {', '.join(missing)}")
        elif claim_nums and support >= self.conflict_min_support:
            # Every number exists somewhere, but does the best matching sentence use a different one?
            near_nums = numbers(sentence.text)
            if near_nums and not claim_nums & near_nums:
                contradictions.append(
                    f"number conflict: claim says {', '.join(sorted(claim_nums))}, "
                    f"source says {', '.join(sorted(near_nums))}"
                )

        # 2. negation flip, judged against the single best sentence
        if support >= self.conflict_min_support and content_tokens(claim):
            if negated(claim) != negated(sentence.text):
                which = "the source negates it" if negated(sentence.text) else "the claim negates the source"
                contradictions.append(f"polarity flip: {which}")

        # 3. antonyms
        if support >= self.conflict_min_support:
            for a, b in antonym_conflicts(claim, sentence.text):
                contradictions.append(f"antonym: claim says '{a}', source says '{b}'")

        # 4. unknown names
        unknown = index.unknown_terms(capitalised_terms(claim))
        if unknown:
            gaps.append(f"names not in sources: {', '.join(unknown)}")

        if support < thr:
            gaps.append(f"only {support:.0%} of the claim's key words are in the sources")

        if contradictions:
            label, score = "contradicted", max(0.85, 1 - support / 2)
        elif gaps:
            label, score = "unsupported", max(0.6, 1 - support)
        else:
            label, score = "supported", min(0.4, 1 - support)
        return SentenceResult(
            i, claim, span.start, span.end, label, round(score, 3), round(support, 3), contradictions + gaps,
            to_evidence(sentence if label == "contradicted" else window, support),
        )  # fmt: skip
