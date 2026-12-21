"""Find the passage of the sources that best matches a claim.

Sources are cut into windows of one and two consecutive sentences, so a claim that combines two adjacent
sentences can still be matched. Windows are ranked by IDF-weighted recall: the share of the claim's
content words (weighted by rarity across the sources) that the window contains. Rare words such as names,
places and technical terms count more than common ones.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .text import STOPWORDS, content_tokens, split_sentences, support_tokens, token_match, tokens
from .types import Evidence


@dataclass
class Window:
    source_index: int
    text: str
    start: int
    end: int
    vocab: set[str]


class SourceIndex:
    def __init__(self, sources: list[str], max_window: int = 2):
        self.sources = sources
        self.sentences: list[Window] = []
        self.windows: list[Window] = []
        for si, src in enumerate(sources):
            spans = split_sentences(src)
            for i, sp in enumerate(spans):
                self.sentences.append(Window(si, sp.text, sp.start, sp.end, set(support_tokens(sp.text))))
                for size in range(1, max_window + 1):
                    if i + size > len(spans):
                        break
                    s, e = spans[i].start, spans[i + size - 1].end
                    text = src[s:e]
                    self.windows.append(Window(si, text, s, e, set(support_tokens(text))))
        df: Counter[str] = Counter()
        for w in self.sentences:
            df.update(w.vocab)
        n = max(len(self.sentences), 1)
        self._idf = {t: math.log(1 + n / c) for t, c in df.items()}
        self._unseen_idf = math.log(1 + n)  # a word that never appears in the sources is maximally rare
        self.vocab: set[str] = set().union(*(w.vocab for w in self.sentences)) if self.sentences else set()
        self.raw_tokens: set[str] = {t for s in sources for t in tokens(s)}

    def idf(self, tok: str) -> float:
        return self._idf.get(tok, self._unseen_idf)

    def support(self, claim_tokens: list[str], vocab: set[str]) -> float:
        toks = set(claim_tokens)
        if not toks:
            return 1.0
        total = sum(self.idf(t) for t in toks)
        hit = sum(self.idf(t) for t in toks if token_match(t, vocab))
        return hit / total

    def best(self, claim: str, k: int = 1) -> list[tuple[Window, float]]:
        toks = support_tokens(claim)
        scored = [(w, self.support(toks, w.vocab)) for w in self.windows]
        # Prefer the shorter window on ties: it is the more precise citation.
        scored.sort(key=lambda x: (-x[1], len(x[0].text)))
        return scored[:k]

    def best_sentence(self, claim: str, within: Window) -> Window:
        """The single sentence inside a window that best matches the claim."""
        toks = support_tokens(claim)
        inside = [s for s in self.sentences if s.source_index == within.source_index and within.start <= s.start]
        inside = [s for s in inside if s.end <= within.end] or [within]
        return max(inside, key=lambda s: self.support(toks, s.vocab))

    def unknown_terms(self, terms: list[str]) -> list[str]:
        """Terms whose stems never appear anywhere in the sources."""
        out = []
        for term in terms:
            # Acronyms such as "US" or "IT" are stopwords in lower case, so check them as written.
            if term.isupper() and term.lower() in STOPWORDS:
                if term.lower() not in self.raw_tokens:
                    out.append(term)
                continue
            toks = content_tokens(term)
            if toks and not all(token_match(t, self.vocab) for t in toks):
                out.append(term)
        return out


def to_evidence(window: Window, score: float) -> Evidence:
    return Evidence(window.source_index, window.text, window.start, window.end, round(score, 3))
