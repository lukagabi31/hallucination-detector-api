"""Natural-language-inference detector.

For each claim the three best matching source passages are found with the same retrieval as the heuristic
detector, and a cross-encoder NLI model scores (passage, claim) as entailment, neutral or contradiction.
Entailed claims are supported, contradicted claims are contradicted, and the rest are unsupported.

Needs the optional extra: `pip install "hallucination-detector-api[nli]"`. The model is downloaded from
Hugging Face on first use and then runs locally on CPU. Set HALLU_NLI_MODEL to use another model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from ..retrieval import SourceIndex, to_evidence
from ..text import Span
from ..types import SentenceResult

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-xsmall"


class NLIUnavailable(RuntimeError):
    pass


@dataclass
class NLIDetector:
    name: str = "nli"
    default_threshold: float | None = 0.5
    model_name: str = field(default_factory=lambda: os.environ.get("HALLU_NLI_MODEL", DEFAULT_MODEL))
    top_k: int = 3
    _model: object = None
    _tokenizer: object = None
    _labels: dict = field(default_factory=dict)

    @staticmethod
    def available() -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise NLIUnavailable('install the extra: pip install "hallucination-detector-api[nli]"') from exc
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
        self._labels = {i: lab.lower() for i, lab in self._model.config.id2label.items()}

    def scores(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Entailment / neutral / contradiction probabilities for (premise, hypothesis) pairs."""
        import torch

        self._load()
        out = []
        for b in range(0, len(pairs), 16):
            batch = pairs[b : b + 16]
            enc = self._tokenizer(  # type: ignore[operator]
                [p for p, _ in batch], [h for _, h in batch], padding=True, truncation=True, return_tensors="pt"
            )
            with torch.no_grad():
                probs = self._model(**enc).logits.softmax(-1).tolist()  # type: ignore[operator]
            for row in probs:
                out.append({self._labels[i]: p for i, p in enumerate(row)})
        return out

    def check(self, claims: list[Span], sources: list[str], threshold: float | None) -> list[SentenceResult]:
        thr = self.default_threshold if threshold is None else threshold
        index = SourceIndex(sources)
        candidates = [index.best(c.text, k=self.top_k) for c in claims]
        pairs = [(w.text, c.text) for c, cands in zip(claims, candidates, strict=True) for w, _ in cands]
        flat = self.scores(pairs)
        out, pos = [], 0
        for i, (span, cands) in enumerate(zip(claims, candidates, strict=True)):
            rows = flat[pos : pos + len(cands)]
            pos += len(cands)
            best_e = max(range(len(rows)), key=lambda j: rows[j].get("entailment", 0))
            best_c = max(range(len(rows)), key=lambda j: rows[j].get("contradiction", 0))
            ent, con = rows[best_e].get("entailment", 0), rows[best_c].get("contradiction", 0)
            if ent >= thr and ent >= con:
                label, j, reasons = "supported", best_e, []
            elif con >= thr:
                label, j, reasons = "contradicted", best_c, [f"NLI contradiction {con:.2f}"]
            else:
                label, j, reasons = "unsupported", best_e, [f"no passage entails the claim (best {ent:.2f})"]
            window, _ = cands[j]
            out.append(
                SentenceResult(
                    i, span.text, span.start, span.end, label, round(1 - ent, 3), round(ent, 3), reasons,
                    to_evidence(window, ent),
                )
            )  # fmt: skip
        return out
