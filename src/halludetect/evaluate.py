"""Measure detectors on a labelled dataset (data/*.yaml).

The positive class is "hallucinated" (unsupported or contradicted). Precision answers "when the detector
flags a sentence, how often is it really unsupported?"; recall answers "how many unsupported sentences does
it catch?". Results are also broken down by sentence type so it is clear *which* mistakes a detector sees.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .detectors import Detector, detect
from .types import HALLUCINATED


@dataclass
class Claim:
    text: str
    label: str
    type: str


@dataclass
class Case:
    id: str
    lang: str
    domain: str
    sources: list[str]
    claims: list[Claim]


def load_dataset(path: str | Path) -> list[Case]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cases = []
    for c in data["cases"]:
        claims = [Claim(x["text"], x["label"], x.get("type", "")) for x in c["claims"]]
        for cl in claims:
            if cl.label not in ("supported", "unsupported", "contradicted"):
                raise ValueError(f"{c['id']}: bad label {cl.label!r}")
        cases.append(Case(c["id"], c.get("lang", "en"), c.get("domain", ""), c["sources"], claims))
    return cases


@dataclass
class Prediction:
    case: str
    lang: str
    claim: Claim
    predicted: str
    score: float
    reasons: list[str]


@dataclass
class Metrics:
    detector: str
    threshold: float | None
    n: int
    tp: int
    fp: int
    fn: int
    tn: int
    exact: int
    latency_ms: float
    by_type: dict[str, tuple[int, int]] = field(default_factory=dict)  # type -> (correct, total)
    by_lang: dict[str, tuple[int, int]] = field(default_factory=dict)
    errors: list[Prediction] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else 0.0

    def as_dict(self) -> dict:
        return {
            "detector": self.detector,
            "threshold": self.threshold,
            "sentences": self.n,
            "precision": round(self.precision, 3),
            "recall": round(self.recall, 3),
            "f1": round(self.f1, 3),
            "accuracy": round(self.accuracy, 3),
            "three_way_accuracy": round(self.exact / self.n, 3) if self.n else 0.0,
            "latency_ms_per_case": round(self.latency_ms, 2),
        }


def predict(detector: Detector, cases: list[Case], threshold: float | None = None) -> tuple[list[Prediction], float]:
    preds, elapsed = [], 0.0
    if cases:  # warm-up, so one-time model loading is not counted as latency
        detect(detector, cases[0].sources, claims=[c.text for c in cases[0].claims[:1]], threshold=threshold)
    for case in cases:
        t0 = time.perf_counter()
        report = detect(detector, case.sources, claims=[c.text for c in case.claims], threshold=threshold)
        elapsed += time.perf_counter() - t0
        for claim, res in zip(case.claims, report.sentences, strict=True):
            preds.append(Prediction(case.id, case.lang, claim, res.label, res.hallucination_score, res.reasons))
    return preds, elapsed * 1000 / max(len(cases), 1)


def score(detector: Detector, cases: list[Case], threshold: float | None = None) -> Metrics:
    preds, latency = predict(detector, cases, threshold)
    tp = fp = fn = tn = exact = 0
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    errors = []
    for p in preds:
        gold = p.claim.label in HALLUCINATED
        pred = p.predicted in HALLUCINATED
        tp += gold and pred
        fp += pred and not gold
        fn += gold and not pred
        tn += not gold and not pred
        exact += p.predicted == p.claim.label
        ok = gold == pred
        for bucket, key in ((by_type, p.claim.type), (by_lang, p.lang)):
            bucket[key][0] += ok
            bucket[key][1] += 1
        if not ok:
            errors.append(p)
    thr = detector.default_threshold if threshold is None else threshold
    return Metrics(
        detector.name, thr, len(preds), tp, fp, fn, tn, exact, latency,
        {k: (v[0], v[1]) for k, v in sorted(by_type.items())},
        {k: (v[0], v[1]) for k, v in sorted(by_lang.items())},
        errors,
    )  # fmt: skip


def sweep(detector: Detector, cases: list[Case], thresholds: list[float]) -> list[Metrics]:
    return [score(detector, cases, t) for t in thresholds]


def markdown(results: dict[str, list[Metrics]]) -> str:
    """results: dataset name -> metrics per detector."""
    lines = ["# Evaluation results", ""]
    for dataset, metrics in results.items():
        lines += [f"## {dataset}", ""]
        lines += [
            "| detector | threshold | sentences | precision | recall | F1 | accuracy | 3-way acc. | ms / case |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in metrics:
            d = m.as_dict()
            thr = "-" if m.threshold is None else f"{m.threshold:.2f}"
            lines.append(
                f"| {m.detector} | {thr} | {m.n} | {d['precision']:.2f} | {d['recall']:.2f} | {d['f1']:.2f} "
                f"| {d['accuracy']:.2f} | {d['three_way_accuracy']:.2f} | {d['latency_ms_per_case']:.1f} |"
            )
        types = sorted({t for m in metrics for t in m.by_type})
        lines += ["", "Correct hallucinated/supported decisions by sentence type:", ""]
        lines += ["| type | " + " | ".join(m.detector for m in metrics) + " |"]
        lines += ["|---|" + "---:|" * len(metrics)]
        for t in types:
            cells = []
            for m in metrics:
                ok, total = m.by_type.get(t, (0, 0))
                cells.append(f"{ok}/{total}")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        langs = sorted({lg for m in metrics for lg in m.by_lang})
        lines += ["", "| language | " + " | ".join(m.detector for m in metrics) + " |"]
        lines += ["|---|" + "---:|" * len(metrics)]
        for lg in langs:
            lines.append(f"| {lg} | " + " | ".join("{}/{}".format(*m.by_lang.get(lg, (0, 0))) for m in metrics) + " |")
        for m in metrics:
            if not m.errors:
                continue
            lines += ["", f"<details><summary>{m.detector}: {len(m.errors)} mistakes</summary>", ""]
            lines += ["| case | sentence | gold | predicted | why |", "|---|---|---|---|---|"]
            for e in m.errors:
                why = "; ".join(e.reasons).replace("|", "/") or "-"
                lines.append(f"| {e.case} | {e.claim.text} | {e.claim.label} | {e.predicted} | {why} |")
            lines += ["", "</details>"]
        lines.append("")
    return "\n".join(lines)
