"""Command line: `halludetect serve | check | eval | detectors`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .detectors import detect, get_detector, list_detectors
from .evaluate import load_dataset, markdown, score, sweep

COLORS = {"supported": "\033[32m", "unsupported": "\033[33m", "contradicted": "\033[31m", "skipped": "\033[90m"}


def _read(value: str) -> str:
    """A literal string, a path to a file, or '-' for stdin."""
    if value == "-":
        return sys.stdin.read()
    p = Path(value)
    return p.read_text(encoding="utf-8") if p.is_file() else value


def cmd_check(args: argparse.Namespace) -> int:
    report = detect(get_detector(args.detector), [_read(s) for s in args.source], answer=_read(args.answer),
                    threshold=args.threshold)  # fmt: skip
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        color = sys.stdout.isatty()
        for s in report.sentences:
            tag = s.label.upper() if s.label != "skipped" else "-"
            line = f"[{tag:12}] {s.text}"
            if s.reasons and s.label != "skipped":
                line += f"\n               {'; '.join(s.reasons)}"
            print(f"{COLORS[s.label]}{line}\033[0m" if color else line)
        summ = report.summary
        print(f"\n{summ['verdict'].upper()}: {summ['unsupported'] + summ['contradicted']} of {summ['checked']} "
              f"sentences not supported (detector: {report.detector})")  # fmt: skip
    return 1 if args.fail_on_hallucination and report.summary["verdict"] == "fail" else 0


def cmd_eval(args: argparse.Namespace) -> int:
    datasets = {Path(p).stem: load_dataset(p) for p in args.datasets}
    if args.sweep:
        det = get_detector(args.detectors[0])
        thresholds = [round(0.3 + 0.05 * i, 2) for i in range(11)]
        for name, cases in datasets.items():
            print(f"{name}: {det.name}")
            for m in sweep(det, cases, thresholds):
                d = m.as_dict()
                print(f"  threshold {m.threshold:.2f}  P {d['precision']:.2f}  R {d['recall']:.2f}  F1 {d['f1']:.2f}")
        return 0
    results = {name: [score(get_detector(d), cases) for d in args.detectors] for name, cases in datasets.items()}
    for name, metrics in results.items():
        for m in metrics:
            print(name, json.dumps(m.as_dict()))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.md").write_text(markdown(results), encoding="utf-8")
        (out / "results.json").write_text(
            json.dumps({n: [m.as_dict() for m in ms] for n, ms in results.items()}, indent=2), encoding="utf-8"
        )
        print(f"wrote {out / 'results.md'}")
    if args.min_f1 is not None:
        gate = results[Path(args.datasets[-1]).stem][0]
        if gate.f1 < args.min_f1:
            print(f"GATE FAILED: {gate.detector} F1 {gate.f1:.3f} < {args.min_f1}", file=sys.stderr)
            return 1
        print(f"gate passed: {gate.detector} F1 {gate.f1:.3f} >= {args.min_f1}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("halludetect.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="halludetect", description="Find unsupported sentences in AI answers.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="check one answer against sources")
    c.add_argument("--answer", required=True, help="text, file path, or - for stdin")
    c.add_argument("--source", action="append", required=True, help="text or file path; repeat for more")
    c.add_argument("--detector", default="heuristic")
    c.add_argument("--threshold", type=float)
    c.add_argument("--json", action="store_true")
    c.add_argument("--fail-on-hallucination", action="store_true", help="exit 1 if anything is unsupported")
    c.set_defaults(func=cmd_check)

    e = sub.add_parser("eval", help="measure detectors on labelled datasets")
    e.add_argument("datasets", nargs="+")
    e.add_argument("--detectors", nargs="+", default=["heuristic", "overlap"])
    e.add_argument("--out", help="folder for results.md and results.json")
    e.add_argument("--sweep", action="store_true", help="print P/R/F1 for thresholds 0.30..0.80 (first detector)")
    e.add_argument("--min-f1", type=float, help="exit 1 if the first detector's F1 on the last dataset is lower")
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    d = sub.add_parser("detectors", help="list detectors and whether they can run here")
    d.set_defaults(func=lambda a: print(json.dumps(list_detectors(), indent=2)) or 0)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
