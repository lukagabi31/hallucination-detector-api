"""Detector registry."""

from __future__ import annotations

from .base import Detector, detect, is_claim
from .heuristic import HeuristicDetector, OverlapDetector
from .llm import LLMDetector, LLMError
from .nli import NLIDetector, NLIUnavailable

__all__ = [
    "Detector",
    "HeuristicDetector",
    "LLMDetector",
    "LLMError",
    "NLIDetector",
    "NLIUnavailable",
    "OverlapDetector",
    "detect",
    "get_detector",
    "is_claim",
    "list_detectors",
]

DESCRIPTIONS = {
    "heuristic": "Word overlap plus number, negation, antonym and unknown-name rules. Offline, milliseconds.",
    "overlap": "Baseline: IDF-weighted word overlap only. Offline.",
    "nli": "Cross-encoder NLI model on the best matching passages. Needs the [nli] extra; runs locally on CPU.",
    "llm": "LLM judge (OpenAI, Anthropic, Gemini or Ollama). Needs HALLU_LLM and an API key.",
}

_CACHE: dict[str, Detector] = {}


def get_detector(name: str) -> Detector:
    if name not in DESCRIPTIONS:
        raise KeyError(f"unknown detector {name!r}; choose from {', '.join(DESCRIPTIONS)}")
    if name not in _CACHE:  # the NLI model is loaded once per process
        factory = {"heuristic": HeuristicDetector, "overlap": OverlapDetector, "nli": NLIDetector, "llm": LLMDetector}
        _CACHE[name] = factory[name]()
    return _CACHE[name]


def list_detectors() -> list[dict]:
    ready = {
        "heuristic": True,
        "overlap": True,
        "nli": NLIDetector.available(),
        "llm": LLMDetector().available(),
    }
    return [{"name": n, "available": ready[n], "description": d} for n, d in DESCRIPTIONS.items()]
