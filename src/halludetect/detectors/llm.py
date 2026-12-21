"""LLM-as-judge detector.

The claims are numbered and sent to a model together with the sources. The model returns one verdict per
claim with a short quote from the sources. The quote is located in the sources to give character offsets;
if the model's quote cannot be found, the retrieval's best passage is used instead and a reason says so.

Providers (set HALLU_LLM to choose, e.g. `openai:gpt-4o-mini`):
  openai:<model>     OPENAI_API_KEY      (OPENAI_BASE_URL for any OpenAI-compatible server)
  anthropic:<model>  ANTHROPIC_API_KEY
  gemini:<model>     GEMINI_API_KEY
  ollama:<model>     local Ollama, no key (OLLAMA_HOST, default http://localhost:11434)
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from ..retrieval import SourceIndex, to_evidence
from ..text import Span
from ..types import Evidence, SentenceResult

SYSTEM = (
    "You are a strict fact-checker. You decide whether each numbered CLAIM is supported by the SOURCES and "
    "nothing else. Do not use outside knowledge: a claim that is true in the world but absent from the "
    "SOURCES is 'unsupported'."
)
PROMPT = """SOURCES:
{sources}

CLAIMS:
{claims}

For every claim answer with one label:
- "supported": the SOURCES state it or it follows directly from them (paraphrases count)
- "contradicted": the SOURCES state something incompatible with it
- "unsupported": the SOURCES say nothing that settles it

Return ONLY a JSON array, one object per claim, in order:
[{{"id": 1, "label": "supported|contradicted|unsupported", "quote": "shortest exact quote from the SOURCES \
that decides it, or empty", "reason": "one short sentence"}}]"""

Transport = Callable[[str, dict[str, str], dict], dict]


class LLMError(RuntimeError):
    pass


def _post_json(url: str, headers: dict[str, str], body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers}
    )
    timeout = float(os.environ.get("HALLU_LLM_TIMEOUT", "60"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed provider endpoints
        return json.loads(resp.read().decode())


def _key(var: str) -> str:
    key = os.environ.get(var)
    if not key:
        raise LLMError(f"set {var} to use this provider")
    return key


def complete(spec: str, system: str, prompt: str, transport: Transport = _post_json) -> str:
    vendor, _, model = spec.partition(":")
    if not model:
        raise LLMError(f"model spec must look like 'vendor:model', got {spec!r}")
    if vendor in ("openai", "ollama"):
        if vendor == "openai":
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            headers = {"Authorization": f"Bearer {_key('OPENAI_API_KEY')}"}
        else:
            base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/v1"
            headers = {}
        data = transport(
            f"{base}/chat/completions",
            headers,
            {
                "model": model,
                "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
        )
        return data["choices"][0]["message"]["content"]
    if vendor == "anthropic":
        data = transport(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"},
            {
                "model": model,
                "max_tokens": 2048,
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        return "".join(b.get("text", "") for b in data["content"])
    if vendor == "gemini":
        data = transport(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": _key("GEMINI_API_KEY")},
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
            },
        )
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    raise LLMError(f"unknown vendor {vendor!r} (use openai, anthropic, gemini or ollama)")


def parse_verdicts(text: str, n: int) -> list[dict]:
    """Extract the JSON array from a model reply; tolerate code fences and prose around it."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise LLMError("the model did not return a JSON array")
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise LLMError(f"the model returned invalid JSON: {exc}") from exc
    by_id: dict[int, dict] = {}
    for pos, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        try:
            cid = int(item.get("id", pos))
        except (TypeError, ValueError):
            cid = pos
        label = str(item.get("label", "")).strip().lower()
        if label not in ("supported", "contradicted", "unsupported"):
            label = "unsupported"
        by_id[cid] = {"label": label, "quote": str(item.get("quote") or ""), "reason": str(item.get("reason") or "")}
    missing = [i for i in range(1, n + 1) if i not in by_id]
    if missing:
        raise LLMError(f"the model gave no verdict for claims {missing}")
    return [by_id[i] for i in range(1, n + 1)]


def locate(quote: str, sources: list[str]) -> Evidence | None:
    q = quote.strip().strip('"').strip()
    if len(q) < 4:
        return None
    for si, src in enumerate(sources):
        pos = src.lower().find(q.lower())
        if pos >= 0:
            return Evidence(si, src[pos : pos + len(q)], pos, pos + len(q), 1.0)
    return None


@dataclass
class LLMDetector:
    model: str = ""
    name: str = "llm"
    default_threshold: float | None = None
    transport: Transport = _post_json

    def __post_init__(self) -> None:
        self.model = self.model or os.environ.get("HALLU_LLM", "")

    def available(self) -> bool:
        return bool(self.model)

    def check(self, claims: list[Span], sources: list[str], threshold: float | None) -> list[SentenceResult]:
        if not self.model:
            raise LLMError("set HALLU_LLM, e.g. HALLU_LLM=openai:gpt-4o-mini")
        src_block = "\n\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sources))
        claim_block = "\n".join(f"{i + 1}. {c.text}" for i, c in enumerate(claims))
        reply = complete(self.model, SYSTEM, PROMPT.format(sources=src_block, claims=claim_block), self.transport)
        verdicts = parse_verdicts(reply, len(claims))
        index = SourceIndex(sources)
        out = []
        for i, (span, v) in enumerate(zip(claims, verdicts, strict=True)):
            reasons = [v["reason"]] if v["reason"] and v["label"] != "supported" else []
            evidence = locate(v["quote"], sources)
            if evidence is None:
                window, score = index.best(span.text)[0]
                evidence = to_evidence(window, score)
                if v["quote"]:
                    reasons.append("model's quote not found in sources; showing closest passage")
            score = {"supported": 0.0, "unsupported": 0.75, "contradicted": 1.0}[v["label"]]
            out.append(SentenceResult(i, span.text, span.start, span.end, v["label"], score, None, reasons, evidence))
        return out
