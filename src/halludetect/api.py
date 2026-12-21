"""HTTP API.

    POST /v1/detect      check an answer (or a list of claims) against sources
    GET  /v1/detectors   which detectors this server can run
    GET  /health         liveness probe for Docker and load balancers
    GET  /               small demo page that highlights the answer
    GET  /docs           interactive OpenAPI docs (FastAPI)

Set HALLU_API_KEY to require an `X-API-Key` header on /v1 routes.
"""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from . import __version__
from .detectors import LLMError, NLIUnavailable, detect, get_detector, list_detectors

MAX_ANSWER_CHARS = 20_000
MAX_SOURCE_CHARS = 50_000
MAX_TOTAL_SOURCE_CHARS = 200_000

DetectorName = Literal["heuristic", "overlap", "nli", "llm"]


class DetectRequest(BaseModel):
    answer: str | None = Field(None, max_length=MAX_ANSWER_CHARS, description="The AI answer to check.")
    claims: list[str] | None = Field(
        None, max_length=200, description="Alternatively, claims that are already split into sentences."
    )
    sources: list[str] = Field(
        ..., min_length=1, max_length=20, description="The documents the answer should be based on."
    )
    detector: DetectorName | None = Field(None, description="Defaults to HALLU_DEFAULT_DETECTOR or 'heuristic'.")
    threshold: float | None = Field(None, ge=0, le=1, description="Support threshold; detector default if empty.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "answer": "Check-in starts at 2 pm. The guesthouse has 15 rooms. Pets are welcome.",
                    "sources": ["Check-in is from 14:00 to 22:00. The guesthouse has 12 rooms. Pets are not allowed."],
                    "detector": "heuristic",
                }
            ]
        }
    }

    @model_validator(mode="after")
    def _check(self) -> DetectRequest:
        if (self.answer is None) == (self.claims is None):
            raise ValueError("send exactly one of 'answer' or 'claims'")
        if self.answer is not None and not self.answer.strip():
            raise ValueError("'answer' is empty")
        if any(len(s) > MAX_SOURCE_CHARS for s in self.sources):
            raise ValueError(f"each source must be at most {MAX_SOURCE_CHARS} characters")
        if sum(len(s) for s in self.sources) > MAX_TOTAL_SOURCE_CHARS:
            raise ValueError(f"sources must total at most {MAX_TOTAL_SOURCE_CHARS} characters")
        if not any(s.strip() for s in self.sources):
            raise ValueError("at least one source must be non-empty")
        return self


class EvidenceOut(BaseModel):
    source_index: int
    text: str
    start: int
    end: int
    score: float


class SentenceOut(BaseModel):
    index: int
    text: str
    start: int | None = Field(None, description="Character offset in the answer (null when claims were sent).")
    end: int | None
    label: Literal["supported", "unsupported", "contradicted", "skipped"]
    hallucination_score: float = Field(..., description="0 = clearly supported, 1 = clearly hallucinated.")
    support: float | None
    reasons: list[str]
    evidence: EvidenceOut | None


class SummaryOut(BaseModel):
    sentences: int
    checked: int
    supported: int
    unsupported: int
    contradicted: int
    skipped: int
    hallucination_rate: float
    max_hallucination_score: float
    verdict: Literal["pass", "fail"]


class DetectResponse(BaseModel):
    detector: str
    threshold: float | None
    summary: SummaryOut
    sentences: list[SentenceOut]
    latency_ms: float


def require_key(x_api_key: str | None = Header(None)) -> None:
    expected = os.environ.get("HALLU_API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


app = FastAPI(
    title="Hallucination Detector API",
    version=__version__,
    description="Send an AI answer and its sources; get back which sentences the sources do not support.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/v1/detectors", dependencies=[Depends(require_key)])
def detectors() -> list[dict]:
    return list_detectors()


@app.post("/v1/detect", response_model=DetectResponse, dependencies=[Depends(require_key)])
def detect_endpoint(req: DetectRequest) -> dict:
    name = req.detector or os.environ.get("HALLU_DEFAULT_DETECTOR", "heuristic")
    try:
        det = get_detector(name)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    t0 = time.perf_counter()
    try:
        report = detect(det, req.sources, answer=req.answer, claims=req.claims, threshold=req.threshold)
    except NLIUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"LLM detector failed: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    out = report.to_dict()
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
