import pytest
from fastapi.testclient import TestClient

from halludetect.api import app

client = TestClient(app)
SOURCE = "The guesthouse has 12 rooms. Pets are not allowed. Breakfast is included."


def test_health_and_demo():
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200 and "Hallucination Detector" in page.text


def test_detectors_listing():
    names = {d["name"]: d["available"] for d in client.get("/v1/detectors").json()}
    assert names["heuristic"] and names["overlap"] and names["llm"] is False


def test_detect_answer():
    answer = "The guesthouse has 15 rooms. Breakfast is included."
    r = client.post("/v1/detect", json={"answer": answer, "sources": [SOURCE]})
    assert r.status_code == 200
    body = r.json()
    assert body["detector"] == "heuristic"
    assert body["summary"]["verdict"] == "fail" and body["summary"]["contradicted"] == 1
    first = body["sentences"][0]
    assert answer[first["start"] : first["end"]] == first["text"]
    assert first["evidence"]["text"] == "The guesthouse has 12 rooms."
    assert body["latency_ms"] >= 0


def test_detect_claims_and_threshold():
    r = client.post(
        "/v1/detect",
        json={"claims": ["Pets are not allowed."], "sources": [SOURCE], "detector": "overlap", "threshold": 0.3},
    )
    assert r.status_code == 200
    assert r.json()["threshold"] == 0.3 and r.json()["sentences"][0]["start"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"sources": [SOURCE]},
        {"answer": "x", "claims": ["x"], "sources": [SOURCE]},
        {"answer": "   ", "sources": [SOURCE]},
        {"answer": "Pets are allowed.", "sources": []},
        {"answer": "Pets are allowed.", "sources": ["  "]},
        {"answer": "Pets are allowed.", "sources": [SOURCE], "detector": "magic"},
        {"answer": "Pets are allowed.", "sources": [SOURCE], "threshold": 1.5},
        {"answer": "x" * 20_001, "sources": [SOURCE]},
        {"answer": "Pets are allowed.", "sources": ["y" * 50_001]},
    ],
)
def test_bad_requests_are_422(payload):
    assert client.post("/v1/detect", json=payload).status_code == 422


def test_llm_not_configured_is_502():
    r = client.post("/v1/detect", json={"answer": "Pets are allowed.", "sources": [SOURCE], "detector": "llm"})
    assert r.status_code == 502 and "HALLU_LLM" in r.json()["detail"]


def test_api_key(monkeypatch):
    monkeypatch.setenv("HALLU_API_KEY", "secret")
    payload = {"answer": "Pets are allowed.", "sources": [SOURCE]}
    assert client.post("/v1/detect", json=payload).status_code == 401
    assert client.post("/v1/detect", json=payload, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.post("/v1/detect", json=payload, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200  # probes stay open


def test_default_detector_from_env(monkeypatch):
    monkeypatch.setenv("HALLU_DEFAULT_DETECTOR", "overlap")
    r = client.post("/v1/detect", json={"answer": "Pets are not allowed.", "sources": [SOURCE]})
    assert r.json()["detector"] == "overlap"
