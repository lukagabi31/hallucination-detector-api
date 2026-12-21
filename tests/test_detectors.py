import json

import pytest

from halludetect.detectors import HeuristicDetector, LLMDetector, LLMError, NLIDetector, OverlapDetector, detect
from halludetect.detectors.llm import complete, parse_verdicts

SOURCE = (
    "Mountain Rest Guesthouse is in Mestia. Check-in is from 14:00 to 22:00. The guesthouse has 12 rooms. "
    "Breakfast is included in every room rate. Pets are not allowed."
)


def labels(report):
    return [s.label for s in report.sentences]


def test_heuristic_finds_each_kind_of_error():
    answer = (
        "Check-in starts at 2 pm. The guesthouse has 15 rooms. Pets are allowed. "
        "The guesthouse is next to Rustaveli Avenue. Hope this helps! Anything else?"
    )
    r = detect(HeuristicDetector(), [SOURCE], answer=answer)
    assert labels(r) == ["supported", "contradicted", "contradicted", "unsupported", "skipped", "skipped"]
    rooms = r.sentences[1]
    assert "number conflict" in rooms.reasons[0] and "12" in rooms.reasons[0]
    assert rooms.evidence.text == "The guesthouse has 12 rooms."
    assert SOURCE[rooms.evidence.start : rooms.evidence.end] == rooms.evidence.text
    assert "polarity flip" in r.sentences[2].reasons[0]
    assert "Rustaveli" in r.sentences[3].reasons[0]
    for s in r.sentences:
        assert answer[s.start : s.end] == s.text
    assert r.summary["verdict"] == "fail" and r.summary["checked"] == 4 and r.summary["hallucination_rate"] == 0.75


def test_clean_answer_passes():
    r = detect(HeuristicDetector(), [SOURCE], answer="Breakfast is included. The guesthouse has 12 rooms.")
    assert r.summary["verdict"] == "pass"
    assert all(s.hallucination_score <= 0.4 for s in r.sentences)


def test_number_present_elsewhere_still_conflicts_with_best_passage():
    src = "The API allows 100 requests per minute. The maximum page size is 50 items."
    r = detect(HeuristicDetector(), [src], claims=["The maximum page size is 100 items."])
    assert r.sentences[0].label == "contradicted"


def test_overlap_baseline_misses_negation_flip():
    r = detect(OverlapDetector(), [SOURCE], claims=["Pets are allowed."])
    assert r.sentences[0].label == "supported"  # the known weakness the heuristic detector fixes
    r = detect(HeuristicDetector(), [SOURCE], claims=["Pets are allowed."])
    assert r.sentences[0].label == "contradicted"


def test_multiple_sources_report_source_index():
    r = detect(HeuristicDetector(), ["Nothing relevant here.", SOURCE], claims=["Pets are not allowed."])
    assert r.sentences[0].evidence.source_index == 1


def test_detect_validates_input():
    with pytest.raises(ValueError):
        detect(HeuristicDetector(), [SOURCE])
    with pytest.raises(ValueError):
        detect(HeuristicDetector(), [SOURCE], answer="x", claims=["x"])
    with pytest.raises(ValueError):
        detect(HeuristicDetector(), ["  "], answer="The guesthouse has 12 rooms.")


# ----------------------------------------------------------------- LLM judge (fake transport, no network)


def fake_transport(reply_text, seen):
    def transport(url, headers, body):
        seen.append((url, headers, body))
        if "anthropic" in url:
            return {"content": [{"type": "text", "text": reply_text}]}
        if "googleapis" in url:
            return {"candidates": [{"content": {"parts": [{"text": reply_text}]}}]}
        return {"choices": [{"message": {"content": reply_text}}]}

    return transport


VERDICTS = json.dumps(
    [
        {"id": 1, "label": "supported", "quote": "Check-in is from 14:00", "reason": ""},
        {"id": 2, "label": "contradicted", "quote": "The guesthouse has 12 rooms", "reason": "12, not 15"},
    ]
)


@pytest.mark.parametrize(
    "spec,env",
    [
        ("openai:gpt-test", {"OPENAI_API_KEY": "k"}),
        ("anthropic:claude-test", {"ANTHROPIC_API_KEY": "k"}),
        ("gemini:gemini-test", {"GEMINI_API_KEY": "k"}),
        ("ollama:llama3.1", {}),
    ],
)
def test_llm_detector_all_providers(spec, env, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = []
    det = LLMDetector(model=spec, transport=fake_transport(f"```json\n{VERDICTS}\n```", seen))
    r = detect(det, [SOURCE], answer="Check-in starts at 2 pm. The guesthouse has 15 rooms.")
    assert labels(r) == ["supported", "contradicted"]
    assert r.sentences[1].evidence.text == "The guesthouse has 12 rooms"
    assert "1. Check-in starts at 2 pm." in json.dumps(seen[0][2])


def test_llm_needs_key_and_model(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError):
        complete("openai:gpt-test", "s", "p", fake_transport("[]", []))
    with pytest.raises(LLMError):
        detect(LLMDetector(model=""), [SOURCE], answer="Pets are allowed.")


def test_parse_verdicts_is_strict_about_missing_claims():
    assert parse_verdicts('Sure! [{"id": 1, "label": "WRONG"}]', 1)[0]["label"] == "unsupported"
    with pytest.raises(LLMError):
        parse_verdicts('[{"id": 1, "label": "supported"}]', 2)
    with pytest.raises(LLMError):
        parse_verdicts("no json here", 1)


def test_llm_unfound_quote_falls_back_to_retrieval():
    reply = json.dumps([{"id": 1, "label": "unsupported", "quote": "made-up quote", "reason": "not stated"}])
    det = LLMDetector(model="ollama:x", transport=fake_transport(reply, []))
    r = detect(det, [SOURCE], claims=["The guesthouse has a pool."])
    assert r.sentences[0].evidence is not None
    assert any("not found" in x for x in r.sentences[0].reasons)


# ----------------------------------------------------------------- NLI (model replaced by a stub)


def test_nli_detector_maps_probabilities(monkeypatch):
    det = NLIDetector()

    def fake_scores(pairs):
        out = []
        for _, hyp in pairs:
            if "15 rooms" in hyp:
                out.append({"entailment": 0.02, "neutral": 0.08, "contradiction": 0.9})
            elif "pool" in hyp:
                out.append({"entailment": 0.1, "neutral": 0.85, "contradiction": 0.05})
            else:
                out.append({"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01})
        return out

    monkeypatch.setattr(det, "scores", fake_scores)
    r = detect(det, [SOURCE], claims=["Breakfast is included.", "The guesthouse has 15 rooms.", "There is a pool."])
    assert labels(r) == ["supported", "contradicted", "unsupported"]
