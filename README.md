# hallucination-detector-api

[![CI](https://github.com/lukagabi31/hallucination-detector-api/actions/workflows/ci.yml/badge.svg)](https://github.com/lukagabi31/hallucination-detector-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Send an AI answer and its sources. Get back which sentences the sources do not support.**

A small FastAPI service that checks an LLM's answer against the documents it was supposed to use, sentence by
sentence. Each sentence comes back as `supported`, `contradicted` or `unsupported`, with the reason and the
exact passage of the source it was compared with. It runs in Docker, works offline out of the box, and can
switch to an NLI model or an LLM judge for harder cases.

```text
$ halludetect check --answer examples/guesthouse_answer.txt --source examples/guesthouse_source.txt
[-           ] Sure!
[SUPPORTED   ] Mountain Rest is in Mestia and check-in starts at 2 pm.
[UNSUPPORTED ] The guesthouse has 15 rooms, and breakfast is included in the price.
               number not in sources: 15
[CONTRADICTED] Pets are welcome.
               polarity flip: the source negates it
[UNSUPPORTED ] A taxi from Mestia Airport costs 20 GEL and you can book it on arrival at Queen Tamar Airport.
               names not in sources: Queen Tamar Airport
[-           ] Is there anything else I can help with?

FAIL: 3 of 4 sentences not supported (detector: heuristic)
```

Note that "check-in starts at 2 pm" is correctly *supported* by a source that says "Check-in is from 14:00".

## Why

Retrieval-augmented chatbots (support bots, booking assistants, internal search) are only as trustworthy as their
grounding. A wrong price, a made-up policy or a flipped "not" is the failure users remember. QA teams need a
check they can run on every answer, in tests, in CI and in production monitoring, that says *which* sentence is
wrong and *why*, not just a single score.

| Need | What the API gives |
|---|---|
| Find the exact problem | A label per sentence, character offsets into the answer, and the source passage used as evidence |
| Understand the decision | Human-readable reasons: "number conflict: claim says 15, source says 12" |
| Cheap enough to run on everything | The default detector needs no model and takes about 1 ms per answer |
| Better accuracy when it matters | Switch to an NLI model or an LLM judge per request |
| Know how good it is | Measured on a labelled English and Georgian set, with a held-out split and a CI gate |

## Quickstart

### Docker

```bash
git clone https://github.com/lukagabi31/hallucination-detector-api.git
cd hallucination-detector-api
docker compose up --build
```

Open <http://localhost:8000> for the demo page that highlights the answer, or <http://localhost:8000/docs> for the
interactive API docs.

```bash
curl -s -X POST localhost:8000/v1/detect -H 'Content-Type: application/json' -d @examples/request.json
```

### Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
halludetect serve                       # API on http://127.0.0.1:8000
halludetect check --answer "..." --source source.txt
pytest
```

## API

`POST /v1/detect`

```json
{
  "answer": "Check-in starts at 2 pm. The guesthouse has 15 rooms. Pets are welcome.",
  "sources": ["Check-in is from 14:00 to 22:00. The guesthouse has 12 rooms. Pets are not allowed."],
  "detector": "heuristic"
}
```

Response (shortened):

```json
{
  "detector": "heuristic",
  "threshold": 0.45,
  "summary": {"sentences": 3, "checked": 3, "supported": 1, "unsupported": 0, "contradicted": 2,
              "skipped": 0, "hallucination_rate": 0.667, "max_hallucination_score": 0.85, "verdict": "fail"},
  "sentences": [
    {"index": 1, "text": "The guesthouse has 15 rooms.", "start": 25, "end": 53,
     "label": "contradicted", "hallucination_score": 0.85, "support": 0.667,
     "reasons": ["number conflict: claim says 15, source says 12"],
     "evidence": {"source_index": 0, "text": "The guesthouse has 12 rooms.", "start": 33, "end": 61, "score": 0.667}}
  ],
  "latency_ms": 1.2
}
```

| Field | Notes |
|---|---|
| `answer` or `claims` | Send the raw answer (split into sentences for you), or a list of claims you split yourself |
| `sources` | 1 to 20 documents, up to 50,000 characters each |
| `detector` | `heuristic` (default), `overlap`, `nli` or `llm` |
| `threshold` | Optional support threshold, 0 to 1 |

Other routes: `GET /v1/detectors` (which detectors can run on this server), `GET /health`, `GET /` (demo page),
`GET /docs` (OpenAPI).

Errors are explicit: `422` for invalid input (both or neither of `answer`/`claims`, empty or oversized sources),
`401` for a wrong API key, `502` if the LLM provider fails, `503` if the NLI extra is not installed.

### Configuration

| Variable | Effect |
|---|---|
| `HALLU_API_KEY` | Require an `X-API-Key` header on `/v1` routes (health stays open for probes) |
| `HALLU_DEFAULT_DETECTOR` | Detector used when a request does not name one |
| `HALLU_LLM` | LLM judge, e.g. `openai:gpt-4o-mini`, `anthropic:claude-haiku-4-5`, `gemini:gemini-2.5-flash`, `ollama:llama3.1` |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Provider keys for the LLM judge (`OPENAI_BASE_URL` for any OpenAI-compatible server) |
| `HALLU_NLI_MODEL` | Hugging Face model for the NLI detector (default `cross-encoder/nli-deberta-v3-xsmall`) |

The NLI detector needs `pip install ".[nli]"`, or `docker compose build --build-arg WITH_NLI=true`.

## How it works

```mermaid
flowchart LR
    A[AI answer] --> S[Sentence splitter<br/>offsets · EN + KA]
    S --> F{Factual claim?}
    F -->|no| K[skipped]
    F -->|yes| R[Retrieve best passage<br/>IDF-weighted overlap]
    SRC[Sources] --> R
    R --> D{Detector}
    D --> H[heuristic<br/>numbers · negation ·<br/>antonyms · unknown names]
    D --> O[overlap<br/>baseline]
    D --> N[NLI cross-encoder]
    D --> L[LLM judge<br/>OpenAI · Anthropic ·<br/>Gemini · Ollama]
    H & O & N & L --> OUT[label · reasons · evidence<br/>summary · verdict]
```

The default `heuristic` detector adds four rules to word overlap, each aimed at a common slip in generated text:

1. **Numbers, dates and times** must be in the sources, after normalisation ("2 pm" = "14:00", "1,200" = "1200",
   "five" = "5"). A different number in the best matching sentence is a contradiction.
2. **Polarity**: a claim that matches a sentence well but has the opposite negation (counted by parity, so
   double negatives work; Georgian "არ"/"ვერ" included).
3. **Antonyms**: allowed/prohibited, free/paid, before/after, minimum/maximum and others.
4. **Unknown names**: names, acronyms and product names that never appear in the sources.

Full details in [docs/methodology.md](docs/methodology.md).

## Results

Measured on 89 hand-labelled sentences (15 cases: hospitality, e-commerce, history, API docs, science, product
specs, news, travel, legal; 12 in English, 3 in Georgian). Thresholds were chosen on the dev set only.
Positive class = hallucinated (unsupported or contradicted).

| Held-out test set (47 sentences) | Precision | Recall | F1 | Time per answer |
|---|---:|---:|---:|---:|
| **heuristic**, first frozen run | 0.89 | 0.73 | **0.80** | ~1 ms |
| overlap baseline, first frozen run | 0.70 | 0.73 | 0.71 | ~1 ms |
| **nli** (`nli-deberta-v3-xsmall`, CPU, threshold fixed in advance) | 0.86 | 0.82 | **0.84** | ~1 s |
| heuristic after two bug fixes* | 0.94 | 0.77 | 0.85 | ~1 ms |

\* The first test run exposed two bugs ("one of" read as the number 1; "aptX" not treated as a name). They are
fixed, but since I had seen the test mistakes, the 0.85 is no longer a clean held-out number. The frozen 0.80 is
the honest estimate. The NLI detector was run on the test set once, in CI, and never tuned.

**The two detectors fail on different sentences**, which is the most useful result:

| Sentence type (test set) | heuristic | nli |
|---|---:|---:|
| swapped subject or scope ("only the buyer" vs "either party") | 1/5 | 4/5 |
| paraphrase that is supported ("opens at 10 am" vs "from 10:00") | 14/15 | 12/15 |
| invented names and fabricated details | 7/7 | 5/7 |
| Georgian sentences | 9/10 | 7/10 |

The heuristic is precise, cheap and good with numbers, times and names; the NLI model understands who a fact is
about but is about 1,000 times slower and was trained on English. A cascade (heuristic on every answer, NLI or the
LLM judge on the sentences the heuristic passes) is the natural next step. Breakdowns and every mistake:
[reports/eval/results.md](reports/eval/results.md), [reports/nli/results.md](reports/nli/results.md).

This is a small set written by one person. It shows the relative strength of each method and guards against
regressions; it is not a benchmark claim.

## Testing and CI

- **Unit and API tests** (`pytest`): sentence splitting with offsets, number normalisation, negation parity, each
  detector rule, all four LLM providers through a fake transport, the NLI label mapping with a stub model, input
  validation, API-key auth, and the dataset itself (the splitter must reproduce every labelled claim).
- **Evaluation gate**: CI fails if the heuristic detector's F1 on the held-out set drops below 0.80.
- **Docker smoke test**: CI builds the image, waits for `/health`, checks that a request without the key gets
  `401` and that a real request finds the contradictions in `examples/request.json`.
- **NLI job**: installs CPU PyTorch, downloads the model and measures the NLI detector on both sets on every push.
- **LLM judge**: covered by tests with a fake transport for all four providers; not yet measured, because no API key
  was used during development (`halludetect eval data/test.yaml --detectors llm` with `HALLU_LLM` set does it).

## Project layout

```text
src/halludetect/
  api.py              FastAPI app, request validation, API key
  text.py             sentence splitter, tokens, numbers, negation, antonyms (EN + KA)
  retrieval.py        best-passage search with IDF-weighted overlap
  detectors/          overlap, heuristic, nli, llm
  evaluate.py         precision / recall / F1, per-type breakdown, markdown report
  cli.py              halludetect check | eval | serve | detectors
  static/index.html   demo page
data/                 dev.yaml, test.yaml (labelled)
docs/methodology.md   how it works, how it was measured, where it fails
reports/eval/         offline evaluation results (plus the frozen first test run)
reports/nli/          NLI results from CI
```

## Related projects

- [llm-eval-harness](https://github.com/lukagabi31/llm-eval-harness): evaluates LLM answers for grounding,
  personalization and safety; this project's `overlap` baseline grew out of its grounding metric.
- [prompt-injection-redteam](https://github.com/lukagabi31/prompt-injection-redteam): automated
  prompt-injection testing for chatbots.

## License

MIT
