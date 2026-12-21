# Methodology

How the detectors decide, how they were measured, and where they go wrong.

## The task

Input: an AI answer and the source documents it should be based on (a retrieved passage in a RAG app, a
product page, a policy, a contract). Output: for every sentence of the answer, one label:

| Label | Meaning |
|---|---|
| `supported` | The sources state it, or it follows directly from them. Paraphrases count. |
| `contradicted` | The sources say something incompatible ("15 rooms" when the source says 12). |
| `unsupported` | The sources do not settle it. It may be true in the world, but the answer had no basis for it. |
| `skipped` | Not a factual claim: questions, greetings, offers ("Hope this helps!"). |

Judging against the sources only, never against world knowledge, is deliberate. In a RAG product, a true
fact that is not in the retrieved documents is still a defect: the next answer of the same kind may be false.

## Pipeline

1. **Split** the answer into sentences, keeping character offsets so a UI can highlight them. The splitter
   handles abbreviations ("Dr.", "e.g."), bullet lists and Georgian text, which has no capital letters.
2. **Filter** sentences that make no claim.
3. **Retrieve** the best evidence: each source is cut into windows of one and two sentences, and windows are
   ranked by IDF-weighted recall of the claim's content words and numbers. Rare words (names, places, terms)
   weigh more than common ones.
4. **Verify** with one of four detectors (below).
5. **Summarise**: counts per label, hallucination rate and a pass/fail verdict.

## Detectors

### `overlap` (baseline)

The grounding check from my [llm-eval-harness](https://github.com/lukagabi31/llm-eval-harness), with IDF
weighting: a claim is supported when enough of its weighted content words appear in one source passage. It
catches invented facts that bring new words. It misses anything that reuses the source's words with a
different meaning, such as a flipped negation.

### `heuristic` (default)

The same support score plus four rules aimed at the most common factual slips in generated text:

| Rule | Example it catches | Result |
|---|---|---|
| Numbers, dates and times must appear in the sources; a different number in the best matching sentence is a conflict. Numbers are normalised first: "2 pm" = "14:00", "1,200" = "1200", "five" = "5". | "The guesthouse has 15 rooms." vs "has 12 rooms" | contradicted |
| Polarity: a claim that matches a sentence well but has the opposite negation. Negations are counted by parity, so "not permitted without consent" is positive and "allowed without consent" is negative. Georgian "არ", "ვერ" are included. | "Pets are welcome." vs "Pets are not allowed." | contradicted |
| Antonym pairs (allowed/prohibited, free/paid, before/after, minimum/maximum, ...) | "allowed" vs "prohibited" | contradicted |
| Names, acronyms and product names that never appear in the sources | "Queen Tamar", "OAuth", "aptX", "US" | unsupported |

Every decision comes with its reasons and the evidence passage, so a reviewer can see why a sentence was
flagged. It runs in about 1 ms per answer with no model and no network.

### `nli`

A cross-encoder natural-language-inference model (`cross-encoder/nli-deberta-v3-xsmall` by default) scores the
three best passages against each claim as entailment, neutral or contradiction. Entailment ≥ 0.5 is
supported, contradiction ≥ 0.5 is contradicted, anything else is unsupported. The 0.5 threshold was fixed in
advance, not tuned (the dev sweep later showed the same F1 for every threshold from 0.30 to 0.80). NLI
understands who a fact is about, which is the heuristic's weak spot, but it costs a model download and much more
compute. It is run for real in the `nli` CI job (this development environment could not download the model).

### `llm`

An LLM judge (OpenAI, Anthropic, Gemini, or a local model through Ollama) gets the numbered claims and the
sources and returns a label and a supporting quote per claim. The quote is located in the sources to give
offsets; if the model's quote does not exist in the sources, the closest retrieved passage is shown instead and
a reason says so. The verdict parser refuses replies that skip a claim. This detector is covered by tests with a
fake transport but has not been measured, because no API key was used during development.

## Data

Two hand-written sets in `data/`, 15 cases and 89 sentences in total:

| Set | Cases | Sentences | Hallucinated | Languages | Use |
|---|---:|---:|---:|---|---|
| `dev.yaml` | 7 | 42 | 20 | 6 English, 1 Georgian | choosing thresholds, finding bugs |
| `test.yaml` | 8 | 47 | 22 | 6 English, 2 Georgian | held out: measured once with frozen settings |

Domains: hospitality, e-commerce, history, API docs, science, product specs, news, travel, customer service and
two legal texts (a lease and a supply agreement). Each sentence also has a `type` (verbatim, paraphrase,
number, negation, antonym, entity, fabrication, swap) so the results show which kinds of error each detector
catches. Companies, products and places are fictional except for well-known history.

## Threshold selection

Thresholds were chosen on `dev` only, by sweeping 0.30–0.80 (`halludetect eval data/dev.yaml --sweep`):

- `heuristic`: F1 is 0.95 for every threshold from 0.35 to 0.50; 0.45 sits inside that plateau. (0.30 scored
  0.97, but it is the edge of the grid and differs by one sentence, so I did not chase it.)
- `overlap`: best dev F1 at 0.80, so the baseline gets its own best setting.

## Results

### Held-out test set, first run (frozen)

Measured once, before looking at the test mistakes ([reports/eval/heldout-v0.1-frozen.md](../reports/eval/heldout-v0.1-frozen.md)):

| Detector | Precision | Recall | F1 |
|---|---:|---:|---:|
| heuristic | 0.89 | 0.73 | 0.80 |
| overlap (baseline) | 0.70 | 0.73 | 0.71 |

### After two bug fixes

The first test run exposed two genuine bugs: "one of the founders" was read as the number 1, and mixed-case
product names such as "aptX" were not treated as names. Both are fixed, and the current numbers are below
([reports/eval/results.md](../reports/eval/results.md)). Because I saw the test mistakes before fixing them,
these numbers are **no longer a clean held-out measurement**; the frozen row above is the honest estimate.

| Set | Detector | Precision | Recall | F1 | 3-way accuracy |
|---|---|---:|---:|---:|---:|
| dev | heuristic | 0.95 | 0.95 | 0.95 | 0.91 |
| dev | overlap | 0.74 | 0.85 | 0.79 | 0.52 |
| test | heuristic | 0.94 | 0.77 | 0.85 | 0.79 |
| test | overlap | 0.73 | 0.73 | 0.73 | 0.51 |

### NLI detector

Run once on each set in CI, with the threshold fixed in advance ([reports/nli/results.md](../reports/nli/results.md)).
Latency is measured after a warm-up call, on a GitHub Actions CPU runner.

| Set | Detector | Precision | Recall | F1 | 3-way accuracy | Time per answer |
|---|---|---:|---:|---:|---:|---:|
| dev | nli | 0.95 | 0.90 | 0.92 | 0.86 | ~1.0 s |
| test | nli | 0.86 | 0.82 | 0.84 | 0.79 | ~1.1 s |

On the test set the NLI model catches four of the five subject or scope swaps the heuristic misses, but it
rejects supported paraphrases with times ("It opens at 10 am." vs "from 10:00", entailment 0.03), lets an
invented codec and an invented phone-cancellation option through, and labels a correct Georgian paraphrase as a
contradiction. Its Georgian score is 7/10 against the heuristic's 9/10: the default model was trained on English.

The pinned confusion matrix for the heuristic on test (TP 17, FP 1, FN 5, TN 24) is asserted in
`tests/test_evaluation.py`, and CI fails if its test F1 drops below 0.80.

## Where it fails

The remaining heuristic mistakes on the test set show its limits clearly:

| Sentence | Truth | Why the heuristic misses it |
|---|---|---|
| "With noise cancelling on, the battery lasts 30 hours." | contradicted (22 h) | 30 appears in the same sentence of the source, attached to the other mode |
| "Tickets can only be bought at the station." | contradicted | "only" changes the scope; every word is in the source |
| "Free customers also get a dedicated account manager." | contradicted | the source says *premium* customers; the subject was swapped |
| "Only the buyer may terminate the agreement." | contradicted | the source says *either party* |
| "მიწოდება რეგიონებშიც უფასოა." (delivery is free in the regions too) | contradicted | "free" and "regions" both occur in the source, in different clauses |
| "You can call support Monday to Friday, 9 am to 5 pm." | supported | "weekdays" paraphrased as weekday names, which look like unknown names |

All of these are about **who or what a fact attaches to**, which word overlap cannot see. On dev the swap of
"take in" and "release" in the photosynthesis case fails the same way. The NLI detector gets four of the five
test swaps right, so the two methods are complementary: the heuristic as a cheap first pass on every answer, and
NLI or the LLM judge on the sentences it passes. That cascade is the next thing to build and measure.

Other known limits:

- Sentences are the unit. A compound sentence with one true and one false part is labelled as a whole.
- Georgian stemming is a five-letter prefix cut: crude, but enough for the case endings in these sets.
- 89 sentences written by one person is a small set. The numbers show the relative strength of the methods
  and catch regressions; they are not a benchmark claim. A next step is a larger set annotated by two people,
  with agreement measured.

## Reproduce

```bash
pip install -e ".[dev]"
halludetect eval data/dev.yaml data/test.yaml --detectors heuristic overlap --out reports/eval
halludetect eval data/dev.yaml --detectors heuristic --sweep
```
