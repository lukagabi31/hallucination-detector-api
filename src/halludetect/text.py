"""Dependency-free text utilities for English and Georgian: sentence splitting with character offsets,
tokens, light stemming, number and time normalisation, negation and antonym cues."""

from __future__ import annotations

import re
from dataclasses import dataclass

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her his i if in into
    is it its me my no of on or our she so than that the their them then there these they this to too us was
    we were what when where which who will with would you your yours i'm you're it's also about per each
    every any all most some just only very more less get gets got there's here am pm a.m p.m
    და არის იყო ეს ის რომ მაგრამ ან თუ კი ასევე ყველა
    """.split()
)
# Negation words are not stopwords: they carry meaning, and negation is checked separately.
NEGATIONS = frozenset(
    "not no never none nothing nobody neither nor cannot can't don't doesn't didn't isn't aren't wasn't weren't"
    " won't without non არ ვერ არა არც არავინ არაფერი".split()
)

# Pairs of words that flip a claim's meaning when one replaces the other.
ANTONYMS = [
    ("allowed", "prohibited"),
    ("allowed", "forbidden"),
    ("permitted", "prohibited"),
    ("included", "excluded"),
    ("free", "paid"),
    ("free", "charge"),
    ("before", "after"),
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("more", "less"),
    ("earliest", "latest"),
    ("open", "closed"),
    ("opens", "closes"),
    ("minimum", "maximum"),
    ("required", "optional"),
    ("mandatory", "optional"),
    ("refundable", "non-refundable"),
    ("first", "last"),
    ("north", "south"),
    ("east", "west"),
    ("take", "release"),
    ("only", "also"),
    ("all", "most"),
    ("buyer", "supplier"),
    ("landlord", "tenant"),
    ("უფასო", "ფასიანი"),
    ("ადრე", "გვიან"),
    ("მეტი", "ნაკლები"),
]

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100, "single": 1, "twice": 2,
}  # fmt: skip

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*|[\u10d0-\u10ff]+")
_GEORGIAN_RE = re.compile(r"[\u10d0-\u10ff]")
_TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?=\W|$)|\b(\d{1,2}):(\d{2})\b", re.I)
_NUM_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
_ABBREVIATIONS = {"e.g", "i.e", "etc", "dr", "mr", "mrs", "ms", "st", "no", "vs", "approx", "a.m", "p.m", "inc"}


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def is_georgian(token: str) -> bool:
    return bool(_GEORGIAN_RE.match(token))


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def stem(tok: str) -> str:
    """Very light stemming. Georgian is agglutinative (case endings, plural -ებ-), so Georgian tokens are
    cut to their first five letters; English loses a few common suffixes."""
    if is_georgian(tok):
        return tok[:5]
    for suffix in ("ing", "ies", "es", "s", "ed", "ly"):
        if len(tok) > len(suffix) + 2 and tok.endswith(suffix):
            return tok[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return tok


def support_tokens(text: str) -> list[str]:
    """Content tokens plus normalised numbers (prefixed with '#'): a matching number or date is evidence too."""
    return content_tokens(text) + [f"#{n}" for n in sorted(numbers(text))]


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens without stopwords, negations and bare numbers (numbers are compared separately)."""
    out = []
    for tok in tokens(text):
        if tok in STOPWORDS or tok in NEGATIONS or tok.isdigit() or tok in _NUMBER_WORDS or len(tok) < 2:
            continue
        out.append(stem(tok))
    return out


def token_match(tok: str, vocabulary: set[str]) -> bool:
    """A stem matches if it is in the vocabulary, or if one is a prefix of the other and the shorter one has
    at least five letters ("georgia" / "georgian")."""
    if tok in vocabulary:
        return True
    if len(tok) < 5 or tok.startswith("#"):
        return False
    return any(len(v) >= 5 and (v.startswith(tok) or tok.startswith(v)) for v in vocabulary)


def numbers(text: str) -> set[str]:
    """Normalised numbers and times in a text: "1,200" -> "1200", "2 pm" -> "14:00", "five" -> "5"."""
    found: set[str] = set()
    remaining = text
    for m in _TIME_RE.finditer(text):
        if m.group(3):
            hour = int(m.group(1)) % 12 + (12 if m.group(3).lower().startswith("p") else 0)
            minute = int(m.group(2) or 0)
        else:
            hour, minute = int(m.group(4)), int(m.group(5))
        found.add(f"{hour:02d}:{minute:02d}")
        remaining = remaining.replace(m.group(0), " ", 1)
    for m in _NUM_RE.finditer(remaining):
        raw = m.group(0)
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw):
            raw = raw.replace(",", "")
        raw = raw.replace(",", ".")
        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")
        whole, dot, frac = raw.partition(".")
        found.add((whole.lstrip("0") or "0") + dot + frac)
    toks = tokens(remaining)
    for i, tok in enumerate(toks):
        # "one of the founders" is not a count; "one month's rent" is.
        if tok in _NUMBER_WORDS and not (tok == "one" and i + 1 < len(toks) and toks[i + 1] in ("of", "another")):
            found.add(str(_NUMBER_WORDS[tok]))
    return found


def negation_count(text: str) -> int:
    return sum(t in NEGATIONS or t.endswith("n't") for t in tokens(text))


def negated(text: str) -> bool:
    """Polarity by parity, so "not permitted without consent" (two negations) reads like "allowed only with
    consent", and "allowed without consent" (one) reads as negative."""
    return negation_count(text) % 2 == 1


def antonym_conflicts(claim: str, evidence: str) -> list[tuple[str, str]]:
    """Antonym pairs where the claim uses one word, the evidence uses the other, and not the claim's word."""
    c, e = set(tokens(claim)), set(tokens(evidence))
    out = []
    for a, b in ANTONYMS:
        for x, y in ((a, b), (b, a)):
            if x in c and y in e and x not in e and y not in c:
                out.append((x, y))
    return out


def capitalised_terms(text: str) -> list[str]:
    """Names, acronyms and mixed-case product names ("aptX", "iPhone") that are not the first word of the
    sentence: likely entities."""
    words = list(re.finditer(r"[A-Za-z][\w\-']*", text))
    terms: list[str] = []
    prev_end = -1
    for i, m in enumerate(words):
        w = m.group(0)
        if not ((i > 0 and w[0].isupper()) or any(c.isupper() for c in w[1:])):
            continue
        # Consecutive capitalised words form one name: "Queen Tamar", "Black Sea Ventures".
        if terms and text[prev_end : m.start()].strip() == "":
            terms[-1] += " " + w
        else:
            terms.append(w)
        prev_end = m.end()
    return terms


def split_sentences(text: str) -> list[Span]:
    """Split prose and bullet lists into sentences, keeping character offsets into `text`."""
    spans: list[Span] = []
    for line_match in re.finditer(r"[^\n]+", text):
        line, base = line_match.group(0), line_match.start()
        start = 0
        for m in re.finditer(r"[.!?…]+[\"'”»)]*(?=\s+\S)", line):
            end = m.end()
            prev = re.findall(r"[\w.]+$", line[start : m.start()])
            if prev and prev[0].lower().rstrip(".") in _ABBREVIATIONS:
                continue
            if re.match(r"\s+[a-z]", line[end:]):  # "approx. ten" style continuation
                continue
            _add_span(spans, line, base, start, end)
            start = end
        _add_span(spans, line, base, start, len(line))
    return spans


def _add_span(spans: list[Span], line: str, base: int, start: int, end: int) -> None:
    piece = line[start:end]
    stripped = piece.strip()
    lead = re.match(r"\s*(?:[-*•]|\d+[.)])\s+", piece)
    if lead:
        stripped = piece[lead.end() :].strip()
        start += lead.end()
    else:
        start += len(piece) - len(piece.lstrip())
    if stripped:
        spans.append(Span(stripped, base + start, base + start + len(stripped)))
