from halludetect.text import (
    antonym_conflicts,
    capitalised_terms,
    content_tokens,
    negated,
    numbers,
    split_sentences,
    stem,
)


def test_split_sentences_keeps_offsets():
    text = "Check-in is at 14:00. Dr. Smith runs it, e.g. on weekdays! Is breakfast free?\n- Pets are not allowed."
    spans = split_sentences(text)
    assert [s.text for s in spans] == [
        "Check-in is at 14:00.",
        "Dr. Smith runs it, e.g. on weekdays!",
        "Is breakfast free?",
        "Pets are not allowed.",
    ]
    for s in spans:
        assert text[s.start : s.end] == s.text


def test_split_sentences_georgian():
    spans = split_sentences("საუზმე შედის ფასში. სასტუმროში არის 8 ოთახი.")
    assert [s.text for s in spans] == ["საუზმე შედის ფასში.", "სასტუმროში არის 8 ოთახი."]


def test_numbers_are_normalised():
    assert numbers("Check-in starts at 2 pm") == {"14:00"}
    assert numbers("from 14:00 to 22:00") == {"14:00", "22:00"}
    assert numbers("rent is 1,200 GEL") == {"1200"}
    assert numbers("a penalty of 0.50%") == {"0.5"}
    assert numbers("about five hours, ten minutes") == {"5", "10"}
    assert numbers("one of the founders") == set()
    assert numbers("one month's rent") == {"1"}


def test_negation_uses_parity():
    assert negated("Pets are not allowed.")
    assert not negated("Pets are allowed.")
    assert negated("Subletting is allowed without consent.")
    assert not negated("Subletting is not permitted without consent.")  # double negation
    assert negated("შინაური ცხოველები დაშვებული არ არის.")


def test_antonyms():
    assert antonym_conflicts("Pets are allowed", "Pets are prohibited") == [("allowed", "prohibited")]
    assert antonym_conflicts("Pets are allowed", "Pets are allowed, others prohibited") == []


def test_capitalised_terms_skip_first_word():
    assert capitalised_terms("Guests get Wi-Fi in Mestia and support for aptX") == ["Wi-Fi", "Mestia", "aptX"]


def test_stemming_and_content_tokens():
    assert stem("rooms") == "room" and stem("bodies") == "body"
    assert stem("სასტუმროში") == "სასტუ"
    assert content_tokens("The rooms are not 12") == ["room"]
