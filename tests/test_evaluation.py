"""Regression tests on the labelled sets. If a change to the text rules makes the detector worse, CI fails."""

from halludetect.detectors import HeuristicDetector, OverlapDetector, is_claim
from halludetect.evaluate import load_dataset, score
from halludetect.text import split_sentences


def test_datasets_are_well_formed(data_dir):
    for name in ("dev", "test"):
        cases = load_dataset(data_dir / f"{name}.yaml")
        assert len(cases) >= 7
        ids = [c.id for c in cases]
        assert len(ids) == len(set(ids))
        for c in cases:
            labels = {cl.label for cl in c.claims}
            assert "supported" in labels and labels & {"unsupported", "contradicted"}, c.id
            # Joined into one answer, the splitter must give back exactly the labelled claims.
            joined = " ".join(cl.text for cl in c.claims)
            assert [s.text for s in split_sentences(joined)] == [cl.text for cl in c.claims], c.id
            assert all(is_claim(cl.text) for cl in c.claims), c.id


def test_heuristic_beats_baseline(data_dir):
    for name in ("dev", "test"):
        cases = load_dataset(data_dir / f"{name}.yaml")
        h, o = score(HeuristicDetector(), cases), score(OverlapDetector(), cases)
        assert h.f1 > o.f1, name
        assert h.precision >= 0.85, name


def test_known_baseline_numbers(data_dir):
    """Pin the documented results (docs/methodology.md) so the README cannot silently go stale."""
    test = score(HeuristicDetector(), load_dataset(data_dir / "test.yaml"))
    assert (test.tp, test.fp, test.fn, test.tn) == (17, 1, 5, 24)
