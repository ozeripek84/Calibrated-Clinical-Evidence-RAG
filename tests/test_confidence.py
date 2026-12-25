import numpy as np
import pytest

from calibrated_clinical_evidence_rag import confidence as c
from calibrated_clinical_evidence_rag.answer import Reply

FOUND = {
    "cards": ["a#1", "a#2", "b#1", "c#1"],
    "topics": ["a", "a", "b", "c"],
    "meaning": [0.8, 0.7, 0.6, 0.5],
    "words_rank": [1, 5, 21, 2],
}


def test_search_signals():
    assert c.search_signals(FOUND, ("a#1", "a#2")) == pytest.approx([0.8, 0.2, 1.0, 0.5])
    assert c.search_signals(FOUND, ("b#1",)) == pytest.approx([0.6, -0.2, 0.0, 0.25])
    assert c.search_signals(FOUND, ()) == [0, 0, 0, 0]


def test_repeated_counts_the_same_choice():
    first, other = Reply(("a#1",), "", 1), Reply((), "", 1)
    assert c.repeated(first, [first, first, other, first]) == 0.75


def test_ece_and_brier_by_hand():
    p, right = [0.95, 0.95, 0.55, 0.55], [1, 0, 1, 0]
    assert c.ece(p, right) == pytest.approx(0.5 * 0.45 + 0.5 * 0.05)
    assert c.brier(p, right) == pytest.approx((0.05**2 + 0.95**2 + 0.45**2 + 0.55**2) / 4)


def test_risk_curve_and_its_area():
    shares, errors = zip(*c.risk_curve([0.9, 0.8, 0.8], [1, 1, 0]), strict=True)
    assert shares == pytest.approx((1 / 3, 1)) and errors == pytest.approx((0, 1 / 3))
    assert c.aurc([0.9, 0.8, 0.8], [1, 1, 0]) == pytest.approx((0 + 0.25 + 1 / 3) / 3)
    assert c.aurc([0.5] * 4, [1, 0, 1, 0]) == pytest.approx(0.5)


def test_calibration_repairs_overconfidence():
    draw = np.random.default_rng(0)
    truth = draw.uniform(0.3, 0.95, 4000)
    right = (draw.uniform(size=4000) < truth).astype(int)
    said = 1 / (1 + np.exp(-(c.logit(truth) * 2 + 1)))  # too sure, in the right order
    for make in (c.Platt, c.Isotonic):
        p = make().fit(said[:2000], right[:2000]).predict(said[2000:])
        assert c.ece(said[2000:], right[2000:]) > 0.1
        assert c.ece(p, right[2000:]) < 0.05


def test_out_of_fold_never_sees_its_own_topic():
    seen = []

    class Spy:
        def fit(self, raw, right):
            self.known = set(raw)
            return self

        def predict(self, raw):
            seen.append(self.known & set(raw))
            return np.zeros(len(raw))

    topics = [str(n // 2) for n in range(20)]
    c.out_of_fold(Spy, [n // 2 for n in range(20)], [0, 1] * 10, topics)
    assert len(seen) == 5 and not any(seen)


def test_thresholds():
    p = np.array([0.9] * 60 + [0.5] * 20)
    right = np.array([1] * 60 + [0] * 20)
    assert c.threshold("simple", p, right, 0.05, 80) == 0.9
    assert c.threshold("conformal", p, right, 0.05, 80) == 0.9
    assert c.threshold("certified", p, right, 0.1, 80) == 0.9
    assert c.threshold("certified", p, right, 0.05, 80) == c.SILENT  # 60 answers prove too little
    assert c.threshold("simple", p, right, 0.3, 80) == 0.5


def test_the_conformal_promise_holds_on_average():
    """New questions of the same kind: at most a tenth of them gets a wrong answer."""
    draw, wrong = np.random.default_rng(1), []
    for _ in range(400):
        p = draw.uniform(size=120)
        right = (draw.uniform(size=120) < p).astype(int)
        t = c.threshold("conformal", p[:60], right[:60], 0.1, 60)
        wrong.append(((p[60:] >= t) & (right[60:] == 0)).mean())
    assert 0.07 < np.mean(wrong) <= 0.1
