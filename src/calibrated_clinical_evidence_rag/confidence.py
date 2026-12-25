"""How sure to be of an answer, and when to say nothing.

Three raw signals, each between 0 and 1:
  said      the number that the model gives itself
  search    how well the chosen card fits the question, and how clearly it beats other topics
  repeated  how often the model chooses the same cards when the question is asked again

A calibrator turns a raw signal into a probability; it learns from questions with known answers. A
threshold on that probability decides whether the answer is given at all.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from calibrated_clinical_evidence_rag.answer import Reply
from calibrated_clinical_evidence_rag.index import DEPTH

SHIPPED = Path(__file__).with_name("calibration.json")  # written by evals/measure.py
SILENT = 1.01  # a threshold that no answer reaches
DELTA = 0.1  # the certified rule may fail once in ten calibrations
LEVELS = (0.2, 0.4, 0.6, 0.8, 1.0)  # shares of the answers that the certified rule tries


def search_signals(found: dict, chosen: tuple[str, ...]) -> list[float]:
    """Similarity of the chosen card, its lead over other topics, whether the search by words has
    it on top too, and the share of the cards that speak about the same topic."""
    mine = [i for i, card in enumerate(found["cards"]) if card in chosen]
    if not mine:
        return [0.0, 0.0, 0.0, 0.0]
    best = max(mine, key=lambda i: found["meaning"][i])
    topic, similarity = found["topics"][best], found["meaning"][best]
    others = [m for m, t in zip(found["meaning"], found["topics"], strict=True) if t != topic]
    by_words = max(0.0, 1 - (found["words_rank"][best] - 1) / DEPTH)
    same = found["topics"].count(topic) / len(found["topics"])
    return [similarity, similarity - max(others, default=0.0), by_words, same]


def repeated(first: Reply, again: list[Reply]) -> float:
    return sum(reply.cards == first.cards for reply in again) / len(again)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    return np.log(p / (1 - p))


class Platt:
    """Temperature scaling with a shift: two numbers, so little data is enough."""

    def fit(self, raw, right) -> "Platt":
        self.model = LogisticRegression(alpha=0.01).fit(logit(raw).reshape(-1, 1), right)
        return self

    def predict(self, raw) -> np.ndarray:
        return self.model.predict_proba(logit(raw).reshape(-1, 1))[:, 1]


class Isotonic:
    """Any rising curve: more freedom, and more data needed."""

    def fit(self, raw, right) -> "Isotonic":
        self.model = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        self.model.fit(np.asarray(raw, dtype=float), right)
        return self

    def predict(self, raw) -> np.ndarray:
        return self.model.predict(np.asarray(raw, dtype=float))


class Several:
    """Logistic regression over several signals at once."""

    def fit(self, raw, right) -> "Several":
        self.model = make_pipeline(StandardScaler(), LogisticRegression()).fit(raw, right)
        return self

    def predict(self, raw) -> np.ndarray:
        return self.model.predict_proba(raw)[:, 1]


# name: (the number before calibration, what the calibrator reads, the calibrator)
SIGNALS = {
    "said": (lambda r: r["said"], lambda r: r["said"], Platt),
    "search": (lambda r: r["search"][0], lambda r: r["search"], Several),
    "repeated": (lambda r: r["repeated"], lambda r: r["repeated"], Platt),
    "all together": (
        None,
        lambda r: [logit(r["said"]).item(), logit(r["repeated"]).item(), *r["search"]],
        Several,
    ),
}


class Shipped:
    """The calibrated confidence and the rule of `cce ask`, for a model that was measured."""

    def __init__(self, model: str) -> None:
        known = json.loads(SHIPPED.read_text())
        if model not in known:
            raise LookupError(f"{model} was not measured, so its confidence is not calibrated.")
        entry = known[model]
        _, self.read, make = SIGNALS[entry["signal"]]
        self.calibrator = make().fit(entry["read"], entry["right"])
        self.threshold, self.target = entry["threshold"], entry["target"]

    def __call__(self, said: float, search: list[float], again: float) -> float:
        row = {"said": said, "search": search, "repeated": again}
        return float(self.calibrator.predict([self.read(row)])[0])


def out_of_fold(make, raw, right, groups, folds: int = 5) -> np.ndarray:
    """Probabilities for the calibration questions from calibrators that have not seen them (nor
    another question about the same topic). Thresholds are chosen on these."""
    raw, right = np.asarray(raw, dtype=float), np.asarray(right)
    names = sorted(set(groups))
    fold = np.array([names.index(g) % folds for g in groups])
    out = np.zeros(len(right))
    for k in range(folds):
        train, held = fold != k, fold == k
        if held.any():
            one_class = len(set(right[train])) < 2
            out[held] = right[train].mean() if one_class else (
                make().fit(raw[train], right[train]).predict(raw[held])
            )  # fmt: skip
    return out


def brier(p, right) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(right)) ** 2))


def bins(p, right, count: int = 10) -> list[dict]:
    """The reliability curve: answers sorted into tenths by confidence."""
    p, right = np.asarray(p, dtype=float), np.asarray(right, dtype=float)
    where = np.minimum((p * count).astype(int), count - 1)
    return [
        {
            "from": b / count,
            "n": int((where == b).sum()),
            "confidence": float(p[where == b].mean()),
            "right": float(right[where == b].mean()),
        }
        for b in range(count)
        if (where == b).any()
    ]


def ece(p, right) -> float:
    """Expected calibration error: the mean distance between confidence and share right."""
    return sum(b["n"] * abs(b["confidence"] - b["right"]) for b in bins(p, right)) / len(right)


def risk_curve(p, right) -> list[tuple[float, float]]:
    """(share answered, share of these that is wrong), from the most confident answer on. Answers
    with the same confidence are given together."""
    p, right = np.asarray(p, dtype=float), np.asarray(right, dtype=float)
    return [(float((p >= t).mean()), float(1 - right[p >= t].mean())) for t in sorted(set(p))[::-1]]


def aurc(p, right) -> float:
    """Area under the risk curve: the mean error rate over all shares answered. Lower is better."""
    p, right = np.asarray(p, dtype=float), np.asarray(right, dtype=float)
    order = np.argsort(-p, kind="stable")
    wrong = np.empty(len(p))
    for t in set(p):  # ties share their mean, so their order does not matter
        wrong[p[order] == t] = 1 - right[p == t].mean()
    return float(np.mean(np.cumsum(wrong) / np.arange(1, len(p) + 1)))


def upper_bound(wrong: int, n: int, delta: float) -> float:
    """Clopper-Pearson: the true error rate is below this with probability 1 - delta."""
    return 1.0 if n == 0 or wrong == n else float(beta.ppf(1 - delta, wrong + 1, n - wrong))


def threshold(rule: str, p, right, target: float, asked: int) -> float:
    """The lowest confidence at which an answer is given. `asked` counts all calibration questions,
    also those where the model itself found nothing to say.

    simple     the error rate among the calibration answers is at most the target. No guarantee.
    conformal  conformal risk control: of all questions asked, at most `target` get a wrong answer,
               on average over calibrations.
    certified  of the answers given, at most `target` are wrong, in 9 of 10 calibrations.
    Both guarantees need new questions of the same kind as the calibration questions.
    """
    p, right = np.asarray(p, dtype=float), np.asarray(right, dtype=float)
    if rule == "certified":
        candidates = [np.sort(p)[::-1][max(int(np.ceil(s * len(p))) - 1, 0)] for s in LEVELS]
    else:
        candidates = sorted(set(p))
    for t in sorted(set(candidates)):
        given = p >= t
        n, wrong = int(given.sum()), int((1 - right[given]).sum())
        ok = {
            "simple": wrong / n <= target,
            "conformal": (wrong + 1) / (asked + 1) <= target,
            "certified": upper_bound(wrong, n, DELTA / len(LEVELS)) <= target,
        }[rule]
        if ok:
            return float(t)
    return SILENT
