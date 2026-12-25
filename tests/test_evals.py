"""The question set, the scoring, and a small run of the whole measurement on invented answers."""

import json
import random

import measure
import pytest
import readme
import run

from calibrated_clinical_evidence_rag import guidelines

QUESTIONS = run.questions()


def test_the_question_set():
    assert len(QUESTIONS) == 200
    assert len({q["question"] for q in QUESTIONS}) == 200
    pages = {s["page"] for s in guidelines.sources()}
    for q in QUESTIONS:
        assert {card.split("#")[0] for card in q["cards"] + q["also"]} <= pages
        assert (q["type"] == "not covered") == (not q["cards"])
        assert q["type"] != "conflict" or len({c.split("#")[0] for c in q["cards"]}) == 2


def test_no_topic_is_in_two_parts():
    parts = {}
    for q in QUESTIONS:
        if q["topic"]:
            parts.setdefault(q["topic"], set()).add(q["part"])
    assert all(len(p) == 1 for p in parts.values())


@pytest.mark.parametrize(
    ("chosen", "result"),
    [([], "silent"), (["a"], "right"), (["a", "c"], "right"), (["a", "x"], "wrong")],
)
def test_outcome_of_an_ordinary_question(chosen, result):
    q = {"type": "recommendation", "cards": ["a", "b"], "also": ["c"]}
    assert measure.outcome(q, chosen) == result


def test_a_conflict_needs_both_sides():
    q = {"type": "conflict", "cards": ["new", "old"], "also": []}
    assert measure.outcome(q, ["new"]) == "wrong"
    assert measure.outcome(q, ["old", "new"]) == "right"


def test_an_answer_to_a_question_that_is_not_covered_is_wrong():
    assert measure.outcome({"type": "not covered", "cards": [], "also": []}, ["a"]) == "wrong"


def test_a_run_can_be_stopped_and_shared(cards, model, monkeypatch, tmp_path):
    """Smoke test: two halves write one log, a second start asks nothing again."""
    calls = []

    def reply(message, seed):
        calls.append(seed)
        return {"cards": [1], "sentence": "It is recommended.", "confidence": 80}

    model(reply)
    monkeypatch.setattr(guidelines, "load", lambda: cards)
    shown = [card.id for card in cards]
    jobs = [({"id": n, "part": "test", "question": "?", "cards": []}, "normal", 0, shown)
            for n in range(4)]  # fmt: skip
    log = tmp_path / "log.jsonl"
    assert len(run.run_all(jobs, log, (1, 2), True)) == 2
    rows = json.loads(json.dumps(run.run_all(jobs, log, (2, 2), True)))
    assert [r["id"] for r in rows] == [0, 1, 2, 3] and len(calls) >= 4 * 6
    asked = len(calls)
    assert run.run_all(jobs, log, (1, 1), True) == rows and len(calls) == asked


def test_sentences_of_the_model_stay_out_of_the_result_file():
    grade = [["insufficient evidence", "I"]]
    row = {"id": 1, "sentence": "Everybody should have it.", "grades": grade}
    assert run.checked(row) == {"id": 1, "grades": grade, "wording": "raised"}


def test_all_numbers_from_invented_answers():
    """A model that is right three times out of four, and less sure when it is wrong."""
    draw, found = random.Random(0), {r["id"]: r for r in run.load("search")["rows"]}
    answers = []
    for q in QUESTIONS:
        good = draw.random() < 0.75
        chosen = q["cards"] if good else [draw.choice(found[q["id"]]["cards"])]
        same = [chosen if draw.random() < (0.95 if good else 0.4) else [] for _ in range(5)]
        answers.append({"id": q["id"], "part": q["part"], "condition": "normal", "run": 0,
                        "chosen": chosen, "said": 0.95, "again": same})  # fmt: skip
    rows = measure.guideline_rows({"rows": answers})
    result = json.loads(json.dumps(measure.measure(rows, ["said", "repeated"], splits=20)))
    assert result["best on the calibration part"] == "repeated"
    table = result["calibration"]
    assert table["repeated"]["after"]["aurc"]["mean"] < table["said"]["after"]["aurc"]["mean"]
    assert table["said"]["after"]["ece"]["mean"] < table["said"]["before"]["ece"]["mean"]
    control = result["shuffled confidence"]
    assert control["aurc"] < control["aurc, shuffled"]["low"]

    files = measure.dashboard(rows, "repeated", "invented")
    given = {name: sum(r["answered"] for r in f["rows"]) for name, f in files.items()}
    right = {name: sum(r.get("correct", 0) for r in f["rows"]) for name, f in files.items()}
    assert given["rule"] == given["random-rule"] < given["no-rule"]
    assert right["rule"] > right["random-rule"]
    for block in ("sure", "calibration", "abstention", "splits"):
        assert readme.BLOCKS[block]({"guidelines": result}).startswith("| ")
