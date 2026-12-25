"""Ask the questions and keep what came back. evals/measure.py turns it into numbers.

uv run python evals/run.py search       which cards are found for every question; no language model
uv run python evals/run.py grades       the grade check on the guidelines' own words; no model
uv run python evals/run.py guidelines   the 200 questions: 38 development, 79 calibration, 83 test
uv run python evals/run.py abstracts    750 questions of PubMedQA

Every question is asked once and then five times more, with the cards in another order, to see
whether the answer stays the same. A run can be stopped and started again. The cards come from
evals/results/search.json, so that every model and every machine reads the same ones.

The sentences of the model often repeat a guideline word for word, so they stay in runs/ on the
machine that asked. The result file holds what the grade check says about each of them.
"""

import argparse
import json
import os
import platform
import time
from collections import Counter
from pathlib import Path

import abstracts

from calibrated_clinical_evidence_rag import answer, config, grades, guidelines, llm
from calibrated_clinical_evidence_rag.answer import Reply

RESULTS = Path(__file__).parent / "results"
QUESTIONS = Path(__file__).with_name("questions.json")
RUNS = config.ROOT / "runs"
HERE = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
MACHINE = os.getenv("MACHINE") or HERE  # where the numbers come from


def questions(part: str | None = None) -> list[dict]:
    return [q for q in json.loads(QUESTIONS.read_text()) if part in (None, q["part"])]


def file_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def save(name: str, result: dict) -> None:
    """One row per line, so that a change shows up in git as a change of few lines."""
    rows = result.pop("rows", None)
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if rows is not None:
        lines = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows)
        text = text.removesuffix("\n}") + f',\n "rows": [\n{lines}\n ]\n}}'
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(text + "\n")


def search() -> dict:
    """The six cards for every question; for the test questions also the cards of the control; and
    how often each way of searching puts every needed card among the first three or six."""
    from calibrated_clinical_evidence_rag.index import DEPTH, SHOWN, index, record

    everything = questions()
    hits = {
        q["id"]: index().search(q["question"], limit=len(guidelines.load())) for q in everything
    }

    def unrelated(q: dict) -> list:
        """The cards of the next question that has nothing to do with this one."""
        start = everything.index(q)
        mine = {*q["cards"], *q["also"], *(h.card.id for h in hits[q["id"]][:SHOWN])}
        for other in everything[start + 1 :] + everything[:start]:
            cards = {h.card.id for h in hits[other["id"]][:SHOWN]}
            chosen = [h for h in hits[q["id"]] if h.card.id in cards]
            if not mine & cards and q["topic"] not in {h.card.topic for h in chosen}:
                return chosen
        raise ValueError(q)

    orders = {
        "meaning": lambda h: h.meaning_rank,
        "words": lambda h: h.words_rank,
        "merged": lambda h: -1 / (60 + h.meaning_rank) - 1 / (60 + min(h.words_rank, DEPTH + 1)),
    }
    asked = [q for q in everything if q["cards"]]
    compare = {}
    for name, key in orders.items():
        needed = []
        for q in asked:
            ids = [h.card.id for h in sorted(hits[q["id"]], key=key)]
            places = [ids.index(card) + 1 for card in q["cards"]]
            needed.append(max(places) if q["type"] == "conflict" else min(places))
        compare[name] = {f"first {n}": sum(p <= n for p in needed) for n in (1, 3, SHOWN)}
    return {
        "machine": HERE,
        "questions with an answer": len(asked),
        "all needed cards among the": compare,
        "unrelated": [
            {"id": q["id"]} | record(unrelated(q)) for q in everything if q["part"] == "test"
        ],
        "rows": [{"id": q["id"]} | record(hits[q["id"]][:SHOWN]) for q in everything],
    }


def grade_check() -> dict:
    """The words of all recommendations against their own grade: is it the same? And each of them
    under the grade of a weaker or an opposite one, as if somebody had changed it: is it noticed?"""
    cards = guidelines.load()
    own = Counter(grades.compare(c.text, c.strength, c.grade) for c in cards)
    changed = {}
    for card in cards:
        for strength in grades.WORDS:
            if strength != card.strength:
                row = changed.setdefault(f"{card.strength}, graded {strength}", [0, 0])
                row[0] += grades.compare(card.text, strength, "") != "same"
                row[1] += 1
    return {
        "recommendations": len(cards),
        "own grade": dict(own),
        "changed grade, noticed": dict(sorted(changed.items())),
    }


def checked(row: dict) -> dict:
    """Without the sentence, but with what the grade check says about it."""
    sentence = row["sentence"]
    row = {key: value for key, value in row.items() if key != "sentence"}
    if len(row.get("grades", [])) == 1:
        row["wording"] = grades.compare(sentence, *row["grades"][0])
    return row


def plan(what: str, part: str | None, runs: int) -> list[tuple[dict, str, int, list[str] | None]]:
    """(question, condition, run, cards). The control needs one run, and only on the test part."""
    if what == "abstracts":
        return [(q, "normal", 0, None) for q in abstracts.questions()]
    found = load("search")
    cards = {row["id"]: row["cards"] for row in found["rows"]}
    wrong = {row["id"]: row["cards"] for row in found["unrelated"]}
    chosen = questions(part)
    jobs = [(q, "normal", run, cards[q["id"]]) for run in range(runs) for q in chosen]
    return jobs + [(q, "wrong guideline", 0, wrong[q["id"]]) for q in chosen if q["id"] in wrong]


def ask(q: dict, run: int, cards: list | None, again: bool) -> tuple[Reply, list[Reply]]:
    if cards is None:
        return abstracts.ask(q, run, 0.3), abstracts.ask_again(q, run) if again else []
    first = answer.ask(q["question"], cards, run)
    return first, answer.ask_again(q["question"], cards, run) if again else []


def run_all(jobs: list, log: Path, share: tuple[int, int], again: bool) -> list[dict]:
    """share (2, 8): the second eighth of the questions. What is in the log is not asked again."""
    library = {card.id: card for card in guidelines.load()} if jobs[0][3] else {}
    done = {}
    if log.exists():
        for row in map(json.loads, log.read_text().splitlines()):
            done[row["id"], row["condition"], row["run"]] = row
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as file:
        for number, (q, condition, run, ids) in enumerate(jobs):
            if number % share[1] != share[0] - 1 or (q["id"], condition, run) in done:
                continue
            start = time.perf_counter()
            first, more = ask(q, run, ids and [library[i] for i in ids], again)
            replies = [first, *more]
            row = {
                "id": q["id"],
                "part": q["part"],
                "condition": condition,
                "run": run,
                "chosen": first.cards,
                "said": first.said,
                "again": [reply.cards for reply in more],
                "sentence": first.sentence,
                "tokens_in": sum(reply.tokens_in for reply in replies),
                "tokens_out": sum(reply.tokens_out for reply in replies),
                "seconds": round(time.perf_counter() - start, 1),
            }
            if ids:
                row["grades"] = [[library[i].strength, library[i].grade] for i in first.cards]
            else:
                row["label"] = q["cards"]
            done[q["id"], condition, run] = row
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
    order = {(q["id"], condition, run): n for n, (q, condition, run, _) in enumerate(jobs)}
    return sorted((r for k, r in done.items() if k in order), key=lambda r: order[
        r["id"], r["condition"], r["run"]])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["search", "grades", "guidelines", "abstracts"])
    parser.add_argument("--part", choices=["development", "calibration", "test"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--share", default="1/1", help="2/8: the second eighth of the questions")
    parser.add_argument("--once", action="store_true", help="do not ask again (development)")
    parser.add_argument("--yes", action="store_true", help="start a run with a paid model")
    args = parser.parse_args()
    if args.what == "search":
        return save("search", search())
    if args.what == "grades":
        return save("grades", grade_check())
    jobs = plan(args.what, args.part, args.runs)
    calls = len(jobs) * (1 if args.once else 1 + answer.SAMPLES)
    calls = round(calls * 1.4) if args.what == "guidelines" else calls  # asked for each version
    llm.confirm(args.yes, calls, calls * 1200, calls * 60)
    name = f"{args.what}-{file_name(config.LLM_MODEL)}" + (f"-{args.part}" if args.part else "")
    share = tuple(int(n) for n in args.share.split("/"))
    rows = run_all(jobs, RUNS / f"{name}.jsonl", share, not args.once)
    if len(rows) < len(jobs):
        print(f"{len(rows)} of {len(jobs)} rows; put all logs together and run again to save them")
        return None
    rows = [checked(row) for row in rows]
    return save(name, {"model": config.LLM_MODEL, "machine": MACHINE, "rows": rows})


if __name__ == "__main__":
    main()
