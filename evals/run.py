"""Ask the questions and keep what came back. evals/measure.py turns it into numbers.

uv run python evals/run.py search       which cards are found for every question; no language model
uv run python evals/run.py guidelines   the 200 questions: 38 development, 79 calibration, 83 test
uv run python evals/run.py abstracts    750 questions of PubMedQA

Every question is asked once and then five times more, with the cards in another order, to see
whether the answer stays the same. A run can be stopped and started again. The cards come from
evals/results/search.json, so that every model and every machine reads the same ones.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import abstracts

from calibrated_clinical_evidence_rag import answer, config, guidelines, llm
from calibrated_clinical_evidence_rag.answer import Reply

RESULTS = Path(__file__).parent / "results"
QUESTIONS = Path(__file__).with_name("questions.json")
RUNS = config.ROOT / "runs"
HERE = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
MACHINE = os.getenv("MACHINE") or HERE  # where the numbers come from


def questions(part: str | None = None) -> list[dict]:
    return [q for q in json.loads(QUESTIONS.read_text()) if part in (None, q["part"])]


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
    from calibrated_clinical_evidence_rag.index import index

    rows = []
    for q in questions():
        hits = index().search(q["question"])
        rows.append(
            {
                "id": q["id"],
                "cards": [h.card.id for h in hits],
                "topics": [h.card.topic for h in hits],
                "meaning": [round(h.meaning, 4) for h in hits],
                "words_rank": [h.words_rank for h in hits],
            }
        )
    return {"machine": HERE, "rows": rows}


def wrong_cards(q: dict, everything: list[dict], found: dict) -> list[str]:
    """Control: the cards of the next question that has nothing to do with this one."""
    start = everything.index(q)
    for other in everything[start + 1 :] + everything[:start]:
        cards, topics = found[other["id"]]["cards"], found[other["id"]]["topics"]
        mine = {*q["cards"], *q["also"], *found[q["id"]]["cards"]}
        if q["topic"] not in topics and not mine & set(cards):
            return cards
    raise ValueError(q)


def plan(what: str, part: str | None, runs: int) -> list[tuple[dict, str, int, list[str] | None]]:
    """(question, condition, run, cards). The control needs one run, and only on the test part."""
    if what == "abstracts":
        return [(q, "normal", 0, None) for q in abstracts.questions()]
    everything, found = questions(), {row["id"]: row for row in load("search")["rows"]}
    chosen = questions(part)
    jobs = [(q, "normal", run, found[q["id"]]["cards"]) for run in range(runs) for q in chosen]
    return jobs + [
        (q, "wrong guideline", 0, wrong_cards(q, everything, found))
        for q in chosen
        if q["part"] == "test"
    ]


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
            done[q["id"], condition, run] = row
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
    order = {(q["id"], condition, run): n for n, (q, condition, run, _) in enumerate(jobs)}
    return sorted((r for k, r in done.items() if k in order), key=lambda r: order[
        r["id"], r["condition"], r["run"]])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["search", "guidelines", "abstracts"])
    parser.add_argument("--part", choices=["development", "calibration", "test"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--share", default="1/1", help="2/8: the second eighth of the questions")
    parser.add_argument("--once", action="store_true", help="do not ask again (development)")
    parser.add_argument("--yes", action="store_true", help="start a run with a paid model")
    args = parser.parse_args()
    if args.what == "search":
        return save("search", search())
    jobs = plan(args.what, args.part, args.runs)
    calls = len(jobs) * (1 if args.once else 1 + answer.SAMPLES)
    llm.confirm(args.yes, calls, calls * 1200, calls * 60)
    model = config.LLM_MODEL.replace("/", "_").replace(":", "_")
    name = f"{args.what}-{model}" + (f"-{args.part}" if args.part else "")
    share = tuple(int(n) for n in args.share.split("/"))
    rows = run_all(jobs, RUNS / f"{name}.jsonl", share, not args.once)
    if len(rows) < len(jobs):
        print(f"{len(rows)} of {len(jobs)} rows; put all logs together and run again to save them")
        return None
    return save(name, {"model": config.LLM_MODEL, "machine": MACHINE, "rows": rows})


if __name__ == "__main__":
    main()
