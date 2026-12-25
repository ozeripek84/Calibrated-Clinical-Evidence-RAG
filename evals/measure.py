"""From the saved answers to every number in the README: evals/results/measured.json.

uv run python evals/measure.py          no language model, no download, half a minute
uv run python evals/measure.py --check  fails if the saved numbers are not the ones computed here

Calibrators and thresholds are fitted on the calibration part and applied to the test part. Each of
the three runs goes through the whole procedure on its own; tables give the mean and the range.
"""

import argparse
import json
import statistics

import numpy as np
import run

from calibrated_clinical_evidence_rag import confidence as c
from calibrated_clinical_evidence_rag import grades

MODEL = "qwen3.5:4b"  # the README is about this one
TARGETS = (0.05, 0.1, 0.2)
RULES = ("simple", "conformal", "certified")
SHIPPED = ("conformal", 0.05)  # the rule that `cce ask` uses
SPLITS = 1000  # random new splits into calibration and test
RESAMPLES = 2000  # bootstrap


def outcome(q: dict, chosen: list[str]) -> str:
    """right, wrong or silent. A conflict is right only if both sides are shown and nothing else."""
    if not chosen:
        return "silent"
    needed, allowed = set(q["cards"]), {*q["cards"], *q["also"]}
    enough = needed <= set(chosen) if q["type"] == "conflict" else needed & set(chosen)
    return "right" if enough and set(chosen) <= allowed else "wrong"


def guideline_rows(answers: dict, condition: str = "normal") -> list[dict]:
    """One row per question and run, with the raw signals of confidence."""
    found = run.load("search")
    shown = {r["id"]: r for r in found["rows" if condition == "normal" else "unrelated"]}
    asked = {q["id"]: q for q in run.questions()}
    rows = []
    for a in answers["rows"]:
        if a["condition"] != condition:
            continue
        q, hits = asked[a["id"]], shown[a["id"]]
        rows.append(
            {
                "id": q["id"],
                "part": q["part"],
                "run": a["run"],
                "type": q["type"],
                "group": q["topic"] or f"question {q['id']}",
                "outcome": outcome(q, a["chosen"]),
                "one side": len(set(q["cards"]) & set(a["chosen"])) == 1,
                "said": a["said"],
                "search": c.search_signals(hits, a["chosen"]),
                "repeated": a["again"].count(a["chosen"]) / len(a["again"]),
            }
        )
    return rows


def abstract_rows(answers: dict) -> list[dict]:
    return [
        {
            "id": a["id"],
            "part": a["part"],
            "run": a["run"],
            "group": str(a["id"]),
            "outcome": "right" if a["chosen"] == a["label"] else "wrong",
            "said": a["said"],
            "repeated": a["again"].count(a["chosen"]) / len(a["again"]),
        }
        for a in answers["rows"]
        if a["chosen"]
    ]


class Part:
    """The answers of one part in one run. Silent rows count only in `asked`."""

    def __init__(self, rows: list[dict]) -> None:
        self.asked = len(rows)
        self.rows = [r for r in rows if r["outcome"] != "silent"]
        self.right = np.array([r["outcome"] == "right" for r in self.rows], dtype=int)
        self.groups = [r["group"] for r in self.rows]

    def raw(self, name: str) -> list[float]:
        return [c.SIGNALS[name][0](r) for r in self.rows]

    def read(self, name: str) -> list:
        return [c.SIGNALS[name][1](r) for r in self.rows]


def fit(name: str, part: Part, make=None):
    """The calibrator, and its probabilities for the calibration answers it did not learn from."""
    make = make or c.SIGNALS[name][2]
    held_out = c.out_of_fold(make, part.read(name), part.right, part.groups)
    return make().fit(part.read(name), part.right), held_out


def mean(values: list[float]) -> dict:
    values = [float(v) for v in values]
    return {
        "mean": round(statistics.mean(values), 4),
        "low": round(min(values), 4),
        "high": round(max(values), 4),
    }


def quality(p, right) -> dict:
    return {"ece": c.ece(p, right), "brier": c.brier(p, right), "aurc": c.aurc(p, right)}


def over_runs(results: list[dict]) -> dict:
    return {key: mean([r[key] for r in results]) for key in results[0]}


def group_bootstrap(rows: list[dict], statistic, seed: int = 3) -> list[float]:
    """95% interval. Questions on one topic, and the runs of one question, are drawn together."""
    groups = {}
    for number, r in enumerate(rows):
        groups.setdefault(r["group"], []).append(number)
    lists, draw = [np.array(g) for g in groups.values()], np.random.default_rng(seed)
    values = []
    for _ in range(RESAMPLES):
        picked = np.concatenate([lists[i] for i in draw.integers(len(lists), size=len(lists))])
        value = statistic(picked)
        if value is not None:
            values.append(value)
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def calibration(runs: dict, names: list[str]) -> tuple[dict, dict]:
    """Before and after, on the test part; and the calibrated test probabilities of all runs."""
    table, after = {}, {}
    for name in names:
        before, platt, isotonic, held_out, pooled = [], [], [], [], []
        for cal, test in runs.values():
            calibrator, out = fit(name, cal)
            p = calibrator.predict(test.read(name))
            pooled.append(p)
            held_out.append(c.brier(out, cal.right))
            platt.append(quality(p, test.right))
            if c.SIGNALS[name][0]:
                before.append(quality(test.raw(name), test.right))
            if c.SIGNALS[name][2] is c.Platt:
                other, _ = fit(name, cal, c.Isotonic)
                isotonic.append(quality(other.predict(test.read(name)), test.right))
        table[name] = {
            "before": over_runs(before) if before else None,
            "after": over_runs(platt),
            "after, isotonic": over_runs(isotonic) if isotonic else None,
            "brier on the calibration part": mean(held_out),
        }
        after[name] = np.concatenate(pooled)
    return table, after


def sure(p, right, level: float = 0.9) -> dict:
    """Of the answers with at least this confidence: how many, and how many of them are right."""
    given = np.asarray(p) >= level
    count = int(given.sum())
    return {
        "answers": count,
        "of": len(right),
        "confidence": round(float(np.asarray(p)[given].mean()), 4) if count else None,
        "right": round(float(right[given].mean()), 4) if count else None,
    }


def abstention(runs: dict, name: str) -> list[dict]:
    """The rule, chosen on the calibration part, on the test part. And the leak: the best threshold
    for the test part, chosen by looking at the test part."""
    out = []
    rows = [r for _, test in runs.values() for r in test.rows]
    asked = sum(test.asked for _, test in runs.values())
    for target in TARGETS:
        for rule in (*RULES, "simple, chosen on the test part"):
            given = []
            for cal, test in runs.values():
                calibrator, held_out = fit(name, cal)
                p = calibrator.predict(test.read(name))
                if rule in RULES:
                    t = c.threshold(rule, held_out, cal.right, target, cal.asked)
                else:
                    t = c.threshold("simple", p, test.right, target, test.asked)
                given.append(p >= t)
            every = np.concatenate(given)
            right = np.concatenate([test.right for _, test in runs.values()])

            def wrong_share(index, every=every, right=right):
                mine = index[every[index]]
                return 1 - right[mine].mean() if len(mine) else None

            count, wrong = int(every.sum()), int((1 - right[every]).sum())
            out.append(
                {
                    "target": target,
                    "rule": rule,
                    "answered": round(count / asked, 4),
                    "answered per run": [int(g.sum()) for g in given],
                    "wrong of answered": round(wrong / count, 4) if count else None,
                    "interval": group_bootstrap(rows, wrong_share) if count else None,
                    "wrong of asked": round(wrong / asked, 4),
                }
            )
    return out


def resplit(rows: list[dict], name: str, splits: int) -> list[dict]:
    """Does the promise hold in general, or was this one split lucky? Calibration and test part are
    mixed and split again, topic by topic, many times. Used to judge the rules, not to choose."""
    draw = np.random.default_rng(11)
    groups = sorted({r["group"] for r in rows})
    numbers = sorted({r["run"] for r in rows})
    counts = {(rule, t): [0, 0, 0, 0.0] for rule in RULES for t in TARGETS}
    for _ in range(splits):
        first = set(draw.permutation(groups)[: len(groups) // 2])
        one_run = numbers[draw.integers(len(numbers))]
        mine = [r for r in rows if r["run"] == one_run]
        cal = Part([r for r in mine if r["group"] in first])
        test = Part([r for r in mine if r["group"] not in first])
        if len(set(cal.right)) < 2:
            continue
        calibrator, held_out = fit(name, cal)
        p = calibrator.predict(test.read(name))
        for (rule, target), count in counts.items():
            given = p >= c.threshold(rule, held_out, cal.right, target, cal.asked)
            wrong = int((1 - test.right[given]).sum())
            share = wrong / test.asked if rule == "conformal" else wrong / max(given.sum(), 1)
            count[0] += 1
            count[1] += share <= target
            count[2] += share
            count[3] += given.sum() / test.asked
    return [
        {
            "rule": rule,
            "target": target,
            "error is a share of": "asked" if rule == "conformal" else "answered",
            "splits": n,
            "target met": round(met / n, 4),
            "mean error": round(float(error / n), 4),
            "mean answered": round(float(answered / n), 4),
        }
        for (rule, target), (n, met, error, answered) in counts.items()
    ]


def curves(after: dict, runs: dict, names: list[str]) -> dict:
    right = np.concatenate([test.right for _, test in runs.values()])
    raw = {
        name: np.concatenate([test.raw(name) for _, test in runs.values()])
        for name in names
        if c.SIGNALS[name][0]
    }
    rounded = lambda points: [[round(x, 4), round(y, 4)] for x, y in points]  # noqa: E731
    return {
        "reliability before": {name: c.bins(p, right) for name, p in raw.items()},
        "reliability after": {name: c.bins(after[name], right) for name in names},
        "risk by share answered": {
            name: rounded(c.risk_curve(np.round(after[name], 3), right)) for name in names
        },
    }


def paired(rows: list[dict], right, after: dict, best: str) -> dict:
    """Is the best signal better than the others at putting right answers before wrong ones? The
    same answers, drawn again and again; negative: the best signal has the lower error."""
    out = {}
    for name in after:
        if name == best:
            continue

        def difference(index, name=name):
            mine = c.aurc(after[best][index], right[index])
            return mine - c.aurc(after[name][index], right[index])

        out[name] = {
            "difference": round(float(difference(np.arange(len(right)))), 4),
            "interval": group_bootstrap(rows, difference),
        }
    return out


def measure(rows: list[dict], names: list[str], splits: int = SPLITS) -> dict:
    """Everything that both question sets have in common."""
    runs = {}
    for number in sorted({r["run"] for r in rows}):
        mine = [r for r in rows if r["run"] == number]
        runs[number] = tuple(
            Part([r for r in mine if r["part"] == part]) for part in ("calibration", "test")
        )
    table, after = calibration(runs, names)
    best = min(names, key=lambda n: table[n]["brier on the calibration part"]["mean"])
    right = np.concatenate([test.right for _, test in runs.values()])
    answered = [r for _, test in runs.values() for r in test.rows]
    mixed = np.random.default_rng(5)
    shuffled = [c.aurc(mixed.permutation(after[best]), right) for _ in range(200)]
    raw = {
        n: np.concatenate([t.raw(n) for _, t in runs.values()]) for n in names if c.SIGNALS[n][0]
    }
    return {
        "calibration": table,
        "best on the calibration part": best,
        "at least 90% sure": {
            "before": {n: sure(p, right) for n, p in raw.items()},
            "after": {n: sure(after[n], right) for n in names},
        },
        "abstention": abstention(runs, best),
        "new splits": resplit([r for r in rows if r["part"] != "development"], best, splits),
        "best against the others": paired(answered, right, after, best),
        "shuffled confidence": {
            "aurc": round(c.aurc(after[best], right), 4),
            "aurc, shuffled": mean(shuffled),
            "error without any rule": round(float(1 - right.mean()), 4),
        },
        "curves": curves(after, runs, names),
    }


def by_type(rows: list[dict], kept: set | None = None) -> dict:
    """What happens to each type of question. kept: the answers that a rule lets through."""
    table = {}
    for r in rows:
        silent = r["outcome"] == "silent" or (kept is not None and (r["id"], r["run"]) not in kept)
        result = "silent" if silent else r["outcome"]
        row = table.setdefault(r["type"], {"right": 0, "wrong": 0, "silent": 0})
        row[result] += 1
        if r["type"] == "conflict" and result == "wrong":
            row["one side only"] = row.get("one side only", 0) + r["one side"]
    return table


def wording(answers: dict) -> dict:
    """The model's own sentence against the grade of the one recommendation it rests on."""
    found = {}
    for a in answers["rows"]:
        if a["condition"] == "normal" and a["part"] != "development" and len(a["grades"]) == 1:
            strength, grade = a["grades"][0]
            row = found.setdefault(strength, {})
            result = grades.compare(a["sentence"], strength, grade)
            row[result] = row.get(result, 0) + 1
    return found


def ship(rows: list[dict], name: str, model: str) -> None:
    """What `cce ask` needs to know: the calibration answers of all runs, and the threshold."""
    cal = Part([r for r in rows if r["part"] == "calibration"])
    _, held_out = fit(name, cal)
    entry = {
        "signal": name,
        "rule": SHIPPED[0],
        "target": SHIPPED[1],
        "threshold": c.threshold(SHIPPED[0], held_out, cal.right, SHIPPED[1], cal.asked),
        "read": [np.round(x, 4).tolist() for x in cal.read(name)],
        "right": cal.right.tolist(),
    }
    known = json.loads(c.SHIPPED.read_text()) if c.SHIPPED.exists() else {}
    lines = [f" {json.dumps(m)}: {json.dumps(e)}" for m, e in (known | {model: entry}).items()]
    c.SHIPPED.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def shipped_rule(rows: list[dict], name: str) -> dict:
    """The rule that `cce ask` uses, fitted per run, on the test part and on the control."""
    normal = [r for r in rows if r["condition"] == "normal"]
    control = Part([r for r in rows if r["condition"] == "wrong guideline"])
    kept, control_kept = set(), []
    for number in sorted({r["run"] for r in normal}):
        cal = Part([r for r in normal if (r["run"], r["part"]) == (number, "calibration")])
        test = Part([r for r in normal if (r["run"], r["part"]) == (number, "test")])
        calibrator, held_out = fit(name, cal)
        t = c.threshold(SHIPPED[0], held_out, cal.right, SHIPPED[1], cal.asked)
        p = calibrator.predict(test.read(name))
        kept |= {(r["id"], r["run"]) for r, good in zip(test.rows, p >= t, strict=True) if good}
        control_kept.append(int((calibrator.predict(control.read(name)) >= t).sum()))
    test_rows = [r for r in normal if r["part"] == "test"]
    return {
        "rule": SHIPPED[0],
        "target": SHIPPED[1],
        "signal": name,
        "by type, without the rule": by_type(test_rows),
        "by type, with the rule": by_type(test_rows, kept),
        "wrong guideline": {
            "asked": control.asked,
            "answered without the rule": len(control.rows),
            "answered with the rule": mean(control_kept),
        },
    }


def everything(model: str) -> dict:
    answers = run.load(f"guidelines-{run.file_name(model)}")
    rows = guideline_rows(answers)
    result = {"model": answers["model"], "machine": answers["machine"]}
    result["guidelines"] = measure(rows, list(c.SIGNALS))
    best = result["guidelines"]["best on the calibration part"]
    result["guidelines"]["shipped rule"] = shipped_rule(
        [r | {"condition": "normal"} for r in rows]
        + [
            r | {"condition": "wrong guideline"} for r in guideline_rows(answers, "wrong guideline")
        ],
        best,
    )
    result["guidelines"]["wording"] = wording(answers)
    ship(rows, best, model)
    result["abstracts"] = measure(
        abstract_rows(run.load(f"abstracts-{run.file_name(model)}")), ["said", "repeated"]
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    name = "measured" if args.model == MODEL else f"measured-{run.file_name(args.model)}"
    result = json.loads(json.dumps(everything(args.model)))
    if args.check:
        if not close(result, run.load(name)):
            raise SystemExit(f"evals/results/{name}.json is not what the saved answers give")
        return print(f"{name}.json matches the saved answers")
    return run.save(name, result)


def close(a, b) -> bool:
    """Equal up to the last digits, which differ between machines."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    return abs(a - b) < 0.002 if isinstance(a, float) and isinstance(b, float) else a == b


if __name__ == "__main__":
    main()
