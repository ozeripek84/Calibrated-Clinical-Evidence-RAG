"""Write the tables and charts of the README from evals/results. --check: fail if they are old.

uv run python evals/readme.py [--check]
"""

import argparse
import json
import re

import charts
import measure
import run

README = run.config.ROOT / "README.md"
BY_HAND = run.config.ROOT / "evals" / "wording_by_hand.json"
DOCS = run.config.ROOT / "docs"
RULE = {
    "simple": "Simple: at most this share of the calibration answers was wrong",
    "conformal": "Conformal: at most this share of all questions gets a wrong answer",
    "certified": "Certified: at most this share of the answers is wrong, in 9 of 10 calibrations",
    "simple, chosen on the test part": "*Control: simple, chosen on the test part itself*",
}
TRIED = ("one-question", "prompt-insists-on-both-sides", "each-version-asked-on-its-own")
RAISED = (  # the words of the first under the grade of the second say too much
    "individual decision, graded insufficient evidence",
    "recommended, graded individual decision",
    "recommended, graded insufficient evidence",
    "recommended against, graded insufficient evidence",
)
TYPE = {
    "recommendation": "One recommendation answers it",
    "insufficient": "The guideline says: not enough evidence",
    "conflict": "Two versions or publishers differ",
    "not covered": "Not in the guidelines: silence is right",
}


def table(head: list[str], rows: list[list], words: int = 1) -> str:
    """words: how many columns at the left hold words; the others are numbers."""
    lines = [head, ["---"] * words + ["---:"] * (len(head) - words), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def percent(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def spread(m: dict | None, digits: int = 3) -> str:
    """Mean over the runs, and lowest to highest."""
    if m is None:
        return "–"
    if m["low"] == m["high"]:
        return f"{m['mean']:.{digits}f}"
    return f"{m['mean']:.{digits}f} ({m['low']:.{digits}f} to {m['high']:.{digits}f})"


def interval(low_high: list[float] | None) -> str:
    return "–" if low_high is None else f"{percent(low_high[0])} to {percent(low_high[1])}"


def of(part: dict) -> str:
    """right 45 of 50 (90%)"""
    if not part["answers"]:
        return "no answer is that sure"
    count = round(part["right"] * part["answers"])
    return f"{count} of {part['answers']} ({percent(part['right'])})"


def sure(m: dict) -> str:
    rows = []
    for name, after in m["at least 90% sure"]["after"].items():
        before = m["at least 90% sure"]["before"].get(name)
        rows.append([charts.NAME[name], of(before) if before else "–", of(after)])
    head = ["Confidence", "Right when it says 90% or more, before", "After calibration"]
    return table(head, rows)


def calibration(m: dict) -> str:
    rows = []
    for name, r in m["calibration"].items():
        before, after = r["before"] or {}, r["after"]
        best = name == m["best on the calibration part"]
        rows.append(
            [
                f"**{charts.NAME[name]}**" if best else charts.NAME[name],
                spread(before.get("ece")),
                spread(after["ece"]),
                spread(before.get("brier")),
                spread(after["brier"]),
                spread(after["aurc"]),
            ]
        )
    head = ["Confidence", "ECE before", "ECE after", "Brier before", "Brier after", "AURC"]
    return table(head, rows)


def share_wrong(r: dict) -> str:
    """With the interval, if there is anything to draw one from."""
    if r["wrong of answered"] is None:
        return "–"
    if r["wrong of answered"] == 0:
        return f"0 of {sum(r['answered per run'])}"
    return f"{100 * r['wrong of answered']:.1f}% ({interval(r['interval'])})"


def abstention(m: dict) -> str:
    rows = [
        [
            percent(r["target"]),
            RULE[r["rule"]],
            percent(r["answered"]),
            f"{100 * r['wrong of asked']:.1f}%",
            share_wrong(r),
        ]
        for r in m["abstention"]
    ]
    head = ["Target", "Rule", "Answered", "Wrong, of all asked", "Wrong, of the answers given"]
    return table(head, rows, 2)


def splits(m: dict) -> str:
    rows = [
        [
            percent(r["target"]),
            r["rule"].capitalize(),
            r["error is a share of"],
            f"{100 * r['mean error']:.1f}%",
            percent(r["target met"]),
            percent(r["mean answered"]),
        ]
        for r in sorted(m["new splits"], key=lambda r: r["target"])
    ]
    head = ["Target", "Rule", "Error as a share of", "Mean error", "Splits that met the target",
            "Answered"]  # fmt: skip
    return table(head, rows, 3)


def types(m: dict) -> str:
    rule, rows = m["shipped rule"], []
    for kind, name in TYPE.items():
        cells = []
        for key in ("by type, without the rule", "by type, with the rule"):
            r = rule[key].get(kind, {"right": 0, "wrong": 0, "silent": 0})
            cells += [r["right"], r["wrong"], r["silent"]]
        rows.append([name, sum(cells[:3]), *cells])
    head = ["Question", "Asked", "Right", "Wrong", "Silent", "Right, with the rule", "Wrong",
            "Silent"]  # fmt: skip
    return table(head, rows)


def wording(m: dict) -> str:
    order = ["same", "raised", "reversed", "lowered", "unclear"]
    rows = [
        [strength.capitalize(), sum(found.values()), *(found.get(k, 0) for k in order)]
        for strength, found in m["wording"].items()
    ]
    head = ["The guideline's grade means", "Sentences", "Same strength", "Raised", "Reversed",
            "Lowered", "Unclear"]  # fmt: skip
    return table(head, rows)


def headline(m: dict) -> str:
    """The answer to the one question of this repository, in words."""
    g = m["guidelines"]
    best = g["best on the calibration part"]
    after, said = g["at least 90% sure"]["after"][best], g["at least 90% sure"]["before"]["said"]
    rule = next(
        r
        for r in g["abstention"]
        if (r["rule"], r["target"]) == (g["shipped rule"]["rule"], g["shipped rule"]["target"])
    )
    error = g["shuffled confidence"]["error without any rule"]
    now = (
        f"it is right {percent(after['right'])} of the time ({after['answers']} of the "
        f"{after['of']} test answers in three runs)"
        if after["answers"]
        else "is something it never says: no test answer is that sure"
    )
    return (
        f"**When the model itself says 90% or more, it is right {percent(said['right'])} of the "
        f"time. When the calibrated confidence says 90% or more, {now}.** Without a rule for "
        f"silence, {percent(error)} of the answers are wrong. With the rule, "
        f"{percent(rule['answered'])} of the test questions get an answer, "
        f"{percent(rule['wrong of answered'])} of these answers are wrong (95% interval "
        f"{interval(rule['interval'])}), and {percent(rule['wrong of asked'])} of all questions "
        f"asked get a wrong answer; the target was {percent(rule['target'])}."
    )


def controls(m: dict) -> str:
    g, noticed = m["guidelines"], run.load("grades")["changed grade, noticed"]
    mixed, wrong = g["shuffled confidence"], g["shipped rule"]["wrong guideline"]
    leak = {r["target"]: r for r in g["abstention"] if "test part" in r["rule"]}
    fair = {r["target"]: r for r in g["abstention"] if r["rule"] == "simple"}
    higher = [v for k, v in noticed.items() if k in RAISED]
    silent = [wrong["asked"] - wrong["answered without the rule"]]
    silent.append(wrong["asked"] - wrong["answered with the rule"]["mean"])
    rows = [
        [
            "Confidence shuffled among the answers",
            "It must stop helping",
            f"AURC {mixed['aurc']:.3f} becomes {spread(mixed['aurc, shuffled'])}; "
            f"answering everything is {mixed['error without any rule']:.3f}",
        ],
        [
            "Recommendations about something else",
            "It must stay silent",
            f"Silent {silent[0]} of {wrong['asked']} times; with the rule, {silent[1]:.1f}",
        ],
        [
            "A text put under a weaker grade, so that it says too much",
            "The check must notice",
            f"{sum(n for n, _ in higher)} of {sum(n for _, n in higher)} noticed",
        ],
        [
            "Threshold chosen on the test part itself",
            "It looks better than it is",
            "Wrong answers "
            + "; ".join(
                f"{percent(leak[t]['wrong of answered'])} instead of "
                f"{percent(fair[t]['wrong of answered'])} at target {percent(t)}"
                for t in leak
            ),
        ],
    ]
    return table(["Something is broken on purpose", "What must happen", "What happened"], rows, 3)


def paired(m: dict) -> str:
    best = charts.NAME[m["best on the calibration part"]]
    rows = [
        [charts.NAME[n], f"{r['difference']:+.3f}", "{:+.3f} to {:+.3f}".format(*r["interval"])]
        for n, r in m["best against the others"].items()
    ]
    return table([f'AURC of "{best}" minus AURC of', "Difference", "95% interval"], rows)


def search(_: dict) -> str:
    found = run.load("search")
    rows = [
        [name.capitalize(), *row.values()]
        for name, row in found["all needed cards among the"].items()
    ]
    asked = found["questions with an answer"]
    head = [f"Everything needed is among the ({asked} questions)", "First 1", "First 3", "First 6"]
    return table(head, rows)


def by_hand(m: dict) -> str:
    """The grade check against the labels in evals/wording_by_hand.json."""
    labels = json.loads(BY_HAND.read_text())
    found = {
        (r["id"], r["run"]): r["wording"]
        for r in run.load(f"guidelines-{run.file_name(m['model'])}")["rows"]
        if r["condition"] == "normal" and "wording" in r
    }
    rows = []
    for name, part, then in (
        ("First 60, check as it was", "first 60", True),
        ("First 60, corrected check", "first 60", False),
        ("Next 60, corrected check", "next 60", False),
    ):
        pairs = [
            (
                r["label"] != "same",
                (r["check then"] if then else found[r["id"], r["run"]]) != "same",
            )
            for r in labels[part]
        ]
        changed = [check for label, check in pairs if label]
        same = [check for label, check in pairs if not label]
        rows.append([name, f"{sum(changed)} of {len(changed)}", f"{sum(same)} of {len(same)}"])
    head = ["Sentences read by hand", "Changed strength, noticed", "Same strength, false alarm"]
    return table(head, rows)


def cost(m: dict) -> str:
    rows = run.load(f"guidelines-{run.file_name(m['model'])}")["rows"]
    seconds = sum(r["seconds"] for r in rows) / len(rows)
    return (
        f"Asking six times is slow: {seconds / 60:.1f} minutes for one question on average "
        f"({m['machine']}; no graphics card)."
    )


def development(_: dict) -> str:
    """Three ways to get both sides of a conflict, tried on the development questions."""
    asked, rows = {q["id"]: q for q in run.questions("development")}, []
    for file in TRIED:
        result = run.load(f"development-{file}")
        found = {True: [0, 0], False: [0, 0]}
        for r in result["rows"]:
            q = asked[r["id"]]
            good = measure.outcome(q, r["chosen"]) == ("right" if q["cards"] else "silent")
            count = found[q["type"] == "conflict"]
            count[0] += good
            count[1] += 1
        cells = [f"{good} of {count}" for good, count in found.values()]
        rows.append([result["variant"].capitalize(), *cells])
    return table(["Development questions", "Both sides shown", "Other questions right"], rows)


BLOCKS = {
    "headline": headline,
    "controls": controls,
    "paired": lambda m: paired(m["guidelines"]),
    "search": search,
    "by hand": by_hand,
    "cost": cost,
    "development": development,
    "sure": lambda m: sure(m["guidelines"]),
    "calibration": lambda m: calibration(m["guidelines"]),
    "abstention": lambda m: abstention(m["guidelines"]),
    "splits": lambda m: splits(m["guidelines"]),
    "types": lambda m: types(m["guidelines"]),
    "wording": lambda m: wording(m["guidelines"]),
    "abstracts sure": lambda m: sure(m["abstracts"]),
    "abstracts": lambda m: calibration(m["abstracts"]),
    "abstracts abstention": lambda m: abstention(m["abstracts"]),
}


def drawings(m: dict) -> dict[str, str]:
    g = m["guidelines"]
    asked = sum(sum(r.get(k, 0) for k in ("right", "wrong", "silent"))
                for r in g["shipped rule"]["by type, without the rule"].values())  # fmt: skip
    silent = sum(r["silent"] for r in g["shipped rule"]["by type, without the rule"].values())
    error = g["shuffled confidence"]["error without any rule"]
    return {
        "reliability.svg": charts.reliability(g["curves"]),
        "risk.svg": charts.risk(g["curves"], 1 - silent / asked, error),
    }


def fill(text: str, m: dict) -> str:
    """The text between <!-- name --> and <!-- /name --> is replaced."""
    for name in re.findall(r"<!-- /(.+?) -->", text):
        block = f"<!-- {name} -->\n{BLOCKS[name](m)}\n<!-- /{name} -->"
        text = re.sub(f"<!-- {name} -->.*?<!-- /{name} -->", lambda _, b=block: b, text, flags=re.S)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    m = run.load("measured")
    files = {README: fill(README.read_text(), m)}
    files |= {DOCS / name: svg for name, svg in drawings(m).items()}
    for file, content in files.items():
        if check and (not file.exists() or file.read_text() != content):
            raise SystemExit(f"{file.name} is out of date: uv run python evals/readme.py")
        if not check:
            file.parent.mkdir(exist_ok=True)
            file.write_text(content)
    print("README and charts match the results" if check else "README and charts written")


if __name__ == "__main__":
    main()
