"""Write the tables and charts of the README from evals/results. --check: fail if they are old.

uv run python evals/readme.py [--check]
"""

import argparse
import re

import charts
import measure
import run

README = run.config.ROOT / "README.md"
DOCS = run.config.ROOT / "docs"
RULE = {
    "simple": "Simple: at most this share of the calibration answers was wrong",
    "conformal": "Conformal: at most this share of all questions gets a wrong answer",
    "certified": "Certified: at most this share of the answers is wrong, in 9 of 10 calibrations",
    "simple, chosen on the test part": "*Control: simple, chosen on the test part itself*",
}
TRIED = ("one-question", "prompt-insists-on-both-sides", "each-version-asked-on-its-own")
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


def abstention(m: dict) -> str:
    rows = [
        [
            percent(r["target"]),
            RULE[r["rule"]],
            percent(r["answered"]),
            percent(r["wrong of asked"]),
            f"{percent(r['wrong of answered'])} ({interval(r['interval'])})"
            if r["wrong of answered"] is not None
            else "–",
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
