"""The two charts of the README as SVG, drawn from evals/results/measured.json."""

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
# Slots 1 to 4 of a palette checked for colour-blind readers. A signal keeps its colour.
COLOR = {"said": "#257de0", "search": "#f47230", "repeated": "#00b894", "all together": "#f2a600"}
NAME = {
    "said": "The model's own number",
    "search": "Search signals",
    "repeated": "Same answer when asked again",
    "all together": "All together",
}
TITLE = "The fewer questions it answers, the fewer mistakes it makes"
FEWEST = 10  # answers that a dot of the reliability curve must stand for
BEFORE, AFTER = "#f47230", "#257de0"


def text(x, y, words, size=12, color=MUTED, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1.0, dash="") -> str:
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dashes}/>'
    )


def path(points, color) -> str:
    d = " ".join(f"{'L' if i else 'M'}{x:.1f} {y:.1f}" for i, (x, y) in enumerate(points))
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )


def dot(x, y, color, radius=4.5) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" '
        f'stroke="{SURFACE}" stroke-width="2"/>'
    )


def svg(width, height, title, parts) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{title}" '
        'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">\n'
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )


def reliability(curves: dict) -> str:
    """One panel per signal: confidence against the share that is right, before and after."""
    size, gap, left, top = 230, 48, 58, 92
    names = list(curves["reliability before"])
    width, height = left + len(names) * (size + gap) - gap + 24, top + size + 58
    parts = [
        text(20, 28, "When it says 90%, is it right 90% of the time?", 17, INK, weight=600),
        dot(26, 50, BEFORE), text(36, 54, "Before calibration"),
        dot(166, 50, AFTER), text(176, 54, "After calibration"),
        line(294, 50, 316, 50, MUTED, 1.5, "6 4"), text(322, 54, "Perfect: both are the same"),
        text(550, 54, f"Bigger dot: more answers. Fewer than {FEWEST}: not drawn"),
    ]  # fmt: skip
    for number, name in enumerate(names):
        x0, y0 = left + number * (size + gap), top + size
        parts.append(text(x0, top - 10, NAME[name], 13, INK, weight=600))
        for tick in (0, 25, 50, 75, 100):
            at = size * tick / 100
            parts.append(line(x0, y0 - at, x0 + size, y0 - at))
            parts.append(text(x0 + at, y0 + 17, f"{tick}%", 11, anchor="middle"))
            if number == 0:
                parts.append(text(x0 - 8, y0 - at + 4, f"{tick}%", 11, anchor="end"))
        parts.append(line(x0, y0, x0 + size, top, MUTED, 1.5, "6 4"))
        for kind, color in (("before", BEFORE), ("after", AFTER)):
            points = curves[f"reliability {kind}"][name]
            total = sum(p["n"] for p in points)
            points = [p for p in points if p["n"] >= FEWEST]
            places = [(x0 + size * p["confidence"], y0 - size * p["right"], p["n"]) for p in points]
            parts.append(path([(x, y) for x, y, _ in places], color))
            parts += [dot(x, y, color, 4.5 + 7 * (n / total) ** 0.5) for x, y, n in places]
    middle = left + (width - left - 24) / 2
    parts.append(text(middle, height - 12, "Confidence", 12, anchor="middle"))
    parts.append(
        f'<g transform="rotate(-90 16 {top + size / 2})">'
        + text(16, top + size / 2, "Answers that are right", 12, anchor="middle")
        + "</g>"
    )
    return svg(width, height, "Reliability curves before and after calibration", parts)


def risk(curves: dict, asked_share: float, error: float) -> str:
    """The error rate among the answers given, when only the most confident ones are given."""
    wide, high, left, top, right = 560, 280, 58, 76, 200
    lines = curves["risk by share answered"]
    most = max(y for points in lines.values() for _, y in points)
    limit = max(0.1, -(-max(most, error) * 100 // 10) / 10)
    x = lambda share: left + wide * share  # noqa: E731
    y = lambda wrong: top + high * (1 - wrong / limit)  # noqa: E731
    parts = [
        text(20, 28, TITLE, 17, INK, weight=600),
        text(20, 50, "Each line gives the most confident answers first. Lower is better."),
    ]  # fmt: skip
    for step in range(round(limit * 10) + 1):
        parts.append(line(left, y(step / 10), left + wide, y(step / 10)))
        parts.append(text(left - 8, y(step / 10) + 4, f"{step * 10}%", 11, anchor="end"))
    for tick in (0, 20, 40, 60, 80, 100):
        parts.append(text(x(tick / 100), top + high + 17, f"{tick}%", 11, anchor="middle"))
    parts.append(line(left, y(error), left + wide, y(error), MUTED, 1.5, "6 4"))
    parts.append(text(left + wide + 10, y(error) + 4, f"Answers everything: {error:.0%} wrong"))
    for name, points in lines.items():
        places = [(x(share * asked_share), y(wrong)) for share, wrong in points if share >= 0.05]
        parts.append(path(places, COLOR[name]))
    for number, name in enumerate(lines):
        at = top + high - 14 - 20 * (len(lines) - 1 - number)
        parts.append(line(left + wide + 12, at, left + wide + 32, at, COLOR[name], 3))
        parts.append(text(left + wide + 38, at + 4, NAME[name]))
    parts.append(
        text(left + wide / 2, top + high + 40, "Test questions that get an answer", anchor="middle")
    )
    parts.append(
        f'<g transform="rotate(-90 16 {top + high / 2})">'
        + text(16, top + high / 2, "Answers that are wrong", anchor="middle")
        + "</g>"
    )
    return svg(left + wide + right + 40, top + high + 56, "Risk by share answered", parts)
