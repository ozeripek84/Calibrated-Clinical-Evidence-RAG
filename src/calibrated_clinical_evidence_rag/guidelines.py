"""The guidelines: where they are, how they are fetched and how a page becomes cards.

A card is one recommendation: for whom, what, and the grade that the guideline itself gives it.
The repository holds only the list of pages (sources.json). The texts stay with their publishers:
`cce setup` fetches the pages, slowly, and writes the cards to data/.
"""

import hashlib
import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup

from calibrated_clinical_evidence_rag import config
from calibrated_clinical_evidence_rag.grades import CDC_CATEGORIES, USPSTF_GRADES

SOURCES = Path(__file__).with_name("sources.json")
CDC_NOISE = re.compile(  # numbers of references, pointers to boxes, footnote marks
    r"\s*\( ?(\d[\d, –]*|see [^)]*|new recommendation|existing recommendations|Box \d|Figure \d)\)"
    r"|\*"
)
WAIT_SECONDS = 5  # robots.txt of uspstf.ahrq.gov: Crawl-delay: 5


@dataclass(frozen=True)
class Card:
    id: str  # "<page>#<number of the recommendation on the page>"
    page: str
    topic: str  # the same for all versions and publishers of one topic
    publisher: str
    title: str
    date: str  # ISO
    current: bool  # False: the publisher has replaced this version
    section: str
    population: str
    text: str
    grade: str  # as the guideline prints it
    strength: str  # what that grade means, see grades.py
    url: str


def sources() -> list[dict]:
    return json.loads(SOURCES.read_text())


def clean(element) -> str:
    text = re.sub(r"\s+", " ", element.get_text(" ", strip=True)).strip()
    return re.sub(r" ([.,;:)])", r"\1", text)


def fingerprint(cards: list[Card]) -> str:
    """Changes when a publisher changes a recommendation after the numbers were measured."""
    text = json.dumps([(c.population, c.text, c.grade) for c in cards])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def parse(html: str, source: dict) -> list[Card]:
    page = BeautifulSoup(html, "html.parser")
    rows = _uspstf(page, source) if source["publisher"] == "USPSTF" else _cdc(page, source)
    shared = {k: source[k] for k in ("page", "publisher", "title", "date", "current", "url")}
    return [
        Card(id=f"{source['page']}#{number}", **shared, **row) for number, row in enumerate(rows, 1)
    ]


def _uspstf(page: BeautifulSoup, source: dict) -> list[dict]:
    rows = []
    for row in page.select("tr.spec_recom"):
        population, text, grade = (clean(cell) for cell in row.find_all("td"))
        rows.append(
            {
                "topic": source["topic"],
                "section": "Recommendation Summary",
                "population": population,
                "text": text,
                "grade": grade,
                "strength": USPSTF_GRADES[grade],
            }
        )
    return rows


def _cdc(page: BeautifulSoup, source: dict) -> list[dict]:
    """These reports have no table. sources.json gives the first words of every recommendation,
    for whom it is and, where the report prints no grade, how strong its words are."""
    texts = [clean(e) for e in page.find_all(["li", "p"])]
    rows = []
    for item in source["recommendations"]:
        text = next((t[t.index(item["from"]) :] for t in texts if item["from"] in t), None)
        if text is None:
            raise ValueError(f"{source['page']}: {item['from']!r} is not on the page")
        if "until" in item:
            text = text[: text.index(item["until"])].rstrip()
        text = f"{item.get('lead', '')} {CDC_NOISE.sub('', text)}".strip().replace("--", "–")
        row = {k: item[k] for k in ("topic", "section", "population")}
        if grade := re.search(r"\s*\(recommendation category: (\w); evidence type: (\d)\)", text):
            text = text.replace(grade[0], "")
            row["grade"] = f"category {grade[1]}, evidence type {grade[2]}"
            row["strength"] = CDC_CATEGORIES[grade[1]]
        else:
            row["grade"], row["strength"] = "not graded", item["strength"]
        rows.append(row | {"text": text})
    return rows


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8", "replace")


def fetch() -> list[Card]:
    """Every page once; what is already in data/pages is not asked for again."""
    folder = config.DATA / "pages"
    folder.mkdir(parents=True, exist_ok=True)
    cards, changed = [], []
    todo = [s for s in sources() if not (folder / f"{s['page']}.html").exists()]
    if todo:
        minutes = len(todo) * (WAIT_SECONDS + 1) / 60
        print(f"{len(todo)} pages to fetch, one every {WAIT_SECONDS} s: {minutes:.0f} minutes.")
    for source in sources():
        file = folder / f"{source['page']}.html"
        if not file.exists():
            html = _get(source["url"])
            if not parse(html, source):
                raise ValueError(f"no recommendation found on {source['url']}")
            file.write_text(html)
            time.sleep(WAIT_SECONDS)
        found = parse(file.read_text(), source)
        if fingerprint(found) != source["fingerprint"]:
            changed.append(source["url"])
        cards += found
    for url in changed:
        print(f"Changed since the measurement: {url}")
    lines = [json.dumps(asdict(card)) for card in cards]
    (config.DATA / "cards.jsonl").write_text("\n".join(lines) + "\n")
    return cards


def load() -> list[Card]:
    file = config.DATA / "cards.jsonl"
    if not file.exists():
        raise SystemExit("No guidelines yet. Run: uv run cce setup")
    return [Card(**json.loads(line)) for line in file.read_text().splitlines()]
