"""Invented guidelines, a search without a model file, and a language model that is a function."""

import json
import zlib

import numpy as np
import pytest
from qdrant_client import QdrantClient

from calibrated_clinical_evidence_rag import guidelines, llm
from calibrated_clinical_evidence_rag.index import Index, words

PAGE = """<h1>Bananas: Screening</h1><table><tr><th>Population</th><th>Recommendation</th></tr>
<tr class="spec_recom gradeB"><td>Adults 40 to
 60 years</td><td>The panel recommends one banana a day.</td><td><span> B</span></td></tr>
<tr class="spec_recom gradeI"><td>Children</td><td>The panel concludes that the evidence is
insufficient to assess bananas.</td><td> I</td></tr></table>"""

OLD_PAGE = """<table><tr class="spec_recom"><td>Adults 50 to 60 years</td>
<td>The panel recommends against bananas.</td><td>D</td></tr></table>"""

REPORT = """<ul><li>All adults should eat an apple ( 3 , 7 ) (see Box 2).<ul><li>Not on
Sundays.</li></ul></li><li>Pears need a decision (recommendation category: B; evidence type: 4).
</li></ul>"""

COMMON = {"date": "2024-05-01", "current": True, "url": "https://example.org/x"}
BANANAS = COMMON | {"page": "bananas-2024", "publisher": "USPSTF", "topic": "bananas",
                    "title": "Bananas: Screening"}  # fmt: skip
OLD_BANANAS = BANANAS | {"page": "bananas-2016", "date": "2016-05-01", "current": False}
FRUIT = COMMON | {
    "page": "fruit-2022",
    "publisher": "CDC",
    "title": "Fruit",
    "date": "2022-01-01",
    "recommendations": [
        {
            "topic": "apples",
            "section": "Apples",
            "population": "Adults",
            "from": "All adults should",
            "until": "Not on",
            "strength": "recommended",
        },
        {"topic": "pears", "section": "Pears", "population": "Adults", "from": "Pears need"},
    ],
}


def embed(text: str, query: bool = False) -> np.ndarray:
    """Similar words, similar vector."""
    vector = np.full(384, 0.01)
    for word in words(text):
        vector[zlib.crc32(word.encode()) % 384] += 1
    return vector / np.linalg.norm(vector)


@pytest.fixture
def cards():
    pages = [(PAGE, BANANAS), (OLD_PAGE, OLD_BANANAS), (REPORT, FRUIT)]
    return [card for html, source in pages for card in guidelines.parse(html, source)]


@pytest.fixture
def index(cards):
    made = Index(QdrantClient(":memory:"), embed)
    made.build(cards)
    return made


@pytest.fixture
def model(monkeypatch):
    """model(f): from now on f(message, seed) is the language model. It returns the reply."""

    def use(reply):
        def complete(system, message, schema, seed=0, temperature=0.3):
            text = reply(message, seed)
            return llm.Completion(text if isinstance(text, str) else json.dumps(text), 10, 5)

        monkeypatch.setattr(llm, "complete", complete)

    return use
