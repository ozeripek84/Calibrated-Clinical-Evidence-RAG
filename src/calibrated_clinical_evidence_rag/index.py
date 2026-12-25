"""Search over the cards with Qdrant, embedded: a folder on disk, no server.

The search by meaning (vectors) puts the cards in order. A second search, by words (BM25), does not
change the order; where it agrees is a signal for the confidence of an answer.
"""

import atexit
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from zlib import crc32

from qdrant_client import QdrantClient, models

from calibrated_clinical_evidence_rag import config, onnx
from calibrated_clinical_evidence_rag.guidelines import Card

NAME = "cards"
SHOWN = 6  # cards that the model reads
DEPTH = 20  # results of the search by words that count
STOP = set("a an and are as at be by do does for from has have in is it of on or the to who with "
           "what which when should can i my me if they their".split())  # fmt: skip


@dataclass(frozen=True)
class Hit:
    card: Card
    meaning: float  # cosine similarity
    meaning_rank: int  # from 1
    words_rank: int  # DEPTH + 1: not among the first DEPTH


def record(hits: list[Hit]) -> dict:
    """What is kept of a search: names and numbers, no text."""
    return {
        "cards": [h.card.id for h in hits],
        "topics": [h.card.topic for h in hits],
        "meaning": [round(h.meaning, 4) for h in hits],
        "words_rank": [h.words_rank for h in hits],
    }


def words(text: str) -> list[str]:
    found = (w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP)
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found]


def sparse(text: str, average: float | None = None) -> models.SparseVector:
    """BM25: here the part that depends on the text; Qdrant multiplies by the rarity of a word."""
    counts = Counter(words(text))
    length = 0.25 + 0.75 * counts.total() / average if average else None
    values = {crc32(w.encode()): n * 2.2 / (n + 1.2 * length) if length else 1.0
              for w, n in counts.items()}  # fmt: skip
    return models.SparseVector(indices=list(values), values=list(values.values()))


def body(card: Card) -> str:
    return f"{card.title}. {card.population}. {card.text}"


class Index:
    def __init__(self, client: QdrantClient, embed=onnx.embed) -> None:
        self.client, self.embed = client, embed

    def build(self, cards: list[Card]) -> None:
        self.client.create_collection(
            NAME,
            vectors_config={"meaning": models.VectorParams(size=384, distance="Cosine")},
            sparse_vectors_config={
                "words": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        average = sum(len(words(body(card))) for card in cards) / len(cards)
        points = [
            models.PointStruct(
                id=number,
                vector={
                    "meaning": self.embed(body(card)).tolist(),
                    "words": sparse(body(card), average),
                },
                payload=asdict(card),
            )
            for number, card in enumerate(cards)
        ]
        self.client.upsert(NAME, points)

    def search(self, question: str, limit: int = SHOWN) -> list[Hit]:
        def find(query, using: str, count: int) -> list:
            return self.client.query_points(NAME, query=query, using=using, limit=count).points

        by_words = [p.id for p in find(sparse(question), "words", DEPTH)]
        by_meaning = find(self.embed(question, query=True).tolist(), "meaning", limit)
        return [
            Hit(
                Card(**p.payload),
                p.score,
                rank,
                by_words.index(p.id) + 1 if p.id in by_words else DEPTH + 1,
            )
            for rank, p in enumerate(by_meaning, 1)
        ]


def build(cards: list[Card]) -> None:
    shutil.rmtree(config.DATA / "qdrant", ignore_errors=True)
    client = QdrantClient(path=str(config.DATA / "qdrant"))
    Index(client).build(cards)
    client.close()


@lru_cache(maxsize=1)
def index() -> Index:
    if not (config.DATA / "qdrant").exists():
        raise SystemExit("No index yet. Run: uv run cce setup")
    client = QdrantClient(path=str(config.DATA / "qdrant"))
    atexit.register(client.close)
    return Index(client)
