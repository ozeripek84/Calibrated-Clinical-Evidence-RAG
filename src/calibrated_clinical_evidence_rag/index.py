"""Search over the cards with Qdrant, embedded: a folder on disk, no server.

Two searches look at every question: one by meaning (vectors) and one by words (BM25). Their
results are merged by rank. Where they agree is also a signal for the confidence of an answer.
"""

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
DEPTH = 20  # results of each search that are merged
STOP = set("a an and are as at be by do does for from has have in is it of on or the to who with "
           "what which when should can i my me if they their".split())  # fmt: skip


@dataclass(frozen=True)
class Hit:
    card: Card
    score: float  # merged
    meaning: float  # cosine similarity
    meaning_rank: int  # from 1; DEPTH + 1: not found by this search
    words_rank: int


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
        def one(query, using: str) -> dict[str, tuple[int, float, Card]]:
            points = self.client.query_points(NAME, query=query, using=using, limit=DEPTH).points
            return {p.payload["id"]: (rank, p.score, Card(**p.payload))
                    for rank, p in enumerate(points, 1)}  # fmt: skip

        meaning = one(self.embed(question, query=True).tolist(), "meaning")
        by_words = one(sparse(question), "words")
        missing = (DEPTH + 1, 0.0, None)
        hits = []
        for key in meaning | by_words:
            m_rank, m_score, card = meaning.get(key, missing)
            w_rank, _, w_card = by_words.get(key, missing)
            score = 1 / (60 + m_rank) + 1 / (60 + w_rank)
            hits.append(Hit(card or w_card, score, m_score, m_rank, w_rank))
        return sorted(hits, key=lambda h: (-h.score, h.card.id))[:limit]


def build(cards: list[Card]) -> None:
    shutil.rmtree(config.DATA / "qdrant", ignore_errors=True)
    client = QdrantClient(path=str(config.DATA / "qdrant"))
    Index(client).build(cards)
    client.close()


@lru_cache(maxsize=1)
def index() -> Index:
    if not (config.DATA / "qdrant").exists():
        raise SystemExit("No index yet. Run: uv run cce setup")
    return Index(QdrantClient(path=str(config.DATA / "qdrant")))
