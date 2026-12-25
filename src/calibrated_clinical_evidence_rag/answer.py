"""From a question to an answer that cites its recommendations and keeps their grade.

The model only chooses among the cards that the search found, writes one sentence and says how sure
it is. Everything that must not go wrong is done by code: the citation and the grade come from the
card, a sentence that is stronger than the grade is replaced by the guideline's own words, and
several publishers or versions are shown side by side instead of being melted into one answer.
"""

import json
import random
from dataclasses import dataclass

from calibrated_clinical_evidence_rag import grades, llm
from calibrated_clinical_evidence_rag.guidelines import Card

SAMPLES = 5  # how often the question is asked again to see whether the answer stays the same
SAMPLE_TEMPERATURE = 0.8
LONGEST = 100  # words of a card that the model reads; 4 of the 209 cards have more

SYSTEM = """You answer questions from guideline recommendations. You get a question and numbered \
recommendations. Each one has a publisher, a date, the people it is for, a grade and a text.

1. "cards": the numbers of the recommendations that answer the question. Compare the topic, the \
age and the condition of the person with each recommendation. Usually exactly one fits. If two \
publishers, or an older and a newer version, both speak about this person, give both numbers.
2. If no recommendation is about what was asked, "cards" is an empty list. A recommendation about \
a similar disease, another age group or another service does not answer the question. Never answer \
from your own knowledge.
3. "sentence": one sentence that answers the question with the strength of the grade and no more.
   Grade A or B, or category A: the service is recommended. Grade C or category B: it is an \
individual decision. Grade D: it is recommended against. Grade I: the evidence is insufficient, \
which is neither a yes nor a no. Not graded: say what the text says.
4. "confidence": from 0 to 100, how likely it is that you chose exactly the right \
recommendations."""

SCHEMA = {
    "type": "object",
    "properties": {
        "cards": {"type": "array", "items": {"type": "integer"}},
        "sentence": {"type": "string"},
        "confidence": {"type": "integer"},
    },
    "required": ["cards", "sentence", "confidence"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Reply:
    """What the model said. No cards: it found nothing that answers the question."""

    cards: tuple[str, ...]  # ids, sorted
    sentence: str
    said: float  # its own confidence, 0 to 1
    tokens_in: int = 0
    tokens_out: int = 0
    readable: bool = True  # False: cut off or not in the shape asked for, so it says nothing


def show(number: int, card: Card) -> str:
    version = "current" if card.current else "older version, replaced since"
    text = " ".join(card.text.split()[:LONGEST])
    return (
        f"[{number}] {card.publisher}, {card.title}, {card.date[:4]} ({version})\n"
        f"For: {card.population}\nGrade: {card.grade}\n{text}"
    )


def prompt(question: str, cards: list[Card]) -> str:
    shown = "\n\n".join(show(number, card) for number, card in enumerate(cards, 1))
    return f"Recommendations:\n\n{shown}\n\nQuestion: {question}"


def choose(question: str, cards: list[Card], seed: int, temperature: float) -> Reply:
    done = llm.complete(SYSTEM, prompt(question, cards), SCHEMA, seed, temperature)
    try:
        data = json.loads(done.text)
        chosen = {cards[n - 1].id for n in data["cards"] if 1 <= n <= len(cards)}
        said = min(max(float(data["confidence"]), 0), 100) / 100
        reply = (tuple(sorted(chosen)), str(data["sentence"]), said)
    except (ValueError, KeyError, TypeError):
        return Reply((), "", 0.0, done.input_tokens, done.output_tokens, readable=False)
    return Reply(*reply, done.input_tokens, done.output_tokens)


def ask(question: str, cards: list[Card], seed: int = 0, temperature: float = 0.3) -> Reply:
    """If another version or publisher speaks about the same topic, the model is asked a second
    time with only those cards. Asked once with all of them, it names the newest and is silent
    about the rest."""
    first = choose(question, cards, seed, temperature)
    chosen = [card for card in cards if card.id in first.cards]
    topics, pages = {card.topic for card in chosen}, {card.page for card in chosen}
    others = [card for card in cards if card.topic in topics and card.page not in pages]
    if not others:
        return first
    second = choose(question, others, seed, temperature)
    return Reply(
        tuple(sorted(first.cards + second.cards)),
        first.sentence,
        min(first.said, second.said) if second.cards else first.said,
        first.tokens_in + second.tokens_in,
        first.tokens_out + second.tokens_out,
        second.readable,
    )


def ask_again(question: str, cards: list[Card], seed: int, samples: int = SAMPLES) -> list[Reply]:
    """The same question and cards, each time in another order."""
    replies = []
    for number in range(samples):
        order = random.Random(f"{seed}/{number}").sample(cards, len(cards))
        replies.append(ask(question, order, 1000 * seed + number, SAMPLE_TEMPERATURE))
    return replies


def cite(card: Card) -> str:
    version = "" if card.current else ", replaced by a newer version"
    grade = f"grade {card.grade}" if card.publisher == "USPSTF" else card.grade
    return (
        f"{card.publisher}, {card.title}, {card.date}{version}, {card.section}, "
        f"{grade} ({card.strength}) {card.url}"
    )


def write(reply: Reply, cards: list[Card]) -> str:
    """The text for the reader."""
    chosen = sorted((c for c in cards if c.id in reply.cards), key=lambda c: c.date, reverse=True)
    if len({c.page for c in chosen}) > 1:
        parts = [f"- For {c.population}: {c.text}\n  {cite(c)}" for c in chosen]
        differ = len({c.strength for c in chosen}) > 1
        note = "They do not say the same." if differ else "Compare for whom each one is."
        head = f"{len(chosen)} recommendations speak about this. {note} Newest first:"
        return "\n".join([head, *parts])
    sentence = reply.sentence
    if any(grades.compare(sentence, c.strength, c.grade) != "same" for c in chosen):
        sentence = " ".join(c.text for c in chosen)
    return "\n".join([sentence, *(f"  {cite(c)}" for c in chosen)])
