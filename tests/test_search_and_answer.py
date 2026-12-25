import argparse

import pytest

from calibrated_clinical_evidence_rag import answer, cli
from calibrated_clinical_evidence_rag.index import record


def newest(*numbers, sentence="Yes.", confidence=90):
    """A model that sees the current version, and finds nothing if it gets only the older one."""

    def reply(message, seed):
        found = list(numbers) if "one banana a day" in message else []
        return {"cards": found, "sentence": sentence, "confidence": confidence if found else 0}

    return reply


def test_search_finds_the_topic_and_ranks_words(index):
    hits = index.search("a banana for adults", limit=3)
    assert {h.card.topic for h in hits[:2]} == {"bananas"}
    assert [h.meaning_rank for h in hits] == [1, 2, 3]
    assert hits[0].words_rank <= 3
    assert record(hits)["topics"][0] == "bananas"


def test_the_reply_points_to_cards_and_ignores_numbers_that_do_not_exist(cards, model):
    model(newest(1, 9, 0, confidence=140))
    reply = answer.ask("banana?", cards)
    assert (reply.cards, reply.said) == (("bananas-2024#1",), 1.0)


def test_a_broken_reply_is_not_sold_as_a_gap_in_the_guidelines(index, cards, model, monkeypatch):
    model(lambda message, seed: '{"cards": [1')
    reply = answer.ask("banana?", cards)
    assert (reply.cards, reply.readable) == ((), False)
    monkeypatch.setattr("calibrated_clinical_evidence_rag.index.index", lambda: index)
    with pytest.raises(SystemExit, match="could not be read"):
        cli.ask(argparse.Namespace(question="banana?"))


def test_asking_again_changes_the_order_but_not_the_meaning_of_the_numbers(cards, model):
    orders = set()

    def reply(message, seed):
        if "one banana a day" not in message:
            return {"cards": [], "sentence": "", "confidence": 0}
        orders.add(message)
        number = message.index("one banana a day")
        return {"cards": [message[:number].count("\n[") + message.startswith("[")],
                "sentence": "", "confidence": 50}  # fmt: skip

    model(reply)
    replies = answer.ask_again("banana?", cards, seed=1)
    assert len(orders) > 1
    assert {r.cards for r in replies} == {("bananas-2024#1",)}


def test_a_sentence_stronger_than_the_grade_is_replaced(cards, model):
    model(newest(2, sentence="It is advised."))
    text = answer.write(answer.ask("Bananas for children?", cards), cards)
    assert "advised" not in text
    assert text.startswith("The panel concludes that the evidence is insufficient")
    assert "grade I (insufficient evidence)" in text


def test_a_faithful_sentence_stays_and_is_cited(cards, model):
    said = "The panel recommends a daily banana."
    model(newest(1, sentence=said))
    text = answer.write(answer.ask("At 45?", cards), cards)
    assert text.startswith(said)
    assert "2024-05-01, Recommendation Summary, grade B (recommended) https://" in text


def test_the_other_version_is_asked_on_its_own(cards, model):
    asked = []

    def reply(message, seed):
        asked.append(message)
        return {"cards": [1], "sentence": "Yes.", "confidence": 100 - 30 * len(asked)}

    model(reply)
    result = answer.ask("At 55?", cards)
    assert len(asked) == 2 and "one banana a day" not in asked[1] and "apple" not in asked[1]
    assert result.cards == ("bananas-2016#1", "bananas-2024#1")
    assert result.said == 0.4 and result.tokens_in == 20


def test_two_versions_are_shown_side_by_side(cards, model):
    model(lambda message, seed: {"cards": [1, 3], "sentence": "Yes, always.", "confidence": 90})
    text = answer.write(answer.ask("At 55?", cards), cards)
    assert "Yes, always" not in text
    assert "They do not say the same" in text
    assert text.index("2024-05-01") < text.index("2016-05-01, replaced by a newer version")
