from calibrated_clinical_evidence_rag import answer
from calibrated_clinical_evidence_rag.index import record


def test_search_finds_the_topic_and_ranks_words(index):
    hits = index.search("a banana for adults", limit=3)
    assert {h.card.topic for h in hits[:2]} == {"bananas"}
    assert [h.meaning_rank for h in hits] == [1, 2, 3]
    assert hits[0].words_rank <= 3
    assert record(hits)["topics"][0] == "bananas"


def test_the_reply_points_to_cards_and_ignores_numbers_that_do_not_exist(cards, model):
    model(lambda message, seed: {"cards": [1, 9, 0], "sentence": "Yes.", "confidence": 140})
    reply = answer.ask("banana?", cards)
    assert (reply.cards, reply.said) == (("bananas-2024#1",), 1.0)


def test_a_broken_reply_is_silence(cards, model):
    model(lambda message, seed: '{"cards": [1')
    assert answer.ask("banana?", cards).cards == ()


def test_asking_again_changes_the_order_but_not_the_meaning_of_the_numbers(cards, model):
    orders = set()

    def reply(message, seed):
        orders.add(message)
        number = message.index("one banana a day")
        return {"cards": [message[:number].count("\n[") + message.startswith("[")],
                "sentence": "", "confidence": 50}  # fmt: skip

    model(reply)
    replies = answer.ask_again("banana?", cards, seed=1)
    assert len(orders) > 1
    assert {r.cards for r in replies} == {("bananas-2024#1",)}


def test_a_sentence_stronger_than_the_grade_is_replaced(cards, model):
    model(lambda message, seed: {"cards": [2], "sentence": "It is advised.", "confidence": 90})
    text = answer.write(answer.ask("Bananas for children?", cards), cards)
    assert "advised" not in text
    assert text.startswith("The panel concludes that the evidence is insufficient")
    assert "grade I (insufficient evidence)" in text


def test_a_faithful_sentence_stays_and_is_cited(cards, model):
    said = "The panel recommends a daily banana."
    model(lambda message, seed: {"cards": [1], "sentence": said, "confidence": 90})
    text = answer.write(answer.ask("At 45?", cards), cards)
    assert text.startswith(said)
    assert "2024-05-01, Recommendation Summary, grade B (recommended) https://" in text


def test_two_versions_are_shown_side_by_side(cards, model):
    model(lambda message, seed: {"cards": [1, 3], "sentence": "Yes, always.", "confidence": 90})
    text = answer.write(answer.ask("At 55?", cards), cards)
    assert "Yes, always" not in text
    assert "They do not say the same" in text
    assert text.index("2024-05-01") < text.index("2016-05-01, replaced by a newer version")
