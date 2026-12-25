import pytest
from conftest import BANANAS, FRUIT, PAGE, REPORT

from calibrated_clinical_evidence_rag import guidelines


def test_a_table_becomes_cards():
    first, second = guidelines.parse(PAGE, BANANAS)
    assert (first.id, first.population) == ("bananas-2024#1", "Adults 40 to 60 years")
    assert (first.text, first.grade) == ("The panel recommends one banana a day.", "B")
    assert (first.strength, second.strength) == ("recommended", "insufficient evidence")


def test_a_report_without_a_table():
    apples, pears = guidelines.parse(REPORT, FRUIT)
    assert apples.text == "All adults should eat an apple."  # no references, no nested item
    assert (apples.grade, apples.strength) == ("not graded", "recommended")
    assert pears.grade == "category B, evidence type 4"
    assert pears.strength == "individual decision"
    assert pears.text == "Pears need a decision."


def test_a_recommendation_that_left_the_page_is_an_error():
    with pytest.raises(ValueError, match="Pears need"):
        guidelines.parse("<li>All adults should eat. Not on Sundays</li>", FRUIT)


def test_the_fingerprint_sees_a_changed_grade():
    before = guidelines.parse(PAGE, BANANAS)
    after = guidelines.parse(PAGE.replace("<span> B</span>", "A"), BANANAS)
    assert guidelines.fingerprint(before) != guidelines.fingerprint(after)


def test_the_list_of_sources():
    sources = guidelines.sources()
    assert len({s["page"] for s in sources}) == len(sources)
    assert {s["publisher"] for s in sources} == {"USPSTF", "CDC"}
    hosts = ("https://uspstf.ahrq.gov/", "https://www.cdc.gov/mmwr/")
    assert all(s["url"].startswith(hosts) for s in sources)
    newest = {s["topic"]: s["date"] for s in sources if s["publisher"] == "USPSTF" and s["current"]}
    old = [s for s in sources if not s["current"]]
    assert old and all(s["date"] < newest[s["topic"]] for s in old)
