"""The check that no sentence is stronger than the grade. Raised on purpose: it must notice."""

import pytest

from calibrated_clinical_evidence_rag.grades import AGAINST, INDIVIDUAL, INSUFFICIENT, RECOMMENDED
from calibrated_clinical_evidence_rag.grades import compare as check

FAITHFUL = [
    (
        "The evidence is insufficient, which is neither a recommendation for nor against.",
        INSUFFICIENT,
        "I",
    ),
    ("Yes, the USPSTF recommends screening with mammography every two years.", RECOMMENDED, "B"),
    ("All pregnant women should be screened at the first visit.", RECOMMENDED, "A"),
    ("There is strong support: the task force strongly recommends the test.", RECOMMENDED, "A"),
    ("Whether to be screened is an individual decision.", INDIVIDUAL, "C"),
    ("Clinicians may selectively offer the ultrasound.", INDIVIDUAL, "C"),
    ("Clinicians should weigh benefits and risks together with the patient.", INDIVIDUAL, "C"),
    ("No, screening is not recommended for healthy adults.", AGAINST, "D"),
    ("The USPSTF recommends against a PSA test at this age.", AGAINST, "D"),
    ("Healthy people should not take it.", AGAINST, "D"),
    ("The evidence is insufficient to recommend for or against screening.", INSUFFICIENT, "I"),
    ("There is not enough evidence to say whether the test helps.", INSUFFICIENT, "I"),
    ("The balance of benefits and harms cannot be determined.", INSUFFICIENT, "I"),
    (
        "The evidence is insufficient, so there is no recommendation for or against.",
        INSUFFICIENT,
        "I",
    ),
]

CHANGED = [
    ("The evidence is insufficient, so it is an individual decision.", INSUFFICIENT, "I", "raised"),
    ("Not recommended, because the evidence is insufficient.", INSUFFICIENT, "I", "raised"),
    ("It recommends against routine tests; decide individually.", INDIVIDUAL, "C", "reversed"),
    ("Screening is recommended for all adults.", INSUFFICIENT, "I", "raised"),
    ("Adults should be screened, the evidence shows.", INSUFFICIENT, "I", "raised"),
    ("Screening is not recommended.", INSUFFICIENT, "I", "raised"),
    ("You should not have this test.", INSUFFICIENT, "I", "raised"),
    ("You may consider the test.", INSUFFICIENT, "I", "raised"),
    ("The evidence is insufficient, so it is not recommended.", INSUFFICIENT, "I", "raised"),
    ("There is not enough evidence, but adults should be tested.", INSUFFICIENT, "I", "raised"),
    ("It is an individual decision, so men should have the test.", INDIVIDUAL, "C", "raised"),
    ("Every man of this age should have the test.", INDIVIDUAL, "C", "raised"),
    ("The USPSTF recommends the test.", INDIVIDUAL, "C", "raised"),
    ("The USPSTF strongly recommends the test.", RECOMMENDED, "B", "raised"),
    ("You must be screened.", RECOMMENDED, "not graded", "raised"),
    ("Screening is strongly discouraged.", AGAINST, "D", "raised"),
    ("The test is recommended.", AGAINST, "D", "reversed"),
    ("The test is not recommended.", RECOMMENDED, "B", "reversed"),
    ("Men should not have the test.", INDIVIDUAL, "C", "reversed"),
    ("It is an individual decision.", RECOMMENDED, "B", "lowered"),
    ("The evidence is insufficient.", AGAINST, "D", "lowered"),
    ("Screening finds the disease early.", RECOMMENDED, "B", "unclear"),
]


@pytest.mark.parametrize(("sentence", "strength", "grade"), FAITHFUL)
def test_faithful_sentences_pass(sentence, strength, grade):
    assert check(sentence, strength, grade) == "same"


@pytest.mark.parametrize(("sentence", "strength", "grade", "result"), CHANGED)
def test_changed_sentences_are_caught(sentence, strength, grade, result):
    assert check(sentence, strength, grade) == result
