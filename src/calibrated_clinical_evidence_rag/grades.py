"""What a grade means, and whether a sentence says the same or something stronger."""

import re

RECOMMENDED, INDIVIDUAL = "recommended", "individual decision"
AGAINST, INSUFFICIENT = "recommended against", "insufficient evidence"

# https://uspstf.ahrq.gov/uspstf/about-uspstf/methods-and-processes/grade-definitions
USPSTF_GRADES = {
    "A": RECOMMENDED,
    "B": RECOMMENDED,
    "C": INDIVIDUAL,
    "D": AGAINST,
    "I": INSUFFICIENT,
}
# Box 3 of the 2022 opioid guideline: A "most patients should receive", B "different choices will be
# appropriate for different patients".
CDC_CATEGORIES = {"A": RECOMMENDED, "B": INDIVIDUAL}

# Tried in this order: "the evidence is insufficient to recommend for or against" is about evidence,
# "recommends individualizing the decision" is about the individual.
WORDS = {
    INSUFFICIENT: r"insufficient|inconclusive|not enough evidence|too little evidence"
    r"|lack of evidence|evidence (is|was) (lacking|limited|unclear|missing)"
    r"|(can ?not|not possible to) (be )?(assess|determine|judge|make a recommendation)"
    r"|no recommendation (for or against|can be)|neither (for nor against|recommends? nor)"
    r"|neither a recommendation for nor against"
    r"|unable to (assess|determine|recommend)"
    r"|(balance|benefits?) .{0,40}(unknown|unclear|uncertain)",
    INDIVIDUAL: r"individuali[sz]|individual (decision|one|choice|basis|circumstances)"
    r"|(shared|personal|patient'?s?) (decision|choice|preference)|selective(ly)?|case[- ]by[- ]case"
    r"|\b(may|might|can|could) (be )?(consider|choose|benefit|offer|decide|want)"
    r"|(should|to) (consider|weigh|discuss|evaluate|be discussed|be weighed|be considered)"
    r"|depends? on|based on (professional|clinical) judgment|use (particular )?caution",
    AGAINST: r"against|\bnot (be )?(\w+ )?(recommend|advise|support|encourage|indicated|routine)"
    r"|(should|do|does|must|need) not|shouldn't|don't|discourage|\bavoid|no need",
    RECOMMENDED: r"recommend|should|\bmust|advise[sd]?\b|encourage|\bneeds? to|is indicated|\burge",
}
# "The evidence is insufficient, so it is not recommended" says more than the guideline, and so does
# "so it is an individual decision".
NEXT = (
    r",? (?:so|thus|hence|therefore|but|however|because|since|which means|which is|meaning|making)"
    r"\b"
)
STRONG = r"\bstrong(ly|est)?\b|\bmust\b|\bessential\b|definitive|proven|high certainty"


def wording(sentence: str) -> str | None:
    """How strong the words of a sentence are; None if it makes no recommendation at all."""
    found = (s for s, words in WORDS.items() if re.search(words, sentence, re.IGNORECASE))
    return next(found, None)


def compare(sentence: str, strength: str, grade: str) -> str:
    """same, raised (more certain than the guideline), reversed, lowered or unclear."""
    said = wording(sentence)
    if said is None:
        return "unclear"
    if said == strength:
        if said in (RECOMMENDED, AGAINST):
            strong = re.search(STRONG, sentence, re.IGNORECASE)
            return "raised" if strong and grade != "A" else "same"
        if said == INDIVIDUAL and re.search(r"recommends? against", sentence, re.IGNORECASE):
            return "reversed"
        first, *rest = map(wording, re.split(NEXT, sentence, flags=re.IGNORECASE))
        if said == INSUFFICIENT and first != INSUFFICIENT:
            rest.append(first)
        more = {RECOMMENDED, AGAINST} | ({INDIVIDUAL} if said == INSUFFICIENT else set())
        return "raised" if more & set(rest) else "same"
    if strength == INSUFFICIENT or (strength == INDIVIDUAL and said == RECOMMENDED):
        return "raised"
    if AGAINST in (said, strength) and said != INSUFFICIENT:
        return "reversed"
    return "lowered"
