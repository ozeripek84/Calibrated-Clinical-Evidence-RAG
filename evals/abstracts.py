"""A second test with more questions: PubMedQA, yes/no/maybe questions about one abstract each.

The abstract is given, without its conclusion, so there is no search and no guideline. Only the two
confidences that do not need a search are measured. Questions and labels: Jin et al., 2019, MIT
licence, https://github.com/pubmedqa/pubmedqa. They are downloaded, never committed.
"""

import json
import random
import urllib.request

from calibrated_clinical_evidence_rag import answer, config, llm
from calibrated_clinical_evidence_rag.answer import Reply

COMMIT = "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997"
URL = f"https://raw.githubusercontent.com/pubmedqa/pubmedqa/{COMMIT}/data"
CALIBRATION, TEST = 250, 500  # the authors' 500 test questions; calibration from their other 500

SYSTEM = """You get a question and an abstract of a medical study without its conclusion.
"answer": yes, no or maybe, from the abstract alone.
"confidence": from 0 to 100, how likely it is that your answer is right."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": ["yes", "no", "maybe"]},
        "confidence": {"type": "integer"},
    },
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}


def questions() -> list[dict]:
    texts = []
    for name in ("ori_pqal.json", "test_ground_truth.json"):
        file = config.DATA / "pubmedqa" / name
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{URL}/{name}", file)
        texts.append(json.loads(file.read_text()))
    everything, test = texts
    others = random.Random(1).sample(sorted(set(everything) - set(test)), CALIBRATION)
    return [
        {
            "id": int(key),
            "part": part,
            "question": everything[key]["QUESTION"],
            "abstract": "\n".join(everything[key]["CONTEXTS"]),
            "cards": [everything[key]["final_decision"]],
        }
        for part, keys in (("calibration", others), ("test", sorted(test)))
        for key in keys
    ]


def ask(q: dict, seed: int, temperature: float) -> Reply:
    message = f"Abstract:\n{q['abstract']}\n\nQuestion: {q['question']}"
    done = llm.complete(SYSTEM, message, SCHEMA, seed, temperature)
    try:
        data = json.loads(done.text)
        said = min(max(float(data["confidence"]), 0), 100) / 100
        reply = ((data["answer"],), "", said)
    except (ValueError, KeyError, TypeError):
        reply = ((), "", 0.0)
    return Reply(*reply, done.input_tokens, done.output_tokens)


def ask_again(q: dict, seed: int) -> list[Reply]:
    return [
        ask(q, 1000 * seed + number, answer.SAMPLE_TEMPERATURE) for number in range(answer.SAMPLES)
    ]
