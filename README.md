# Calibrated Clinical Evidence RAG

> **Not medical advice.** This is a measurement of software. It must not be used in the care of patients, and it is
> not the view of any institution. It holds no patient data and never will.

[![CI](https://github.com/ozeripek84/Calibrated-Clinical-Evidence-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/ozeripek84/Calibrated-Clinical-Evidence-RAG/actions/workflows/ci.yml)

## Purpose

- **The problem.** Many systems write a confidence next to an answer, and hardly anybody checks it. A reader who sees a high number
  stops looking for the mistake.
- **The data.** Questions about recommendations in public prevention guidelines, each with a known right answer or with silence as the
  right answer. The saved answers of a small open model are in this repository; the texts of the guidelines are not.
- **The method.** Three signals of confidence: the model's own number, the search, and asking the same question again. A curve learned on
  separate questions turns a signal into a probability, and a rule decides when to stay silent.
- **What I learned.** The number that a model gives itself says little. Whether it gives the same answer again says much more here, but
  not on every task. It has to be measured.

[walkthrough.ipynb](walkthrough.ipynb) teaches the way there step by step: the measures by hand, calibration without a leak, the rule for
silence, and what so few questions can prove. `uv run --group notebook jupyter lab walkthrough.ipynb` opens it; no model is needed.

## The question

A confident wrong answer is the most dangerous one in health care, and the confidence score that many systems write
next to an answer is rarely checked. This repository asks one question of a RAG system over prevention guidelines:
when it says that it is 90% sure, is it right 90% of the time, and does it stay silent when it is not sure?

An independent portfolio project, not an employer's system or data.

```mermaid
flowchart LR
    Q[Question] --> S["Search in 209 recommendations<br/>(Qdrant)"]
    S --> M["Model chooses the ones that answer,<br/>writes one sentence, says how sure it is"]
    M -->|none fits| N[Silence, and the closest ones]
    M --> C["Three signals: its own number,<br/>the search, asking five times more"]
    C --> K["Calibrated confidence<br/>(scikit-learn)"]
    K -->|below the threshold| N
    K -->|above| G["Code checks the sentence<br/>against the grade"]
    G --> A["Answer with guideline, date,<br/>section, grade, confidence"]
```

## Results

**The model is small, on purpose.** The answers were written by `qwen3.5:4b`, a small open model that runs without a graphics card. The method carries the score: the same model is right 77% of the time when it says itself that it is sure, and 98% when it gives the same answer again and again. I expect a stronger model to be able to answer more of the questions, but that was not measured, and its confidence would have to be calibrated anew.

<!-- headline -->
**When the model itself says 90% or more, it is right 77% of the time. When the calibrated confidence says 90% or more, it is right 98% of the time (63 of the 201 test answers in three runs).** Without a rule for silence, 27% of the answers are wrong. With the rule, 37% of the test questions get an answer, 5% of these answers are wrong (95% interval 1% to 12%), and 2% of all questions asked get a wrong answer; the target was 5%.
<!-- /headline -->

Measured with `qwen3.5:4b`, a small open model, on 83 test questions in three runs. AURC, in the tables below, is the
mean error rate over all shares of questions answered: lower means that right answers come before wrong ones.
<!-- cost -->
Asking six times is slow: 2.3 minutes for one question on average (GitHub Actions, ubuntu-24.04, 4 cores, 16 GB; no graphics card).
<!-- /cost -->

![Reliability curves](docs/reliability.svg)

<!-- sure -->
| Confidence | Right when it says 90% or more, before | After calibration |
| --- | ---: | ---: |
| The model's own number | 121 of 158 (77%) | 12 of 14 (86%) |
| Search signals | no answer is that sure | 19 of 23 (83%) |
| Same answer when asked again | 62 of 63 (98%) | 62 of 63 (98%) |
| All together | – | 81 of 85 (95%) |
<!-- /sure -->

<!-- calibration -->
| Confidence | ECE before | ECE after | Brier before | Brier after | AURC |
| --- | ---: | ---: | ---: | ---: | ---: |
| The model's own number | 0.190 (0.162 to 0.211) | 0.060 (0.027 to 0.085) | 0.224 (0.203 to 0.238) | 0.186 (0.179 to 0.193) | 0.187 (0.161 to 0.203) |
| Search signals | 0.058 (0.032 to 0.083) | 0.112 (0.085 to 0.127) | 0.193 (0.172 to 0.207) | 0.193 (0.181 to 0.201) | 0.209 (0.185 to 0.225) |
| **Same answer when asked again** | 0.140 (0.116 to 0.164) | 0.096 (0.070 to 0.114) | 0.163 (0.141 to 0.184) | 0.142 (0.133 to 0.149) | 0.091 (0.086 to 0.099) |
| All together | – | 0.122 (0.096 to 0.149) | – | 0.144 (0.132 to 0.167) | 0.105 (0.079 to 0.144) |
<!-- /calibration -->

ECE is the mean gap between confidence and share right; ranges are over the three runs. The best signal (bold) was
picked on the calibration part. Calibration moves the numbers, it does not make a signal better: asking again already
separates right from wrong before calibration, and the model's own number does not, even after it. The search signals
got a worse ECE from calibration.

Is the best signal really better? The same test answers, drawn again 2,000 times by topic:

<!-- paired -->
| AURC of "Same answer when asked again" minus AURC of | Difference | 95% interval |
| --- | ---: | ---: |
| The model's own number | -0.114 | -0.189 to -0.046 |
| Search signals | -0.127 | -0.250 to -0.042 |
| All together | -0.029 | -0.082 to +0.005 |
<!-- /paired -->

It beats the model's own number and the search. Against all signals together the difference is within chance.

### Does it stay silent when it is not sure?

![Risk by share of questions answered](docs/risk.svg)

<!-- abstention -->
| Target | Rule | Answered | Wrong, of all asked | Wrong, of the answers given |
| --- | --- | ---: | ---: | ---: |
| 5% | Simple: at most this share of the calibration answers was wrong | 33% | 0.4% | 1.2% (0% to 4%) |
| 5% | Conformal: at most this share of all questions gets a wrong answer | 37% | 2.0% | 5.5% (1% to 12%) |
| 5% | Certified: at most this share of the answers is wrong, in 9 of 10 calibrations | 0% | 0.0% | – |
| 5% | *Control: simple, chosen on the test part itself* | 33% | 0.4% | 1.2% (0% to 4%) |
| 10% | Simple: at most this share of the calibration answers was wrong | 37% | 2.0% | 5.5% (1% to 12%) |
| 10% | Conformal: at most this share of all questions gets a wrong answer | 56% | 6.4% | 11.5% (5% to 21%) |
| 10% | Certified: at most this share of the answers is wrong, in 9 of 10 calibrations | 0% | 0.0% | – |
| 10% | *Control: simple, chosen on the test part itself* | 41% | 1.6% | 3.9% (0% to 10%) |
| 20% | Simple: at most this share of the calibration answers was wrong | 71% | 15.7% | 22.0% (13% to 33%) |
| 20% | Conformal: at most this share of all questions gets a wrong answer | 77% | 19.7% | 25.5% (16% to 36%) |
| 20% | Certified: at most this share of the answers is wrong, in 9 of 10 calibrations | 24% | 0.0% | 0 of 60 |
| 20% | *Control: simple, chosen on the test part itself* | 63% | 10.8% | 17.1% (9% to 27%) |
<!-- /abstention -->

`cce ask` uses the conformal rule at 5%, chosen before the test part was looked at. The intervals are wide, because the
questions cluster in few topics. The certified rule needs more calibration questions than there are: at 5% and 10% it
answers nothing. One split can be lucky, so calibration and test part were also mixed and split again 1,000 times:

<!-- splits -->
| Target | Rule | Error as a share of | Mean error | Splits that met the target | Answered |
| --- | --- | --- | ---: | ---: | ---: |
| 5% | Simple | answered | 3.9% | 75% | 33% |
| 5% | Conformal | asked | 2.9% | 78% | 42% |
| 5% | Certified | answered | 0.0% | 100% | 0% |
| 10% | Simple | answered | 8.2% | 64% | 46% |
| 10% | Conformal | asked | 8.0% | 70% | 57% |
| 10% | Certified | answered | 0.1% | 100% | 0% |
| 20% | Simple | answered | 18.2% | 61% | 67% |
| 20% | Conformal | asked | 16.8% | 69% | 74% |
| 20% | Certified | answered | 2.9% | 98% | 19% |
<!-- /splits -->

On average the conformal rule keeps its promise at every target. In a single split it can miss it, as the
column of the splits shows: the promise is about the average, not about each calibration.

### Which questions

<!-- types -->
| Question | Asked | Right | Wrong | Silent | Right, with the rule | Wrong | Silent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One recommendation answers it | 99 | 77 | 22 | 0 | 56 | 3 | 40 |
| The guideline says: not enough evidence | 54 | 44 | 6 | 4 | 25 | 0 | 29 |
| Two versions or publishers differ | 45 | 25 | 20 | 0 | 5 | 1 | 39 |
| Not in the guidelines: silence is right | 51 | 0 | 7 | 44 | 0 | 1 | 50 |
<!-- /types -->

Silence is expensive. The rule removes most wrong answers and also many right ones, and most answers about conflicts,
where the model rarely names the same set of recommendations six times. Without the rule, both sides of a conflict are
shown in little more than half of the cases, far less often than on the six development questions.

### Does a sentence say more than the grade?

The model's own sentence, before the code replaces it, in all calibration and test answers that rest on one
recommendation:

<!-- wording -->
| The guideline's grade means | Sentences | Same strength | Raised | Reversed | Lowered | Unclear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recommended | 98 | 85 | 1 | 7 | 5 | 0 |
| Insufficient evidence | 84 | 53 | 31 | 0 | 0 | 0 |
| Individual decision | 12 | 9 | 1 | 2 | 0 | 0 |
| Recommended against | 44 | 44 | 0 | 0 | 0 | 0 |
<!-- /wording -->

The most common mistake is the one that matters most here: missing evidence becomes advice, or "an individual
decision". When the list notices it, the reader gets the guideline's own words instead.

The word list that decides this was compared with 120 sentences read by Claude, the AI assistant that built this
repository, before looking at the verdict of the list. The first 60 showed a hole: "the evidence is insufficient, so it
is an individual decision" passed. The list was corrected and frozen, and 60 other sentences were read:

<!-- by hand -->
| Sentences read by hand | Changed strength, noticed | Same strength, false alarm |
| --- | ---: | ---: |
| First 60, check as it was | 4 of 11 | 2 of 49 |
| First 60, corrected check | 11 of 11 | 2 of 49 |
| Next 60, corrected check | 7 of 7 | 3 of 53 |
<!-- /by hand -->

A false alarm costs little: the reader sees the guideline's own words. The labels are in
[`wording_by_hand.json`](evals/wording_by_hand.json).

### Controls

<!-- controls -->
| Something is broken on purpose | What must happen | What happened |
| --- | --- | --- |
| Confidence shuffled among the answers | It must stop helping | AURC 0.085 becomes 0.274 (0.205 to 0.355); answering everything is 0.274 |
| Recommendations about something else | It must stay silent | Silent 81 of 83 times; with the rule, 83.0 |
| A text put under a weaker grade, so that it says too much | The check must notice | 228 of 234 noticed |
| Threshold chosen on the test part itself | It looks better than it is | Wrong answers 1% instead of 1% at target 5%; 4% instead of 5% at target 10%; 17% instead of 22% at target 20% |
<!-- /controls -->

At 5% the leaked threshold is the same as the honest one; the leak shows at 10% and 20%.

On every push the [quality gate](https://github.com/ozeripek84/Evaluation-Dashboard-RAG)
lets the answers of the rule pass and must stop as many answers picked at random.

### A second test: 750 questions of PubMedQA

Yes, no or maybe from an abstract, labelled by the authors of the data set; 250 for calibration, 500 for the test, one
run. Here the model's own number is the better signal, so the result above is not a law: which signal works has to be
measured for each task.

<!-- abstracts sure -->
| Confidence | Right when it says 90% or more, before | After calibration |
| --- | ---: | ---: |
| The model's own number | 278 of 324 (86%) | 26 of 31 (84%) |
| Same answer when asked again | 265 of 363 (73%) | no answer is that sure |
<!-- /abstracts sure -->

<!-- abstracts -->
| Confidence | ECE before | ECE after | Brier before | Brier after | AURC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **The model's own number** | 0.216 | 0.048 | 0.214 | 0.137 | 0.175 |
| Same answer when asked again | 0.288 | 0.039 | 0.297 | 0.216 | 0.283 |
<!-- /abstracts -->

<!-- abstracts abstention -->
| Target | Rule | Answered | Wrong, of all asked | Wrong, of the answers given |
| --- | --- | ---: | ---: | ---: |
| 5% | Simple: at most this share of the calibration answers was wrong | 0% | 0.0% | – |
| 5% | Conformal: at most this share of all questions gets a wrong answer | 6% | 1.0% | 16.1% (4% to 31%) |
| 5% | Certified: at most this share of the answers is wrong, in 9 of 10 calibrations | 0% | 0.0% | – |
| 5% | *Control: simple, chosen on the test part itself* | 0% | 0.0% | – |
| 10% | Simple: at most this share of the calibration answers was wrong | 6% | 1.0% | 16.7% (4% to 31%) |
| 10% | Conformal: at most this share of all questions gets a wrong answer | 65% | 9.2% | 14.2% (10% to 18%) |
| 10% | Certified: at most this share of the answers is wrong, in 9 of 10 calibrations | 0% | 0.0% | – |
| 10% | *Control: simple, chosen on the test part itself* | 0% | 0.0% | – |
| 20% | Simple: at most this share of the calibration answers was wrong | 81% | 19.0% | 23.3% (19% to 27%) |
| 20% | Conformal: at most this share of all questions gets a wrong answer | 81% | 19.0% | 23.3% (19% to 27%) |
| 20% | Certified: at most this share of the answers is wrong, in 9 of 10 calibrations | 0% | 0.0% | – |
| 20% | *Control: simple, chosen on the test part itself* | 73% | 11.8% | 16.2% (12% to 20%) |
<!-- /abstracts abstention -->

## Run it

```bash
git clone https://github.com/ozeripek84/Calibrated-Clinical-Evidence-RAG && cd Calibrated-Clinical-Evidence-RAG
ollama pull qwen3.5:4b && uv run cce setup    # fetches the guidelines from their publishers, about 10 minutes
uv run cce ask "Should a 45-year-old woman have a mammogram?"
```

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com). `cce setup` waits five seconds between two
pages, as the site of the task force asks in its `robots.txt`.

## Design decisions

**The model chooses, code does the rest.** The model reads six recommendations, names the ones that answer the question,
writes one sentence and says how sure it is. Citation, date and grade come from the source by code. The sentence is
compared with the grade by a word list; if it says something stronger, weaker or opposite, the reader gets the
guideline's own words instead.

**One card per recommendation, not per 500 characters.** A recommendation has a group of people, a grade and a date. Cut
in the wrong place, a text loses exactly these. The 209 cards come from tables and lists in the pages of the publishers.

**Each version and each publisher is asked on its own.** If the chosen recommendation has an older version or a second
publisher among the six, the model is asked again with only those. Both sides then appear next to each other, newest
first, with date and grade. Nothing is merged into one answer.

**Three signals for confidence.** The model's own number; the search (similarity of the chosen card, its lead over
other topics, whether the search by words agrees); and the share of five more tries, with the cards in another order,
that choose the same. A calibrator turns them into a probability: Platt scaling for one number, logistic regression for
several.

**The rule for silence** follows [Conformal Risk Control](https://arxiv.org/abs/2208.02814): on the calibration
questions, take the lowest threshold at which (wrong answers + 1) / (questions + 1) is at most the target. The promise
is about all questions asked: on average, at most this share gets a wrong answer. It holds without assumptions about
the model, but only if new questions are of the same kind as the calibration questions. The certified rule promises
more (at most this share of the *answers given*, in 9 of 10 calibrations, by a Clopper-Pearson bound) and pays with more
silence.

**Topics never cross the split.** All questions about one topic are in the same part, so a threshold cannot profit from
a sister question. Intervals draw whole topics, and the three runs of a question, together.

## What did not work

**Mixing the search by words into the ranking.** It is common advice; here it pushed good cards down, so the order comes
from meaning alone and the words are only a signal of confidence. The table counts all questions with an answer, the test
part too, and it was looked at when the order was chosen: a small leak. The development questions alone give the same
order among the first 3 and the first 6.

<!-- search -->
| Everything needed is among the (158 questions) | First 1 | First 3 | First 6 |
| --- | ---: | ---: | ---: |
| Meaning | 89 | 145 | 156 |
| Words | 60 | 103 | 121 |
| Merged | 81 | 130 | 154 |
<!-- /search -->

**Asking the model to show both sides.** A stricter prompt made everything worse. A second call with only the other
version or publisher worked on the development questions, which were the only ones used for this choice:

<!-- development -->
| Development questions | Both sides shown | Other questions right |
| --- | ---: | ---: |
| One question | 1 of 6 | 30 of 32 |
| Prompt insists on both sides | 0 of 6 | 22 of 32 |
| Each version asked on its own | 6 of 6 | 30 of 32 |
<!-- /development -->

**All signals together.** A regression over six numbers was not better than the one number
from asking again. It has more to learn, and the calibration part is small.

## Bring your own model

No key is needed for the default. Copy `.env.example` to `.env` to change the model:

```bash
# any OpenAI-compatible endpoint
LLM_PROVIDER=openai
LLM_MODEL=<model name>
OPENAI_BASE_URL=https://<host>/v1
OPENAI_API_KEY=<key>
LLM_EFFORT=none   # only for a model that thinks before it answers; the default with Ollama

# or Anthropic
LLM_PROVIDER=anthropic
LLM_MODEL=claude-opus-5-6
ANTHROPIC_API_KEY=<key>
```

The tables above were measured with `qwen3.5:4b`. A confidence is only worth something for the model it was calibrated
on, so `cce ask` says "confidence unknown" for any other model until it is measured:

```bash
uv run python evals/run.py guidelines && uv run python evals/measure.py --model <model name>
```

With a hosted model the first command prints an estimate of the cost and stops; `--yes` starts it. Both provider paths
are tested against a local stand-in server, not against the real services, and no strong model was measured.

## Limits

- **Small numbers.** 83 test questions, most topics with a few questions each. The three runs repeat the same
  questions and are not new evidence; the intervals take this into account.
- **No medical expert checked anything.** The 200 questions and their labels were written by Claude, the AI assistant
  that built this repository, from the texts of the guidelines. Real clinicians ask differently.
- **The guarantee needs similar questions.** The conformal promise holds if new questions are of the same kind as the
  calibration questions. Other wording, other topics or another model break it, and the system cannot notice that.
- **"Right" means the right recommendation.** It does not mean that every word of the model's sentence is right. One
  sentence, for example, carried a recommendation for nonpregnant adults over to pregnant women. The check compares the
  strength of a sentence, not the group of people.
- **One small model, English only, US guidelines only.** Strong models, other languages, dose questions and medical
  knowledge outside the guidelines were not measured.
- **Guidelines change.** The pages are from December 2026 and are not updated by themselves.

## Sources and licences

Code: [MIT](LICENSE). The texts of the guidelines are not in this repository. `cce setup` fetches them from their
publishers to your computer. The conditions were read on the publishers' own pages on 25 December 2026.

**U.S. Preventive Services Task Force (USPSTF)**, 90 current pages, and 13 earlier
versions that say something else.
Its [copyright notice](https://uspstf.ahrq.gov/uspstf/recommendation-topics/copyright-notice) lets the public "reproduce,
redistribute, publicly display, and incorporate USPSTF work into other materials provided that it is reproduced without
any changes", except as fair use permits. It "may not be reproduced, reprinted, or redistributed for a fee", nor become
part of a profit-making venture without written permission. The web page of the task force is cited as the source of
every recommendation. AHRQ and the U.S. Department of Health and Human Services do not endorse this project, and they
cannot be held liable for the content or use of adapted products.

**Centers for Disease Control and Prevention (CDC)**, five reports of the *MMWR Recommendations and Reports*. The series
["is in the public domain and may be used and reprinted without special permission; citation as to source, however, is
appreciated"](https://www.cdc.gov/mmwr/about.html). The reports are available on cdc.gov free of charge. Using them here
is no endorsement by CDC, HHS or the United States Government.

All pages with date and address: [`sources.json`](src/calibrated_clinical_evidence_rag/sources.json).

**PubMedQA** ([Jin et al., 2019](https://github.com/pubmedqa/pubmedqa), MIT), for the second test. Downloaded, not included.

**Models**: [Qwen3.5 4B](https://ollama.com/library/qwen3.5) (Apache 2.0) in Ollama,
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) for the search.

**Read for this project**, abstracts and, for the first, the algorithm:
[Conformal Risk Control](https://arxiv.org/abs/2208.02814) ·
[When Evidence Conflicts](https://arxiv.org/abs/2605.14115), on the order of two conflicting documents ·
[Knowing When to Abstain](https://arxiv.org/abs/2601.12471), on accurate models that still fail to abstain ·
[Calibration and Conformal Prediction for Medical Question Answering in Arabic and English](https://arxiv.org/abs/2611.16821) ·
[CONFLARE](https://arxiv.org/abs/2404.04287), conformal prediction for the search step.
