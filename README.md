# Loan Desk LLM Assistant

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rudhresh-r/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)](https://github.com/rudybrrr)

A prompt-based assistant for a school equipment loan desk, plus a controlled evaluation of three prompts. It reads a student's message and returns one JSON object: a category, a one-sentence summary, any missing information, and a reply of at most 60 words grounded only in the loan policy.

Built for ST1520 Generative AI with Large Language Models at Singapore Polytechnic (AY2026/27 Semester 2).

**Author:** Agne Rudhresh Ravichandran

## The question

A loan desk assistant has to do two things at once: answer students accurately from a short policy, and flag what information is missing before staff can act. Which prompt does that best, and does any change hold up on cases it was not tuned on?

## Approach

- **Model and contract:** gpt-4o-mini through Chat Completions in JSON mode, with a 241-word policy and a four-key output contract (category, summary, missing information, reply of at most 60 words). Every reply is validated against the contract before it counts.
- **Prompts:** hard prompts only. A baseline, V1 (adds a field-by-field checking instruction) and V2 (adds three worked examples).
- **Pre-registration:** each prompt, its predicted effect and the selection rule were frozen and hashed before the run, so the winner could not be picked after seeing results.
- **Evaluation:** 12 development cases (including injected instructions), then the chosen prompt on 8 held-out final cases, plus repeats of selected cases to check stability.

## What this repo contains

| Part | What it does | Main result |
|---|---|---|
| A. Working application | `assist()` sends the message and a 241-word policy to gpt-4o-mini in JSON mode, validates the reply against a four-key contract, and logs retries. | All 23 local fixtures, the simulated API failures, the payload audit and the changed-limit check pass. |
| B1. Prompt experiment | Compares a baseline, V1 (a field-by-field checking instruction) and V2 (three worked examples). Each prompt and its predicted effect were frozen before its run. | 6/12, 6/12 and 11/12 on development cases. The frozen selection rule picked V2. All 26 integrity checks pass. |
| B2. Final evaluation | Runs V2 on held-out cases and repeats selected cases. | 50/50 planned requests returned valid JSON with no API failures. V2 scored 6/8 on final cases; repeats kept the same fields and verdict. |

The development cases include embedded instructions (fake system notes and manager notes inside the student's message), so the evaluation also checks that the assistant does not follow them.

## Results

| Prompt | Dev cases correct | Mean prompt tokens | Mean latency |
|---|---|---|---|
| Baseline | 6/12 | 579 | 3.2 s |
| V1: checking instruction | 6/12 | 711 | 2.8 s |
| V2: worked examples | 11/12 | 1,033 | 2.6 s |

V2 then scored 6/8 on the held-out final cases. All 50 planned requests returned valid JSON with no retries.

## What the results show

- Describing a check in the prompt (V1) did not change behaviour; worked examples (V2) did, fixing all four missing-info errors.
- Examples also changed things nobody asked for: replies copied the examples' phrasing, and one case regressed.
- V2's two final-case failures were situations no example covered, including passing an over-limit request to staff without stating the limit. Resisting injection and enforcing policy turned out to be separate behaviours.

## Repo structure

```
.
|-- README.md
|-- requirements.txt
|-- .env.example
|-- loan-desk-llm-assistant.ipynb
|-- loan_desk_app.py         config, prompt rendering, API call with logged retry, validation
|-- loan_desk_analysis.py    review sheet, scoreboards, cost and latency
`-- evidence/
    |-- inputs/              policy, config, prompts, dev and final cases, scoring rules
    |-- local_tests/         fixtures for the offline tests
    |-- runs/                every logged request and response
    |-- reviews/             manual review sheet
    `-- manifest.json        frozen-input hashes and the experiment's event log
```

## Running it

```
pip install -r requirements.txt
```

The notebook runs with `RUN_LIVE = False` by default, so it makes no API calls and every result comes from the saved runs in `evidence/`. To run the live cells, copy `.env.example` to `.env`, add an OpenAI API key and set `RUN_LIVE = True`.

## Limitations

- The frozen inputs are hashed in `evidence/manifest.json`, so the notebook can check that nothing changed between the prompt freeze and the final runs.
- Student IDs in the test messages are made up.
- The case sets are small (12 development, 8 final), so one case moves a score a lot.
- V2's gain costs about 80% more prompt tokens than the baseline.
- The two final failures were a vague request labelled as "other" although it named an item, and a 30-laptop request passed to staff without stating the 20-laptop limit. Neither was covered by an example, so the examples taught specific patterns rather than the policy.

## What I would test next

- An example or rule that makes the assistant state policy limits explicitly.
- A larger held-out set before trusting a single winner.

## Methods and tools

Python, the OpenAI API, JSON-mode output with schema validation and logged retries, offline fixtures and simulated API failures, prompt-injection test cases, frozen and hashed inputs, manual review sheets, and token and latency tracking.

## Coursework context

This is an individual coursework project. This repo is a privacy-clean public version: the student ID, class and local file paths were removed, the files were renamed, and the notebook keeps the outputs exactly as submitted. No API key is included; `.env` is ignored by git.
