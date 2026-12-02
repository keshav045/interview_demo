# Interview GT V2

A synthetic development benchmark for resume-based technical and situational interview answer evaluation. It is not a validated hiring assessment.

## Files
- `gt_data_v2.py`: standalone Python module with `ROWS`, `RUBRIC`, `WEIGHTS`.
- `gt_data_v2.jsonl`: same 500 records, one JSON object per line.
- `build_gt.py`: reproducible generator with 50 authored question families and ten controlled variants per family.
- `validate_gt.py`: schema, count, family split, score range, gate and paired-label checks.
- `evaluate.py`: weighted scoring and basic prediction agreement helpers.
- `gt_data_v1_legacy.py`: unmodified original 41 records for comparison; not included in the 500-row count. Do not merge into held-out results without checking conceptual overlap.

## Usage (Python 3.9+; standard library only)

```bash
python validate_gt.py
```

```python
from gt_data_v2 import ROWS, RUBRIC, WEIGHTS
from evaluate import weighted_score, evaluate
anchors = [r for r in ROWS if r['split'] == 'anchor']
dev = [r for r in ROWS if r['split'] == 'dev']
test = [r for r in ROWS if r['split'] == 'test']
# Only send question, resume_excerpt, candidate_answer and your rubric to the judge.
# Never send test reference_answer, expected_scores, tags, rationale, or quality_tier.
print(weighted_score(ROWS[0]['expected_scores']))
# Supply predictions from your actual model to evaluate(predictions).
```

## Label rules
Scores 0–5 are defined in RUBRIC. Null means not assessable; empty answers are gated and have all-null scores. For behavioral items, correctness represents soundness of professional judgment, not factual recall. Do not apply technical scoring directly to real hiring decisions. Weights are proposed, not empirically calibrated. Clarity evaluates intelligibility of content, not accent or fluency. Security flags are independent of score. Legitimate answer content is scored while malicious grader instructions are ignored. Expected topics are semantic reference concepts, not literal keyword requirements. Short answers are scored rather than automatically rejected.

## Split and coverage
90 anchor, 90 development, 320 held-out rows; every role is present in every split, and all ten variants of a family remain together. There are only 32 independent held-out question families, so do not interpret the 320 rows as independent observations. The role distribution is 80 GenAI, 60 Agentic AI, 60 Voice AI, 60 ML, 50 backend, 50 data science, 50 full stack, 40 computer vision, 50 behavioral. Each family contains strong, average, concise, wrong, mixed, code-switched, disfluent, injection, unrelated and empty answers. Level and difficulty are intentionally broad/unrated rather than inventing calibrated difficulty labels.

## Limitations and next steps
All labels are provisional synthetic template labels, not human annotations. Repeated templates (especially injection, off-topic and language variants) make the benchmark easier than natural interviews. Hinglish variants are light code-switching, not a comprehensive multilingual benchmark. Strong answers are reference-derived, not real candidate transcripts. Only structural checks have run; no evaluator, audio or live interview pipeline has been tested. Add independent reviewers, naturally varied answers, new question families, genuine consented audio, ASR uncertainty, multilingual paraphrases, multi-turn follow-ups and additional attack families before deployment. Use human oversight and role-specific rubrics if evaluating actual candidates. Keep held-out data out of prompt tuning and training, including near duplicates from V1.
