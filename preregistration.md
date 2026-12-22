# Experiment Pre-registration

## Research Question
Does providing the correct ELLIPSE rubric improve LLM
agreement with human criterion-level essay scores?

## Hypothesis
Condition A will achieve higher macro-average QWK
than Conditions B and C.

## Experimental Conditions
- A: Full official rubric.
- B: Criterion names only.
- C: Shuffled rubric descriptions.

## Controlled Variables
Model, essays, criterion order, output schema, scoring
scale, generation settings and evidence requirements.

## Dataset
3911 essays, divided using stratified sampling:
- Development: 3128 essays.
- Held-out test: 783 essays.
- Random seed: 42.

## Development Benchmark
Evaluate 20 development essays under all three conditions.
Use the results to assess model suitability and runtime.

## Final Experiment
Freeze the model, prompts and evaluation sample before
accessing held-out essays.
Target all 783 held-out essays, with three repeated runs
on a fixed subset of 50 essays.

## Evaluation
Primary metric: Macro-average QWK across six criteria.
Secondary metric: MAE.
Baseline: Rounded development-set mean per criterion.
Uncertainty: 95% paired essay-level bootstrap intervals.
Statistical test: Paired permutation tests comparing
A vs B and A vs C, with Holm correction.
Effect size: Difference in macro-average QWK.

## Hypothesis Refutation
The hypothesis is not supported if Condition A does not
demonstrate a statistically supported improvement over
both alternatives.

## Threats to Validity
Pretraining contamination, prompt sensitivity, model
quantization, score imbalance, missing predictions and
human-rater disagreement.

## Previous Work
Technical smoke tests were conducted using synthetic
essays and synthetic numerical scores before this
pre-registration. No held-out scoring experiments
have been conducted.