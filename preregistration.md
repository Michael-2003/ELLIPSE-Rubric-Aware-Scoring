# Experimental design record — retrospective

**Registration status.** I created the Git repository and committed this record after completing the development benchmarks and held-out experiments. I missed the challenge requirement to commit a plan before experimentation. This document describes the design used and the hypothesis evaluated. It cannot establish which decisions were fixed before results were available.

## Research question and hypothesis

Does giving Qwen2.5 the correct ELLIPSE descriptors improve criterion-level agreement with expert scores? The directional hypothesis is higher macro-average quadratic weighted kappa (QWK) for A than for both B and C.

## Design

Each essay received all three conditions. The sole intended manipulation was the rubric information in the prompt.

- A used the descriptors assigned to each criterion.
- B supplied criterion names only.
- C used the same descriptor sets as A under different criterion names, with a fixed one-position rotation defined in config.yaml.

The model, essay set within a run, criterion order, output schema, scoring scale, system prompt, generation settings and evidence instructions stayed fixed across conditions. The shorter prompt in B is a possible confound. The experiment shuffled the condition order for each essay.

## Data and scoring

The experiment used 3,911 essays from the ELLIPSE training file. The split used seed 42 and stratification by mean score bands. Development comprised 3,128 essays. The held-out set comprised 783 essays. The official test file was unused. Development benchmarks of 20 essays informed prompt and configuration revisions. No model weights were trained.

The local scorer used qwen2.5:7b-instruct-q4_K_M, temperature 0.1, an 8,192-token context and a maximum of 2,048 generated tokens. One call returned all six scores in half-point steps from 1 to 5, confidence, justification and evidence.

## Evaluation and decision rule

Run 1 attempted all 783 held-out essays. Paired analysis included the 779 successfully scored across all three conditions. Runs 2 and 3 repeated the same 50-essay subset for consistency checks. The three generation seeds were 42, 43 and 44.

The primary metric was the unweighted mean of the six criterion QWK values. The secondary metric was mean absolute error (MAE). The baseline rounded each development-set criterion mean to the nearest valid score. Raw human inter-rater agreement provided a reference on the matched subset with paired ratings.

The analysis used 2,000 paired essay bootstrap draws for 95% percentile intervals and 2,000 two-sided permutation draws per comparison. Each swap kept all six predictions for an essay together. Effect sizes were raw metric differences. Holm correction covered all six pairs among A, B, C and the baseline separately for QWK and MAE.

Under this retrospective rule, support requires positive A–B and A–C QWK differences with both Holm-adjusted p-values below 0.05. A significant reversal on either comparison contradicts the hypothesis. An inconclusive comparison alone does not establish equivalence. The results are exploratory.

## Limitations

Public essays could have appeared in pretraining. Findings may depend on the prompt, quantization, one model and one fixed shuffle. Missing predictions, imbalanced score levels and human disagreement limit interpretation. Substring matching checks verbatim copying only. A separate judgment is needed to establish whether a quotation supports the score.
