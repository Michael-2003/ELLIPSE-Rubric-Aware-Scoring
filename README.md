# Does rubric-aware prompting improve essay scoring?

Michael Adel · Nile University Research Assistant (AI) challenge

On 779 ELLIPSE essays, Qwen2.5 agreed more closely with expert scores when given the full rubric than when given criterion names alone. The shuffled rubric achieved the highest agreement. This result challenges the hypothesis that correct alignment would outperform both controls.

## Results

Each metric is the unweighted mean over cohesion, syntax, vocabulary, phraseology, grammar and conventions. Brackets show 95% bootstrap confidence intervals.

| Condition | Quadratic weighted kappa ↑ | Mean absolute error ↓ |
|---|---:|---:|
| A · Full rubric | 0.3155 [0.2788, 0.3508] | 0.5760 [0.5554, 0.5973] |
| B · Criterion names only | 0.2750 [0.2443, 0.3043] | 0.7219 [0.6974, 0.7479] |
| C · Shuffled rubric | 0.3572 [0.3161, 0.3932] | 0.5580 [0.5368, 0.5812] |
| Rounded development mean | 0.0000 [0.0000, 0.0000] | 0.5103 [0.4889, 0.5322] |

The baseline assigned 3.0 to every criterion. It minimized average absolute error among these methods but could not distinguish essays. Human raters achieved a macro QWK of 0.5165 on 777 essays with paired ratings. This is a reference point because the model was evaluated against released scores, while the two raters were compared directly.

![Agreement and error by condition](results/figures/overall_results.png)

[Aggregate results](results/evaluation/held_out/) · [Agreement by criterion](results/figures/criterion_qwk.png)

## Setup on Windows

Run these commands in PowerShell with Python 3.13 and [Ollama](https://ollama.com/download) installed.

```powershell
git clone https://github.com/Michael-2003/ELLIPSE-Rubric-Aware-Scoring.git
Set-Location ELLIPSE-Rubric-Aware-Scoring
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Start Ollama and run the following commands. If the desktop application already serves requests, leave it running.

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama list
```

The experiment used Ollama 0.40.25, model ID prefix `845dbda0ea48`, and an NVIDIA RTX 2060 with 6 GB VRAM and partial CPU offload. Compare your model ID with the recorded prefix. Versions, hardware and sampling can affect outputs.

## Score a new essay

```powershell
python -m streamlit run app.py
```

Paste an essay or load the example. Choose A, B, C or all three, then select **Score essay**. Inspect each criterion's score, confidence, explanation and quotation. Confidence is self-reported. An exact quotation can still fail to support the explanation. The demo requires no corpus files.

For the terminal interface, run `python -m src.demo`, choose a condition, paste the essay and type `/end` on a separate line.

## Reproduce the experiment

Download two files from the [ELLIPSE corpus repository](https://github.com/scrosseye/ELLIPSE-Corpus). Create the destination directories if needed.

| Source | Local destination |
|---|---|
| ELLIPSE_Final_github_train.csv | `data/train/original_dataset.csv` |
| ellipsis_raw_rater_scores_anon_all_essay.zip | Extract to `data/human_ratings/ellipsis_raw_rater_scores_anon_all_essay.csv` |

The corpus README gives the archive password. This study used an internal held-out split of the training file. The official test file is unnecessary.

From a fresh checkout with the two data files in place and Ollama running, execute

```powershell
python main.py --full
```

The pipeline prepares the split, runs or resumes scoring, then generates analysis tables and figures. The three scoring runs took about 19 hours 41 minutes in total on the original machine. Use a separate fresh checkout for a new experiment to preserve saved runs.

To rebuild the analysis after scoring, execute

```powershell
python main.py --analysis-only
```

This mode needs both prepared splits, raw human ratings and the locally generated files under `results/predictions/held_out/`, including the sample IDs, run manifests and predictions. The public repository excludes raw essays and predictions. Reviewers can inspect the aggregate tables and figures directly. The analysis-only command was verified on saved results. The complete workflow was run in stages and the full command has not been independently tested from a fresh checkout.

## Design and limitations

- The 3,911 essays were stratified by average score into 3,128 development and 783 held-out essays using seed 42. Development essays were used for prompt trials and the baseline. No fine-tuning was performed.
- One request scored all six criteria on a 1–5 scale in 0.5 increments. The model used temperature 0.1, an 8,192-token context and a 2,048-token output limit. Condition C uses one fixed reassignment of descriptors defined in `config.yaml`.
- Run 1 attempted all 783 essays. Four lacked a successful result in at least one condition. The primary comparison used the remaining 779. Runs 2 and 3 repeated the same 50-essay subset. Seeds were 42, 43 and 44.
- The analysis used 2,000 bootstrap samples and 2,000 paired permutations. The full rubric exceeded names alone by 0.0404 macro QWK and fell below the shuffled rubric by 0.0417. Both adjusted p-values were 0.003.
- A single model and shuffle limit generalization. Prior exposure to public essays is unknown. Automated quotation checks measure exact text overlap. No independent manual assessment of support was completed.

**Registration disclosure.** The repository was initialized after experimentation. The [design record](preregistration.md) is retrospective. The challenge requirement for a pre-experiment commit was missed.

## Attribution

The dataset and the rubric adapted into JSON come from Crossley et al. (2023), [Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus](https://doi.org/10.1075/ijlcr.22026.cro), International Journal of Learner Corpus Research, 9(2), 248–269. See the [upstream repository](https://github.com/scrosseye/ELLIPSE-Corpus) for attribution and licensing terms. The challenge brief specifies noncommercial, share-alike use.

ChatGPT and Codex assisted with research planning, literature synthesis, implementation, debugging, testing, interpreting results and preparing documentation. Qwen2.5 generated the experimental scores and explanations.
