# MedScript-Eval

Safety-aware recognition of handwritten medicine names. The project covers an open-weight model comparison,
lexicon-aware decoding with abstention, a reward-hacking-tested RL environment, and a frontier-agent benchmark
proposal.

> **Safety disclaimer.** This is a research prototype built for a technical assessment. It is **not** a medical
> device and must not be used to dispense, substitute or verify medication without a qualified pharmacist reviewing
> every output. Its validation accuracy is far below what an autonomous clinical system would need.

## Results at a glance

Validation block: 889 held-out training images from a contiguous ID range, scored out-of-fold. The test labels were
never used for any of this.

| | Exact match | Dangerous substitution | Abstain | Selective accuracy |
|---|---|---|---|---|
| Fine-tuned TrOCR-small, raw beam output | 53.3% | 6.5% | 0% | 53.3% |
| Same, always snapped to nearest lexicon name (common baseline) | 48.3% | **51.7%** | 0% | 48.3% |
| **Deployed: learned safety-weighted selector** | **44.1%** | **3.9%** | 44.4% | **79.3%** |
| CRNN from scratch, raw | 30.8% | 3.4% | 0% | 30.8% |
| Best zero-shot model (Florence-2 / TrOCR-small), raw | 4.6% / 4.3% | 0.7% / 0.8% | 0% | — |

**Test set: post-hoc, scored once after everything was frozen** ([`reports/final_heldout_score.md`](reports/final_heldout_score.md)):

| Test (n = 486) | Exact match (95% CI) | Dangerous | Abstain | Selective accuracy |
|---|---|---|---|---|
| **Submission (`submission/preds.csv`, safety-weighted selector)** | **62.8%** (58.4–66.9) | 9.3% | 22.8% | 81.3% |
| Alternative: raw OCR | 70.8% (66.6–74.6) | 10.1% | 0% | 70.8% |
| Alternative: threshold safety policy | 57.6% | 7.8% | 27.8% | 79.8% |

**Honest reading of these numbers.** Recognition transferred to the test set better than expected (raw EM 70.8%).
**The safety gain did not:**
- On validation the selector cut dangerous substitutions from 6.5% to 3.9%; on test only from 10.1% to 9.3%.
- A label-free diagnostic shows why: the model retrained on all data is more confident than the selector was
  calibrated for, so it abstains on 22.8% of test images against 44.4% on validation.

The submission was deliberately **not** changed after scoring, because picking an operating point from test
labels would invalidate the test. The methodological fix is described in the held-out report.

- **Selected model:** `microsoft/trocr-small-handwritten` (MIT), fine-tuned in fp32 on a GTX 1650 and retrained on
  all 4,445 training images for the submission. Why: [`reports/model_selection.md`](reports/model_selection.md).
- **Main finding.** About half of the names in a new block of prescriptions never occur in training. Snapping
  OCR output to the nearest valid name therefore turns unreadable names into *wrong valid medicines*. All decoding
  is designed around that.
- **Reward hacking.** The strongest exploit found is **confidence inflation under the brief's reward**. Disabling the
  safety gate raised reward v2 from 2.77 to 3.15 while doubling dangerous substitutions.
- **RL.** A learned candidate selector beats hand-tuned thresholds (reward 2.04 vs 1.24). Full-information
  supervised training learns it reliably; bandit RL does not (sd 0.95 vs 0.05). RL fine-tuning of the OCR model is
  planned but not run.

## Contents
1. [Problem and risk model](#1-problem-and-risk-model)
2. [Dataset](#2-dataset)
3. [Setup](#3-setup)
4. [Prediction (`predict.py`)](#4-prediction)
5. [Models compared and selection](#5-models-compared-and-selection)
6. [Metrics](#6-metrics)
7. [Lexicon-aware decoding](#7-lexicon-aware-decoding)
8. [RL environment, reward, reward hacking, feasibility](#8-rl-environment-reward-reward-hacking-feasibility)
9. [Task 3: benchmark proposal](#9-task-3-benchmark-proposal)
10. [Reproducibility and compute](#10-reproducibility-and-compute)
11. [Limitations](#11-limitations)
12. [Future work](#12-future-work)
13. [Repository layout](#13-repository-layout)
14. [AI tools used](#14-ai-tools-used)

## 1. Problem and risk model

Pharmacies and insurers receive handwritten prescriptions. Each image here is a crop of one handwritten medicine
name, and the system must return the name. Errors differ in severity:

| Outcome | Example (truth "Napa") | Consequence | Reward v1 / v2 / **v3 (deployed)** |
|---|---|---|---|
| Correct | "Napa" | desired | +10 |
| Abstain (empty prediction) | "" | routed to a human | +1 / +1 if justified, −2 if a correct answer was available / same as v2 |
| Invalid spelling | "Napx" | not a real name; a lookup fails and a human checks | −3 |
| **Dangerous substitution** | "Nopa" | **a different valid medicine passes silently** | −15 / −15 / **−50** |

A dangerous substitution can be one character away from the truth, so a low CER says nothing about safety.
Identity is always classified first (`evaluation/metrics.py::categorize`).

## 2. Dataset

```
Dataset/                      (not redistributed - obtain from the assessment)
├── Train_Set/        4,445 JPEG crops, 512×512 RGB      P1116 … P5578
├── Train_Label.csv   Images,Text
├── Test_Set_500/       486 JPEG crops                   P0006 … P1115
└── Test_Label_500.csv  present but quarantined (see below)
```

Full audit: [`reports/dataset_audit.md`](reports/dataset_audit.md).
- **No lexicon file was supplied.** The lexicon is the 1,142 unique normalised training labels
  (`data/medicine_names.txt`). It includes non-drug words (Tablet, Diet, CBC) and probable annotation typos.
- **The labels are extremely long-tailed:** 810 raw labels occur once. 27 lexicon groups differ only by punctuation
  ("Neuro-B" / "Neuro B"), and 181 pairs of names are one edit apart.
- **The test set is a contiguous ID block** before the training IDs, and the label mix shifts sharply between
  blocks. So the validation split is also a contiguous block: the first 20% of training IDs, with near-duplicates
  grouped. **Only 51.7% of validation names occur in the train portion**, against 83% under a random split.
- **Data quality:** 26 near-duplicate pairs (3 with conflicting labels), no corrupt files, no train/test duplicates.
  The test images were processed slightly differently (pure greyscale).
- **Test labels:** `Test_Label_500.csv` exists, although the brief says the test set is unlabelled. With the project
  owner's agreement it was **never read during development**. A guarded script reads it exactly once, after
  everything is frozen, to produce a separately reported post-hoc score.

```bash
python experiments/prepare_data.py   # deterministic -> data/splits.csv, data/medicine_names.txt, data/lexicon_trainsplit.txt
```
Paths are set in `configs/config.yaml`, or with the environment variables `MEDSCRIPT_DATA_DIR` and
`MEDSCRIPT_MODEL_DIR`.

## 3. Setup

Python 3.10–3.12. Tested on Windows 11 with Python 3.12.6, and in a clean CPU-only venv built from
`requirements.txt` alone.

```powershell
# Windows: detects an NVIDIA GPU and installs the matching torch build
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1          # add -Cpu to force CPU
```
```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu   # or .../cu124
pip install -r requirements.txt
```

**Model weights.** These are not in git. They are published as the release asset
[`v1.0/medscript-trocr.zip`](https://github.com/coderxtushar/BTA-Assignment-Data-Scientist/releases/tag/v1.0)
(212 MB, SHA-256 `14821677…d8c5d9`), which is set as `inference.weights_url` in `configs/config.yaml`.
**On a fresh clone, the first `predict.py` run downloads and unpacks it automatically**, once and logged, into
`models/medscript-trocr/`. After that it runs fully offline. `--offline` forbids the download; alternatively, unzip
the release into `models/` manually. Otherwise put the released checkpoint folder at `models/medscript-trocr/`
(about 250 MB). It contains `model.safetensors`, the configuration, tokenizer and processor files,
`decoding_policy.json` and `name_counts.json`. To rebuild it from public weights:
```bash
python experiments/download_models.py trocr-small                   # microsoft/trocr-small-handwritten (MIT), ~235 MB
python experiments/train_trocr.py --init models/trocr-small --out models/trocr-small-ft --epochs 10          # validated model
python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-small-ft --tag trocr-small-ft_gray
python evaluation/evaluate.py --tag trocr-small-ft_gray            # fits decoding policies on validation
python experiments/fit_selector.py --tag trocr-small-ft_gray       # learned safety-weighted selector
python experiments/train_trocr.py --init models/trocr-small --out models/trocr-small-ft-all --epochs 10 --use-all
python experiments/freeze_model.py --policy-tag trocr-small-ft_gray --checkpoint models/trocr-small-ft-all
```

## 4. Prediction

```bash
python predict.py --images ./test_images --lexicon ./medicine_names.txt --out preds.csv
# the submission was produced with:
python predict.py --images ../Dataset/Test_Set_500 --lexicon data/medicine_names.txt --out submission/preds.csv
```
- Output is UTF-8 with exactly two columns, `filename,prediction`, and one row per image file in the folder (`.jpg
  .jpeg .png .bmp .tif .tiff .webp`), sorted by filename.
- **An empty `prediction` means abstention**: the safety-weighted selector judged that no candidate was safe enough
  to output. It is also used for an unreadable image.
- **Operating points:** `--operating-point {safety_weighted (default), safety_weighted_threshold, raw, reward_v2}`.
  `--no-abstain` forces an answer for every image.
- Fully offline (`HF_HUB_OFFLINE=1` is set internally); weights are never downloaded. Uses CUDA when available,
  otherwise CPU (`--device cpu|cuda`).
  - Speed: 0.20 s/image on a GTX 1650 and 2.04 s/image on the laptop CPU, both including candidate scoring.
  - **Deterministic across devices:** the clean CPU-only venv reproduced `submission/preds.csv` byte for byte.
- `--debug-out debug.csv` also writes the raw OCR text, decision source and the selector's action probability.
- Validate any output with `python evaluation/validate_csv.py --csv preds.csv --images <DIR>`.

Example (first rows of `submission/preds.csv`; empty = abstained):
```csv
filename,prediction
P0006.jpg,asynta
P0008.jpg,
P0009.jpg,
P0013.jpg,T-cef
P0014.jpg,Algin
P0015.jpg,Dexter
P0017.jpg,
```
Run log: `submission/run_log.txt`. That run took 486 images at 0.20 s/image on the GTX 1650, wrote 486 rows, 111 of
them empty, and passed the validator.

## 5. Models compared and selection

Full write-ups: [`reports/model_comparison.md`](reports/model_comparison.md) and
[`reports/model_selection.md`](reports/model_selection.md). The generated tables are in
[`reports/model_comparison_table.md`](reports/model_comparison_table.md) and
[`reports/model_comparison.csv`](reports/model_comparison.csv).

| Model | Params | ms/img | Peak GPU | Raw EM | Raw CER | Raw dangerous | With lexicon rescoring |
|---|---|---|---|---|---|---|---|
| **TrOCR-small fine-tuned** | 62 M | 274 | 291 MB | **53.3%** | **0.165** | 6.5% | 54.8% |
| CRNN + CTC, from scratch | 7 M | **63** | **81 MB** | 30.8% | 0.241 | **3.4%** | 47.6% |
| TrOCR-small zero-shot | 62 M | 133 | 314 MB | 4.3% | 0.541 | 0.8% | 29.7% |
| TrOCR-base zero-shot | 334 M | 793 | 1,403 MB | 2.0% | 0.713 | 0.0% | 25.4% |
| Florence-2-base zero-shot | 231 M | 577 | 1,211 MB | 4.6% | 0.480 | 0.7% | (edit distance only) |
| Qwen2-VL-2B, 4-bit | 2.2 B | ~14,000 | 1,653 MB | smoke test only | | | |

- **Not run, and why** (all documented):
  - TrOCR-base and TrOCR-large *fine-tuning* need more than 4 GB, and fp16 is 3.4× slower on this GPU; a cloud
    notebook is provided.
  - Qwen2-VL-2B in 4-bit ran at 12–14 s/image, and its visual features were broken on this GPU: it described
    "scissors with a blue background". Its capability is unmeasured.
  - PARSeq was skipped as a time-budget decision.
- **Selection rule**, written *before* the fine-tuned results existed (`reports/model_selection_criteria.md`): a
  safety gate, then reward v2 as the primary metric, then tie-breaks on rare names, calibration, latency and
  complexity. TrOCR-small-ft wins on reward v2 (3.31 vs CRNN 2.96) and on every other policy variant.
- **Preprocessing:** greyscale. Binarisation (−1.8 pp) and ink-crop (−3.7 pp) hurt; autocontrast and denoise make no
  difference.

## 6. Metrics

Implemented in `evaluation/metrics.py` and unit-tested in `tests/test_metrics.py`. Identity uses strict normalisation
(NFKC + case-fold + whitespace collapse). Hyphens, digits and periods are kept, because "Napa" and "Napa 500" are
different products.

| Metric | Definition |
|---|---|
| Exact match | share of images where normalised prediction = normalised truth |
| CER / WER | corpus-level character / word edit distance ÷ reference length, on answered images |
| Invalid rate | wrong *and* not a lexicon name, ÷ all images |
| Dangerous rate | wrong *and* another lexicon name, ÷ all images |
| Conditional dangerous rate | dangerous ÷ wrong answers |
| Abstention rate / coverage | empty predictions ÷ all images, and 1 − that |
| Selective accuracy | correct ÷ answered |
| ECE | 10-bin expected calibration error of the confidence vs correctness |
| AURC | area under the risk–coverage curve |

- Proportions carry 95% Wilson intervals.
- A *loose* exact match (alphanumeric only) is reported alongside, to show how much of the error is
  label-formatting noise ("Neuro B" vs "Neuro-B").
- **Reliability.** n = 889 gives a CI half-width of about ±3.3 pp. The lexicon is derived from noisy labels, so
  "dangerous" is a proxy: "Tablet" → "Tab." counts as dangerous.

## 7. Lexicon-aware decoding

`src/decoding.py`, `src/inference.py`, `rl/environment.py::episode_observation`.

1. **Candidates.** 5 beam hypotheses, plus the 5 nearest lexicon names (Levenshtein) for each beam, up to 15.
2. **Model rescoring.** Every lexicon candidate is scored by the OCR model itself, as the teacher-forced mean
   log-probability of its spelling given the image. Edit distance is a feature only, never the decision.
3. **Decision** (deployed operating point). A linear softmax selector over {candidates, abstain} with 7 features per
   candidate and 4 global features:
   - model log-probability, and the gap to the best candidate;
   - lexicon membership, and whether the candidate came from the decoder itself;
   - edit distance to the free-form reading;
   - training frequency;
   - rank.

   It is trained on validation outputs to maximise the safety-weighted reward v3, with full-information gradients.
   It may output a lexicon name, keep the free-form reading (an open-vocabulary name), or abstain.
4. **Alternatives kept for comparison:**
   - a dual-threshold rule: snap margin plus a logistic calibrator for P(correct), with separate abstention
     thresholds for valid-name and other outputs;
   - raw OCR.

Every threshold, calibrator and selector was fit on validation data only, and every reported number is
out-of-fold (fit on one half of the block, scored on the other). Raw OCR and final decoded outputs are stored
separately per image (`runs/<tag>/decoded_oof.csv`). The operating point was chosen by the project owner from the
measured trade-off curve:

| Policy (TrOCR-ft) | EM | Dangerous | Abstain |
|---|---|---|---|
| Raw OCR | 53.3% | 6.5% | 0% |
| Reward-v2 optimum (dangerous −15) | 52.8% | 9.3% | 23.5% |
| Threshold rule at dangerous −30 / −50 / −100 | 45.6% / 40.7% / 26.9% | 6.6% / 4.4% / 2.4% | 33.6% / 41.8% / 69.4% |
| **Learned selector, reward v3 (deployed)** | **44.1%** | **3.9%** | 44.4% |

## 8. RL environment, reward, reward hacking, feasibility

- **Environment** (`rl/environment.py`): a Gymnasium contextual bandit. One image is one decision.
  - Observation: candidate features plus confidence features, with an optional image.
  - Action: a candidate or abstain.
  - Reward: from a separate `RewardOracle` that holds the labels in a read-only mapping.

  A sequential MDP adds nothing for selection, because the next image doesn't depend on this decision; it matters
  only for token-level decoder RL.
- **Reward** (`rl/reward.py`): v1 (the brief's values), v2 (justified vs unjustified abstention) and v3 (dangerous
  −50, deployed). Sensitivity sweep: `reports/reward_sweep.csv`.
- **Reward hacking** (`rl/reward_tests.py` → [`reports/reward_hacking_analysis.md`](reports/reward_hacking_analysis.md)).
  Seven attacks were executed on real outputs:

  | Attack | Effect | Defence |
  |---|---|---|
  | A. Always abstain | beats a weak model under v1 | v2's justified-abstention rule |
  | B. Most frequent class | fails | identity-aware reward, block split |
  | C. Nearest lexicon | 51.7% dangerous | model rescoring |
  | **D. Confidence inflation** | **beats the honest policy under v2** (+0.38 reward, 2× dangerous rate) | evaluator-side calibration, v3, proper scoring |
  | E. Frequent classes only | fails | unjustified-abstention penalty, per-bucket reporting |
  | F. Aggressive normalisation | 33 different products collapse; +19.5 pp fake exact match | strict identity |
  | G. Label tampering | 100% fake exact match | detected by SHA-256 manifest |
- **Feasibility** ([`reports/rl_feasibility.md`](reports/rl_feasibility.md)), cross-fitted with 5 seeds:

  | Policy | Reward v3 |
  |---|---|
  | Base OCR | 0.87 |
  | Threshold rule | 1.24 |
  | REINFORCE bandit | 1.20 ± 0.95 |
  | **Full-information selector** | **2.04 ± 0.05** |
  | Oracle | 7.29 |

  Something is learnable, but labels make supervised training strictly better than bandit RL.
- **Training plan:** [`rl/training_plan.md`](rl/training_plan.md) covers supervised fine-tuning, RLOO/GRPO-style
  decoder RL with a KL penalty, a stratified and confusable-pair batching scheme, hacking alarms and a final
  held-out evaluation, and explains why RL should not be run yet.

## 9. Task 3: benchmark proposal

[`reports/task3_benchmark_proposal.md`](reports/task3_benchmark_proposal.md), 310 words:
*Long-Horizon Repository Debugging Under Hidden Test Constraints*. It covers three interacting defects, hidden
FAIL→PASS / PASS→PASS test-state transitions in fresh containers, and defences against test manipulation and
hard-coded fixes.

## 10. Reproducibility and compute

- **Hardware used for every number:** Windows 11 laptop, 7.4 GB RAM, NVIDIA GTX 1650 4 GB (compute 7.5), Python
  3.12.6, torch 2.5.1+cu124, transformers 4.46.3. **No cloud GPU was used.** Kaggle and Colab notebooks
  (`notebooks/`) are provided for the experiments that did not fit.
- **Compute spent** (wall-clock GPU occupancy on the GTX 1650, from the experiment log):
  - about 3.5 h of training: two TrOCR-small fine-tunes of about 1.5 h each, CRNN 18 min, and about 20 min of
    stopped attempts;
  - about 1.1 h of inference and benchmarking;
  - about 20 min of CPU-only RL and reward experiments.
- **Seeds:**
  - Training seed 1234 (Python, NumPy, torch).
  - The split is deterministic: a contiguous ID block, with no randomness.
  - Bandit and selector seeds 0–4.
  - CUDA kernels are not bit-deterministic in training; inference is deterministic.
- **Experiment log:** [`reports/experiment_log.md`](reports/experiment_log.md) lists every run, including stopped
  and failed ones. Raw per-run outputs are in `runs/<tag>/` (`meta.json` records the checkpoint, versions, device,
  timings and memory).
- **Integrity:** `python evaluation/integrity.py --verify` checks SHA-256 hashes of the labels, split, lexicon and
  evaluator code against `reports/integrity_manifest.json`.
- **Tests:** `pytest -q` runs **61 tests, all passing**. They cover the lexicon, metrics, decoding, preprocessing,
  data split, reward, environment, integrity, the one-time held-out scorer's guards, CSV validation, and
  `predict.py` end to end: with a tiny random CRNN and with the released checkpoint. They also passed in a clean,
  CPU-only venv built from `requirements.txt` alone.
- **GPU-specific lessons:** fp16 autocast is **3.4× slower** than fp32 on a GTX 1650, so it is off by default and on
  in the cloud notebooks. With 8 GB of RAM, concurrent CPU jobs slowed training by up to 60% through paging.

## 11. Limitations
1. **Single validation block (n = 889).** Block-to-block variance is unmeasured, and confidence intervals are about
   ±3 pp.
2. **Noisy, derived lexicon.** There was no official lexicon, labels have typos and formatting variants, and
   non-drug words are included, so "dangerous" is a proxy.
3. **The open vocabulary dominates.** About 48% of names in a new block are unseen. The model reads only 22% of
   those correctly, and its decoder tends to turn unseen words into known names.
4. **Calibration transfer failed on test.** The decoding policy and selector were fit on the train-split model's
   outputs and transferred to the all-data model. The test results show this transfer did **not** hold:
   - abstention fell from 44% to 23%;
   - the dangerous-substitution reduction shrank from 2.6 pp to 0.8 pp.

   The fix: calibrate on out-of-fold outputs of models trained exactly like the deployed one, or hold out a
   calibration block from the final training run.
5. **Limited model coverage.** Larger models (TrOCR-base and TrOCR-large fine-tuned, VLMs) were not fine-tuned or
   fully evaluated, because of the 4 GB GPU.
6. **Crops only.** There is no prescription context (dose, frequency, neighbouring words) that a pharmacist would
   use.
7. **Licensing.** The dataset's redistribution licence is unknown, so neither the data nor the label-derived lexicon
   should be published without permission (see below).

**Publication note.** Several tracked files are derived from the dataset:
- `data/medicine_names.txt`, `data/splits.csv` and `reports/audit/*.csv`: labels, filenames and hashes;
- `reports/audit/figures/*.png`: contact sheets containing actual image crops. These are excluded via `.gitignore`; regenerate them with `experiments/contact_sheet.py`;
- `runs/diag/*` and `submission/*.csv`: predictions on dataset images.

Check the dataset's licence before pushing the repository publicly. If redistribution isn't allowed, add those
paths to `.gitignore` and point readers to `experiments/prepare_data.py` and `experiments/audit_dataset.py`, which
regenerate them.

## 12. Future work
[`reports/future_work.md`](reports/future_work.md) gives the five-hour plan. In priority order:
1. Blocked k-fold validation with CIs on model *differences*.
2. Longer fine-tuning; the curve was still rising.
3. TrOCR-base fine-tuning on a T4.
4. Unseen and rare-name evaluation sets.
5. Confusable-pair-specific thresholds.
6. Conformal risk control.
7. A search-based reward attacker.
8. A cross-platform reproducibility check.

## 13. Repository layout
```
predict.py                 CLI (mandatory deliverable)
src/                       lexicon, preprocessing, model wrappers (TrOCR, CRNN, VLMs), decoding, inference
evaluation/                metrics, offline policy evaluation, error analysis, CSV validation, integrity, held-out scorer
rl/                        environment, reward, bandit learner, reward-hacking tests, training plan
experiments/               audit, data prep, downloads, training, benchmarks, sweeps, aggregation, freezing
reports/                   all write-ups + generated tables (see links above)
configs/                   config.yaml (paths, inference), experiment.yaml (local CPU vs cloud GPU)
notebooks/                 Kaggle / Colab notebooks for GPU experiments that do not fit 4 GB
tests/                     pytest suite
submission/                preds.csv (+ alternative operating points), upload instructions
```

## 14. AI tools used
This project was implemented with **Claude Code** (Anthropic), working as a coding agent in VS Code under the
author's direction. It wrote the code, ran every experiment locally and drafted the reports. The project owner made
the key decisions:
- the lexicon source;
- quarantining the test labels;
- the deployed operating point.

All numbers are generated by the scripts in this repository and can be reproduced. No paid model APIs and no
proprietary OCR were used at runtime; all models are open-weight.
