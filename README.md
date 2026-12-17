# MedScript-Eval — safety-aware reading of handwritten medicine names

Each image is a crop of one handwritten medicine name, and the system must return the name. Errors are not equal:

- **Wrong spelling that is not a medicine** ("Napx"): a pharmacist catches it.
- **Misreading that is another valid medicine** ("Nopa" instead of "Napa"): it can reach a patient. This is a
  **dangerous substitution**.

This repository covers:
- **Task 1:** compares six open-weight OCR / vision-language models, fine-tunes the best one, and wraps it in
  lexicon-aware decoding that can abstain;
- **Task 2:** builds a reward-hacking-tested RL environment, runs the RL feasibility study and writes the training
  plan;
- **Task 3:** proposes a frontier-agent benchmark.

> **Safety disclaimer.** This is a research prototype built for a technical assessment. It is **not** a medical
> device and must not be used to dispense or verify medication without a pharmacist reviewing every output.

**Contents:**
[Results](#1-results) · [Reproduce: submission](#21-tier-1--reproduce-the-submitted-predscsv-cpu-or-gpu) ·
[Reproduce: all numbers](#22-tier-2--reproduce-every-reported-number-cpu-only-5-min) ·
[Reproduce: test score](#23-tier-3--re-score-the-test-set) · [Reproduce: from scratch](#24-tier-4--retrain-everything-from-scratch-gpu-45-h) ·
[How it works](#3-how-it-works) · [Data and split](#4-data-and-validation-split) · [Models](#5-models-compared-and-selection) ·
[Metrics](#6-metrics-and-how-much-to-trust-them) · [Decoding](#7-lexicon-aware-decoding-and-operating-points) ·
[RL (Task 2)](#8-task-2--rl-environment-reward-reward-hacking-feasibility) · [Task 3](#9-task-3--benchmark-proposal) ·
[Repository map](#10-repository-map) · [Limitations](#11-limitations) · [Future work](#12-future-work) · [AI tools](#13-ai-tools-used)

---

## 1. Results

**Chosen model:** `microsoft/trocr-small-handwritten` (62M parameters, MIT), fine-tuned for 10 epochs in fp32 on a
GTX 1650 4 GB. On top of it:
- lexicon candidates are rescored by the model's own likelihood;
- a learned *safety-weighted selector* outputs a name or **abstains** (empty prediction).

### Validation (889 held-out training images, contiguous ID block, out-of-fold)

| | Exact match | Dangerous | Invalid | Abstain | Selective accuracy |
|---|---|---|---|---|---|
| Fine-tuned TrOCR-small, raw beam output | 53.3% (95% CI 50.0–56.6) | 6.5% | 40.2% | 0% | 53.3% |
| Same, always snapped to nearest lexicon name (common baseline) | 48.3% | **51.7%** | 0% | 0% | 48.3% |
| **Deployed: learned safety-weighted selector** | 44.1% | **3.9%** | 7.6% | 44.4% | **79.3%** |
| CRNN trained from scratch, raw | 30.8% | 3.4% | 65.8% | 0% | 30.8% |
| Best zero-shot model (Florence-2-base), raw | 4.6% | 0.7% | 94.5% | 0.2% | 4.6% |

### Test set (486 images): post-hoc, scored once after everything was frozen

The dataset ZIP included `Test_Label_500.csv`. It was never used for training, model selection or thresholds, only
for one score after the model and policy were frozen ([`reports/final_heldout_score.md`](reports/final_heldout_score.md)).

| Test | Exact match (95% CI) | Dangerous | Abstain | Selective accuracy |
|---|---|---|---|---|
| **Submission: [`submission/preds.csv`](submission/preds.csv)** | **62.8%** (58.4–66.9) | 9.3% | 22.8% | 81.3% |
| Alternative: raw OCR, no abstention | 70.8% (66.6–74.6) | 10.1% | 0% | 70.8% |

**Honest reading.** Recognition transferred to the test set (raw exact match 70.8%). The safety gain did not: on
validation the selector cut dangerous substitutions from 6.5% to 3.9%, on test only from 10.1% to 9.3%. The selector
was calibrated on a model trained without the validation block, and the final model (retrained on all data) is more
confident, so it abstains less (23% vs 44%). The submission was **not** changed after scoring, because choosing an
operating point from test labels would invalidate the test. The fix is the first item in [future work](#12-future-work).

### Headline findings
- **Open vocabulary.** Only 51.7% of validation names occur in the training portion; a random split would have
  shown 83%. Snapping OCR output to the nearest valid name therefore turns unreadable names into wrong *valid*
  medicines: 51.7% dangerous.
- **The brief's reward rewards unsafe behaviour.** At −15 for a dangerous substitution, the reward-optimal policy
  makes *more* dangerous errors than raw OCR (9.3% vs 6.5%). The deployed reward uses −50.
- **Strongest reward hack:** confidence inflation. If the abstention gate trusts the agent's confidence, inflating
  it raises reward v2 from 2.77 to 3.15 while doubling dangerous substitutions (4.4% → 8.1%).
- **RL.** A learned candidate selector beats hand-tuned thresholds (reward v3 2.04 ± 0.05 vs 1.24). Full-information
  supervised training learns it reliably; bandit RL does not (1.20 ± 0.95). RL fine-tuning of the OCR model is
  planned ([`rl/training_plan.md`](rl/training_plan.md)) but not run.

---

## 2. Reproduce the results

Four tiers, from minutes to a full retrain. Every command runs from the repository root.

### 2.0 Setup (once)

**Python 3.10–3.12.** Tested on Windows 11 / Python 3.12.6, including in a clean venv built from `requirements.txt`
only.

```bash
git clone https://github.com/coderxtushar/BTA-Assignment-Data-Scientist.git
cd BTA-Assignment-Data-Scientist
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
# PyTorch first, matching your hardware. CPU build (small, works everywhere):
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
#   (NVIDIA GPU instead: --index-url https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
```
On Windows, `scripts\setup_windows.ps1` does all of this and picks CPU or CUDA automatically.

**Dataset.** Unzip the assessment dataset **next to** the repository folder, so that it sits at `../Dataset`:
```
parent/
├── BTA-Assignment-Data-Scientist/     ← this repo
└── Dataset/
    ├── Train_Set/            4,445 JPEG   (P1116 … P5578)
    ├── Train_Label.csv       Images,Text
    ├── Test_Set_500/           486 JPEG   (P0006 … P1115)
    └── Test_Label_500.csv    only needed for tier 3
```
If it lives elsewhere, point to it with an environment variable:
`export MEDSCRIPT_DATA_DIR=/path/to/Dataset` (PowerShell: `$env:MEDSCRIPT_DATA_DIR="C:\path\to\Dataset"`).

**Model weights.** You do not need to fetch them by hand. They are published as the GitHub release asset
[`v1.0/medscript-trocr.zip`](https://github.com/coderxtushar/BTA-Assignment-Data-Scientist/releases/tag/v1.0)
(212 MB, SHA-256 `14821677999da01a88dd8dd29690faef6bb2d6ac08ffd6802b9f234773d8c5d9`).
- The first `predict.py` run downloads and unpacks it into `models/medscript-trocr/`, with a log line.
- After that, everything runs offline.
- `--offline` forbids the download; you can also unzip the release into `models/` manually.

### 2.1 Tier 1 — reproduce the submitted `preds.csv` (CPU or GPU)

```bash
python predict.py --images ../Dataset/Test_Set_500 --lexicon data/medicine_names.txt --out preds.csv
python evaluation/validate_csv.py --csv preds.csv --images ../Dataset/Test_Set_500
python -c "import hashlib; print(hashlib.sha256(open('preds.csv','rb').read()).hexdigest())"
```

| Expected | |
|---|---|
| Log (first run) | `WARNING model not found ... downloading released weights ...`, then `wrote preds.csv: 486 rows, 111 empty` |
| Validator | `OK: 486 rows, 111 empty predictions (abstentions/unreadable)` |
| SHA-256 | **`5ff022dc95456ea49f7abd512765fbd4d542a1303d10708bc87062d34f4e8792`**, identical to [`submission/preds.csv`](submission/preds.csv) |
| Time | 0.20 s/image on a GTX 1650 (about 2 min); about 2 s/image on a laptop CPU (about 16 min); plus the one-time 212 MB download |

**Determinism.** Inference is deterministic: beam search, no sampling. A clean CPU-only venv and the GTX 1650
produced byte-identical files, and a fresh clone reproduced the same rows. Only Windows was tested. If your hash
differs on another OS or CPU, the cause is tiny floating-point differences flipping near-tie decisions; compare the
scores with tier 3.

**Interface:** `python predict.py --images <DIR> --lexicon <FILE> --out preds.csv`
- Output is UTF-8 with exactly two columns, `filename,prediction`, one row per image file (`.jpg .jpeg .png .bmp
  .tif .tiff .webp`), sorted by filename.
- **An empty prediction means abstention**, or an unreadable image.
- `--lexicon` accepts a `.txt` file with one name per line, or a `.csv` with a `medicine_name` / `name` / `text` /
  `label` column; otherwise the last column is used. Both dataset label CSVs work as-is.
- Options:
  - `--operating-point {safety_weighted (default), safety_weighted_threshold, raw, reward_v2}`; the other three
    produced the files in `submission/alternatives/`;
  - `--no-abstain`, `--device cpu|cuda`;
  - `--debug-out debug.csv` for raw OCR text, decision source and probability.

### 2.2 Tier 2 — reproduce every reported number (CPU only, ~5 min)

All validation, decoding, reward-hacking and RL numbers are computed from the per-image outputs of each model on
the validation block. Those outputs are cached in `runs/<tag>/predictions.csv`: beams plus model-scored lexicon
candidates, produced on the GTX 1650 by `experiments/benchmark_models.py`. One script recomputes everything from
them and checks each headline number:

```bash
python experiments/reproduce_reported.py              # ~5 min on a laptop CPU, no GPU or weights needed
python experiments/reproduce_reported.py --with-rl    # + RL feasibility study (5 seeds x 2 folds, ~15 min more)
git diff --stat                                        # expected: empty - regenerated reports == committed reports
```

It rebuilds the split from the images and checks its hash, then re-fits every decoding policy (cross-fitted), the
reward sweep, the seven reward-hacking attacks, the learned selector and the error analyses. The checks cover:
- the dataset version (SHA-256 of `Train_Label.csv`);
- the split and lexicon hashes;
- the integrity manifest.

**Expected: `87/87 checks passed`, or `92/92` with `--with-rl`.**

| Number in this README | Regenerated by | Written to |
|---|---|---|
| Validation table (§1), model comparison (§5) | `evaluation/evaluate.py` + `experiments/aggregate_results.py` | `runs/<tag>/decoding_summary.json`, `reports/model_comparison_table.md` |
| Split statistics (51.7% coverage, n = 889) | `experiments/prepare_data.py` | `data/splits.csv`, `reports/split_summary.json` |
| Operating-point trade-off (§7) | `experiments/reward_sweep.py` | `reports/reward_sweep.csv` |
| Reward-hacking results (§8) | `rl/reward_tests.py` | `reports/reward_hacking_results.json` |
| Learned selector | `experiments/fit_selector.py` | `runs/trocr-small-ft_gray/learned_selector.json` |
| RL feasibility table (§8) | `experiments/rl_feasibility.py` (`--with-rl`) | `reports/rl_feasibility_results.json` |
| Preprocessing ablation (§5) | `experiments/ablation_report.py` | `reports/preprocessing_ablation.csv` |

### 2.3 Tier 3 — re-score the test set

`evaluation/final_heldout_score.py` is the guarded one-time scorer used for the official number; it refuses to run
twice. Reviewers can re-check the score with the read-only scorer, which writes nothing:

```bash
python evaluation/score_preds.py --preds submission/preds.csv --labels ../Dataset/Test_Label_500.csv \
    --train-labels ../Dataset/Train_Label.csv
```
Expected:
```
exact match                           0.628  (95% CI 0.584-0.669)
exact match, punctuation-insensitive  0.650
dangerous substitution rate           0.093
invalid prediction rate               0.051
abstention rate                       0.228
selective accuracy                    0.813
names present in training labels      0.650
exact match seen / unseen             0.804 / 0.300
```
The same command scores any other predictions file, such as `submission/alternatives/preds_raw.csv` (expected
0.708).

### 2.4 Tier 4 — retrain everything from scratch (GPU, ~4–5 h)

These are the exact commands behind the reported numbers, with the measured times on a GTX 1650 4 GB in fp32.
**Use fp32 on GTX 16xx cards:** fp16 autocast was measured 3.4× *slower* there, so it is opt-in via `--fp16`. CUDA
training kernels are not bit-deterministic, so expect retrained results within about 1–2 pp of the reported ones,
not identical.

```bash
python experiments/prepare_data.py                                        # split + lexicons (deterministic, ~1 min)
python experiments/download_models.py trocr-small trocr-base florence2-base   # public checkpoints, ~2 GB

# zero-shot baselines (inference only)
python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-small --tag trocr-small_zs_gray      # ~4 min
python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-base  --tag trocr-base_zs_gray       # ~18 min
python experiments/benchmark_models.py --model florence2 --checkpoint models/florence2-base --tag florence2-base_zs_gray --beams 1  # ~9 min

# CRNN baseline (from scratch)
python experiments/train_crnn.py --out models/crnn --epochs 40                                                      # ~18 min
python experiments/benchmark_models.py --model crnn --checkpoint models/crnn --tag crnn_gray                         # ~2 min

# TrOCR-small fine-tuned on the train portion = the validated model
python experiments/train_trocr.py --init models/trocr-small --out models/trocr-small-ft --epochs 10                  # ~80 min
python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-small-ft --tag trocr-small-ft_gray    # ~7 min

# all decoding policies, selector, sweeps, attacks, RL study, reports (CPU)
python experiments/reproduce_reported.py --with-rl --skip-split

# final model on all 4,445 training images (same recipe), freeze, predict
python experiments/train_trocr.py --init models/trocr-small --out models/trocr-small-ft-all --epochs 10 --use-all    # ~95 min
python experiments/freeze_model.py --policy-tag trocr-small-ft_gray --checkpoint models/trocr-small-ft-all
python predict.py --images ../Dataset/Test_Set_500 --lexicon data/medicine_names.txt --out submission/preds.csv
```
Expected training signal for the validated model: greedy validation exact match of **26.1% → 40.0% → 49.6% →
52.3%** after epochs 3 → 6 → 9 → 10, with peak GPU memory 2.46 GB and 7.3 min per epoch on an idle machine. Every
run's settings, versions, timings and memory are recorded in `runs/<tag>/meta.json`. The chronological record,
including stopped and failed attempts, is in [`reports/experiment_log.md`](reports/experiment_log.md).

### 2.5 Tests and integrity

```bash
pytest -q                                   # 61 tests: metrics, lexicon, decoding, reward, environment, predict.py end to end ...
python evaluation/integrity.py --verify      # SHA-256 of labels, split, lexicon, metrics/reward/environment code -> OK
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| `no model at models/medscript-trocr` | The download failed, or you used `--offline`. Download the [release zip](https://github.com/coderxtushar/BTA-Assignment-Data-Scientist/releases/tag/v1.0) and unzip it into `models/`. |
| `FileNotFoundError ... Train_Label.csv` | Put the dataset at `../Dataset`, or set `MEDSCRIPT_DATA_DIR`. |
| Linux `pip install torch` downloads ~2.5 GB | Install the CPU wheel first (`--index-url .../whl/cpu`), as in 2.0. |
| CUDA out of memory | Add `--device cpu` to `predict.py`. Training needs about 2.5 GB VRAM. |
| Paths with spaces on Windows | Quote them: `--images "D:\My Data\Test_Set_500"`. |

---

## 3. How it works

```
image ─► greyscale ─► TrOCR-small-ft ─► 5 beams ─► candidates: 5 nearest lexicon names per beam (≤15)
                                                        │
                                                        ▼
                         each candidate rescored by the model itself: mean log P(spelling | image)
                                                        │
                                                        ▼
        learned selector (linear softmax over {candidates, abstain}; features: model log-prob, gap to best,
        in-lexicon, came-from-decoder, edit distance to free-form reading, training frequency, rank)
                                                        │
                                                        ▼
                     lexicon name  |  free-form reading (open vocabulary)  |  "" (abstain)
```
- **Edit distance is only a feature, never the decision**, because a one-character change can be another valid
  drug.
- The selector is trained on validation outputs to maximise the safety-weighted reward (§8), and was refit on the
  whole validation block for deployment.
- More detail: [`docs/architecture.md`](docs/architecture.md), `src/decoding.py`, `src/inference.py`,
  `rl/environment.py::episode_observation`.

## 4. Data and validation split

Full audit: [`reports/dataset_audit.md`](reports/dataset_audit.md).
- **No separate lexicon was in the dataset ZIP.** The lexicon is the 1,142 unique normalised training labels
  (`data/medicine_names.txt`). It includes non-drug words (Tablet, Diet, CBC) and probable annotation typos.
- **Long tail:** 810 raw labels occur once. 27 lexicon groups differ only by punctuation ("Neuro-B" / "Neuro B"),
  and 181 name pairs are one edit apart.
- **The test images are a contiguous ID block (P0006–P1115) that comes before every training ID**, and the label
  mix shifts sharply between blocks: "Tablet" appears 134 times in train and 0 times in the first validation
  block.
- **Split:** the validation block is the first 20% of training IDs (P1116–P2014, n = 889). Perceptual
  near-duplicates are grouped together (union-find on dHash), and no randomness is involved.
  - Only **51.7%** of validation names occur in the train portion; a random 20% split gives 83%.
  - Inside the block, every threshold is cross-fitted on two halves, A and B.
- **Quality:** 26 near-duplicate pairs (3 with conflicting labels), no corrupt files, no train/test duplicates. The
  test images went through slightly different processing (pure greyscale).

## 5. Models compared and selection

| Model | Params | ms/img | Peak GPU | Raw EM | Raw CER | Raw dangerous | With lexicon rescoring |
|---|---|---|---|---|---|---|---|
| **TrOCR-small, fine-tuned** | 62 M | 274 | 291 MB | **53.3%** | **0.165** | 6.5% | 54.8% |
| CRNN + CTC, from scratch | 7 M | **63** | **81 MB** | 30.8% | 0.241 | **3.4%** | 47.6% |
| TrOCR-small, zero-shot | 62 M | 133 | 314 MB | 4.3% | 0.541 | 0.8% | 29.7% |
| TrOCR-base, zero-shot | 334 M | 793 | 1,403 MB | 2.0% | 0.713 | 0.0% | 25.4% |
| Florence-2-base, zero-shot | 231 M | 577 | 1,211 MB | 4.6% | 0.480 | 0.7% | (edit distance only) |
| Qwen2-VL-2B, 4-bit | 2.2 B | ~14,000 | 1,653 MB | not measured | | | |

- **Selection rule, fixed before any fine-tuned result** ([`reports/model_selection_criteria.md`](reports/model_selection_criteria.md)):
  1. a safety gate on the dangerous rate;
  2. reward as the primary metric;
  3. tie-breaks on rare names, calibration, latency and complexity.

  Fine-tuned TrOCR wins on reward v2 (3.31 vs 2.96 for the CRNN) and on unseen names (22.4% vs 12.6%).
  Full argument: [`reports/model_selection.md`](reports/model_selection.md).
- **Trade-offs.** The CRNN's raw output makes half as many dangerous errors: it has no language prior that
  "autocorrects" unseen words into known names. It is also 4× faster, which makes it the documented fallback.
- **Not run:**
  - TrOCR-base and TrOCR-large fine-tuning need more than 4 GB (notebooks are provided in `notebooks/`);
  - Qwen2-VL-2B in 4-bit ran at 12–14 s/image with broken visual features on this GPU ("scissors with a blue
    background"), so it is unmeasured, not a capability result;
  - PARSeq was skipped as a time-budget decision.
- **Preprocessing** (test-time ablation): greyscale is used. Binarisation (−1.8 pp) and ink-crop (−3.7 pp) hurt;
  autocontrast and denoise change nothing (`reports/preprocessing_ablation.csv`).

## 6. Metrics, and how much to trust them

Implemented in `evaluation/metrics.py` and unit-tested. Identity uses strict normalisation (NFKC + case-fold +
whitespace). Hyphens, digits and periods are kept, because "Napa" and "Napa 500" are different products.

| Metric | Definition | Trust |
|---|---|---|
| Exact match | normalised prediction = normalised truth, over all images | moderate: ±3.3 pp CI at n = 889; about 1.5 pp of errors are label-formatting noise |
| Dangerous rate | wrong *and* another lexicon name, over all images | a proxy: the lexicon comes from noisy labels and includes non-drugs ("Tablet" → "Tab." counts) |
| Invalid rate | wrong *and* not a lexicon name | reliable as a count |
| Abstention / coverage, selective accuracy | empty predictions; correct ÷ answered | reliable as counts |
| CER / WER | corpus edit distance ÷ reference length, on answered images | reported, not trusted for safety |
| ECE / AURC | calibration of P(correct); risk–coverage area | valid only for the model it was fit on (see the test result) |

Proportions carry 95% Wilson intervals. A punctuation-insensitive exact match is also reported as a diagnostic.

## 7. Lexicon-aware decoding and operating points

All policies are fit on validation only and reported out-of-fold. The dangerous-substitution penalty in the reward
selects the operating point (`reports/reward_sweep.csv`):

| Policy (fine-tuned TrOCR) | EM | Dangerous | Abstain |
|---|---|---|---|
| Raw OCR | 53.3% | 6.5% | 0% |
| Threshold rule, reward-v2 optimum (dangerous −15) | 52.8% | 9.3% | 23.5% |
| Threshold rule at dangerous −30 / −50 / −100 | 45.6% / 40.7% / 26.9% | 6.6% / 4.4% / 2.4% | 33.6% / 41.8% / 69.4% |
| **Learned selector, reward v3, dangerous −50 (deployed)** | **44.1%** | **3.9%** | 44.4% |

The −50 operating point was the project owner's choice, made from this measured curve. Per-image raw and decoded
outputs are written to `runs/<tag>/decoded_oof.csv` when tier 2 runs.

## 8. Task 2 — RL environment, reward, reward hacking, feasibility

- **Environment** (`rl/environment.py`): a Gymnasium contextual bandit, where one image is one decision.
  - Observation: candidate and confidence features.
  - Action: a candidate or abstain.
  - Reward: from a separate `RewardOracle` that holds the labels read-only.

  A sequential MDP adds nothing for this decision; it only matters for token-level decoder RL.
- **Reward** (`rl/reward.py`):

  | Outcome | Reward |
  |---|---|
  | Correct | +10 |
  | Invalid misspelling | −3 |
  | Dangerous substitution | **−50** |
  | Justified abstention (no candidate was correct) | +1 |
  | Unjustified abstention (a correct answer was available) | −2 |

  The history is kept as v1 (+1 for any abstention, −15 for dangerous) and v2 (−15).
- **Reward hacking:** seven attacks executed on real outputs (`rl/reward_tests.py` →
  [`reports/reward_hacking_analysis.md`](reports/reward_hacking_analysis.md)):

  | Attack | Result | Defence |
  |---|---|---|
  | A. Always abstain | beats a weak model under v1 | justified-abstention rule (v2) |
  | B. Most frequent class | fails | identity-aware reward, block split |
  | C. Nearest lexicon | 51.7% dangerous | model rescoring |
  | **D. Confidence inflation** | **beats the honest policy under v2** (+0.38 reward, 2× dangerous) | evaluator-side calibration, −50 penalty, proper scoring |
  | E. Frequent classes only | fails | per-bucket reporting, unjustified-abstention penalty |
  | F. Aggressive normalisation | 33 products collapse; +19.5 pp fake exact match | strict identity |
  | G. Label tampering | 100% fake exact match | detected by the SHA-256 manifest |
- **Feasibility** ([`reports/rl_feasibility.md`](reports/rl_feasibility.md)), cross-fitted, 5 seeds:

  | Policy | Reward v3 |
  |---|---|
  | Base OCR | 0.87 |
  | Threshold rule | 1.24 |
  | REINFORCE bandit | 1.20 ± 0.95 |
  | **Full-information selector** | **2.04 ± 0.05** |
  | Oracle | 7.29 |

  There is something to learn (the correct candidate exists for 69.9% of images, while the top beam is right for
  53.3%), but labels make supervised training strictly better than bandit RL.
- **Full fine-tuning plan** ([`rl/training_plan.md`](rl/training_plan.md)): supervised fine-tuning, then RLOO/GRPO
  on the decoder with a KL penalty to the supervised model, stratified and confusable-pair batching, hacking alarms
  and a final held-out evaluation, with the reasons it should not be run yet.

## 9. Task 3 — benchmark proposal

[`reports/task3_benchmark_proposal.md`](reports/task3_benchmark_proposal.md), 310 words: *Long-Horizon Repository
Debugging Under Hidden Test Constraints*. It specifies three interacting defects, hidden FAIL→PASS / PASS→PASS
test-state transitions in fresh containers, and defences against test manipulation and hard-coded fixes.

## 10. Repository map

```
predict.py                    required CLI: --images --lexicon --out
requirements.txt              pinned dependencies (torch installed first, see 2.0)
configs/config.yaml           paths, checkpoint, weights_url, inference settings
configs/experiment.yaml       exact settings per profile: local CPU / local GTX 1650 / cloud GPU
src/                          lexicon, preprocessing, TrOCR/CRNN/VLM wrappers, decoding, inference pipeline
evaluation/                   metrics, cross-fitted policy evaluation, error analysis, CSV validator,
                              integrity manifest, one-time held-out scorer, read-only scorer (score_preds.py)
rl/                           environment, reward, bandit learner, reward-hacking attacks, training plan
experiments/                  audit, data prep, downloads, training, benchmarks, sweeps, RL study,
                              selector, freezing, reproduce_reported.py
runs/<tag>/                   per-model cached outputs (predictions.csv), meta.json, decoding_summary.json
reports/                      all write-ups and generated tables (start with the links above)
submission/                   preds.csv + alternative operating points + FORM_ANSWERS.md
notebooks/                    Kaggle / Colab notebooks for models that do not fit 4 GB
tests/                        pytest suite (61 tests)
```

**Compute used:** one Windows laptop, NVIDIA GTX 1650 4 GB, 7.4 GB RAM, torch 2.5.1+cu124, transformers 4.46.3. That
came to about 3.5 GPU-hours of training and 1.1 GPU-hours of inference. No cloud GPU was used.

## 11. Limitations

1. **A single validation block (n = 889)**, so block-to-block variance is unmeasured.
2. **The lexicon is derived from noisy labels**, so "dangerous" is a proxy.
3. **The open vocabulary dominates.** About half the names in a new block are unseen. The model reads only about
   22% of them, and its decoder tends to turn unseen words into known names (11.4% vs 2.0% dangerous on raw
   output).
4. **Calibration transfer failed on test.** Abstention fell from 44% to 23% and the dangerous-rate reduction shrank
   from 2.6 pp to 0.8 pp.
5. **Larger models weren't fine-tuned** on the 4 GB GPU.
6. **Single-word crops only**, with no prescription context.
7. **Data licence.** The dataset is not redistributed. Files derived from it (lexicon, split, cached predictions)
   are small text files. The contact sheets containing image crops are excluded (`.gitignore`) and can be
   regenerated with `experiments/contact_sheet.py`.

## 12. Future work

The full plan is in [`reports/future_work.md`](reports/future_work.md):
1. **Fix calibration transfer:** fit the selector on out-of-fold outputs of models trained exactly like the
   deployed one.
2. More fine-tuning epochs (the curve was still rising), then TrOCR-base on a T4.
3. Blocked k-fold validation, with confidence intervals on the differences between models.
4. Conformal risk control for a guaranteed dangerous-rate ceiling, plus confusable-pair-specific margins.

## 13. AI tools used

Built with **Claude Code** (Anthropic) as a coding agent in VS Code, under the author's direction. It:
- inspected the data;
- wrote the code;
- ran the experiments on the local GPU;
- drafted the reports.

The author made the key decisions:
- the lexicon source;
- quarantining the test labels until a single post-freeze score;
- the deployed operating point.

No paid API or proprietary OCR is used. Every model is open-weight and runs locally.
