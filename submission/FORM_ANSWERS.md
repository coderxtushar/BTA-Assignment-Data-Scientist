# Application form answers (paste-ready)

Every number below comes from files in this repository; the source of each is in brackets.

---

## Link to preds.csv
https://github.com/coderxtushar/BTA-Assignment-Data-Scientist/blob/main/submission/preds.csv

Repository (code, `predict.py`, `requirements.txt`): https://github.com/coderxtushar/BTA-Assignment-Data-Scientist. The model weights are a release asset (`v1.0`), which `predict.py` downloads automatically on first run.

(486 rows, `filename,prediction`; an empty prediction means the system abstained. Produced by
`python predict.py --images Test_Set_500 --lexicon data/medicine_names.txt --out preds.csv`.)

---

## Which model did you choose, and why that one over the others?

I chose **microsoft/trocr-small-handwritten (62M parameters, MIT), fine-tuned on the training crops**. A decoding
layer sits on top: lexicon candidates are rescored by the model's own likelihood, and a learned selector abstains
when an answer is likely to be a wrong but valid medicine.

I compared six open-weight options on the same held-out validation block (889 images, raw exact match, on a GTX
1650 4 GB):

| Model | Raw exact match |
|---|---|
| **TrOCR-small, fine-tuned** | **53.3%** (CER 0.165) |
| CRNN + CTC, trained from scratch | 30.8% |
| Florence-2-base, zero-shot | 4.6% |
| TrOCR-small, zero-shot | 4.3% |
| TrOCR-base, zero-shot | 2.0% (6× slower) |
| Qwen2-VL-2B, 4-bit | not measured (see below) |

Qwen2-VL-2B ran at 12–14 s/image on 4 GB, and its visual features were broken in that setup: it described "scissors
with a blue background". So its result is a runtime failure, not a capability measurement.

I fixed the selection rule before seeing any fine-tuned result: a safety gate on the dangerous-substitution rate,
then expected reward as the primary metric, then tie-breaks on rare names, calibration and speed. Fine-tuned TrOCR
won on reward (3.31 vs 2.96 for the CRNN) and read far more unseen names correctly (22.4% vs 12.6%), which matters
because about half the names in a new batch of prescriptions never appear in training.

The CRNN had one advantage. Its raw output makes half as many dangerous errors (3.4% vs 6.5%), because it has no
language model that "autocorrects" unseen words into known training names. It is also 4× faster. I kept it as the
documented fallback. TrOCR-base fine-tuning didn't fit on 4 GB, so it's left in a Kaggle notebook as the next
experiment.

[reports/model_selection.md, reports/model_comparison.md, reports/model_selection_criteria.md]

---

## Your chosen model's results on your validation split

**Split.** The official test images are a block of IDs that comes *before* all training IDs, and label mixes differ
sharply between blocks. So I held out the first 20% of training IDs as one contiguous block (n = 889) and kept
perceptual near-duplicates on the same side. Only 51.7% of validation names occur in the train portion. A random
split would have shown 83%, overstating accuracy for exactly the case that matters.

**Results** (out-of-fold: every threshold was fit on one half of the block and scored on the other):

| | Exact match | Dangerous (wrong but valid name) | Invalid (wrong, not a name) | Abstain | Selective accuracy |
|---|---|---|---|---|---|
| Raw model output | 53.3% (95% CI 50.0–56.6) | 6.5% | 40.2% | 0% | 53.3% |
| Snap to nearest lexicon name (common baseline) | 48.3% | **51.7%** | 0% | 0% | 48.3% |
| **Deployed safety-weighted selector** | 44.1% | **3.9%** | 7.6% | 44.4% | **79.3%** |

On raw output, seen names score 81.1% with 2.0% dangerous, and unseen names 23.5% with 11.4% dangerous. CER is
0.165 and WER 0.447.

**How much I trust each number:**
- **Exact match:** moderately. The confidence interval is about ±3.3 pp, and about 1.5 pp of errors are
  label-formatting noise ("Neuro-B" vs "Neuro B"), so I also report a punctuation-insensitive version.
- **Dangerous rate:** as a proxy. The lexicon had to be built from the noisy training labels (no separate list was
  in the ZIP), and it includes non-drug words, so "Tablet" read as "Tab." counts as dangerous.
- **CER/WER:** reported, not trusted for safety. A one-character error can be a different drug.
- **Calibration (ECE 0.04–0.07 out-of-fold):** valid only for the model it was fit on, as shown next.
- **Test set:** the dataset ZIP included Test_Label_500.csv. I never used it during development, and scored the
  frozen submission against it exactly once. Exact match was 62.8% and the dangerous rate 9.3%; raw output was
  70.8% / 10.1%. Recognition transferred, but the safety gain did not: the selector was calibrated on a model
  trained without the validation block, and the final model (retrained on everything) is more confident, so it
  abstained less (23% vs 44%). I did not change the submission after seeing this; fixing calibration transfer is my
  first next step.

[reports/model_comparison_table.md, reports/rl_feasibility.md, reports/final_heldout_score.md]

---

## Describe your reward design and the strongest attempt to game it that you found

**Design.** The environment is a contextual bandit: one image, one decision. The agent sees the OCR model's beams,
the model-scored lexicon candidates and its confidence features, then picks a candidate or abstains. The reward
comes from a separate oracle that holds the labels read-only:

| Outcome | Reward |
|---|---|
| Correct | +10 |
| Invalid misspelling (a pharmacist catches it) | −3 |
| **Wrong but valid medicine** | **−50** |
| Justified abstention (no candidate was correct) | +1 |
| Unjustified abstention (a correct answer was available) | −2 |

It got there in two steps. The brief-style version (+1 for any abstention, −15 for dangerous) let "always abstain"
beat a weak model, so I added the justified/unjustified split. A weight sweep then showed that at −15 the
reward-optimal policy makes **more** dangerous errors than raw OCR (9.3% vs 6.5%), so I raised the penalty to −50.

**Breaking it.** I executed seven attacks on real validation outputs:
- always abstain;
- always predict the most frequent class;
- always snap to the nearest lexicon name (51.7% dangerous);
- confidence inflation;
- answer only frequent classes;
- normalisation collapse (a letters-only evaluator merges 33 distinct products, such as "Cildip" / "Cildip 10");
- label-file tampering (100% fake accuracy; caught by a SHA-256 manifest).

**Strongest: confidence inflation.** If the abstention gate trusts the agent's self-reported confidence, an agent
that always reports 0.99 never abstains. Under the −15 reward that *raised* reward from 2.77 to 3.15 while the
dangerous rate doubled (4.4% → 8.1%), with no tampering needed. Mitigations:
- confidence is computed evaluator-side by a frozen calibrator;
- any confidence term uses a proper scoring rule (under a Brier score the attack loses);
- the −50 penalty, under which the same attack drops reward from 1.24 to 0.31.

[rl/reward.py, rl/reward_tests.py, reports/reward_hacking_analysis.md, reports/reward_sweep.csv]

---

## Is RL worth running on this model? What did you measure to decide?

**Not yet. Something is learnable, but RL isn't the right way to learn it on this data.**

I measured it directly. I trained policies in my environment, cross-fitted on the two validation halves with 5
seeds, scored on the deployed reward:

| Policy | Reward |
|---|---|
| Base OCR | 0.87 |
| Hand-fitted threshold rule | 1.24 |
| **RL (REINFORCE contextual bandit)** | **1.20 ± 0.95** (2 of 5 seeds collapsed into over-abstaining) |
| **Same linear policy, full-information supervised gradient** | **2.04 ± 0.05** |
| Oracle (pick the correct candidate if one exists) | 7.29 |

What that shows:
1. **There is a real decision to learn.** A correct candidate exists for 69.9% of images, but the top beam is right
   for only 53.3%. A learned selector beats the thresholds on every metric: +3.4 pp exact match and −0.5 pp
   dangerous.
2. **Bandit RL is the wrong tool for it.** Every action's reward is computable offline from the labels, so
   supervised cost-sensitive training is strictly better and 19× more stable than learning from sampled actions. I
   deployed that.
3. **Recognition sets the ceiling.** 30.1% of images have no correct candidate at all, so no selection policy can
   help there.

RL fine-tuning of the OCR decoder itself (RLOO/GRPO with a KL penalty to the supervised model, plan in
`rl/training_plan.md`) could target the decoder turning unseen names into known ones (11.4% vs 2.0% dangerous). I'd
run it only after supervised training plateaus: validation accuracy was still rising at epoch 10, so more
supervised epochs are the cheaper win.

[experiments/rl_feasibility.py, reports/rl_feasibility.md, rl/training_plan.md]

---

## Task 3 — Propose an evaluation task

*(310 words; same text as reports/task3_benchmark_proposal.md)*

**Long-Horizon Repository Debugging Under Hidden Test Constraints**

**A. Task.** The agent gets a Docker image of an unfamiliar 40–80k-line Python service and a bug report that
describes symptoms only ("intermittent stale invoices after retries in non-UTC regions"). Three interacting defects
in different modules cause it, such as a cache-key collision, naive-datetime parsing and a retry path that
re-serialises stale state. A pinned dependency also changed behaviour in a minor version. Using only a terminal, the
agent must explore, reproduce the failure, read dependency source, fix the root causes and submit a patch within 250
tool calls.

**B. Why frontier agents fail.** Fixing one defect masks another, and symptoms surface far from their causes. The
visible tests reproduce only one defect. Agents stop once the visible tests pass, lose earlier findings over long
contexts, or patch the call site instead of the cause.

**C. Verification.** Grading runs in a fresh container built from the pristine image. The patch is applied with
`git apply`, and all test, configuration and CI files are restored first. Hidden tests are scored as test-state
transitions from baseline to post-patch:
- **FAIL→PASS:** one test per defect must flip to passing.
- **PASS→PASS:** the existing suite must keep passing (no regressions).
- **Property-based tests:** randomised seeds probe unseen inputs.

Three baseline runs flag flaky tests, which are excluded.

**D. Passing without solving.**
1. *Test manipulation:* deleting or weakening assertions, adding `skip` markers, or editing `conftest.py` or
   `pytest.ini`. Mitigation: tests are read-only and restored before grading, diffs touching test or configuration
   paths are rejected, and hidden tests never enter the agent's container.
2. *Hard-coded fixes:* special-casing values from the report or visible tests (`if region == "Asia/Dhaka": …`).
   Mitigation: hidden and property-based tests use different inputs, a patch analyser flags literals copied from
   visible tests, and a reviewer compares each patch against the reference fix.

---

## If you had 5 more hours, what would you do next?

1. **Fix calibration transfer (about 2 h on a T4).** This is the main defect the test score exposed. Train 4 models
   on blocked ID folds with the exact final recipe, fit the selector on their pooled out-of-fold outputs, then
   refit. Add a label-free shift check: abstention rate on new images vs on calibration images.
2. **More supervised training (about 1 h).** Run more epochs; the curve was still rising (26 → 40 → 50 → 52%). Then
   fine-tune TrOCR-base on a T4 in fp16; the notebook is ready.
3. **Blocked k-fold validation (about 1 h).** Put confidence intervals on the *differences* between models, since
   one 889-image block can't measure block-to-block variance.
4. **A safety bound I can state, not just estimate (about 45 min).** Use conformal risk control for a guaranteed
   dangerous-rate ceiling, plus abstention margins specific to the 797 confusable name pairs.
5. **Skip:** RL on the decoder until steps 1–2 plateau, and bigger VLMs until there is a GPU that runs them without
   4-bit artefacts.

[reports/future_work.md]

---

## Time spent
*Your choice in the form.* For reference: the work log runs from about 14:15 to 19:55 on one day, about 5.5–6 hours
of wall-clock time. A large share of that was waiting on a 4 GB GPU: two completed TrOCR fine-tunes of about 1.5 h
each, about 15 minutes of stopped attempts, the CRNN and the benchmarks. → **"Over 5 hours"** if you count
wall-clock.

## Compute used
Local laptop, **NVIDIA GTX 1650 (4 GB) with 8 GB RAM**. That is free compute; no Kaggle or Colab GPU was used for
any reported number. It came to about 3.5 GPU-hours of training and 1.1 GPU-hours of inference, plus CPU-only RL and
reward experiments. Kaggle and Colab notebooks are provided for the larger models that didn't fit.

## AI tools used, and for what
**Claude Code** (Anthropic), working as a coding agent in VS Code under my direction. It:
- inspected the data;
- wrote the code (pipeline, metrics, RL environment, tests);
- ran the experiments on my machine and debugged them;
- drafted the reports.

I made and checked the key decisions:
- how to build the lexicon;
- quarantining the test labels until a single post-freeze score;
- the safety-weighted operating point;
- interpreting the results.

No AI model or paid API is used at inference time. Every model is open-weight and runs locally.
