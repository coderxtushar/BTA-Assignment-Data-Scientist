# Model selection

**Selected: `microsoft/trocr-small-handwritten` (MIT), fine-tuned on the supplied training crops (fp32, 10 epochs),
with model-likelihood lexicon rescoring and a learned, safety-weighted candidate selector.**

The selection rule (`reports/model_selection_criteria.md`) was written down at 15:10, before any fine-tuned model had
been evaluated. All numbers come from the validation block (n = 889), out-of-fold (`reports/model_comparison_table.md`).

## Candidates evaluated

| Candidate | How | Status |
|---|---|---|
| TrOCR-small-handwritten (62 M) | zero-shot, and fine-tuned locally | ✔ both |
| TrOCR-base-handwritten (334 M) | zero-shot | ✔ |
| TrOCR-base fine-tuned | needs ~6 GB at fp32 (local fp16 is 3.4× slower) | ✘ not run; notebook provided (`notebooks/kaggle_gpu_experiments.ipynb`) |
| TrOCR-large-handwritten (558 M) | too large for 4 GB | ✘ not run; in the notebook |
| CRNN + CTC (7.4 M), trained from scratch | locally, 40 epochs | ✔ |
| Florence-2-base (231 M, MIT, VLM with an OCR task) | zero-shot | ✔ |
| Qwen2-VL-2B-Instruct (Apache-2.0), 4-bit NF4 | zero-shot | ✘ smoke test only. 12–14 s/image, and on 5 validation images it described unrelated scenes ("a pair of scissors with a blue background"). The visual features were broken in the 4-bit / fp16-compute setup on the GTX 1650, so this is a **runtime failure, not a capability measurement**. Evidence: `runs/diag/qwen2vl_4bit_smoke_val5.csv`. The full run was abandoned. |
| PARSeq | — | ✘ not attempted, a time-budget decision. As far as I know (not re-verified in this project), its released checkpoints are trained on scene text rather than handwriting, and loading them needs the `strhub` / PyTorch Lightning stack. A handwriting-pretrained model (TrOCR) was the better use of the budget. |

## Applying the rule

**Step 1: safety gate.** Dangerous rate under each model's deployed-type policy (reward v3, cross-fitted). A model
is excluded if it exceeds the best model's rate by more than 2 pp.

| Model | Dangerous % | Gate |
|---|---|---|
| Florence-2-base (zero-shot) | 0.4 (abstains 97.5%) | pass |
| TrOCR-base (zero-shot) | 0.6 (abstains 90.2%) | pass |
| CRNN | 3.5 | pass (Δ 3.1 pp vs Florence-2, but within 2 pp of every model that answers more than 10% of images) |
| TrOCR-small (zero-shot) | 3.4 (abstains 80.7%) | pass |
| TrOCR-small fine-tuned | 4.4 | pass (Δ 0.9 pp vs CRNN) |

The zero-shot models reach low dangerous rates only by abstaining on 80–98% of images. Taken literally, the gate
compares against a near-total-abstention reference, which would make it vacuous. Applied among models that answer a
meaningful share of images, every candidate passes.

**Step 2: primary metric, reward v2** of the lexicon-aware decoding with calibrated abstention:

| Model | Reward v2 | Reward v3 (deployed utility) | EM | Selective acc | Coverage |
|---|---|---|---|---|---|
| **TrOCR-small fine-tuned** | **3.31** | **1.24** | **49.9%** | 71.0% | 70.3% |
| CRNN | 2.96 | 0.57 | 43.9% | 76.8% | 57.1% |
| TrOCR-small zero-shot | 1.59 | −0.28 | 27.4% | 77.7% | 35.3% |
| TrOCR-base zero-shot | 0.97 | −0.30 | 23.2% | 71.8% | 32.3% |
| Florence-2-base zero-shot | 0.52 | 0.33 | 1.0% | 56.2% | 1.8% |

TrOCR-small fine-tuned leads by 0.35 reward v2, above the 0.3 tie-break threshold, so the tie-break rules aren't
needed. It also wins under reward v3 and every other policy variant.

**Step 3: feasibility veto.** `predict.py` runs offline on the GTX 1650: 274 ms/image for beam search plus 125 ms
for candidate scoring during benchmarking, 0.20 s/image end to end in the final run, and 291 MB peak GPU. On the
laptop CPU it takes **2.04 s/image**, marginally above the rule's ~2 s/image guide. The clean CPU-only environment
reproduced the GPU submission byte for byte. Pass on GPU; borderline on CPU, where `--operating-point raw` (no
candidate scoring) or the 4× faster CRNN would be the fallback.

## Why it wins, and where the alternatives are better

- **Recognition quality.** Fine-tuning moves TrOCR-small from 4.3% to 53.3% raw exact match and CER 0.54 → 0.17. The
  pretrained handwriting decoder transfers once adapted. The CRNN, trained from scratch on 3.5k images, reaches 30.8%
  raw.
- **Unseen names.** TrOCR-ft reads 22.4% of unseen names correctly with rescoring, against 12.6% for CRNN. This
  matters most, because about half of the names in a new ID block are unseen.
- **CRNN is safer per answer.** Raw CRNN output has *half* the dangerous rate (3.4% vs 6.5%). A character-level CTC
  model has no autoregressive language prior, so it rarely turns an unseen word into a known training name. TrOCR's
  decoder does exactly that: 11.4% dangerous on unseen names vs 2.0% on seen ones (raw beam output). At matched safety levels TrOCR
  still has the better exact match (cap 3%: 37.6% vs 29.8%).
- **CRNN is 4× faster and 3.6× smaller in GPU memory** (63 ms, 81 MB). It's a reasonable fallback for CPU-only
  deployments with high throughput needs.
- **Bigger is not better zero-shot.** TrOCR-base is worse than TrOCR-small zero-shot (2.0% vs 4.3% raw EM) and 6×
  slower. Whether base wins *after* fine-tuning is untested; it is the first item in the cloud notebook.
- **VLMs.** Florence-2's OCR task reads 4.6% zero-shot. Qwen2-VL-2B ran at 12–14 s/image in 4-bit on 4 GB and its
  visual features were broken in that setup: it described "a pair of scissors with a blue background". Its
  capability is untested.

## Statistical caveat
- The validation block has 889 images, so 95% CIs on exact match are about ±3.3 pp. The TrOCR-ft vs CRNN gap (raw
  53.3% vs 30.8%; rescored 54.8% vs 47.6%) is well outside that.
- Gaps between decoding policies of the *same* model (1–3 pp) are not.
- The comparison uses a single contiguous block, so block-to-block variance is unmeasured (future work #1).

## Deployed configuration
- `models/medscript-trocr/`: TrOCR-small fine-tuned on **all 4,445 training images**, same recipe and number of
  epochs as the validated model (no early stopping, last epoch kept).
- `decoding_policy.json`: default operating point `safety_weighted` (learned selector). Alternatives are
  `safety_weighted_threshold`, `raw` and `reward_v2`.
- All decoding parameters were fit on validation outputs of the train-split model. Their transfer to the all-data
  model is assumed, not measured, because no labelled data remains unseen by the final model except the quarantined
  test labels.
