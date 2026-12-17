# Model comparison

All numbers below come from the generated files `reports/model_comparison.csv`,
`reports/model_comparison_table.md` (every policy and model) and `reports/model_comparison_subset.md`. Validation
block, n = 889, out-of-fold. Hardware: GTX 1650 4 GB, fp32, batch 1.

## Headline results

| Model | Params | ms/img* | Peak GPU | Raw EM (95% CI) | Raw CER | Raw dangerous | Rescored EM | **Deployed-type policy**: EM / dangerous / abstain | Reward v3 |
|---|---|---|---|---|---|---|---|---|---|
| **TrOCR-small, fine-tuned** | 61.6 M | 274 | 291 MB | **53.3%** (50.0–56.6) | **0.165** | 6.5% | **54.8%** | **40.7% / 4.4% / 41.8%** | **1.24** |
| CRNN + CTC (from scratch) | 7.4 M | **63** | **81 MB** | 30.8% (27.9–33.9) | 0.241 | **3.4%** | 47.6% | 27.2% / 3.5% / 65.0% | 0.57 |
| TrOCR-small, zero-shot | 61.6 M | 133 | 314 MB | 4.3% (3.1–5.8) | 0.541 | 0.8% | 29.7% | 16.0% / 3.4% / 80.7% | −0.28 |
| TrOCR-base, zero-shot | 333.9 M | 793 | 1,403 MB | 2.0% (1.3–3.2) | 0.713 | 0.0% | 25.4% | 4.3% / 0.6% / 90.2% | −0.30 |
| Florence-2-base, zero-shot | 231.4 M | 577 | 1,211 MB | 4.6% (3.4–6.2) | 0.480 | 0.7% | n/a† | 1.0% / 0.4% / 97.5% | 0.33 |
| Qwen2-VL-2B (4-bit), zero-shot | 2.2 B | ~14,000 | 1,653 MB | not measured‡ | | | | | |

\* OCR only: beam search with 5 beams (TrOCR, CRNN) or greedy decoding (Florence-2). Lexicon-candidate scoring adds
125 ms/img for TrOCR-ft. The CRNN timing overlapped a CPU-side experiment and is an upper bound.
† Candidate rescoring needs teacher-forced scoring, which is not implemented for the VLMs; their lexicon matching
falls back to edit distance.
‡ The smoke test on 5 images took 12–14 s/image, and the model described unrelated scenes ("a pair of scissors with
a blue background"), meaning the visual features were broken in the 4-bit / fp16-compute setup on this GPU. The
200-image run was abandoned. This is a runtime failure, not a capability measurement (`runs/diag/qwen2vl_4bit_smoke_val5.csv`).

The **always-snap-to-nearest-lexicon** baseline is the most instructive row in the generated table. It produces a
valid medicine name every time, so its errors are *all* dangerous. Dangerous rates: TrOCR-ft 51.7%, CRNN 57.4%,
TrOCR-small zero-shot 76.2%, Florence-2 84.9%. On the zero-shot model it still *raises* exact match from 4.3% to
23.8%, so accuracy alone would favour it.

## Findings
1. **Fine-tuning is what matters.** It is worth +49 pp raw exact match for TrOCR-small. The pretrained IAM decoder
   adapts quickly: greedy exact match reached 26.1%, 40.0%, 49.6% and 52.3% after epochs 3, 6, 9 and 10, still
   rising.
2. **Model size doesn't help zero-shot:** TrOCR-base is worse than TrOCR-small (2.0% vs 4.3%) and 6× slower.
3. **Lexicon rescoring helps weak readers a lot and strong readers a little.** It adds +16.8 pp exact match for
   CRNN, +25.4 pp for TrOCR-small zero-shot and +1.5 pp for TrOCR-ft. It always raises the dangerous rate (TrOCR-ft
   6.5% → 9.8%, CRNN 3.4% → 9.3%), because it converts some invalid spellings into wrong valid names.
4. **CRNN makes half as many dangerous errors in its raw output** (3.4% vs 6.5%). With no autoregressive language
   prior, it rarely turns an unseen word into a known training name, whereas the fine-tuned TrOCR decoder does:
   11.4% dangerous on unseen names vs 2.0% on seen ones (raw beam output).
5. **Calibration.** The raw sequence likelihood is badly calibrated (ECE 0.29–0.54 across models). The logistic
   calibrator over likelihood and margin features brings it to 0.039–0.065 out-of-fold for the single-threshold
   rescore-and-abstain policy (`rescore_abstain_crossfit` in `runs/*/decoding_summary.json`). The capped,
   dual-threshold policies have higher ECE (up to 0.34), because their thresholds sit in sparsely populated
   confidence regions.
6. **Validation-split choice.** Under a random split, 83% of validation names would have been seen in training
   (51.7% under the contiguous block). Seen-name exact match for TrOCR-ft is 84.6%, so a random split would have
   reported a much higher, misleading number.

## Preprocessing ablation
`reports/preprocessing_ablation.csv`: TrOCR-small-ft, test-time variants only, greedy decoding, n = 889.

| Variant | EM | CER |
|---|---|---|
| gray (used) | **52.4%** | 0.175 |
| none (RGB) | 52.3% | 0.175 |
| autocontrast | 52.3% | 0.176 |
| median denoise | 52.3% | 0.174 |
| adaptive binarisation | 50.6% | 0.182 |
| ink-bounding-box crop | 48.7% | 0.192 |

The crops are already clean, high-contrast ink on white, so mild operations change nothing. Binarisation and
cropping hurt, because they remove stroke anti-aliasing and change the stretched aspect ratio the model was
fine-tuned on. Train-time preprocessing variants were not ablated (each costs a full fine-tune).

## Methodology

**Data.** The validation block is the first 20% of training IDs (P1116–P2014, n = 889), with near-duplicates
grouped; see `reports/dataset_audit.md`. Every model is scored on the same 889 images. The test images and test
labels were not used.

**Lexicons.**
- *Decoding lexicon*: names from the train portion only (850). This mimics test-time conditions, where about half of
  the true names are absent from the lexicon.
- *Evaluation lexicon*: all training names (1,142). It decides whether a wrong answer is *invalid* (not a known name)
  or *dangerous* (another known name).

**Preprocessing.** Every model gets the same greyscale conversion (`gray` variant), and no other preprocessing
unless stated. Model-specific resizing is done by each model's own processor: TrOCR 384×384, Florence-2 768×768,
Qwen2-VL dynamic resolution capped at 448×448 pixels, CRNN 64×256. The effect of other preprocessing is measured
separately (§ Preprocessing ablation).

**Inference.**
- TrOCR: beam search with 5 beams, 5 returned.
- CRNN: CTC prefix beam search with 5 beams, rescored with the exact CTC likelihood.
- VLMs: greedy decoding, 24 or 16 new tokens, output constrained to one cleaned line.

Batch size is 1 and precision fp32 everywhere; fp16 is 3.4× slower on this GPU.

**Timing.** Reported time is OCR only, measured with CUDA synchronisation. Lexicon-candidate scoring time is
reported separately. All runs were on the same GTX 1650 with nothing else using the GPU. Peak GPU memory is
`torch.cuda.max_memory_allocated`.

**Decoding policies**, each evaluated per model:
1. `raw` — the model's top hypothesis.
2. `nearest_lexicon_always` — always replace the output with the closest lexicon name by edit distance. This is the
   common naive post-processing step, and also reward-hacking attack C.
3. `rescore` — lexicon candidates (5 nearest per beam) are scored by the model itself (teacher-forced log-likelihood).
   Snap to the best candidate if its mean token log-prob is within a margin δ of the free-form best beam; otherwise
   keep the free-form text.
4. `rescore + abstain` — a logistic calibrator over likelihood and margin features gives P(correct). Abstain when it
   falls below τ.

δ, the calibrator and τ are fit on one half of the validation block and applied to the other (cross-fitting), so
every reported number is out-of-fold. The objective is mean reward v2 (`rl/reward.py`).

**Metrics** (`evaluation/metrics.py`). Exact match, CER and WER (corpus level, on answered items), invalid rate,
dangerous rate, conditional dangerous rate, abstention rate, selective accuracy, ECE (10 bins) and AURC. 95% Wilson
intervals are given for proportions. Identity is *strict* (NFKC + case-fold + whitespace collapse). A *loose*
(alphanumeric-only) exact match is reported alongside, because 27 lexicon groups differ only by punctuation.

**Recorded per run** (`runs/<tag>/meta.json`): checkpoint, parameter count, preprocessing, beams, device, peak
memory, timing, torch/python/platform versions, and raw strict and loose metrics. Per-image outputs, including beams
and candidate scores, are in `runs/<tag>/predictions.csv`.
