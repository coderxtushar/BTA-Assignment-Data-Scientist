# What I would do with five more hours

The bottleneck is **reading unseen names safely**, not choosing among known ones. About half of the names in a new
ID block never occur in training, and selection can't recover what recognition misses. So the hours go first to
recognition and to measuring how reliable the evaluation is, and last to RL.

> **Re-prioritised after the one-time held-out score** (`reports/final_heldout_score.md`). Recognition transferred
> to the test block (raw EM 70.8%), but the safety gain did not: dangerous substitutions fell only from 10.1% to
> 9.3%, because the retrained model is more confident than the selector was calibrated for. Fixing calibration
> transfer is now item 0.

| # | Work | Time | Why it is worth it | What would change |
|---|---|---|---|---|
| 0 | **Calibration that transfers**: train K = 4 models on blocked folds with the exact final recipe, fit the selector and thresholds on their pooled out-of-fold outputs, then refit; *or* keep a fixed calibration block out of the final training run. Check with a label-free shift test (abstention rate on new images vs on calibration images). | 2 h on a T4 | The submission's safety mechanism under-delivered on test because it was calibrated on a weaker model. This is the main methodological defect found. | A dangerous-rate reduction that survives deployment |
| 1 | **Blocked k-fold validation** (5 contiguous ID folds) for the selected model and the strongest alternative, with bootstrap CIs on the *differences* between models | 1.5 h on a Kaggle T4 | The current comparison rests on one 889-image block whose label mix differs sharply from other blocks ("Dexter" 56 vs "Tablet" 0). Some model gaps may sit inside block-to-block variance. | Confidence that the selected model wins, or evidence that it doesn't |
| 2 | **TrOCR-base fine-tune with fp16 on a T4** (notebook ready) | 1 h | Base was worse zero-shot, but larger decoders often fine-tune better. Locally it is 3.4× slower in fp16 and too big for full fp32 training. | Possibly higher accuracy on unseen names; deployment cost to be weighed |
| 3 | **Unseen-name and rare-name evaluation set**: report exact match and CER separately for names with 0, 1–2, 3–9 and 10+ training examples, plus a *synthetic* rare set (render lexicon names in handwriting fonts for names absent from training) | 45 min | Most deployment errors come from the long tail; aggregate exact match hides it. | Calibration per bucket; possibly bucket-specific thresholds |
| 4 | **Confusable-pair analysis**: for the 797 lexicon pairs within 2 edits, measure the pairwise confusion matrix and set *pair-specific* abstention margins | 45 min | Dangerous substitutions concentrate on these pairs (e.g. zymef/zymet, m-lucas / m-lucas 10). A single global threshold is too blunt. | Lower dangerous rate at the same coverage |
| 5 | **Calibration robustness**: temperature-scale per frequency bucket, add conformal risk control (guarantee dangerous rate ≤ α on exchangeable data) | 30 min | The current calibrator is fit on 445 images per fold. A distribution-free bound is more defensible for a safety claim. | A stated guarantee instead of a point estimate |
| 6 | **Reward-weight sensitivity sweep and stronger attacks**: a learned adversarial policy that searches the reward space (e.g. CMA-ES over bandit weights) rather than hand-written attacks | 30 min | The hand-written attacks found the known exploits. A search-based attacker finds the unknown ones. | Hardened reward weights |
| 7 | **Clean-machine reproducibility run**: fresh venv on Linux CPU, then `predict.py` from the released checkpoint, then a byte-compare of `preds.csv`; record wheel hashes | 20 min | Windows-only testing so far. Beam search should be deterministic across platforms, but this has not been verified. | A reproducibility statement backed by evidence |

**Deliberately not prioritised.**
- *Running RL.* The feasibility experiment (`reports/rl_feasibility.md`) found that a learned candidate selector
  *does* help (reward v3 2.04 vs 1.24 for the threshold rule). But full-information supervised training gets that
  gain far more reliably than bandit RL (sd 0.05 vs 0.95), and 30.1% of images have no correct candidate for any
  policy to select. More supervised training is the better use of GPU hours: the validation curve was still rising
  at epoch 10.
- *Larger VLMs* (Qwen2.5-VL-7B and similar). Qwen2-VL-2B in 4-bit ran at 12–14 s/image on the GTX 1650 and described unrelated
  scenes ("a pair of scissors with a blue background"). The visual features were broken in the 4-bit / fp16-compute
  setup on this GPU, so its capability is unmeasured; it needs a T4 run in fp16 without quantisation. Florence-2-base reached 4.6% zero-shot. Both need constrained
  decoding to be safe, which costs as much engineering as the lexicon rescoring we already have.

**Added after the experiments:** train for more than 10 epochs. The validation exact match rose 26.1 → 40.0 → 49.6
→ 52.3% at epochs 3, 6, 9 and 10 and had not plateaued. This takes about 1 h on a T4, and is the single cheapest
expected gain.
