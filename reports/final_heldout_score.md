# Final held-out score (post-hoc, computed once)

Computed **after** the model, lexicon and decoding policy were frozen. The test labels were not used for any training, model selection, calibration or threshold choice.

## `submission/preds.csv`

SHA-256 `5ff022dc95456ea49f7abd512765fbd4d542a1303d10708bc87062d34f4e8792`

| metric | value |
|---|---|
| images scored | 486 (files without a label: 0) |
| exact match (strict) | **0.628** (95% CI 0.584–0.669) |
| exact match (loose, punctuation-insensitive) | 0.650 |
| CER / WER (answered only) | 0.049 / 0.197 |
| dangerous substitution rate | 0.093 (95% CI 0.070–0.122) |
| conditional dangerous rate (of wrong answers) | 0.643 |
| invalid prediction rate | 0.051 |
| abstention rate / coverage | 0.228 / 0.772 |
| selective accuracy | 0.813 |
| test names present in training lexicon | 0.650 |
| exact match on names seen / unseen in training | 0.804 / 0.300 |

## `submission/alternatives/preds_raw.csv`

SHA-256 `c17d461cbec15953dc624694ac317035676c35fe6c07e72577682ddbea352f8b`

| metric | value |
|---|---|
| images scored | 486 (files without a label: 0) |
| exact match (strict) | **0.708** (95% CI 0.666–0.746) |
| exact match (loose, punctuation-insensitive) | 0.737 |
| CER / WER (answered only) | 0.092 / 0.304 |
| dangerous substitution rate | 0.101 (95% CI 0.077–0.131) |
| conditional dangerous rate (of wrong answers) | 0.345 |
| invalid prediction rate | 0.191 |
| abstention rate / coverage | 0.000 / 1.000 |
| selective accuracy | 0.708 |
| test names present in training lexicon | 0.650 |
| exact match on names seen / unseen in training | 0.877 / 0.394 |

## `submission/alternatives/preds_reward_v2.csv`

SHA-256 `a6bcd305eaada607c5dd47d10ff67c6f97edb34b65f09d249e95bdf9202e9b89`

| metric | value |
|---|---|
| images scored | 486 (files without a label: 0) |
| exact match (strict) | **0.710** (95% CI 0.668–0.748) |
| exact match (loose, punctuation-insensitive) | 0.739 |
| CER / WER (answered only) | 0.060 / 0.234 |
| dangerous substitution rate | 0.126 (95% CI 0.099–0.158) |
| conditional dangerous rate (of wrong answers) | 0.629 |
| invalid prediction rate | 0.074 |
| abstention rate / coverage | 0.091 / 0.909 |
| selective accuracy | 0.781 |
| test names present in training lexicon | 0.650 |
| exact match on names seen / unseen in training | 0.902 / 0.353 |

## `submission/alternatives/preds_threshold.csv`

SHA-256 `24a1f1a21baa8395f38d9a1d425c5ebd4b5f60435e702fb6e8358ed5362269e8`

| metric | value |
|---|---|
| images scored | 486 (files without a label: 0) |
| exact match (strict) | **0.576** (95% CI 0.532–0.619) |
| exact match (loose, punctuation-insensitive) | 0.599 |
| CER / WER (answered only) | 0.055 / 0.214 |
| dangerous substitution rate | 0.078 (95% CI 0.057–0.106) |
| conditional dangerous rate (of wrong answers) | 0.535 |
| invalid prediction rate | 0.068 |
| abstention rate / coverage | 0.278 / 0.722 |
| selective accuracy | 0.798 |
| test names present in training lexicon | 0.650 |
| exact match on names seen / unseen in training | 0.731 / 0.288 |

---

## Interpretation (written after the single scoring pass; no re-scoring, no change to the submission)

| | Validation (out-of-fold, train-split model) | **Test (all-data model)** |
|---|---|---|
| Raw OCR: EM / dangerous | 53.3% / 6.5% | 70.8% / 10.1% |
| Submission policy (learned safety-weighted selector): EM / dangerous / abstain | 44.1% / 3.9% / 44.4% | **62.8% / 9.3% / 22.8%** |
| Threshold version: EM / dangerous / abstain | 40.7% / 4.4% / 41.8% | 57.6% / 7.8% / 27.8% |
| Reward-v2 policy: EM / dangerous / abstain | 52.8% / 9.3% / 23.5% | 71.0% / 12.6% / 9.1% |
| Share of true names present in the deployed lexicon | 51.7% | 65.0% |

What the numbers show:
1. **Recognition transferred and improved.** Raw exact match rose from 53.3% to 70.8%. The test block shares more
   names with training (65% vs 52%), and the final model was also trained on the validation block, which sits
   directly next to the test block in ID order. Exact match on names unseen in training is still low: 39.4% raw,
   30.0% for the submission.
2. **The safety gain did not transfer.**
   - On validation, the selector cut dangerous substitutions from 6.5% to 3.9% at a cost of 9.2 pp exact match.
   - On test it cut them only from 10.1% to 9.3%, at a cost of 8.0 pp.
   - Dangerous rates are higher on test for every policy. With more test names in the lexicon, a larger share of
     errors land on another valid name: 64% of the submission's wrong answers are dangerous.
3. **Label-free diagnostic of the calibration shift.** Running the *train-split* model with the same selector on
   the test images (`runs/diag/trainsplit_model_on_test.csv`, not scored) gives an abstention rate of 31.7%, against
   44.4% on validation. The deployed all-data model abstains on 22.8%. So the selector abstains less on the test
   images, and less again after the retrain: the retrained model is more confident than the selector was
   calibrated for. This is the transfer assumption flagged as unmeasured in `reports/model_selection.md`, and it
   did not hold.
4. **Consequence for the operating-point choice.** On this test set, raw OCR gives more exact matches (70.8% vs
   62.8%) with a similar dangerous rate (10.1% vs 9.3%). The submission was **not** changed: choosing an operating
   point by looking at test labels would turn the test set into a validation set. The fix belongs in the method:
   - fit the selector and thresholds on out-of-fold outputs of models trained exactly like the deployed one
     (k-fold over ID blocks, then refit);
   - or keep a calibration block out of the final training run;
   - and set the abstention level to hit a *target dangerous rate* via conformal risk control rather than a point
     estimate (future work #5).

Every number above comes from this single scoring pass or from label-free runs. Test labels were not opened again.
