# RL feasibility assessment

**Question.** Is there anything for a reinforcement-learning policy to learn here, beyond supervised recognition
plus a decoding rule? And if there is, is RL the right way to learn it?

**Short answer.**
- **Yes, something can be learned:** a candidate-selection and abstention policy over OCR and lexicon candidates.
  Learned out-of-fold, it beats hand-fitted thresholds on every axis.
- **RL is not the right way to learn it.** Every training label is known, so the reward of *every* action can be
  computed offline. Training the same policy with full information (cost-sensitive supervised learning) is better
  and 19× more stable than training it from bandit feedback (REINFORCE).
- We therefore **deploy the full-information-trained selector** and recommend **not** running RL on the OCR model
  now (see `rl/training_plan.md`).

## Setup (all measured, nothing simulated)
- **Data:** outputs of the fine-tuned TrOCR-small on the validation block (n = 889). That is 5 beams plus up to 15
  model-scored lexicon candidates per image (`runs/trocr-small-ft_gray/predictions.csv`).
- **Environment:** `rl/environment.py`, a contextual bandit.
  - Observation: 7 features per candidate and 4 global features.
  - Action: one of up to 16 candidates, or abstain.
  - Reward: computed by a separate `RewardOracle` that holds the labels.
- **Training reward:** v3 safety-weighted (correct +10, invalid −3, dangerous −50, justified abstain +1, unjustified
  abstain −2). This is the utility chosen for deployment.
- **Protocol:** cross-fitted. Train on validation half A (earlier IDs) and evaluate on half B, then the reverse;
  metrics are pooled. Learned policies use 5 seeds and 40 epochs; we report mean ± sd.
- **Ambiguous subset** (n = 400): images whose top-2 lexicon candidates are within 0.5 nats/token in model score, or
  within 2 edits in spelling.
- **Code:** `experiments/rl_feasibility.py`. Raw results: `reports/rl_feasibility_results.json`.

## Results (out-of-fold)

| # | Policy | EM | Dangerous | Invalid | Coverage | Selective acc | Reward v2 | **Reward v3** | Ambiguous: EM / dangerous / v3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Base OCR (top beam) | 53.3% | 6.5% | 40.2% | 100% | 53.3% | 3.15 | 0.87 | 62.0% / 6.0% / 2.24 |
| 2a | Lexicon rescoring, no abstention | 54.8% | 9.8% | 35.4% | 100% | 54.8% | 2.95 | −0.48 | 63.2% / 8.0% / 1.46 |
| 2b | Threshold rule, reward-v2 optimum | 52.8% | 9.3% | 14.4% | 76.5% | 69.0% | **3.43** | 0.16 | 60.0% / 8.3% / 1.48 |
| 2c | Threshold rule, reward-v3 optimum | 40.7% | 4.4% | 13.0% | 58.2% | 70.0% | 2.77 | 1.24 | 48.7% / 4.3% / 2.18 |
| **3** | **RL: REINFORCE contextual bandit** (bandit feedback) | 35.1% ± 12.4 | 3.5% | 6.0% | 44.6% | 79.2% | 2.44 | 1.20 ± 0.95 | 42.9% / 3.6% / 1.93 |
| **4** | **Same policy, full-information training** | **44.1% ± 0.7** | **3.9%** | 7.6% | 55.6% | 79.3% | 3.41 | **2.04 ± 0.05** | 53.5% / 4.4% / 2.81 |
| 5 | Always abstain | 0% | 0% | 0% | 0% | — | −1.10 | −1.10 | 0% / 0% / −1.29 |
| 6 | Most frequent medicine ("Tablet") | 0% | 100% | 0% | 100% | 0% | −15.00 | −50.00 | 0% / 100% / −50.00 |
| 7 | Oracle (correct candidate if one exists, else abstain) | 69.9% | 0% | 0% | 69.9% | 100% | 7.29 | 7.29 | 76.2% / 0% / 7.86 |

Per-seed reward v3:

| Training | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| Bandit | 2.00 | 0.05 | 0.03 | 2.06 | 1.86 |
| Full information | 2.11 | 2.02 | 1.98 | 2.03 | 2.08 |

Two of the five bandit seeds collapsed into over-abstention (coverage 23–27%).

## Findings

1. **There is a real decision problem, and a learned selector improves on hand-fitted thresholds.** Policy 4 beats
   the v3 threshold rule (2c) with *higher* exact match (+3.4 pp), *lower* dangerous rate (−0.5 pp) and higher reward
   v3 (2.04 vs 1.24). It uses information the threshold rule ignores:
   - the training-frequency prior of each candidate;
   - whether the candidate came from the decoder or from the lexicon;
   - edit distance to the free-form hypothesis;
   - rank.
2. **The decision is not saturated.** The correct name is among the candidates for 69.9% of images, but the best
   learned policy answers correctly on 44.1% at its chosen coverage, and base OCR on 53.3%. Better ranking could
   recover up to 16.6 pp (69.9 − 53.3). The remaining 30.1% of images, where no candidate is correct, are a
   recognition problem that no selection policy can fix.
3. **Bandit-feedback RL is the wrong tool here.**
   - REINFORCE on the same policy class and the same reward reaches reward v3 1.20 ± 0.95.
   - The full-information update reaches 2.04 ± 0.05.
   - Three bandit seeds converge to roughly the full-information solution, and two collapse into over-abstention.
     That is the classic variance and exploration failure of learning from sampled actions only.
   - With labels available offline, RL throws away information.
4. **RL only reproduces supervised correctness here.** Every action's reward is a deterministic function of (label,
   candidate), so the "RL" objective is a cost-sensitive classification problem. Situations that *would* justify RL:
   - feedback only on the answer actually given, such as pharmacist corrections in deployment; that needs
     off-policy estimators (IPS or doubly robust);
   - or optimising the *OCR decoder itself* with a sequence-level, non-differentiable safety reward
     (RLOO/GRPO-style; see `rl/training_plan.md`).
5. **The reward choice dominates everything else.** Under v2, the best threshold rule (2b) maximises reward by
   accepting 9.3% dangerous substitutions, *more* than raw OCR. Under v3, the same machinery halves them.
   `reports/reward_sweep.csv` shows how the dangerous penalty moves the operating point.

## Decision
- **Deployed:** the full-information-trained linear selector (policy 4), refit on the whole validation block
  (`experiments/fit_selector.py` → `decoding_policy.json`, operating point `safety_weighted`). Its decisions in
  `predict.py` were checked against the offline evaluation: 30/30 identical (`experiments/check_inference_consistency.py`).
- **Not done:** RL fine-tuning of the OCR model. The training plan describes how to do it and the conditions under
  which it becomes worthwhile.
- **Caveats:**
  - The selector was trained on outputs of the train-split model and is deployed on the model retrained on all
    training data. Its frequency feature is recomputed from all training labels.
  - Validation is a single contiguous block of 889 images, with about 445 per cross-fitting half.
