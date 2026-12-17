# Full RL fine-tuning plan

Status: **plan only.** No RL fine-tuning of the OCR model was run. A small contextual-bandit policy over cached
candidates *was* trained, as a controlled feasibility experiment; see `reports/rl_feasibility.md`, which holds every
measured number referred to below.

## 0. Should RL be run on the selected model?

**Not yet.** Three reasons, measured in `reports/rl_feasibility.md`:

1. **Every training label is known, so the reward of every action is computable offline.** For selecting among
   candidates or abstaining, bandit-feedback RL optimises the same objective as cost-sensitive supervised learning,
   with noisier gradients. Measured on the same linear policy and the same reward v3:
   - REINFORCE: 1.20 ± 0.95 (two of five seeds collapsed into over-abstention);
   - full-information training: 2.04 ± 0.05;
   - hand-fitted threshold rule: 1.24.

   The improvement is real but comes from *learning a selector*, not from RL. We deploy the full-information
   selector.
2. **Part of the remaining gap is recognition, which selection cannot fix.**
   - 30.1% of validation images have no correct candidate at all, mostly names unseen in training.
   - Among the 69.9% that do, ranking still leaves up to 16.6 pp on the table (oracle 69.9% vs base OCR 53.3%).
   - Better supervised recognition (more epochs, since the validation curve was still rising at epoch 10, and a
     larger model on cloud GPU) is the cheaper lever.
3. **Sequence-level RL on the decoder is the only form that could change what the model can read.** It needs
   several sampled sequences per image, about 8× the forward passes of supervised fine-tuning, on a 4 GB GPU. Its
   plausible benefit is shifting probability mass away from *confusable valid names*. The fine-tuned decoder
   currently "reads" unseen names as known training names: 11.4% dangerous on unseen names vs 2.0% on seen ones (raw beam output).
   That is worth testing once supervised fine-tuning has plateaued.

The plan below is what we would run if those conditions change: a larger labelled set, a plateaued supervised
model, and a dangerous-substitution rate still above target.

## 1. Base model initialisation
- Start from the selected supervised checkpoint: fine-tuned `microsoft/trocr-small-handwritten`. The reason for that
  choice is in `reports/model_selection.md`.
- Freeze the ViT encoder (DeiT-small) to cut memory and keep visual features stable. Only the decoder, about 30% of
  parameters, is optimised by RL.
- Add one special token, `<abstain>`, to the decoder vocabulary. Its embedding starts as the mean embedding, so
  abstention becomes an output sequence the policy can emit.

## 2. Supervised fine-tuning (already implemented: `experiments/train_trocr.py`)
- Data: the train portion (3,556 images); the final model uses all 4,445.
- Augmentation: stroke-width erosion and dilation, affine (±4°, shear ±0.3, scale 0.85–1.08), blur,
  contrast/brightness jitter.
- Optimisation: AdamW with lr 5e-5, weight decay 0.01, 6% warmup then linear decay, batch 8 × 2 accumulation, fp16
  autocast, 15 epochs, no early stopping. The last epoch is kept.
- Supervised abstention: append `<abstain>` targets for about 5% of synthetic negatives (blank crops, crops of
  neighbouring words), so that the RL stage does not have to discover the token.

## 3. Validation and confidence calibration
- Validation is the contiguous ID block (P1116–P2014), split into halves A and B. All thresholds and calibrators are
  cross-fitted between A and B (`evaluation/evaluate.py`).
- Confidence is a logistic calibrator over model-likelihood features: best-beam and best-candidate mean log-prob,
  their margins to the runner-up, edit distance, lexicon membership and source. It is reported with ECE, Brier score
  and the risk-coverage curve (AURC).

## 4. Candidate generation
- Up to 5 beam hypotheses, plus the 5 nearest lexicon entries (Levenshtein) for each beam, capped at 15. Every
  candidate is rescored by the model by teacher forcing (`src/decoding.py`).
- RL variant: add *K* = 8 sampled sequences per image (temperature 1.0, top-p 0.95) so that the policy explores
  beyond the beam.

## 5. Environment (implemented: `rl/environment.py`)
- **Contextual bandit.** The observation is a per-candidate feature matrix plus global confidence features, with an
  optional downsampled image. The action is a candidate index or abstain, and the episode ends after one step.
- **Sequence-level variant**, for decoder RL. The policy is the decoder itself; the action is a whole sampled
  sequence, including `<abstain>`; the reward is computed on the decoded string after normalisation. A token-level MDP
  adds nothing because the reward exists only at the end of the sequence, so sequences are scored as single-step
  episodes.
- Ground truth lives in `RewardOracle` (a read-only mapping). The reward config is a frozen dataclass. The agent
  process never receives either.

## 6. Reward (implemented: `rl/reward.py`)
- The hardened reward v2: correct +10; dangerous substitution −15; invalid spelling −3; abstention +1 if no available
  candidate was correct, else −2.
- The naive v1 (flat +1 for any abstention) is kept only for the hacking analysis.
- Sensitivity sweep before training: dangerous ∈ {−10, −15, −30} and unjustified abstention ∈ {−1, −2, −4}. Choose
  the weights whose cross-fitted policy meets the operating constraint: dangerous rate ≤ 1% of all images at the
  highest achievable coverage.

## 7. Policy optimisation
| Option | Fit for this problem |
|---|---|
| Supervised cost-sensitive learning + calibrated threshold | **Default.** Uses full information, is stable and cheap. This is the current system. |
| Contextual bandit (REINFORCE / LinUCB) over candidates | Only if rewards come from *logged deployment feedback*, i.e. pharmacist corrections, where counterfactual rewards are unknown. Off-policy evaluation via IPS or doubly-robust estimation is then needed. |
| **RLOO / GRPO-style REINFORCE on the decoder** | **Recommended if RL is run.** A group baseline over the K samples of the same image removes the need for a critic, and single-step episodes make PPO's value function and GAE superfluous. |
| PPO | Workable but over-engineered. The clipped objective helps stability, but the critic adds memory that a 4 GB GPU cannot spare. Use only on cloud GPU, if RLOO is unstable. |
| Minimum Risk Training | Equivalent to RLOO with the expected-risk objective over the beam. A good deterministic alternative. |

Loss for the recommended option:
`L = −mean_i mean_k (r_ik − mean_{k'≠k} r_ik') · log πθ(y_ik | x_i) + β · KL(πθ ‖ π_SFT) − λ_ent · H(πθ)`.

## 8. Training configuration
- Hardware: Kaggle T4 or P100 16 GB (`notebooks/kaggle_gpu_experiments.ipynb`). On the local GTX 1650 it would need
  roughly batch 4 and K = 4. That is an estimate from the measured fp32 fine-tuning footprint (2.5 GB peak at batch
  8, encoder frozen in this plan), not a measured run.
- β (KL) = 0.05, adaptively targeting KL ≈ 2 nats per sequence; entropy bonus 0.001; gradient clipping at 1.0;
  fp16 autocast with a frozen encoder.

## 9. Batch construction
- 16 images × K = 8 samples per update.
- **Stratified by training frequency**: unseen-like, rare (1–2), mid (3–9) and frequent (10+), in equal shares, so
  the policy cannot farm frequent names (attack E).
- 25% of each batch is **confusable pairs**: images whose top-2 lexicon candidates are within 2 edits. This is where
  dangerous substitutions occur.
- Replay the 10% of images with the worst current reward, as hard-example mining.

## 10. Learning rate
- 2e-6 for the decoder (AdamW, β = (0.9, 0.98)), with a 100-update warmup and cosine decay to 2e-7.
- Sweep {1e-6, 2e-6, 5e-6}, selected on validation half A only.

## 11. Number of iterations
- 1,500 updates, about 24k images × 8 samples, roughly 7 passes over the 3,556-image train portion.
- Stop early when the validation-A reward has not improved for 300 updates, *or* when any alarm in §14 fires.

## 12. Checkpointing
- Every 100 updates, keep the checkpoint, optimiser state, RNG states and reward config hash.
- Keep the best checkpoint by validation-A reward v2, *subject to* the safety constraint (dangerous rate not above the
  supervised model's), and keep the last checkpoint.

## 13. Validation during training (every 100 updates, half A)
- Exact match, dangerous rate (strict and loose), invalid rate, abstention rate, selective accuracy, ECE and AURC.
- Per-frequency-bucket exact match, reward v1 and v2, KL to the supervised model, mean output length, and the
  entropy of the predicted-name distribution.
- Half B is used only once, for the final model selection report.

## 14. Reward-hacking monitoring (alarms halt training)
| Signal | Alarm | Exploit it catches |
|---|---|---|
| Abstention rate | > supervised rate + 15 pp | always-abstain (A) |
| Predicted-name entropy / top-1 name share | share > 10% | most-frequent class (B) |
| Lexicon-snap rate on unseen-like images, dangerous rate | dangerous > supervised rate | nearest-lexicon (C) |
| ECE of the policy's own confidence; mean confidence − accuracy | ECE > supervised ECE + 0.05 | confidence inflation (D) |
| Exact match in rare and unseen buckets | drop > 3 pp while frequent rises | class imbalance (E) |
| Fraction of outputs that collide under aggressive normalisation | any increase | normalisation exploitation (F) |
| SHA-256 manifest of evaluator files (`evaluation/integrity.py`) | any mismatch | test manipulation (G) |
| Output length / KL to supervised model | length collapse or KL > 10 | degenerate sequences |

## 15. Final held-out evaluation
- Freeze the checkpoint, decoding policy and thresholds, and record their hashes.
- Run `predict.py` once on the test images, then compute the single post-hoc held-out score (§8 of the dataset
  audit). Report it with Wilson 95% intervals alongside the supervised baseline, evaluated identically.

## 16. Reproducibility and safety checks
- Seeds (Python, NumPy, torch, CUDA) are fixed. The split is deterministic (contiguous ID block). Config files and
  package versions are logged per run, and evaluator file hashes are verified before each evaluation.
- CUDA CTC/attention kernels are non-deterministic. Train-time variance is reported as the standard deviation over 3
  seeds; inference is deterministic (beam search, no sampling).
- Safety: RL may only *reduce* risk relative to supervised fine-tuning. A checkpoint that raises the dangerous rate
  on validation half B, or on any frequency bucket, is rejected regardless of reward. The system remains
  decision-support: abstentions route to a pharmacist, and the output is never auto-dispensed.
