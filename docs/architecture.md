# Architecture

```
                       ┌──────────────────────────── predict.py (offline, deterministic) ───────────────────────────┐
 image dir ──► load ──►│ preprocess ──► OCR model ──► beams (5) ──► candidate generation ──► model rescoring ──►     │
 (.jpg/.png…)  (PIL)   │ (grey)        (TrOCR-ft)    + mean       (k nearest lexicon       (teacher-forced         │
                       │                              log-prob      names per beam)          log P(name | image))   │
                       │                                                                         │                  │
                       │                     ┌───────────────── decoding policy (fit on validation only) ─────────┐ │
                       │                     │ snap to lexicon name if its likelihood ≥ best free-form − margin    │ │
                       │                     │ else keep free-form OCR text (open vocabulary)                      │ │
                       │                     │ P(correct) = logistic calibrator(features)                          │ │
                       │                     │ abstain ('') if P(correct) < τ                                      │ │
                       │                     └─────────────────────────────────────────────────────────────────────┘ │
                       └──────────────────────────────────────────────────────────────► preds.csv (filename,prediction)

 Evaluation (never inside the agent/model process)
   evaluation/metrics.py      EM, CER, WER, invalid, dangerous, conditional dangerous, abstention, selective acc, ECE, AURC
   evaluation/evaluate.py     cross-fitted (val half A ↔ B) decoding-policy evaluation
   evaluation/integrity.py    SHA-256 manifest of labels / lexicon / evaluator code

 RL (Task 2)
   rl/environment.py  MedicineBanditEnv: obs = candidate features + confidence; action = candidate | abstain
   rl/reward.py       v1 naive (+10/+1/−3/−15), v2 hardened (justified abstention +1, unjustified −2)
   rl/bandit.py       linear softmax policy, REINFORCE (bandit feedback) / full-information control
   rl/reward_tests.py attacks A–G on real validation outputs
```
