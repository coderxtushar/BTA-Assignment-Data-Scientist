# Model-selection rule (written before the fine-tuned results were available)

Fixed at 15:10 on 2026-12-17, after the zero-shot TrOCR runs and before any fine-tuned model was evaluated, so that
the choice cannot be fitted to the outcome.

All quantities are measured on the validation block (n = 889), out-of-fold, using each model's own lexicon-aware
decoding with calibrated abstention. The decoding objective is reward v2.

1. **Safety gate.** Exclude any model whose dangerous-substitution rate under its deployed policy is more than 2
   percentage points above the best model's. About 2 pp is the width of the 95% CI at n = 889.
2. **Primary metric.** Among the remaining models, choose the highest mean reward v2. It folds together correct
   answers (+10), dangerous substitutions (−15), invalid spellings (−3) and justified or unjustified abstention
   (+1/−2).
3. **Tie-break** (reward-v2 difference < 0.3, about one bootstrap standard error): prefer the model with
   - (a) higher exact match on *rare and unseen* names;
   - (b) lower ECE of the calibrated confidence;
   - (c) lower latency and peak GPU memory, because the target hardware is a 4 GB GTX 1650 or CPU;
   - (d) lower deployment complexity: no `trust_remote_code`, no bitsandbytes, fewer dependencies.
4. **Feasibility veto.** A model that cannot run `predict.py` offline on the 4 GB GPU *and* on CPU, within about 2 s
   per image, cannot be the deployed model. It can still appear in the comparison.
