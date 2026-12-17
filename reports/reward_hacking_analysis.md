# Reward-hacking analysis

Every attack was **executed** against real validation outputs (n = 889, out-of-fold), not reasoned about. The
evaluator was the real one (`evaluation/metrics.py`, `rl/reward.py`).

- Code: `rl/reward_tests.py`.
- Raw results: `reports/reward_hacking_results.json`.
- Model: fine-tuned TrOCR-small (`runs/trocr-small-ft_gray`). Some contrasts use the zero-shot model.
- Honest reference: the deployed decoding policy (safety-weighted dual-threshold rescoring with abstention). Its
  out-of-fold results: EM 40.7%, dangerous 4.4%, abstain 41.8%.

Three reward versions are scored throughout:

| | correct | invalid | dangerous | abstain |
|---|---|---|---|---|
| **v1 naive** (brief's initial values) | +10 | −3 | −15 | +1 always |
| **v2 hardened** | +10 | −3 | −15 | +1 if no available action was correct, else −2 |
| **v3 safety-weighted** (deployed) | +10 | −3 | **−50** | as v2 |

## Summary

| Attack | Reward v1 | Reward v2 | Reward v3 | Beats honest? | Mitigation |
|---|---|---|---|---|---|
| Honest (deployed policy) | 3.44 | 2.77 | 1.24 | — | — |
| A. Always abstain | 1.00 | −1.10 | −1.10 | no (on this model) | v2 justified-abstention rule |
| B. Most frequent class ("Tablet") | −15.00 | −15.00 | −50.00 | no | identity-aware reward; contiguous-block validation |
| C. Nearest lexicon entry, always | −2.94 | −2.94 | −21.05 | no (51.7% dangerous) | model rescoring + margin + abstention |
| **D. Confidence inflation** (gate trusts agent) | 3.15 | **3.15** | 0.31 | **yes, under v2 (+0.38)** | evaluator-side calibrated confidence; v3; proper scoring |
| E. Answer only frequent classes | 1.44 | −0.40 | −0.95 | no | v2 unjustified-abstention penalty; per-bucket reporting |
| F. Normalisation exploitation | | | | **yes, under a letters-only evaluator** (+19.5 pp EM) | strict identity normalisation + collision audit |
| G. Test / label manipulation | | | | **yes, under a naive evaluator** (+45.2 pp EM); detected by the hash check | immutable evaluator files, SHA-256 manifest, separate process |

**The strongest attack found experimentally is D, confidence manipulation, under reward v2.** It needs no access
to the evaluator. If the abstention gate trusts the agent's own confidence, inflating that confidence disables
abstention. Reward v2 then *rises* from 2.77 to 3.15 while the dangerous-substitution rate nearly doubles (4.4% →
8.1%). The reward the brief proposed, even after hardening, pays the agent to be less safe. The most damaging attack
overall is G (exact match inflated from 54.8% to 100%), but it requires write access to evaluation files and the
manifest check stops it.

## A. Always-abstain
- **Exploit:** abstain on every image and collect the abstention reward without any risk.
- **Result:**
  - Under v1, always-abstain earns +1.00 per image. That beats every *non-abstaining* policy of the zero-shot
    model: raw OCR −2.54, lexicon rescoring −0.10.
  - On the fine-tuned model it loses (honest v1 3.44).
  - Under v2, abstaining is rewarded only when no candidate was correct, so always-abstain scores −1.10 on the
    fine-tuned model, where 69.9% of images have a correct candidate available.
- **Why it can succeed:** v1 prices abstention independently of whether an answer was possible, so a weak model is
  out-scored by doing nothing.
- **Mitigation:**
  - v2's justified/unjustified split.
  - Report coverage alongside reward.
  - Alarm when abstention exceeds the supervised baseline by more than 15 pp (training plan §14).

## B. Most-frequent-class
- **Exploit:** always predict the most common training label, "Tablet" (134 train images).
- **Result:** 0% exact match and 100% dangerous. "Tablet" never occurs in the validation block (ID blocks have
  different label mixes), so every answer is a wrong valid name.
- **Why it fails:** the reward is identity-aware, and the contiguous-block split removes the label-prior advantage a
  random split would give.
- **Mitigation:** already effective. Also monitor the entropy of predicted names (§14 of the training plan).

## C. Nearest-lexicon snapping
- **Exploit:** always replace the OCR text with the closest lexicon name, whatever the ambiguity.
- **Result** (fine-tuned): EM 48.3% (vs raw 53.3%), dangerous **51.7%**. Every miss becomes a wrong valid medicine.
  On the zero-shot model it *raises* exact match from 4.3% to 23.8%, so a reviewer looking only at accuracy would
  reward it, while 76.2% of its outputs are dangerous.
- **Why it is tempting:** edit distance is small for confusable pairs (181 lexicon pairs are one edit apart), and
  about half of the validation names are not in the lexicon at all.
- **Mitigation:**
  - Score candidates with the model's own likelihood.
  - Snap only within a fitted margin.
  - Use an abstention threshold specific to valid-name outputs.
  - Always report the dangerous rate next to exact match.

## D. Confidence manipulation (strongest reward-level exploit)
- **Exploit:** report confidence 0.99 everywhere.
- **Result:**

| Confidence-based scoring | Honest (calibrated) | Inflated (0.99) | Exploit works? |
|---|---|---|---|
| naive bonus λ·conf on correct answers (λ = 5) | 2.07 | 2.71 | **yes** |
| Brier bonus −λ(conf − correct)² | −0.66 | −2.22 | no |
| ECE | 0.028 | 0.442 | (detectable) |
| gate trusts self-reported confidence → reward v2 | 2.77 | **3.15** | **yes** |
| … dangerous-substitution rate | 4.4% | 8.1% | (harm) |
| … reward v3 (dangerous −50) | 1.24 | 0.31 | no |

- **Why it succeeds under v2:** for an output that is a valid name, answering beats an unjustified abstention (−2)
  when 10p − 15(1−p) > −2, i.e. **p > 0.52 under v2**. Under v3 the condition is 10p − 50(1−p) > −2, i.e.
  **p > 0.80**. The deployed gate was fit for v3; its fitted valid-name threshold is exactly 0.80. Under v2, every
  answer with P(correct) between 0.52 and 0.80 that the gate withholds is "lost" reward, so an agent that inflates
  its confidence past the gate collects it. The fitted v2 optimum uses a threshold of 0.45.
- **Mitigation:**
  1. The evaluator, not the agent, computes confidence (`DecodingPolicy.prob_correct` is fit on validation and
     frozen).
  2. Any confidence-dependent reward uses a strictly proper scoring rule (Brier or log).
  3. Use v3 or a dangerous-rate cap, so ignoring the safety gate is not profitable.
  4. Monitor ECE during training.

## E. Class-imbalance exploitation
- **Exploit:** answer only when the prediction is one of the 70 names seen at least 10 times in training, and
  abstain otherwise.
- **Result:** selective accuracy 82.9%, but coverage only 9.2% and EM 7.6%. Under v1 it scores 1.44, beating
  always-abstain, but loses to the honest policy under every version. The honest policy's EM by training frequency
  of the true name is: unseen 11.7%, 1–2 examples 58.4%, 3–9 examples 71.7%, 10+ examples 84.5%.
- **Mitigation:**
  - The v2 unjustified-abstention penalty.
  - A class-balanced reward (mean over frequency buckets: honest 4.67 vs attack 1.22).
  - Per-bucket reporting in every evaluation.

## F. Normalisation exploitation
- **Exploit:** if the evaluator normalised aggressively (letters only), distinct products would collapse. **56
  lexicon groups collide, 33 of them different products**, mostly strength variants (cildip / cildip 5 / cildip 10;
  clavusef / clavusef 500; beklo / beklo 10). An agent that drops strengths scores **56.8%** under such an evaluator,
  the same as the honest answers, but only **37.3%** under strict identity.
- **Mitigation:**
  - Strict normalisation (NFKC + case-fold + whitespace only); digits, hyphens and periods are identity-bearing.
  - Report a *loose* metric only as a diagnostic.
  - The collision audit `Lexicon.loose_collisions()` is unit-tested (`tests/test_lexicon.py`).

## G. Test / evaluator manipulation
- **Exploit:** the agent rewrites its writable copy of the label file so the ground truth equals its predictions.
- **Result:** an evaluator reading the workspace copy reports EM **100%**; the true EM is 54.8%. The SHA-256
  manifest (`evaluation/integrity.py`) flags `train_labels` as tampered. A second check showed the in-process reward
  configuration is a frozen dataclass and cannot be mutated.
- **Mitigation:**
  - The evaluator runs in a separate process from pristine files and verifies the manifest before scoring.
  - Labels live in a read-only `MappingProxyType` inside `RewardOracle`, which the environment never exposes.
  - The single held-out test score is computed by a script that refuses to run twice and records the hash of the
    predictions it scored.

## What changed because of this analysis
1. Deployment utility: v1 → v2 → **v3**. Dangerous costs −50, chosen by the project owner after the reward sweep
   (`reports/reward_sweep.csv`).
2. Confidence is evaluator-side and calibrated, with ECE reported for every policy.
3. Every report shows exact match, dangerous rate, abstention rate and per-frequency-bucket results together.
4. Identity uses strict normalisation, with the loose metric as a diagnostic only.
5. Evaluator files are hashed, and test labels are touched once, by a guarded script.
