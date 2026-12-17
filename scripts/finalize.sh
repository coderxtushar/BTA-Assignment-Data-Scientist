#!/usr/bin/env bash
# Freeze the final model, produce the submission, validate, hash, score once, test.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export CUDA_MODULE_LOADING=LAZY PYTHONUNBUFFERED=1
TEST_DIR=../Dataset/Test_Set_500
LEX=data/medicine_names.txt

while [ ! -f models/trocr-small-ft-all/train_meta.json ]; do sleep 20; done
sleep 10
echo "[$(date +%H:%M:%S)] freeze"
$PY experiments/freeze_model.py --policy-tag trocr-small-ft_gray --checkpoint models/trocr-small-ft-all \
    --dest models/medscript-trocr --counts-from all > runs/finalize_freeze.log 2>&1 || { echo "freeze failed"; exit 1; }

mkdir -p submission/alternatives
echo "[$(date +%H:%M:%S)] predict (exact command)"
{ echo "\$ python predict.py --images $TEST_DIR --lexicon $LEX --out submission/preds.csv";
  $PY predict.py --images $TEST_DIR --lexicon $LEX --out submission/preds.csv --debug-out submission/debug_preds.csv; } \
  > submission/run_log.txt 2>&1
for op in raw reward_v2 safety_weighted_threshold; do
  name=$op; [ "$op" = safety_weighted_threshold ] && name=threshold
  echo "[$(date +%H:%M:%S)] predict --operating-point $op"
  $PY predict.py --images $TEST_DIR --lexicon $LEX --out submission/alternatives/preds_${name}.csv --operating-point $op \
    > runs/finalize_predict_${name}.log 2>&1
done

echo "[$(date +%H:%M:%S)] validate"
for f in submission/preds.csv submission/alternatives/preds_*.csv; do
  echo -n "$f: "; $PY evaluation/validate_csv.py --csv "$f" --images $TEST_DIR
done

echo "[$(date +%H:%M:%S)] integrity manifest"
$PY evaluation/integrity.py --write && $PY evaluation/integrity.py --verify

echo "[$(date +%H:%M:%S)] one-time held-out score"
$PY evaluation/final_heldout_score.py --preds submission/preds.csv --labels ../Dataset/Test_Label_500.csv \
    --extra-preds submission/alternatives/preds_raw.csv submission/alternatives/preds_reward_v2.csv \
    submission/alternatives/preds_threshold.csv > runs/finalize_heldout.log 2>&1
echo "heldout exit=$?"

echo "[$(date +%H:%M:%S)] tests"
$PY -m pytest -q -p no:cacheprovider tests > runs/finalize_pytest.log 2>&1; tail -2 runs/finalize_pytest.log
echo "[$(date +%H:%M:%S)] FINALIZE DONE"
