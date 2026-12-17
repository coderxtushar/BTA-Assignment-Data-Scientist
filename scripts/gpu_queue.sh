#!/usr/bin/env bash
# Sequential GPU job queue (one job at a time so timings are uncontaminated).
# Waits for any running train_trocr.py to finish first. Each step logs to runs/queue_<step>.log
# and failures do not stop later steps.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export CUDA_MODULE_LOADING=LAZY PYTHONUNBUFFERED=1

# train_meta.json is the last file train_trocr.py writes before exiting
while [ ! -f models/trocr-small-ft/train_meta.json ]; do sleep 20; done
sleep 15

step() { local name=$1; shift; echo "[$(date +%H:%M:%S)] START $name"; "$@" > "runs/queue_${name}.log" 2>&1; echo "[$(date +%H:%M:%S)] END $name exit=$?"; }

step trocrft_bench $PY experiments/benchmark_models.py --model trocr --checkpoint models/trocr-small-ft --tag trocr-small-ft_gray --variant gray
step trocrft_eval  $PY evaluation/evaluate.py --tag trocr-small-ft_gray
for v in none gray autocontrast inkcrop binarize denoise; do
  step "ablation_$v" $PY experiments/benchmark_models.py --model trocr --checkpoint models/trocr-small-ft --tag "ablation_trocr-small-ft_$v" --variant "$v" --beams 1 --no-candidates
done
step crnn_train $PY experiments/train_crnn.py --out models/crnn --epochs 40
step crnn_bench $PY experiments/benchmark_models.py --model crnn --checkpoint models/crnn --tag crnn_gray --variant gray
step crnn_eval  $PY evaluation/evaluate.py --tag crnn_gray
step florence_bench $PY experiments/benchmark_models.py --model florence2 --checkpoint models/florence2-base --tag florence2-base_zs_gray --variant gray --beams 1
step florence_eval  $PY evaluation/evaluate.py --tag florence2-base_zs_gray
step qwen_smoke $PY experiments/benchmark_models.py --model qwen2vl --checkpoint models/qwen2vl-2b --tag smoke_qwen --variant gray --beams 1 --limit 5
ok=$(grep -c '"tag": "smoke_qwen"' runs/queue_qwen_smoke.log)
rm -rf runs/smoke_qwen
if [ "$ok" -gt 0 ]; then
  step qwen_bench $PY experiments/benchmark_models.py --model qwen2vl --checkpoint models/qwen2vl-2b --tag qwen2vl-2b_zs_gray_sub200 --variant gray --beams 1 --limit 200
  step qwen_eval  $PY evaluation/evaluate.py --tag qwen2vl-2b_zs_gray_sub200
fi
step aggregate $PY experiments/aggregate_results.py
step ablation_report $PY experiments/ablation_report.py
echo "[$(date +%H:%M:%S)] QUEUE DONE"
