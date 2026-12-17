"""Generate the Kaggle / Colab notebooks (kept as code so they stay in sync).

    python notebooks/make_notebooks.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def nb(cells):
    return {
        "cells": [
            {"cell_type": c[0], "metadata": {}, "source": c[1].strip("\n").splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if c[0] == "code" else {})}
            for c in cells
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "nbformat": 4, "nbformat_minor": 5,
    }


COMMON = [
    ("markdown", """
# MedScript-Eval — cloud GPU experiments ({platform})

Runs the experiments that do not fit a 4 GB local GPU: TrOCR-base / TrOCR-large
fine-tuning and Qwen2-VL-2B zero-shot in fp16. Uses exactly the same split,
lexicon, metrics and decoding code as the local runs.

**Data:** attach the assignment dataset (folders `Train_Set/`, `Test_Set_500/`
and `Train_Label.csv`). `Test_Label_500.csv` is never read by any script here.
"""),
    ("code", """
# 1. get the code (upload the repo as a dataset/zip, or git clone your fork)
import os

REPO = "{repo_dir}"
DATA = "{data_dir}"              # folder containing Train_Set/, Train_Label.csv, Test_Set_500/
os.chdir(REPO)
os.environ["MEDSCRIPT_DATA_DIR"] = DATA
!pip install -q -r requirements.txt
!nvidia-smi
"""),
    ("code", """
# 2. rebuild the deterministic split + lexicon and check it matches the committed split
!python experiments/prepare_data.py
!git diff --stat data/splits.csv || true    # must be empty: same split as local runs
"""),
    ("code", """
# 3. TrOCR-base fine-tuning (~6-8 GB VRAM at bs 8 fp16). Same recipe as trocr-small.
!python experiments/download_models.py trocr-base
!python experiments/train_trocr.py --init models/trocr-base --out models/trocr-base-ft --epochs 10 --bs 8 --grad-accum 2 --lr 3e-5 --fp16
!python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-base-ft --tag trocr-base-ft_gray --variant gray --fp16
!python evaluation/evaluate.py --tag trocr-base-ft_gray
"""),
    ("code", """
# 4. (optional, needs ~12 GB) TrOCR-large
!python experiments/download_models.py trocr-large
!python experiments/train_trocr.py --init models/trocr-large --out models/trocr-large-ft --epochs 10 --bs 4 --grad-accum 4 --lr 2e-5 --fp16
!python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-large-ft --tag trocr-large-ft_gray --variant gray --fp16
!python evaluation/evaluate.py --tag trocr-large-ft_gray
"""),
    ("code", """
# 5. Qwen2-VL-2B-Instruct zero-shot (Apache-2.0). On a 16 GB GPU bitsandbytes is
#    optional; the wrapper uses 4-bit NF4 so results are comparable with the local run.
!pip install -q bitsandbytes==0.44.1
!python experiments/download_models.py qwen2vl-2b
!python experiments/benchmark_models.py --model qwen2vl --checkpoint models/qwen2vl-2b --tag qwen2vl-2b_zs_gray --variant gray --beams 1
!python evaluation/evaluate.py --tag qwen2vl-2b_zs_gray
"""),
    ("code", """
# 6. collect results -> download runs.zip and copy runs/<tag>/ into the local repo,
#    then: python experiments/aggregate_results.py
!python experiments/aggregate_results.py
!zip -qr runs.zip runs reports/model_comparison.csv
"""),
]


def main():
    for platform, repo, data, fname in [
        ("Kaggle", "/kaggle/working/MedScript-Eval", "/kaggle/input/medscript-dataset/Dataset", "kaggle_gpu_experiments.ipynb"),
        ("Colab", "/content/MedScript-Eval", "/content/drive/MyDrive/MedScript/Dataset", "colab_gpu_experiments.ipynb"),
    ]:
        cells = [(t, s.replace("{platform}", platform).replace("{repo_dir}", repo).replace("{data_dir}", data))
                 for t, s in COMMON]
        if platform == "Colab":
            cells.insert(1, ("code", "from google.colab import drive\ndrive.mount('/content/drive')"))
        (HERE / fname).write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
        print("wrote", fname)


if __name__ == "__main__":
    main()
