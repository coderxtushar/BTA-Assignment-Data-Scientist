# Submission artefacts

| File | What it is |
|---|---|
| `preds.csv` | **The submission.** `filename,prediction` for all 486 test images, produced by the frozen model with the default (safety-weighted) operating point. An empty prediction means the system abstained. |
| `alternatives/preds_raw.csv` | Same model, raw OCR output, no lexicon and no abstention (`--operating-point raw`). |
| `alternatives/preds_reward_v2.csv` | Same model, policy maximising the brief's reward v2 (`--operating-point reward_v2`). |
| `alternatives/preds_threshold.csv` | Same model, dual-threshold version of the safety-weighted policy (`--operating-point safety_weighted_threshold`). |
| `debug_preds.csv` | Diagnostic only: raw OCR text, decision source and selector probability for each image. |
| `run_log.txt` | Console log of the exact command that produced `preds.csv`. |
| `FORM_ANSWERS.md` | Paste-ready answers for every field of the application form. |

Exact command:
```bash
python predict.py --images ../Dataset/Test_Set_500 --lexicon data/medicine_names.txt --out submission/preds.csv
```
The test directory is `Test_Set_500` rather than `test_images`, and the lexicon is `data/medicine_names.txt`
(training labels; no lexicon was supplied). The command is otherwise exactly the required interface.

Check the file:
```bash
python evaluation/validate_csv.py --csv submission/preds.csv --images ../Dataset/Test_Set_500
```

## Uploading to Google Drive ("Anyone with the link")
No Drive link was created; that needs your Google account.
1. Open <https://drive.google.com>, then **New → File upload**, and choose `submission/preds.csv`.
2. Right-click the uploaded file and choose **Share → Share**.
3. Under *General access*, change *Restricted* to **Anyone with the link**, with role **Viewer**.
4. Click **Copy link**, then **Done**, and paste the link into the application form.
5. Optional check: open the link in a private browser window; the CSV should be viewable without signing in.

To share the repository, push it to GitHub. The `.gitignore` already excludes the dataset, model weights and raw
per-image run outputs. Before making it public, check the dataset licence for the label-derived files
`data/medicine_names.txt` and `data/splits.csv` (see the README, Limitations). Distribute the checkpoint
`models/medscript-trocr/` (~250 MB) as a GitHub Release asset or a Drive folder.
