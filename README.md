# Silent video lip reader (GRID)

This project trains a character-level visual speech recognizer: silent mouth video in, a sentence out. It uses a 3D convolutional visual front-end, a two-layer bidirectional LSTM, and CTC loss. It is deliberately designed to start with a few speakers before expanding to GRID's full 16 GB download.

> **Scope:** GRID is controlled laboratory speech with a six-word fixed grammar. Good results here do **not** imply reliable lip-reading for unconstrained or CCTV video.

## 1. Install

Use Python 3.10–3.12 where possible. Create and activate a virtual environment, then run:

```powershell
python -m pip install -r requirements.txt
```

Download the Face Landmarker task model once:
```powershell
New-Item -ItemType Directory -Force assets | Out-Null
Invoke-WebRequest `
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task `
  -OutFile assets/face_landmarker.task
```

## 2. Download a small GRID subset

Download `alignments.zip` **and** a few speaker video archives from [the GRID Zenodo record](https://zenodo.org/records/3625687). Speaker 21 has no video. Place the extracted corpus under `data/raw/` (or use another location with `--raw-root`). The manifest builder searches recursively, so either normal Zenodo extraction or an organizer layout works:

```text
data/raw/s1/<utterance>.mpg       data/raw/s1/align/<utterance>.align
data/raw/s1/video/<utterance>.mpg data/raw/s1/align/<utterance>.align
data/raw/alignments/s1/<utterance>.align
```

For a first run, use 2–3 training speakers and 1 held-out speaker. Never put the held-out speaker in training: that split measures speaker-independent performance.

## 3. Make targets and a manifest

```powershell
python -m scripts.build_manifest --raw-root data/raw --output data/manifests/all.csv
```

This strips `sil` and `sp` from every alignment file and saves the remaining six-word sentence.

## 4. Extract mouth crops

```powershell
python -m scripts.extract_mouths `
  --manifest data/manifests/all.csv `
  --landmarker assets/face_landmarker.task `
  --output-dir data/mouths
```

For a first smoke test on a CPU, add `--limit-per-speaker 5`. Confirm it completes and that the saved crops look correct before starting the full corpus.

Each successful utterance becomes a `float32` array with shape `(frames, 50, 100)`. The script saves `data/manifests/all_with_crops.csv`; use this for training.

## 5. Train, holding speakers out

```powershell
python -m scripts.train `
  --manifest data/manifests/all_with_crops.csv `
  --train-speakers s1 s2 s3 `
  --val-speakers s4 `
  --epochs 30 --batch-size 4 --output-dir runs/baseline
```

The script calculates normalization statistics **only from training crops**, trains with CTC, and reports character error rate (CER) and word error rate (WER) separately for the validation speakers. It also reports train-split metrics so you can see the expected seen-vs-unseen speaker gap.

## 6. Evaluate or decode a checkpoint

```powershell
python -m scripts.evaluate `
  --manifest data/manifests/all_with_crops.csv `
  --checkpoint runs/baseline/best.pt --speakers s4
```

## What to expect

On a tiny subset, expect mostly poor, unstable transcripts: CTC needs data and several epochs. Start by confirming that targets look right and mouth crops actually contain lips. Expand the number of training speakers gradually. Report CER/WER for both seen training speakers and genuinely unseen speakers; the latter is the meaningful generalization score.

## Baseline result

The initial CPU run used 3,968 usable GRID utterances: speakers `s1`–`s3` for training and the previously unseen speaker `s4` for evaluation. After 12 epochs, the model was evaluated on 993 held-out utterances:

| Metric | Held-out speaker result |
| --- | ---: |
| Character error rate (CER) | 56.45% |
| Word error rate (WER) | 95.08% |

Example:

```text
Reference:  bin blue at f two again
Prediction: pay bree it q sive again
```

This is an early baseline, not a production-ready lip reader. The model learned aspects of GRID's constrained sentence pattern, but it still confuses letters, digits, and words. More training speakers, longer training, and a stronger visual front-end are needed to improve speaker-independent WER.

## Project layout

```text
lipread/                 reusable model, data, metrics, preprocessing
scripts/                 command-line workflow
data/raw/                downloaded GRID corpus (ignored by git)
data/mouths/             generated crops (ignored by git)
runs/                    checkpoints and metrics (ignored by git)
```
