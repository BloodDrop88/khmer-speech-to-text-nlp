"""Training/evaluation data shared by both models (Whisper and XLSR-53).

Both training scripts load the data through these functions, so the two models are trained, tuned and
tested on exactly the same clips with exactly the same labels:

  train = FLEURS km_kh train + SLR42 (SLR42 word spaces removed)
  dev   = FLEURS km_kh dev    (checkpoint selection)
  test  = FLEURS km_kh test   (final CER)

Clips are kept only if the audio is at most 30 s and the label is at most 448 Whisper tokens. These are
Whisper's limits; XLSR-53 does not have them, but it uses the same filter so the comparison is fair.
The logs of both runs print the same "kept N clips (H h)" lines as evidence.

Runs on Kaggle (training/kaggle_job.py bundles this file into the training script).
"""

import csv
import subprocess
import tarfile
import zipfile

import soundfile as sf
import soxr
from huggingface_hub import hf_hub_download

from normalize import clean_text, normalize_for_cer

SR = 16000
MAX_AUDIO_S = 30.0
MAX_LABEL_TOKENS = 448  # Whisper's decoder limit
SLR42_URLS = ["https://www.openslr.org/resources/42/km_kh_male.zip",
              "https://openslr.trmal.net/resources/42/km_kh_male.zip"]


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return soxr.resample(audio, sr, SR) if sr != SR else audio


def fleurs_split(split, data_dir, punctuation="keep"):
    tsv = hf_hub_download("google/fleurs", f"data/km_kh/{split}.tsv", repo_type="dataset")
    tar_path = hf_hub_download("google/fleurs", f"data/km_kh/audio/{split}.tar.gz", repo_type="dataset")
    with tarfile.open(tar_path) as tar:
        tar.extractall(f"{data_dir}/fleurs")
    rows = []
    with open(tsv, encoding="utf-8", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            rows.append({"path": f"{data_dir}/fleurs/{split}/{r[1]}", "text": clean_text(r[2], punctuation=punctuation),
                         "raw": r[2], "gender": r[6].lower(), "source": "fleurs"})
    return rows


def slr42(data_dir, punctuation="keep"):
    zip_path = f"{data_dir}/km_kh_male.zip"
    for url in SLR42_URLS:
        if subprocess.run(["wget", "-q", "-O", zip_path, url]).returncode == 0:
            break
    else:
        raise RuntimeError("SLR42 download failed from all mirrors")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    rows = []
    with open(f"{data_dir}/km_kh_male/line_index.tsv", encoding="utf-8") as f:
        for line in f:
            utt_id, _, text = line.rstrip("\n").split("\t")
            rows.append({"path": f"{data_dir}/km_kh_male/wavs/{utt_id}.wav",
                         "text": clean_text(text, remove_spaces=True, punctuation=punctuation),
                         "raw": text, "gender": "male", "source": "slr42"})
    return rows


def load_and_filter(rows, whisper_tokenizer, name):
    """Load the audio and keep the clips that fit Whisper's limits (see module docstring).

    Each kept row gets "audio" (16 kHz float32) and "whisper_labels" (Whisper token ids).
    """
    kept, dropped = [], {"too_long_audio": 0, "too_long_label": 0, "empty": 0}
    for r in rows:
        if not r["text"]:
            dropped["empty"] += 1
            continue
        audio = load_audio(r["path"])
        if len(audio) / SR > MAX_AUDIO_S:
            dropped["too_long_audio"] += 1
            continue
        labels = whisper_tokenizer(r["text"]).input_ids
        if len(labels) > MAX_LABEL_TOKENS:
            dropped["too_long_label"] += 1
            continue
        kept.append({**r, "audio": audio, "whisper_labels": labels})
    hours = sum(len(r["audio"]) for r in kept) / SR / 3600
    print(f"{name}: kept {len(kept)} clips ({hours:.2f} h), dropped {dropped}")
    return kept


def check_no_overlap(train_rows, eval_rows, name):
    """Leakage check: how many evaluation sentences also appear (after normalization) in the training set."""
    seen = {normalize_for_cer(r["text"]) for r in train_rows}
    n = sum(normalize_for_cer(r["text"]) in seen for r in eval_rows)
    print(f"leakage check: {n} of {len(eval_rows)} {name} sentences also appear in the training data")
    return n
