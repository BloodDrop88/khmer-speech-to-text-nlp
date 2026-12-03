"""Kaggle GPU kernel: Whisper fine-tuning runs (see EXPERIMENT_LOG.md).

Run 1 settings (decided Oct 26):
  - start from vanilla openai/whisper-small
  - train on FLEURS km_kh train + SLR42 (SLR42 word spaces removed)
  - labels keep punctuation and digits as written (other options compared after Oct 28)
  - select the best checkpoint by CER on FLEURS dev
  - report CER on FLEURS test for: vanilla whisper-small, seanghay/whisper-small-khmer-v2, our model

Variant punct_strip (decided Nov 28): same as run 1, but punctuation is stripped from the training
labels only. Dev/test keep run 1's text so the length filter keeps the same clips; CER ignores
punctuation either way. Baselines are skipped (already measured in run 1).

Data loading lives in src/data.py (shared with training/xlsr/train_xlsr.py, so both models see the same
clips). Run 1 and punct_strip ran on Kaggle before that code was moved out of this file (Nov 28); the
behaviour is unchanged.

Variant long (decided Nov 29): run 1 trained longer (up to 3000 steps instead of 1000), so Whisper gets
a GPU-time budget closer to XLSR-53's 6 h; run 1's dev CER was still falling at step 1000.

Run it on Kaggle with training/kaggle_job.py, which bundles src/normalize.py and src/data.py into this file:
  python training/kaggle_job.py push whisper [--variant punct_strip | --variant long --steps 3000
                                              --finish-by HH:MM] [--smoke]

Output (/kaggle/working/):
  model/                    best fine-tuned model + processor
  results/cer_summary.csv   model, test set, CER overall and by gender
  results/pred_*.csv        per-clip reference, hypothesis, CER
  results/log_history.json  training loss and dev CER per eval step
"""

import csv
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone

subprocess.run(["pip", "install", "-q", "jiwer"], check=True)

import jiwer
import numpy as np
import torch
from transformers import (GenerationConfig, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
                          WhisperForConditionalGeneration, WhisperProcessor)

from normalize import normalize_for_cer
from data import SR, MAX_LABEL_TOKENS, fleurs_split, slr42, load_and_filter, check_no_overlap

SMOKE_TEST = False  # kaggle_job.py --smoke sets this to True
VARIANT = "run1"    # kaggle_job.py --variant ... sets this

VARIANTS = {
    "run1": {"name": "run1_whisper-small_fleurs+slr42", "train_punctuation": "keep", "baselines": True},
    "punct_strip": {"name": "punctstrip_whisper-small_fleurs+slr42", "train_punctuation": "strip", "baselines": False},
    "long": {"name": "long_whisper-small_fleurs+slr42", "train_punctuation": "keep", "baselines": False},
}
RUN = VARIANTS[VARIANT]

BASE_MODEL = "openai/whisper-small"
BASELINES = ["openai/whisper-small", "seanghay/whisper-small-khmer-v2"]
LANGUAGE, TASK = "khmer", "transcribe"

MAX_STEPS = 1000  # run 1 and punct_strip; kaggle_job.py --steps 3000 for the long variant
EVAL_STEPS = 500
TRAIN_DEADLINE_UTC = ""  # e.g. "2026-11-29T10:00" (kaggle_job.py --finish-by): fits the steps + hard stop
SECONDS_PER_STEP = 6.6   # measured in run 1 (1000 steps in 6,394 s on 2x T4, evaluations included)
LEARNING_RATE = 1e-5
WARMUP_STEPS = 300
EFFECTIVE_BATCH = 16

DATA = "/kaggle/tmp/data"
CKPT = "/kaggle/tmp/ckpt"
OUT = "/kaggle/working"

if SMOKE_TEST:
    MAX_STEPS, EVAL_STEPS, WARMUP_STEPS = 40, 20, 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ---------------------------------------------------------------- data (loading: src/data.py)

class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, rows, feature_extractor):
        self.rows, self.fe = rows, feature_extractor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        feats = self.fe(r["audio"], sampling_rate=SR).input_features[0]
        return {"input_features": feats, "labels": r["whisper_labels"]}


class Collator:
    def __init__(self, processor, decoder_start_token_id):
        self.processor, self.start = processor, decoder_start_token_id

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        labels = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.start).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


# ---------------------------------------------------------------- evaluation

def cer(refs, hyps):
    pairs = [(normalize_for_cer(r), normalize_for_cer(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    return jiwer.cer([r for r, _ in pairs], [h for _, h in pairs])


@torch.no_grad()
def transcribe(model, processor, rows, batch_size=16):
    model.eval()
    device = next(model.parameters()).device
    hyps = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        feats = processor.feature_extractor([r["audio"] for r in chunk], sampling_rate=SR,
                                            return_tensors="pt").input_features
        out = model.generate(feats.to(device, dtype=model.dtype), language=LANGUAGE, task=TASK, max_new_tokens=440)
        hyps.extend(processor.tokenizer.batch_decode(out, skip_special_tokens=True))
    return hyps


def evaluate_and_save(model, processor, rows, model_name, set_name, summary):
    start = time.time()
    hyps = transcribe(model, processor, rows)
    refs = [r["text"] for r in rows]
    safe = model_name.replace("/", "__")
    with open(f"{OUT}/results/pred_{safe}_{set_name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "gender", "reference", "hypothesis", "cer"])
        for r, h in zip(rows, hyps):
            w.writerow([os.path.basename(r["path"]), r["gender"], r["text"], h,
                        f"{cer([r['text']], [h]):.4f}" if normalize_for_cer(r["text"]) else ""])
    row = {"model": model_name, "test_set": set_name, "n": len(rows), "cer": cer(refs, hyps)}
    for g in ("male", "female"):
        idx = [i for i, r in enumerate(rows) if r["gender"] == g]
        row[f"cer_{g}"] = cer([refs[i] for i in idx], [hyps[i] for i in idx]) if idx else ""
    summary.append(row)
    print(f"{model_name} on {set_name}: CER {row['cer']:.4f} ({(time.time() - start) / 60:.1f} min)")
    for r, h in list(zip(refs, hyps))[:3]:
        print("  REF:", r, "\n  HYP:", h)


def write_summary(summary):
    with open(f"{OUT}/results/cer_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "test_set", "n", "cer", "cer_male", "cer_female"])
        w.writeheader()
        w.writerows(summary)


class TimeBudget(TrainerCallback):
    """Stop training (with a final eval + save, so the best checkpoint is still kept) after budget_s seconds."""

    def __init__(self, budget_s):
        self.start, self.budget_s = time.time(), budget_s

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() - self.start > self.budget_s and not control.should_training_stop:
            print(f"time budget reached at step {state.global_step}: stopping after a final eval + save")
            control.should_training_stop = control.should_evaluate = control.should_save = True
        return control


# ---------------------------------------------------------------- main

def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(f"{OUT}/results", exist_ok=True)
    n_gpu = torch.cuda.device_count()
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)], "| smoke test:", SMOKE_TEST,
          "| variant:", VARIANT, RUN)

    processor = WhisperProcessor.from_pretrained(BASE_MODEL, language=LANGUAGE, task=TASK)
    tok = processor.tokenizer

    train_rows = fleurs_split("train", DATA, RUN["train_punctuation"]) + slr42(DATA, RUN["train_punctuation"])
    dev_rows, test_rows = fleurs_split("dev", DATA), fleurs_split("test", DATA)
    if SMOKE_TEST:
        train_rows, dev_rows, test_rows = train_rows[::40], dev_rows[:32], test_rows[:32]
    train = load_and_filter(train_rows, tok, "train (FLEURS train + SLR42)")
    dev = load_and_filter(dev_rows, tok, "dev (FLEURS dev)")
    test = load_and_filter(test_rows, tok, "test (FLEURS test)")
    check_no_overlap(train, dev, "dev")
    check_no_overlap(train, test, "test")

    summary = []

    # Baselines first, so their numbers exist even if training fails.
    for name in BASELINES if RUN["baselines"] else []:
        m = WhisperForConditionalGeneration.from_pretrained(name).to(DEVICE, dtype=DTYPE)
        # seanghay's generation config predates the language= argument; reuse the base model's
        m.generation_config = GenerationConfig.from_pretrained(BASE_MODEL)
        evaluate_and_save(m, WhisperProcessor.from_pretrained(name), test, name, "fleurs_test", summary)
        del m
        torch.cuda.empty_cache()
    write_summary(summary)

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model.generation_config.language = LANGUAGE
    model.generation_config.task = TASK
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = np.where(pred.label_ids == -100, tok.pad_token_id, pred.label_ids)
        hyps = tok.batch_decode(pred_ids, skip_special_tokens=True)
        refs = tok.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": cer(refs, hyps)}

    max_steps, budget_s = MAX_STEPS, None
    if TRAIN_DEADLINE_UTC:  # fit the schedule into the time left when training actually starts
        deadline = datetime.fromisoformat(TRAIN_DEADLINE_UTC).replace(tzinfo=timezone.utc)
        budget_s = (deadline - datetime.now(timezone.utc)).total_seconds()
        fit = int(budget_s / SECONDS_PER_STEP) // EVAL_STEPS * EVAL_STEPS
        max_steps = max(EVAL_STEPS, min(MAX_STEPS, fit))
    per_device = max(1, EFFECTIVE_BATCH // max(1, n_gpu))
    args = Seq2SeqTrainingArguments(
        output_dir=CKPT,
        per_device_train_batch_size=per_device,
        per_device_eval_batch_size=per_device,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        max_steps=max_steps,
        gradient_checkpointing=True,
        fp16=DEVICE == "cuda",
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=EVAL_STEPS,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=MAX_LABEL_TOKENS,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=SpeechDataset(train, processor.feature_extractor),
        eval_dataset=SpeechDataset(dev, processor.feature_extractor),
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
        callbacks=[TimeBudget(budget_s)] if budget_s else None,
    )
    print(f"max steps: {max_steps} (of {MAX_STEPS}), deadline: {TRAIN_DEADLINE_UTC or 'none'} UTC")
    start = time.time()
    trainer.train()
    print(f"training took {(time.time() - start) / 60:.1f} min")

    with open(f"{OUT}/results/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    trainer.save_model(f"{OUT}/model")
    processor.save_pretrained(f"{OUT}/model")

    best = trainer.model.to(DEVICE, dtype=DTYPE).eval()
    best.config.use_cache = True
    evaluate_and_save(best, processor, test, RUN["name"], "fleurs_test", summary)
    write_summary(summary)
    print(open(f"{OUT}/results/cer_summary.csv").read())
    shutil.rmtree(CKPT, ignore_errors=True)


if __name__ == "__main__":
    main()
