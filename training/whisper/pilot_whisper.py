"""Kaggle GPU kernel: short Whisper pilot runs, a check of run 1's training settings (Nov 29).

Run 1 used the standard Whisper fine-tuning recipe (learning rate 1e-5, from the Hugging Face guide).
After run 1 and XLSR-53 had finished, we checked the two settings most likely to hold Whisper back, with
short runs that change one thing at a time:

  P0_control         run 1's settings (the reference: pilots are compared at the same length)
  P1_lr3e-5          learning rate 1e-5 -> 3e-5 (bigger update steps; run 1's dev CER was still falling)
  P2_frozen_encoder  only the decoder is trained; the encoder ("the ears") keeps its pre-trained weights

Everything else is run 1's: same clips (src/data.py), effective batch 16, same seed (same data order).
Each pilot trains 500 steps (warm-up 150 steps = 30% of training, as in run 1) and is scored on FLEURS
dev at steps 250 and 500. The test set is not used: settings are never chosen by looking at test results.
A 500-step result shows the direction of an effect, not final quality.

Run it on Kaggle: python training/kaggle_job.py push whisper_pilots   (bundles normalize.py, data.py and
train_whisper.py, whose dataset, collator and CER code this script reuses).

Output (/kaggle/working/results/):
  pilots.csv                   one row per pilot and evaluation: step, dev CER, trainable parameters, time
  log_history_<pilot>.json     training loss and dev CER of each pilot
"""

import csv
import gc
import json
import os
import time

import numpy as np
import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

from data import MAX_LABEL_TOKENS, fleurs_split, slr42, load_and_filter, check_no_overlap
from train_whisper import (BASE_MODEL, CKPT, DATA, DEVICE, EFFECTIVE_BATCH, LANGUAGE, OUT, SMOKE_TEST, TASK,
                           Collator, SpeechDataset, cer)

PILOTS = [
    {"name": "P0_control", "learning_rate": 1e-5, "freeze_encoder": False},
    {"name": "P1_lr3e-5", "learning_rate": 3e-5, "freeze_encoder": False},
    {"name": "P2_frozen_encoder", "learning_rate": 1e-5, "freeze_encoder": True},
]
PILOT_STEPS, PILOT_WARMUP, PILOT_EVAL_STEPS = 500, 150, 250
SEED = 42

if SMOKE_TEST:
    PILOT_STEPS, PILOT_WARMUP, PILOT_EVAL_STEPS = 20, 5, 10


def run_pilot(pilot, processor, train, dev, n_gpu):
    tok = processor.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model.generation_config.language = LANGUAGE
    model.generation_config.task = TASK
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    if pilot["freeze_encoder"]:
        model.freeze_encoder()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n=== {pilot['name']}: learning rate {pilot['learning_rate']}, freeze encoder {pilot['freeze_encoder']}, "
          f"trainable parameters {trainable / 1e6:.0f}M of {total / 1e6:.0f}M")

    def compute_metrics(pred):
        label_ids = np.where(pred.label_ids == -100, tok.pad_token_id, pred.label_ids)
        hyps = tok.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = tok.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": cer(refs, hyps)}

    per_device = max(1, EFFECTIVE_BATCH // max(1, n_gpu))
    args = Seq2SeqTrainingArguments(
        output_dir=f"{CKPT}/{pilot['name']}",
        per_device_train_batch_size=per_device,
        per_device_eval_batch_size=per_device,
        learning_rate=pilot["learning_rate"],
        warmup_steps=PILOT_WARMUP,
        max_steps=PILOT_STEPS,
        seed=SEED,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # works when the encoder is frozen
        fp16=DEVICE == "cuda",
        eval_strategy="steps",
        eval_steps=PILOT_EVAL_STEPS,
        save_strategy="no",  # pilots are only measured, not kept
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=MAX_LABEL_TOKENS,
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
    )
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    history = trainer.state.log_history
    with open(f"{OUT}/results/log_history_{pilot['name']}.json", "w") as f:
        json.dump(history, f, indent=1)
    rows = [{"pilot": pilot["name"], "learning_rate": pilot["learning_rate"],
             "freeze_encoder": pilot["freeze_encoder"], "trainable_params_M": round(trainable / 1e6),
             "step": e["step"], "dev_cer": round(e["eval_cer"], 4), "minutes": round(minutes, 1)}
            for e in history if "eval_cer" in e]
    for r in rows:
        print(f"{pilot['name']} step {r['step']}: dev CER {r['dev_cer']:.4f}")
    print(f"{pilot['name']} took {minutes:.1f} min")
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(f"{OUT}/results", exist_ok=True)
    n_gpu = torch.cuda.device_count()
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)], "| smoke test:", SMOKE_TEST,
          f"| pilots: {[p['name'] for p in PILOTS]}, {PILOT_STEPS} steps each")

    processor = WhisperProcessor.from_pretrained(BASE_MODEL, language=LANGUAGE, task=TASK)
    train_rows = fleurs_split("train", DATA) + slr42(DATA)
    dev_rows = fleurs_split("dev", DATA)
    if SMOKE_TEST:
        train_rows, dev_rows = train_rows[::40], dev_rows[:32]
    train = load_and_filter(train_rows, processor.tokenizer, "train (FLEURS train + SLR42)")
    dev = load_and_filter(dev_rows, processor.tokenizer, "dev (FLEURS dev)")
    check_no_overlap(train, dev, "dev")

    fields = ["pilot", "learning_rate", "freeze_encoder", "trainable_params_M", "step", "dev_cer", "minutes"]
    with open(f"{OUT}/results/pilots.csv", "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    for pilot in PILOTS:
        rows = run_pilot(pilot, processor, train, dev, n_gpu)
        with open(f"{OUT}/results/pilots.csv", "a", newline="") as f:  # written after each pilot
            csv.DictWriter(f, fieldnames=fields).writerows(rows)
    print("\n" + open(f"{OUT}/results/pilots.csv").read())


if __name__ == "__main__":
    main()
