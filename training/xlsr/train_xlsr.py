"""Kaggle GPU kernel: fine-tune Wav2Vec2-XLSR-53 with CTC on Khmer (the second model in our comparison).

Same data as Whisper run 1 (src/data.py): FLEURS km_kh train + SLR42 for training, FLEURS dev for picking
the best checkpoint, the same 718 FLEURS test clips for the final CER, scored with the same
normalize_for_cer. Labels are the same text as run 1 (punctuation kept).

How the two models differ:
  Whisper-small  encoder-decoder; writes BPE tokens one at a time, each conditioned on the previous ones
                 (the decoder works like a built-in language model); pre-trained on 680k h of labelled audio.
  XLSR-53        encoder only (CNN feature encoder + 24 Transformer layers) + a new linear layer that
                 picks one character (or "blank") for every 20 ms of audio, independently (CTC); pre-trained
                 self-supervised on 56k h of unlabelled audio in 53 languages, never on text.

Recipe: the standard XLSR-53 fine-tuning setup from the Hugging Face blog "Fine-Tune XLSR-Wav2Vec2 for
low-resource ASR" (LR 3e-4, warmup 500, batch 32, frozen CNN feature encoder, SpecAugment-style time
masking 0.05, layerdrop 0.1). The vocabulary is every character in the training labels, plus blank/pad
and unknown; "|" marks a space.

Run it on Kaggle with `python training/kaggle_job.py push xlsr`, which bundles src/normalize.py and
src/data.py into this file; `--smoke` runs a short test on a small subset to check the pipeline and
measure the time per step.

Output (/kaggle/working/):
  model/                         best checkpoint (by dev CER) + processor (vocab.json)
  results/cer_summary.csv        CER on FLEURS test, overall and by gender (same format as Whisper)
  results/pred_*.csv             per-clip reference, hypothesis, CER (same 718 clips as Whisper)
  results/log_history.json       training loss and dev CER per eval step
  results/logprobs_{dev,test}.npz  per-clip character log-probabilities, for n-gram LM decoding later
"""

import csv
import json
import os
import shutil
import statistics
import subprocess
import time

subprocess.run(["pip", "install", "-q", "jiwer"], check=True)

import jiwer
import numpy as np
import torch
import transformers
from transformers import (Trainer, TrainerCallback, TrainingArguments, Wav2Vec2CTCTokenizer,
                          Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor, WhisperTokenizer)

from normalize import normalize_for_cer
from data import SR, fleurs_split, slr42, load_and_filter, check_no_overlap

SMOKE_TEST = False  # kaggle_job.py --smoke sets this to True

RUN_NAME = "xlsr53_fleurs+slr42"
BASE_MODEL = "facebook/wav2vec2-large-xlsr-53"
WHISPER = "openai/whisper-small"  # only its tokenizer, to apply the same clip filter as Whisper run 1

MAX_STEPS = 3500            # from the smoke test's time per step; the Nov 29 run stopped at the budget, step 2852
TRAIN_BUDGET_H = 6.0        # safety net: stop, evaluate and save if training runs longer than this
EVAL_STEPS = 500
LEARNING_RATE = 3e-4
WARMUP_STEPS = 500
EFFECTIVE_BATCH = 32
PER_DEVICE_BATCH = 8

DATA = "/kaggle/tmp/data"
CKPT = "/kaggle/tmp/ckpt"
OUT = "/kaggle/working"

if SMOKE_TEST:
    MAX_STEPS, EVAL_STEPS, WARMUP_STEPS, TRAIN_BUDGET_H = 40, 20, 5, 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- vocabulary and data

def build_processor(train_rows, out_dir):
    chars = sorted({c for r in train_rows for c in r["text"]} - {" "})
    vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2, **{c: i + 3 for i, c in enumerate(chars)}}
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=1)
    tokenizer = Wav2Vec2CTCTokenizer(f"{out_dir}/vocab.json", unk_token="[UNK]", pad_token="[PAD]",
                                     word_delimiter_token="|", bos_token=None, eos_token=None,
                                     do_lower_case=False)
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=True)
    print(f"vocabulary: {len(vocab)} symbols ({len(chars)} characters + pad/blank, unknown, space)")
    return Wav2Vec2Processor(feature_extractor=fe, tokenizer=tokenizer)


class CTCDataset(torch.utils.data.Dataset):
    def __init__(self, rows, processor):
        self.rows, self.processor = rows, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        values = self.processor.feature_extractor(r["audio"], sampling_rate=SR).input_values[0]
        return {"input_values": values, "labels": r["ctc_labels"]}


class LengthGroupedSampler(torch.utils.data.Sampler):
    """Shuffle, then sort by length inside groups of 50 batches, so each batch holds clips of similar
    length (SLR42 clips are ~5 s, FLEURS ~15 s; mixing them wastes most of the compute on padding)."""

    def __init__(self, lengths, batch_size, seed=42):
        self.lengths, self.batch_size, self.seed, self.epoch = lengths, batch_size, seed, 0

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        idx = torch.randperm(len(self.lengths), generator=g).tolist()
        group = self.batch_size * 50
        chunks = [sorted(idx[i:i + group], key=lambda j: -self.lengths[j]) for i in range(0, len(idx), group)]
        return iter([j for chunk in chunks for j in chunk])


class CTCCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_values": f["input_values"]} for f in features], padding=True, return_attention_mask=True,
            return_tensors="pt")
        labels = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], padding=True,
                                              return_tensors="pt")
        batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        return batch


# ---------------------------------------------------------------- evaluation

def cer(refs, hyps):
    pairs = [(normalize_for_cer(r), normalize_for_cer(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    return jiwer.cer([r for r, _ in pairs], [h for _, h in pairs])


@torch.no_grad()
def transcribe(model, processor, rows, batch_size=8, keep_logprobs=False):
    """Greedy CTC decoding: best symbol per frame, merge repeats, drop blanks. Each clip is cut to its real
    length (padding frames are discarded), so batching does not change the output."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["audio"]))
    hyps, logprobs = [None] * len(rows), {}
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        batch = processor.feature_extractor([rows[i]["audio"] for i in idx], sampling_rate=SR, padding=True,
                                            return_attention_mask=True, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(batch.input_values.to(device), attention_mask=batch.attention_mask.to(device)).logits
        lp = torch.log_softmax(logits.float(), dim=-1)
        lengths = model._get_feat_extract_output_lengths(batch.attention_mask.sum(-1)).tolist()
        for j, i in enumerate(idx):
            clip = lp[j, :lengths[j]]
            hyps[i] = processor.decode(clip.argmax(-1).cpu().numpy())
            if keep_logprobs:
                logprobs[os.path.basename(rows[i]["path"])] = clip.cpu().numpy().astype(np.float16)
    if was_training:
        model.train()
    return hyps, logprobs


def evaluate_and_save(model, processor, rows, model_name, set_name, summary):
    start = time.time()
    hyps, logprobs = transcribe(model, processor, rows, keep_logprobs=True)
    refs = [r["text"] for r in rows]
    with open(f"{OUT}/results/pred_{model_name}_{set_name}.csv", "w", newline="", encoding="utf-8") as f:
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
    return logprobs


def write_summary(summary):
    with open(f"{OUT}/results/cer_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "test_set", "n", "cer", "cer_male", "cer_female"])
        w.writeheader()
        w.writerows(summary)


class CTCTrainer(Trainer):
    """Trainer whose evaluation is our own dev-set CER (greedy decoding, padding removed), so checkpoint
    selection uses exactly the same CER as the final test score."""

    def __init__(self, *args, dev_rows=None, processor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.dev_rows, self.processor = dev_rows, processor

    def _get_train_sampler(self, *args, **kwargs):
        lengths = [len(r["audio"]) for r in self.train_dataset.rows]
        return LengthGroupedSampler(lengths, self.args.train_batch_size, seed=self.args.seed)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        start = time.time()
        hyps, _ = transcribe(self.model, self.processor, self.dev_rows)
        metrics = {f"{metric_key_prefix}_cer": cer([r["text"] for r in self.dev_rows], hyps)}
        self.log(metrics)
        print(f"step {self.state.global_step}: dev CER {metrics[f'{metric_key_prefix}_cer']:.4f} "
              f"({time.time() - start:.0f} s) | example: {hyps[0][:80]!r}")
        with open(f"{OUT}/results/log_history.json", "w") as f:  # partial log, in case the run is cut off
            json.dump(self.state.log_history, f, indent=1)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics


class TimeKeeper(TrainerCallback):
    """Prints the median time per optimizer step, and stops (with a final eval + save) if training would
    run past the time budget, so the run always finishes with results."""

    def __init__(self, budget_s):
        self.start, self.budget_s, self.last, self.durations = time.time(), budget_s, None, []

    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        if self.last is not None:
            self.durations.append(now - self.last)
        self.last = now
        if state.global_step % 100 == 0 and self.durations:
            print(f"step {state.global_step}: median {statistics.median(self.durations):.2f} s/step, "
                  f"{(now - self.start) / 3600:.2f} h elapsed")
        if now - self.start > self.budget_s and not control.should_training_stop:
            print(f"time budget reached at step {state.global_step}: stopping after a final eval + save")
            control.should_training_stop = control.should_evaluate = control.should_save = True
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        self.last = None  # do not count evaluation time as step time
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.durations:
            print(f"TIMING: median {statistics.median(self.durations):.2f} s per optimizer step "
                  f"(batch {EFFECTIVE_BATCH}) over {len(self.durations)} steps")
        return control


# ---------------------------------------------------------------- main

def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(f"{OUT}/results", exist_ok=True)
    n_gpu = torch.cuda.device_count()
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)], "| smoke test:", SMOKE_TEST,
          "| torch", torch.__version__, "| transformers", transformers.__version__)

    whisper_tok = WhisperTokenizer.from_pretrained(WHISPER, language="khmer", task="transcribe")
    train_rows = fleurs_split("train", DATA) + slr42(DATA)
    dev_rows, test_rows = fleurs_split("dev", DATA), fleurs_split("test", DATA)
    if SMOKE_TEST:
        train_rows, dev_rows, test_rows = train_rows[::40], dev_rows[:32], test_rows[:32]
    train = load_and_filter(train_rows, whisper_tok, "train (FLEURS train + SLR42)")
    dev = load_and_filter(dev_rows, whisper_tok, "dev (FLEURS dev)")
    test = load_and_filter(test_rows, whisper_tok, "test (FLEURS test)")
    check_no_overlap(train, dev, "dev")
    check_no_overlap(train, test, "test")

    processor = build_processor(train, f"{OUT}/model")
    for r in train:
        r["ctc_labels"] = processor.tokenizer(r["text"]).input_ids
    unknown = sum(c not in processor.tokenizer.get_vocab() for r in test for c in r["text"].replace(" ", ""))
    print(f"test characters not in the training vocabulary: {unknown}")

    model = Wav2Vec2ForCTC.from_pretrained(
        BASE_MODEL, attention_dropout=0.1, hidden_dropout=0.1, feat_proj_dropout=0.0, mask_time_prob=0.05,
        layerdrop=0.1, ctc_loss_reduction="mean", ctc_zero_infinity=True,
        pad_token_id=processor.tokenizer.pad_token_id, vocab_size=len(processor.tokenizer))
    model.freeze_feature_encoder()
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M total, "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.0f}M trained")

    accum = max(1, EFFECTIVE_BATCH // (PER_DEVICE_BATCH * max(1, n_gpu)))
    args = TrainingArguments(
        output_dir=CKPT,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=accum,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_STEPS,
        gradient_checkpointing=True,
        fp16=DEVICE == "cuda",
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=EVAL_STEPS,
        save_total_limit=2,
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
    )
    print(f"batch: {PER_DEVICE_BATCH} per GPU x {max(1, n_gpu)} GPU(s) x {accum} accumulation steps "
          f"(length-grouped)")
    trainer = CTCTrainer(
        model=model,
        args=args,
        train_dataset=CTCDataset(train, processor),
        eval_dataset=CTCDataset(dev, processor),  # required by Trainer; our evaluate() uses dev_rows
        data_collator=CTCCollator(processor),
        processing_class=processor.feature_extractor,
        callbacks=[TimeKeeper(TRAIN_BUDGET_H * 3600)],
        dev_rows=dev,
        processor=processor,
    )
    start = time.time()
    trainer.train()
    print(f"training took {(time.time() - start) / 60:.1f} min")

    with open(f"{OUT}/results/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    trainer.save_model(f"{OUT}/model")
    processor.save_pretrained(f"{OUT}/model")

    best = trainer.model.to(DEVICE).eval()
    summary = []
    test_lp = evaluate_and_save(best, processor, test, RUN_NAME, "fleurs_test", summary)
    write_summary(summary)
    _, dev_lp = transcribe(best, processor, dev, keep_logprobs=True)
    np.savez_compressed(f"{OUT}/results/logprobs_test.npz", **test_lp)
    np.savez_compressed(f"{OUT}/results/logprobs_dev.npz", **dev_lp)
    print(open(f"{OUT}/results/cer_summary.csv").read())
    shutil.rmtree(CKPT, ignore_errors=True)


if __name__ == "__main__":
    main()
