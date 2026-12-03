"""Model comparison demo: pick a model, give it one clip, see its Khmer text and CER.

Run from the project root, in the khmer-stt environment:
    python app/compare.py
Then open http://localhost:5051

Audio can be one of our 718 FLEURS test clips (the page then shows the correct text, the CER and what every
model wrote for that clip in our evaluation), a file, or a recording from the microphone.

Models (one is loaded at a time, to fit in 8 GB of RAM; switching takes a few seconds):
  Whisper-small zero-shot, seanghay/whisper-small-khmer-v2   downloaded from Hugging Face on first use
  Whisper run 1, Whisper long, XLSR-53                        need the trained weights (model.safetensors)
                                                               in results/<run>/model/, from the Kaggle outputs
  XLSR-53 + LM                                                 XLSR-53 + the character 5-gram of
                                                               src/xlsr_lm_decode.py, settings from
                                                               results/xlsr_lm/settings.json

Decoding is the same as in our evaluation: Whisper generate(language="khmer", task="transcribe",
max_new_tokens=440); XLSR greedy CTC; XLSR + LM the CTC prefix beam search with the same alpha, beta and beam.
CER uses src/normalize.py's normalize_for_cer, as in all our results.
"""

import csv
import gc
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import soxr
import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import xlsr_lm_decode as lmdec  # noqa: E402
from normalize import normalize_for_cer  # noqa: E402

PORT = 5051
SR = 16000
MAX_AUDIO_S = 30.0  # Whisper's limit; also applied to XLSR so both hear the same audio
BASE_MODEL = "openai/whisper-small"
TEST_AUDIO = ROOT / "data/raw/fleurs_km/audio/test"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
RES = ROOT / "results"

# key: (label, kind, source, saved test predictions)
MODELS = {
    "zeroshot": ("Whisper-small, zero-shot", "whisper", BASE_MODEL,
                 RES / "whisper/pred_openai__whisper-small_fleurs_test.csv"),
    "seanghay": ("seanghay (Whisper-small, outside model)", "whisper", "seanghay/whisper-small-khmer-v2",
                 RES / "whisper/pred_seanghay__whisper-small-khmer-v2_fleurs_test.csv"),
    "run1": ("Whisper run 1 (ours)", "whisper", RES / "whisper/model",
             RES / "whisper/pred_run1_whisper-small_fleurs+slr42_fleurs_test.csv"),
    "long": ("Whisper long (ours)", "whisper", RES / "whisper_long/model",
             RES / "whisper_long/pred_long_whisper-small_fleurs+slr42_fleurs_test.csv"),
    "xlsr": ("XLSR-53 (ours)", "xlsr", RES / "xlsr/model",
             RES / "xlsr/pred_xlsr53_fleurs+slr42_fleurs_test.csv"),
    "xlsr_lm": ("XLSR-53 + language model (ours)", "xlsr_lm", RES / "xlsr/model",
                RES / "xlsr_lm/pred_xlsr53+lm_fleurs_test.csv"),
}


def available(source):
    """Hugging Face names download on first use; our models need their weights in the folder."""
    if isinstance(source, str):
        return True
    return any(source.glob("*.safetensors")) or (source / "pytorch_model.bin").exists()


def read_preds(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


# The test clips, in the order of our prediction files, and what each model wrote for them.
SAVED = {key: read_preds(m[3]) for key, m in MODELS.items() if m[3].exists()}
CLIPS = [{"name": r["path"], "gender": r["gender"], "reference": r["reference"]}
         for r in read_preds(MODELS["xlsr"][3]).values()]
CLIP_INDEX = {c["name"]: i for i, c in enumerate(CLIPS)}


def cer(reference, hypothesis):
    ref, hyp = normalize_for_cer(reference), normalize_for_cer(hypothesis)
    return jiwer.cer(ref, hyp) if ref else None


# ---------------------------------------------------------------- models

class WhisperASR:
    def __init__(self, source):
        from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor
        self.processor = WhisperProcessor.from_pretrained(source)
        self.model = WhisperForConditionalGeneration.from_pretrained(source).to(DEVICE).eval()
        if isinstance(source, str):
            # the two outside models: seanghay's generation config predates language=, so as in our
            # evaluation both use the base model's (training/whisper/train_whisper.py)
            self.model.generation_config = GenerationConfig.from_pretrained(BASE_MODEL)

    @torch.no_grad()
    def __call__(self, audio):
        feats = self.processor.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_features
        out = self.model.generate(feats.to(DEVICE), language="khmer", task="transcribe", max_new_tokens=440)
        return self.processor.tokenizer.decode(out[0], skip_special_tokens=True).strip()


class XlsrASR:
    def __init__(self, source, with_lm):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.processor = Wav2Vec2Processor.from_pretrained(source)
        self.model = Wav2Vec2ForCTC.from_pretrained(source).to(DEVICE).eval()
        self.lm = None
        if with_lm:
            s = json.loads((RES / "xlsr_lm/settings.json").read_text(encoding="utf-8"))
            order = int(re.search(r"(\d+)-gram", s["lm"]).group(1))
            self.alpha, self.beta, self.beam = s["alpha"], s["beta"], s["beam"]
            self.blank, self.chars = lmdec.load_vocab()
            self.lm = lmdec.CharNgramLM(lmdec.training_texts(), order, lmdec.K)

    @torch.no_grad()
    def __call__(self, audio):
        x = self.processor.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_values
        lp = torch.log_softmax(self.model(x.to(DEVICE)).logits[0].float(), dim=-1).cpu()
        if self.lm is None:
            return self.processor.decode(lp.argmax(-1).numpy()).strip()
        return lmdec.beam_search(lp.numpy(), self.blank, self.chars, self.lm, self.alpha, self.beta, self.beam)


class Loaded:
    """Keeps one model in memory; loading another frees the first."""

    def __init__(self):
        self.key, self.asr = None, None
        self.lock = threading.Lock()

    def get(self, key):
        if key == self.key:
            return self.asr, 0.0
        self.key, self.asr = None, None
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        start = time.time()
        label, kind, source, _ = MODELS[key]
        self.asr = WhisperASR(source) if kind == "whisper" else XlsrASR(source, with_lm=kind == "xlsr_lm")
        self.key = key
        return self.asr, time.time() - start


LOADED = Loaded()


# ---------------------------------------------------------------- audio

def load_wav(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return soxr.resample(audio, sr, SR) if sr != SR else audio


def decode_upload(data, filename=""):
    """Any audio file to 16 kHz mono float32: soundfile first (wav, flac, ogg, mp3), then ffmpeg (m4a, webm...).
    ffmpeg reads a temporary file, not a pipe, because m4a/mp4 need a seekable input."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        return soxr.resample(audio, sr, SR) if sr != SR else audio
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix[:10]) as tmp:
            tmp.write(data)
            tmp.flush()
            out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", tmp.name, "-ac", "1", "-ar", str(SR),
                                  "-f", "f32le", "pipe:1"], capture_output=True)
        if out.returncode != 0 or not out.stdout:
            raise ValueError("could not read this audio file")
        return np.frombuffer(out.stdout, dtype=np.float32)


# ---------------------------------------------------------------- web

app = Flask(__name__)


@app.route("/")
def index():
    models = [{"key": k, "label": m[0], "available": available(m[2])} for k, m in MODELS.items()]
    clips = [{"i": i, "gender": c["gender"], "short": c["reference"][:45]} for i, c in enumerate(CLIPS)]
    return render_template("compare.html", models=models, clips=clips, device=DEVICE,
                           have_test_audio=TEST_AUDIO.exists())


@app.route("/api/clip/<int:i>")
def clip(i):
    if not 0 <= i < len(CLIPS):
        abort(404)
    c = CLIPS[i]
    saved = [{"key": k, "label": MODELS[k][0], "hypothesis": SAVED[k][c["name"]]["hypothesis"],
              "cer": cer(c["reference"], SAVED[k][c["name"]]["hypothesis"])}
             for k in MODELS if k in SAVED and c["name"] in SAVED[k]]
    return jsonify({**c, "i": i, "saved": saved})


@app.route("/audio/<path:name>")
def audio_file(name):
    return send_from_directory(TEST_AUDIO, name)


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    key = request.form.get("model", "")
    if key not in MODELS:
        return jsonify({"error": "unknown model"}), 400
    if not available(MODELS[key][2]):
        return jsonify({"error": f"{MODELS[key][0]}: weights not downloaded "
                                 f"(model.safetensors missing in {Path(MODELS[key][2]).relative_to(ROOT)})"}), 400
    reference = None
    try:
        if request.form.get("clip"):
            c = CLIPS[int(request.form["clip"])]
            audio = load_wav(TEST_AUDIO / c["name"])
            reference = c["reference"]
        elif "file" in request.files:
            upload = request.files["file"]
            audio = decode_upload(upload.read(), upload.filename or "")
        else:
            return jsonify({"error": "no audio"}), 400
    except (ValueError, IndexError, FileNotFoundError, sf.LibsndfileError) as e:
        return jsonify({"error": str(e)}), 400
    note = ""
    if len(audio) > MAX_AUDIO_S * SR:
        audio = audio[:int(MAX_AUDIO_S * SR)]
        note = "Cut to the first 30 s (Whisper's limit)."
    if len(audio) < 0.2 * SR:
        return jsonify({"error": "audio is too short"}), 400
    with LOADED.lock:
        try:
            asr, load_s = LOADED.get(key)
            start = time.time()
            text = asr(audio)
            run_s = time.time() - start
        except Exception as e:  # keep the demo alive
            return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    print(f"{key}: {len(audio) / SR:.1f}s audio, load {load_s:.1f}s, run {run_s:.1f}s: {text}", flush=True)
    return jsonify({"model": key, "label": MODELS[key][0], "text": text, "audio_s": round(len(audio) / SR, 1),
                    "load_s": round(load_s, 1), "run_s": round(run_s, 1), "note": note,
                    "cer": cer(reference, text) if reference is not None else None})


if __name__ == "__main__":
    for k, m in MODELS.items():
        print(f"  {'ok     ' if available(m[2]) else 'MISSING'} {m[0]}")
    if not TEST_AUDIO.exists():
        print(f"  test audio not found in {TEST_AUDIO}: test clips will show saved results only")
    print(f"device: {DEVICE} | open http://localhost:{PORT}")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
