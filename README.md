# Khmer Speech-to-Text: Whisper vs. Wav2Vec2-XLSR-53

ITM 454 Natural Language Processing, Final Project (Section 001), American University of Phnom Penh, Fall 2026.
Team: Chansonaza PAN, Chhumsomary LOEUNG, Vireakpanha CHAMROEUN. Professor: Monyrath BUNTOUN.

**Task.** Automatic speech recognition (ASR) for Khmer, a low-resource language: audio in, Khmer text out.
We fine-tune two different speech models on the same public Khmer data and compare them:

- **Whisper-small** (OpenAI): encoder-decoder that writes subword tokens one at a time; its decoder acts as a
  built-in language model.
- **Wav2Vec2-XLSR-53** (Meta): encoder only, trained with CTC to pick one character per 20 ms of audio,
  independently; no built-in language model.

Both are scored with character error rate (CER) on the same 718 FLEURS test clips. We then use methods from
class (tokenization, text normalization, n-gram language models, class imbalance) to explain *why* they differ.

## Results (FLEURS Khmer test set, 718 clips, CER, lower is better)

<!-- RESULTS -->

## Where to find the evidence

**[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)** lists every run and change in order (what, why, result, proof
file), including failed attempts and the problems we hit.

<!-- PROOF MAP -->

## Repository layout

```
├── src/                         shared Python modules
│   ├── normalize.py             Khmer text cleaning (training labels) and scoring normalization (CER)
│   ├── data.py                  loads FLEURS + SLR42 the same way for BOTH models; leakage check
│   ├── download_data.py         downloads FLEURS transcripts + SLR42 into data/raw/ (for the notebooks)
│   ├── dataset_stats.py         dataset table + Figure 1 (results/dataset_stats.*, results/figures/)
│   ├── xlsr_lm_decode.py        decodes XLSR-53 with a character n-gram LM (CPU, no retraining)
│   └── inspect_text.py          character-level inspection of transcripts (results/data_inspection.md)
├── training/                    GPU training jobs, run on Kaggle (2x T4)
│   ├── kaggle_job.py            push / status / fetch a training job (Windows, macOS, Linux)
│   ├── whisper/train_whisper.py Whisper-small: run 1, punct_strip, long
│   ├── whisper/pilot_whisper.py three short Whisper runs that check run 1's settings
│   └── xlsr/train_xlsr.py       Wav2Vec2-XLSR-53
├── notebooks/                   analysis, saved with outputs (readable on GitHub without running)
│   ├── 01_tokenization_and_metrics.ipynb   why CER, tokenizer cost, effect of normalization
│   ├── 02_ngram_language_model.ipynb       character n-gram LM, perplexity of the models' output
│   └── 03_model_comparison.ipynb           Whisper vs. XLSR: examples, errors, gender, length, pre-processing
├── app/                         live captioning + summarization web app (Flask + Socket.IO)
├── results/
│   ├── whisper/                 Whisper run 1 (+ zero-shot and seanghay baselines): CER, predictions, logs
│   ├── whisper_punct_strip/     Whisper trained without punctuation (pre-processing ablation)
│   ├── whisper_long/            Whisper run 1 trained longer (up to 3000 steps)
│   ├── whisper_pilots/          500-step pilot runs (dev CER only): control, learning rate, frozen encoder
│   ├── xlsr/                    XLSR-53: CER, predictions, logs
│   ├── xlsr_lm/                 XLSR-53 decoded with the n-gram LM: settings tried on dev, CER, predictions
│   └── figures/
└── requirements.txt
```

Each `results/<model>/` folder holds the files written by the Kaggle run: `cer_summary.csv` (CER overall and
by gender), `pred_*.csv` (every test clip's reference, model output and CER), `log_history.json` (training
loss and dev CER per evaluation) and `kaggle.log` (the full Kaggle log). `model/` has the configuration and
tokenizer only; the weights (~1 GB each) are in the Kaggle notebooks' output, not in this repository.

**Why .py and .ipynb.** Code that other code imports, or that runs for hours without anyone watching
(training on Kaggle, the web app), is in `.py` files. Everything whose point is the output (tables, figures,
examples, conclusions) is a notebook saved with its outputs.

## Setup

Python 3.11 (we used a conda environment on an Apple M1 Mac):

```bash
conda create -n khmer-stt python=3.11 -y
conda activate khmer-stt
pip install -r requirements.txt
python -m ipykernel install --user --name khmer-stt   # kernel for the notebooks
python src/download_data.py                            # FLEURS transcripts (~1 MB) + SLR42 (866 MB)
```

## How to reproduce

**1. Dataset statistics.** `python src/dataset_stats.py` writes `results/dataset_stats.csv` and Figure 1.

**2. Training and evaluation (Kaggle, 2x T4 GPU).** Each training script downloads FLEURS and SLR42 itself,
fine-tunes its model, picks the best checkpoint on FLEURS dev and scores it on FLEURS test. You need a Kaggle
account with phone verification (for GPU access) and the Kaggle CLI (`pip install kaggle`, then
`kaggle auth login`). The jobs are pushed to the logged-in account:

```bash
python training/kaggle_job.py push whisper                         # run 1 (+ zero-shot and seanghay baselines), ~2 h
python training/kaggle_job.py push whisper --variant punct_strip   # no punctuation in the training labels, ~2 h
python training/kaggle_job.py push whisper --variant long --steps 3000 --finish-by 17:00
                                                                   # run 1 trained longer, ends training by 17:00
python training/kaggle_job.py push whisper_pilots                  # 3 x 500-step runs, dev CER only, ~3 h
python training/kaggle_job.py push xlsr --smoke                    # 20-minute test on a small subset
python training/kaggle_job.py push xlsr                            # XLSR-53, ~6.5 h
python training/kaggle_job.py status xlsr                          # QUEUED / RUNNING / COMPLETE / ERROR
python training/kaggle_job.py fetch xlsr                           # outputs -> results/xlsr/ (without weights)
```

`kaggle_job.py` bundles `src/normalize.py` and `src/data.py` into the training script (a Kaggle script
kernel is a single file), writes the kernel settings and uploads it. It works on Windows, macOS and Linux;
the computer that runs it only needs Python and the Kaggle CLI, because the training happens on Kaggle.

**Where our runs ran.** All training ran on Kaggle's GPUs (2x NVIDIA T4). No model was trained on a laptop:
our laptops (an Apple M1 Mac with 8 GB RAM, and a Windows laptop with a 4 GB RTX 3050) do not have enough
memory to fine-tune these models. Whisper run 1, punct_strip, the pilots and XLSR-53 were pushed from the Mac
(Vireakpanha's Kaggle account); Whisper long was pushed from the Windows laptop (a teammate's Kaggle
account), so that it could use a separate GPU quota. Everything else (data statistics, notebooks, the app)
ran on the Mac.

**3. XLSR-53 + n-gram language model.** `python src/xlsr_lm_decode.py` (CPU, about 3 minutes) re-decodes
XLSR-53's saved character probabilities (`results/xlsr/logprobs_*.npz`, 200 MB, not in git: download them
with `python training/kaggle_job.py fetch xlsr`) with a character n-gram LM trained on the training
transcripts, tunes it on dev and writes `results/xlsr_lm/`.

**4. Analysis notebooks.** Open `notebooks/` with the `khmer-stt` kernel and run each notebook top to bottom.
They only need the transcripts from the setup step and the files in `results/` (already included), so no GPU
is required.

**5. Live captioning app.**

```bash
python app/server.py           # uses seanghay/whisper-small-khmer-v2 from Hugging Face
# open http://localhost:5050, click "Start mic"
```

Set `ASR_MODEL=<path to a fine-tuned model folder>` to use another Whisper checkpoint. The summary uses
`songhieng/khmer-mt5-summarization`.

## Data

| Dataset | Use | License |
|---|---|---|
| Google FLEURS, Khmer (`km_kh`) | train / dev / test | CC BY 4.0 |
| OpenSLR SLR42, Khmer | train | CC BY-SA 4.0 |
| SIB-200, Khmer + English | tokenizer comparison (notebook 01) | CC BY-SA 4.0 |

## Use of generative AI

We used Claude Code (Anthropic) throughout this project. See the "Use of Generative AI" slide in our
presentation for what it did and how we checked it.
