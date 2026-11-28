# Khmer Speech-to-Text with a Fine-Tuned Whisper Model

ITM 454 Natural Language Processing, Final Project (Section 001), American University of Phnom Penh, Fall 2026.
Team: Chansonaza PAN, Chhumsomary LOEUNG, Vireakpanha CHAMROEUN. Professor: Monyrath BUNTOUN.

**Task.** Automatic speech recognition (ASR) for Khmer, a low-resource language: audio in, Khmer text out.
We fine-tune OpenAI's Whisper-small on public Khmer speech data, compare it with the zero-shot model and a
community fine-tune, and explore *why* the models behave as they do using methods from class (tokenization,
normalization, n-gram language models, text classification, cross-lingual transfer). A small web app shows
live Khmer captions with a rolling summary.

## Results (FLEURS Khmer test set, 718 clips, character error rate, lower is better)

<!-- RESULTS -->

## Repository layout

```
├── src/
│   ├── download_data.py        downloads FLEURS transcripts + SLR42 into data/raw/
│   ├── normalize.py            Khmer text cleaning (training labels) and scoring normalization (CER)
│   ├── inspect_text.py         character-level inspection of transcripts
│   └── dataset_stats.py        dataset table + Figure 1 (results/dataset_stats.*, fig_data_distribution.png)
├── notebooks/
│   ├── train_whisper/          Whisper fine-tuning + evaluation, runs on a Kaggle GPU (see below)
│   ├── prep_cultural/          Kaggle CPU pipeline for the Khmer ASR Cultural Dataset (built, not run)
│   └── analysis/               Jupyter notebooks, run locally:
│       ├── 01_tokenization_and_metrics.ipynb
│       ├── 02_ngram_language_model.ipynb
│       ├── 03_downstream_topic_classification.ipynb
│       └── 04_error_analysis.ipynb
├── app/                        live captioning + summarization web app (Flask + Socket.IO)
├── results/                    predictions, CER tables, training logs, figures
└── requirements.txt
```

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

**2. Training and evaluation (Kaggle, 2× T4 GPU).** `notebooks/train_whisper/train_whisper.py` downloads
FLEURS and SLR42 itself, evaluates the two baselines, fine-tunes Whisper-small and evaluates it. It needs a Kaggle
account and the Kaggle CLI (`kaggle auth login`); set your username in `kernel-metadata.json`, then:

```bash
cd notebooks/train_whisper
./push.sh                          # run 1: labels keep punctuation (~2 h)
./push.sh --variant=punct_strip    # ablation: punctuation removed from training labels (~2 h)
./push.sh --smoke                  # 15-minute test run
kaggle kernels output <user>/khmer-whisper-run1 -p ../../results/run1
```

Outputs: `results/*/results/cer_summary.csv` (CER overall and by gender), `pred_*.csv` (every test clip's
reference, hypothesis and CER) and `log_history.json` (training loss and dev CER). The fine-tuned model weights
(~1 GB) are not stored in this repository.

**3. Analysis notebooks.** Open `notebooks/analysis/` with the `khmer-stt` kernel and run each notebook top to
bottom. They only need the transcripts from step 0 and the prediction files in `results/` (already included), so
no GPU is required. Notebook 03 fine-tunes XLM-R twice (about 10–15 minutes on an M1).

**4. Live captioning app.**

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
| SIB-200, Khmer + English | topic labels (notebook 03) | CC BY-SA 4.0 |

## Use of generative AI

We used Claude Code (Anthropic) throughout this project. See the "Use of Generative AI" slide in our
presentation for what it did and how we checked it.
