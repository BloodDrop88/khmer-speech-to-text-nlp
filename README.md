# Khmer Speech-to-Text: Whisper vs. Wav2Vec2-XLSR-53

ITM 454 Natural Language Processing, Final Project (Section 001), American University of Phnom Penh, Fall 2026.
Team: Chansonaza PAN, Chhumsomary LOEUNG, Vireakpanha CHAMROEUN. Professor: Monyrath BUNTOUN.

**In short.** Automatic speech recognition (ASR) for Khmer, a low-resource language: a recording goes in,
Khmer text comes out. We fine-tuned two speech models that work in very different ways on the same 10 hours
of public Khmer speech, scored them on the same 718 FLEURS test recordings with character error rate (CER),
used methods from class to explain the difference, and improved the better model with a character n-gram
language model. **Best result: 15.0% CER** (XLSR-53 + 5-gram language model), against 26.3% for our best
Whisper.

Every run, change and mistake is in **[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)**. All training ran on
**Kaggle** (see [How we trained: Kaggle](#how-we-trained-kaggle)).

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Why XLSR-53 wins](#why-xlsr-53-wins) ·
[What else we learned](#what-else-we-learned) · [Step by step](#what-we-did-step-by-step) ·
[Kaggle](#how-we-trained-kaggle) · [Evidence](#where-to-find-the-evidence) · [Layout](#repository-layout) ·
[Setup](#setup) · [Reproduce](#how-to-reproduce) · [Data](#data)

## How it works

![Pipeline: shared data on the left, the two models in the middle, shared evaluation on the right](results/figures/fig_pipeline.png)

Both models get exactly the same data and are scored in exactly the same way. Only the model in the middle
changes.

1. **Shared data.** Two public datasets, FLEURS and OpenSLR SLR42, give about 10 hours of Khmer speech for
   training. SLR42's 48 kHz audio is resampled to 16 kHz like FLEURS, all text is cleaned with the same
   rules, clips over 30 seconds or 448 tokens are dropped, and a leakage check confirms that no dev or test
   sentence is in the training data.
2. **Two models.** Both were already pre-trained, by OpenAI and by Meta. We fine-tuned all their layers on our
   Khmer clips.
   - **Whisper-small** turns the audio into a spectrogram, a picture of which frequencies are loud over time.
     Its encoder listens. Its decoder writes the text one word piece at a time and reads what it has already
     written, so it works like a built-in language model.
   - **XLSR-53** reads the raw audio. It was pre-trained only to understand speech, in 53 languages, so it
     cannot write. We add one new layer, **CTC**, that picks one character (or a blank) every 20 ms, each on its
     own; repeated characters are merged and blanks dropped (bottom of the figure). XLSR-53 has no language
     model.
3. **Shared evaluation.** Every model's output and every correct text go through the same normalization
   (`normalize_for_cer` in `src/normalize.py`: Unicode NFC, no spaces, no punctuation, one digit style,
   lowercase Latin letters). Then:

   **CER = (substituted + deleted + inserted characters) ÷ characters in the correct text.**

   CER can go above 100% when a model writes much more than was said. Checkpoints and settings are chosen on
   **dev**, FLEURS's name for its validation set; the **test** set was scored once.

**Why characters, not words?** Written Khmer has no spaces between words (spaces mark phrases), so word error
rate depends on how the text is split into words. Notebook 01 shows the details.

## Results

![Bar chart of test CER by model: XLSR-53 + 5-gram LM 15.0%, XLSR-53 17.3%, seanghay 25.7%, Whisper long 26.3%, Whisper run 1 28.4%, Whisper with no punctuation 28.6%](results/figures/fig_test_cer.png)

FLEURS Khmer test set, 718 recordings, CER (lower is better):

| Model | Training | Test CER | Male | Female |
|---|---|---|---|---|
| Whisper-small, no fine-tuning | none | 125.5% | 123.7% | 129.8% |
| seanghay/whisper-small-khmer-v2 (public Khmer fine-tune) | not ours, more Khmer data | 25.7% | 27.5% | 21.1% |
| Whisper-small run 1 (ours) | 1,000 steps, 1.8 h | 28.4% | 30.8% | 22.6% |
| Whisper-small, no punctuation in labels (ours) | 1,000 steps, 1.8 h | 28.6% | 31.0% | 22.8% |
| Whisper-small long (ours) | 2,000 steps, 3.9 h | 26.3% | 28.9% | 20.0% |
| Wav2Vec2-XLSR-53 (ours) | 2,852 steps, 6.0 h | 17.3% | 19.6% | 11.7% |
| **XLSR-53 + character 5-gram LM (ours)** | same model, re-decoded on CPU | **15.0%** | 17.1% | 9.9% |

Male / female: 511 / 207 test recordings. Every row uses the same recordings, the same correct texts and the
same scoring; notebook 03 checks this in its first cell. The chart and the table come from notebook 03,
section 2.

**How to read it:**

- **Fine-tuning is essential.** Whisper-small without fine-tuning scores 125.5%: on 497 of the 718 clips it
  makes more errors than the correct text has characters.
- **XLSR-53 beats every Whisper.** 17.3% against 26.3% for our best Whisper is 34% fewer character errors
  ((26.3 − 17.3) ÷ 26.3), and XLSR-53 is better on 89% of the test clips. It also beats seanghay's public
  model (25.7%), which was trained on more Khmer data than ours.
- **The language model adds the rest.** The same XLSR-53 model, decoded again with a character 5-gram
  language model, reaches 15.0%: 43% fewer errors than our best Whisper.
- **Every model is better on female speakers,** although most training clips are male
  ([Male vs. female speakers](#male-vs-female-speakers)).

## Why XLSR-53 wins

### Two real test clips

From notebook 03, section 3: Whisper run 1 against XLSR-53, with the CER of that clip.

**A typical clip** (the one with the median gap between the two models), about the boots riders wore:

| | Text | CER |
|---|---|---|
| Correct text | ដំបូង អ្នកជិះភាគច្រើនពាក់ស្បែកជើងកវែងមានកែងនិងរលោង រាងតូច និងមានទ្រនាប់។ | |
| Whisper run 1 | តំបូរដាក់ជីភាគច្រើនពេលស្បជើគាវេ មានកៃនង្រឡូវ រាងតូចនឹងមានត្រូនាប់។ | 40% |
| XLSR-53 | ដំបូងអ្នកជិះភាគ្ច្រើនរស្បាច់ជើងអរវេងមានកែងនិរឡូងព្រៀងតូច និងមានត្រូតនាប់។ | 29% |

Whisper garbles whole words (អ្នកជិះ "riders" becomes ដាក់ជី, ស្បែកជើងកវែង becomes ស្បជើគាវេ). XLSR keeps more
of the words right (ដំបូង, អ្នកជិះ, មានកែង) but misspells others, for example ភាគ្ច្រើន with an extra
subscript sign.

**A clip with numbers**, about the Wi-Fi standards 802.11a, 802.11b and 802.11g:

| | Text | CER |
|---|---|---|
| Correct text | នេះនឹងអាចឱ្យវាបកចូលគ្នាបានជាមួយនឹង 802.11a, 802.11b និង 802.11g ល្គឹកណាបាតស្ថានីយ៍មានវិទ្យុភ្លោះ។ | |
| Whisper run 1 | នេះនឹងអាចអូវវាបកចូលគ្នាបានចំមួយនឹង ៩្តិន៍ ៩០ ៩០ ៩០ ៩០ ៩០ … ("៩០" 59 times, until the output-length limit) | 145% |
| XLSR-53 | នេះនឹងអាច ឱ្យវាបកចូលគ្នាបានជាមួយនិងប្82.16 582.163 នង82.11ជ គឹតណាបាតស្ថាននី៍ មានវិទ្យុភ្លស់។ | 22% |

Neither model can write the version numbers. Whisper, which reads its own output, gets stuck repeating "៩០"
(90) and never finishes the sentence. XLSR writes at most one character per 20 ms of audio, so it cannot run
on: it gets the numbers wrong, then recovers for the rest of the sentence.

### Each model fails the way its design predicts

Notebook 03, section 4 counts the error types:

- **XLSR-53 hears the sounds better.** It substitutes 9.8% of the correct characters, against 14.7% to 16.0%
  for our Whisper models.
- **Whisper adds text.** It inserts 5.5% to 6.1% extra characters (XLSR-53: 2.8%), and run 1 and Whisper long
  each go over 100% CER on 3 clips; XLSR-53 never does.

But XLSR-53 writes Khmer that cannot exist. We checked three rules of written Khmer that the correct texts
(almost) never break. Count per 1,000 output characters:

| Rule | Correct text | seanghay | Whisper run 1 | Whisper long | XLSR-53 | XLSR-53 + LM |
|---|---|---|---|---|---|---|
| ្ (coeng, stacks the next consonant) not followed by a consonant | 0.00 | 0.16 | 0.09 | 0.08 | **0.73** | 0.28 |
| A vowel sign with no consonant before it | 0.00 | 0.14 | 0.07 | 0.08 | **1.47** | 0.84 |
| A Latin letter inside a Khmer word (e.g. Lូណា for "Luna") | 0.22 | 0.03 | 0.02 | 0.02 | **3.12** | 2.14 |

Whisper's decoder reads what it already wrote, so it almost never breaks these rules. XLSR-53 picks each
character on its own, so nothing stops it from writing a vowel sign with no consonant in front. That is
exactly the gap a language model fills: with the 5-gram LM these errors drop by 31% to 62%.

**Why Whisper is weaker on Khmer** (likely reasons, not tested one by one): Whisper's pre-training had only
about 1.3 hours of Khmer speech (Whisper paper, Fig. 11). Its tokenizer is also costly for Khmer: about 2.2
tokens per Khmer character, 10.7× as many tokens as English for the same sentences (notebook 01), so long
sentences pass its 448-token limit. XLSR-53 writes characters directly, one of 184 symbols.

## What else we learned

### Training Whisper longer helps only a little

![Dev CER during training, by step and by passes over the training data](results/figures/fig_training_curves.png)

Each dot is the dev CER of a saved checkpoint: on the left by training step, on the right by passes over the
training data (epochs).

- **Whisper long flattened out.** Its dev CER was 26.8%, 25.3% and 25.3% at steps 1,000, 1,500 and 2,000.
  Twice the training gained 2.1 points on test (28.4% → 26.3%).
- **XLSR-53 starts slowly, then keeps improving.** Its dev CER is 100% at step 500, and it was still improving
  (17.9% → 17.3%) when its 6-hour budget stopped it at step 2,852.
- **The training time was not equal.** XLSR-53 trained for 6.0 hours and passed over the data 20.4 times;
  Whisper long trained for 3.9 hours and 7.1 times. But Whisper had already stopped improving.
- **Whisper's learning rate was too low.** In 500-step pilot runs (dev only), learning rate 1e-5 reached
  40.0%, 3e-5 reached 25.3% (what 1e-5 needed 1,500 steps for), and freezing the encoder gave 64.8%. These are
  single short runs: they show a direction, not a final number.

### A language model fixes XLSR-53's main weakness

![Dev CER grid for a 4-gram language model over alpha and beta](results/figures/fig_lm_grid.png)

XLSR-53 has no language model, so we added one after training, without retraining
(`src/xlsr_lm_decode.py`, on the Mac's CPU). It is a character n-gram model, the one from notebook 02,
trained only on our training transcripts. Beam search keeps several candidate texts and scores each one:

```
score = log P_XLSR + alpha × log P_LM + beta × length
```

- **alpha** is how much to trust the language model. **beta** is a bonus per character: every extra
  character lowers the LM's score, so without it the search would prefer short texts.
- The figure shows dev CER for a 4-gram LM with beam 16. Its top row (alpha = 0) is beam search with no LM,
  which does not help: dev CER 17.25% against 17.29% with plain greedy decoding.
- On dev, the best setting was a 5-gram LM, alpha 0.6, beta 1.5, beam 32 (dev CER 15.05%). The test set was
  then scored once: 17.3% → 15.0%. The LM makes 75% of the clips better and 15% worse.

### Everyone must be scored the same way

![CER as each normalization step is added, for seanghay and our run 1](results/figures/fig_normalization_ablation.png)

The figure starts from the raw text and adds one normalization step at a time (notebook 01):

- **The ranking flips.** On the raw text, our run 1 (33.9%) looks better than seanghay (40.2%). After the full
  normalization, seanghay is better (25.7% against 28.4%).
- **Spaces cause the flip.** Khmer spaces mark phrases, not words, and seanghay's model writes 22.9 spaces per
  transcript, against 3.7 in the correct texts.
- So every model is scored with the same `normalize_for_cer`, and notebook 03 checks it in its first cell.
- Pre-processing the *training* labels matters much less: removing their punctuation changed test CER from
  28.4% to 28.6%.

### Male vs. female speakers

![Per-sentence CER of male vs. female speakers, for Whisper run 1 and XLSR-53](results/figures/fig_gender_paired.png)

86% of the training clips are male (SLR42 is all male). In FLEURS, different speakers read different
sentences, so we compare only the 141 test sentences read by at least one man and one woman. Each dot is one
sentence; below the dotted line, the women's recordings got the lower CER.

- Women did better on 81% (Whisper run 1) and 82% (XLSR-53) of these sentences, so the imbalance did not
  hurt them.
- FLEURS has no speaker IDs, so this may come from a few very clear speakers rather than from gender itself.

### Where both models fail

- **Digits and English names** are the weakest characters for every model (notebook 03, section 7), as in the
  Wi-Fi clip above.
- **Sentence length** matters little below 160 characters (notebook 03, section 6).

## What we did, step by step

The experiment numbers (E1 to E14) point to [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

1. **Prepared the data** (E1, E2): two public datasets, FLEURS and SLR42; SLR42's 48 kHz audio resampled to
   16 kHz like FLEURS; one set of text-cleaning rules for both; a leakage check so no dev or test sentence is in the training data.
2. **Trained Whisper-small and compared it with two baselines** (E3 to E5): run 1, 28.4%.
3. **Analysed the results with methods from class** (E6, E7): tokenization, CER vs. WER, text normalization,
   n-gram perplexity, and a pre-processing test (punctuation in the labels).
4. **Trained a second, different model** (E8 to E11): XLSR-53, 17.3%, on exactly the same recordings.
5. **Checked whether Whisper had been held back** (E12, E13): trained it twice as long (26.3%), and tested
   two settings with short pilot runs (learning rate, frozen encoder).
6. **Improved the better model with a class concept** (E14): XLSR-53 + character n-gram LM, 15.0%.

## How we trained: Kaggle

Our laptops (an Apple M1 Mac with 8 GB RAM, and a Windows laptop with a 4 GB RTX 3050) do not have enough
memory to fine-tune these models, so **all training ran on Kaggle Notebooks**, which give free access to two
NVIDIA T4 GPUs (about 30 GPU hours a week per account). Everything else (data statistics, the analysis
notebooks, the language-model decoding, the app) ran on the Mac, without a GPU.

**How it works.** We never edited code on Kaggle. `training/kaggle_job.py` takes a training script from this
repository, adds `src/normalize.py` and `src/data.py` into it (a Kaggle script must be one file), uploads it
to the logged-in Kaggle account and starts it. When the run is complete, it downloads the outputs (scores,
predictions, logs) into `results/`. So the code that ran on Kaggle is the code in this repository.

**Our runs.** The Kaggle notebooks are public: each shows the code that ran, its full log and its outputs. For
Whisper run 1, Whisper long and XLSR-53 the outputs include the trained weights (`model/model.safetensors`).
The full log of every run is also copied into `results/<run>/kaggle.log`.

| Run | Kaggle notebook | Account | GPU time | Results in |
|---|---|---|---|---|
| Whisper run 1 (+ the two baselines) | [khmer-whisper-run1](https://www.kaggle.com/code/vireakpanhachamroeun/khmer-whisper-run1) | Vireakpanha | about 2 h | `results/whisper/` |
| Whisper, no punctuation | [khmer-whisper-punct-strip](https://www.kaggle.com/code/vireakpanhachamroeun/khmer-whisper-punct-strip) | Vireakpanha | about 2 h | `results/whisper_punct_strip/` |
| XLSR-53 | [khmer-xlsr53](https://www.kaggle.com/code/vireakpanhachamroeun/khmer-xlsr53) | Vireakpanha | about 7 h | `results/xlsr/` |
| Whisper pilots | [khmer-whisper-pilots](https://www.kaggle.com/code/vireakpanhachamroeun/khmer-whisper-pilots) | Vireakpanha | about 3 h | `results/whisper_pilots/` |
| Whisper long | [khmer-whisper-long](https://www.kaggle.com/code/chansonazapan/khmer-whisper-long) | Chansonaza | about 4 h | `results/whisper_long/` |

Whisper long ran on a second account so it could use a separate GPU quota while the pilots ran on the
first. It was pushed from the Windows laptop with the same `kaggle_job.py` command (the script works on
Windows, macOS and Linux).

## Where to find the evidence

| Claim | Proof |
|---|---|
| Test CER of every model | `results/*/cer_summary.csv`; recomputed from `results/*/pred_*.csv` in notebook 03, section 2 (also `results/figures/fig_test_cer.png`) |
| Same recordings, correct texts and scoring for every model | notebook 03, first cell (stops with an error if not) |
| No dev or test sentence in the training data | the `leakage check` lines in every `results/*/kaggle.log` |
| Training curves, steps and hours | `results/*/log_history.json`; `results/figures/fig_training_curves.png` |
| Pilot runs | `results/whisper_pilots/pilots.csv`, `log_history_*.json`, `kaggle.log` |
| LM decoding: settings tried on dev, chosen settings, test CER | `results/xlsr_lm/dev_grid.csv`, `settings.json`, `cer_summary.csv`; `results/figures/fig_lm_grid.png` |
| Example clips, error types, impossible Khmer, gender, length, character classes, punctuation | notebook 03, sections 3 to 8 |
| Why CER and not WER; tokenizer cost; normalization | notebook 01 |
| n-gram perplexity of the models' output | notebook 02 |
| The full log of each training run | `results/*/kaggle.log`, and each Kaggle notebook (links in [How we trained: Kaggle](#how-we-trained-kaggle)) |

## Repository layout

```
├── EXPERIMENT_LOG.md            every run and change, in order, with results and proof
├── requirements.txt
├── src/                         shared Python code
│   ├── normalize.py             Khmer text cleaning (training labels) and scoring normalization (CER)
│   ├── data.py                  loads FLEURS + SLR42 the same way for BOTH models; leakage check
│   ├── download_data.py         downloads FLEURS transcripts + SLR42 into data/raw/ (for the notebooks)
│   ├── dataset_stats.py         dataset table + Figure 1 (results/dataset_stats.*, results/figures/)
│   ├── inspect_text.py          character-level inspection of the transcripts (results/data_inspection.md)
│   └── xlsr_lm_decode.py        decodes XLSR-53 with a character n-gram LM (CPU, no retraining)
├── training/                    training jobs, run on Kaggle
│   ├── kaggle_job.py            push / status / fetch a training job
│   ├── whisper/train_whisper.py Whisper-small: run 1, no punctuation, long
│   ├── whisper/pilot_whisper.py three short Whisper runs that check run 1's settings
│   └── xlsr/train_xlsr.py       Wav2Vec2-XLSR-53
├── notebooks/                   analysis, saved with outputs (readable on GitHub without running)
│   ├── 01_tokenization_and_metrics.ipynb   why CER, tokenizer cost, effect of normalization
│   ├── 02_ngram_language_model.ipynb       character n-gram LM, perplexity of the models' output
│   └── 03_model_comparison.ipynb           all models compared: examples, errors, gender, length, pilots
├── results/                     everything the runs wrote (scores, predictions, logs) + figures
│   ├── whisper/                 Whisper run 1 + the two baselines
│   ├── whisper_punct_strip/     Whisper trained without punctuation (pre-processing test)
│   ├── whisper_long/            Whisper run 1's recipe trained longer (2,000 steps)
│   ├── whisper_pilots/          500-step pilot runs (dev CER only)
│   ├── xlsr/                    XLSR-53
│   ├── xlsr_lm/                 XLSR-53 decoded with the n-gram LM
│   └── figures/                 the figures in this README and the notebooks
└── app/                         demo web apps (Flask), extra: compare.py (pick a model, transcribe a clip),
                                 server.py (live captioning + summarization)
```

Each `results/<run>/` folder holds the files written by the Kaggle run: `cer_summary.csv` (CER overall and by
gender), `pred_*.csv` (every test recording's correct text, model output and CER), `log_history.json`
(training loss and dev CER) and `kaggle.log` (the full Kaggle log). `model/` has the configuration and
tokenizer only; the weights (about 1 GB each) are in the Kaggle notebooks' outputs
(links in [How we trained: Kaggle](#how-we-trained-kaggle)).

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

**2. Training and evaluation (Kaggle).** Each training script downloads FLEURS and SLR42 itself, fine-tunes
its model, keeps the best checkpoint on FLEURS dev and scores it on FLEURS test. You need a Kaggle account
with phone verification (for GPU access) and the Kaggle command-line tool (`pip install kaggle`, then
`kaggle auth login`). Jobs are pushed to the logged-in account:

```bash
python training/kaggle_job.py push whisper                         # run 1 (+ the two baselines), ~2 h
python training/kaggle_job.py push whisper --variant punct_strip   # no punctuation in the training labels, ~2 h
python training/kaggle_job.py push whisper --variant long --steps 3000 --finish-by 18:00
                                                                   # run 1 trained longer, ends training by 18:00
python training/kaggle_job.py push whisper_pilots                  # 3 x 500-step runs, dev CER only, ~3 h
python training/kaggle_job.py push xlsr --smoke                    # 20-minute test on a small subset
python training/kaggle_job.py push xlsr                            # XLSR-53, ~7 h
python training/kaggle_job.py status xlsr                          # QUEUED / RUNNING / COMPLETE / ERROR
python training/kaggle_job.py fetch xlsr                           # outputs -> results/xlsr/ (without weights)
```

**3. XLSR-53 + n-gram language model.** `python src/xlsr_lm_decode.py` (CPU, about 3 minutes) re-decodes
XLSR-53's saved character probabilities (`results/xlsr/logprobs_*.npz`, 200 MB, not in git: download them
with `python training/kaggle_job.py fetch xlsr`) with a character n-gram LM trained on the training
transcripts, tunes it on dev and writes `results/xlsr_lm/`.

**4. Analysis notebooks.** Open `notebooks/` with the `khmer-stt` kernel and run each notebook from top to
bottom (the first code cell installs its packages). They only need the transcripts from the setup step and
the files in `results/` (already included), so no GPU is needed. They also redraw most of the figures in
`results/figures/`.

**5. Demo apps (extra, not part of the evaluation).**

*Compare models.* Pick a model, give it one clip, and see its Khmer text, its CER and how long it took:

```bash
python app/compare.py          # open http://localhost:5051
```

- **Models:** zero-shot Whisper, seanghay, Whisper run 1, Whisper long, XLSR-53, and XLSR-53 + LM.
- **Audio:** one of the 718 FLEURS test clips, an uploaded file, or a recording from the microphone.
  - For a test clip, the page also shows the correct text and what every model wrote for that clip in our evaluation.
- **Same settings as our evaluation:** each model decodes and scores the clip exactly as in our evaluation, so a test clip gets the same CER as in `pred_*.csv`.
- **Memory:** only one model is loaded at a time.
- **What it needs:**
  - Our three trained models need their weights (`model.safetensors`, about 1 GB each). Download it from the Kaggle notebook's `model/` output (links in [How we trained: Kaggle](#how-we-trained-kaggle)) and put it in `results/<run>/model/`.
  - The test clips need the FLEURS test audio in `data/raw/fleurs_km/audio/test/`.

*Live captioning.* Microphone → Khmer captions → a rolling summary:

```bash
python app/server.py           # uses seanghay/whisper-small-khmer-v2 from Hugging Face
# open http://localhost:5050, click "Start mic"
```

Set `ASR_MODEL=<path to a fine-tuned model folder>` to use another Whisper checkpoint. The summary uses
`songhieng/khmer-mt5-summarization`.

## Data

FLEURS clips are long sentences (on average 26 words, 15 seconds); SLR42 clips are short (9 words, 5
seconds). Details in `results/dataset_stats.md` and `results/figures/fig_data_distribution.png`.

| Dataset | Use | License |
|---|---|---|
| Google FLEURS, Khmer (`km_kh`) | train / dev / test | CC BY 4.0 |
| OpenSLR SLR42, Khmer | train | CC BY-SA 4.0 |
| SIB-200, Khmer + English | tokenizer comparison (notebook 01) | CC BY-SA 4.0 |
