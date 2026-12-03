# Experiment log

Everything we tried, in the order we did it, including what did not work. Section 1 is the short version
(one line per experiment). Section 3 has the details: for each experiment, the question, what we did, the
result, what we decided, and the file that proves it. Times are Phnom Penh time (UTC+7). Words like CER,
dev set or epoch are explained at the end (section 6).

## 1. Timeline: what we tried, in order

| # | Date | What we tried | Why | Result | Kept? |
|---|---|---|---|---|---|
| E1 | Oct 21–28 | Looked at the audio and every kind of character in the transcripts | to prepare all data the same way | SLR42 audio is 48 kHz (FLEURS 16 kHz); the two datasets write spaces, digits and names differently | yes: resampling to 16 kHz and our cleaning rules |
| E2 | Oct 26 | Changed two parts of our proposal | not enough time or data for the original plan | 2 datasets instead of 4; seanghay used as a baseline, not a starting point | yes |
| E3 | Oct 28 | Smoke test on Kaggle (40 steps) | check the code before hours of GPU time | everything ran | (test only) |
| E4 | Oct 28 | Scored two existing models (baselines) | numbers to compare with | original Whisper 125.5%, seanghay 25.7% | yes: baselines |
| E5 | Oct 28 | **Whisper run 1**: fine-tuned Whisper-small, 1,000 steps | our first model | test CER **28.4%** | yes |
| E6 | Nov 28 | Three analysis notebooks with methods from class | understand the numbers | CER instead of WER; tokenizer cost; LM can spot bad output | yes |
| E7 | Nov 28 | Whisper with punctuation removed from the labels | does punctuation make training harder? | 28.6% vs 28.4%: no difference | no: kept punctuation |
| E8 | Nov 28 | Chose a second, different model: XLSR-53 | the project asks for a model comparison | a CTC model with no language model | yes |
| E9 | Nov 28 | Ran the XLSR code on the Mac with a tiny fake model | find bugs before using GPU time | found and fixed 3 bugs | yes: the fixes |
| E10 | Nov 28 | XLSR smoke test on Kaggle | check the code on a GPU | stuck 55 min in the queue; cancelled | no |
| E11 | Nov 29 | **XLSR-53**, 6 hours | the second model | test CER **17.3%** | yes |
| E12 | Nov 29 | **Whisper long**: run 1 trained twice as long (2,000 steps) | was Whisper just under-trained? | test CER **26.3%**, flat after step 1,500 | yes: our best Whisper |
| E13 | Nov 29 | **Pilot runs**: 3 × 500 steps, one setting changed each | was run 1's recipe holding Whisper back? | learning rate 3e-5 much better; frozen encoder much worse | finding only (no time for a full run) |
| E14 | Nov 29 | **XLSR + character n-gram LM** (beam search) | fix XLSR's impossible spellings | test CER **15.0%** | yes: our best model |

## 2. All runs and their scores

All test scores use the same 718 FLEURS test recordings, the same correct texts and the same scoring.
All training ran on Kaggle (2× NVIDIA T4 GPUs), because our laptops are too small to fine-tune these models.

| Run | What it is | Steps | Training time | Dev CER | Test CER | Where it ran | Proof |
|---|---|---|---|---|---|---|---|
| Whisper-small, no fine-tuning | the original OpenAI model (baseline) | 0 | – | – | 125.5% | Kaggle, in run 1's notebook | `results/whisper/` |
| seanghay/whisper-small-khmer-v2 | a public Khmer fine-tune (baseline) | – | not ours | – | 25.7% | Kaggle, in run 1's notebook | `results/whisper/` |
| Whisper run 1 | fine-tuned on FLEURS + SLR42 | 1,000 | 1.8 h | 28.3% | **28.4%** | Kaggle: `vireakpanhachamroeun/khmer-whisper-run1` | `results/whisper/` |
| Whisper, no punctuation | run 1 with punctuation removed from the labels | 1,000 | 1.8 h | 28.5% | 28.6% | Kaggle: `vireakpanhachamroeun/khmer-whisper-punct-strip` | `results/whisper_punct_strip/` |
| XLSR-53 | a different kind of model (CTC), same data | 2,852 | 6.0 h | 17.3% | **17.3%** | Kaggle: `vireakpanhachamroeun/khmer-xlsr53` | `results/xlsr/` |
| Whisper long | run 1's recipe, trained twice as long | 2,000 | 3.9 h | 25.3% | **26.3%** | Kaggle: `chansonazapan/khmer-whisper-long` | `results/whisper_long/` |
| Whisper pilots P0 / P1 / P2 | control / learning rate 3e-5 / frozen encoder | 500 each | 2.8 h in total | 40.0% / **25.3%** / 64.8% | not scored | Kaggle: `vireakpanhachamroeun/khmer-whisper-pilots` | `results/whisper_pilots/` |
| XLSR-53 + 5-gram LM | the same XLSR model, decoded with a language model | no training | 3 min (CPU) | 15.1% | **15.0%** | our Mac | `results/xlsr_lm/` |

The Kaggle notebooks are private. The full log of every run is copied into `results/<run>/kaggle.log`.

---

## 3. Details of each experiment

### Phase 1 (Oct 21 to 28): a first working model for the progress presentation

#### E1. Looking at the text before cleaning it (Oct 21 to 28)

- **Question:** how is Khmer written in our two datasets, and what must we clean?
- **What we did:** printed every kind of character in the FLEURS and SLR42 transcripts: digits,
  punctuation, spaces, invisible characters, Latin letters.
- **Result:** the two datasets write text differently. SLR42 puts a space between every word; FLEURS only
  between phrases. FLEURS has English names in brackets, e.g. `ចន នីសុន (John Nixon)`. Some texts contain
  invisible "zero-width" characters.
- **Decision** (`src/normalize.py`, `src/data.py`):
  - Audio: SLR42 was recorded at 48 kHz, FLEURS at 16 kHz. Every file is turned into mono and resampled
    to 16 kHz (the `soxr` library), the rate both models were pre-trained on.
  - Training labels: Unicode NFC, remove invisible characters, remove the English names in brackets, remove
    SLR42's word spaces (so both datasets look like FLEURS), keep punctuation and digits as written.
  - Scoring: also remove all spaces and punctuation, write all digits as 0–9 and lower-case Latin letters,
    so the score measures the words, not the formatting.
- **Proof:** `results/data_inspection.md`, `src/inspect_text.py`, `src/normalize.py`.

#### E2. Changes from our proposal (Oct 26)

| Proposal | What we did | Why |
|---|---|---|
| Train on 4 datasets: SLR42, FLEURS, Common Voice, Khmer ASR Cultural Dataset | only SLR42 + FLEURS | The Cultural Dataset is 36 GB and needed extra access steps; Common Voice Khmer has less than 1 hour. With 2 days left before the progress presentation, we used the two datasets we could download directly. |
| Start from seanghay/whisper-small-khmer-v2 | start from the original openai/whisper-small | seanghay was already trained on SLR42 and FLEURS (its model card says so). Training it again on the same data would tell us little, so we use it as a baseline instead. |

#### E3. Smoke test on Kaggle (Oct 28, before run 1)

- **Question:** do downloading, training, saving and scoring all work on Kaggle?
- **What we did:** a 40-step run with only 29 test recordings, on Kaggle's 2× T4 GPUs.
- **Result:** everything ran. The score after 40 steps (132% CER) means nothing, as expected.
- **Proof:** the first commit (`08d8fca`) has its log in `results/kaggle_smoke/`.

#### E4. Baselines (Oct 28)

- **Question:** how good are existing models on our test set?
- **Result:**
  - **Original Whisper-small, no fine-tuning: 125.5% CER.** It barely knows Khmer: 69% of recordings score
    over 100%, mostly because it repeats one letter or syllable (e.g. `ស ស ស ស ...`), and sometimes it
    writes another script (e.g. Sinhala).
  - **seanghay (public Khmer fine-tune): 25.7% CER.** This is the number to beat.
- **Proof:** `results/whisper/cer_summary.csv`, and one prediction file per model with every recording's
  correct text, model output and CER.

#### E5. Whisper run 1 (Oct 28)

- **Question:** how far does the standard fine-tuning recipe get Whisper-small on our data?
- **What we did:** learning rate 1e-5, batch 16, 300 warm-up steps (the Hugging Face guide's settings).
  We planned 3,000 steps but cut it to **1,000** (1.8 hours) to finish before the progress presentation.
  Data: 4,480 training recordings (10.4 hours). Recordings longer than 30 seconds or with labels longer
  than 448 Whisper tokens are left out, because Whisper cannot handle them.
- **Result:** dev CER 38.1% at step 500, 28.3% at step 1,000. **Test CER 28.4%.**
- **Decision:** our first model. 97 points better than the original Whisper, but worse than seanghay.
  Dev CER was still falling when training stopped (later tested in E12).
- **Proof:** `results/whisper/` (`kaggle.log` is the full log; `log_history.json` has loss and dev CER).

### Phase 2 (Nov 28 to 29): the final project

#### E6. Analysis notebooks (Nov 28)

- **Question:** what do methods from class tell us about the task and the results?
- **Result:**
  - **Notebook 01, tokens and metrics.** Whisper's tokenizer needs **10.7 times more tokens** for a Khmer
    sentence than for the same sentence in English (XLM-R: 1.5 times), so 91 FLEURS training sentences
    go over Whisper's 448-token limit. Word error rate is misleading for Khmer: run 1 scores 105% or 64% WER
    on the same output, depending on how words are split, so we report CER. Text normalization changes
    the score a lot (raw text vs. normalized: original Whisper 153.9% vs. 125.5%, seanghay 40.2% vs. 25.7%,
    run 1 33.9% vs. 28.4%), so every model is scored with exactly the same normalization.
  - **Notebook 02, n-gram language models.** The best character model (4-gram, add-k smoothing with
    k = 0.01, chosen on dev) has perplexity 8.70. FLEURS and SLR42 are different "domains": a model trained
    on FLEURS has perplexity 9.3 on FLEURS but 19.3 on SLR42; one trained on SLR42 has 8.0 on SLR42 but 15.8
    on FLEURS. The language model can spot bad transcripts: the more surprising run 1's output is to it, the
    higher the CER (Spearman correlation 0.71 over 718 recordings).
  - **Notebook 03, error analysis** (later extended with every other model). seanghay beats run 1 on 63% of
    recordings. Run 1 makes about 14,000 character substitutions, 5,600 deletions and 5,300 insertions on
    the test set; the most common substitution is ទ (to) written as ត (ta), two similar sounds (146 times).
- **Decision:** we report CER only, and use the n-gram model again in E14.
- **Dropped:** a topic-classification notebook. It did not fit the time we had.
- **Proof:** `notebooks/01_*.ipynb`, `02_*.ipynb`, `03_*.ipynb`, saved with their outputs.

#### E7. Punctuation in the training labels (Nov 28)

- **Question:** does it help to remove punctuation from the training labels? CER ignores punctuation, so
  maybe the model learns better without having to write it.
- **What we did:** changed only the training labels (punctuation removed); same recordings and settings
  as run 1, 1,000 steps.
- **Result:** dev CER 28.5% (run 1: 28.3%), **test CER 28.6% (run 1: 28.4%)**. Better on 45% of recordings,
  worse on 47%: **no real difference.** The model did learn the change: it wrote 2 punctuation marks on the
  test set, run 1 wrote 770.
- **Decision:** keep punctuation. It costs no accuracy, and the output is easier to read.
- **Proof:** `results/whisper_punct_strip/`, notebook 03 section 8.

#### E8. Choosing a second, different model (Nov 28)

- **Question:** which second model makes the comparison most informative?
- **Decision: Wav2Vec2-XLSR-53** (Meta), because it works differently from Whisper:
  - Whisper is an encoder-decoder. Its decoder writes one token at a time and reads what it has already
    written, so it works like a built-in language model. Pre-trained on 680,000 hours of transcribed audio.
  - XLSR-53 is an encoder with a CTC output layer: it picks one character for every 20 ms of audio, each on
    its own, without looking at what it wrote before. No built-in language model. Pre-trained on 56,000
    hours of audio in 53 languages, without transcripts.
- **Recipe:** the standard one from the Hugging Face guide: learning rate 3e-4, 500 warm-up steps, batch 32,
  the first (CNN) layers frozen.
- **Fairness:** XLSR-53 uses exactly the same recordings, labels and scoring as Whisper (both load the data
  through `src/data.py`). The 30-second and 448-token limits are Whisper's, but we apply them to XLSR too,
  so both models see the same 4,480 / 308 / 718 recordings.

#### E9. Testing the XLSR code before using GPU time (Nov 28)

- **Question:** does the XLSR training script work, before we spend 6 GPU hours on it?
- **What we did:** ran the whole script on the Mac with a tiny random model and fake audio (no real
  training).
- **Result:** found three bugs:
  1. The tokenizer added start and end symbols (`<s>`, `</s>`) to the vocabulary, so the model had 2 extra
     outputs. Turned them off.
  2. The `group_by_length` setting (batches of similar-length recordings, to save memory) no longer exists
     in the current `transformers` library. We wrote our own length-grouped sampler.
  3. Our own evaluation step did not tell the training loop that an evaluation had happened, so "keep the
     best checkpoint" would not have worked. Fixed.
- **Proof:** `training/xlsr/train_xlsr.py`.

#### E10. XLSR smoke test on Kaggle (Nov 28, 23:26)

- **What happened:** it waited 55 minutes in Kaggle's GPU queue without starting (Saturday night).
- **Decision:** cancelled it and started the full run, because E9 had already tested the code. We kept the
  2× T4 GPUs; we did not try Kaggle's P100 because we expected its PyTorch version no longer supports it
  (not tested).

#### E11. XLSR-53 full run (Nov 29, 00:24 to about 07:30)

- **What we did:** the recipe from E8, with a 6-hour training limit. It stopped at the limit at step 2,852
  (of 3,500 planned), about 20 passes over the training data.
- **Checks in the log:** the same 4,480 / 308 / 718 recordings as Whisper run 1; 0 dev or test sentences
  in the training data; 184 output symbols (181 characters + 3 special); 5 characters in the test set never
  appear in training, so XLSR can never write them.
- **Result:**

  | Step | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 2,852 |
  |---|---|---|---|---|---|---|
  | Dev CER | 100% | 24.3% | 20.1% | 19.0% | 17.9% | 17.3% |

  At step 500 the model wrote nothing at all (100%). This is normal for CTC models: they first learn to
  output only "blank", then suddenly start writing characters.

  **Test CER 17.3%** (male voices 19.6%, female 11.7%): better than Whisper run 1 (28.4%) and seanghay
  (25.7%). Better than run 1 on 93% of test recordings. It never got stuck repeating itself (run 1 did on
  3 recordings).
- **Caveat:** XLSR trained much longer than run 1 (6 hours and 20 passes, against 1.8 hours and 3.6
  passes), so part of the gap could be training time. This is why we ran E12.
- **Re-checked on the Mac:** recomputed both CERs from the prediction files (same numbers) and checked that
  both models were scored on the same 718 recordings with the same correct texts.
- **Proof:** `results/xlsr/`.

#### E12. Whisper long (Nov 29, Chansonaza's Kaggle account)

- **Question:** was Whisper just under-trained? Run 1's dev CER was still falling, and XLSR trained 3 times
  longer.
- **What we did:** only the length changed: up to 3,000 steps, sized to finish training by 18:00.
  Everything else is run 1's recipe, including learning rate 1e-5. Pushed from Chansonaza's Windows laptop
  to her own Kaggle account, so it could use a separate GPU quota (her laptop's 4 GB GPU is too small to
  train Whisper-small). The script fit **2,000 of 3,000 steps** into the time left (log line
  `max steps: 2000 (of 3000)`). Version 1 of the notebook was cancelled while still in the queue; version 2
  is the run. Same data and leakage check as run 1.
- **Result:**

  | Step | 500 | 1,000 | 1,500 | 2,000 |
  |---|---|---|---|---|
  | Dev CER | 37.0% | 26.8% | 25.3% | 25.3% |
  | Dev loss | 0.388 | 0.311 | 0.347 | 0.380 |

  **Test CER 26.3%** (male 28.9%, female 20.0%), against run 1's 28.4% and seanghay's 25.7%. 3.9 hours,
  7.1 passes over the data. We recomputed the CER from the prediction file (26.29%, the same) and checked
  that the 718 recordings and correct texts are the same as run 1's.
- **Decision:** training time explains only a small part of XLSR's lead.
  - Twice the training gave only 2.1 points. Dev CER stopped improving after step 1,500, and dev loss rose
    after step 1,000: a sign Whisper was starting to overfit with this recipe.
  - XLSR-53 (17.3%) is still far ahead and is better on 89% of test recordings.
  - Whisper long makes the same kinds of errors as run 1 (notebook 03, section 4): 3 recordings over 100%
    from loops, more inserted characters than XLSR (5.5% vs 2.8%), valid Khmer spelling.
- **Proof:** `results/whisper_long/`.

#### E13. Whisper pilot runs: checking run 1's settings (Nov 29, 13:48 to 17:29)

- **Question:** run 1 used the standard recipe without testing other settings. After XLSR beat it, we asked
  whether the two settings most likely to matter were holding Whisper back. These runs check the recipe we
  had used; they are not how we chose it.
- **What we did:** three short runs of 500 steps, each changing one thing. Everything else as run 1 (same
  recordings, batch 16, same random seed, so the same order of training data). Because the runs are short,
  all three warm up for 150 steps instead of 300. Scored on dev only, at steps 250 and 500; the test set
  was not used. On our own Kaggle account: in the GPU queue from 13:48 to 14:34, finished at 17:29.

  | Pilot | Change | Why we test it |
  |---|---|---|
  | P0 control | nothing | the reference: pilots must be compared at the same length |
  | P1 | learning rate 1e-5 → 3e-5 | the most important setting; the original Whisper is very bad at Khmer, so it may need bigger updates |
  | P2 | freeze the encoder (train only the decoder) | the encoder "hears", the decoder "writes"; if freezing the encoder hurts a lot, Whisper must learn Khmer sounds |

- **Result** (dev CER):

  | Pilot | Step 250 | Step 500 | Trainable parameters | Training time |
  |---|---|---|---|---|
  | P0 control | 78.8% | 40.0% | 242M | 64 min |
  | P1 learning rate 3e-5 | 34.4% | **25.3%** | 242M | 64 min |
  | P2 frozen encoder | 125.2% | 64.8% | 154M | 37 min |

  - The control behaves like run 1 (run 1 had 38.1% at step 500; the small difference comes from the
    shorter warm-up).
  - A higher learning rate helped a lot. P1 reached in 500 steps the dev CER that Whisper long (learning
    rate 1e-5) needed 1,500 steps for (25.3%), and beat run 1 after 1,000 steps (28.3%).
  - Freezing the encoder made Whisper much worse, even though it trained in 40% less time. The part that
    "hears" has to adapt to Khmer sounds.
- **Decision:** run 1's learning rate was probably too low for a model that starts this far from Khmer.
  Whisper long's settings were fixed before these results came in, so it still uses 1e-5. A full run with
  3e-5 is the first thing we would do next; with the pilots done at 17:29 on the deadline day, there was not
  enough time to run it (2+ hours plus queue time) and check the result.
- **Limit:** a 500-step result shows the direction of an effect, not the final quality. One random seed,
  and only one other learning rate tried.
- **Proof:** `results/whisper_pilots/` (`pilots.csv`, `log_history_*.json`, `kaggle.log`),
  `training/whisper/pilot_whisper.py`.

#### E14. XLSR-53 + character n-gram language model (Nov 29, about 14:00)

- **Question:** XLSR picks each character on its own, so it writes spellings that sound right but are not
  Khmer. Can a language model from class fix that? Examples from its test output: `ឆ្ងែ` instead of `ឆ្ងាយ`;
  `ហ្្ស្កា` with two subscript signs in a row, which cannot happen in Khmer; a Latin "a" inside a Khmer word
  (`មaដaណាស្កា`).
- **What we did:** while decoding, keep several candidate texts and rank them by XLSR's score plus a
  weighted score from a character n-gram model (notebook 02) that knows which character sequences are
  common in Khmer. No retraining: we use the character probabilities XLSR saved for every recording.
  - **LM text:** only our training transcripts (4,581 sentences, 348,000 characters). Not SIB-200: it
    reuses the exact FLORES sentences that FLEURS speakers read, so it would contain test sentences. Other
    Khmer text (e.g. Wikipedia) could overlap too, so we used only our own training transcripts. Checked: 0 dev and 0 test sentences are in the LM text.
  - **Check first:** decoding the saved probabilities the simple way (greedy) gives exactly XLSR's original
    output on all 718 test recordings.
  - **Settings tried on dev (41):** LM weight alpha 0 to 1 and a per-character bonus beta 0 to 3 with the
    4-gram model and 16 candidates; then 3-, 4- and 5-gram models with 16 or 32 candidates at the best alpha
    and beta. (Before this, a speed check ran one fixed, untuned setting on 40 test recordings; nothing was
    chosen from it.)
  - **Chosen on dev:** 5-gram, alpha 0.6, beta 1.5, 32 candidates (both in the middle of the range tried).
    The 5-gram decoded best although the 4-gram had lower perplexity on dev (9.3 vs 12.4); the difference
    was small (dev CER 15.1% vs 15.2%).
- **Result on test (scored once):**

  | Decoder | Dev CER | Test CER | Male | Female |
  |---|---|---|---|---|
  | greedy (XLSR's original output) | 17.3% | 17.3% | 19.6% | 11.7% |
  | beam search, no language model | 17.3% | 17.3% | 19.6% | 11.6% |
  | beam search + 5-gram language model | 15.1% | **15.0%** | 17.1% | 9.9% |

  Beam search alone changes nothing, so the whole gain (2.3 points, 13% fewer errors) comes from the
  language model. Better on 75% of test recordings, worse on 15%. Impossible character sequences drop by
  30–60% (e.g. a subscript sign with no consonant after it: 0.73 → 0.28 per 1,000 characters). It can also
  make things worse: it sometimes replaces a correctly heard rare word with a more common one, or writes
  an English name in Khmer letters (`Luna` became `លូណា`).
- **Decision:** our best model.
- **Proof:** `results/xlsr_lm/` (`dev_grid.csv` has every setting tried), `src/xlsr_lm_decode.py`,
  notebook 03 section 4.

---

## 4. Ideas we did not do (and why)

| Idea | Why not |
|---|---|
| Khmer ASR Cultural Dataset (106 hours) | 36 GB download plus conversion; no time left in the final week |
| Common Voice Khmer | less than 1 hour of audio |
| More training data (seanghay/km-speech-corpus) | time; also, the seanghay baseline was trained on it |
| Continue training from seanghay's model | it had already seen our training data (E2) |
| A full Whisper run with learning rate 3e-5 | the pilots (E13) finished at 17:29 on the deadline day; not enough time to run it and check the result |
| Language-model rescoring for Whisper | Whisper already has a built-in language model; we used it for XLSR instead (E14) |
| Topic classification of the transcripts | time |
| ROUGE-L for the summarizer in the app | time; the project's main task is speech recognition |

## 5. Problems we ran into

| Problem | What we did |
|---|---|
| Whisper's 448-token limit drops long Khmer sentences (Khmer needs many tokens) | applied the same limit to both models so the comparison is fair; reported how many were dropped (53 of 771 test recordings) |
| XLSR tokenizer added `<s>` / `</s>` | turned them off (E9) |
| `group_by_length` removed from `transformers` | wrote our own sampler (E9) |
| Our evaluation broke "keep the best checkpoint" | fixed (E9) |
| Kaggle GPU queue of 55+ minutes | skipped the smoke test after testing locally (E10) |
| Kaggle login expired overnight (a bug in the command-line tool) | renewed it; the run itself was not affected (E11) |
| The Mac lost its internet connection for about 30 minutes overnight | nothing needed: the run is on Kaggle's servers (E11) |
| Our laptops cannot train these models (8 GB Mac, 4 GB GPU) | all training on Kaggle; a teammate's account for a parallel run (E12) |
| We expected Kaggle to allow only one GPU session at a time per account (not tested) | used a teammate's account for Whisper long (E12) |

## 6. Words used in this log

| Word | Meaning |
|---|---|
| CER | Character error rate: characters the model got wrong, missed or added, divided by the number of characters in the correct text. 0% is perfect. It can pass 100% when the model writes much more than was said (for example, repeating itself). We use CER instead of word error rate because Khmer is written without spaces between words. |
| train / dev / test | Three separate sets of recordings. The model learns from **train**. We use **dev** to compare settings and choose the best checkpoint. **Test** is used only to score final models, so nothing is chosen by looking at the test set. |
| fine-tuning | Taking a model already trained on a lot of data and training it a bit more on our Khmer data. |
| step | One update of the model's weights, after one batch of 16 (Whisper) or 32 (XLSR) recordings. |
| epoch / pass | One full pass over the training set (4,480 recordings). |
| learning rate | How big each update is. Too small: the model learns slowly. Too big: it can become unstable or forget what it knew. |
| baseline | A model we did not train ourselves, used for comparison. |
| ablation | Changing one thing and keeping everything else the same, to see what that one thing does (E7, E13). |
| pilot run | A short training run to see the direction of an effect before spending GPU time on a full run (E13). |
| smoke test | A very short run, only to check that the code works (E3, E10). |
| checkpoint | A saved copy of the model during training. We keep the one with the lowest dev CER. |
| CTC | The output layer of XLSR: one character (or "blank") for every 20 ms of audio, each chosen on its own. |
| language model (LM) | A model of which character sequences are likely in Khmer. Here a character n-gram model (E14). |
| beam search | Decoding that keeps several candidate texts at once and picks the best-scoring one at the end. |
| Kaggle | A free online platform with GPUs (2× NVIDIA T4, about 30 hours a week per account), where all our training ran. |
