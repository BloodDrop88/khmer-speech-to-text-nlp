# Experiment log

Everything we tried, in the order we did it: what we changed, why, what happened, and which file proves
it. Failed attempts and problems are included on purpose. Times are Phnom Penh time (UTC+7). Kaggle keeps
the date and the full log of every run in each notebook's version history.

## Words used in this log

| Word | Meaning |
|---|---|
| CER | Character error rate: how many characters the model got wrong, divided by the number of characters in the correct text. 0% is perfect. It can go above 100% when the model writes much more text than was said (for example, repeating itself). We use CER instead of word error rate because Khmer is written without spaces between words. |
| train / dev / test | Three separate sets of recordings. The model learns from **train**. We use **dev** to compare settings and choose the best checkpoint. **Test** is used only to score final models, so we never choose anything by looking at the test set. |
| fine-tuning | Taking a model that was already trained on a lot of data and training it a bit more on our Khmer data. |
| step | One update of the model's weights, after it has seen one batch of 16 (Whisper) or 32 (XLSR) recordings. |
| epoch | One full pass over the training set (4,480 recordings). |
| learning rate | How big each update is. Too small: the model learns slowly. Too big: it can become unstable or forget what it knew. |
| baseline | A model we did not train ourselves, used for comparison. |
| ablation | Changing one thing and keeping everything else the same, to see what that one thing does. |
| smoke test | A very short run on a few recordings, only to check that the code works before spending hours of GPU time. |
| checkpoint | A saved copy of the model during training. We keep the one with the lowest dev CER. |

## All runs at a glance

| # | Run | Date | What changed | Dev CER | Test CER (718 clips) | Proof |
|---|---|---|---|---|---|---|
| 1 | Whisper-small, no fine-tuning (baseline) | Oct 28 | nothing; the original OpenAI model | | 125.5% | `results/whisper/` |
| 2 | seanghay/whisper-small-khmer-v2 (baseline) | Oct 28 | a public Khmer fine-tune of Whisper-small | | 25.7% | `results/whisper/` |
| 3 | Whisper run 1 | Oct 28 | fine-tuned on FLEURS + SLR42, 1,000 steps | 28.3% | **28.4%** | `results/whisper/` |
| 4 | Whisper punct_strip | Nov 28 | as run 1, punctuation removed from training labels | 28.5% | 28.6% | `results/whisper_punct_strip/` |
| 5 | XLSR-53 | Nov 29 | a different kind of model (CTC), same data | 17.3% | **17.3%** | `results/xlsr/` |
| 6 | Whisper long | Nov 29 | as run 1, trained longer (up to 3,000 steps) | pending | pending | `results/whisper_long/` |
| 7 | Whisper pilots P0, P1, P2 | Nov 29 | 500-step runs: control, higher learning rate, frozen encoder | 40.0%, **25.3%**, 64.8% | not used | `results/whisper_pilots/` |
| 8 | XLSR-53 + n-gram language model | Nov 29 | same XLSR model, decoded with a character 5-gram LM | 15.1% | **15.0%** | `results/xlsr_lm/` |

---

## Phase 1 (Oct 21 to 28): a first working model for the progress presentation

### E1. Looking at the text before cleaning it (Oct 21 to 28)

- **What we did:** printed every kind of character in the FLEURS and SLR42 transcripts: digits, punctuation,
  spaces, invisible characters, Latin letters.
- **What we found:** the two datasets write text differently. SLR42 puts a space between every word; FLEURS
  only puts spaces between phrases. FLEURS has English names in brackets, e.g. `ចន នីសុន (John Nixon)`.
  Some texts contain invisible "zero-width" characters.
- **What we decided** (code: `src/normalize.py`):
  - Training labels: Unicode NFC, remove invisible characters, remove the English glosses in brackets,
    remove SLR42's word spaces (so both datasets look like FLEURS), keep punctuation and digits as written.
  - Scoring (CER): also remove all spaces and punctuation, use one style of digits and lower-case Latin
    letters, so the score measures the words and not the formatting.
- **Proof:** `results/data_inspection.md`, `src/inspect_text.py`, `src/normalize.py`.

### E2. Changes from our proposal (Oct 26)

| Proposal | What we did | Why |
|---|---|---|
| Train on 4 datasets: SLR42, FLEURS, Common Voice, Khmer ASR Cultural Dataset | Only SLR42 + FLEURS | The Cultural Dataset is 36 GB and needed extra access steps; Common Voice Khmer has less than 1 hour. With 2 days left before the progress presentation, we started with the two datasets we could download directly. |
| Start from seanghay/whisper-small-khmer-v2 | Start from the original openai/whisper-small | Its model card says seanghay was already trained on SLR42 and FLEURS. Training it again on the same data would tell us very little. We use it as a baseline instead. |

### E3. Smoke test on Kaggle (before run 1)

- **What:** a 40-step run with only 29 test recordings, on Kaggle's 2x T4 GPUs.
- **Why:** to check that downloading, training, saving and scoring all work before a run of several hours.
- **Result:** everything ran. The scores mean nothing after 40 steps (our model: 132% CER), which is
  expected.
- **Proof:** git history, first commit (`08d8fca`), folder `results/kaggle_smoke/`.

### E4. Baselines (Oct 28)

- **Whisper-small with no fine-tuning: 125.5% CER.** It barely knows Khmer: on 69% of recordings it
  scores over 100%, mostly because it gets stuck repeating one letter or syllable (e.g. `ស ស ស ស ...`),
  and sometimes it writes another script (e.g. Sinhala).
- **seanghay (public Khmer fine-tune): 25.7% CER.** This is the number to beat.
- **Proof:** `results/whisper/cer_summary.csv`, and a prediction file per model with every recording's
  correct text, model output and CER.

### E5. Whisper run 1 (Oct 28)

- **Settings:** learning rate 1e-5 and batch 16, as in the Hugging Face guide for fine-tuning Whisper;
  300 warm-up steps. We planned 3,000 steps but cut it to **1,000 steps** (about 1.8 hours) so it would
  finish before the progress presentation.
- **Data:** 4,480 training recordings (10.4 hours). Recordings longer than 30 seconds or with labels longer
  than 448 Whisper tokens are left out, because Whisper cannot handle them.
- **Result:** dev CER 38.1% at step 500, then 28.3% at step 1,000. **Test CER 28.4%.**
- **What it means:** 97 points better than the original Whisper-small, but still worse than seanghay
  (25.7%). Dev CER was still falling fast when training stopped, so the model was probably not finished.
- **Proof:** `results/whisper/` (`kaggle.log` is the full Kaggle log; `log_history.json` has the loss and
  dev CER).

---

## Phase 2 (Nov 28 to 29): final project

### E6. Analysis notebooks (Nov 28)

These use methods from class to understand the results. All three notebooks are saved with their outputs.

- **Notebook 01, tokenization and metrics:**
  - Whisper's tokenizer needs **10.7 times more tokens** for a Khmer sentence than for the same sentence in
    English (XLM-R: 1.5 times). This is why 91 FLEURS training sentences go over Whisper's 448-token limit.
  - Word error rate is misleading for Khmer: depending on how words are split, run 1 scores 105% or 64% WER
    for the same output, while CER is stable. So we report CER.
  - Text normalization changes the score a lot (raw text vs. our normalization: original Whisper 153.9%
    vs. 125.5%, seanghay 40.2% vs. 25.7%, run 1 33.9% vs. 28.4%; removing spaces matters most). So every
    model is scored with exactly the same normalization, and the ranking of the models depends on it.
- **Notebook 02, n-gram language models:**
  - We trained word and character n-gram models on the training transcripts. The best character model
    (4-gram, add-k smoothing with k = 0.01, chosen on dev) has perplexity 8.70.
  - FLEURS (long, news-style sentences) and SLR42 (short sentences) are different "domains": a model
    trained on FLEURS has perplexity 9.3 on FLEURS but 19.3 on SLR42; one trained on SLR42 has 8.0 on
    SLR42 but 15.8 on FLEURS.
  - The language model can spot bad transcripts: the more surprising run 1's output is to the model, the
    higher its CER (Spearman correlation 0.71 over 718 recordings).
- **Notebook 03, error analysis (later extended with XLSR):**
  - seanghay beats run 1 on 63% of recordings. Both models do better on female voices.
  - Run 1 makes about 14,000 character substitutions, 5,600 deletions and 5,300 insertions on the test set.
    The most common substitution is ទ (to) written as ត (ta), two letters with a similar sound (146 times).
- **Dropped:** a topic-classification notebook (classify the topic of the transcribed text). It did not
  fit the time we had left.

### E7. Ablation: punctuation in the training labels (Nov 28)

- **Question:** does it help to remove punctuation from the training labels? CER ignores punctuation
  anyway, so maybe the model learns better without having to write it.
- **What changed:** only the training labels (punctuation removed). Same recordings, same settings as run 1,
  1,000 steps.
- **Result:** dev CER 28.5% (run 1: 28.3%), **test CER 28.6% (run 1: 28.4%)**. It is better on 45% of
  recordings and worse on 47%. **No real difference.**
- **Decision:** keep punctuation (run 1's labels). It does not cost accuracy, and the output is easier to
  read: run 1 writes 770 punctuation marks on the test set, the no-punctuation model writes 2.
- **Proof:** `results/whisper_punct_strip/`, notebook 03 section 7.

### E8. Choosing a second, different model (Nov 28)

- **Why:** the project asks for a comparison of models, not of small changes to one model.
- **Choice: Wav2Vec2-XLSR-53** (Meta). It is a different design from Whisper:
  - Whisper is an encoder-decoder. Its decoder writes one token at a time and reads what it has already
    written, so it works like a built-in language model.
  - XLSR-53 is only an encoder, with a CTC output layer: it picks one character for every 20 ms of audio,
    each on its own, without looking at what it wrote before. It has no built-in language model.
  - XLSR-53 was pre-trained on 56,000 hours of audio in 53 languages without any transcripts; Whisper on
    680,000 hours of audio with transcripts.
- **Recipe:** the standard XLSR-53 fine-tuning setup from the Hugging Face blog: learning rate 3e-4,
  500 warm-up steps, batch 32, the first (CNN) layers frozen.
- **Fairness:** XLSR-53 uses exactly the same recordings, labels and CER scoring as Whisper (both load data
  through `src/data.py`). The 30-second and 448-token limits are Whisper's, but we apply them to XLSR too,
  so both models see the same 4,480 / 308 / 718 recordings.

### E9. Testing the XLSR code before using GPU time (Nov 28)

We ran the whole XLSR script on the Mac with a tiny random model and fake audio (no real training), and
fixed three bugs this found:

1. The tokenizer added start and end symbols (`<s>`, `</s>`) to the vocabulary, so the model had 2 more
   outputs than it should. Fixed by turning them off.
2. A setting we wanted (`group_by_length`, which puts recordings of similar length in the same batch to
   save memory and time) no longer exists in the current version of the `transformers` library. We wrote
   our own length-grouped sampler.
3. Our own evaluation step did not tell the training loop that an evaluation had happened, so "keep the
   best checkpoint" would not have worked. Fixed.

### E10. XLSR smoke test on Kaggle (Nov 28, 23:26)

- **What:** pushed a short XLSR test run to Kaggle.
- **What happened:** it waited 55 minutes in Kaggle's GPU queue without starting (Saturday night). We
  cancelled it and started the full run instead, because the local test (E9) had already checked the code.
- **GPU choice:** we kept the 2x T4 GPUs. We did not try Kaggle's P100 GPU because we expected that
  Kaggle's current PyTorch version no longer supports it (we did not test this).

### E11. XLSR-53 full run (Nov 29, 00:24 to about 07:30)

- **Settings:** see E8. 6-hour training limit; the run stopped at the limit at step 2,852 (of 3,500
  planned), about 20 passes over the training data.
- **Checks in the log:** the same 4,480 / 308 / 718 recordings as Whisper run 1 (same ones dropped); 0
  dev or test sentences appear in the training data; 184 output symbols (181 characters + 3 special); 5
  characters in the test set never appear in training, so XLSR can never write them.
- **Dev CER during training:**

  | step | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 2,852 |
  |---|---|---|---|---|---|---|
  | dev CER | 100% | 24.3% | 20.1% | 19.0% | 17.9% | 17.3% |

  At step 500 the model still wrote nothing at all (CER 100%). This is normal for CTC models: they first
  learn to output only "blank", and then suddenly start writing characters.
- **Result: test CER 17.3%** (male voices 19.6%, female 11.7%). Better than Whisper run 1 (28.4%) and
  seanghay (25.7%). XLSR beats run 1 on 93% of test recordings; Whisper is better on 5%. XLSR never got
  stuck repeating itself (Whisper did on 3 recordings, CER over 100%).
- **Important caveat:** XLSR trained much longer than Whisper run 1 (6 hours and 20 passes over the data,
  versus 1.8 hours and 3.6 passes). Part of the gap may come from training time, not from the model.
  Dev CER was still falling when it stopped, so XLSR was not finished either. This is why we ran E12.
- **Re-checked on the Mac:** we recomputed both CERs from the prediction files and got the same numbers,
  and checked that both models were scored on the same 718 recordings with the same correct texts.
- **Proof:** `results/xlsr/`.
- **Problems overnight (no effect on the run, which runs on Kaggle's servers):** the Kaggle login on the
  Mac expired after 12 hours and the command-line tool did not renew it (a bug in that version); the Mac
  lost its internet connection for about 30 minutes.

### E12. Whisper long (Nov 29, teammate's Kaggle account)

- **Why:** to give Whisper a training time closer to XLSR's, and because run 1's dev CER was still falling.
- **What changed:** only the length: up to 3,000 steps, sized to finish training by a fixed time.
  Everything else is run 1's recipe.
- **Where:** pushed from a teammate's Windows laptop to her own Kaggle account (2x T4), so it could use a
  separate GPU quota. Her laptop's GPU (4 GB) is too small to train Whisper-small itself.
- **Result:** pending.

### E13. Whisper pilot runs: checking run 1's settings (Nov 29, pushed 13:48)

- **Why:** run 1 used the standard recipe without testing other settings. After seeing XLSR beat it, we
  checked whether the two settings most likely to matter were holding Whisper back.
- **How:** three short runs of 500 steps each. Each changes one thing; everything else is run 1's (same
  recordings, batch 16, same random seed, so the same order of training data). Scored on dev only, at
  steps 250 and 500. Because the runs are short, all three warm up for 150 steps instead of run 1's 300,
  and no checkpoints were saved. Ran on our own Kaggle account: waited in the GPU queue from 13:48 to
  14:34, finished at 17:29.

  | Pilot | Change | Why we test it |
  |---|---|---|
  | P0 control | nothing | the reference: pilots must be compared at the same length |
  | P1 | learning rate 1e-5 to 3e-5 | the most important setting. The original Whisper is very bad at Khmer, so it may need bigger updates than the standard recipe uses |
  | P2 | freeze the encoder (train only the decoder) | the encoder "hears" the audio, the decoder "writes". If freezing the encoder hurts a lot, Whisper needs to learn Khmer sounds, not just how to write Khmer |

- **Result** (dev CER, `results/whisper_pilots/pilots.csv`):

  | Pilot | Step 250 | Step 500 | Trainable parameters | Training time |
  |---|---|---|---|---|
  | P0 control | 78.8% | 40.0% | 242M | 64 min |
  | P1 learning rate 3e-5 | 34.4% | **25.3%** | 242M | 64 min |
  | P2 frozen encoder | 125.2% | 64.8% | 154M | 37 min |

- **What it means:**
  - The control behaves like run 1: run 1 had 38.1% dev CER at step 500, the control 40.0% (the small
    difference comes from the shorter warm-up and schedule).
  - A higher learning rate helped a lot. After 500 steps, P1 was already better than run 1 after 1,000
    steps (28.3%). Run 1's learning rate was probably too low for a model that starts this far from Khmer.
  - Freezing the encoder made Whisper much worse, even though it trained in 40% less time. The part that
    "hears" has to adapt to Khmer sounds; adapting only the part that "writes" is not enough.
  - Whisper long (E12) still uses run 1's learning rate (1e-5): its settings were fixed before these
    results came in. A long run with 3e-5 is the next thing we would try.
- **Limit:** a 500-step result shows the direction of an effect, not the final quality. One random seed,
  and only one other learning rate tried. A setting that learns faster early is not guaranteed to end
  better after 3,000 steps.

### E14. XLSR-53 + character n-gram language model (Nov 29, about 14:00)

- **Why:** XLSR picks each character on its own, so it can write spellings that sound right but are not
  Khmer. Examples from its test output: `ឆ្ងែ` instead of `ឆ្ងាយ`; `ហ្្ស្កា` with two subscript signs
  in a row, which cannot happen in Khmer; a Latin "a" inside a Khmer word (`មaដaណាស្កា`).
- **How:** while decoding, keep several candidate texts and rank them by XLSR's score plus a weighted score
  from a character n-gram model (notebook 02) that knows which character sequences are common in Khmer.
  No retraining: we use the character probabilities XLSR saved for every recording. The weight and n-gram
  order are chosen on dev; test is scored once at the end.
- **Language model text:** only our training transcripts (4,581 sentences, 348,000 characters). Not
  Wikipedia or SIB-200: FLEURS sentences come from the same source (FLORES), so that text could contain the
  test sentences. Checked: 0 dev and 0 test sentences appear in the language model's text.
- **Check before tuning:** decoding the saved probabilities the simple way (greedy) gives exactly XLSR's
  original output on all 718 test recordings, so the saved files and the vocabulary are read correctly.
- **Settings tried on dev** (41 in total): language model weight alpha 0 to 1 and a per-character bonus
  beta 0 to 3 with notebook 02's 4-gram model and 16 candidates; then 3-, 4- and 5-gram models and 16 or 32
  candidates at the best alpha and beta. (Before this, a speed check ran one fixed, untuned setting on 40
  test recordings; nothing was chosen from it.)
- **Chosen on dev:** 5-gram model, alpha 0.6, beta 1.5, 32 candidates. Both alpha and beta are in the
  middle of the range we tried, not at its edge. The 5-gram model decoded best even though the 4-gram model
  had lower perplexity on dev (9.3 vs 12.4); the difference between them was small (dev CER 15.1% vs 15.2%).
- **Result on test (scored once):**

  | decoder | dev CER | test CER | male | female |
  |---|---|---|---|---|
  | greedy (XLSR's original output) | 17.3% | 17.3% | 19.6% | 11.7% |
  | beam search, no language model | 17.3% | 17.3% | 19.6% | 11.6% |
  | beam search + 5-gram language model | 15.1% | **15.0%** | 17.1% | 9.9% |

  Beam search alone changes nothing, so the whole gain (2.3 points, 13% fewer errors) comes from the
  language model. It is better on 75% of test recordings and worse on 15%. Impossible character sequences
  drop by about half (e.g. a subscript sign with no consonant after it: 0.73 to 0.28 per 1,000
  characters). It can also make things worse: it sometimes replaces a correctly heard rare word with a
  more common one, or writes an English name in Khmer letters (`Luna` became `លូណា`).
- **Proof:** `results/xlsr_lm/` (`dev_grid.csv` has every setting tried), `src/xlsr_lm_decode.py`,
  notebook 03 section 4.

---

## Decided not to do (and why)

| Idea | Why not |
|---|---|
| Khmer ASR Cultural Dataset (106 hours) | 36 GB download plus conversion; no time left in the final week |
| Common Voice Khmer | less than 1 hour of audio |
| More training data (seanghay/km-speech-corpus) | time; also the seanghay baseline was trained on it |
| Continue training from seanghay's model | it already saw our training data (E2) |
| Language-model rescoring for Whisper | Whisper already has a built-in language model; we try this on XLSR instead (E14) |
| Topic classification of the transcripts | time |
| ROUGE-L for the summarizer in the app | time; the project's main task is speech recognition |

## Problems we ran into

| Problem | What we did |
|---|---|
| Whisper's 448-token limit drops long Khmer sentences (Khmer needs many tokens) | applied the same limit to both models so the comparison is fair; reported how many were dropped |
| XLSR tokenizer added `<s>` / `</s>` | turned them off (E9) |
| `group_by_length` removed from `transformers` | wrote our own sampler (E9) |
| Custom evaluation broke "keep the best checkpoint" | fixed (E9) |
| Kaggle GPU queue of 55+ minutes | skipped the smoke test after testing locally (E10) |
| Kaggle login expired overnight (command-line tool bug) | renewed it; the run itself was not affected (E11) |
| Our laptops cannot train these models (8 GB Mac, 4 GB GPU) | all training on Kaggle; a second account for a parallel run (E12) |
| We expected Kaggle to allow only one GPU session at a time per account (not tested) | used a teammate's account for Whisper long |
