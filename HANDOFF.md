# Handoff: run "Whisper long" on Kaggle from this laptop

This file is for Claude Code (or a person) on a teammate's laptop. It describes one job. Delete this file
after the job is done.

## Context

Khmer speech-to-text, ITM 454 final project (see README.md). We compare two models fine-tuned on the same
data: Whisper-small and Wav2Vec2-XLSR-53. Whisper run 1 trained for 1000 steps (about 1.8 h of GPU) while
XLSR-53 trained for 6 h, so we train Whisper again for longer ("variant long", up to 3000 steps, otherwise
exactly the same recipe as run 1). This run uses this teammate's own Kaggle account, so it has its own GPU
quota.

**Training runs on Kaggle's GPUs (2x T4), not on this laptop.** This laptop only uploads the job and
downloads the results. Its RTX 3050 has 4 GB of memory, too little to fine-tune Whisper-small.

## Rules

- Do not train or run models on this laptop.
- Do not change `training/whisper/train_whisper.py`, `src/data.py` or `src/normalize.py`, or any setting
  in the command below: the run must use the same recipe and data as run 1 to be a fair comparison.
- Do not commit or push to git; Vireakpanha does that.
- Never print, paste or commit Kaggle tokens or credentials.
- If something fails, stop and report the exact error to the teammate (and Vireakpanha) instead of
  working around it.

## Steps

1. **Install the Kaggle CLI** (Python 3.10 or newer): `pip install kaggle`
2. **Log in to Kaggle.** The teammate runs this herself because it opens a browser: `kaggle auth login`
   (in Claude Code she can type `! kaggle auth login`). Then check: `kaggle config view` shows her username.
   The account must be phone-verified (kaggle.com/settings) to use GPUs.
3. **Ask the teammate for the finish time** (agreed with Vireakpanha; 17:00 if not told otherwise). It is
   the local time by which training must end; the script fits the number of steps into the time left when
   training starts. Test results come about 15 minutes later.
4. **Push the job** from the repository root:
   ```
   python training/kaggle_job.py push whisper --variant long --steps 3000 --finish-by 17:00
   ```
   It should print `VARIANT = "long"`, `MAX_STEPS = 3000`, a `TRAIN_DEADLINE_UTC`, and a kaggle.com link.
5. **Check that it started**, a few minutes later:
   ```
   python training/kaggle_job.py status whisper --variant long
   ```
   QUEUED or RUNNING is fine. Open the link from step 4 in a browser to see the live log. After about
   10 minutes the log should contain these lines (they prove it uses the same data as the other runs):
   ```
   GPUs: ['Tesla T4', 'Tesla T4']
   train (FLEURS train + SLR42): kept 4480 clips (10.37 h), dropped {'too_long_audio': 12, 'too_long_label': 89, 'empty': 0}
   dev (FLEURS dev): kept 308 clips (1.18 h), ...
   test (FLEURS test): kept 718 clips (2.80 h), ...
   leakage check: 0 of 308 dev sentences also appear in the training data
   leakage check: 0 of 718 test sentences also appear in the training data
   max steps: ... (of 3000), deadline: ... UTC
   ```
   The laptop can now sleep or be closed; the job keeps running on Kaggle.
6. **When the status is COMPLETE**, download the results (everything except the ~1 GB weights):
   ```
   python training/kaggle_job.py fetch whisper --variant long
   ```
   This writes `results/whisper_long/` (cer_summary.csv, the predictions, log_history.json, model/ configs,
   kaggle.log) and prints the CER table. If the status is ERROR, open the link from step 4, copy the last
   lines of the log and report them.
7. **Send the results to Vireakpanha**, one of:
   - Best: on the Kaggle notebook page, Share, add `vireakpanhachamroeun` as a collaborator. He can then
     fetch it himself: `python training/kaggle_job.py fetch whisper --variant long --user <her username>`.
   - Or zip the `results/whisper_long/` folder and send it.

   Also send the notebook link (for the README and the slides).

## If something goes wrong

- `Permission 'kernels.get' was denied` right after pushing: the kernel is still being created, wait a
  minute. If it persists, check the username in `kaggle config view`.
- The same error many hours after logging in: the login expired; run `kaggle auth login` again.
- `kaggle` is not found: `python -m kaggle ...` works too (kaggle_job.py already falls back to it).
- A push error about GPU or phone verification: verify the phone number at kaggle.com/settings.
