"""Decode XLSR-53 with a character n-gram language model (no retraining).

XLSR-53's CTC output layer picks one character per 20 ms of audio, each on its own, so it can write
character sequences that are not Khmer. Here we decode its saved character probabilities
(results/xlsr/logprobs_{dev,test}.npz) with a CTC prefix beam search that also scores every candidate
text with a character n-gram language model (the add-k smoothed model of notebook 02):

    score(text) = log P_xlsr(text | audio) + alpha * log P_lm(text) + beta * len(text)

  alpha  how much to trust the language model compared with the audio (0 = no language model)
  beta   a bonus per character, because the language model makes every extra character cost something
  beam   how many candidate texts are kept at each 20 ms step

The language model is trained only on our training transcripts (FLEURS train + SLR42, cleaned exactly as
XLSR's training labels). It must not see FLEURS dev/test sentences, so no outside text (FLEURS sentences
come from FLORES, the source of SIB-200 and of many Wikipedia-style sentences).

alpha, beta, the n-gram order and the beam size are chosen on FLEURS dev; FLEURS test is scored once,
for three decoders: greedy (the original XLSR result), beam search without the language model, and beam
search with it (so the effect of the language model is separated from the effect of the beam search).

    python src/xlsr_lm_decode.py

Output (results/xlsr_lm/): dev_grid.csv (dev CER of every setting tried), settings.json (the chosen
setting), cer_summary.csv and pred_*.csv (same format as the other results folders). Runs on the CPU in
a few minutes.
"""

import csv
import itertools
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import jiwer
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import clean_text, normalize_for_cer  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
XLSR = f"{ROOT}/results/xlsr"
RAW = f"{ROOT}/data/raw"
OUT = f"{ROOT}/results/xlsr_lm"

BOS, EOS = "\x02", "\x03"
NEG = -1e30
PRUNE_LOGP = math.log(1e-3)  # characters less likely than this in a 20 ms frame are not tried

# settings tried on dev: first alpha x beta with notebook 02's best LM (4-gram, k = 0.01), then the
# n-gram order and the beam size around the best alpha/beta
K = 0.01
ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
BETAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
ORDERS = [3, 4, 5]
BEAMS = [16, 32]


# ---------------------------------------------------------------- data

def read_fleurs(split):
    """FLEURS transcripts as XLSR's labels: {file name: cleaned text}."""
    rows = {}
    with open(f"{RAW}/fleurs_km/{split}.tsv", encoding="utf-8", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            rows[r[1]] = clean_text(r[2])
    return rows


def training_texts():
    texts = list(read_fleurs("train").values())
    with open(f"{RAW}/slr42/km_kh_male/line_index.tsv", encoding="utf-8") as f:
        for line in f:
            texts.append(clean_text(line.rstrip("\n").split("\t")[2], remove_spaces=True))
    return [t for t in texts if t]


def load_vocab():
    vocab = json.load(open(f"{XLSR}/model/vocab.json", encoding="utf-8"))
    id2char = {i: c for c, i in vocab.items()}
    blank = vocab["[PAD]"]
    chars = {}
    for i, c in id2char.items():
        if c in ("[PAD]", "[UNK]"):
            continue
        chars[i] = " " if c == "|" else c
    return blank, chars


def cer(refs, hyps):
    pairs = [(normalize_for_cer(r), normalize_for_cer(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    return jiwer.cer([r for r, _ in pairs], [h for _, h in pairs])


# ---------------------------------------------------------------- language model

class CharNgramLM:
    """Character n-gram model with add-k smoothing (as in notebook 02)."""

    def __init__(self, texts, n, k):
        self.n, self.k = n, k
        self.counts = defaultdict(Counter)
        vocab = set()
        for t in texts:
            s = BOS * (n - 1) + t + EOS
            vocab.update(s[n - 1:])
            for i in range(n - 1, len(s)):
                self.counts[s[i - n + 1:i]][s[i]] += 1
        self.V = len(vocab)
        self.totals = {ctx: sum(c.values()) for ctx, c in self.counts.items()}
        self.cache = {}

    def logp(self, prefix, ch):
        ctx = (BOS * (self.n - 1) + prefix)[-(self.n - 1):] if self.n > 1 else ""
        key = (ctx, ch)
        if key not in self.cache:
            c = self.counts.get(ctx)
            num = (c[ch] if c else 0) + self.k
            self.cache[key] = math.log(num / (self.totals.get(ctx, 0) + self.k * self.V))
        return self.cache[key]

    def perplexity(self, texts):
        total, n_chars = 0.0, 0
        for t in texts:
            prefix = ""
            for ch in t + EOS:
                total += self.logp(prefix, ch)
                prefix += ch
                n_chars += 1
        return math.exp(-total / n_chars)


# ---------------------------------------------------------------- decoders

def greedy(lp, blank, chars):
    best = lp.argmax(axis=1)
    out, prev = [], None
    for i in best:
        if i != prev and i != blank and i in chars:
            out.append(chars[i])
        prev = i
    return "".join(out).strip()


def logadd(a, b):
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def beam_search(lp, blank, chars, lm, alpha, beta, beam):
    """CTC prefix beam search with shallow fusion of the language model.

    Each candidate text keeps two scores: ending in a blank (pb) or in its last character (pnb). A
    character repeated without a blank in between is the same character (CTC rule).
    """
    beams = {"": (0.0, NEG)}
    for row in lp:
        cand = [i for i in np.flatnonzero(row > PRUNE_LOGP) if i in chars]
        if not cand:
            cand = [int(row.argmax())] if int(row.argmax()) in chars else []
        nxt = defaultdict(lambda: [NEG, NEG])
        p_blank = float(row[blank])
        for prefix, (pb, pnb) in beams.items():
            total = logadd(pb, pnb)
            e = nxt[prefix]
            e[0] = logadd(e[0], total + p_blank)
            last = prefix[-1] if prefix else None
            for i in cand:
                ch, p = chars[i], float(row[i])
                fused = p + (alpha * lm.logp(prefix, ch) if alpha else 0.0) + beta
                if ch == last:
                    e[1] = logadd(e[1], pnb + p)  # same character continues
                    n = nxt[prefix + ch]
                    n[1] = logadd(n[1], pb + fused)  # a new, repeated character (after a blank)
                else:
                    n = nxt[prefix + ch]
                    n[1] = logadd(n[1], total + fused)
        beams = dict(sorted(nxt.items(), key=lambda kv: logadd(*kv[1]), reverse=True)[:beam])
    final = lambda kv: logadd(*kv[1]) + (alpha * lm.logp(kv[0], EOS) if alpha else 0.0)
    return max(beams.items(), key=final)[0].strip()


# ---------------------------------------------------------------- parallel decoding

_W = {}


def _init(split, n):
    z = np.load(f"{XLSR}/logprobs_{split}.npz")
    _W["clips"] = [(name, z[name].astype(np.float32)) for name in z.files]
    _W["blank"], _W["chars"] = load_vocab()
    _W["lm"] = CharNgramLM(training_texts(), n, K)


def _decode(setting):
    alpha, beta, beam = setting
    return setting, {name: beam_search(lp, _W["blank"], _W["chars"], _W["lm"], alpha, beta, beam)
                     for name, lp in _W["clips"]}


def decode_many(split, n, settings, workers=4):
    with Pool(workers, initializer=_init, initargs=(split, n)) as pool:
        return dict(pool.imap_unordered(_decode, settings))


# ---------------------------------------------------------------- main

def write_pred(path, names, refs, hyps, genders):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "gender", "reference", "hypothesis", "cer"])
        for name, r, h in zip(names, refs, hyps):
            w.writerow([name, genders[name], r, h, f"{cer([r], [h]):.4f}" if normalize_for_cer(r) else ""])


def summary_row(model, names, refs, hyps, genders):
    row = {"model": model, "test_set": "fleurs_test", "n": len(names), "cer": cer(refs, hyps)}
    for g in ("male", "female"):
        idx = [i for i, nm in enumerate(names) if genders[nm] == g]
        row[f"cer_{g}"] = cer([refs[i] for i in idx], [hyps[i] for i in idx])
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    start = time.time()
    blank, chars = load_vocab()
    dev_refs, test_refs = read_fleurs("dev"), read_fleurs("test")
    dev_names = list(np.load(f"{XLSR}/logprobs_dev.npz").files)
    test_names = list(np.load(f"{XLSR}/logprobs_test.npz").files)
    texts = training_texts()
    print(f"language model text: {len(texts)} training transcripts, {sum(map(len, texts)):,} characters")
    overlap = {normalize_for_cer(t) for t in texts} & {normalize_for_cer(dev_refs[n]) for n in dev_names}
    overlap_t = {normalize_for_cer(t) for t in texts} & {normalize_for_cer(test_refs[n]) for n in test_names}
    print(f"leakage check: {len(overlap)} dev and {len(overlap_t)} test sentences appear in the LM text")
    for n in ORDERS:
        lm = CharNgramLM(texts, n, K)
        print(f"  {n}-gram LM perplexity on dev transcripts: {lm.perplexity([dev_refs[x] for x in dev_names]):.2f}")

    # sanity check: greedy decoding of the saved probabilities must give XLSR's original test result
    pred = {r["path"]: r for r in csv.DictReader(open(f"{XLSR}/pred_xlsr53_fleurs+slr42_fleurs_test.csv",
                                                       encoding="utf-8"))}
    assert set(pred) == set(test_names), "the saved probabilities and predictions cover different clips"
    test_names = list(pred)  # same row order as the other prediction files
    genders = {n: pred[n]["gender"] for n in test_names}
    z = np.load(f"{XLSR}/logprobs_test.npz")
    test_greedy = [greedy(z[n].astype(np.float32), blank, chars) for n in test_names]
    refs = [test_refs[n] for n in test_names]
    assert all(clean_text(pred[n]["reference"]) == test_refs[n] for n in test_names), "test references differ"
    same = sum(normalize_for_cer(h) == normalize_for_cer(pred[n]["hypothesis"]) for n, h in zip(test_names, test_greedy))
    print(f"greedy decoding reproduces XLSR's saved output on {same} of {len(test_names)} test clips; "
          f"test CER {cer(refs, test_greedy):.4f} (saved result: "
          f"{cer(refs, [pred[n]['hypothesis'] for n in test_names]):.4f})")

    # 1) alpha x beta on dev, notebook 02's LM (4-gram), beam 16
    dev_ref_list = [dev_refs[n] for n in dev_names]
    grid = []

    def score(n, results):
        for (alpha, beta, beam), hyps in results.items():
            c = cer(dev_ref_list, [hyps[x] for x in dev_names])
            grid.append({"order": n, "alpha": alpha, "beta": beta, "beam": beam, "dev_cer": round(c, 4)})
            print(f"  dev: {n}-gram alpha {alpha} beta {beta} beam {beam}: CER {c:.4f}")

    score(4, decode_many("dev", 4, list(itertools.product(ALPHAS, BETAS, [16]))))
    best = min(grid, key=lambda g: g["dev_cer"])
    # 2) n-gram order and beam size at the best alpha/beta
    for n in ORDERS:
        settings = [(best["alpha"], best["beta"], b) for b in BEAMS if not (n == 4 and b == 16)]
        score(n, decode_many("dev", n, settings))
    best = min(grid, key=lambda g: g["dev_cer"])
    no_lm = min((g for g in grid if g["alpha"] == 0.0), key=lambda g: g["dev_cer"])
    with open(f"{OUT}/dev_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    greedy_dev = cer(dev_ref_list, [greedy(np.load(f"{XLSR}/logprobs_dev.npz")[n].astype(np.float32), blank, chars)
                                    for n in dev_names])
    print(f"\ndev CER: greedy {greedy_dev:.4f} | beam, no LM {no_lm['dev_cer']:.4f} | best with LM {best['dev_cer']:.4f}"
          f" ({best['order']}-gram, alpha {best['alpha']}, beta {best['beta']}, beam {best['beam']})")

    # 3) test, scored once per decoder with the settings chosen on dev
    beam_hyps = decode_many("test", 4, [(0.0, no_lm["beta"], no_lm["beam"])], workers=1)
    lm_hyps = decode_many("test", best["order"], [(best["alpha"], best["beta"], best["beam"])])
    beam_hyps = list(beam_hyps.values())[0]
    lm_hyps = list(lm_hyps.values())[0]
    rows = [summary_row("xlsr53 greedy (original)", test_names, refs, test_greedy, genders),
            summary_row("xlsr53 beam search, no LM", test_names, refs, [beam_hyps[n] for n in test_names], genders),
            summary_row(f"xlsr53 beam search + {best['order']}-gram LM", test_names, refs,
                        [lm_hyps[n] for n in test_names], genders)]
    write_pred(f"{OUT}/pred_xlsr53_beam_fleurs_test.csv", test_names, refs, [beam_hyps[n] for n in test_names], genders)
    write_pred(f"{OUT}/pred_xlsr53+lm_fleurs_test.csv", test_names, refs, [lm_hyps[n] for n in test_names], genders)
    with open(f"{OUT}/cer_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump({"chosen_on": "FLEURS dev", "lm": f"character {best['order']}-gram, add-k k={K}",
               "lm_text": "FLEURS train + SLR42 transcripts only", "alpha": best["alpha"], "beta": best["beta"],
               "beam": best["beam"], "no_lm_beam": no_lm["beam"], "no_lm_beta": no_lm["beta"],
               "dev_cer": {"greedy": round(greedy_dev, 4), "beam_no_lm": no_lm["dev_cer"], "beam_lm": best["dev_cer"]}},
              open(f"{OUT}/settings.json", "w"), indent=2)
    print("\n" + open(f"{OUT}/cer_summary.csv").read())
    print(f"took {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
