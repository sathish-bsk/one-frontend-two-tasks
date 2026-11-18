"""Robustness check (no GPU): is the WER ranking driven by a few runaway (hallucinated) transcripts?

    python -m src.wer_capped

Reads <results>/wer_utts.csv and writes <results>/wer_capped.csv with, per model x condition x SNR:
  wer         corpus WER as in Table 1
  wer_capped  the same with each utterance's errors capped at its reference length (utterance WER <= 100%)
  n_runaway   utterances with more insertions than reference words (likely repetition loops)
Standard library only, so it runs in any env.
"""
from __future__ import annotations

import csv
import collections
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"


def main():
    acc = collections.defaultdict(lambda: [0, 0, 0, 0])  # ref words, errors, capped errors, runaway utts
    with (RES / "wer_utts.csv").open() as f:
        for r in csv.DictReader(f):
            ref, err, ins = int(r["ref_words"]), int(r["word_err"]), int(r["ins"])
            a = acc[(r["model"], r["condition"], r["snr"])]
            a[0] += ref; a[1] += err; a[2] += min(err, ref); a[3] += ins > ref
    out = RES / "wer_capped.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "snr", "wer", "wer_capped", "n_runaway"])
        for (m, c, s), (ref, err, cap, n) in sorted(acc.items()):
            w.writerow([m, c, s, f"{err / ref:.5f}", f"{cap / ref:.5f}", n])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
