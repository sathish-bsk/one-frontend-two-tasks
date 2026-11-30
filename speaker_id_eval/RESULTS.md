# Voice-match scoring test: results (15 Nov 2026)

Memoir is my meeting-intelligence system (https://github.com/sathish-bsk/memoir-meeting-intelligence). Its speaker
profiles match a new voice against stored samples; this side study tests the scoring change I made there.

Data: AMI test set, 16 people in 4 meeting series. 1,060 segments of ≥5 s × 3 conditions = 3,180 ECAPA-TDNN embeddings.
Profiles hold 10 stored samples per person from their other meetings; 50 repetitions; 95 % CIs = bootstrap over the
16 people. Full tables: `out/results_k10.csv` (fixed 0.70 threshold), `out/fair_k10.csv` (equal false-accept rate).

## 1. Memoir's fix is mathematically the same as "best single sample"

The best single cosine is always ≥ any weighted average of the same cosines, so max(wavg, best) = best for every
query. The two rows are identical in every table.

## 2. At Memoir's fixed 0.70 threshold, the fix raises correct matches a lot, with almost no false matches

| Scenario (profile → query) | Weighted average (old) | max(wavg, best) (fix) | Difference [95 % CI] | False matches (fix) |
|---|---|---|---|---|
| Matched: headset → headset | 44.9 % | 79.1 % | +34.2 [26.7, 42.3] | 0.1 % |
| Mixed mics → headset | 12.1 % | 71.5 % | +59.4 [49.2, 68.7] | 0.0 % |
| Mixed mics → far-field | 7.3 % | 54.4 % | +47.1 [37.5, 56.5] | 0.0 % |
| Mixed mics → noisy | 7.8 % | 51.4 % | +43.5 [34.2, 52.3] | 0.2 % |
| **New setup: headset + noisy → far-field** (the Memoir case) | **4.6 %** | **45.0 %** | **+40.4 [29.4, 51.8]** | **0.0 %** |

"Correct" = the right person was the top match and scored ≥ 0.70. The remainder are misses (nobody accepted).

## 3. But at an equal false-accept rate, the old averaging separates people slightly better

Each method gets its own threshold, set so that 1 % of wrong-person pairs pass:

| Scenario | wavg | max = best | centroid |
|---|---|---|---|
| New setup → far-field: genuine pairs passing | 93.1 % (threshold 0.28) | 90.4 % (threshold 0.46) | **94.0 %** (threshold 0.36) |
| Mixed → headset | 95.4 % | 94.0 % | **96.5 %** |
| EER, new setup | 3.9 % | 4.2 % | **3.6 %** |

Mean genuine scores: wavg 0.51–0.65, best 0.65–0.76. Mean impostor scores: wavg 0.06–0.08, best 0.15–0.18.

## What this means

- The fix works at 0.70 because it **raises all scores**, so more genuine matches clear the bar. Genuine weighted-average
  scores sit around 0.5–0.65 on this audio, so **the 0.70 threshold was too strict for averaged ECAPA scores**.
- Judged at equal false-accept rates, weighted average and centroid scoring rank people as well as, or slightly better
  than, best-sample scoring. The real fix is **calibrating the threshold** (or using centroid scoring), not taking the max.
- Even with the fix, 45–55 % of queries are still unmatched at 0.70 when microphones differ, which points to the same
  threshold problem.

## Caveats

AMI is in-person meeting audio, not Memoir's online-meeting audio (codecs, laptop mics). Noise in "noisy" is
synthetic. There are only 16 people. Queries are single segments, while Memoir used each speaker's longest segment. The
one-to-one assignment step is not modelled. Results describe ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb) only.

## How to run

Needs a Python environment with speechbrain 1.0.3, torch/torchaudio 2.2.2, numpy, pandas and soundfile, and the AMI audio in
`data/raw/amicorpus` (downloaded by the main pipeline, see the top-level README).

```bash
python -m speaker_id_eval.extract     # step 1: ECAPA-TDNN embeddings for AMI test segments
python -m speaker_id_eval.evaluate    # step 2: compare scoring methods at the 0.70 threshold
python -m speaker_id_eval.fair        # step 3: compare methods at an equal false-accept rate
```
