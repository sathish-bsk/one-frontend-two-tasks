"""Paired significance tests vs raw, with clustered resampling and Holm correction (used for every table marker).

Run:  .venv-paper/bin/python scripts/significance.py        (needs numpy; reads only results/*.csv)

Why this file exists: the per-run scoring (src/score_wer.py, src/score_der.py) tests each comparison on its own,
resampling utterances. For the paper we instead
  - resample the independent units: speakers for Svarah WER (speaker proxy from data/svarah_subset.csv),
    meetings for AMI WER and for DER;
  - correct for multiple comparisons with Holm's method inside five families of tests:
      wer-svarah       Svarah WER, Whisper large-v3 and Parakeet (all front-ends, blends and blend sweep)
      wer-svarah-small Svarah WER, Whisper large-v3-turbo and small
      wer-ami          AMI WER (far-field), both ASR models
      der              DER, pyannote and Sortformer (all front-ends, blends and blend sweep)
      der-split        pyannote DER with enhanced audio given to one stage only
    Every comparison belongs to exactly one family, so a cell shown in two tables always has the same marker.
Paired bootstrap: B = 10,000 resamples of units; delta = (errors_enh - errors_raw) / reference size on the same
resampled units; two-sided p = 2 * min(P(delta <= 0), P(delta >= 0)), floored at 1/B. Significant: Holm p < 0.05.

Outputs: results/significance.csv (one row per comparison) and results/significance_accent.csv (DFN3 vs raw at
0 dB per first-language group, speakers resampled, Holm over the 38 group tests).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED, ALPHA = 10_000, 1234, 0.05
RES = Path(__file__).resolve().parents[1] / "results"
rng = np.random.default_rng(SEED)


def paired_p(e_enh, e_raw, size, units):
    """Cluster paired bootstrap. e_enh/e_raw/size: per item; units: cluster label per item."""
    groups = defaultdict(list)
    for i, u in enumerate(units):
        groups[u].append(i)
    idx = list(groups.values())
    E = np.array([e_enh[i].sum() for i in idx])
    R = np.array([e_raw[i].sum() for i in idx])
    T = np.array([size[i].sum() for i in idx])
    draw = rng.integers(0, len(idx), (B, len(idx)))
    d = (E[draw].sum(1) - R[draw].sum(1)) / T[draw].sum(1)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return max(p, 1 / B), (E.sum() - R.sum()) / T.sum()


def holm(ps):
    order, m, adj, run = np.argsort(ps), len(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def wer_items(name):
    """{(model, condition, snr): {utt_id: (word_err, ref_words, unit)}}; unit = speaker (Svarah) or meeting (AMI)."""
    out = defaultdict(dict)
    for r in csv.DictReader(open(RES / name)):
        out[(r["model"], r["condition"], r["snr"])][r["utt_id"]] = (int(r["word_err"]), int(r["ref_words"]),
                                                                     r["speaker_id"], r.get("native_language", ""))
    return out


def wer_tests(items, task, family_of):
    rows = []
    for (m, c, s), d in sorted(items.items()):
        if c == "raw" or (m, "raw", s) not in items:
            continue
        raw = items[(m, "raw", s)]
        ids = [u for u in d if u in raw]
        p, delta = paired_p(np.array([d[u][0] for u in ids], float), np.array([raw[u][0] for u in ids], float),
                            np.array([d[u][1] for u in ids], float), [d[u][2] for u in ids])
        rows.append(dict(family=family_of(m), task=task, system=m, condition=c, snr=s, n_units=len({d[u][2] for u in ids}),
                         delta=delta, p=p))
    return rows


def der_tests(fname, system):
    items = defaultdict(dict)
    for r in csv.DictReader(open(RES / fname)):
        if float(r["collar"]) == 0:
            err = float(r["missed"]) + float(r["false_alarm"]) + float(r["confusion"])
            items[(r["condition"], r["snr"])][r["meeting"]] = (err, float(r["total"]))
    rows = []
    for (c, s), d in sorted(items.items()):
        if c == "raw" or ("raw", s) not in items:
            continue
        raw = items[("raw", s)]
        ids = [u for u in d if u in raw]
        p, delta = paired_p(np.array([d[u][0] for u in ids]), np.array([raw[u][0] for u in ids]),
                            np.array([d[u][1] for u in ids]), ids)
        rows.append(dict(family="der-split" if "only" in c else "der", task="der", system=system, condition=c, snr=s,
                         n_units=len(ids), delta=delta, p=p))
    return rows


def finish(rows):
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r["family"]].append(i)
    for ix in fam.values():
        for i, a in zip(ix, holm(np.array([rows[i]["p"] for i in ix]))):
            rows[i]["p_holm"] = a
    for r in rows:
        r["significant"] = r["p_holm"] < ALPHA
        r["delta"] = round(r["delta"], 6)
    return rows


def write(rows, name):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/{name}: {len(rows)} tests, {sum(r['significant'] for r in rows)} significant")


svarah = wer_items("wer_utts.csv")
rows = wer_tests(svarah, "wer-svarah", lambda m: "wer-svarah-small" if m in ("large-v3-turbo", "small") else "wer-svarah")
rows += wer_tests(wer_items("wer_ami_utts.csv"), "wer-ami", lambda m: "wer-ami")
rows += der_tests("der_meetings.csv", "pyannote") + der_tests("der_sortformer_meetings.csv", "sortformer")
write(finish(rows), "significance.csv")

# Per first-language group: DFN3 vs raw at 0 dB (Section 4.1 sentence). Speakers resampled within each group.
acc = []
for m in ("large-v3", "parakeet-tdt-0.6b-v2"):
    enh, raw = svarah[(m, "dfn", "0db")], svarah[(m, "raw", "0db")]
    for lang in sorted({v[3] for v in raw.values()}):
        ids = [u for u in enh if u in raw and raw[u][3] == lang]
        p, delta = paired_p(np.array([enh[u][0] for u in ids], float), np.array([raw[u][0] for u in ids], float),
                            np.array([enh[u][1] for u in ids], float), [enh[u][2] for u in ids])
        acc.append(dict(family="wer-accent", task="wer-svarah", system=m, condition="dfn", snr="0db", language=lang,
                        n_units=len({enh[u][2] for u in ids}), delta=delta, p=p))
write(finish(acc), "significance_accent.csv")
