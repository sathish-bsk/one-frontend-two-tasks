"""Step 2: compare voice-match scoring methods on the AMI embeddings from extract.py.

    .venv-spk/bin/python -m speaker_id_eval.evaluate [--reps 50] [--k 10]

Protocol (mirrors how Memoir builds and uses profiles):
- AMI test set = 4 series x 4 meetings; the same 4 people speak in every meeting of a series (16 people).
- Leave one meeting out: for the held-out meeting of a series, every person's profile holds K stored samples
  (one embedding each) drawn from their OTHER meetings, so queries never share a meeting with their profile.
  People from other series draw samples from all their meetings.
- Each stored sample is taken in a condition drawn from the scenario's enrolment set (mixed environments).
- Query = one embedding of a >=5 s segment from the held-out meeting, in the scenario's query condition.
- A query is scored against all 16 profiles; the best profile is accepted if its score >= 0.70 (Memoir's threshold).
  Outcome: correct (right person accepted), false match (wrong person accepted), or miss (nobody accepted).
- Verification view: every (query, profile) pair is a target (same person) or impostor trial -> EER,
  false-accept and false-reject rates at 0.70.
- Repeated with fresh random profiles (--reps). 95 % CIs: bootstrap over the 16 people (cluster bootstrap).

Scenarios:
  mixed      enrol {headset, farfield, noisy}   query each of the three conditions
  new_env    enrol {headset, noisy}             query farfield  (a recording setup the profile has never seen:
                                                                 the situation of the Memoir case)
  matched    enrol {headset}                    query headset   (control)

Scoring methods (sample weight w = max(0.1, quality(duration)), Memoir's duration-based quality):
  wavg      weighted average of cosines                      (Memoir's original)
  max       max(wavg, best single cosine)                    (Memoir's fix)
  best      best single cosine
  centroid  cosine to the mean of the (unit-normalised) samples
  top3      mean of the 3 highest cosines
Outputs: speaker_id_eval/out/results.csv (+ results.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
THRESH, MIN_SEC = 0.70, 5.0
METHODS = ["wavg", "max", "best", "centroid", "top3"]
SCENARIOS = {"mixed": (["headset", "farfield", "noisy"], ["headset", "farfield", "noisy"]),
             "new_env": (["headset", "noisy"], ["farfield"]),
             "matched": (["headset"], ["headset"])}


def quality(d: np.ndarray) -> np.ndarray:
    """Memoir's duration-based sample quality (0-5); weight floor 0.1."""
    q = np.where(d < MIN_SEC, d / MIN_SEC, np.minimum(5.0, 1.0 + (d - MIN_SEC) / 15.0))
    return np.maximum(0.1, q)


def profile_scores(q: np.ndarray, samples: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """q: (n, D) unit queries; samples: (K, D) unit stored samples; w: (K,). Returns method -> (n,) scores."""
    cos = q @ samples.T                                   # (n, K)
    wavg = cos @ w / w.sum()
    best = cos.max(1)
    c = samples.mean(0)
    c /= np.linalg.norm(c)
    top = np.sort(cos, 1)[:, -min(3, cos.shape[1]):].mean(1)
    return {"wavg": wavg, "max": np.maximum(wavg, best), "best": best, "centroid": q @ c, "top3": top}


def eer(tar: np.ndarray, imp: np.ndarray) -> float:
    ts = np.sort(np.concatenate([tar, imp]))
    frr = np.searchsorted(np.sort(tar), ts, side="left") / len(tar)
    far = 1 - np.searchsorted(np.sort(imp), ts, side="left") / len(imp)
    i = np.argmin(np.abs(frr - far))
    return float((frr[i] + far[i]) / 2)


def run(meta: pd.DataFrame, emb: np.ndarray, reps: int, k: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    people = sorted(meta["global_speaker"].unique())
    # index: (person, meeting, condition) -> row indices
    idx = {key: g.index.to_numpy() for key, g in meta.groupby(["global_speaker", "meeting", "condition"])}
    meetings_of = meta.groupby("global_speaker")["meeting"].unique().to_dict()
    recs = []  # one record per (rep, scenario, query condition, query, method)
    trials = []  # verification trials
    for rep in range(reps):
        for scen, (enrol_c, query_c) in SCENARIOS.items():
            for held in sorted(meta["meeting"].unique()):
                series = held[:-1]
                profiles = {}
                for p in people:
                    pool_meetings = [m for m in meetings_of[p] if m != held]
                    cand = [(m, c) for m in pool_meetings for c in enrol_c if (p, m, c) in idx]
                    if not cand:  # no stored speech for this person outside the held-out meeting
                        continue
                    # draw K (segment, condition) samples: pick condition at random, then a segment from it
                    picks = []
                    for _ in range(k):
                        m, c = cand[rng.integers(len(cand))]
                        picks.append(rng.choice(idx[(p, m, c)]))
                    s = emb[picks]
                    profiles[p] = (s, quality(meta.loc[picks, "dur"].to_numpy()))
                for qc in query_c:
                    qrows = meta.index[(meta["meeting"] == held) & (meta["condition"] == qc)].to_numpy()
                    if len(qrows) == 0:
                        continue
                    qv = emb[qrows]
                    truth = meta.loc[qrows, "global_speaker"].to_numpy()
                    sc = {mth: np.zeros((len(qrows), len(people))) for mth in METHODS}
                    for j, p in enumerate(people):
                        if p not in profiles:
                            for mth in METHODS:
                                sc[mth][:, j] = -1.0  # no profile -> can never be accepted
                            continue
                        for mth, v in profile_scores(qv, *profiles[p]).items():
                            sc[mth][:, j] = v
                    pidx = np.array([people.index(t) for t in truth])
                    for mth in METHODS:
                        S = sc[mth]
                        top = S.argmax(1)
                        acc = S[np.arange(len(top)), top] >= THRESH
                        out = np.where(~acc, "miss", np.where(top == pidx, "correct", "false"))
                        for t, o in zip(truth, out):
                            recs.append((rep, scen, qc, mth, t, o))
                        tar = S[np.arange(len(pidx)), pidx]
                        mask = np.ones_like(S, bool)
                        mask[np.arange(len(pidx)), pidx] = False
                        trials.append((rep, scen, qc, mth, tar, S[mask], series))
    R = pd.DataFrame(recs, columns=["rep", "scenario", "query_cond", "method", "person", "outcome"])
    return R, trials


def summarise(R: pd.DataFrame, trials, boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (scen, qc), g in R.groupby(["scenario", "query_cond"]):
        # per-person outcome rates per method (cluster = person)
        per = (g.assign(v=1).pivot_table(index=["method", "person"], columns="outcome", values="v",
                                          aggfunc="sum", fill_value=0))
        for c in ("correct", "false", "miss"):
            if c not in per:
                per[c] = 0
        per = per.div(per.sum(1), axis=0)
        persons = per.index.get_level_values("person").unique().to_numpy()
        base = per.xs("wavg", level="method")
        for mth in METHODS:
            pm = per.xs(mth, level="method")
            t = [x for x in trials if x[1] == scen and x[2] == qc and x[3] == mth]
            tar = np.concatenate([x[4] for x in t])
            imp = np.concatenate([x[5] for x in t])
            row = {"scenario": scen, "query_cond": qc, "method": mth,
                   "correct": pm["correct"].mean(), "false_match": pm["false"].mean(), "miss": pm["miss"].mean(),
                   "eer": eer(tar, imp), "far@0.70": float((imp >= THRESH).mean()),
                   "frr@0.70": float((tar < THRESH).mean())}
            bs_c, bs_f, bs_dc, bs_df = [], [], [], []
            for _ in range(boot):
                s = rng.choice(persons, len(persons))
                bs_c.append(pm.loc[s, "correct"].mean()); bs_f.append(pm.loc[s, "false"].mean())
                bs_dc.append((pm.loc[s, "correct"] - base.loc[s, "correct"]).mean())
                bs_df.append((pm.loc[s, "false"] - base.loc[s, "false"]).mean())
            q = lambda a: np.percentile(a, [2.5, 97.5])
            row.update({"correct_lo": q(bs_c)[0], "correct_hi": q(bs_c)[1],
                        "false_lo": q(bs_f)[0], "false_hi": q(bs_f)[1],
                        "d_correct_vs_wavg": (pm["correct"] - base["correct"]).mean(),
                        "d_correct_lo": q(bs_dc)[0], "d_correct_hi": q(bs_dc)[1],
                        "d_false_vs_wavg": (pm["false"] - base["false"]).mean(),
                        "d_false_lo": q(bs_df)[0], "d_false_hi": q(bs_df)[1],
                        "n_queries": int((g["method"] == mth).sum())})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--k", type=int, default=10, help="stored samples per profile (Memoir case: 10)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    meta = pd.read_csv(OUT / "segments.csv")
    emb = np.load(OUT / "embeddings.npz")["emb"].astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    R, trials = run(meta, emb, args.reps, args.k, args.seed)
    S = summarise(R, trials, args.boot, args.seed)
    S.to_csv(OUT / f"results_k{args.k}.csv", index=False, float_format="%.4f")
    show = S[["scenario", "query_cond", "method", "correct", "false_match", "miss", "eer", "far@0.70",
              "d_correct_vs_wavg", "d_correct_lo", "d_correct_hi", "d_false_vs_wavg", "d_false_lo", "d_false_hi"]]
    (OUT / f"results_k{args.k}.md").write_text(show.to_markdown(index=False, floatfmt=".3f"))
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
