"""Step 3: fairness check. Compare methods at the SAME false-accept rate instead of the same 0.70 threshold.

A fixed threshold favours methods whose scores are simply higher (best >= weighted average always). Here each
method gets its own threshold, set so that 1 % of impostor trials (wrong-person pairs) pass; we then report the
share of genuine trials that pass (TPR@FAR=1 %) and the threshold that achieves it. Also: mean genuine score.
    .venv-spk/bin/python -m speaker_id_eval.fair
"""
import numpy as np, pandas as pd
from speaker_id_eval.evaluate import OUT, run, METHODS
meta = pd.read_csv(OUT / "segments.csv")
emb = np.load(OUT / "embeddings.npz")["emb"].astype(np.float64)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
_, trials = run(meta, emb, reps=20, k=10, seed=1234)
rows = []
for scen, qc in sorted({(t[1], t[2]) for t in trials}):
    for m in METHODS:
        t = [x for x in trials if x[1] == scen and x[2] == qc and x[3] == m]
        tar = np.concatenate([x[4] for x in t]); imp = np.concatenate([x[5] for x in t])
        thr = float(np.quantile(imp, 0.99))
        rows.append({"scenario": scen, "query_cond": qc, "method": m, "mean_genuine": tar.mean(),
                     "mean_impostor": imp.mean(), "thr@far1%": thr, "tpr@far1%": float((tar >= thr).mean()),
                     "tpr@0.70": float((tar >= 0.70).mean())})
df = pd.DataFrame(rows)
df.to_csv(OUT / "fair_k10.csv", index=False, float_format="%.4f")
print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
