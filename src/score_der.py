"""Step 6b (env: main): DER split into missed speech, false alarm and speaker confusion.

    python -m src.score_der
    python -m src.score_der --system sortformer     # second system: rttm_sortformer/ -> der_sortformer.csv

References: only_words RTTMs and UEMs from pyannote/AMI-diarization-setup (test split).
Hypotheses: <results>/rttm/<condition>_<snr>/<meeting>.rttm

Collars: the config lists collars in the usual md-eval sense (+-c seconds around each reference
boundary). pyannote's `collar` argument is the TOTAL width, so it is passed as 2*c.
collar 0 is pyannote's standard; collar 0.25 (+-0.25 s) is the classic NIST setting.

Outputs: <results>/der.csv           corpus-level rates per condition x SNR x collar, CI over meetings,
                                     paired difference vs raw
         <results>/der_meetings.csv  per-meeting components and estimated speaker counts
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import soundfile as sf
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

from src.common import AUDIO_EXT, REPO, audio_dir, base_parser, load_config, log, p, snr_label

MIN_UNITS = 5  # fewer meetings than this: no confidence interval or significance claim
KEYS = {"missed detection": "missed", "false alarm": "false_alarm", "confusion": "confusion", "total": "total"}


def load_rttm(path) -> Annotation:
    ann = Annotation(uri=path.stem)
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            start, dur = float(f[3]), float(f[4])
            ann[Segment(start, start + dur), len(ann)] = f[7]
    return ann


def load_uem(path, max_end: float) -> Timeline:
    """UEM clipped to the audio actually scored (matters only for cropped smoke-test meetings)."""
    segs = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) >= 4:
            s, e = float(f[2]), min(float(f[3]), max_end)
            if e > s:
                segs.append(Segment(s, e))
    return Timeline(segs, uri=path.stem)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--system", default="pyannote", help="pyannote (rttm/, der.csv) or e.g. sortformer "
                    "(rttm_sortformer/, der_sortformer.csv)")
    args = ap.parse_args()
    sfx = "" if args.system == "pyannote" else f"_{args.system}"
    cfg = load_config(args.config)
    res = p(cfg, "results")
    setup = REPO / cfg["ami"]["setup_dir"]
    B, seed, alpha = cfg["bootstrap"]["n"], cfg["seed"], 1 - cfg["bootstrap"]["ci"]

    rows = []
    for hyp_dir in sorted((res / f"rttm{sfx}").glob("*_*")):
        cond, snr = hyp_dir.name.rsplit("_", 1)
        for hyp_f in sorted(hyp_dir.glob("*.rttm")):
            m = hyp_f.stem
            ref = load_rttm(setup / "only_words" / "rttms" / "test" / f"{m}.rttm")
            dur = sf.info(str(audio_dir(cfg, "ami", "clean", "raw") / f"{m}{AUDIO_EXT}")).duration
            uem = load_uem(setup / "uems" / "test" / f"{m}.uem", dur)
            hyp = load_rttm(hyp_f)
            for c in cfg["ami"]["collars"]:
                metric = DiarizationErrorRate(collar=2 * c, skip_overlap=False)
                d = metric(ref, hyp, uem=uem, detailed=True)
                rows.append({"condition": cond, "snr": snr, "collar": c, "meeting": m,
                             **{v: d[k] for k, v in KEYS.items()},
                             "ref_speakers": len(ref.crop(uem).labels()), "hyp_speakers": len(hyp.labels())})
    if not rows:
        raise SystemExit(f"no RTTMs under {res / f'rttm{sfx}'}")
    mt = pd.DataFrame(rows)
    mt.to_csv(res / f"der{sfx}_meetings.csv", index=False, float_format="%.4f")

    out = []
    for (snr, c), g in mt.groupby(["snr", "collar"]):
        raw = g[g["condition"] == "raw"].set_index("meeting")
        for cond, d in g.groupby("condition"):
            d = d.set_index("meeting").sort_index()
            err = (d["missed"] + d["false_alarm"] + d["confusion"]).to_numpy()
            tot = d["total"].to_numpy()
            idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
            boot = err[idx].sum(1) / tot[idx].sum(1)
            row = {"condition": cond, "snr": snr, "collar": c, "n_meetings": len(d),
                   "der": err.sum() / tot.sum(),
                   "der_lo": np.percentile(boot, 100 * alpha / 2), "der_hi": np.percentile(boot, 100 * (1 - alpha / 2)),
                   "missed": d["missed"].sum() / tot.sum(), "false_alarm": d["false_alarm"].sum() / tot.sum(),
                   "confusion": d["confusion"].sum() / tot.sum(),
                   "spk_count_abs_err": float((d["hyp_speakers"] - d["ref_speakers"]).abs().mean())}
            if len(d) < MIN_UNITS:  # a bootstrap over 1 meeting has zero width: report no CI and no test
                row["der_lo"] = row["der_hi"] = np.nan
            elif cond != "raw" and set(d.index) <= set(raw.index):
                r = raw.loc[d.index]
                rerr = (r["missed"] + r["false_alarm"] + r["confusion"]).to_numpy()
                delta = boot - rerr[idx].sum(1) / tot[idx].sum(1)
                row["delta_vs_raw"] = row["der"] - rerr.sum() / tot.sum()
                row["delta_lo"], row["delta_hi"] = np.percentile(delta, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                row["significant"] = bool(row["delta_lo"] > 0 or row["delta_hi"] < 0)
            out.append(row)
    der = pd.DataFrame(out).sort_values(["collar", "snr", "condition"])
    der.to_csv(res / f"der{sfx}.csv", index=False, float_format="%.5f")
    show = der[["condition", "snr", "collar", "n_meetings", "der", "missed", "false_alarm", "confusion"]].copy()
    for k in ["der", "missed", "false_alarm", "confusion"]:
        show[k] = (100 * show[k]).round(2)
    print(show.to_string(index=False))
    log(f"wrote {res / f'der{sfx}.csv'} and der{sfx}_meetings.csv")


if __name__ == "__main__":
    main()
