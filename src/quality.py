"""Extra step: signal-quality metrics for every front-end (does the enhanced audio *sound* better?).

    python -m src.quality --corpus svarah       # per utterance, every SNR x condition
    python -m src.quality --corpus ami          # per meeting, every SNR x condition

Runs on CPU in its own venv (.venv-quality: numpy, soundfile, pesq, pystoi, onnxruntime, ...).

Svarah (the clean original is the reference):
  pesq        wide-band PESQ (ITU-T P.862.2), reference = clean utterance
  stoi        short-time objective intelligibility (Taal et al., 2011)
  si_sdr      scale-invariant SDR in dB (Le Roux et al., 2019)
  sir, sar    the output split into target speech + leftover noise + artefacts by orthogonal projection
              onto [clean speech, added noise] (Iwamoto et al., Interspeech 2022):
                  y = a*s + b*n + e_art
              sir = 10 log10(|a s|^2 / |b n|^2)   (how much noise is left; NaN for clean input)
              sar = 10 log10(|a s|^2 / |e_art|^2) (how much new distortion was added)
              NOTE: this `sar` is a speech-only variant; the standard SAR (Vincent et al.) is
              (|a s + b n|^2 / |e_art|^2) = sar + 10 log10(1 + 10^(-sir/10)); paper/make_tables.py reports that.
  dnsmos_*    DNSMOS P.835 SIG / BAK / OVRL (Reddy et al., ICASSP 2022), no reference needed
AMI (meetings; the headset mix is the reference for the noisy mixtures, nothing for sdm):
  dnsmos_*    mean over non-overlapping 9.01 s windows
  si_sdr, sir, sar, stoi   for the mixed SNRs only
  att_*       level of the output relative to the input inside reference speech turns
              (median dB change and share of turns attenuated by more than 10 dB) - shows whether the
              front-end removes quiet speech, the usual cause of missed speech in diarization

The noise part of a mixture is recovered exactly from the mix log: x = L*k*(s + g*n), so
noise_part = x - L*k*s with L = level gain, k = peak scale. Enhanced outputs are lag-aligned to the
clean reference (searched +-MAX_LAG samples) before the reference-based metrics; the lag is saved.

Outputs:
  <results>/quality/quality_<corpus>_items.csv   one row per item x snr x condition
  <results>/quality_<corpus>.csv                 means with 95% bootstrap CIs per snr x condition
"""
from __future__ import annotations

import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate

from src.common import REPO, audio_dir, base_parser, is_mixed, list_audio, load_config, log, p, read_audio, snr_label

SR = 16000
MAX_LAG = 800                         # 50 ms
DNSMOS_MODEL = REPO / "models" / "dnsmos" / "sig_bak_ovr.onnx"
DNSMOS_LEN = 9.01                     # seconds, from the official dnsmos_local.py
# polynomial calibration for the non-personalised P.835 model (official dnsmos_local.py)
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
N_BOOT = 1000

_sess = None
_CTX: dict = {}   # cfg, mixlog, conds: set in main() before the worker pool forks


def dnsmos_session():
    global _sess
    if _sess is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        _sess = ort.InferenceSession(str(DNSMOS_MODEL), so, providers=["CPUExecutionProvider"])
    return _sess


def dnsmos(x: np.ndarray, hop_s: float = 1.0) -> tuple[float, float, float]:
    """Official recipe: tile short clips to 9.01 s, score 9.01 s windows every hop_s, average."""
    n = int(DNSMOS_LEN * SR)
    if not len(x) or not np.any(x):
        return (np.nan,) * 3
    while len(x) < n:
        x = np.append(x, x)
    hops = int(np.floor(len(x) / SR) - DNSMOS_LEN) + 1
    sess, out = dnsmos_session(), []
    for i in range(max(hops, 1)):
        seg = x[int(i * hop_s * SR): int(i * hop_s * SR) + n]
        if len(seg) < n:
            continue
        sig, bak, ovr = sess.run(None, {"input_1": seg[None, :].astype(np.float32)})[0][0]
        out.append((P_SIG(sig), P_BAK(bak), P_OVR(ovr)))
    if not out:
        return (np.nan,) * 3
    return tuple(float(v) for v in np.mean(out, axis=0))


def lag_samples(ref: np.ndarray, y: np.ndarray) -> int:
    """Lag of y relative to ref (positive = y is late), from the first 30 s."""
    n = min(len(ref), len(y), SR * 30)
    c = correlate(y[:n], ref[:n], mode="full", method="fft")
    w = c[n - 1 - MAX_LAG: n + MAX_LAG]
    return int(np.argmax(w)) - MAX_LAG


def shift(y: np.ndarray, lag: int, n: int) -> np.ndarray:
    """Undo a lag and return exactly n samples."""
    y = y[lag:] if lag > 0 else np.pad(y, (-lag, 0))
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def db(a: float, b: float) -> float:
    return float(10 * np.log10(a / b)) if a > 0 and b > 0 else np.nan


def si_sdr(s: np.ndarray, y: np.ndarray) -> float:
    s, y = s.astype(np.float64), y.astype(np.float64)
    a = np.dot(y, s) / max(np.dot(s, s), 1e-20)
    t = a * s
    return db(np.dot(t, t), np.dot(y - t, y - t))


def decompose(s: np.ndarray, n: np.ndarray | None, y: np.ndarray) -> tuple[float, float]:
    """(sir, sar) from projecting y onto span{s, n} (Iwamoto et al. 2022)."""
    s, y = s.astype(np.float64), y.astype(np.float64)
    basis = np.stack([s] if n is None else [s, n.astype(np.float64)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    t = coef[0] * s
    e_n = coef[1] * basis[:, 1] if n is not None else np.zeros_like(s)
    e_a = y - t - e_n
    sir = db(np.dot(t, t), np.dot(e_n, e_n)) if n is not None else np.nan
    return sir, db(np.dot(t, t), np.dot(e_a, e_a))


def ref_metrics(s: np.ndarray, n_part: np.ndarray | None, y: np.ndarray, short: bool) -> dict:
    from pystoi import stoi
    lag = lag_samples(s, y)
    y = shift(y, lag, len(s))
    sir, sar = decompose(s, n_part, y)
    row = {"lag": lag, "si_sdr": si_sdr(s, y), "sir": sir, "sar": sar, "stoi": float(stoi(s, y, SR, extended=False))}
    if short:
        from pesq import pesq
        try:
            row["pesq"] = float(pesq(SR, s, y, "wb"))
        except Exception:  # PESQ refuses clips with no detected speech
            row["pesq"] = np.nan
    return row


def mix_scale(mixlog: pd.DataFrame, uid: str, snr) -> float:
    r = mixlog.loc[(uid, int(snr))]
    return float(10 ** (r["level_gain_db"] / 20) * r["peak_scale"])


# ---------------------------------------------------------------- per item

def svarah_item(uid: str) -> list[dict]:
    cfg, mixlog, conds = _CTX["cfg"], _CTX["mixlog"], _CTX["conds"]
    s = read_audio(audio_dir(cfg, "svarah", "clean", "raw") / f"{uid}.wav")
    rows = []
    for snr in cfg["svarah"]["snrs"]:
        x = read_audio(audio_dir(cfg, "svarah", snr, "raw") / f"{uid}.wav")
        n_part = None
        if is_mixed(snr):
            n_part = x - mix_scale(mixlog, uid, snr) * s
        for cond in conds:
            f = audio_dir(cfg, "svarah", snr, cond) / f"{uid}.wav"
            if not f.exists():
                continue
            y = read_audio(f)
            row = {"utt_id": uid, "snr": snr_label(snr), "condition": cond}
            row.update(ref_metrics(s, n_part, y, short=True))
            if not _CTX.get("skip_dnsmos"):
                row["dnsmos_sig"], row["dnsmos_bak"], row["dnsmos_ovrl"] = dnsmos(y)
            rows.append(row)
    return rows


def turns(setup: Path, meeting: str) -> list[tuple[float, float]]:
    out = []
    for line in (setup / "only_words" / "rttms" / "test" / f"{meeting}.rttm").read_text().splitlines():
        f = line.split()
        if f and f[0] == "SPEAKER":
            out.append((float(f[3]), float(f[3]) + float(f[4])))
    return out


def attenuation(x: np.ndarray, y: np.ndarray, segs) -> tuple[float, float]:
    """Median dB change (y vs x) over speech turns, and share of turns down by more than 10 dB."""
    ch = []
    for a, b in segs:
        i, j = int(a * SR), int(b * SR)
        ex, ey = float(np.sum(x[i:j].astype(np.float64) ** 2)), float(np.sum(y[i:j].astype(np.float64) ** 2))
        if ex > 0 and j - i > SR * 0.2:
            ch.append(10 * np.log10(max(ey, 1e-20) / ex))
    ch = np.array(ch)
    return (float(np.median(ch)), float(np.mean(ch < -10))) if len(ch) else (np.nan, np.nan)


def ami_item(job) -> list[dict]:
    meeting, snr = job
    cfg, mixlog, conds = _CTX["cfg"], _CTX["mixlog"], _CTX["conds"]
    setup = REPO / cfg["ami"]["setup_dir"]
    x = read_audio(audio_dir(cfg, "ami", snr, "raw") / f"{meeting}.wav")
    s = n_part = None
    if is_mixed(snr):
        s = read_audio(audio_dir(cfg, "ami", "clean", "raw") / f"{meeting}.wav")
        n_part = x - mix_scale(mixlog, meeting, snr) * s
    segs = turns(setup, meeting)
    rows = []
    for cond in conds:
        f = audio_dir(cfg, "ami", snr, cond) / f"{meeting}.wav"
        if not f.exists():
            continue
        y = read_audio(f)
        row = {"meeting": meeting, "snr": snr_label(snr), "condition": cond}
        if s is not None:
            row.update(ref_metrics(s, n_part, y, short=False))
        yy = y if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
        row["att_median_db"], row["att_share_gt10db"] = attenuation(x, yy[:len(x)], segs)
        if not _CTX.get("skip_dnsmos"):
            row["dnsmos_sig"], row["dnsmos_bak"], row["dnsmos_ovrl"] = dnsmos(y, hop_s=DNSMOS_LEN)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- summary

def summarise(df: pd.DataFrame, key: str, seed: int) -> pd.DataFrame:
    metrics = [c for c in df.columns if c not in (key, "snr", "condition", "lag")]
    rng = np.random.default_rng(seed)
    out = []
    for (snr, cond), g in df.groupby(["snr", "condition"], sort=False):
        row = {"snr": snr, "condition": cond, "n": len(g), "lag_median": float(g["lag"].median()) if "lag" in g else np.nan}
        for m in metrics:
            v = g[m].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            row[m] = float(np.mean(v)) if len(v) else np.nan
            if len(v) > 1:
                boots = rng.choice(v, size=(N_BOOT, len(v)), replace=True).mean(axis=1)
                row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(boots, [2.5, 97.5])
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    ap.add_argument("--conditions", nargs="*", default=None, help="default: all conditions in the grid")
    ap.add_argument("--skip-dnsmos", action="store_true",
                    help="leave DNSMOS to src.dnsmos (GPU); its items CSV is merged in if present")
    ap.add_argument("--summarise-only", action="store_true",
                    help="re-read the items CSV, merge DNSMOS items if present, rewrite the summary")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _sweep")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg[args.corpus]
    conds = args.conditions or list(c["conditions"]) + list(c.get("optional_conditions", []))
    mixlog = pd.read_csv(p(cfg, "data") / f"mix_log_{args.corpus}.csv",
                         dtype={"utt_id": str}).set_index(["utt_id", "snr_db"]).sort_index()

    key = "utt_id" if args.corpus == "svarah" else "meeting"
    res = p(cfg, "results")
    items = res / "quality" / f"quality_{args.corpus}{args.tag}_items.csv"
    if args.summarise_only:
        df = pd.read_csv(items, dtype={key: str})
        df = df.drop(columns=[c for c in df.columns if c.startswith("dnsmos_")])
    else:
        _CTX.update(cfg=cfg, mixlog=mixlog, conds=conds, skip_dnsmos=args.skip_dnsmos)
        if args.corpus == "svarah":
            ids = [f.stem for f in list_audio(audio_dir(cfg, "svarah", "clean", "raw"), args.limit)]
            jobs, fn, key = ids, svarah_item, "utt_id"
        else:
            ids = [f.stem for f in list_audio(audio_dir(cfg, "ami", "clean", "raw"), args.limit)]
            jobs = [(m, snr) for m in ids for snr in c["snrs"]]
            fn, key = ami_item, "meeting"
        log(f"{args.corpus}: {len(jobs)} jobs, conditions {conds}, {args.workers} workers")

        rows = []
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=4 if key == "utt_id" else 1)):
                rows.extend(r)
                if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                    log(f"  {i + 1}/{len(jobs)} done")
        df = pd.DataFrame(rows).sort_values([key, "snr", "condition"])
    (res / "quality").mkdir(parents=True, exist_ok=True)
    dn = res / "quality" / f"dnsmos_{args.corpus}{args.tag}_items.csv"
    if (args.skip_dnsmos or args.summarise_only) and dn.exists():  # written by src.dnsmos
        d = pd.read_csv(dn, dtype={key: str})
        df = df.merge(d, on=[key, "snr", "condition"], how="left")
        log(f"merged DNSMOS from {dn}")
    df.to_csv(items, index=False, float_format="%.4f")
    summ = summarise(df, key, cfg["seed"])
    summ.to_csv(res / f"quality_{args.corpus}{args.tag}.csv", index=False, float_format="%.4f")
    log(f"wrote {items} and {res / f'quality_{args.corpus}{args.tag}.csv'}")


if __name__ == "__main__":
    main()
