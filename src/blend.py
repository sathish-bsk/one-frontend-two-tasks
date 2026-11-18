"""Step 3c (env: main): 50/50 blend of raw and DeepFilterNet3 audio (C3 -> condition "blend").

    python -m src.blend --corpus svarah            # checks lag first, then blends
    python -m src.blend --corpus svarah --check-only
    python -m src.blend --corpus svarah --weight-raw 0.25 --name blend_w25 --snrs 0 5 10   # weight sweep
    python -m src.blend --corpus ami --source nr --name nrblend --snrs clean 10 5 sdm      # raw + spectral gating

blend = w * raw + (1 - w) * <source>, with w = enhance.blend_weight_raw (0.5) and source = dfn by default.

A blend only makes sense if the two signals are sample-aligned. Before blending, the lag between
raw and dfn is measured by cross-correlation on up to 20 files at the noisiest-but-one SNR level.
If the median lag is not within +-1 sample the script stops; the fix belongs in enhance_dfn.py.
The measured lags are saved to <results>/blend_lag_<corpus>.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import correlate

from src.common import (audio_dir, base_parser, is_mixed, list_audio, load_config, log, match_length, p, read_audio,
                        write_audio)

MAX_LAG = 2000  # samples (125 ms) searched either side


def lag_samples(a: np.ndarray, b: np.ndarray) -> int:
    """Lag of b relative to a (positive = b is late)."""
    n = min(len(a), len(b), 16000 * 30)  # first 30 s is plenty
    c = correlate(b[:n], a[:n], mode="full", method="fft")
    mid = n - 1
    window = c[mid - MAX_LAG: mid + MAX_LAG + 1]
    return int(np.argmax(window)) - MAX_LAG


def check_lag(cfg, corpus: str, n_files: int = 20, source: str = "dfn", snrs=None) -> pd.DataFrame:
    """Lag of `source` vs raw. Default level as before: the noisiest-but-one SNR of the config. If that level
    has no `source` audio (e.g. only some levels were enhanced), the first requested level that has it is used."""
    noisy = [s for s in cfg[corpus]["snrs"] if is_mixed(s)]
    snr = sorted(noisy, key=float)[1] if len(noisy) > 1 else (noisy or ["clean"])[0]
    if not list_audio(audio_dir(cfg, corpus, snr, source), 1):
        snr = next((s for s in (snrs or []) if list_audio(audio_dir(cfg, corpus, s, source), 1)), snr)
    rows = []
    for raw_f in list_audio(audio_dir(cfg, corpus, snr, "raw"), n_files):
        src_f = audio_dir(cfg, corpus, snr, source) / raw_f.name
        if src_f.exists():
            rows.append({"utt_id": raw_f.stem, "snr": snr,
                         "lag": lag_samples(read_audio(raw_f), read_audio(src_f))})
    return pd.DataFrame(rows)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--weight-raw", type=float, default=None, help="default: enhance.blend_weight_raw (0.5)")
    ap.add_argument("--name", default="blend", help="output condition name (sweep: blend_w25 = 25%% raw)")
    ap.add_argument("--snrs", nargs="*", default=None)
    ap.add_argument("--source", default="dfn", help="enhanced condition mixed with raw (default dfn; nr = spectral gating)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]
    w = cfg["enhance"]["blend_weight_raw"] if args.weight_raw is None else args.weight_raw

    lags = check_lag(cfg, args.corpus, source=args.source, snrs=args.snrs)
    if lags.empty:
        raise SystemExit(f"No {args.source} files found; run its enhancement step first.")
    out = p(cfg, "results") / f"blend_lag_{args.corpus}{'' if args.source == 'dfn' else '_' + args.source}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    lags.to_csv(out, index=False)
    med = float(np.median(lags["lag"]))
    log(f"raw vs {args.source} lag over {len(lags)} files: median {med:+.0f} samples, "
        f"range [{lags['lag'].min()}, {lags['lag'].max()}] -> {out}")
    if abs(med) > 1:
        raise SystemExit(f"{args.source} output is shifted by {med:+.0f} samples; fix alignment before blending.")
    if args.check_only:
        return

    n = 0
    snrs = args.snrs or cfg[args.corpus]["snrs"]
    for snr in snrs:
        for raw_f in list_audio(audio_dir(cfg, args.corpus, snr, "raw"), args.limit):
            enh_f = audio_dir(cfg, args.corpus, snr, args.source) / raw_f.name
            dst = audio_dir(cfg, args.corpus, snr, args.name) / raw_f.name
            if not enh_f.exists() or (dst.exists() and not args.overwrite):
                continue
            raw = read_audio(raw_f, sr)
            enh = match_length(read_audio(enh_f, sr), len(raw))
            write_audio(dst, w * raw + (1 - w) * enh, sr)
            n += 1
    log(f"{args.name} (raw weight {w}, source {args.source}): wrote {n} files")


if __name__ == "__main__":
    main()
