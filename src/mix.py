"""Step 2: add MUSAN noise to clean audio at exact SNRs.

    python -m src.mix --corpus svarah
    python -m src.mix --corpus ami

For each utterance (or AMI meeting) one noise file and start offset are chosen with a seed derived
from (global seed, corpus, item id). The SAME noise segment is used at every SNR, so the SNR is the
only thing that changes between noise levels.

    SNR_dB = 10 log10(P_speech / P_noise)
    g      = sqrt(P_speech / (P_noise * 10^(SNR/10)))
    x      = s + g * n

If x would clip, speech and noise are scaled down together, which leaves the SNR unchanged.
Every mix is logged (noise file, offset, gain, measured SNR) to <data>/mix_log_<corpus>.csv.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import (AUDIO_EXT, REPO, audio_dir, base_parser, is_mixed, level_inputs, list_audio, load_config, log,
                        read_audio, stable_seed, write_audio)

PEAK_LIMIT = 0.99
MIN_NOISE_POWER = 1e-8  # skip (near-)silent noise segments


def power(x: np.ndarray) -> float:
    return float(np.mean(x.astype(np.float64) ** 2))


def mix_at_snr(s: np.ndarray, n: np.ndarray, snr_db: float) -> tuple[np.ndarray, float, float]:
    """Return (mixture, noise gain g, peak scale). `n` must already have len(s) samples."""
    ps, pn = power(s), power(n)
    g = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    x = s.astype(np.float64) + g * n.astype(np.float64)
    peak = np.max(np.abs(x))
    scale = PEAK_LIMIT / peak if peak > PEAK_LIMIT else 1.0
    return (x * scale).astype(np.float32), float(g), float(scale)


def measured_snr(s: np.ndarray, noise_part: np.ndarray) -> float:
    return 10 * np.log10(power(s) / power(noise_part))


def noise_segment(noise: np.ndarray, length: int, offset: int) -> np.ndarray:
    """`length` samples starting at `offset`, wrapping around (loops noise shorter than speech)."""
    idx = (offset + np.arange(length)) % len(noise)
    return noise[idx]


class NoisePool:
    def __init__(self, folder: Path, sr: int):
        self.files = sorted(folder.rglob("*.wav"))
        if not self.files:
            raise SystemExit(f"No noise .wav files under {folder}")
        self.sr = sr
        self._cache: dict[Path, np.ndarray] = {}

    def get(self, f: Path) -> np.ndarray:
        if f not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[f] = read_audio(f, self.sr)
        return self._cache[f]

    def choose(self, rng: random.Random, length: int) -> tuple[Path, int, np.ndarray]:
        for _ in range(50):
            f = rng.choice(self.files)
            noise = self.get(f)
            if len(noise) == 0:
                continue
            off = rng.randrange(len(noise))
            seg = noise_segment(noise, length, off)
            if power(seg) > MIN_NOISE_POWER:
                return f, off, seg
        raise RuntimeError("could not find a non-silent noise segment")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr, seed = cfg["sample_rate"], cfg["seed"]
    snrs = [s for s in cfg[args.corpus]["snrs"] if is_mixed(s)]  # clean / sdm are recordings, not mixtures

    clean_files = list_audio(audio_dir(cfg, args.corpus, "clean", "raw"), args.limit)
    if not clean_files:
        raise SystemExit(f"No clean audio for {args.corpus}; run the prepare step first.")
    noise_dir = REPO / cfg["noise"]["dir"]
    pool = NoisePool(noise_dir, sr)
    log(f"{len(clean_files)} clean files, {len(pool.files)} noise files, SNRs {snrs}")

    rows = []
    for f in clean_files:
        uid = f.stem
        s = read_audio(f, sr)
        rng = random.Random(stable_seed(seed, args.corpus, uid))
        nfile, off, seg = pool.choose(rng, len(s))
        for snr in snrs:
            dst = audio_dir(cfg, args.corpus, snr, "raw") / f"{uid}{AUDIO_EXT}"
            x, g, scale = mix_at_snr(s, seg, float(snr))
            x, level_gain_db, limited = level_inputs(cfg, x, sr)  # one gain for speech + noise: SNR unchanged
            if args.overwrite or not dst.exists():
                write_audio(dst, x, sr)
            rows.append({
                "corpus": args.corpus, "utt_id": uid, "snr_db": snr,
                "noise_file": str(nfile.relative_to(noise_dir)), "noise_offset": off,
                "gain": round(g, 6), "peak_scale": round(scale, 6),
                "level_gain_db": round(level_gain_db, 3), "over_full_scale": limited,
                "measured_snr_db": round(measured_snr(s, g * seg), 4),
            })
    out = REPO / cfg["paths"]["data"] / f"mix_log_{args.corpus}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    err = (df["measured_snr_db"] - df["snr_db"].astype(float)).abs().max()
    log(f"wrote {len(df)} mixtures; log {out}; max |measured - target| SNR = {err:.4f} dB; "
        f"{(df['peak_scale'] < 1).sum()} mixtures peak-scaled; "
        f"{df['over_full_scale'].sum()} with peaks above 1.0 (kept in float)")


if __name__ == "__main__":
    main()
