"""Smoke tests only: synthetic noise files that stand in for MUSAN on the Mac.

    GRID=configs/smoke.yaml python -m src.make_smoke_data

Writes four 30 s noise types (white, pink, a babble-like mix and hum + hiss) to the smoke config's
noise dir. These are never used for reported results; MUSAN is downloaded on the GPU machine.
"""
from __future__ import annotations

import numpy as np

from src.common import REPO, base_parser, load_config, log, write_audio


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec)); f[0] = 1
    return np.fft.irfft(spec / np.sqrt(f), n)


def main():
    cfg = load_config(base_parser(__doc__).parse_args().config)
    sr, n = cfg["sample_rate"], 30 * cfg["sample_rate"]
    rng = np.random.default_rng(cfg["seed"])
    t = np.arange(n) / sr
    babble = sum(pink(n, rng) * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 6) * t + rng.uniform(0, 6)))
                 for _ in range(6))
    noises = {
        "white": rng.standard_normal(n),
        "pink": pink(n, rng),
        "babble_like": babble,
        "hum_hiss": np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 150 * t) + 0.2 * rng.standard_normal(n),
    }
    out = REPO / cfg["noise"]["dir"] / "synthetic"
    for name, x in noises.items():
        write_audio(out / f"{name}.wav", (0.3 * x / np.max(np.abs(x))).astype(np.float32), sr)
    log(f"wrote {len(noises)} synthetic noise files to {out}")


if __name__ == "__main__":
    main()
