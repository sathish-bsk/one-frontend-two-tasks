"""Extra front-end (env: main + noisereduce): classic spectral gating, Sainburg et al. (noisereduce 3.0.3)
-> condition "nr".

    python -m src.enhance_nr --corpus ami [--config configs/lowsnr.yaml]

The denoiser used by the EDM 2025 classroom-diarization study (Khan et al., arXiv 2505.10879), which found that
denoising REDUCED missed speech; included so that result can be compared directly. Library defaults
(non-stationary gating, prop_decrease 1.0). CPU only; files run in parallel worker processes.
AMI meetings are processed in 120 s chunks with cross-fades (common.chunked), as for the other enhancers.
"""
from __future__ import annotations

import os
from multiprocessing import Pool

import noisereduce as nr

from src.common import (base_parser, chunked, enhancement_jobs, load_config, log, match_length, read_audio, timed,
                        write_audio)

_CFG: dict = {}


def one(job):
    src, dst, corpus = job
    cfg, sr = _CFG["cfg"], _CFG["cfg"]["sample_rate"]
    x = read_audio(src, sr)
    with timed(cfg, f"enhance_nr_{corpus}", f"{src.parent.parent.name}/{src.stem}", len(x) / sr, device="cpu"):
        y = chunked(lambda a: nr.reduce_noise(y=a, sr=sr), x, sr)
    write_audio(dst, match_length(y, len(x)), sr)
    return dst.name


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    cfg = load_config(args.config)
    _CFG["cfg"] = cfg
    jobs = [(s, d, args.corpus) for s, d in enhancement_jobs(cfg, args.corpus, "nr", args.limit, args.overwrite)]
    log(f"nr: {len(jobs)} files to enhance, {args.workers} workers")
    with Pool(args.workers) as pool:
        for i, name in enumerate(pool.imap_unordered(one, jobs), 1):
            log(f"  {i}/{len(jobs)} {name}")


if __name__ == "__main__":
    main()
