"""Step 3a (env: dfn): DeepFilterNet3 enhancement.

    python -m src.enhance_dfn --corpus svarah                    # C1 -> condition "dfn"
    python -m src.enhance_dfn --corpus svarah --atten-lim 12     # C4 -> condition "dfn_lim12"

16 kHz input -> 48 kHz (DeepFilterNet's rate) -> enhance -> back to 16 kHz, trimmed/padded to the
exact input length so the blend step can mix it sample-by-sample with the raw audio.
`enhance(..., pad=True)` (the library default) compensates the model's internal delay; blend.py
checks that no lag remains.
"""
from __future__ import annotations

import os
import zlib

import torch
from df.enhance import enhance, init_df

from src.common import (base_parser, chunked, enhancement_jobs, load_config, log, match_length, read_audio,
                        require_gpu, resample, timed, write_audio)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    ap.add_argument("--atten-lim", type=float, default=None, help="cap suppression at this many dB (C4)")
    ap.add_argument("--shard", default="0/1", help="k/n: this process's share of the files (parallel runs)")
    ap.add_argument("--max-files", type=int, default=None,
                    help="stop after this many files (memory grows per file; the caller restarts the process)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]
    cond = "dfn" if args.atten_lim is None else f"dfn_lim{int(args.atten_lim)}"

    jobs = enhancement_jobs(cfg, args.corpus, cond, args.limit, args.overwrite)
    # DFN is CPU-bound (feature extraction runs on one core; the small model barely loads the GPU), so the
    # GPU machine runs several shards side by side. Each file is processed identically in any shard.
    # Shares are fixed by file name, so restarted processes never overlap.
    k, n = (int(v) for v in args.shard.split("/"))
    jobs = [j for j in jobs if zlib.crc32(f"{j[1].parent.parent.name}/{j[1].name}".encode()) % n == k]
    log(f"{cond}: {len(jobs)} files to enhance (shard {k}/{n})")
    jobs = jobs[:args.max_files] if args.max_files else jobs
    if not jobs:
        return
    # CPU speed: flush denormal floats to zero (near-silent audio otherwise slows recurrent layers
    # by orders of magnitude) and avoid oversubscribing threads.
    torch.set_flush_denormal(True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    # cuDNN builds and caches a new plan for every input length. Every utterance has a different length, so
    # with cuDNN on, DFN spent most of its time planning on the CPU and its memory grew ~33 MB per file
    # (measured on the RTX 4080: 80 clips took 90 s and 3.5 GB; with cuDNN off 10 s and a flat 0.9 GB).
    # The plain CUDA kernels compute the same model (results differ only in float rounding).
    torch.backends.cudnn.enabled = False
    require_gpu(torch.cuda.is_available(), "enhance_dfn")
    model, df_state, _ = init_df()  # default = DeepFilterNet3; moves itself to the GPU when one is visible
    df_sr = df_state.sr()
    model_device = next(model.parameters()).device
    require_gpu(model_device.type == "cuda", "enhance_dfn (model weights)")
    log(f"DeepFilterNet loaded (sr={df_sr}, model on {model_device})")

    def run(x16):
        x48 = torch.from_numpy(resample(x16, sr, df_sr)).unsqueeze(0)  # [1, T]
        with torch.no_grad():
            y48 = enhance(model, df_state, x48, atten_lim_db=args.atten_lim)
        return resample(y48.squeeze(0).cpu().numpy(), df_sr, sr)

    for i, (src, dst) in enumerate(jobs, 1):
        x = read_audio(src, sr)
        with timed(cfg, f"enhance_{cond}_{args.corpus}", f"{src.parent.parent.name}/{src.stem}", len(x) / sr,
                   device="cuda" if torch.cuda.is_available() else "cpu"):
            y = chunked(run, x, sr)
        write_audio(dst, match_length(y, len(x)), sr)
        if i % 50 == 0 or i == len(jobs):
            log(f"{i}/{len(jobs)} done")


if __name__ == "__main__":
    main()
