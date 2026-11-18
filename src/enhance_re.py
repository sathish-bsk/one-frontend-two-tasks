"""Step 3b (env: re): Resemble-Enhance, denoiser only (C2 -> condition "re").

    python -m src.enhance_re --corpus svarah

`denoise(dwav, sr, device)` takes a 1-D mono tensor, resamples internally to 44.1 kHz and returns
(wav, new_sr). The result is brought back to 16 kHz and trimmed/padded to the input length.
Model weights: fetched once with huggingface_hub (resumable, retried, cached in HF_HOME) and passed as
`run_dir`. Without it, the library runs `git clone` + `git lfs pull` on every load, which can fail or hang.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from resemble_enhance.enhancer.inference import denoise

from src.common import (base_parser, chunked, enhancement_jobs, load_config, log, match_length, read_audio,
                        require_gpu, resample, timed, write_audio)

RE_REPO = "ResembleAI/resemble-enhance"


def re_weights() -> Path:
    """Local folder with the stage-2 enhancer (hparams + denoiser weights), downloaded once."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(RE_REPO, allow_patterns=["enhancer_stage2/*"])) / "enhancer_stage2"


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]
    snrs = cfg[args.corpus]["snrs"]
    # Resemble-Enhance is not part of the AMI grid (C0, C1, C3 only) unless the config says so.
    if "re" not in cfg[args.corpus]["conditions"]:
        log(f"'re' is not a condition for {args.corpus} in the config; nothing to do")
        return
    # CPU speed: flush denormal floats to zero (near-silent audio otherwise slows recurrent layers
    # by orders of magnitude) and avoid oversubscribing threads.
    torch.set_flush_denormal(True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_gpu(device == "cuda", "enhance_re")

    jobs = enhancement_jobs(cfg, args.corpus, "re", args.limit, args.overwrite, snrs)
    log(f"re: {len(jobs)} files to enhance on {device}")
    if not jobs:
        return
    run_dir = re_weights()
    log(f"Resemble-Enhance weights: {run_dir}")

    def run(x16):
        with torch.no_grad():
            y, new_sr = denoise(torch.from_numpy(x16), sr, device, run_dir=run_dir)
        return resample(y.cpu().numpy().astype("float32"), new_sr, sr)

    for i, (src, dst) in enumerate(jobs, 1):
        x = read_audio(src, sr)
        with timed(cfg, f"enhance_re_{args.corpus}", f"{src.parent.parent.name}/{src.stem}", len(x) / sr, device=device):
            y = chunked(run, x, sr)
        write_audio(dst, match_length(y, len(x)), sr)
        if i % 50 == 0 or i == len(jobs):
            log(f"{i}/{len(jobs)} done")


if __name__ == "__main__":
    main()
