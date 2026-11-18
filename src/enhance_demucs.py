"""Extra front-end (env: main + `denoiser`): Demucs denoiser, DNS64 checkpoint (Defossez et al., Interspeech 2020)
-> condition "demucs".

    python -m src.enhance_demucs --corpus svarah
    python -m src.enhance_demucs --corpus ami

A causal waveform-domain (time-domain U-Net) enhancer, unlike DeepFilterNet3 (spectral filter) and
Resemble-Enhance (generative); Mawalim et al. (Interspeech 2024) also used it before Whisper.
Runs at 16 kHz natively, so no resampling; the output is trimmed/padded to the input length.
Installed into .venv-main with `uv pip install --no-deps denoiser==0.1.5 julius` (its own pins are old).
AMI meetings are processed in 120 s chunks with cross-fades (common.chunked), as for the other enhancers.
"""
from __future__ import annotations

import torch
from denoiser import pretrained

from src.common import (base_parser, chunked, enhancement_jobs, load_config, log, match_length, read_audio,
                        require_gpu, timed, write_audio)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]
    jobs = enhancement_jobs(cfg, args.corpus, "demucs", args.limit, args.overwrite)
    log(f"demucs: {len(jobs)} files to enhance")
    if not jobs:
        return
    require_gpu(torch.cuda.is_available(), "enhance_demucs")
    model = pretrained.dns64().cuda().eval()
    assert model.sample_rate == sr

    def run(x):
        with torch.no_grad():
            y = model(torch.from_numpy(x).cuda()[None, None])
        return y[0, 0].cpu().numpy()

    for i, (src, dst) in enumerate(jobs, 1):
        x = read_audio(src, sr)
        with timed(cfg, f"enhance_demucs_{args.corpus}", f"{src.parent.parent.name}/{src.stem}", len(x) / sr,
                   device="cuda"):
            y = chunked(run, x, sr)
        write_audio(dst, match_length(y, len(x)), sr)
        if i % 200 == 0 or i == len(jobs):
            log(f"{i}/{len(jobs)} done")


if __name__ == "__main__":
    main()
