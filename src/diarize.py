"""Step 5 (env: main): pyannote speaker-diarization-community-1 on every AMI condition x SNR.

    python -m src.diarize

The number of speakers is NOT given; the pipeline must estimate it.
Audio is passed in memory ({"waveform", "sample_rate"}), so pyannote never decodes files itself.
Output: <results>/rttm/<condition>_<snr>/<meeting>.rttm
"""
from __future__ import annotations

import os

import torch
from pyannote.audio import Pipeline

from src.common import (audio_dir, base_parser, level_backend, list_audio, load_config, log, p, read_audio, require_gpu,
                        snr_label, timed)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--snrs", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]

    token = os.environ.get("HF_TOKEN")
    pipe = Pipeline.from_pretrained(cfg["diarization"]["pipeline"], token=token)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    require_gpu(device.type == "cuda", "diarize")
    pipe.to(device)
    log(f"pipeline {cfg['diarization']['pipeline']} on {device}")

    conds = list(cfg["ami"]["conditions"])
    for c in cfg["ami"].get("optional_conditions", []):  # include C4 only if its audio exists
        if audio_dir(cfg, "ami", "clean", c).exists():
            conds.append(c)
    for cond in args.conditions or conds:
        for snr in args.snrs or cfg["ami"]["snrs"]:
            out_dir = p(cfg, "results") / "rttm" / f"{cond}_{snr_label(snr)}"
            for f in list_audio(audio_dir(cfg, "ami", snr, cond), args.limit):
                dst = out_dir / f"{f.stem}.rttm"
                if dst.exists() and not args.overwrite:
                    continue
                x = level_backend(cfg, read_audio(f, sr), sr)
                with timed(cfg, "diarize", f"{cond}_{snr_label(snr)}/{f.stem}", len(x) / sr, device=str(device)):
                    out = pipe({"waveform": torch.from_numpy(x).unsqueeze(0), "sample_rate": sr, "uri": f.stem})
                ann = out.speaker_diarization
                ann.uri = f.stem
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{dst.name}.part")
                with tmp.open("w") as fh:
                    ann.write_rttm(fh)
                os.replace(tmp, dst)  # complete files only, so a resumed run never skips a truncated one
                log(f"{cond}/{snr_label(snr)}/{f.stem}: {len(ann.labels())} speakers")


if __name__ == "__main__":
    main()
