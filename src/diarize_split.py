"""Split front-end diarization (env: main): which pyannote stage does enhancement help or hurt?

pyannote community-1 has two audio-reading stages:
  1. segmentation  (finds who-speaks-when inside 10 s chunks -> drives missed speech / false alarm)
  2. embeddings    (speaker vectors that are clustered        -> drives speaker confusion)
Here each stage gets its own waveform:
  <enh>_embonly : segmentation on RAW,      embeddings on ENHANCED
  <enh>_segonly : segmentation on ENHANCED, embeddings on RAW
  raw_check     : both RAW (must reproduce the normal raw run; sanity check of the wrapping)
Everything else (model, parameters, clustering, levelling to -26 LUFS) is the normal src.diarize path.

    python -m src.diarize_split --enhancers dfn nr --snrs clean 5 sdm
    python -m src.diarize_split --config configs/lowsnr.yaml --enhancers dfn nr --snrs -5
Output: <results>/rttm/<enh>_embonly_<snr>/, <enh>_segonly_<snr>/ (scored by src.score_der like any condition)
"""
from __future__ import annotations

import os

import numpy as np
import torch
from pyannote.audio import Pipeline

from src.common import (audio_dir, base_parser, level_backend, list_audio, load_config, log, p, read_audio, require_gpu,
                        snr_label, timed)


def split_pipeline(pipe):
    """Make the pipeline read file['seg_waveform'] for segmentation and file['emb_waveform'] for embeddings."""
    seg_fn, emb_fn = pipe.get_segmentations, pipe.get_embeddings

    def get_segmentations(file, hook=None):
        return seg_fn({**file, "waveform": file["seg_waveform"]}, hook=hook)

    def get_embeddings(file, binary_segmentations, exclude_overlap=False, hook=None):
        return emb_fn({**file, "waveform": file["emb_waveform"]}, binary_segmentations,
                      exclude_overlap=exclude_overlap, hook=hook)

    pipe.get_segmentations, pipe.get_embeddings = get_segmentations, get_embeddings
    return pipe


def load(cfg, f, sr, n=None):
    """Read and level one file like src.diarize does; trim/pad to n samples so both stages see the same timeline."""
    x = level_backend(cfg, read_audio(f, sr), sr)
    if n is not None:
        x = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
    return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--enhancers", nargs="+", default=["dfn", "nr"])
    ap.add_argument("--snrs", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["embonly", "segonly"], help="embonly, segonly, check")
    ap.add_argument("--embedding-batch-size", type=int, default=None, help="default: pipeline's own value")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]

    pipe = Pipeline.from_pretrained(cfg["diarization"]["pipeline"], token=os.environ.get("HF_TOKEN"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    require_gpu(device.type == "cuda", "diarize_split")
    pipe.to(device)
    if args.embedding_batch_size:
        pipe.embedding_batch_size = args.embedding_batch_size
    log(f"pipeline on {device}; embedding batch {pipe.embedding_batch_size}, segmentation batch "
        f"{pipe.segmentation_batch_size}")
    split_pipeline(pipe)

    jobs = []  # (output condition name, enhancer feeding segmentation, enhancer feeding embeddings)
    if "check" in args.modes:
        jobs.append(("raw_check", "raw", "raw"))
    for e in args.enhancers:
        if "embonly" in args.modes:
            jobs.append((f"{e}_embonly", "raw", e))
        if "segonly" in args.modes:
            jobs.append((f"{e}_segonly", e, "raw"))

    for snr in args.snrs:
        snr = snr if snr in ("clean", "sdm") else int(snr)
        for name, seg_c, emb_c in jobs:
            out_dir = p(cfg, "results") / "rttm" / f"{name}_{snr_label(snr)}"
            for f in list_audio(audio_dir(cfg, "ami", snr, "raw"), args.limit):
                dst = out_dir / f"{f.stem}.rttm"
                if dst.exists() and not args.overwrite:
                    continue
                seg_x = load(cfg, audio_dir(cfg, "ami", snr, seg_c) / f.name, sr)
                emb_x = load(cfg, audio_dir(cfg, "ami", snr, emb_c) / f.name, sr, n=seg_x.shape[1])
                with timed(cfg, "diarize_split", f"{name}_{snr_label(snr)}/{f.stem}", seg_x.shape[1] / sr,
                           device=str(device)):
                    out = pipe({"waveform": seg_x, "seg_waveform": seg_x, "emb_waveform": emb_x,
                                "sample_rate": sr, "uri": f.stem})
                ann = out.speaker_diarization
                ann.uri = f.stem
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{dst.name}.part")
                with tmp.open("w") as fh:
                    ann.write_rttm(fh)
                os.replace(tmp, dst)
                log(f"{name}/{snr_label(snr)}/{f.stem}: {len(ann.labels())} speakers")


if __name__ == "__main__":
    main()
