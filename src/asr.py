"""Step 4 (env: main): transcribe every Svarah condition x SNR cell with one Whisper model.

    python -m src.asr --model large-v3
    python -m src.asr --model small --conditions raw dfn --snrs clean 10

One process loads one model, so 2-3 models can run in parallel on a single 24 GB GPU.
Output: <results>/hyp/<model>__<condition>__<snr>.csv with columns utt_id, hyp, audio_sec, wall_sec.
Rows are appended and flushed as they are produced, so a crashed run resumes where it stopped.

Decoding is fixed by the config (language en, beam 5, temperature 0, no previous-text
conditioning, no VAD) and identical for every cell.
"""
from __future__ import annotations

import csv
import time

import torch  # noqa: F401  imported first: loads the cuBLAS/cuDNN libraries that ctranslate2 needs on GPU
import ctranslate2
from faster_whisper import WhisperModel

from src.common import (audio_dir, base_parser, level_backend, list_audio, load_config, log, p, read_audio,
                        require_gpu, snr_label)

SEP = "__"


def hyp_path(cfg, model: str, cond: str, snr) -> "Path":
    return p(cfg, "results") / "hyp" / f"{model}{SEP}{cond}{SEP}{snr_label(snr)}.csv"


def available_conditions(cfg) -> list[str]:
    sv = cfg["svarah"]
    conds = list(sv["conditions"])
    for c in sv.get("optional_conditions", []):  # include C4 only if its audio exists
        if audio_dir(cfg, "svarah", "clean", c).exists():
            conds.append(c)
    return conds


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--snrs", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr, a = cfg["sample_rate"], cfg["asr"]

    device = a["device"]
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    require_gpu(device == "cuda", "asr")
    compute_type = a["compute_type"][device]
    log(f"loading {args.model} on {device} ({compute_type})")
    model = WhisperModel(args.model, device=device, compute_type=compute_type)
    decode = dict(a["decode"])

    conds = args.conditions or available_conditions(cfg)
    snrs = args.snrs or cfg["svarah"]["snrs"]
    for cond in conds:
        for snr in snrs:
            files = list_audio(audio_dir(cfg, "svarah", snr, cond), args.limit)
            if not files:
                log(f"skip {cond}/{snr_label(snr)}: no audio")
                continue
            out = hyp_path(cfg, args.model, cond, snr)
            out.parent.mkdir(parents=True, exist_ok=True)
            done = set()
            if out.exists() and not args.overwrite:
                with out.open() as f:
                    done = {r["utt_id"] for r in csv.DictReader(f)}
            elif out.exists():
                out.unlink()
            todo = [f for f in files if f.stem not in done]
            if not todo:
                continue
            log(f"{args.model} {cond}/{snr_label(snr)}: {len(todo)} files ({len(done)} already done)")
            new = not out.exists()
            with out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["utt_id", "hyp", "audio_sec", "wall_sec"])
                if new:
                    w.writeheader()
                t_cell = time.perf_counter()
                audio_total = 0.0
                for f in todo:
                    x = level_backend(cfg, read_audio(f, sr), sr)
                    t0 = time.perf_counter()
                    segs, _ = model.transcribe(x, **decode)
                    text = " ".join(s.text.strip() for s in segs).strip()  # consuming the generator runs decoding
                    w.writerow({"utt_id": f.stem, "hyp": text, "audio_sec": round(len(x) / sr, 3),
                                "wall_sec": round(time.perf_counter() - t0, 4)})
                    fh.flush()
                    audio_total += len(x) / sr
                wall = time.perf_counter() - t_cell
                log(f"  done in {wall:.0f} s, RTF {wall / max(audio_total, 1e-9):.3f}")


if __name__ == "__main__":
    main()
