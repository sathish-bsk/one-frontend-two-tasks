"""Second ASR family (env: nemo): NVIDIA Parakeet-TDT 0.6B v2 on every Svarah condition x SNR cell.

    python -m src.asr_parakeet
    python -m src.asr_parakeet --conditions raw dfn --snrs clean 5 --limit 20

Why: every other ASR result is Whisper (attention encoder-decoder with a strong built-in language model).
Parakeet is a FastConformer transducer (TDT) with a weak internal LM, so it shows whether the harm from
enhancement is Whisper-specific. Greedy TDT decoding (the model's default), English-only model.
Audio goes through the same level_backend (-26 LUFS) as for Whisper.
Output: <results>/hyp/parakeet-tdt-0.6b-v2__<condition>__<snr>.csv (utt_id, hyp, audio_sec, wall_sec),
scored by src.score_wer exactly like the Whisper files. wall_sec = batch time / batch size.
"""
from __future__ import annotations

import csv
import time

import torch

from src.common import (audio_dir, base_parser, level_backend, list_audio, load_config, log, p, read_audio, require_gpu,
                        snr_label)

HF_MODEL = "nvidia/parakeet-tdt-0.6b-v2"
NAME = "parakeet-tdt-0.6b-v2"
CONDITIONS = ["raw", "dfn", "re", "blend"]


def load_parakeet():
    """Parakeet-TDT 0.6B v2 on the GPU, greedy TDT decoding. Shared with src.asr_ami (same decoding everywhere)."""
    import nemo.collections.asr as nemo_asr  # imported late: slow, and only needed here
    from omegaconf import open_dict
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_gpu(device == "cuda", "parakeet")
    model = nemo_asr.models.ASRModel.from_pretrained(HF_MODEL, map_location=device).eval()
    # Same greedy TDT algorithm, but without CUDA graphs: the graph decoder crashed with
    # "illegal memory access" on the RTX 4080 (NeMo 3.0). Output is identical; only speed differs.
    dc = model.cfg.decoding
    with open_dict(dc):
        dc.greedy.use_cuda_graph_decoder = False
    model.change_decoding_strategy(dc)
    log(f"{HF_MODEL} loaded on {device} (greedy TDT, CUDA graphs off)")
    return model


def transcribe_batch(model, xs: list) -> list[str]:
    """float32 16 kHz arrays -> whitespace-normalised texts."""
    with torch.inference_mode():
        hyps = model.transcribe(xs, batch_size=len(xs), verbose=False)
    return [" ".join((h.text if hasattr(h, "text") else str(h)).split()) for h in hyps]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--snrs", nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]
    assert sr == 16000, "Parakeet expects 16 kHz audio"

    model = load_parakeet()

    for cond in args.conditions:
        for snr in args.snrs or cfg["svarah"]["snrs"]:
            snr = int(snr) if str(snr).lstrip("-").isdigit() else snr  # CLI gives strings; config gives ints
            files = list_audio(audio_dir(cfg, "svarah", snr, cond), args.limit)
            if not files:
                log(f"skip {cond}/{snr_label(snr)}: no audio")
                continue
            out = p(cfg, "results") / "hyp" / f"{NAME}__{cond}__{snr_label(snr)}.csv"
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
            log(f"{NAME} {cond}/{snr_label(snr)}: {len(todo)} files ({len(done)} already done)")
            new = not out.exists()
            with out.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["utt_id", "hyp", "audio_sec", "wall_sec"])
                for i in range(0, len(todo), args.batch_size):
                    batch = todo[i:i + args.batch_size]
                    xs = [level_backend(cfg, read_audio(f, sr), sr).astype("float32") for f in batch]
                    t0 = time.perf_counter()
                    texts = transcribe_batch(model, xs)
                    per = (time.perf_counter() - t0) / len(xs)
                    for f, x, text in zip(batch, xs, texts):
                        w.writerow([f.stem, text, f"{len(x) / sr:.3f}", f"{per:.4f}"])
                    fh.flush()


if __name__ == "__main__":
    main()
