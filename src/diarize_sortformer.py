"""Second diarization system (env: .venv-nemo): NVIDIA Streaming Sortformer 4spk v2 (NeMo), end-to-end.

    python -m src.diarize_sortformer                         # every AMI condition x level whose audio exists
    python -m src.diarize_sortformer --conditions raw dfn --snrs sdm

Unlike pyannote (separate segmentation, embedding and clustering stages), Sortformer predicts every
speaker's activity frame by frame with one network (max 4 speakers; AMI test meetings have 3-5).
Settings: the model card's "very high latency" streaming configuration (30.4 s chunks; best accuracy for
offline use): chunk_len 340, chunk_right_context 40, fifo_len 40, spkcache_update_period 300, spkcache_len 188.
Input: the same files pyannote gets, levelled the same way (level.normalize_backend), written to a temporary
16 kHz WAV because the model reads files.
Output: <results>/rttm_sortformer/<condition>_<level>/<meeting>.rttm  ->  python -m src.score_der --system sortformer
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import soundfile as sf
import torch

from src.common import (audio_dir, base_parser, level_backend, list_audio, load_config, log, p, read_audio, require_gpu,
                        snr_label, timed)

MODEL = "nvidia/diar_streaming_sortformer_4spk-v2"


def parse(seg) -> tuple[float, float, str]:
    """A segment is 'start end speaker_k' (string) or a (start, end, speaker) sequence."""
    f = seg.split() if isinstance(seg, str) else list(seg)
    return float(f[0]), float(f[1]), str(f[2])


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--snrs", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sr = cfg["sample_rate"]
    require_gpu(torch.cuda.is_available(), "diarize_sortformer")

    from nemo.collections.asr.models import SortformerEncLabelModel
    model = SortformerEncLabelModel.from_pretrained(MODEL).eval().cuda()
    sm = model.sortformer_modules
    sm.chunk_len, sm.chunk_right_context, sm.fifo_len = 340, 40, 40
    sm.spkcache_update_period, sm.spkcache_len = 300, 188
    sm._check_streaming_parameters()
    log(f"{MODEL} loaded on cuda (very-high-latency streaming config)")

    conds = args.conditions or [c for c in list(cfg["ami"]["conditions"]) + list(cfg["ami"].get("optional_conditions", []))
                                if audio_dir(cfg, "ami", "clean", c).exists()]
    tmpdir = Path(tempfile.mkdtemp(prefix="sortformer_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None))
    for cond in conds:
        for snr in args.snrs or cfg["ami"]["snrs"]:
            out_dir = p(cfg, "results") / "rttm_sortformer" / f"{cond}_{snr_label(snr)}"
            for f in list_audio(audio_dir(cfg, "ami", snr, cond), args.limit):
                dst = out_dir / f"{f.stem}.rttm"
                if dst.exists() and not args.overwrite:
                    continue
                x = level_backend(cfg, read_audio(f, sr), sr)
                tmp = tmpdir / f"{f.stem}.wav"
                sf.write(tmp, x, sr, subtype="FLOAT")
                with timed(cfg, "diarize_sortformer", f"{cond}_{snr_label(snr)}/{f.stem}", len(x) / sr, device="cuda"):
                    with torch.no_grad():
                        segs = model.diarize(audio=[str(tmp)], batch_size=1)[0]
                tmp.unlink()
                lines, spk = [], set()
                for s in segs:
                    a, b, k = parse(s)
                    if b > a:
                        spk.add(k)
                        lines.append(f"SPEAKER {f.stem} 1 {a:.3f} {b - a:.3f} <NA> <NA> {k} <NA> <NA>")
                dst.parent.mkdir(parents=True, exist_ok=True)
                part = dst.with_name(f".{dst.name}.part")
                part.write_text("\n".join(lines) + "\n")
                os.replace(part, dst)
                log(f"{cond}/{snr_label(snr)}/{f.stem}: {len(spk)} speakers, {len(lines)} segments")


if __name__ == "__main__":
    main()
