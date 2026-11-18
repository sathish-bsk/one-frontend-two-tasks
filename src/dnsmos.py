"""DNSMOS P.835 (SIG / BAK / OVRL) on the GPU, batched. Same recipe and calibration as src.quality.dnsmos
(official dnsmos_local.py): clips shorter than 9.01 s are tiled; Svarah windows every 1 s, AMI meetings in
non-overlapping 9.01 s windows; the file score is the mean over its windows.

    python -m src.dnsmos --corpus svarah            # then: python -m src.quality --corpus svarah --skip-dnsmos

Needs onnxruntime-gpu built for CUDA 12 (1.22.x) and the CUDA libraries from .venv-main on LD_LIBRARY_PATH.
Writes <results>/quality/dnsmos_<corpus><tag>_items.csv.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.common import audio_dir, base_parser, list_audio, load_config, log, p, read_audio, snr_label
from src.quality import DNSMOS_LEN, DNSMOS_MODEL, P_BAK, P_OVR, P_SIG, SR

BATCH = 8   # one window needs ~75 MB of GPU memory in conv2d_1; ASR and pyannote share the GPU


def windows(x: np.ndarray, hop_s: float) -> list[np.ndarray]:
    n = int(DNSMOS_LEN * SR)
    if not len(x) or not np.any(x):
        return []
    while len(x) < n:
        x = np.append(x, x)
    hops = max(int(np.floor(len(x) / SR) - DNSMOS_LEN) + 1, 1)
    out = [x[int(i * hop_s * SR): int(i * hop_s * SR) + n] for i in range(hops)]
    return [w for w in out if len(w) == n]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--corpus", choices=["svarah", "ami"], required=True)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg[args.corpus]
    conds = args.conditions or list(c["conditions"]) + list(c.get("optional_conditions", []))
    key = "utt_id" if args.corpus == "svarah" else "meeting"
    hop = 1.0 if args.corpus == "svarah" else DNSMOS_LEN

    import onnxruntime as ort
    # cap the CUDA memory arena: Whisper and pyannote share the 16 GB GPU
    cuda = ("CUDAExecutionProvider", {"gpu_mem_limit": 3 * 1024 ** 3, "arena_extend_strategy": "kSameAsRequested"})
    sess = ort.InferenceSession(str(DNSMOS_MODEL), providers=[cuda])
    if "CUDAExecutionProvider" not in sess.get_providers():
        raise SystemExit("DNSMOS: CUDA provider not available")

    files = [(f, snr_label(snr), cond) for snr in c["snrs"] for cond in conds
             for f in list_audio(audio_dir(cfg, args.corpus, snr, cond), args.limit)]
    log(f"{args.corpus}: {len(files)} files, conditions {conds}")

    rows, buf, owner = [], [], []
    scores: dict[int, list] = {}

    def flush():
        if not buf:
            return
        raw = sess.run(None, {"input_1": np.stack(buf).astype(np.float32)})[0]
        for o, (sig, bak, ovr) in zip(owner, raw):
            scores.setdefault(o, []).append((P_SIG(sig), P_BAK(bak), P_OVR(ovr)))
        buf.clear(); owner.clear()

    chunk = 512 if args.corpus == "svarah" else 4  # bounds memory: only one chunk of audio is held at a time
    with ThreadPoolExecutor(8) as pool:  # file reading overlaps with GPU inference
        for start in range(0, len(files), chunk):
            part = files[start:start + chunk]
            for j, x in enumerate(pool.map(lambda t: read_audio(t[0]), part)):
                for w in windows(x, hop):
                    buf.append(w); owner.append(start + j)
                    if len(buf) == BATCH:
                        flush()
            log(f"  {min(start + chunk, len(files))}/{len(files)}") if (start // chunk) % 10 == 9 else None
    flush()
    for i, (f, snr, cond) in enumerate(files):
        m = np.mean(scores[i], axis=0) if i in scores else (np.nan,) * 3
        rows.append({key: f.stem, "snr": snr, "condition": cond,
                     "dnsmos_sig": m[0], "dnsmos_bak": m[1], "dnsmos_ovrl": m[2]})
    out = p(cfg, "results") / "quality" / f"dnsmos_{args.corpus}{args.tag}_items.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
