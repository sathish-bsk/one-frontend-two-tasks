"""Step 1: ECAPA-TDNN speaker embeddings for AMI test segments in three acoustic conditions.

    .venv-spk/bin/python -m speaker_id_eval.extract [--meetings EN2002a] [--max-seg 20]

Separate from the enhancement study (not part of the paper). Question: does Memoir's voice-match scoring,
max(weighted average, best single sample), identify speakers better than the weighted average alone when a
speaker's stored samples come from different microphones and rooms?

Embedding model and segment rule follow Memoir (re-implemented, not copied):
  speechbrain/spkrec-ecapa-voxceleb, 192-dim; only segments of at least 5 s.
Conditions (same segment, different recording of it):
  headset  = AMI Mix-Headset (close-talking mics)
  farfield = AMI Array1-01 (table microphone, real room noise and echo)
  noisy    = Mix-Headset + synthetic babble-like noise at 5 dB SNR (seeded per segment)
Segments longer than 30 s are cut to their first 30 s (speed; embeddings saturate long before that).
Output: speaker_id_eval/out/embeddings.npz (embeddings) + segments.csv (metadata, one row per segment x condition).
"""
from __future__ import annotations

import argparse
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[1]
AUDIO = REPO / "data" / "raw" / "amicorpus"
MEETINGS_XML = REPO / "data" / "raw" / "ami_annot" / "corpusResources" / "meetings.xml"
NOISE = REPO / "data" / "raw" / "smoke_noise" / "synthetic" / "babble_like.wav"
OUT = Path(__file__).resolve().parent / "out"
SR, MIN_SEC, MAX_SEC, SNR_DB = 16000, 5.0, 30.0, 5.0
STREAMS = {"headset": "Mix-Headset", "farfield": "Array1-01"}


def global_speakers() -> dict[tuple[str, str], str]:
    """(meeting, agent letter) -> AMI global participant id, from corpusResources/meetings.xml."""
    if not MEETINGS_XML.exists():
        print(f"WARNING: {MEETINGS_XML} missing; using per-meeting speaker ids (smoke test only)")
        return {}
    xml = MEETINGS_XML.read_text()
    out = {}
    for blk in re.findall(r"<meeting\b.*?</meeting>", xml, re.S):
        m = re.search(r'observation="(\w+)"', blk)
        if not m:
            continue
        for sp in re.findall(r"<speaker\b[^>]*>", blk):
            agent = re.search(r'nxt_agent="(\w)"', sp)
            name = re.search(r'global_name="(\w+)"', sp)
            if agent and name:
                out[(m.group(1), agent.group(1))] = name.group(1)
    return out


def add_noise(x: np.ndarray, noise: np.ndarray, seed: int) -> np.ndarray:
    """Mix a seeded slice of (looped) noise into x at SNR_DB, using mean power over the whole segment."""
    rng = np.random.default_rng(seed)
    off = int(rng.integers(0, len(noise)))
    n = np.resize(np.roll(noise, -off), len(x))
    ps, pn = np.mean(x ** 2), np.mean(n ** 2)
    if ps == 0 or pn == 0:
        return x
    return x + n * np.sqrt(ps / (pn * 10 ** (SNR_DB / 10)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meetings", nargs="*", default=None)
    ap.add_argument("--max-seg", type=int, default=20, help="max segments per speaker per meeting (random, seeded)")
    args = ap.parse_args()

    torch.set_num_threads(max(1, (torch.get_num_threads() or 8)))
    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=str(OUT / "model"), run_opts={"device": "cpu"})

    segs = pd.read_csv(REPO / "data" / "ami_asr_segments.csv")
    segs["dur"] = segs["end"] - segs["start"]
    segs = segs[segs["dur"] >= MIN_SEC]
    if args.meetings:
        segs = segs[segs["meeting"].isin(args.meetings)]
    # cap per speaker-meeting so talkative speakers don't dominate (seeded, reproducible)
    segs = segs.sample(frac=1.0, random_state=1234).groupby(["meeting", "speaker"]).head(args.max_seg)
    gid = global_speakers()
    segs["global_speaker"] = [gid.get((m, s), f"{m}_{s}") for m, s in zip(segs["meeting"], segs["speaker"])]
    segs["series"] = segs["meeting"].str[:-1]
    noise = sf.read(NOISE, dtype="float32")[0]

    rows, embs = [], []
    for m, g in segs.groupby("meeting", sort=True):
        audio = {c: sf.read(AUDIO / m / "audio" / f"{m}.{s}.wav", dtype="float32")[0] for c, s in STREAMS.items()}
        for r in g.itertuples():
            a, b = int(r.start * SR), int(min(r.end, r.start + MAX_SEC) * SR)
            clips = {"headset": audio["headset"][a:b], "farfield": audio["farfield"][a:b]}
            clips["noisy"] = add_noise(clips["headset"], noise, zlib.crc32(r.seg_id.encode()))
            batch = torch.from_numpy(np.stack([clips[c] for c in ("headset", "farfield", "noisy")]))
            with torch.inference_mode():
                e = enc.encode_batch(batch).squeeze(1).numpy()  # (3, 192)
            for c, v in zip(("headset", "farfield", "noisy"), e):
                rows.append({"seg_id": r.seg_id, "meeting": m, "series": r.series, "speaker": r.speaker,
                             "global_speaker": r.global_speaker, "condition": c, "dur": round(min(r.dur, MAX_SEC), 3)})
                embs.append(v)
        print(f"{m}: {len(g)} segments", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "embeddings.npz", emb=np.asarray(embs, dtype=np.float32))
    pd.DataFrame(rows).to_csv(OUT / "segments.csv", index=False)
    print(f"wrote {len(rows)} embeddings -> speaker_id_eval/out")


if __name__ == "__main__":
    main()
