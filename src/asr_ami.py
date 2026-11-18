"""Extra step (env: main; env: nemo for --model parakeet-tdt-0.6b-v2): ASR WER on AMI, i.e. on the SAME meeting
audio that pyannote is scored on.

    python -m src.asr_ami --prepare                                   # reference segments from AMI manual annotations
    python -m src.asr_ami --model large-v3 --conditions raw dfn --snrs sdm
    python -m src.asr_ami --score                                     # -> results/wer_ami.csv

Segments and reference text come from the AMI manual annotations 1.6.2 (segments/*.segments.xml and
words/*.words.xml, downloaded to data/raw/ami_annot): one segment = one transcriber segment of one speaker,
from transcriber_start to transcriber_end; the reference is its words (punctuation tokens dropped).
Each segment is cut from the full-meeting file of the given condition x level (sdm = far-field table mic,
real room noise; clean = headset mix), levelled like every other back-end input, and decoded with the same
fixed Whisper settings as Svarah (configs/grid.yaml: asr.decode). Overlapping talk from other speakers stays
in the segment, as in the standard AMI SDM setup, so absolute WERs are high; the comparison is across front-ends.

Scoring reuses src.score_wer (same normaliser, corpus WER, utterance bootstrap, paired delta vs raw);
the cluster CI resamples meetings.
Outputs: <results>/hyp_ami/<model>__<condition>__<level>.csv, <results>/wer_ami.csv, <results>/wer_ami_utts.csv
"""
from __future__ import annotations

import csv
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import (REPO, audio_dir, base_parser, level_backend, load_config, log, p, read_audio, require_gpu,
                        snr_label)

SEP = "__"
ANNOT = REPO / "data" / "raw" / "ami_annot"
NITE = "{http://nite.sourceforge.net/}"
RANGE = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")


def prepare(cfg) -> Path:
    setup = REPO / cfg["ami"]["setup_dir"]
    meetings = (setup / "lists" / "test.meetings.txt").read_text().split()
    rows = []
    for m in meetings:
        for seg_f in sorted((ANNOT / "segments").glob(f"{m}.*.segments.xml")):
            spk = seg_f.name.split(".")[1]
            words = ET.parse(ANNOT / "words" / f"{m}.{spk}.words.xml").getroot()
            order, text = [], {}
            for el in words:
                wid = el.get(f"{NITE}id")
                order.append(wid)
                if el.tag == "w" and el.get("punc") != "true" and el.text:
                    text[wid] = el.text.strip()
            pos = {w: i for i, w in enumerate(order)}
            for k, seg in enumerate(ET.parse(seg_f).getroot()):
                child = seg.find(f"{NITE}child")
                mt = RANGE.search(child.get("href", "")) if child is not None else None
                if not mt:
                    continue
                a = pos[mt.group(1)]
                b = pos[mt.group(2)] if mt.group(2) else a
                ref = " ".join(text[w] for w in order[a:b + 1] if w in text)
                if not ref:
                    continue
                rows.append({"seg_id": f"{m}_{spk}_{k:04d}", "meeting": m, "speaker": spk,
                             "start": float(seg.get("transcriber_start")), "end": float(seg.get("transcriber_end")),
                             "ref": ref})
    out = p(cfg, "data") / "ami_asr_segments.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"{len(rows)} segments from {len(meetings)} meetings, "
        f"{sum(r['end'] - r['start'] for r in rows) / 3600:.2f} h -> {out}")
    return out


def transcribe_parakeet(cfg, args):
    """Same segments, cutting and levelling as the Whisper path; decoded with Parakeet-TDT (env: nemo),
    in batches of segments per meeting. Segments shorter than 0.5 s are zero-padded to 0.5 s (Whisper path:
    0.05 s), because the 8x-subsampling encoder needs a few frames; padding adds silence only."""
    from src.asr_parakeet import load_parakeet, transcribe_batch
    sr, bs = cfg["sample_rate"], 32
    model = load_parakeet()
    segs = pd.read_csv(p(cfg, "data") / "ami_asr_segments.csv")
    for cond in args.conditions:
        for snr in args.snrs:
            out = p(cfg, "results") / "hyp_ami" / f"{args.model}{SEP}{cond}{SEP}{snr_label(snr)}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            done = set(pd.read_csv(out)["seg_id"]) if out.exists() else set()
            todo = segs[~segs["seg_id"].isin(done)]
            if todo.empty:
                continue
            log(f"{args.model} {cond}/{snr_label(snr)}: {len(todo)} segments ({len(done)} already done)")
            new = not out.exists()
            with out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["seg_id", "hyp", "audio_sec", "wall_sec"])
                if new:
                    w.writeheader()
                for m, g in todo.groupby("meeting", sort=True):
                    f = audio_dir(cfg, "ami", snr, cond) / f"{m}.wav"
                    if not f.exists():
                        log(f"  missing {f}")
                        continue
                    x_all = read_audio(f, sr)
                    # Batches are capped by PADDED audio (count x longest segment <= 240 s), not only by count:
                    # NeMo pads to the longest segment, and a few long AMI segments in one batch ran out of memory.
                    batches, cur = [], []
                    for r in g.itertuples():
                        longest = max([x.end - x.start for x in cur + [r]])
                        if cur and (len(cur) >= bs or longest * (len(cur) + 1) > 240):
                            batches.append(cur)
                            cur = []
                        cur.append(r)
                    if cur:
                        batches.append(cur)
                    for batch in batches:
                        xs = []
                        for r in batch:
                            x = x_all[int(r.start * sr): int(r.end * sr)]
                            if len(x) < sr // 2:
                                x = np.pad(x, (0, sr // 2 - len(x)))
                            xs.append(level_backend(cfg, x, sr).astype(np.float32))
                        t0 = time.perf_counter()
                        texts = transcribe_batch(model, xs)
                        per = (time.perf_counter() - t0) / len(xs)
                        for r, x, text in zip(batch, xs, texts):
                            w.writerow({"seg_id": r.seg_id, "hyp": text, "audio_sec": round(len(x) / sr, 3),
                                        "wall_sec": round(per, 4)})
                    fh.flush()
                    log(f"  {m} done")


def transcribe(cfg, args):
    if args.model.startswith("parakeet"):
        return transcribe_parakeet(cfg, args)
    import torch  # noqa: F401  loads cuBLAS/cuDNN for ctranslate2
    import ctranslate2
    from faster_whisper import WhisperModel
    sr = cfg["sample_rate"]
    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    require_gpu(device == "cuda", "asr_ami")
    model = WhisperModel(args.model, device=device, compute_type=cfg["asr"]["compute_type"][device])
    decode = dict(cfg["asr"]["decode"])
    segs = pd.read_csv(p(cfg, "data") / "ami_asr_segments.csv")
    for cond in args.conditions:
        for snr in args.snrs:
            out = p(cfg, "results") / "hyp_ami" / f"{args.model}{SEP}{cond}{SEP}{snr_label(snr)}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            done = set(pd.read_csv(out)["seg_id"]) if out.exists() else set()
            todo = segs[~segs["seg_id"].isin(done)]
            if todo.empty:
                continue
            log(f"{args.model} {cond}/{snr_label(snr)}: {len(todo)} segments ({len(done)} already done)")
            new = not out.exists()
            t_cell, audio_total = time.perf_counter(), 0.0
            with out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["seg_id", "hyp", "audio_sec", "wall_sec"])
                if new:
                    w.writeheader()
                for m, g in todo.groupby("meeting", sort=True):
                    f = audio_dir(cfg, "ami", snr, cond) / f"{m}.wav"
                    if not f.exists():
                        log(f"  missing {f}")
                        continue
                    x_all = read_audio(f, sr)
                    for r in g.itertuples():
                        x = x_all[int(r.start * sr): int(r.end * sr)]
                        if len(x) < sr * 0.05:
                            x = np.pad(x, (0, int(sr * 0.05) - len(x)))
                        x = level_backend(cfg, x, sr)
                        t0 = time.perf_counter()
                        res, _ = model.transcribe(x, **decode)
                        text = " ".join(s.text.strip() for s in res).strip()
                        w.writerow({"seg_id": r.seg_id, "hyp": text, "audio_sec": round(len(x) / sr, 3),
                                    "wall_sec": round(time.perf_counter() - t0, 4)})
                        audio_total += len(x) / sr
                    fh.flush()
                    log(f"  {m} done")
            wall = time.perf_counter() - t_cell
            log(f"  done in {wall:.0f} s, RTF {wall / max(audio_total, 1e-9):.3f}")


def score(cfg):
    from src.score_wer import counts, normalize, summarise
    segs = pd.read_csv(p(cfg, "data") / "ami_asr_segments.csv").set_index("seg_id")
    B, seed, alpha = cfg["bootstrap"]["n"], cfg["seed"], 1 - cfg["bootstrap"]["ci"]
    utts = []
    for f in sorted((p(cfg, "results") / "hyp_ami").glob(f"*{SEP}*{SEP}*.csv")):
        model, cond, lvl = f.stem.split(SEP)
        h = pd.read_csv(f, keep_default_na=False).drop_duplicates("seg_id", keep="last")
        for r in h.itertuples():
            ref = normalize(segs.at[r.seg_id, "ref"])
            if not ref:  # only fillers (uh, um, mm-hmm) after normalisation: nothing to score
                continue
            utts.append({"model": model, "condition": cond, "snr": lvl, "utt_id": r.seg_id,
                         "speaker_id": segs.at[r.seg_id, "meeting"], **counts(ref, normalize(r.hyp))})
    u = pd.DataFrame(utts)
    rows = []
    for (model, lvl), g in u.groupby(["model", "snr"]):
        common = set.intersection(*(set(x["utt_id"]) for _, x in g.groupby("condition")))
        g = g[g["utt_id"].isin(common)]  # every condition on the same segments
        raw = g[g["condition"] == "raw"]
        for cond, d in g.groupby("condition"):
            base = raw if cond != "raw" and len(raw) else None
            rows.append({"model": model, "condition": cond, "snr": lvl,
                         **summarise(d, base, B, seed, alpha, speaker_ci=True)})
    res = p(cfg, "results")
    u.to_csv(res / "wer_ami_utts.csv", index=False)
    pd.DataFrame(rows).to_csv(res / "wer_ami.csv", index=False, float_format="%.5f")
    log(f"wrote {res / 'wer_ami.csv'} and wer_ami_utts.csv ({len(u)} scored segments)")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--conditions", nargs="*", default=["raw"])
    ap.add_argument("--snrs", nargs="*", default=["sdm"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.prepare:
        prepare(cfg)
    elif args.score:
        score(cfg)
    else:
        transcribe(cfg, args)


if __name__ == "__main__":
    main()
