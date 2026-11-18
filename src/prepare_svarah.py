"""Step 1 (ASR data): choose a fixed, balanced Svarah subset and save it as clean 16 kHz float WAV.

    python -m src.prepare_svarah                 # full ~2.5 h subset
    GRID=configs/smoke.yaml python -m src.prepare_svarah

Sampling: utterances are grouped by (native language x gender). Inside each group, speakers are
interleaved so one talkative speaker cannot dominate. Groups are then visited round-robin, one
utterance at a time, until the target duration is reached. Every group therefore appears, and
the subset is deterministic for a given seed.

The chosen list is written to <data>/svarah_subset.csv. If that file already exists it is reused
as-is (the subset is frozen); only missing audio files are written.
"""
from __future__ import annotations

import hashlib
import io
import os
import random
import re
from collections import defaultdict

import pandas as pd
import soundfile as sf

from src.common import AUDIO_EXT, audio_dir, base_parser, level_inputs, load_config, log, p, resample, write_audio

# Column names differ between Svarah and the smoke-test stand-in; take the first that exists.
CANDIDATES = {
    "text": ["text", "transcription", "sentence", "normalized_text"],
    "speaker_id": ["speaker_id", "speaker", "client_id"],
    "native_language": ["primary_language", "native_language", "language", "lang"],
    "gender": ["gender", "sex"],
    "age_group": ["age-group", "age_group", "age"],
    "native_state": ["native_place_state", "state"],
    "duration": ["duration"],
    "id": ["id", "utt_id", "audio_id"],
}


SPEAKER_PROXY_COLS = ["primary_language", "gender", "age-group", "native_place_state", "native_place_district",
                      "highest_qualification", "job_category", "occupation_domain"]


def pick(cols: list[str], key: str) -> str | None:
    for c in CANDIDATES[key]:
        if c in cols:
            return c
    return None


def safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")


def load(cfg):
    from datasets import Audio, load_dataset

    sv = cfg["svarah"]
    ds = load_dataset(sv["hf_name"], split=sv["split"], token=os.environ.get("HF_TOKEN") or True)
    log(f"features: {ds.features}")  # plan step 1: confirm column names and sampling rate
    audio_col = next(c for c, f in ds.features.items() if isinstance(f, Audio))
    ds = ds.cast_column(audio_col, Audio(decode=False))  # raw bytes; we decode with soundfile
    return ds, audio_col


def build_table(ds, audio_col) -> pd.DataFrame:
    cols = list(ds.features)
    m = {k: pick(cols, k) for k in CANDIDATES}
    log(f"column mapping: {m}")
    if m["text"] is None:
        raise SystemExit(f"No transcript column found in {cols}")
    if m["native_language"] is None or m["gender"] is None:
        log("WARNING: no native-language/gender column; stratification falls back to 'unknown'. "
            "For real Svarah this must not happen - check the printed features.")

    meta_cols = [c for c in m.values() if c]
    meta = ds.remove_columns([c for c in cols if c not in meta_cols + SPEAKER_PROXY_COLS]).to_pandas()
    proxy = None
    if m["speaker_id"] is None:
        # Svarah has no speaker column. Its file names identify recordings, not speakers. The full
        # speaker-metadata tuple gives 115 distinct values for 117 speakers (checked 12 Nov 2026), so
        # it is used as a speaker proxy: at most two pairs of speakers are merged.
        have = [c for c in SPEAKER_PROXY_COLS if c in meta.columns]
        if have:
            key = meta[have].astype(str).agg("|".join, axis=1)
            proxy = key.map(lambda k: "spk_" + hashlib.sha1(k.encode()).hexdigest()[:8])
            log(f"no speaker column: using metadata tuple {have} as speaker proxy -> {proxy.nunique()} speakers")
    rows = []
    for i, r in meta.iterrows():
        a = ds[int(i)][audio_col]
        if m["duration"]:
            dur = float(r[m["duration"]])
        else:
            dur = sf.info(io.BytesIO(a["bytes"])).duration
        if m["id"]:
            uid = safe_id(r[m["id"]])
        elif a.get("path"):
            uid = safe_id(os.path.splitext(os.path.basename(a["path"]))[0])
        else:
            uid = f"utt{i:05d}"
        rows.append({
            "row": int(i),
            "utt_id": uid,
            "speaker_id": str(r[m["speaker_id"]]) if m["speaker_id"] else (proxy[i] if proxy is not None else "unknown"),
            "native_language": str(r[m["native_language"]]) if m["native_language"] else "unknown",
            "gender": str(r[m["gender"]]) if m["gender"] else "unknown",
            "age_group": str(r[m["age_group"]]) if m["age_group"] else "",
            "native_state": str(r[m["native_state"]]) if m["native_state"] else "",
            "duration": round(dur, 3),
            "text": str(r[m["text"]]).strip(),
        })
    df = pd.DataFrame(rows)
    if df["utt_id"].duplicated().any():
        df["utt_id"] = [f"{u}_{r}" for u, r in zip(df["utt_id"], df["row"])]
    return df


def stratified_subset(df: pd.DataFrame, target_sec: float, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    df = df[df["text"].str.len() > 0]
    queues = {}
    for key, g in df.groupby(["native_language", "gender"], sort=True):
        by_spk = defaultdict(list)
        for idx in g.index:
            by_spk[g.at[idx, "speaker_id"]].append(idx)
        spks = sorted(by_spk)
        rng.shuffle(spks)
        for s in spks:
            rng.shuffle(by_spk[s])
        # interleave speakers: 1st utt of each speaker, then 2nd, ...
        order = [by_spk[s][k] for k in range(max(map(len, by_spk.values()))) for s in spks if k < len(by_spk[s])]
        queues[key] = order
    chosen, total = [], 0.0
    keys = sorted(queues)
    while total < target_sec and any(queues.values()):
        for k in keys:
            if queues[k] and total < target_sec:
                idx = queues[k].pop(0)
                chosen.append(idx)
                total += df.at[idx, "duration"]
    return df.loc[chosen].sort_values("utt_id")


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_csv = p(cfg, "data") / "svarah_subset.csv"
    out_dir = audio_dir(cfg, "svarah", "clean", "raw")

    ds, audio_col = load(cfg)
    if out_csv.exists():
        sub = pd.read_csv(out_csv, keep_default_na=False)
        log(f"reusing frozen subset {out_csv} ({len(sub)} utts)")
    else:
        full = build_table(ds, audio_col)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        # whole-test-set group sizes, for the paper's data description
        full.groupby(["native_language", "gender"]).agg(
            utts=("utt_id", "size"), hours=("duration", lambda d: round(d.sum() / 3600, 3))
        ).to_csv(out_csv.parent / "svarah_full_groups.csv")
        sub =stratified_subset(full, cfg["svarah"]["target_hours"] * 3600, cfg["seed"])
        sub.to_csv(out_csv, index=False)
        log(f"wrote {out_csv}: {len(sub)} utts, {sub['duration'].sum() / 3600:.2f} h, "
            f"{sub['speaker_id'].nunique()} speakers, {sub['native_language'].nunique()} native languages")
        print(sub.groupby(["native_language", "gender"]).agg(utts=("utt_id", "size"),
                                                              minutes=("duration", lambda d: round(d.sum() / 60, 1))).to_string())

    if args.limit:
        sub = sub.head(args.limit)
    sr = cfg["sample_rate"]
    written = 0
    for r in sub.itertuples():
        dst = out_dir / f"{r.utt_id}{AUDIO_EXT}"
        if dst.exists() and not args.overwrite:
            continue
        a = ds[int(r.row)][audio_col]
        x, file_sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
        write_audio(dst, level_inputs(cfg, resample(x.mean(axis=1), file_sr, sr), sr)[0], sr)
        written += 1
    log(f"clean audio in {out_dir}: wrote {written}, total {len(list(out_dir.glob('*' + AUDIO_EXT)))}")


if __name__ == "__main__":
    main()
