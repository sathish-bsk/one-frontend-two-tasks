"""Shared helpers: config loading, paths, audio I/O, timing.

Every script in src/ imports this. It deliberately avoids heavy imports (no torch)
so it works in all three environments (main, dfn, re).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import yaml

REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- config

def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load a YAML config. An overlay file can say `base: grid.yaml` to inherit from it.

    Path priority: argument, then $GRID, then configs/grid.yaml.
    """
    path = Path(path or os.environ.get("GRID") or REPO / "configs" / "grid.yaml")
    if not path.is_absolute():
        path = REPO / path
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _deep_merge(base, cfg)
    cfg["_config_path"] = str(path)
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the options every script shares."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="YAML config (default: $GRID or configs/grid.yaml)")
    p.add_argument("--limit", type=int, default=None, help="only process the first N items (smoke tests)")
    p.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    return p


# ---------------------------------------------------------------- paths

def p(cfg: dict, key: str) -> Path:
    """Resolve one of cfg['paths'] relative to the repo."""
    return REPO / cfg["paths"][key]


# Levels that are recordings, not mixtures: "clean" (headset / original) and "sdm" (AMI far-field table mic).
REAL_LEVELS = ("clean", "sdm")


def is_mixed(snr) -> bool:
    """True for numeric SNR levels made by src.mix; False for recorded levels such as clean or sdm."""
    return str(snr) not in REAL_LEVELS


def snr_label(snr) -> str:
    """'clean' and 'sdm' stay as they are; numbers become e.g. '10db'."""
    return str(snr) if not is_mixed(snr) else f"{int(snr)}db"


def audio_dir(cfg: dict, corpus: str, snr, cond: str) -> Path:
    """data/audio/<corpus>/<snr>/<condition>/"""
    return p(cfg, "audio") / corpus / snr_label(snr) / cond


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from any values (independent of run order or Python hash salt)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


# ---------------------------------------------------------------- audio

def read_audio(path: str | os.PathLike, sr: int = 16000) -> np.ndarray:
    """Read any soundfile-supported file as float32 mono at `sr` Hz."""
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        x = soxr.resample(x, file_sr, sr, quality="VHQ")
    return x.astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    return soxr.resample(x, sr_in, sr_out, quality="VHQ").astype(np.float32)


AUDIO_EXT = ".wav"  # every generated file: 32-bit float WAV (see write_audio)


def write_audio(path: str | os.PathLike, x: np.ndarray, sr: int = 16000) -> None:
    """Write mono audio. 32-bit float WAV keeps samples above 1.0 unchanged.

    Why float: every file is loudness-normalised to the same target, and in meetings a brief laugh or
    bump can then peak above digital full scale. Integer formats (FLAC / PCM) would clip it, or force a
    lower gain and so an unequal level. A .flac path is still written as 24-bit with a peak guard.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name and rename when complete, so an interrupted run never leaves a truncated
    # file that the next run would skip as finished.
    tmp = path.with_name(f".{path.name}.part")
    if path.suffix.lower() == ".flac":
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 1.0:
            x = x / peak * 0.999
        sf.write(str(tmp), x.astype(np.float32), sr, format="FLAC", subtype="PCM_24")
    else:
        sf.write(str(tmp), x.astype(np.float32), sr, format="WAV", subtype="FLOAT")
    os.replace(tmp, path)


PEAK_LIMIT = 0.99
MIN_LUFS_SEC = 0.4  # BS.1770 gating blocks are 400 ms; shorter clips fall back to RMS


def loudness(x: np.ndarray, sr: int = 16000) -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770, gated); RMS in dBFS for clips shorter than one block."""
    if len(x) < MIN_LUFS_SEC * sr:
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
        return 20 * np.log10(rms) if rms > 0 else -np.inf
    import pyloudnorm  # imported here: only the main env has it (the enhancer envs never normalise)
    return float(pyloudnorm.Meter(sr).integrated_loudness(x.astype(np.float64)))


def loudness_normalize(x: np.ndarray, sr: int = 16000, target: float = -26.0,
                       peak_limit: float | None = PEAK_LIMIT) -> tuple[np.ndarray, float, bool]:
    """Scale x to `target` LUFS. Returns (audio, gain in dB, flag).

    Silent input is returned unchanged (gain 0).
    peak_limit=float : if the scaled peak would exceed it, the gain is reduced so nothing clips; the file
                       then ends up quieter than the target. flag = "was limited".
    peak_limit=None  : exact target always (float audio has no ceiling). flag = "peak above 1.0".
    """
    lv = loudness(x, sr)
    if not np.isfinite(lv):
        return x, 0.0, False
    gain = 10 ** ((target - lv) / 20)
    peak = float(np.max(np.abs(x))) * gain
    if peak_limit is None:
        return (x * gain).astype(np.float32), float(20 * np.log10(gain)), bool(peak > 1.0)
    limited = peak > peak_limit
    if limited:
        gain *= peak_limit / peak
    return (x * gain).astype(np.float32), float(20 * np.log10(gain)), bool(limited)


def level_inputs(cfg: dict, x: np.ndarray, sr: int) -> tuple[np.ndarray, float, bool]:
    """Normalise a recording or mixture to exactly the target before it is written (if level.normalize_inputs).

    Returns (audio, gain dB, over_full_scale): the last flag marks files with a peak above 1.0, kept in float.
    """
    lv = cfg.get("level", {})
    if not lv.get("normalize_inputs", False):
        return x, 0.0, False
    return loudness_normalize(x, sr, lv["target_lufs"], peak_limit=None)


def level_backend(cfg: dict, x: np.ndarray, sr: int) -> np.ndarray:
    """Normalise audio in memory just before Whisper / pyannote (if level.normalize_backend)."""
    lv = cfg.get("level", {})
    if not lv.get("normalize_backend", False):
        return x
    return loudness_normalize(x, sr, lv["target_lufs"], peak_limit=None)[0]


def match_length(x: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad to exactly n samples (keeps enhanced audio sample-aligned with its input)."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def list_audio(folder: Path, limit: int | None = None) -> list[Path]:
    files = sorted(folder.glob("*.flac")) + sorted(folder.glob("*.wav"))
    return files[:limit] if limit else files


# ---------------------------------------------------------------- timing

@contextmanager
def timed(cfg: dict, step: str, item: str, audio_sec: float, **extra):
    """Append (step, item, audio seconds, wall seconds, RTF) to results/timing/<step>.csv."""
    t0 = time.perf_counter()
    yield
    wall = time.perf_counter() - t0
    out = p(cfg, "results") / "timing" / f"{step}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    row = {"step": step, "item": item, "audio_sec": round(audio_sec, 3),
           "wall_sec": round(wall, 4), "rtf": round(wall / audio_sec, 5) if audio_sec else None, **extra}
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def require_gpu(gpu_found: bool, step: str) -> None:
    """With REQUIRE_GPU=1 (the default on the GPU machine), stop instead of silently running on CPU.

    A broken CUDA setup would otherwise make a step 20-50x slower while the GPU is still being paid for.
    """
    if not gpu_found and os.environ.get("REQUIRE_GPU") == "1":
        raise SystemExit(f"{step}: no GPU visible but REQUIRE_GPU=1. Run `make gpu-check` to see why. "
                         "(Set REQUIRE_GPU=0 to allow CPU.)")


# ---------------------------------------------------------------- enhancement helpers

def enhancement_jobs(cfg: dict, corpus: str, out_cond: str, limit: int | None, overwrite: bool,
                     snrs=None) -> list[tuple[Path, Path]]:
    """(input raw file, output file) pairs for every SNR level of a corpus, skipping finished ones."""
    jobs = []
    for snr in snrs or cfg[corpus]["snrs"]:
        for src in list_audio(audio_dir(cfg, corpus, snr, "raw"), limit):
            dst = audio_dir(cfg, corpus, snr, out_cond) / f"{src.stem}{AUDIO_EXT}"
            if overwrite or not dst.exists():
                jobs.append((src, dst))
    return jobs


def chunked(fn, x: np.ndarray, sr: int, chunk_s: float = 120.0, overlap_s: float = 2.0) -> np.ndarray:
    """Apply fn (array -> array of the same length) in overlapping chunks with linear cross-fades.

    Used for hour-long AMI meetings so enhancers never see more than `chunk_s` seconds at once.
    Short inputs are passed through in one call.
    """
    chunk, ov = int(chunk_s * sr), int(overlap_s * sr)
    if len(x) <= chunk:
        return match_length(fn(x), len(x))
    out = np.zeros(len(x), dtype=np.float64)
    weight = np.zeros(len(x), dtype=np.float64)
    step = chunk - ov
    for start in range(0, len(x), step):
        end = min(start + chunk, len(x))
        y = match_length(fn(x[start:end]), end - start).astype(np.float64)
        w = np.ones(end - start)
        if start > 0:
            w[:ov] = np.linspace(0, 1, ov)
        if end < len(x):
            w[-ov:] = np.linspace(1, 0, ov)
        out[start:end] += y * w
        weight[start:end] += w
        if end == len(x):
            break
    return (out / np.maximum(weight, 1e-8)).astype(np.float32)
