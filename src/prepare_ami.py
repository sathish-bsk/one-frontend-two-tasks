"""Step 1 (diarization data): download AMI test meetings and store them as 16 kHz float WAV.

Two recordings of each meeting (time-synchronised, same reference labels):
  clean -> Mix-Headset  (close-talking headsets mixed; MUSAN noise is added to this by src.mix)
  sdm   -> Array1-01    (one far-field table microphone: real room noise and reverb; only if `sdm`
                         is in ami.snrs)

    python -m src.prepare_ami                       # 16 test meetings (config ami.subset = test)
    python -m src.prepare_ami --subset mini         # first 3 meetings, for quick checks
    GRID=configs/smoke.yaml python -m src.prepare_ami   # 1 meeting cropped to 10 min

Reference RTTMs (only_words) and UEMs come from the pyannote/AMI-diarization-setup repo, which
is cloned into data/raw if missing. Audio URLs are the ones used by that repo's download_ami.sh.
"""
from __future__ import annotations

import shutil
import subprocess
import urllib.request

from src.common import AUDIO_EXT, REPO, audio_dir, base_parser, level_inputs, load_config, log, read_audio, write_audio

SETUP_REPO = "https://github.com/pyannote/AMI-diarization-setup"
URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.{stream}.wav"
STREAMS = {"clean": "Mix-Headset", "sdm": "Array1-01"}  # level name -> AMI recording


def meetings(cfg, subset: str) -> list[str]:
    setup = REPO / cfg["ami"]["setup_dir"]
    if not setup.exists():
        subprocess.run(["git", "clone", "--depth", "1", SETUP_REPO, str(setup)], check=True)
    if subset == "smoke":
        return [cfg["ami"]["smoke_meeting"]]
    ms = [l.strip() for l in (setup / "lists" / "test.meetings.txt").read_text().splitlines() if l.strip()]
    return ms[:3] if subset == "mini" else ms


def remote_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        return int(r.headers["Content-Length"])


def download(m: str, stream: str, dst, attempts: int = 20) -> None:
    """Download with size check and resume: the AMI mirror can drop connections without an error."""
    url = URL.format(m=m, stream=stream)
    size = remote_size(url)
    if dst.exists() and dst.stat().st_size == size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    if dst.exists():  # an earlier truncated download: continue from it
        dst.rename(tmp)
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have == size:
            break
        log(f"downloading {m}.{stream}: {have / 1e6:.1f}/{size / 1e6:.1f} MB (attempt {attempt})")
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open("ab" if have else "wb") as f:
                if have and r.status != 206:
                    raise RuntimeError("server ignored the Range header")
                shutil.copyfileobj(r, f, length=1 << 20)
        except (OSError, RuntimeError) as e:
            log(f"  interrupted: {e}")
    if not tmp.exists() or tmp.stat().st_size != size:
        raise SystemExit(f"{m}.{stream}: download incomplete after {attempts} attempts")
    tmp.rename(dst)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--subset", choices=["test", "mini", "smoke"], default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    subset = args.subset or cfg["ami"]["subset"]
    sr = cfg["sample_rate"]
    crop = cfg["ami"].get("smoke_crop_sec") if subset == "smoke" else None

    ms = meetings(cfg, subset)[: args.limit]
    levels = [lv for lv in STREAMS if lv in map(str, cfg["ami"]["snrs"])]
    for level in levels:
        stream = STREAMS[level]
        out_dir = audio_dir(cfg, "ami", level, "raw")
        total = 0.0
        for m in ms:
            wav = REPO / cfg["ami"]["audio_dir"] / m / "audio" / f"{m}.{stream}.wav"
            download(m, stream, wav)
            dst = out_dir / f"{m}{AUDIO_EXT}"
            if dst.exists() and not args.overwrite:
                continue
            x = read_audio(wav, sr)
            if crop:
                x = x[: int(crop * sr)]
            x, gain_db, limited = level_inputs(cfg, x, sr)  # after cropping, so the smoke clip is at target
            write_audio(dst, x, sr)
            total += len(x) / sr
            log(f"{m}.{stream}: {len(x) / sr / 60:.1f} min, gain {gain_db:+.1f} dB{' (peak above 1.0, kept in float)' if limited else ''} -> {dst}")
        log(f"{len(ms)} meetings ({stream}) ready in {out_dir} ({total / 3600:.2f} h newly written)")


if __name__ == "__main__":
    main()
