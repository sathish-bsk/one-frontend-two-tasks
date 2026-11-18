"""Coverage check: is every result cell the paper needs present AND complete? (standard library only)

    python3 scripts/coverage.py            # exit 0 = nothing missing; exit 1 = list of missing/incomplete cells
    python3 scripts/coverage.py --results /root/memoir/results

The intended grid is written out below, by design decision (paper Table 1, "Tasks" column):
  core front-ends (both tasks): raw, dfn, dfn_lim12, demucs, blend (= 50% raw + 50% DFN3)
  task-specific: re (ASR only), nr = spectral gating (diarization only), nrblend = 50% raw + 50% SG (diarization)
  blend sweep (raw share 10/25/75 %, always raw + DFN3): ASR at 5 / 0 dB, AMI WER far-field, DER at 5 / 0 dB + far-field
  split front-end (pyannote only): DFN3 and SG, seg-only / emb-only, at clean / 5 / -5 dB / far-field
A cell counts as complete only with the full test set: Svarah 1,701 utterances, AMI WER the same segment count as
raw for that model, DER 16 meetings, quality metrics at 0 dB.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SV_SNRS = ["clean", "20db", "10db", "5db", "0db"]
AMI_LEVELS = ["clean", "10db", "5db", "0db", "-5db", "sdm"]
ASR_MODELS = ["large-v3", "large-v3-turbo", "small", "parakeet-tdt-0.6b-v2"]
AMI_ASR_MODELS = ["large-v3", "parakeet-tdt-0.6b-v2"]
SWEEP = ["blend_w10", "blend_w25", "blend_w75"]
N_UTTS, N_MEETINGS = 1701, 16


def expected():
    """(file, key, completeness rule) for every cell the paper needs."""
    cells = []
    # Svarah WER: core + RE, every ASR model, every SNR (Tables 4, 9)
    for m in ASR_MODELS:
        for c in ["raw", "dfn", "dfn_lim12", "re", "demucs", "blend"]:
            for s in SV_SNRS:
                cells.append(("wer.csv", (m, c, s), "svarah"))
    # Svarah blend sweep (Table 6): Whisper large-v3 + Parakeet at 5 / 0 dB
    for m in ["large-v3", "parakeet-tdt-0.6b-v2"]:
        for c in SWEEP:
            for s in ["5db", "0db"]:
                cells.append(("wer.csv", (m, c, s), "svarah"))
    # AMI WER (Table 8 + Table 6 far-field ASR rows): far-field core + sweep, headset raw
    for m in AMI_ASR_MODELS:
        for c in ["raw", "dfn", "dfn_lim12", "demucs", "blend"] + SWEEP:
            cells.append(("wer_ami.csv", (m, c, "sdm"), "amiwer"))
        cells.append(("wer_ami.csv", (m, "raw", "clean"), "amiwer"))
    # DER, both diarizers (Tables 3, 6, 10): core + SG + SG blend at every level; DFN3 blend sweep
    for f in ["der.csv", "der_sortformer.csv"]:
        for c in ["raw", "dfn", "dfn_lim12", "demucs", "blend", "nr", "nrblend"]:
            for s in AMI_LEVELS:
                cells.append((f, (c, s), "der"))
        for c in SWEEP:
            for s in ["5db", "0db", "sdm"]:
                cells.append((f, (c, s), "der"))
    # split front-end, pyannote only (Table 5)
    for e in ["dfn", "nr"]:
        for mode in ["segonly", "embonly"]:
            for s in ["clean", "5db", "-5db", "sdm"]:
                cells.append(("der.csv", (f"{e}_{mode}", s), "der"))
    # quality metrics, Svarah 0 dB (Table 7)
    for c in ["raw", "dfn", "dfn_lim12", "re", "demucs", "blend"]:
        cells.append(("quality", (c, "0db"), "quality"))
    return cells


def load(res: Path):
    def rows(name):
        f = res / name
        return list(csv.DictReader(f.open())) if f.exists() else []

    t = {}
    for r in rows("wer.csv"):
        t[("wer.csv", (r["model"], r["condition"], r["snr"]))] = r
    for r in rows("wer_ami.csv"):
        t[("wer_ami.csv", (r["model"], r["condition"], r["snr"]))] = r
    for name in ["der.csv", "der_sortformer.csv"]:
        for r in rows(name):
            if float(r["collar"]) == 0:
                t[(name, (r["condition"], r["snr"]))] = r
    for name in ["quality_svarah.csv", "quality_svarah_demucs.csv"]:
        for r in rows(name):
            t[("quality", (r["condition"], r["snr"]))] = r
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    t = load(Path(args.results))
    cells = expected()
    missing, incomplete = [], []
    for f, key, rule in cells:
        r = t.get((f, key))
        if r is None:
            missing.append((f, key))
            continue
        if rule == "svarah" and int(r["n_utts"]) != N_UTTS:
            incomplete.append((f, key, f"{r['n_utts']} of {N_UTTS} utterances"))
        elif rule == "der" and int(r["n_meetings"]) != N_MEETINGS:
            incomplete.append((f, key, f"{r['n_meetings']} of {N_MEETINGS} meetings"))
        elif rule == "amiwer":
            ref = t.get((f, (key[0], "raw", "sdm")))
            if ref is not None and r["n_utts"] != ref["n_utts"]:
                incomplete.append((f, key, f"{r['n_utts']} of {ref['n_utts']} segments"))
    print(f"coverage: {len(cells)} cells expected, {len(cells) - len(missing) - len(incomplete)} complete, "
          f"{len(missing)} missing, {len(incomplete)} incomplete")
    for f, key in missing:
        print(f"  MISSING     {f:22s} {' / '.join(key)}")
    for f, key, why in incomplete:
        print(f"  INCOMPLETE  {f:22s} {' / '.join(key)}  ({why})")
    sys.exit(1 if missing or incomplete else 0)


if __name__ == "__main__":
    main()
