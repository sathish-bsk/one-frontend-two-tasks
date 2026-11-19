"""Figure 1 for the paper: Whisper large-v3 WER vs SNR on Svarah, one line per front-end, 95% speaker-level CI bars (speakers resampled).

    .venv-paper/bin/python paper/make_figure.py      (needs matplotlib and pdflatex: labels are typeset in the paper's Times font)

Labels, order and names match the paper's tables (Raw, DFN3, DFN3-12dB, RE, Demucs, Blend 50%).
Colours: categorical slots 1-6 of the dataviz reference palette (validated: CVD/normal-vision pass; low-contrast
hues are relieved by the legend, distinct marker shapes and Table 4, which holds the same numbers).
"""
import csv
from pathlib import Path

import matplotlib


import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper" / "figures" / "fig1_wer_vs_snr.pdf"

SERIES = [  # condition, label, colour, marker
    ("raw", "Raw", "#2a78d6", "o"),
    ("dfn", "DFN3", "#eb6834", "s"),
    ("dfn_lim12", "DFN3-12dB", "#1baf7a", "^"),
    ("re", "RE", "#eda100", "D"),
    ("demucs", "Demucs", "#e87ba4", "v"),
    ("blend", "Blend 50%", "#008300", "P"),
]
SNRS = [("0db", "0"), ("5db", "5"), ("10db", "10"), ("20db", "20"), ("clean", "Clean")]  # noisiest on the left

rows = [r for r in csv.DictReader(open(REPO / "results" / "wer.csv")) if r["model"] == "large-v3"]
get = {(r["condition"], r["snr"]): r for r in rows}

# Text is typeset by pdflatex with the same Times font as the paper (Interspeech class: \usepackage{times}).
matplotlib.use("pgf")
plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                     "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{times}", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.15, 1.8))  # one Interspeech column
n = len(SERIES)
for k, (c, label, colour, marker) in enumerate(SERIES):
    xs, ys, lo, hi = [], [], [], []
    for i, (s, _) in enumerate(SNRS):
        r = get[(c, s)]
        w = 100 * float(r["wer"])
        xs.append(i + (k - (n - 1) / 2) * 0.07)  # small dodge so CI bars do not overlap
        ys.append(w)
        lo.append(w - 100 * float(r["wer_spk_lo"]))
        hi.append(100 * float(r["wer_spk_hi"]) - w)
    ax.errorbar(xs, ys, yerr=[lo, hi], color=colour, marker=marker, ms=3.5, lw=1.2, elinewidth=0.7,
                capsize=1.5, label=label, zorder=3 if c == "raw" else 2)
ax.set_xticks(range(len(SNRS)), [h for _, h in SNRS])
ax.set_xlabel("SNR (dB)")
ax.set_ylabel("WER (%)")
ax.grid(axis="y", alpha=0.3, lw=0.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(ncol=2, frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.02, 1.04), handlelength=1.2, columnspacing=0.6, handletextpad=0.4, labelspacing=0.25)
fig.tight_layout(pad=0.3)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print("wrote", OUT)
