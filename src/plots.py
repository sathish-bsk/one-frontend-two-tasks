"""Step 7 (env: main): paper exhibits from the result CSVs.

    python -m src.plots

Writes
  <results>/tables/table1_wer.tex      WER (%) model x condition x SNR; best per column in bold,
                                       dagger = significantly different from raw (paired bootstrap)
  <results>/tables/table2_der.tex      DER (%) and its parts on AMI (collar 0)
  <results>/figures/fig1_wer_vs_snr.pdf/.png   WER vs SNR, one line per condition, 95% CI bars
  <results>/tables/rtf.csv             median real-time factor per step (enhancement, ASR, diarization)
Any exhibit whose input CSV is missing is skipped with a message.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common import base_parser, load_config, log, p, snr_label

COND_NAMES = {"raw": "Raw", "dfn": "DeepFilterNet3", "re": "Resemble-Enhance", "blend": "Blend 50/50",
              "dfn_lim12": "DFN3, 12 dB limit", "demucs": "Demucs (DNS64)",
              "nr": "Spectral gating (noisereduce)"}
COND_ORDER = list(COND_NAMES)


def snr_order(cfg, corpus):
    return [snr_label(s) for s in cfg[corpus]["snrs"]]


def snr_header(s: str) -> str:
    return {"clean": "Clean", "sdm": "Far-field"}.get(s, s.replace("db", " dB"))


def is_sig(r) -> bool:
    """`significant` is missing for raw rows and may load as bool, numpy bool or string."""
    return str(r.get("significant", "")).strip() == "True"


def cell(v: float, best: bool, sig: bool) -> str:
    s = f"{100 * v:.1f}"
    if best:
        s = f"\\textbf{{{s}}}"
    return s + ("$^\\dagger$" if sig else "")


def table1(cfg, res):
    f = res / "wer.csv"
    if not f.exists():
        return log("skip Table 1: no wer.csv")
    wer = pd.read_csv(f)
    wer = wer[wer["condition"].isin(COND_ORDER)]  # extra runs (e.g. the blend-weight sweep) stay out of Table 1
    snrs = [s for s in snr_order(cfg, "svarah") if s in set(wer["snr"])]
    lines = ["\\begin{tabular}{ll" + "r" * len(snrs) + "}", "\\toprule",
             "Model & Front-end & " + " & ".join(snr_header(s) for s in snrs) + " \\\\", "\\midrule"]
    models = [m for m in cfg["asr"]["models"] if m in set(wer["model"])] + \
             sorted(set(wer["model"]) - set(cfg["asr"]["models"]))
    for mi, m in enumerate(models):
        g = wer[wer["model"] == m]
        best = g.groupby("snr")["wer"].min()
        conds = [c for c in COND_ORDER if c in set(g["condition"])]
        for ci, c in enumerate(conds):
            cells = []
            for s in snrs:
                r = g[(g["condition"] == c) & (g["snr"] == s)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                cells.append(cell(r["wer"], abs(r["wer"] - best[s]) < 1e-12, is_sig(r)))
            lines.append((m if ci == 0 else "") + f" & {COND_NAMES[c]} & " + " & ".join(cells) + " \\\\")
        if mi < len(models) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = res / "tables" / "table1_wer.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    log(f"wrote {out}")


def figure1(cfg, res):
    f = res / "wer.csv"
    if not f.exists():
        return log("skip Figure 1: no wer.csv")
    wer = pd.read_csv(f)
    main_model = cfg["asr"]["models"][0] if cfg["asr"]["models"][0] in set(wer["model"]) else wer["model"].iloc[0]
    g = wer[wer["model"] == main_model]
    # x-axis: noisiest on the left, clean on the right
    snrs = [s for s in sorted(snr_order(cfg, "svarah"), key=lambda s: 1e9 if s == "clean" else int(s[:-2]))
            if s in set(g["snr"])]
    x = {s: i for i, s in enumerate(snrs)}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))  # one Interspeech column
    for k, c in enumerate([c for c in COND_ORDER if c in set(g["condition"])]):
        d = g[g["condition"] == c].set_index("snr").reindex(snrs).dropna(subset=["wer"])
        xs = [x[s] + (k - 1.5) * 0.06 for s in d.index]  # small dodge so CI bars do not overlap
        ax.errorbar(xs, 100 * d["wer"], yerr=[100 * (d["wer"] - d["wer_lo"]), 100 * (d["wer_hi"] - d["wer"])],
                    marker="o", ms=3, lw=1.2, capsize=2, label=COND_NAMES[c])
    ax.set_xticks(range(len(snrs)), [snr_header(s).replace(" dB", "") for s in snrs])
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("WER (%)")
    ax.set_title(f"Whisper {main_model}", fontsize=8)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6, frameon=False)
    for item in [ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels():
        item.set_fontsize(7)
    fig.tight_layout()
    out = res / "figures" / "fig1_wer_vs_snr"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    log(f"wrote {out}.pdf/.png")


def table2(cfg, res):
    f = res / "der.csv"
    if not f.exists():
        return log("skip Table 2: no der.csv")
    der = pd.read_csv(f)
    der = der[der["collar"] == 0]
    snrs = [s for s in snr_order(cfg, "ami") if s in set(der["snr"])]
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "SNR & Front-end & DER & Missed & False alarm & Confusion \\\\", "\\midrule"]
    for si, s in enumerate(snrs):
        g = der[der["snr"] == s]
        for ci, c in enumerate([c for c in COND_ORDER if c in set(g["condition"])]):
            r = g[g["condition"] == c].iloc[0]
            sig = "$^\\dagger$" if is_sig(r) else ""
            vals = " & ".join(f"{100 * r[k]:.1f}" for k in ["missed", "false_alarm", "confusion"])
            lines.append((snr_header(s) if ci == 0 else "") + f" & {COND_NAMES[c]} & {100 * r['der']:.1f}{sig} & {vals} \\\\")
        if si < len(snrs) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = res / "tables" / "table2_der.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    log(f"wrote {out}")


def rtf(cfg, res):
    frames = []
    for f in sorted((res / "timing").glob("*.csv")):
        t = pd.read_csv(f)
        frames.append(t[t["step"] != "step"])  # parallel shards may each have written a header row
    hyp = [f for f in (res / "hyp").glob("*.csv") if f.stem.split("__")[1] in COND_ORDER]  # main grid only
    for f in hyp:
        h = pd.read_csv(f)
        if len(h):
            frames.append(pd.DataFrame({"step": "asr_" + f.stem.split("__")[0], "audio_sec": h["audio_sec"],
                                        "wall_sec": h["wall_sec"], "device": ""}))
    if not frames:
        return log("skip RTF: no timing data")
    t = pd.concat(frames, ignore_index=True)
    t[["audio_sec", "wall_sec"]] = t[["audio_sec", "wall_sec"]].astype(float)
    t["file_rtf"] = t["wall_sec"] / t["audio_sec"]
    s = t.groupby(["step"]).agg(files=("wall_sec", "size"), audio_h=("audio_sec", lambda x: x.sum() / 3600),
                                wall_h=("wall_sec", lambda x: x.sum() / 3600),
                                rtf_median=("file_rtf", "median"), rtf_p95=("file_rtf", lambda x: x.quantile(0.95)),
                                rtf_max=("file_rtf", "max"))
    # Total RTF can be distorted by one stalled file; the paper should quote the median.
    s["rtf_total"] = s["wall_h"] / s["audio_h"]
    out = res / "tables" / "rtf.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    s.round(5).to_csv(out)
    print(s.round(4).to_string())
    log(f"wrote {out}")


def main():
    cfg = load_config(base_parser(__doc__).parse_args().config)
    res = p(cfg, "results")
    table1(cfg, res)
    figure1(cfg, res)
    table2(cfg, res)
    rtf(cfg, res)


if __name__ == "__main__":
    main()
