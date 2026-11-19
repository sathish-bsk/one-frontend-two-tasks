"""Generate every LaTeX table and key-number macro for the paper from results/*.csv.

    python3 paper/make_tables.py

Never type a result number into the paper by hand: tables come from paper/tables/*.tex and numbers in the text
come from the macros in paper/numbers.tex (e.g. \\WERwhRawZero), so text and tables can never disagree.
Markers: \\sigW = significantly worse than raw, \\sigB = significantly better (scripts/significance.py: clustered paired
bootstrap, Holm-corrected), no marker = n.s.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES, OUT = REPO / "results", Path(__file__).resolve().parent
(OUT / "tables").mkdir(exist_ok=True)


def rows(name):
    return list(csv.DictReader(open(RES / name)))


def find(rs, **kw):
    for r in rs:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def pct(v):
    return f"{100 * float(v):.1f}"


def mark(r):
    if r is None or r.get("condition") == "raw" or r.get("significant") != "True":
        return ""
    return r"\sigW" if float(r["delta_vs_raw"]) > 0 else r"\sigB"


def cell(r, key):
    return "--" if r is None else pct(r[key]) + mark(r)


W, A = rows("wer.csv"), rows("wer_ami.csv")
# The summary CSVs store WER rounded to 5 decimals, which can round a value like 27.8499 % up twice (to 27.9).
# Recompute every WER from the per-utterance error counts at full precision.
for src, utts in ((W, "wer_utts.csv"), (A, "wer_ami_utts.csv")):
    tot = {}
    for u in rows(utts):
        k = (u["model"], u["condition"], u["snr"])
        e, n = tot.get(k, (0, 0))
        tot[k] = (e + int(u["word_err"]), n + int(u["ref_words"]))
    for r in src:
        e, n = tot[(r["model"], r["condition"], r["snr"])]
        r["wer"] = repr(e / n)
D = [r for r in rows("der.csv") if float(r["collar"]) == 0]
DS = [r for r in rows("der_sortformer.csv") if float(r["collar"]) == 0]
# Markers come from scripts/significance.py (speakers/meetings resampled, Holm-corrected within each family),
# not from the per-run "significant" column written by the scoring scripts.
SIG = {(r["task"], r["system"], r["condition"], r["snr"]): r["significant"] for r in rows("significance.csv")}
for task, src, system in (("wer-svarah", W, None), ("wer-ami", A, None), ("der", D, "pyannote"), ("der", DS, "sortformer")):
    for r in src:
        if r["condition"] != "raw":
            r["significant"] = SIG[(task, system or r["model"], r["condition"], r["snr"])]
SNR = ["clean", "20db", "10db", "5db", "0db"]
SNRH = ["Clean", "20", "10", "5", "0"]
FE = [("raw", "Raw"), ("dfn", "DFN3"), ("dfn_lim12", "DFN3-12dB"), ("re", "RE"), ("demucs", "Demucs"),
      ("blend", "Blend 50\\%")]


def save(name, body):
    (OUT / "tables" / f"{name}.tex").write_text(body)
    print("wrote", f"tables/{name}.tex")


# ---- Table: Svarah WER, Whisper large-v3 + Parakeet ---------------------------------------------------------
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:wer}}", r"  \label{tab:wer}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{3.5pt}", r"  \begin{tabular}{llrrrrr}", r"    \toprule",
         r"    & & \multicolumn{5}{c}{SNR (dB)} \\ \cmidrule(lr){3-7}",
         "    Model & Front-end & " + " & ".join(SNRH) + r" \\", r"    \midrule"]
for i, (m, mn) in enumerate([("large-v3", "Whisper"), ("parakeet-tdt-0.6b-v2", "Parakeet")]):
    if i:
        lines.append(r"    \midrule")
    for j, (c, cn) in enumerate(FE):
        lab = mn if j == 0 else ""
        lines.append(f"    {lab} & {cn} & " + " & ".join(cell(find(W, model=m, condition=c, snr=s), "wer")
                                                     for s in SNR) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_wer", "\n".join(lines))

# ---- Table: AMI DER, pyannote + Sortformer (full width; appears at the top of the page after it is defined) ---
LV = [("clean", "Clean"), ("10db", "10"), ("5db", "5"), ("0db", "0"), ("-5db", "$-$5"), ("sdm", "Far-field")]
FE2 = [("raw", "Raw"), ("dfn", "DFN3"), ("dfn_lim12", "DFN3-12dB"), ("demucs", "Demucs"), ("nr", "SG"),
       ("blend", "Blend 50\\%"), ("nrblend", "SG blend 50\\%")]
lines = [r"\begin{table*}[t]", r"  \caption{\CAPTION{tab:der}}", r"  \label{tab:der}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{4pt}",
         r"  \begin{tabular}{l" + "r" * 6 + "c" + "r" * 6 + "}", r"    \toprule",
         r"    & \multicolumn{6}{c}{pyannote community-1} & & \multicolumn{6}{c}{Streaming Sortformer v2} \\",
         r"    \cmidrule(lr){2-7} \cmidrule(lr){9-14}",
         "    Front-end & " + " & ".join(h for _, h in LV) + " & & " + " & ".join(h for _, h in LV) + r" \\",
         r"    \midrule"]
for c, cn in FE2:
    a = [cell(find(D, condition=c, snr=s), "der") for s, _ in LV]
    b = [cell(find(DS, condition=c, snr=s), "der") for s, _ in LV]
    lines.append(f"    {cn} & " + " & ".join(a) + " & & " + " & ".join(b) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
save("tab_der", "\n".join(lines))

# ---- Table: split front-end (pyannote) -----------------------------------------------------------------------
SPL = [("raw", "Raw (both stages)"), ("dfn", "DFN3, both"), ("dfn_segonly", "DFN3, seg.\\ only"),
       ("dfn_embonly", "DFN3, emb.\\ only"), ("nr_segonly", "SG, seg.\\ only"), ("nr_embonly", "SG, emb.\\ only")]
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:split}}", r"  \label{tab:split}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}", r"  \begin{tabular}{llrrrr}", r"    \toprule",
         r"    Level & Front-end & DER & Miss & FA & Conf. \\", r"    \midrule"]
for k, (s, sl) in enumerate([("clean", "Clean"), ("-5db", "$-$5 dB")]):
    if k:
        lines.append(r"    \midrule")
    for j, (c, cn) in enumerate(SPL):
        r = find(D, condition=c, snr=s)
        lines.append(f"    {sl if j == 0 else ''} & {cn} & {cell(r, 'der')} & {pct(r['missed'])} & "
                     f"{pct(r['false_alarm'])} & {pct(r['confusion'])} \\\\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_split", "\n".join(lines))

# ---- Appendix: Sortformer error breakdown (end-to-end, so no split; cited in 4.3) -----------------------------
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:sfbreak}}", r"  \label{tab:sfbreak}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}", r"  \begin{tabular}{llrrrr}", r"    \toprule",
         r"    Level & Front-end & DER & Miss & FA & Conf. \\", r"    \midrule"]
for k, (s, sl) in enumerate([("clean", "Clean"), ("-5db", "$-$5 dB"), ("sdm", "Far-field")]):
    if k:
        lines.append(r"    \midrule")
    for j, (c, cn) in enumerate([("raw", "Raw"), ("dfn", "DFN3"), ("nr", "SG")]):
        r = find(DS, condition=c, snr=s)
        lines.append(f"    {sl if j == 0 else ''} & {cn} & {cell(r, 'der')} & {pct(r['missed'])} & "
                     f"{pct(r['false_alarm'])} & {pct(r['confusion'])} \\\\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_sfbreak", "\n".join(lines))

# ---- Table: blend sweep --------------------------------------------------------------------------------------
BW = [("dfn", "0"), ("blend_w10", "10"), ("blend_w25", "25"), ("blend", "50"), ("blend_w75", "75"), ("raw", "100")]
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:blend}}", r"  \label{tab:blend}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{2pt}", r"  \begin{tabular}{lrrrrrrr}", r"    \toprule",
         r"    & & \multicolumn{6}{c}{Share of raw signal (\%)} \\ \cmidrule(lr){3-8}",
         "    System & Level & " + " & ".join(h for _, h in BW) + r" \\", r"    \midrule"]
for m, mn in [("large-v3", "Whisper"), ("parakeet-tdt-0.6b-v2", "Parakeet")]:
    for src, s, sl in [(W, "5db", "5 dB"), (W, "0db", "0 dB"), (A, "sdm", "Far-field")]:  # Svarah; AMI far-field
        lines.append(f"    {mn} WER & {sl} & " + " & ".join(cell(find(src, model=m, condition=c, snr=s), "wer")
                                                          for c, _ in BW) + r" \\")
lines.append(r"    \midrule")
for rs, mn in [(D, "pyannote DER"), (DS, "Sortformer DER")]:
    for s, sl in [("5db", "5 dB"), ("0db", "0 dB"), ("sdm", "Far-field")]:
        lines.append(f"    {mn} & {sl} & " + " & ".join(cell(find(rs, condition=c, snr=s), "der")
                                                     for c, _ in BW) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_blend", "\n".join(lines))

# ---- Table: signal quality vs WER (Svarah, 0 dB) -------------------------------------------------------------
def sar_standard(snr="0db"):
    """Standard SAR (Vincent et al.; Iwamoto et al.): (target speech + leftover noise) / artefacts, in dB.
    src.quality stored the speech-only variant `sar` = |a s|^2/|e_art|^2 and `sir` = |a s|^2/|b n|^2 per item, so
    SAR_std = sar + 10 log10(1 + 10^(-sir/10)), ignoring the speech-noise cross term (independent signals).
    Averaged over items in dB, as src.quality averages `sar`."""
    out = {}
    for f in ["quality/quality_svarah_items.csv", "quality/quality_svarah_demucs_items.csv"]:
        for r in rows(f):
            if r["snr"] != snr or r["condition"] == "raw" or r["sar"] in ("", "nan") or r["sir"] in ("", "nan"):
                continue
            out.setdefault(r["condition"], []).append(float(r["sar"]) + 10 * math.log10(1 + 10 ** (-float(r["sir"]) / 10)))
    return {c: sum(v) / len(v) for c, v in out.items()}


SAR_STD = sar_standard()
Q = {r["condition"]: r for r in rows("quality_svarah.csv") if r["snr"] == "0db"}
Q.update({r["condition"]: r for r in rows("quality_svarah_demucs.csv") if r["snr"] == "0db"})
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:quality}}", r"  \label{tab:quality}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}", r"  \begin{tabular}{lrrrrrr}", r"    \toprule",
         r"    Front-end & DNSMOS & PESQ & STOI & SI-SDR & SAR & WER \\", r"    \midrule"]
for c, cn in [("raw", "Raw"), ("dfn", "DFN3"), ("dfn_lim12", "DFN3-12dB"), ("re", "RE"), ("demucs", "Demucs"),
              ("blend", "Blend 50\\%")]:
    q = Q[c]
    sar = "--" if c == "raw" else f"{SAR_STD[c]:.1f}"
    lines.append(f"    {cn} & {float(q['dnsmos_ovrl']):.2f} & {float(q['pesq']):.2f} & {float(q['stoi']):.2f} & "
                 f"{float(q['si_sdr']):.1f} & {sar} & {cell(find(W, model='large-v3', condition=c, snr='0db'), 'wer')} \\\\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_quality", "\n".join(lines))

# ---- Appendix: AMI WER, Whisper turbo/small ------------------------------------------------------------------
lines = [r"\begin{table}[t]", r"  \caption{\CAPTION{tab:amiwer}}", r"  \label{tab:amiwer}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{2.5pt}", r"  \begin{tabular}{lrrrrrr}", r"    \toprule",
         r"    Model & Headset & Far-field & DFN3 & DFN3-12dB & Demucs & Blend \\", r"    \midrule"]
for m, mn in [("large-v3", "Whisper"), ("parakeet-tdt-0.6b-v2", "Parakeet")]:
    g = lambda c, s: cell(find(A, model=m, condition=c, snr=s), "wer")
    lines.append(f"    {mn} & {g('raw', 'clean')} & {g('raw', 'sdm')} & {g('dfn', 'sdm')} & {g('dfn_lim12', 'sdm')} & "
                 f"{g('demucs', 'sdm')} & {g('blend', 'sdm')} \\\\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_amiwer", "\n".join(lines))

lines = [r"\begin{table}[t]", r"  \caption{\CAPTION{tab:whispersizes}}", r"  \label{tab:whispersizes}",
         r"  \centering", r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}", r"  \begin{tabular}{llrrrrr}",
         r"    \toprule", "    Model & Front-end & " + " & ".join(SNRH) + r" \\", r"    \midrule"]
for i, (m, mn) in enumerate([("large-v3-turbo", "Turbo"), ("small", "Small")]):
    if i:
        lines.append(r"    \midrule")
    for j, (c, cn) in enumerate(FE):
        lines.append(f"    {mn if j == 0 else ''} & {cn} & " +
                     " & ".join(cell(find(W, model=m, condition=c, snr=s), "wer") for s in SNR) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_whispersizes", "\n".join(lines))

# ---- Table: front-ends (settings; static facts from configs/grid.yaml and results/env) -----------------------
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:frontends}}", r"  \label{tab:frontends}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}", r"  \begin{tabular}{@{}lll>{\raggedright\arraybackslash}p{3.3cm}@{}}", r"    \toprule",
         r"    Front-end & Type & Tasks & Setting \\", r"    \midrule",
         r"    Raw & -- & both & levelled input only (baseline) \\",
         r"    DFN3~\cite{schroeter2023deepfilternet} & neural, spectral & both & DeepFilterNet3, default \\",
         r"    DFN3-12dB & neural, spectral & both & attenuation limit 12\,dB \\",
         r"    RE~\cite{resemble-enhance} & neural, spectral & ASR & Resemble-Enhance denoiser \\",
         r"    Demucs~\cite{defossez2020demucs} & neural, waveform & both & DNS64 checkpoint \\",
         r"    SG~\cite{sainburg2024noisereduce} & non-neural & SD & spectral gating (noisereduce) \\",
         r"    Blend & mixture & both & $w\,\mathrm{raw}+(1{-}w)\,\mathrm{DFN3}$, $w{=}0.5$ \\",
         r"    SG blend & mixture & SD & $0.5\,\mathrm{raw}+0.5\,\mathrm{SG}$ \\",
         r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_frontends", "\n".join(lines))

# ---- Table: back-ends (settings; static facts from configs/grid.yaml, src/ and results/env) -------------------
lines = [r"\begin{table}[H]", r"  \caption{\CAPTION{tab:backends}}", r"  \label{tab:backends}", r"  \centering",
         r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}",
         r"  \begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.35cm}l>{\raggedright\arraybackslash}p{3.15cm}@{}}",
         r"    \toprule", r"    System & Type & Setting \\", r"    \midrule",
         r"    Whisper large-v3, turbo, small~\cite{radford2023whisper} & ASR, enc.--dec. & faster-whisper~\cite{faster-whisper} 1.2.1; beam 5, temp.\ 0, no VAD \\",
         r"    Parakeet-TDT 0.6B v2~\cite{xu2023tdt,rekesh2023fastconformer} & ASR, transducer & NeMo 3.0.0; greedy \\",
         r"    pyannote community-1~\cite{bredin2023pyannote,plaquet2023powerset} & SD, modular & pyannote.audio 4.0.7 \\",
         r"    Sortformer v2~\cite{park2025sortformer,medennikov2025streaming} & SD, end-to-end & streaming, 30.4\,s chunks \\",
         r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
save("tab_backends", "\n".join(lines))

# ---- Key-number macros for the text --------------------------------------------------------------------------
def w(m, c, s): return pct(find(W, model=m, condition=c, snr=s)["wer"])
def d(rs, c, s, k="der"): return pct(find(rs, condition=c, snr=s)[k])
D25 = [r for r in rows("der.csv") if abs(float(r["collar"]) - 0.25) < 1e-9]  # 0.25 s collar (robustness check, 4.3)

blend_pen = max(100 * float(r["delta_vs_raw"]) for src in (W, A, D, DS) for r in src
                if r["condition"] in ("blend", "blend_w75") and r.get("delta_vs_raw"))
sub = list(csv.DictReader(open(REPO / "data" / "svarah_subset.csv")))
M = {
    "WERwhRawClean": w("large-v3", "raw", "clean"), "WERwhDfnClean": w("large-v3", "dfn", "clean"),
    "WERwhRawZero": w("large-v3", "raw", "0db"), "WERwhDfnZero": w("large-v3", "dfn", "0db"),
    "WERwhReZero": w("large-v3", "re", "0db"), "WERwhDemucsZero": w("large-v3", "demucs", "0db"),
    "WERwhLimZero": w("large-v3", "dfn_lim12", "0db"), "WERwhBlendZero": w("large-v3", "blend", "0db"),
    "WERpkRawClean": w("parakeet-tdt-0.6b-v2", "raw", "clean"), "WERpkRawZero": w("parakeet-tdt-0.6b-v2", "raw", "0db"),
    "WERpkDfnZero": w("parakeet-tdt-0.6b-v2", "dfn", "0db"),
    "DERpaRawClean": d(D, "raw", "clean"), "DERpaDfnClean": d(D, "dfn", "clean"),
    "MISSpaRawClean": d(D, "raw", "clean", "missed"), "MISSpaDfnClean": d(D, "dfn", "clean", "missed"),
    "MISSpaRawCleanCollar": d(D25, "raw", "clean", "missed"), "MISSpaDfnCleanCollar": d(D25, "dfn", "clean", "missed"),
    "WERwhAmiRawFar": pct(find(A, model="large-v3", condition="raw", snr="sdm")["wer"]),
    "WERwhAmiDfnFar": pct(find(A, model="large-v3", condition="dfn", snr="sdm")["wer"]),
    "FApaRawClean": d(D, "raw", "clean", "false_alarm"), "FApaDfnClean": d(D, "dfn", "clean", "false_alarm"),
    "DERpaRawMinusFive": d(D, "raw", "-5db"), "DERpaDfnMinusFive": d(D, "dfn", "-5db"),
    "DERpaNrMinusFive": d(D, "nr", "-5db"), "MISSpaRawMinusFive": d(D, "raw", "-5db", "missed"),
    "DERpaRawFar": d(D, "raw", "sdm"), "DERpaDfnFar": d(D, "dfn", "sdm"),
    "DERsfRawClean": d(DS, "raw", "clean"), "DERsfDfnClean": d(DS, "dfn", "clean"),
    "DERsfRawFar": d(DS, "raw", "sdm"), "DERsfDfnFar": d(DS, "dfn", "sdm"),
    # blend sweep (4.4)
    "WERwhBlendTenZero": w("large-v3", "blend_w10", "0db"),
    "WERpkBlendSevFiveZero": w("parakeet-tdt-0.6b-v2", "blend_w75", "0db"),
    "DERpaBlendFar": d(D, "blend", "sdm"), "DERpaBlendSevFiveFar": d(D, "blend_w75", "sdm"),
    "WERpkAmiRawFar": pct(find(A, model="parakeet-tdt-0.6b-v2", condition="raw", snr="sdm")["wer"]),
    "WERpkAmiBlendFar": pct(find(A, model="parakeet-tdt-0.6b-v2", condition="blend", snr="sdm")["wer"]),
    "WERpkAmiBlendSevFiveFar": pct(find(A, model="parakeet-tdt-0.6b-v2", condition="blend_w75", snr="sdm")["wer"]),
    "DERpaNrClean": d(D, "nr", "clean"), "DERpaNrblendClean": d(D, "nrblend", "clean"),
    "BlendBestGain": f"{max([-100 * float(r['delta_vs_raw']) for src in (W, A, D, DS) for r in src if ('blend' in r['condition']) and r.get('delta_vs_raw') and r.get('significant') == 'True' and float(r['delta_vs_raw']) < 0] or [0.0]):.1f}",
    # pyannote split front-end (4.3)
    "DERpaSegOnlyMinusFive": d(D, "dfn_segonly", "-5db"), "DERpaEmbOnlyMinusFive": d(D, "dfn_embonly", "-5db"),
    "MISSpaDfnMinusFive": d(D, "dfn", "-5db", "missed"),
    "CONFpaRawClean": d(D, "raw", "clean", "confusion"), "CONFpaNrEmbOnlyClean": d(D, "nr_embonly", "clean", "confusion"),
    "CONFpaRawMinusFive": d(D, "raw", "-5db", "confusion"),
    # Sortformer error breakdown (no split possible: end-to-end), cited in 4.3
    "MISSsfRawClean": d(DS, "raw", "clean", "missed"), "MISSsfDfnClean": d(DS, "dfn", "clean", "missed"),
    "FAsfRawClean": d(DS, "raw", "clean", "false_alarm"), "FAsfDfnClean": d(DS, "dfn", "clean", "false_alarm"),
    "CONFsfRawClean": d(DS, "raw", "clean", "confusion"), "CONFsfDfnClean": d(DS, "dfn", "clean", "confusion"),
    "CONFsfNrClean": d(DS, "nr", "clean", "confusion"),
    "MISSsfRawMinusFive": d(DS, "raw", "-5db", "missed"), "MISSsfDfnMinusFive": d(DS, "dfn", "-5db", "missed"),
    "CONFsfRawFar": d(DS, "raw", "sdm", "confusion"), "CONFsfNrFar": d(DS, "nr", "sdm", "confusion"),
    "DERpaSegOnlyClean": d(D, "dfn_segonly", "clean"), "DERpaEmbOnlyClean": d(D, "dfn_embonly", "clean"),
    "CONFpaNrEmbOnlyMinusFive": d(D, "nr_embonly", "-5db", "confusion"),
    "WERamiWhRawFar": pct(find(A, model="large-v3", condition="raw", snr="sdm")["wer"]),
    "WERamiWhDfnFar": pct(find(A, model="large-v3", condition="dfn", snr="sdm")["wer"]),
    "DNSMOSrawZero": f"{float(Q['raw']['dnsmos_ovrl']):.2f}", "DNSMOSdfnZero": f"{float(Q['dfn']['dnsmos_ovrl']):.2f}",
    "PESQrawZero": f"{float(Q['raw']['pesq']):.2f}", "PESQdfnZero": f"{float(Q['dfn']['pesq']):.2f}",
    "STOIrawZero": f"{float(Q['raw']['stoi']):.2f}", "STOIdfnZero": f"{float(Q['dfn']['stoi']):.2f}",
    "SISDRrawZero": f"{float(Q['raw']['si_sdr']):.1f}", "SISDRdfnZero": f"{float(Q['dfn']['si_sdr']):.1f}",
    "SARdfnZero": f"{SAR_STD['dfn']:.1f}", "SARblendZero": f"{SAR_STD['blend']:.1f}",
    "BlendMaxPenalty": f"{blend_pen:.1f}",
    "NumUtts": f"{len(sub):,}", "NumLanguages": str(len({r.get('native_language', '') for r in sub} - {''})),
}
txt = "".join(
    f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())
(OUT / "numbers.tex").write_text(txt)
print("wrote numbers.tex with", len(M), "macros")
