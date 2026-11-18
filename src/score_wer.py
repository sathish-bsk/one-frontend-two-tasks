"""Step 6a (env: main): WER / CER with bootstrap confidence intervals.

    python -m src.score_wer

Inputs : <data>/svarah_subset.csv (references + speaker metadata), <results>/hyp/*.csv
Outputs: <results>/wer.csv             one row per model x condition x SNR
         <results>/wer_by_accent.csv   same, split by native language (H3)
         <results>/wer_utts.csv        per-utterance error counts (for error analysis)
         <results>/top_changes.csv     utterances whose errors changed most vs raw

Method
- Whisper's EnglishTextNormalizer on BOTH reference and hypothesis.
- Corpus WER = total word errors / total reference words (not a mean of per-utterance WERs).
- 95% CI: resample utterances with replacement B times, recompute corpus WER, take the
  2.5th and 97.5th percentiles (Bisani & Ney 2004). A speaker-level bootstrap is reported as a check.
- Enhanced vs raw: paired bootstrap of the WER difference on the same utterances and the same
  resamples. "significant" means the CI of the difference excludes 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

from src.common import base_parser, load_config, log, p

SEP = "__"
MIN_UNITS = 5  # fewer utterances than this: no confidence interval or significance claim
_norm = EnglishTextNormalizer()


def normalize(s: str) -> str:
    return " ".join(_norm(str(s)).split())


def counts(ref: str, hyp: str) -> dict:
    """Word and character error counts for one normalised utterance pair."""
    n_ref_w, n_ref_c = len(ref.split()), len(ref.replace(" ", ""))
    if not hyp:  # jiwer needs a non-empty hypothesis; an empty one is all deletions
        return {"ref_words": n_ref_w, "word_err": n_ref_w, "sub": 0, "del": n_ref_w, "ins": 0,
                "ref_chars": n_ref_c, "char_err": n_ref_c}
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref.replace(" ", ""), hyp.replace(" ", ""))
    return {"ref_words": n_ref_w, "word_err": w.substitutions + w.deletions + w.insertions,
            "sub": w.substitutions, "del": w.deletions, "ins": w.insertions,
            "ref_chars": n_ref_c, "char_err": c.substitutions + c.deletions + c.insertions}


def boot_idx(n: int, B: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def ratio_ci(err: np.ndarray, ref: np.ndarray, idx: np.ndarray, alpha: float) -> tuple[float, float]:
    r = err[idx].sum(1) / ref[idx].sum(1)
    return float(np.percentile(r, 100 * alpha / 2)), float(np.percentile(r, 100 * (1 - alpha / 2)))


def cluster_idx(groups: np.ndarray, B: int, seed: int) -> list[np.ndarray]:
    """Speaker-level bootstrap: resample speakers, keep all of each chosen speaker's utterances."""
    rng = np.random.default_rng(seed + 1)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    return [np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq))]) for _ in range(B)]


def summarise(d: pd.DataFrame, raw: pd.DataFrame | None, B: int, seed: int, alpha: float, speaker_ci: bool) -> dict:
    """Corpus WER/CER + CIs for one cell; paired delta vs raw if raw is given (aligned by utt_id)."""
    d = d.sort_values("utt_id").reset_index(drop=True)
    we, wr = d["word_err"].to_numpy(float), d["ref_words"].to_numpy(float)
    ce, cr = d["char_err"].to_numpy(float), d["ref_chars"].to_numpy(float)
    idx = boot_idx(len(d), B, seed)
    out = {"n_utts": len(d), "ref_words": int(wr.sum()),
           "wer": we.sum() / wr.sum(), "cer": ce.sum() / cr.sum(),
           "sub_rate": d["sub"].sum() / wr.sum(), "del_rate": d["del"].sum() / wr.sum(), "ins_rate": d["ins"].sum() / wr.sum()}
    out["wer_lo"], out["wer_hi"] = ratio_ci(we, wr, idx, alpha)
    out["cer_lo"], out["cer_hi"] = ratio_ci(ce, cr, idx, alpha)
    if speaker_ci and d["speaker_id"].nunique() > 1:
        ci = [we[i].sum() / wr[i].sum() for i in cluster_idx(d["speaker_id"].to_numpy(), B, seed)]
        out["wer_spk_lo"], out["wer_spk_hi"] = np.percentile(ci, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if len(d) < MIN_UNITS:  # too few utterances for a meaningful bootstrap (e.g. a tiny accent group)
        out["wer_lo"] = out["wer_hi"] = out["cer_lo"] = out["cer_hi"] = np.nan
        return out
    if raw is not None:
        r = raw.set_index("utt_id").loc[d["utt_id"]]
        re_ = r["word_err"].to_numpy(float)  # same refs, same utterances, same resamples
        delta = we[idx].sum(1) / wr[idx].sum(1) - re_[idx].sum(1) / wr[idx].sum(1)
        out["delta_vs_raw"] = out["wer"] - re_.sum() / wr.sum()
        out["delta_lo"], out["delta_hi"] = np.percentile(delta, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out["significant"] = bool(out["delta_lo"] > 0 or out["delta_hi"] < 0)
    return out


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    B, seed = cfg["bootstrap"]["n"], cfg["seed"]
    alpha = 1 - cfg["bootstrap"]["ci"]
    res = p(cfg, "results")

    refs = pd.read_csv(p(cfg, "data") / "svarah_subset.csv", keep_default_na=False)
    refs["ref_norm"] = refs["text"].map(normalize)
    empty = refs["ref_norm"] == ""
    if empty.any():
        log(f"dropping {empty.sum()} utterances whose normalised reference is empty")
    refs = refs[~empty].set_index("utt_id")

    rows = []
    for f in sorted((res / "hyp").glob(f"*{SEP}*{SEP}*.csv")):
        model, cond, snr = f.stem.split(SEP)
        h = pd.read_csv(f, keep_default_na=False).drop_duplicates("utt_id", keep="last")
        h = h[h["utt_id"].isin(refs.index)]
        for r in h.itertuples():
            ref = refs.at[r.utt_id, "ref_norm"]
            rows.append({"model": model, "condition": cond, "snr": snr, "utt_id": r.utt_id,
                         "speaker_id": refs.at[r.utt_id, "speaker_id"],
                         "native_language": refs.at[r.utt_id, "native_language"],
                         **counts(ref, normalize(r.hyp))})
    if not rows:
        raise SystemExit(f"no hypotheses in {res / 'hyp'}")
    utts = pd.DataFrame(rows)
    utts.to_csv(res / "wer_utts.csv", index=False)

    # Only compare cells on the utterances every condition has (a partly finished cell would bias the comparison).
    table, accent = [], []
    for (model, snr), g in utts.groupby(["model", "snr"]):
        common = set.intersection(*(set(x["utt_id"]) for _, x in g.groupby("condition")))
        g = g[g["utt_id"].isin(common)]
        raw = g[g["condition"] == "raw"]
        for cond, d in g.groupby("condition"):
            base = raw if cond != "raw" and len(raw) else None
            table.append({"model": model, "condition": cond, "snr": snr,
                          **summarise(d, base, B, seed, alpha, speaker_ci=True)})
            for lang, dl in d.groupby("native_language"):
                bl = base[base["native_language"] == lang] if base is not None else None
                accent.append({"model": model, "condition": cond, "snr": snr, "native_language": lang,
                               "n_speakers": dl["speaker_id"].nunique(),
                               **summarise(dl, bl, B, seed, alpha, speaker_ci=False)})

    wer = pd.DataFrame(table).sort_values(["model", "snr", "condition"])
    wer.to_csv(res / "wer.csv", index=False, float_format="%.5f")
    pd.DataFrame(accent).to_csv(res / "wer_by_accent.csv", index=False, float_format="%.5f")

    # utterances whose error count moved most vs raw (both directions) - the listening list
    piv = utts.pivot_table(index=["model", "snr", "utt_id"], columns="condition", values="word_err")
    tops = []
    if "raw" in piv:
        for cond in [c for c in piv.columns if c != "raw"]:
            dd = (piv[cond] - piv["raw"]).dropna().rename("delta_errors").reset_index()
            dd["condition"] = cond
            for _, gg in dd.groupby(["model", "snr"]):
                tops.append(pd.concat([gg.nlargest(10, "delta_errors"), gg.nsmallest(10, "delta_errors")]))
    if tops:
        pd.concat(tops).drop_duplicates().to_csv(res / "top_changes.csv", index=False)

    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print((wer[["model", "condition", "snr", "n_utts", "wer", "wer_lo", "wer_hi", "cer"]]
               .assign(wer=lambda x: (100 * x.wer).round(2), wer_lo=lambda x: (100 * x.wer_lo).round(2),
                       wer_hi=lambda x: (100 * x.wer_hi).round(2), cer=lambda x: (100 * x.cer).round(2))).to_string(index=False))
    log(f"wrote {res / 'wer.csv'}, wer_by_accent.csv, wer_utts.csv, top_changes.csv")


if __name__ == "__main__":
    main()
