"""Corpus WER, normalisation and the paired bootstrap on toy data with known answers."""
import numpy as np
import pandas as pd

from src.score_wer import counts, normalize, summarise


def test_normalizer_applies_to_both_sides():
    assert normalize("Hello, World!") == normalize("hello world")


def test_counts_known_example():
    c = counts("the cat sat on the mat", "the cat sit on mat")
    assert c["ref_words"] == 6 and c["word_err"] == 2 and c["sub"] == 1 and c["del"] == 1


def test_empty_hypothesis_is_all_deletions():
    c = counts("a b c", "")
    assert c["word_err"] == 3 and c["del"] == 3


def toy(errs, refs, spk=None):
    n = len(errs)
    return pd.DataFrame({"utt_id": [f"u{i}" for i in range(n)], "speaker_id": spk or ["s"] * n,
                         "word_err": errs, "ref_words": refs, "sub": errs, "del": 0, "ins": 0,
                         "char_err": errs, "ref_chars": refs})


def test_corpus_wer_is_ratio_of_sums_not_mean():
    d = toy([1, 0] * 5, [1, 9] * 5)  # per-utterance mean would be 50%, corpus WER is 10%
    out = summarise(d, None, B=200, seed=0, alpha=0.05, speaker_ci=False)
    assert abs(out["wer"] - 0.1) < 1e-12
    assert out["wer_lo"] <= out["wer"] <= out["wer_hi"]


def test_paired_bootstrap_detects_consistent_degradation():
    rng = np.random.default_rng(0)
    refs = rng.integers(5, 20, 300).tolist()
    raw_e = rng.integers(0, 3, 300).tolist()
    raw = toy(raw_e, refs)
    worse = toy([e + 2 for e in raw_e], refs)
    same = toy(raw_e, refs)
    w = summarise(worse, raw, B=500, seed=0, alpha=0.05, speaker_ci=False)
    s = summarise(same, raw, B=500, seed=0, alpha=0.05, speaker_ci=False)
    assert w["significant"] and w["delta_lo"] > 0
    assert not s["significant"] and abs(s["delta_vs_raw"]) < 1e-12


def test_no_significance_claim_from_too_few_units():
    raw = toy([1, 1], [10, 10])
    worse = toy([5, 5], [10, 10])
    out = summarise(worse, raw, B=100, seed=0, alpha=0.05, speaker_ci=False)
    assert "significant" not in out and np.isnan(out["wer_lo"])
