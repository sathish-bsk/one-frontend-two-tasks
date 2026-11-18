"""Length matching, chunked processing and lag detection used by the enhancers and the blend."""
import numpy as np

from src.blend import lag_samples
from src.common import chunked, match_length


def test_match_length():
    x = np.ones(10, dtype=np.float32)
    assert len(match_length(x, 7)) == 7
    y = match_length(x, 13)
    assert len(y) == 13 and y[10:].sum() == 0


def test_chunked_identity_is_exact():
    x = np.random.default_rng(0).standard_normal(16000 * 10).astype(np.float32)
    y = chunked(lambda a: a, x, 16000, chunk_s=3, overlap_s=0.5)
    assert len(y) == len(x) and np.allclose(x, y, atol=1e-6)


def test_lag_detection():
    rng = np.random.default_rng(1)
    a = rng.standard_normal(16000).astype(np.float32)
    assert lag_samples(a, a) == 0
    assert lag_samples(a, np.concatenate([np.zeros(37, np.float32), a])[:16000]) == 37
    assert lag_samples(a, np.concatenate([a[25:], np.zeros(25, np.float32)])) == -25


def test_lag_check_ignores_far_field_level(tmp_path):
    """check_lag must pick a numeric SNR even when 'sdm' is listed (sorting by float would crash)."""
    from src.blend import check_lag
    cfg = {"paths": {"audio": str(tmp_path)}, "ami": {"snrs": ["clean", 10, 5, "sdm"]}}
    assert check_lag(cfg, "ami").empty  # no files -> empty, but no ValueError from float("sdm")
