"""SNR mixing must hit the target exactly and stay deterministic."""
import random

import numpy as np
import pytest

from src.common import stable_seed
from src.mix import measured_snr, mix_at_snr, noise_segment


@pytest.mark.parametrize("snr", [20, 10, 5, 0, -5])
def test_mix_hits_target_snr(snr):
    rng = np.random.default_rng(0)
    s = (0.1 * rng.standard_normal(16000)).astype(np.float32)
    n = (0.5 * rng.standard_normal(16000)).astype(np.float32)
    x, g, scale = mix_at_snr(s, n, snr)
    assert abs(measured_snr(s, g * n) - snr) < 0.05
    # the mixture (after any peak scaling) still has exactly that SNR
    assert abs(measured_snr(scale * s, x - scale * s) - snr) < 0.05


def test_peak_guard_keeps_snr_and_avoids_clipping():
    s = np.full(1000, 0.9, dtype=np.float32)
    n = np.ones(1000, dtype=np.float32)
    x, g, scale = mix_at_snr(s, n, 0)
    assert np.max(np.abs(x)) <= 0.99 + 1e-6 and scale < 1
    assert abs(measured_snr(scale * s, x - scale * s) - 0) < 0.05


def test_noise_segment_loops_short_noise():
    n = np.arange(5, dtype=np.float32)
    assert noise_segment(n, 12, 3).tolist() == [3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]


def test_seed_is_stable_and_order_independent():
    a = random.Random(stable_seed(1234, "svarah", "utt1")).random()
    b = random.Random(stable_seed(1234, "svarah", "utt1")).random()
    c = random.Random(stable_seed(1234, "svarah", "utt2")).random()
    assert a == b != c


def test_recorded_levels_are_not_mixed():
    from src.common import is_mixed, snr_label
    assert not is_mixed("clean") and not is_mixed("sdm")
    assert is_mixed(10) and is_mixed("5") and is_mixed(0)
    assert [snr_label(s) for s in ["clean", 10, 5, "sdm"]] == ["clean", "10db", "5db", "sdm"]


def _speechlike(sec=3.0, sr=16000, amp=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * sr)) / sr
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))  # syllable-rate envelope
    return (amp * env * rng.standard_normal(len(t))).astype(np.float32)


def test_loudness_normalize_hits_target():
    from src.common import loudness, loudness_normalize
    for amp in [0.001, 0.05, 0.3]:
        y, gain_db, limited = loudness_normalize(_speechlike(amp=amp), 16000, -26.0)
        assert not limited and abs(loudness(y) - (-26.0)) < 0.1


def test_normalizing_a_mixture_keeps_its_snr():
    from src.common import loudness_normalize
    s, n = _speechlike(seed=1), _speechlike(seed=2, amp=0.2)
    x, g, scale = mix_at_snr(s, n, 5)
    y, gain_db, _ = loudness_normalize(x, 16000, -26.0)
    k = 10 ** (gain_db / 20)
    assert abs(measured_snr(k * scale * s, y - k * scale * s) - 5) < 0.05


def test_short_and_silent_clips():
    from src.common import loudness, loudness_normalize
    short = _speechlike(sec=0.2)
    y, _, _ = loudness_normalize(short, 16000, -26.0)
    assert abs(loudness(y) - (-26.0)) < 0.1  # RMS fallback below one 400 ms block
    z = np.zeros(16000, dtype=np.float32)
    y, gain_db, limited = loudness_normalize(z, 16000, -26.0)
    assert gain_db == 0.0 and not limited and not y.any()


def test_peak_limit_prevents_clipping():
    from src.common import loudness_normalize
    x = np.zeros(32000, dtype=np.float32); x[100] = 0.5; x[1000:17000] = 0.001  # one big spike, quiet body
    y, _, limited = loudness_normalize(x, 16000, -26.0, peak_limit=0.99)
    assert limited and np.max(np.abs(y)) <= 0.99 + 1e-6


def test_float_mode_hits_target_exactly_and_survives_disk(tmp_path):
    """The case FLAC could not handle: a spiky meeting reaches the target and keeps its peaks above 1.0."""
    from src.common import loudness, loudness_normalize, read_audio, write_audio
    x = _speechlike(sec=5.0, amp=0.01); x[8000] = 0.9  # a 'table bump' far above the speech level
    y, _, over = loudness_normalize(x, 16000, -26.0, peak_limit=None)
    assert over and np.max(np.abs(y)) > 1.0 and abs(loudness(y) - (-26.0)) < 0.1
    write_audio(tmp_path / "a.wav", y)
    z = read_audio(tmp_path / "a.wav")
    assert np.allclose(y, z) and abs(loudness(z) - (-26.0)) < 0.1
