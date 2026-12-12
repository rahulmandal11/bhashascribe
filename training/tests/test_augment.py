import numpy as np
import pytest

from bhashascribe_train.augment import fit_length, mix_at_snr, telephone_channel

SR = 16000


def _power(x: np.ndarray) -> float:
    return float(np.mean(x.astype(np.float64) ** 2))


def test_fit_length_tiles_and_crops() -> None:
    rng = np.random.default_rng(0)
    noise = np.arange(10, dtype=np.float32)
    assert len(fit_length(noise, 25, rng)) == 25
    assert len(fit_length(noise, 4, rng)) == 4


@pytest.mark.parametrize("snr", [0.0, 10.0, 20.0])
def test_mix_at_snr_hits_target(snr: float) -> None:
    rng = np.random.default_rng(1)
    speech = (0.1 * np.sin(np.linspace(0, 2000, SR))).astype(np.float32)
    noise = (0.05 * rng.standard_normal(SR)).astype(np.float32)
    mixed = mix_at_snr(speech, noise, snr, np.random.default_rng(2))
    measured = 10 * np.log10(_power(speech) / _power(mixed - speech))
    assert measured == pytest.approx(snr, abs=0.5)
    assert mixed.dtype == np.float32


def test_mix_with_silent_noise_returns_speech() -> None:
    speech = np.ones(100, dtype=np.float32) * 0.1
    out = mix_at_snr(speech, np.zeros(100, dtype=np.float32), 10.0, np.random.default_rng(0))
    np.testing.assert_allclose(out, speech)


def test_telephone_channel_removes_out_of_band_energy() -> None:
    t = np.arange(SR) / SR
    low = np.sin(2 * np.pi * 100 * t).astype(np.float32)
    mid = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    assert _power(telephone_channel(low, SR)) < 0.05 * _power(low)
    assert _power(telephone_channel(mid, SR)) > 0.7 * _power(mid)
    assert len(telephone_channel(mid, SR)) == len(mid)
