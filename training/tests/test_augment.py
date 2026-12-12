from pathlib import Path

import numpy as np
import pytest

from bhashascribe_train.augment import (
    AugmentConfig,
    Augmenter,
    Codec,
    change_gain,
    change_speed,
    codec_roundtrip,
    fit_length,
    mix_at_snr,
    telephone_channel,
)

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


@pytest.mark.parametrize("codec", ["mp3", "opus"])
def test_codec_roundtrip_keeps_length_and_signal(codec: Codec) -> None:
    t = np.arange(SR) / SR
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = codec_roundtrip(tone, codec, 24)
    assert len(out) == len(tone)
    assert out.dtype == np.float32
    assert _power(out) > 0.3 * _power(tone)


def test_gain_and_speed() -> None:
    audio = np.full(SR, 0.1, dtype=np.float32)
    assert change_gain(audio, 6.0).max() == pytest.approx(0.1995, abs=1e-3)
    assert change_gain(audio, 40.0).max() <= 1.0
    assert abs(len(change_speed(audio, 1.1)) - SR / 1.1) < 5
    assert abs(len(change_speed(audio, 0.9)) - SR / 0.9) < 5


def test_augmenter_probability_zero_is_identity() -> None:
    audio = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1
    aug = Augmenter(AugmentConfig(probability=0.0), rng=np.random.default_rng(0))
    assert aug(audio) is audio


def test_augmenter_always_changes_audio_when_forced() -> None:
    audio = (0.1 * np.sin(np.linspace(0, 3000, SR))).astype(np.float32)
    cfg = AugmentConfig(probability=1.0, noise=0.0, phone=0.0, codec=0.0, gain=1.0, speed=0.0)
    out = Augmenter(cfg, rng=np.random.default_rng(0))(audio)
    assert not np.allclose(out, audio)
    assert len(out) == len(audio)


def test_augmenter_uses_noise_bank(tmp_path: Path) -> None:
    import soundfile as sf

    from bhashascribe_train.noise_bank import NoiseBank

    for i in range(20):
        noise = np.random.default_rng(i).standard_normal(SR).astype(np.float32) * 0.1
        sf.write(tmp_path / f"noise-{i}.wav", noise, SR)
    bank = NoiseBank(tmp_path, split="train")
    cfg = AugmentConfig(probability=1.0, noise=1.0, phone=0.0, codec=0.0, gain=0.0, speed=0.0)
    speech = (0.1 * np.sin(np.linspace(0, 3000, SR))).astype(np.float32)
    out = Augmenter(cfg, noise_bank=bank, rng=np.random.default_rng(0))(speech)
    assert _power(out - speech) > 0


def test_speed_never_pushes_audio_past_whisper_window() -> None:
    audio = np.zeros(int(29.5 * SR), dtype=np.float32) + 0.01
    cfg = AugmentConfig(
        probability=1.0, noise=0.0, phone=0.0, codec=0.0, gain=0.0, speed=1.0, speed_factors=(0.9,)
    )
    assert len(Augmenter(cfg, rng=np.random.default_rng(0))(audio)) == len(audio)
