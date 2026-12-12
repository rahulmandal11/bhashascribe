from pathlib import Path

from bhashascribe_eval import plots
from bhashascribe_eval.config import EvalConfig, load_config
from bhashascribe_train.noise_bank import TEST_FRACTION, is_test_clip

CONFIG = Path(__file__).parent.parent / "configs" / "eval.yaml"


def test_shipped_config_loads() -> None:
    cfg = load_config(CONFIG)
    assert cfg.baseline in cfg.systems
    assert set(cfg.noise.systems) <= set(cfg.systems)
    assert cfg.limit(None, "whisper-large-v3") == cfg.systems["whisper-large-v3"].max_samples


def test_limit_takes_smallest_cap() -> None:
    cfg = EvalConfig(max_samples_per_set=300)
    assert cfg.limit(None, "whisper-small") == 300
    assert cfg.limit(50, "whisper-small") == 50


def test_noise_split_is_stable_and_held_out() -> None:
    names = [Path(f"noise-free-sound-{i:04d}.wav") for i in range(2000)]
    test = [p for p in names if is_test_clip(p)]
    assert abs(len(test) / len(names) - TEST_FRACTION) < 0.05
    assert test == [p for p in names if is_test_clip(p)]


def _lang_stats(wer: float) -> dict[str, object]:
    return {"wer": wer, "wer_ci": [wer - 0.02, wer + 0.02], "cer": wer / 3}


def test_plots_render(tmp_path: Path) -> None:
    langs = ["hi", "bn", "mr", "gu", "ta"]
    asr = {
        "test_sets": ["fleurs_test"],
        "systems": {
            name: {"fleurs_test": {"languages": {lang: _lang_stats(base) for lang in langs}}}
            for name, base in (("whisper-small", 0.5), ("whisper-large-v3", 0.3))
        },
    }
    noise = {
        "snr_order": ["clean", "20", "10", "5", "0"],
        "systems": {
            "whisper-small": {
                c: {"macro_wer": w}
                for c, w in zip(
                    ["clean", "20", "10", "5", "0"], [0.4, 0.45, 0.55, 0.7, 0.9], strict=True
                )
            }
        },
    }
    lid = {
        "systems": {
            "whisper-small": {
                "all": {
                    "confusion": {
                        "labels": [*langs, "other"],
                        "matrix": [[9 if i == j else 0 for j in range(6)] for i in range(5)],
                    }
                }
            }
        }
    }
    outputs = [
        plots.wer_per_language(asr, tmp_path / "a.png"),
        plots.wer_vs_snr(noise, tmp_path / "b.png"),
        plots.lid_confusion(lid, "whisper-small", tmp_path / "c.png"),
    ]
    assert all(p.stat().st_size > 10_000 for p in outputs)
