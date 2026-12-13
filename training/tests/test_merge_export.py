import json
from pathlib import Path

from bhashascribe_train.merge_export import fleurs_wer, model_card

SUMMARY = {
    "steps": 2000,
    "best": {"step": 2000, "wer_macro": 0.36, "wer": {"hi": 0.22, "ta": 0.5, "macro": 0.36}},
    "config": {
        "data": {
            "languages": ["hi", "ta"],
            "language_alpha": 0.7,
            "translation_fraction": 0.18,
            "kathbath": {"max_samples_per_language": 5000},
        },
        "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
        "optim": {
            "learning_rate": 0.001,
            "warmup_steps": 500,
            "per_device_batch_size": 8,
            "gradient_accumulation_steps": 4,
        },
    },
}


def test_model_card_lists_setup_dev_and_test_results() -> None:
    card = model_card(
        SUMMARY,
        base_model="openai/whisper-small",
        variant="CTranslate2 int8 export",
        results={"whisper-small": {"hi": 0.53, "ta": 0.69}, "ours": {"hi": 0.2}},
    )
    assert card.startswith("---\nlicense: apache-2.0\n")
    assert "language: [hi, ta]" in card
    assert "effective batch 32" in card
    assert "| WER | 0.220 | 0.500 | 0.360 |" in card
    assert "| whisper-small | 0.530 | 0.690 |" in card
    assert "| ours | 0.200 | - |" in card


def test_model_card_without_results_still_renders() -> None:
    card = model_card({}, base_model="openai/whisper-small", variant="merged checkpoint")
    assert "# BhashaScribe Whisper-small" in card
    assert "## Licence" in card


def test_fleurs_wer_reads_each_system(tmp_path: Path) -> None:
    asr = tmp_path / "asr.json"
    asr.write_text(
        json.dumps(
            {
                "systems": {
                    "a": {"fleurs_test": {"languages": {"hi": {"wer": 0.5}}}},
                    "b": {"kathbath_clean": {"languages": {"hi": {"wer": 0.4}}}},
                }
            }
        ),
        encoding="utf-8",
    )
    assert fleurs_wer(asr) == {"a": {"hi": 0.5}}
