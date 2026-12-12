"""Noise robustness (section 6.3).

- Synthetic: MUSAN (held-out clips) added to FLEURS test at fixed SNRs.
- Phone: FLEURS test through a simulated narrowband telephone channel.
- Real: Kathbath noisy vs clean, taken from the ASR suite.

Each utterance always gets the same noise clip and offset, so systems are
compared on identical audio.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from bhashascribe_eval.asr_eval import macro, score, transcribe_set
from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import TestSetName, Utterance
from bhashascribe_train.augment import mix_at_snr, telephone_channel
from bhashascribe_train.data.translation import stable_fraction
from bhashascribe_train.noise_bank import NoiseBank, download_musan_noise

SET: TestSetName = "fleurs_test"


def _snr_transform(bank: NoiseBank, snr: float) -> Any:
    def transform(utt: Utterance) -> npt.NDArray[np.float32]:
        rng = np.random.default_rng(int(stable_fraction(f"{utt.id}:{snr}", 0) * 2**32))
        return mix_at_snr(utt.audio, bank.pick(utt.id), snr, rng)

    return transform


def _phone(utt: Utterance) -> npt.NDArray[np.float32]:
    return telephone_channel(utt.audio)


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    bank = NoiseBank(download_musan_noise(), split="test")
    out: dict[str, Any] = {"meta": ctx.meta(), "test_set": SET, "noise_clips": len(bank.files)}
    systems: dict[str, Any] = {}
    for system in cfg.noise.systems:
        if system not in cfg.systems:
            continue
        limit = cfg.limit(cfg.noise.max_samples, system)
        conditions: dict[str, Any] = {}
        clean = {
            lang: score(transcribe_set(ctx, system, SET, lang, limit=limit), lang)
            for lang in cfg.languages
        }
        conditions["clean"] = {"languages": clean, "macro_wer": macro(clean)}
        for snr in cfg.noise.snrs:
            per_lang = {
                lang: score(
                    transcribe_set(
                        ctx,
                        system,
                        SET,
                        lang,
                        limit=limit,
                        suite="noise",
                        condition=f"snr{snr:g}",
                        transform=_snr_transform(bank, snr),
                    ),
                    lang,
                )
                for lang in cfg.languages
            }
            conditions[f"{snr:g}"] = {"languages": per_lang, "macro_wer": macro(per_lang)}
        if cfg.noise.phone:
            per_lang = {
                lang: score(
                    transcribe_set(
                        ctx,
                        system,
                        SET,
                        lang,
                        limit=limit,
                        suite="noise",
                        condition="phone",
                        transform=_phone,
                    ),
                    lang,
                )
                for lang in cfg.languages
            }
            conditions["phone"] = {"languages": per_lang, "macro_wer": macro(per_lang)}
        systems[system] = conditions
    out["systems"] = systems
    out["snr_order"] = ["clean", *[f"{s:g}" for s in cfg.noise.snrs]]

    asr = ctx.read_json("asr.json").get("systems", {})
    out["real_noise"] = {
        system: {
            "kathbath_clean": sets["kathbath_clean"]["macro_wer"],
            "kathbath_noisy": sets["kathbath_noisy"]["macro_wer"],
        }
        for system, sets in asr.items()
        if "kathbath_clean" in sets and "kathbath_noisy" in sets
    }
    return out
