"""Run the evaluation suites and write results/*.json plus plots.

python -m bhashascribe_eval.run_all --config configs/eval.yaml
"""

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bhashascribe_eval import (
    asr_eval,
    error_analysis,
    fairness,
    latency_eval,
    lid_eval,
    noise_robustness,
    plots,
    streaming_eval,
    translation_eval,
)
from bhashascribe_eval.config import EvalConfig, load_config
from bhashascribe_eval.context import EvalContext
from bhashascribe_train.data import kathbath

log = logging.getLogger("bhashascribe_eval")

Suite = Callable[[EvalContext], dict[str, Any]]

# Order matters: noise, fairness and error analysis read the ASR predictions.
SUITES: dict[str, tuple[str, Suite]] = {
    "asr": ("asr.json", asr_eval.run),
    "noise": ("noise.json", noise_robustness.run),
    "lid": ("lid.json", lid_eval.run),
    "translation": ("translation.json", translation_eval.run),
    "latency": ("latency.json", latency_eval.run),
    "fairness": ("fairness.json", fairness.run),
    "errors": ("errors.json", error_analysis.run),
    "streaming": ("streaming.json", streaming_eval.run),
}
# Run only when asked for: it drives a backend that must already be running.
NEEDS_SERVER = {"streaming"}


def prepare(cfg: EvalConfig) -> None:
    for variant in ("clean", "noisy"):
        name = f"kathbath_{variant}"
        if name not in cfg.test_sets or (cfg.data_root / "kathbath" / variant).is_dir():
            continue
        log.info("downloading Kathbath %s test-unknown set", variant)
        kathbath.prepare_test_set(cfg.data_root, variant, cfg.languages)


def render_plots(ctx: EvalContext) -> None:
    figures = ctx.results_dir / "plots"
    figures.mkdir(parents=True, exist_ok=True)
    if asr := ctx.read_json("asr.json"):
        plots.wer_per_language(asr, figures / "wer_per_language.png")
    if (noise := ctx.read_json("noise.json")) and noise.get("systems"):
        plots.wer_vs_snr(noise, figures / "wer_vs_snr.png")
    if lid := ctx.read_json("lid.json"):
        system = ctx.config.candidate or ctx.config.baseline
        if system in lid.get("systems", {}):
            plots.lid_confusion(lid, system, figures / "lid_confusion.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=list(SUITES),
        default=[s for s in SUITES if s not in NEEDS_SERVER],
        help="default: all except streaming, which needs the backend running",
    )
    parser.add_argument("--systems", nargs="+", help="subset of configured systems")
    parser.add_argument("--max-samples", type=int, help="override max_samples_per_set (smoke)")
    parser.add_argument("--no-prepare", action="store_true", help="skip test-set downloads")
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "datasets", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config) if args.config.exists() else EvalConfig()
    overrides: dict[str, Any] = {}
    if args.systems:
        overrides["systems"] = {k: v for k, v in cfg.systems.items() if k in args.systems}
    if args.max_samples:
        overrides["max_samples_per_set"] = args.max_samples
        overrides["cache_dir"] = cfg.cache_dir / f"smoke-{args.max_samples}"
    if overrides:
        cfg = EvalConfig.model_validate({**cfg.model_dump(), **overrides})

    root = args.config.resolve().parent.parent if args.config.exists() else Path.cwd()
    ctx = EvalContext(cfg, root, results_name="results-smoke" if args.max_samples else "results")
    if not args.plots_only:
        if not args.no_prepare:
            prepare(cfg)
        for name in args.suites:
            filename, suite = SUITES[name]
            log.info("running %s", name)
            path = ctx.write_json(filename, suite(ctx))
            log.info("wrote %s", path)
    render_plots(ctx)


if __name__ == "__main__":
    main()
