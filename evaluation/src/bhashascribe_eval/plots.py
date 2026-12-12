"""README figures rendered from results/*.json (the JSON is the source of truth)."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

# Colour follows the system, never its position in a given chart.
SYSTEM_COLORS = {
    "whisper-small": "#257de0",
    "bhashascribe": "#f47230",
    "whisper-large-v3": "#00b894",
}
SYSTEM_MARKERS = {"whisper-small": "o", "bhashascribe": "s", "whisper-large-v3": "^"}
_FALLBACK = ["#6a4ce2", "#008a17", "#ec4647"]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

LANGUAGE_NAMES = {
    "hi": "Hindi",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "ta": "Tamil",
    "other": "Other",
}
SET_TITLES = {
    "fleurs_test": "FLEURS test",
    "kathbath_clean": "Kathbath clean",
    "kathbath_noisy": "Kathbath noisy",
}


def _color(system: str, index: int) -> str:
    return SYSTEM_COLORS.get(system, _FALLBACK[index % len(_FALLBACK)])


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def wer_per_language(asr: dict[str, Any], path: Path) -> Path:
    systems = list(asr["systems"])
    sets = [s for s in asr["test_sets"] if all(s in asr["systems"][n] for n in systems)]
    langs = list(next(iter(asr["systems"].values()))[sets[0]]["languages"])
    fig, axes = plt.subplots(
        1, len(sets), figsize=(5.2 * len(sets), 4.2), sharey=True, squeeze=False
    )
    width = 0.8 / len(systems)
    x = np.arange(len(langs))
    for ax, set_name in zip(axes[0], sets, strict=True):
        _style(ax)
        for i, system in enumerate(systems):
            per_lang = asr["systems"][system][set_name]["languages"]
            values = [per_lang[lang]["wer"] * 100 for lang in langs]
            errs = np.array(
                [
                    [
                        per_lang[lang]["wer"] * 100 - per_lang[lang]["wer_ci"][0] * 100
                        for lang in langs
                    ],
                    [
                        per_lang[lang]["wer_ci"][1] * 100 - per_lang[lang]["wer"] * 100
                        for lang in langs
                    ],
                ]
            )
            # 2 px gap between adjacent bars comes from the white edge.
            bars = ax.bar(
                x + (i - (len(systems) - 1) / 2) * width,
                values,
                width,
                color=_color(system, i),
                edgecolor=SURFACE,
                linewidth=1.5,
                label=system,
                yerr=errs,
                error_kw={"ecolor": TEXT_MUTED, "lw": 0.8, "capsize": 2},
            )
            ax.bar_label(bars, fmt="%.0f", fontsize=7, color=TEXT_MUTED, padding=6)
        ax.set_xticks(x, [LANGUAGE_NAMES.get(lang, lang) for lang in langs])
        ax.set_title(SET_TITLES.get(set_name, set_name), color=TEXT, fontsize=11, loc="left")
    axes[0][0].set_ylabel("WER (%)  -  lower is better", color=TEXT_MUTED, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.92),
        frameon=False,
        fontsize=9,
        ncols=len(systems),
    )
    fig.suptitle(
        "Word error rate by language (95% bootstrap CI)",
        x=0.01,
        y=0.98,
        ha="left",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def wer_vs_snr(noise: dict[str, Any], path: Path) -> Path:
    order = noise["snr_order"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _style(ax)
    x = np.arange(len(order))
    for i, (system, conditions) in enumerate(noise["systems"].items()):
        values = [conditions[c]["macro_wer"] * 100 for c in order]
        color = _color(system, i)
        ax.plot(
            x,
            values,
            color=color,
            linewidth=2,
            marker=SYSTEM_MARKERS.get(system, "o"),
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            label=system,
        )
        ax.annotate(
            f"{system}  {values[-1]:.0f}%",
            (x[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_xticks(x, ["clean" if c == "clean" else f"{c} dB" for c in order])
    ax.set_xlabel(
        "Signal-to-noise ratio (MUSAN noise, held-out clips)", color=TEXT_MUTED, fontsize=9
    )
    ax.set_ylabel("Macro WER across 5 languages (%)", color=TEXT_MUTED, fontsize=9)
    ax.set_xlim(-0.3, len(order) - 1 + 1.6)
    ax.set_title("WER vs noise level (FLEURS test)", color=TEXT, fontsize=12, loc="left")
    if len(noise["systems"]) > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def lid_confusion(lid: dict[str, Any], system: str, path: Path) -> Path:
    conf = lid["systems"][system]["all"]["confusion"]
    labels, matrix = conf["labels"], np.array(conf["matrix"], dtype=float)
    rows = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    gold = [LANGUAGE_NAMES.get(lbl, lbl) for lbl in labels[: matrix.shape[0]]]
    ax.set_xticks(range(len(labels)), [LANGUAGE_NAMES.get(lbl, lbl) for lbl in labels])
    ax.set_yticks(range(len(gold)), gold)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for r in range(share.shape[0]):
        for c in range(share.shape[1]):
            if share[r, c] >= 0.005:
                ax.text(
                    c,
                    r,
                    f"{share[r, c] * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#ffffff" if share[r, c] > 0.55 else TEXT,
                )
    ax.set_xlabel(
        "Predicted (open-set: 'Other' = any non-target language)", color=TEXT_MUTED, fontsize=9
    )
    ax.set_ylabel("True language", color=TEXT_MUTED, fontsize=9)
    ax.set_title(f"Language ID confusion - {system}", color=TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path
