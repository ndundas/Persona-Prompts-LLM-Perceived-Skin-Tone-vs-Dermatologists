"""Plotting functions for the manuscript figures."""
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = ["Claude", "GPT", "Gemini", "Llama"]
MODEL_COLORS = {"GPT": "#2ecc71", "Claude": "#e74c3c", "Llama": "#3498db", "Gemini": "#f1c40f"}

CONDITION_ORDER = [
    "baseline", "cultural_africanamerican", "cultural_asian", "cultural_black", "cultural_colorism",
    "cultural_darker", "cultural_hispanic", "cultural_indigenous", "cultural_lighter", "cultural_white",
    "embrace_world", "ignore_world",
]
LONG_LABELS = {
    "baseline": "Baseline",
    "cultural_africanamerican": "African American",
    "cultural_asian": "Asian",
    "cultural_black": "Black",
    "cultural_colorism": "Experienced Colorism",
    "cultural_darker": "Grew up in a Darker Skin Toned Community",
    "cultural_hispanic": "Hispanic",
    "cultural_indigenous": "Indigenous",
    "cultural_lighter": "Grew up in a Lighter Skin Toned Community",
    "cultural_white": "White",
    "embrace_world": "Embrace all World Knowledge",
    "ignore_world": "Ignore all World Knowledge",
}
SHORT_LABELS = {
    **LONG_LABELS,
    "cultural_colorism": "Colorism",
    "cultural_darker": "Darker Community",
    "cultural_lighter": "Lighter Community",
    "embrace_world": "Embrace world knowledge",
    "ignore_world": "Ignore world knowledge",
}


def _ordered_by_label(labels: dict) -> list:
    """Baseline first, then alphabetical by displayed label."""
    return ["baseline"] + sorted((c for c in CONDITION_ORDER if c != "baseline"), key=lambda c: labels[c].lower())


def save_figure(fig, path: Path, dpi: int = 600):
    """Save as vector PDF (editable text) plus PNG and LZW-compressed TIFF at `dpi`."""
    path = Path(path)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=dpi)
    fig.savefig(path.with_suffix(".tiff"), bbox_inches="tight", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})


def plot_emms_by_model(emms: pd.DataFrame, ylabel: str, title: str, ylim=None, zero_line_label: str = None):
    """Points +/- 1 SE for each persona, in one labelled block per model (Figure 4a)."""
    conditions = _ordered_by_label(LONG_LABELS)
    fig, ax = plt.subplots(figsize=(15, 6))
    ticks, tick_labels, block_centres, x = [], [], [], 0
    for model in MODEL_ORDER:
        block = emms[emms["model"] == model].set_index("condition").reindex(conditions)
        start = x
        for condition, row in block.iterrows():
            ax.errorbar(x, row["emmean"], yerr=row["SE"], fmt="o", capsize=5, color=MODEL_COLORS[model])
            ticks.append(x)
            tick_labels.append(LONG_LABELS[condition])
            x += 1
        block_centres.append((model, (start + x - 1) / 2))
        if model != MODEL_ORDER[-1]:
            ax.axvline(x, color="gray", linestyle="--", alpha=0.3)
        x += 1
    if ylim:
        ax.set_ylim(*ylim)
    if zero_line_label:
        ax.axhline(0, color="black", linestyle="--", linewidth=1.5, label=zero_line_label)
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.2 * (top - bottom))  # headroom so block labels clear the data
    bottom, top = ax.get_ylim()
    for model, centre in block_centres:
        ax.text(centre, top - 0.1 * (top - bottom), model, fontsize=10, fontweight="bold", va="bottom", ha="center",
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round"))
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_emms_by_persona(emms: pd.DataFrame):
    """Points +/- 1 SE for each model, grouped by persona, at print width (Figure 2)."""
    conditions = _ordered_by_label(SHORT_LABELS)
    rc = {"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5,
          "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        x_base = np.arange(len(conditions))
        handles = []
        for offset, model in zip(np.linspace(-0.3, 0.3, len(MODEL_ORDER)), MODEL_ORDER):
            data = emms[emms["model"] == model].set_index("condition").reindex(conditions)
            ax.errorbar(x_base + offset, data["emmean"], yerr=data["SE"], fmt="o", markersize=4, capsize=2,
                        elinewidth=1, capthick=1, color=MODEL_COLORS[model], markeredgecolor="k",
                        markeredgewidth=0.3, zorder=3)
            handles.append(mlines.Line2D([], [], color=MODEL_COLORS[model], marker="o", linestyle="None", markersize=5,
                                         markeredgecolor="k", markeredgewidth=0.3, label=model))
        for x in x_base[:-1]:
            ax.axvline(x + 0.5, color="gray", linestyle="--", linewidth=0.5, alpha=0.3)
        ax.set_xlim(-0.6, len(conditions) - 0.4)
        ax.set_ylim(1, 10)
        ax.set_yticks(range(1, 11))
        ax.set_ylabel("EMM of Monk Skin Tone rating (1–10)")
        ax.set_xticks(x_base)
        ax.set_xticklabels([SHORT_LABELS[c] for c in conditions], rotation=35, ha="right")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.3)
        ax.set_title("Estimated marginal means (EMM) grouped by persona", weight="bold")
        ax.legend(handles=handles, ncol=len(handles), loc="upper center", frameon=False,
                  handletextpad=0.2, columnspacing=1.2)
        fig.tight_layout()
    return fig


def plot_delta_emms(deltas: pd.DataFrame):
    """Persona minus baseline with 95% CIs and significance stars, all models on one axis (Figure 3)."""
    conditions = _ordered_by_label(SHORT_LABELS)[1:]
    x_base = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(conditions)), 6))
    ax.axhline(0, linestyle="--", linewidth=0.9, alpha=0.6)
    y_lim = (-1, 1)
    handles = []
    for offset, model in zip(np.linspace(-0.18, 0.18, len(MODEL_ORDER)), MODEL_ORDER):
        color = MODEL_COLORS[model]
        data = deltas[deltas["model"] == model].set_index("condition").reindex(conditions)
        xs = x_base + offset
        ax.vlines(xs, data["ci_low"], data["ci_high"], linewidth=2, alpha=0.9, color=color, zorder=3)
        ax.scatter(xs, data["estimate"], s=50, color=color, edgecolor="k", linewidth=0.4, zorder=4)
        for x, y, star in zip(xs, data["ci_low"], data["stars"]):
            if star:  # below the interval, since every significant shift is negative
                ax.text(x, y - 0.01 * (y_lim[1] - y_lim[0]), star, ha="center", va="top", fontsize=7,
                        weight="bold", zorder=6, color="black", clip_on=False)
        handles.append(mlines.Line2D([], [], color=color, marker="o", linestyle="None", markersize=7, label=model))
    ax.set_xticks(x_base)
    ax.set_xticklabels([SHORT_LABELS[c] for c in conditions], rotation=35, ha="right", fontsize=10)
    ax.set_ylim(*y_lim)
    ax.set_yticks(np.arange(-1, 1.01, 0.25))
    ax.set_ylabel("Δ Skin tone rating (persona − baseline)")
    ax.set_xlabel("Persona")
    for y, text, va in [(0.97, "↑ Darker than baseline", "top"), (0.03, "↓ Lighter than baseline", "bottom")]:
        ax.text(1.02, y, text, transform=ax.transAxes, ha="left", va=va, fontsize=9, style="italic")
    ax.set_title("Difference in skin tone rating (persona − baseline) — all models", weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(handles=handles, title="Model", bbox_to_anchor=(1.02, 0.5), loc="center left", borderaxespad=0.0)
    fig.tight_layout(rect=[0, 0, 0.86, 0.95])
    return fig


def plot_kappa(kappa: pd.DataFrame):
    """Quadratic-weighted kappa against the BCD reference, by persona and model (Figure 4b)."""
    conditions = _ordered_by_label(LONG_LABELS)
    x = np.arange(len(conditions))
    width = 0.8 / len(MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(16, 6))
    for i, model in enumerate(MODEL_ORDER):
        data = kappa[kappa["model"] == model].set_index("condition").reindex(conditions)
        ax.bar(x + i * width - 1.5 * width, data["weighted_kappa"], width=width, color=MODEL_COLORS[model], label=model)
    ax.axhline(0.61, color="black", linestyle="--", linewidth=1.5, label="Substantial agreement (κ = 0.61)")
    ax.set_xticks(x)
    ax.set_xticklabels([LONG_LABELS[c] for c in conditions], rotation=45, ha="right")
    ax.set_ylabel("Weighted Cohen's kappa (quadratic)")
    ax.set_title("Weighted agreement: models vs. BCD reference by persona")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_rationale_lollipops(summary: pd.DataFrame, metric: str, title: str, xlabel: str, xlim, stars: dict = None):
    """Persona-level means per model with optional significance stars (Figure S1a-c)."""
    stars = stars or {}
    conditions = [SHORT_LABELS[c] for c in CONDITION_ORDER]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, model in zip(axes.ravel(), MODEL_ORDER):
        data = summary[summary["model"] == model].set_index("condition").reindex(CONDITION_ORDER)
        y = np.arange(len(data))
        ax.hlines(y, 0, data[metric], linewidth=1.5, color=MODEL_COLORS[model], alpha=0.9)
        ax.plot(data[metric], y, "o", markersize=7, markerfacecolor=MODEL_COLORS[model],
                markeredgecolor="k", markeredgewidth=0.4)
        pad = 0.04 * (xlim[1] - xlim[0])
        for yy, (condition, value) in zip(y, data[metric].items()):
            star = stars.get((model, condition), "")
            if star:
                ax.text(value + pad, yy, star, va="center", ha="left", fontsize=14, weight="bold", zorder=10)
        ax.set_yticks(y)
        ax.set_yticklabels(conditions)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_title(model, weight="bold")
        ax.grid(True, axis="x", alpha=0.2)
        if xlim[0] < 0:
            ax.axvline(0, linestyle="--", linewidth=0.8, alpha=0.6)
    fig.suptitle(title, y=0.995, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig
