"""Per-entry sensitivity (E7) next to the pass-to-pass similarity (E4), as heatmaps.

Usage: python exp/plot_sensitivity.py <tf summary.json> <similarity.json> <png>
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

# Sequential blue ramp, steps 100..700 of the dataviz reference palette.
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT_2 = "#666666"
SURFACE = "#ffffff"
PASSES = (1, 2, 3)
LAYERS = 24


def panel(fig, ax, values, title, label, fmt):
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    mesh = ax.pcolormesh(values, cmap=cmap, norm=LogNorm(values.min(), values.max()),
                         edgecolors=SURFACE, linewidth=1.2)
    ax.set_xticks(np.arange(len(PASSES)) + 0.5, [f"pass {p}" for p in PASSES], fontsize=9,
                  color=TEXT_2)
    ax.set_yticks(np.arange(LAYERS) + 0.5, range(LAYERS), fontsize=8, color=TEXT_2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=10.5, color=TEXT, pad=8)
    # Label the three strongest cells, so the outliers can be read without the color bar.
    for flat in np.argsort(values, axis=None)[-3:]:
        layer, column = np.unravel_index(flat, values.shape)
        dark = values[layer, column] > np.sqrt(values.min() * values.max())
        ax.text(column + 0.5, layer + 0.5, fmt(values[layer, column]), ha="center",
                va="center", fontsize=7.5, color=SURFACE if dark else TEXT)
    bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.035, pad=0.07)
    bar.ax.minorticks_off()
    ticks = [t for t in (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1)
             if values.min() <= t <= values.max()]
    bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    bar.ax.tick_params(labelsize=8, colors=TEXT_2, length=0)
    bar.outline.set_visible(False)
    bar.set_label(label, fontsize=8.5, color=TEXT_2)


def main(summary_path, similarity_path, out):
    plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]
    summary = json.load(open(summary_path))
    similarity = json.load(open(similarity_path))
    kl = np.array([[summary[f"entry_p{p}_l{layer}"]["kl_mean"] for p in PASSES]
                   for layer in range(LAYERS)])
    columns = [similarity["pairs"].index(f"{p}-4") for p in PASSES]
    distance = {kind: 1 - np.array(similarity[kind]["output"]["cos"])[columns].T
                for kind in ("K", "V")}

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 9.6), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    panel(fig, axes[0], kl, "Sensitivity: mean KL when only\nthis entry reads pass-4 KV",
          "KL(per-pass || policy), log scale", lambda x: f"{x:.4f}" if x < 0.01 else f"{x:.3f}")
    panel(fig, axes[1], distance["K"], "K distance to pass 4\n(1 - cosine)",
          "1 - cosine, log scale", lambda x: f"{x:.2f}")
    panel(fig, axes[2], distance["V"], "V distance to pass 4\n(1 - cosine)",
          "1 - cosine, log scale", lambda x: f"{x:.2f}")
    axes[0].set_ylabel("layer", fontsize=10, color=TEXT_2)
    # The panels share the y axis, so one limit puts layer 0 at the top of all three.
    axes[0].set_ylim(LAYERS, 0)
    fig.suptitle("Ouro-1.4B: which cache entries can read the pass-4 KV", x=0.06, ha="left",
                 fontsize=14, color=TEXT, y=0.985)
    fig.text(0.06, 0.945,
             f"GSM8K, {summary['questions']} questions, teacher-forced on the per-pass outputs. "
             "Left: each cell is one policy where only that (pass, layer)\nentry reads the pass-4 "
             "KV of earlier generated tokens. Middle and right: the same-token distance between "
             "that pass and pass 4.",
             fontsize=8.5, color=TEXT_2, va="top")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.865, bottom=0.04, wspace=0.12)
    fig.savefig(out, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main(*sys.argv[1:])
