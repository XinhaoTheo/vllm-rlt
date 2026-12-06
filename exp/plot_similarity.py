"""Heatmaps of pass-to-pass KV similarity, from the similarity.json of exp/kv_similarity.py.

Usage: python exp/plot_similarity.py <similarity.json> <png> [zh|en]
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
PANELS = [("K", "prompt"), ("K", "output"), ("V", "prompt"), ("V", "output")]
TEXTS = {
    "zh": {
        "font": ["PingFang SC", "Heiti SC", "Arial Unicode MS"],
        "panel": {"prompt": "{} · prompt token", "output": "{} · 生成的 token"},
        "pair": "第 i 遍 – 第 j 遍",
        "layer": "层",
        "bar": "余弦相似度（对数刻度，颜色越深越不像）",
        "title": "同一个 token 在两遍之间的 KV 相似度",
        "subtitle": "Ouro-1.4B，GSM8K {questions} 题，{prompt:,} 个 prompt token、{output:,} 个生成的 "
        "token。每格是该层所有 token 和头的平均值；白字是每张图里最不像的一格。",
    },
    "en": {
        "font": ["Arial", "Helvetica", "DejaVu Sans"],
        "panel": {"prompt": "{} · prompt tokens", "output": "{} · generated tokens"},
        "pair": "pass i – pass j",
        "layer": "layer",
        "bar": "cosine similarity (log scale of 1 - cosine; darker is less similar)",
        "title": "Same-token KV similarity between passes",
        "subtitle": "Ouro-1.4B, GSM8K {questions} questions, {prompt:,} prompt tokens and "
        "{output:,} generated tokens.\nEach cell is the mean over the tokens and heads of the "
        "layer; the white number is the least similar cell of each panel.",
    },
}
COS_TICKS = [0.99, 0.97, 0.9, 0.7, 0.0, -0.4]


def main(path, out, lang="zh"):
    texts = TEXTS[lang]
    plt.rcParams["font.family"] = texts["font"]
    plt.rcParams["axes.unicode_minus"] = False
    data = json.load(open(path))
    pairs = data["pairs"]
    # Plot 1 - cos so that "more different" is darker; a log scale keeps the small
    # differences between passes 2-4 visible next to the large ones of pass 1.
    diff = {(k, s): 1 - np.array(data[k][s]["cos"]).T for k, s in PANELS}
    norm = LogNorm(vmin=min(d.min() for d in diff.values()), vmax=max(d.max() for d in diff.values()))
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 8.6), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (kind, segment) in zip(axes, PANELS):
        d = diff[kind, segment]
        mesh = ax.pcolormesh(d, cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=1.2)
        ax.axvline(3, color=SURFACE, linewidth=5)
        ax.set_xticks(np.arange(len(pairs)) + 0.5, pairs, fontsize=9, color=TEXT_2)
        ax.set_yticks(np.arange(data["layers"]) + 0.5, range(data["layers"]), fontsize=8, color=TEXT_2)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(texts["panel"][segment].format(kind), fontsize=12, color=TEXT, pad=8)
        ax.set_xlabel(texts["pair"], fontsize=9, color=TEXT_2)
        layer, pair = np.unravel_index(d.argmax(), d.shape)
        ax.text(pair + 0.5, layer + 0.5, f"{1 - d[layer, pair]:.2f}", ha="center", va="center",
                fontsize=7.5, color=SURFACE)
    axes[0].set_ylabel(texts["layer"], fontsize=10, color=TEXT_2)
    # The panels share the y axis, so one limit puts layer 0 at the top of all four.
    axes[0].set_ylim(data["layers"], 0)

    bar = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    bar.ax.minorticks_off()
    bar.set_ticks([1 - c for c in COS_TICKS], labels=[f"{c:g}" for c in COS_TICKS])
    bar.ax.tick_params(labelsize=9, colors=TEXT_2, length=0)
    bar.outline.set_visible(False)
    bar.set_label(texts["bar"], fontsize=9, color=TEXT_2)

    tokens = data["K"]["prompt"]["tokens"], data["K"]["output"]["tokens"]
    fig.suptitle(texts["title"], x=0.06, ha="left", fontsize=15, color=TEXT, y=0.985)
    fig.text(0.06, 0.95, texts["subtitle"].format(questions=data["questions"], prompt=tokens[0],
                                                  output=tokens[1]),
             fontsize=9.5, color=TEXT_2, va="top")
    fig.subplots_adjust(left=0.06, right=0.88, top=0.87, bottom=0.07, wspace=0.12)
    fig.savefig(out, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main(*sys.argv[1:])
