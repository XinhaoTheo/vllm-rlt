"""Policy comparison chart from the summary.json of exp/tf_compare.py.

Usage: python exp/plot_tf.py <summary.json> <png> [zh|en]
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

BLUE = "#2370cd"
GRAY = "#9a9a9a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
# Top to bottom by saving. decode_last is the method check that fails in free generation.
ROWS = ["share_3_4", "decode_keep_first", "keep_first_l0_7", "keep_first_l0_3", "keep_first_l0",
        "decode_last"]
TEXTS = {
    "zh": {
        "font": ["PingFang SC", "Heiti SC", "Arial Unicode MS"],
        "rows": ["A  第 3、4 遍共享", "B  第 2–4 遍共享", "C  B + 第 1 遍只留 0–7 层",
                 "C  B + 第 1 遍只留 0–3 层", "C  B + 第 1 遍只留第 0 层", "全部共享（decode_last）"],
        "saving": "生成 token 的 KV 省了多少",
        "kl": "和逐遍 KV 的差距：平均 KL（对数刻度）",
        "stop": "停止 token 不再是第一选择（{} 题中）",
        "title": "各共享方案和逐遍 KV 差多少（逐 token 对比）",
        "subtitle": "Ouro-1.4B，GSM8K {} 题。逐遍 KV 的参考输出逐个喂入，每一步比较下一个 token 的分布；"
        "只改生成 token 的 KV，prompt 仍用逐遍 KV。对照组 KL 正好为 0。灰色：自由生成时停不下来的方案。",
    },
    "en": {
        "font": ["Arial", "Helvetica", "DejaVu Sans"],
        "rows": ["A  pass 3 reads pass 4", "B  passes 2-3 read pass 4",
                 "C  B + pass 1, layers 8-23", "C  B + pass 1, layers 4-23",
                 "C  B + pass 1, layers 1-23", "all passes read pass 4 (decode_last)"],
        "saving": "Decode KV saved",
        "kl": "Change from per-pass KV: mean KL (log scale)",
        "stop": "Stop token no longer top-1 (of {})",
        "title": "Cross-loop KV sharing policies against per-pass KV (teacher-forced)",
        "subtitle": "Ouro-1.4B, GSM8K {} questions. The per-pass outputs go in one token at a time, "
        "and each step compares the next-token distribution.\nOnly generated tokens share KV; "
        "the prompt keeps per-pass KV. The control gives KL 0. Gray: this policy does not stop "
        "in free generation.",
    },
}


def style(ax, title):
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left", pad=10)
    ax.tick_params(which="both", length=0, labelsize=9, colors=TEXT_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main(path, out, lang="zh"):
    texts = TEXTS[lang]
    plt.rcParams["font.family"] = texts["font"]
    plt.rcParams["axes.unicode_minus"] = False
    summary = json.loads(open(path).read())
    questions = summary["questions"]
    data = [summary[name] for name in ROWS]
    colors = [GRAY if name == "decode_last" else BLUE for name in ROWS]
    y = np.arange(len(ROWS))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.25, 1]})
    fig.patch.set_facecolor(SURFACE)

    saving = [100 * d["decode_kv_saving"] for d in data]
    axes[0].barh(y, saving, height=0.5, color=colors)
    for row, value in zip(y, saving):
        axes[0].text(value + 2, row, f"{value:.0f}%", va="center", fontsize=9, color=TEXT)
    axes[0].set_xlim(0, 100)
    axes[0].set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
    style(axes[0], texts["saving"])

    kl = [d["kl_mean"] for d in data]
    axes[1].scatter(kl, y, s=70, color=colors, edgecolors=SURFACE, linewidths=2, zorder=3)
    for row, value in zip(y, kl):
        axes[1].text(value * 1.35, row, f"{value:.4f}", va="center", fontsize=9, color=TEXT)
    axes[1].set_xscale("log")
    axes[1].set_xlim(min(kl) / 2, max(kl) * 6)
    axes[1].minorticks_off()
    ticks = [t for t in (0.0001, 0.001, 0.01, 0.1, 1) if min(kl) / 2 <= t <= max(kl) * 6]
    axes[1].set_xticks(ticks, [f"{t:g}" for t in ticks])
    style(axes[1], texts["kl"])

    stops = [d["stop_not_top1"] for d in data]
    axes[2].barh(y, stops, height=0.5, color=colors)
    for row, value in zip(y, stops):
        axes[2].text(value + questions * 0.02, row, f"{value}", va="center", fontsize=9, color=TEXT)
    axes[2].set_xlim(0, questions * 1.12)
    axes[2].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    style(axes[2], texts["stop"].format(questions))

    axes[0].set_yticks(y, texts["rows"], fontsize=10, color=TEXT)
    axes[0].set_ylim(len(ROWS) - 0.5, -0.5)
    fig.suptitle(texts["title"], x=0.015, ha="left", fontsize=14, color=TEXT, y=0.98)
    fig.text(0.015, 0.895, texts["subtitle"].format(questions), fontsize=9, color=TEXT_2,
             va="top")
    fig.subplots_adjust(left=0.2, right=0.985, top=0.72, bottom=0.08, wspace=0.12)
    fig.savefig(out, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main(*sys.argv[1:])
