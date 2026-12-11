"""Step 4: make the three figures in the paper from results.json.

Usage: python figures.py results.json <output_dir>
"""

import json, sys, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = json.load(open(sys.argv[1]))
output_dir = sys.argv[2]

# Serif font and no top/right borders, to match the paper's look.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
# Blue = hits / the main label, orange = misses / the second label.
GRAY = "#9aa3ad"
BLUE = "#2f5d8a"
ORANGE = "#c0712b"
# Figure 1: AUC for the baseline, text-only, and combined models (both labels).
# Error bars are the SD across the 5 repeated CV runs.
fig, ax = plt.subplots(figsize=(6.2, 2.8))
labels = ["Draft position +\nposition group", "Report text\nonly", "Both"]
for j, (lab, key) in enumerate(
    [("Started 2+ seasons", "rq1_hit"), ("Beat draft slot (AV)", "rq1_beat_slot")]
):
    vals = [results[key][k][0] for k in ["base", "text", "both"]]
    err = [results[key][k][1] for k in ["base", "text", "both"]]
    x = np.arange(3) + j * 0.38
    ax.bar(x, vals, 0.36, yerr=err, color=[BLUE, ORANGE][j], label=lab, capsize=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(np.arange(3) + 0.19)
ax.set_xticklabels(labels)
ax.set_ylim(0.4, 0.95)
ax.axhline(0.5, color=GRAY, lw=0.8, ls="--")
ax.set_ylabel("ROC AUC (5x5-fold CV)")
ax.legend(
    frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12)
)
fig.tight_layout()
fig.savefig(f"{output_dir}/fig_auc.pdf")
plt.close()
# Figure 2: top 12 words for hits and misses by weighted log-odds z-score,
# sorted so the bars run from most "miss" to most "hit".
top_words = results["rq2_hit_top"][:12]
bottom_words = results["rq2_hit_bottom"][:12]
words = [word for word, _ in top_words] + [word for word, _ in bottom_words]
z_scores = [z for _, z in top_words] + [z for _, z in bottom_words]
order = np.argsort(z_scores)
words = [words[i] for i in order]
z_scores = [z_scores[i] for i in order]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.barh(
    range(len(z_scores)),
    z_scores,
    color=[BLUE if z > 0 else ORANGE for z in z_scores],
)
ax.set_yticks(range(len(z_scores)))
ax.set_yticklabels(words, fontsize=8.5)
ax.axvline(0, color="black", lw=0.6)
ax.set_xlabel("Weighted log-odds z-score")
ax.text(
    0.98,
    0.02,
    "more common\nfor hits",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    color=BLUE,
    fontsize=8.5,
)
ax.text(
    0.02,
    0.98,
    "more common\nfor misses",
    transform=ax.transAxes,
    ha="left",
    va="top",
    color=ORANGE,
    fontsize=8.5,
)
fig.tight_layout()
fig.savefig(f"{output_dir}/fig_logodds.pdf")
plt.close()
# Figure 3: average topic share for hits vs. misses. A * marks topics that differ
# at p < 0.01 in the simple t-test (before controls).
topic_names = [
    "Effort and flashes",
    "Line play and blocking",
    "Production and injuries",
    "Ball-carrier skills",
    "Draft projection",
    "Pass-rush development",
    "Special teams and role",
    "Starter outlook and character",
    "Coverage",
    "Box-score stats",
]
topic_diffs = results["topic_hit_diff"]
# Sort topics by how much more space hits get than misses.
order = np.argsort([row[1] - row[2] for row in topic_diffs])
fig, ax = plt.subplots(figsize=(6.2, 3.6))
y_positions = np.arange(10)
ax.barh(
    y_positions + 0.2,
    [topic_diffs[i][1] for i in order], 0.4, color=BLUE, label="Hit (started 2+ seasons)"
)
ax.barh(
    y_positions - 0.2,
    [topic_diffs[i][2] for i in order],
    0.4,
    color=GRAY,
    label="Miss",
)
ax.set_yticks(y_positions)
ax.set_yticklabels(
    [topic_names[i] + (" *" if topic_diffs[i][3] < 0.01 else "") for i in order], fontsize=8.5
)
ax.set_xlabel("Average topic share in report")
ax.legend(
    frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.4, 1.1)
)
fig.tight_layout()
fig.savefig(f"{output_dir}/fig_topics.pdf")
plt.close()
print("ok")
