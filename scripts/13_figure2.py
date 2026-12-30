"""Figure 2: Recall@5 by field for the baseline, C and M1 with 95% query-resampling intervals.

Input : results/final_evaluation.json (script 07). Output: results/figure2_recall5.png"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from claimrerank.paths import RESULTS

rows = json.load(open(RESULTS / "final_evaluation.json"))["queries"]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(5.2, 3.3))
methods = [("baseline", "Baseline (PaECTER)", "#bdbdbd", ""), ("C", "C (classification proximity)", "#737373", "//"), ("M1", "M1 (learned)", "#252525", "")]
for fi, field in enumerate(("F24", "F16K")):
    q = [r for r in rows if r["field"] == field]
    for mi, (m, label, color, hatch) in enumerate(methods):
        v = np.array([r[m]["r5"] for r in q])
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        x = fi + (mi - 1) * .26
        ax.bar(x, v.mean(), .24, color=color, hatch=hatch, edgecolor="black", linewidth=.6, label=label if fi == 0 else None)
        ax.errorbar(x, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], color="black", capsize=3, linewidth=.8)
        ax.text(x, hi + .012, f"{v.mean():.3f}", ha="center", fontsize=8)
ax.set_xticks([0, 1])
ax.set_xticklabels(["F24B/C", "F16K"])
ax.set_ylabel("Recall@5")
ax.set_ylim(0, .72)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS / "figure2_recall5.png", dpi=300)
print("saved", RESULTS / "figure2_recall5.png")
