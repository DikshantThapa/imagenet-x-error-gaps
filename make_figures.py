"""Headline figure from results/per_model_factor.csv + models.csv. Two panels per factor: absolute gap (pp) and ratio vs weight-release year, lines within regime, 95% bootstrap bars."""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = sys.argv[1] if len(sys.argv) > 1 else "results"; out = sys.argv[2] if len(sys.argv) > 2 else "figures"
import os; os.makedirs(out, exist_ok=True)
d = pd.read_csv(f"{res}/per_model_factor.csv"); m = pd.read_csv("models.csv")
if len(d.model.unique()) and not set(d.model) <= set(m.model):          # simulation names: fall back to order index
    mp = {k: i for i, k in enumerate(d.model.unique())}; d["year"] = d.model.map(mp); d["regime"] = "sim"
else: d = d.merge(m[["model", "weight_year", "regime", "display"]], on="model"); d["year"] = d.weight_year
fs = list(d.factor.unique()); fig, ax = plt.subplots(2, len(fs), figsize=(3.2 * len(fs), 5.6), squeeze=False, sharex=True)
for j, f in enumerate(fs):
    for reg, g in d[d.factor == f].groupby("regime"):
        g = g.sort_values("year")
        ax[0, j].errorbar(g.year, g.gap, yerr=[g.gap - g.gap_lo, g.gap_hi - g.gap], marker="o", capsize=2, label=reg)
        ax[1, j].errorbar(g.year, g.ratio, yerr=[g.ratio - g.ratio_lo, g.ratio_hi - g.ratio], marker="o", capsize=2)
    ax[1, j].axhline(1, color="grey", lw=.8, ls="--"); ax[0, j].axhline(0, color="grey", lw=.8, ls="--"); ax[0, j].set_title(f)
ax[0, 0].set_ylabel("absolute gap (pp)"); ax[1, 0].set_ylabel("error ratio"); ax[0, 0].legend(fontsize=7)
for a in ax[1]: a.set_xlabel("weight release year")
fig.tight_layout(); fig.savefig(f"{out}/headline.pdf"); fig.savefig(f"{out}/headline.png", dpi=150); print("figure ok")
