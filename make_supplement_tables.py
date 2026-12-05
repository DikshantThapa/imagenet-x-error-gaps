"""Post hoc summary tables (amendments v0.4e-v0.4g): multiplicity sensitivity and architecture-year trend. Usage: python make_supplement_tables.py (run from the P8 folder after analyze.py).
Writes supplement/multiplicity_sensitivity.csv and results_altpairs/year_trend.csv."""
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr
d = pd.read_csv("results/decisions.csv"); d = d[d.status == "ok"]; p = d.p_raw.values; m = len(d)
o = np.argsort(p); bh = max([i for i, idx in enumerate(o, 1) if p[idx] <= .05 * i / m] or [0])
os.makedirs("supplement", exist_ok=True)
pd.DataFrame([dict(n_claims=m, unadjusted_005=int((p <= .05).sum()), holm=int(d.holm_reject.sum()), bonferroni=int((np.minimum(1, p * m) <= .05).sum()), benjamini_hochberg_q005=bh)]).to_csv("supplement/multiplicity_sensitivity.csv", index=False)
meta = pd.read_csv("models.csv"); pm = pd.read_csv("results/per_model_factor.csv"); sup = meta[meta.regime == "A_supervised_1k"].set_index("model"); assert len(sup) == 8
rows = []
for f in ["background", "pose", "pattern", "color", "smaller", "shape", "partial_view", "subcategory"]:
    x = pm[(pm.factor == f) & pm.model.isin(sup.index)].set_index("model").loc[sup.index]
    for nm, v in (("log_ratio", np.log(x.ratio.values.astype(float))), ("raw_gap", x.gap.values.astype(float))):
        for yr in ("arch_year", "weight_year"):
            r, pv = spearmanr(sup[yr].values, v); rows.append(dict(factor=f, measure=nm, year=yr, spearman=round(r, 3), p_unadjusted=round(pv, 3), n=8))
os.makedirs("results_altpairs", exist_ok=True); pd.DataFrame(rows).to_csv("results_altpairs/year_trend.csv", index=False); print("ok")
