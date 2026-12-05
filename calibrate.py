"""Supplement S2: calibration of the within-class standardised gap bootstrap + TOST (+-2 pp) under the REAL sparse annotation support.
For each factor: real flags/classes from ImageNet-X top file; synthetic errors with per-class base error ~ Beta and a true present-minus-absent difference delta (pp) constant across classes. Reports CI coverage and equivalence-decision rates."""
import sys, numpy as np, pandas as pd, stats as S, analyze as an
def one(f, delta, nsim, B, seed):
    A = an.load_ann("top"); fl = A[f].values.astype(bool); cls = A["class"].values.astype(int); n = len(A)
    sup = S.class_support(cls, fl, 3, 1000); rng = np.random.default_rng(seed)
    base_class = rng.beta(2, 6, 1000)                        # mean error 0.25, heterogeneous across classes
    # truth: weighted mean of per-class (present - absent) = delta (by construction, before clipping at [0,1])
    cover = 0; eq = 0; width = []; lost = []
    for s in range(nsim):
        pe = np.clip(base_class[cls] + np.where(fl, delta / 100, 0), 0, 1); err = rng.random(n) < pe
        t, _ = S.class_std_gap_w(err, fl, cls, sup, np.ones(n)); bs = []; ls = []
        for h in S.replicate_weights(n, B, 1000 + s):
            v, l = S.class_std_gap_w(err, fl, cls, sup, h); bs.append(v); ls.append(l)
        bs = bs[1:]; lo, hi = S.basic_ci(t, bs); cover += lo <= delta <= hi; width.append(hi - lo); lost.append(np.mean(np.array(ls[1:]) > 0))
        p = max(S.p_gt(t, bs, -2), S.p_lt(t, bs, 2)); eq += p <= 0.05
    return dict(factor=f, delta=delta, n_pos=int(fl.sum()), sup_classes=int(sup["ok"].sum()), excl_frac=round(sup["excluded_frac"], 3), coverage95=cover / nsim, equivalence_rate=eq / nsim, mean_ci_width=float(np.mean(width)), frac_reps_lost_weight=float(np.mean(lost)))
if __name__ == "__main__":
    nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 100; B = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    rows = [one(f, d, nsim, B, 11) for f in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["background", "shape", "larger", "darker"]) for d in (0.0, 3.0)]
    df = pd.DataFrame(rows); df.to_csv(sys.argv[4] if len(sys.argv) > 4 else "supplement/calibration_tost.csv", index=False); print(df.round(3).to_string())
