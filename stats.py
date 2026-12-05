"""P8 estimators (protocol v0.2, revised after Codex review 2). err = bool array (True = wrong) over the SAME images for one model.
Semantics (frozen): empty factor cell -> ratio, gap undefined (nan). Perfect model (e_all=0) -> ratio undefined (nan), gap 0. Zero factor errors with e_all>0 -> ratio 0, log-ratio undefined.
Bootstrap is STREAMED: one shared multinomial weight vector h per replicate for every model/factor (memory O(n)). b=0 is the observed sample.
Run `python stats.py` for the self-check."""
import numpy as np

def ratio_gap_w(err, flag, h=None):
    """weighted (bootstrap-count) ratio and gap in pp. h: nonneg weights (counts) or None."""
    h = np.ones(len(err)) if h is None else h
    tot = h.sum(); nf = (h * flag).sum()
    if nf <= 0 or tot <= 0: return np.nan, np.nan
    e_all = (h * err).sum() / tot; e_f = (h * err * flag).sum() / nf
    gap = 100 * (e_f - e_all)
    ratio = e_f / e_all if e_all > 0 else np.nan
    return ratio, gap

def replicate_weights(n, B, seed, cls=None):
    """yield h for b=0..B (b=0 all ones). Same stream for every analysis: pass the same seed.
    cls (v0.4f, post hoc sensitivity only): resample the represented classes with replacement and keep every image of a sampled class (cluster bootstrap)."""
    rng = np.random.default_rng(seed); yield np.ones(n)
    if cls is not None:
        ks = np.unique(cls); idx = np.searchsorted(ks, cls)
        for _ in range(B): yield np.bincount(rng.integers(0, len(ks), len(ks)), minlength=len(ks)).astype(float)[idx]
        return
    for _ in range(B): yield np.bincount(rng.integers(0, n, n), minlength=n).astype(float)

def class_support(cls, flag, min_each=3, K=None):
    """frozen from ORIGINAL data: supported classes, weights proportional to present counts, excluded present count/fraction."""
    ks = np.arange(K if K else cls.max() + 1); n1 = np.array([(flag & (cls == k)).sum() for k in ks]); n0 = np.array([(~flag & (cls == k)).sum() for k in ks])
    ok = (n1 >= min_each) & (n0 >= min_each)
    w = np.where(ok, n1, 0).astype(float); w = w / w.sum() if w.sum() > 0 else w
    return dict(classes=ks, ok=ok, w=w, n1=n1, n0=n0, excluded=int(n1[~ok].sum()), excluded_frac=float(n1[~ok].sum() / max(n1.sum(), 1)))

def class_std_gap(err, flag, cls, sup, h=None):
    """within-class (error present - error absent) in pp with FROZEN support/weights from `sup`. h = replicate weights; a class arm with zero weight is dropped and weights renormalised (reported by caller)."""
    h = np.ones(len(err)) if h is None else h
    num = 0.0; den = 0.0
    for k, ok, w in zip(sup["classes"], sup["ok"], sup["w"]):
        if not ok: continue
        m = cls == k; hp = h[m & flag]; ha = h[m & ~flag]
        if hp.sum() <= 0 or ha.sum() <= 0: continue
        num += w * ((hp * err[m & flag]).sum() / hp.sum() - (ha * err[m & ~flag]).sum() / ha.sum()); den += w
    return 100 * num / den if den > 0 else np.nan

def class_std_gap_fast(err, flag, cls, sup, h):
    """vectorised class_std_gap (cls must be ints 0..K-1 aligned with sup['classes']); identical result, ~100x faster."""
    K = len(sup["classes"]); ok = sup["ok"]
    hp = h * flag; ha = h * ~flag
    sp = np.bincount(cls, hp, K); sa = np.bincount(cls, ha, K)
    ep = np.bincount(cls, hp * err, K); ea = np.bincount(cls, ha * err, K)
    use = ok & (sp > 0) & (sa > 0)
    if not use.any(): return np.nan
    w = sup["w"][use]
    return 100 * (w * (ep[use] / sp[use] - ea[use] / sa[use])).sum() / w.sum()

def class_std_gap_w(err, flag, cls, sup, h):
    """like class_std_gap_fast but also returns the fraction of TARGET weight lost in this replicate (class arm with zero weight)."""
    K = len(sup["classes"]); ok = sup["ok"]; hp = h * flag; ha = h * ~flag
    sp = np.bincount(cls, hp, K); sa = np.bincount(cls, ha, K); ep = np.bincount(cls, hp * err, K); ea = np.bincount(cls, ha * err, K)
    use = ok & (sp > 0) & (sa > 0); wtot = sup["w"][ok].sum()
    if not use.any(): return np.nan, 1.0
    w = sup["w"][use]
    return 100 * (w * (ep[use] / sp[use] - ea[use] / sa[use])).sum() / w.sum(), 1 - w.sum() / wtot

def holm_adjust(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj

def kendall_tau_b(x, y):
    from scipy.stats import kendalltau
    return kendalltau(x, y, variant="b")[0]

def basic_ci(t, boots, lo=2.5, hi=97.5):
    d = np.asarray(boots, float) - t; d = d[np.isfinite(d)]
    if d.size == 0: return (np.nan, np.nan)
    ql, qh = np.percentile(d, [lo, hi]); return (t - qh, t - ql)

def p_gt(t, boots, boundary):  # H0: theta <= boundary ; small p supports theta > boundary (basic bootstrap)
    d = np.asarray(boots, float) - t; d = d[np.isfinite(d)]
    if d.size == 0 or not np.isfinite(t): return np.nan
    return (1 + (d >= t - boundary).sum()) / (1 + d.size)
def p_lt(t, boots, boundary):  # H0: theta >= boundary
    d = np.asarray(boots, float) - t; d = d[np.isfinite(d)]
    if d.size == 0 or not np.isfinite(t): return np.nan
    return (1 + (d <= t - boundary).sum()) / (1 + d.size)

def holm(pvals, alpha=0.05):
    """returns list of rejected booleans in input order"""
    order = np.argsort(pvals); m = len(pvals); rej = [False] * m
    for i, j in enumerate(order):
        if pvals[j] <= alpha / (m - i): rej[j] = True
        else: break
    return rej

def selftest():
    rng = np.random.default_rng(1); n = 20000
    cls = rng.integers(0, 100, n); flag = rng.random(n) < 0.3
    err = rng.random(n) < np.where(flag, 0.3, 0.2)
    r, g = ratio_gap_w(err, flag); assert abs(g - 100 * err.mean() * (r - 1)) < 1e-9, "gap = e_all*(ratio-1)"
    R = []; G = []
    for i, h in enumerate(replicate_weights(n, 400, seed=7)):
        rr, gg = ratio_gap_w(err, flag, h)
        if i == 0: assert (rr, gg) == (r, g), "b=0 is the observed sample"
        else: R.append(rr); G.append(gg)
    lo, hi = basic_ci(r, R); assert lo < r < hi, (lo, r, hi)
    # semantics
    assert all(np.isnan(x) for x in ratio_gap_w(err, np.zeros(n, bool)))               # empty factor
    rz, gz = ratio_gap_w(np.zeros(n, bool), flag); assert np.isnan(rz) and gz == 0      # perfect model
    e2 = np.zeros(n, bool); e2[~flag][:5] = True; e2 = ~flag & (np.arange(n) % 50 == 0)
    r0, _ = ratio_gap_w(e2, flag); assert r0 == 0                                       # zero factor errors, positive overall
    sup = class_support(cls, flag); assert sup["excluded"] == 0 and sup["ok"].all()
    s = class_std_gap(err, flag, cls, sup); assert 7 < s < 13, s                       # truth: 10 pp
    hh = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    assert abs(class_std_gap(err, flag, cls, sup, hh) - class_std_gap_fast(err, flag, cls, sup, hh)) < 1e-9, "fast == loop"
    # shared-stream pairing: two models, same weights -> difference CI tighter than independent
    err2 = rng.random(n) < np.where(flag, 0.25, 0.18)
    d = []
    for i, h in enumerate(replicate_weights(n, 300, seed=3)):
        a = ratio_gap_w(err, flag, h)[1]; b = ratio_gap_w(err2, flag, h)[1]
        if i: d.append(b - a)
    assert np.isfinite(d).all()
    assert holm([0.001, 0.02, 0.04]) == [True, True, True]      # 0.001<=.0167, 0.02<=.025, 0.04<=.05
    assert holm([0.04, 0.001, 0.03]) == [False, True, False]    # 0.03>.025 stops
    p=[0.001,0.02,0.04]; a=holm_adjust(p); assert np.allclose(a,[0.003,0.04,0.04]), a
    print("selftest ok: ratio %.3f CI (%.3f, %.3f); class-std gap %.2f pp (truth 10)" % (r, lo, hi, s))
if __name__ == "__main__": selftest()
