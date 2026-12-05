"""P8 analysis (protocol v0.2). usage: python analyze.py --preds DIR --out results [--B 10000] [--real] | --sim (labels.csv lives inside DIR)
labels.csv (inside --preds): file_name,label for all 50,000 val images; joined to ImageNet-X by exact file_name and class-checked against it (run() asserts). Each model CSV: file_name,label,pred,top5.
--sim runs on synthetic data with planted effects (pipeline self-test)."""
import argparse, json, os, sys, numpy as np, pandas as pd
import stats as S
FACTORS = ["multiple_objects","background","color","brighter","darker","style","larger","smaller","object_blocking","person_blocking","partial_view","pattern","pose","shape","subcategory","texture"]
PRIMARY = ["background","pose","pattern","color","smaller","shape","partial_view","subcategory"]  # v0.4b: >=60 supported classes and <=50% excluded positive mass
DESCRIPTIVE = ["texture","larger","darker"]                                                        # raw ratio/gap only, no family claims
def load_ann(mode, root="data"):
    a = pd.read_json(f"{root}/imagenet_x_val_{mode}_factor.jsonl", lines=True)
    assert a.file_name.is_unique and len(a) == 48868, (mode, len(a))
    assert set(a["class"]) == set(range(1000)) - {899}
    assert a[FACTORS].isin([0, 1]).all().all()
    return a.set_index("file_name").sort_index()
STATS = ("ratio", "gap", "std", "lost", "sup_ratio", "sup_gap")
def run(P, G, A, B, seed, out, primary=PRIMARY, raw_only=(), cluster=False):
    """P: model -> err bool over G.index. Raw ratio/gap for every factor in primary+raw_only; supported-class contrasts (std, sup_*) only for `primary`.
    Bootstrap results are kept in preallocated arrays [B, ...]; b=0 (observed) separate."""
    ann = A.index; gi = G.index.get_indexer(ann); assert (gi >= 0).all()
    assert np.array_equal(A["class"].values, G["y"].values[gi]), "class mismatch vs independent ground truth"
    cls = A["class"].values.astype(int); n = len(ann); models = list(P); E = {m: P[m][gi] for m in models}
    facs = list(primary) + [f for f in raw_only if f not in primary]
    FL = {f: A[f].values.astype(bool) for f in facs}; sup = {f: S.class_support(cls, FL[f], 3, 1000) for f in primary}; SM = {f: sup[f]["ok"][cls] for f in primary}
    keys = [(m, f) for m in models for f in facs]; kid = {k: i for i, k in enumerate(keys)}
    boots_arr = np.full((B, len(keys), len(STATS)), np.nan); obs = {}
    for b, h in enumerate(S.replicate_weights(n, B, seed, cls if cluster else None)):
        for (m, f) in keys:
            fl = FL[f]; r, g = S.ratio_gap_w(E[m], fl, h); sg = lost = sr = sgp = np.nan
            if f in sup:
                sg, lost = S.class_std_gap_w(E[m], fl, cls, sup[f], h); sm = SM[f]; sr, _ = S.ratio_gap_w(E[m][sm], fl[sm], h[sm])
                hp_, ha_ = h[sm & fl], h[sm & ~fl]
                if hp_.sum() > 0 and ha_.sum() > 0: sgp = 100 * ((hp_ * E[m][sm & fl]).sum() / hp_.sum() - (ha_ * E[m][sm & ~fl]).sum() / ha_.sum())
            vals = (r, g, sg, lost, sr, sgp)
            if b == 0: obs[(m, f)] = dict(zip(STATS, vals), n=int(fl.sum()), sup_classes=int(sup[f]["ok"].sum()) if f in sup else np.nan, excl_frac=sup[f]["excluded_frac"] if f in sup else np.nan, sup_images=int(SM[f].sum()) if f in sup else np.nan)
            else: boots_arr[b - 1, kid[(m, f)]] = vals
    boots = {k: {x: boots_arr[:, kid[k], si] for si, x in enumerate(STATS)} for k in keys}
    rows = []
    for (m, f), o in obs.items():
        bb = boots[(m, f)]; row = dict(model=m, factor=f, **o, overall_err=float(E[m].mean()))
        for x in ("ratio", "gap", "std", "sup_ratio", "sup_gap"): row[x + "_lo"], row[x + "_hi"] = S.basic_ci(o[x], bb[x]); row["finite_B_" + x] = int(np.isfinite(bb[x]).sum())
        row["frac_reps_lost_weight"] = float((bb["lost"] > 0).mean()) if f in sup else np.nan
        rows.append(row)
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/per_model_factor.csv", index=False)
    return df, boots, obs
def decisions(df, boots, meta, factors, old_new, B_alpha=0.05, expect_claims=None):
    """v0.4c: claims = remaining_penalty, persistent_both, decrease_signed_gap (RAW gap). Equivalence is exploratory (returned separately, outside Holm). Returns (claims, changes, exploratory_equivalence)."""
    rows = []; ch = []; ex = []
    for reg, (old, new) in old_new.items():
        assert old != new
        for f in factors:
            on, nn = df[(df.model == old) & (df.factor == f)].iloc[0], df[(df.model == new) & (df.factor == f)].iloc[0]
            bo, bn = boots[(old, f)], boots[(new, f)]; dg = np.asarray(bn["gap"], float) - np.asarray(bo["gap"], float); dgo = nn.gap - on.gap
            pr = {"remaining_penalty": 2 * S.p_gt(nn.ratio, bn["ratio"], 1), "persistent_both": 2 * np.nanmax([S.p_gt(on.ratio, bo["ratio"], 1), S.p_gt(nn.ratio, bn["ratio"], 1)]) if np.isfinite(S.p_gt(on.ratio, bo["ratio"], 1)) and np.isfinite(S.p_gt(nn.ratio, bn["ratio"], 1)) else np.nan, "decrease_signed_gap": 2 * S.p_lt(dgo, dg, 0)}
            fin = {"remaining_penalty": int(np.isfinite(bn["ratio"]).sum()), "persistent_both": int(min(np.isfinite(bo["ratio"]).sum(), np.isfinite(bn["ratio"]).sum())), "decrease_signed_gap": int(np.isfinite(dg).sum())}
            for c, p in pr.items():
                ok = np.isfinite(p); rows.append(dict(regime=reg, factor=f, claim=c, p_raw=min(1.0, p) if ok else 1.0, status="ok" if ok else "undefined", finite_B=fin[c]))
            pe = max(S.p_gt(nn["std"], bn["std"], -2), S.p_lt(nn["std"], bn["std"], 2)); ex.append(dict(regime=reg, factor=f, std_new=nn["std"], p_tost_unadjusted=pe, note="EXPLORATORY, outside Holm family (v0.4c)"))
            def chg(x, tf=lambda v: v):
                t = tf(nn[x]) - tf(on[x]); b = tf(np.asarray(bn[x], float)) - tf(np.asarray(bo[x], float)); lo, hi = S.basic_ci(t, b); return t, lo, hi
            lr = lambda v: np.where(np.asarray(v, float) > 0, np.log(np.where(np.asarray(v, float) > 0, v, 1)), np.nan)
            d = dict(regime=reg, factor=f, sup_images=nn.sup_images, sup_classes=nn.sup_classes)
            for nm, x, tf in (("gap", "gap", None), ("std", "std", None), ("supgap", "sup_gap", None), ("logratio", "ratio", lr)):
                t, lo, hi = chg(x, tf) if tf else chg(x); d.update({f"d_{nm}": t, f"d_{nm}_lo": lo, f"d_{nm}_hi": hi})
            ch.append(d)
    out = pd.DataFrame(rows)
    if expect_claims is not None: assert len(out) == expect_claims and not out.duplicated(["regime", "factor", "claim"]).any(), (len(out), expect_claims)
    out["p_holm"] = S.holm_adjust(out.p_raw.values); out["holm_reject"] = (out.p_holm <= B_alpha) & (out.status == "ok")
    return out, pd.DataFrame(ch), pd.DataFrame(ex)

ALT_PAIRS = {"alexnet>vgg16": ("alexnet.tv_in1k", "vgg16.tv_in1k"), "vgg16>resnet50": ("vgg16.tv_in1k", "resnet50.tv_in1k"), "resnet50>densenet121": ("resnet50.tv_in1k", "densenet121.tv_in1k"),
    "densenet121>efficientnet_b0": ("densenet121.tv_in1k", "efficientnet_b0.ra_in1k"), "efficientnet_b0>deit_b": ("efficientnet_b0.ra_in1k", "deit_base_patch16_224.fb_in1k"),
    "deit_b>swin_b": ("deit_base_patch16_224.fb_in1k", "swin_base_patch4_window7_224.ms_in1k"), "swin_b>convnext_b": ("swin_base_patch4_window7_224.ms_in1k", "convnext_base.fb_in1k"),
    "alexnet>convnext_b": ("alexnet.tv_in1k", "convnext_base.fb_in1k"), "vgg16>convnext_b": ("vgg16.tv_in1k", "convnext_base.fb_in1k"), "resnet50>convnext_b": ("resnet50.tv_in1k", "convnext_base.fb_in1k"),
    "densenet121>convnext_b": ("densenet121.tv_in1k", "convnext_base.fb_in1k"), "clip_b16>clip_l14": ("clip_b16_openai", "clip_l14_openai"), "clip_l14>siglip2": ("clip_l14_openai", "siglip2_b16_webli")}
def altpairs_main(preds_dir, B, out):
    """v0.4g: descriptive paired changes for alternative checkpoint pairs (post hoc; no Holm family, never written to results/)."""
    assert B >= 10000 and os.path.basename(os.path.normpath(out)) != "results"
    P, G, meta = load_real(preds_dir); A = load_ann("top"); assert len(P) == 13
    df, boots, obs = run(P, G, A, B, 5, out, primary=PRIMARY, raw_only=[f for f in FACTORS if f not in PRIMARY])
    _, ch, _ = decisions(df, boots, meta, PRIMARY, ALT_PAIRS)
    ch.to_csv(f"{out}/paired_changes.csv", index=False); print("altpairs done", out, len(ch))


CTRL_FACTORS = ["smaller", "background", "color", "shape", "subcategory"]
def _load_dir(dirs, models, G):
    P = {}
    for m in models:
        f = next((f"{d}/{m}.csv" for d in dirs if os.path.exists(f"{d}/{m}.csv")), None)
        if f is None: raise SystemExit(f"v0.5: required prediction file missing for {m}; refusing to adjust a reduced family")
        p = pd.read_csv(f).set_index("file_name").sort_index(); assert p.index.equals(G.index) and np.array_equal(p.label.values, G.y.values), m
        k = np.array([[int(x) for x in t.split()] for t in p.top5]); assert k.shape == (50000, 5) and (k[:, 0] == p.pred.values).all() and all(len(set(r)) == 5 for r in k) and k.min() >= 0 and k.max() <= 999, m
        P[m] = (p.pred.values != G.y.values)
    return P
def _ctrl_claims(df, boots, pairs, out, tag):
    """v0.5 claim D per (pair, factor): signed raw gap decreased AND log error ratio increased; p = max of the two one-sided tails (intersection-union), undefined -> 1."""
    rows = []
    for pid, (old, new) in pairs.items():
        for f in CTRL_FACTORS:
            on, nn = df[(df.model == old) & (df.factor == f)].iloc[0], df[(df.model == new) & (df.factor == f)].iloc[0]; bo, bn = boots[(old, f)], boots[(new, f)]
            lg = lambda v: np.where(np.asarray(v, float) > 0, np.log(np.where(np.asarray(v, float) > 0, v, 1)), np.nan)
            dg_obs = nn.gap - on.gap; dg = np.asarray(bn["gap"], float) - np.asarray(bo["gap"], float)
            dl_obs = np.log(nn.ratio) - np.log(on.ratio); dl = lg(bn["ratio"]) - lg(bo["ratio"])
            pg, pl = S.p_lt(dg_obs, dg, 0), S.p_gt(dl_obs, dl, 0); ok = np.isfinite(pg) and np.isfinite(pl)
            glo, ghi = S.basic_ci(dg_obs, dg); llo, lhi = S.basic_ci(dl_obs, dl)
            rows.append(dict(pair=pid, old=old, new=new, factor=f, err_old=on.overall_err, err_new=nn.overall_err, d_gap=dg_obs, d_gap_lo=glo, d_gap_hi=ghi, d_logratio=dl_obs, d_logratio_lo=llo, d_logratio_hi=lhi, p_gap=pg, p_lr=pl, p_D=max(pg, pl) if ok else 1.0, finite_B_gap=int(np.isfinite(dg).sum()), finite_B_lr=int(np.isfinite(dl).sum()), counted=pid != "C6"))
    r = pd.DataFrame(rows); r["family"] = np.where(~r.counted, "descriptive", np.where(r.factor == "smaller", "primary", "secondary")); r["p_holm"] = np.nan
    for fam in ("primary", "secondary"):
        m = r.family == fam; r.loc[m, "p_holm"] = S.holm_adjust(r.loc[m, "p_D"].values)
    r["reject_D"] = (r.p_holm <= 0.05) & r.family.isin(["primary", "secondary"]); r.to_csv(f"{out}/controlled_claims{tag}.csv", index=False); return r
def controlled_main(preds_dir, ctrl_dir, B, out, matched_dir=None):
    """v0.5: controlled-contrast replication of the gap-vs-ratio dissociation (protocol-v0.5). Never writes into results/."""
    assert B >= 10000 or os.environ.get("P8_TEST") == "1"; assert os.path.basename(os.path.normpath(out)) != "results"
    pairs = json.load(open("controlled_pairs.json")); lab = pd.read_csv(f"{preds_dir}/labels.csv"); G = pd.DataFrame({"y": lab.label.values}, index=pd.Index(lab.file_name, name="file_name")).sort_index(); A = load_ann("top")
    models = sorted({m for p in pairs.values() for m in p}); P = _load_dir([ctrl_dir, preds_dir], models, G); pairs = {k: v for k, v in pairs.items() if all(m in P for m in v)}
    pm = sorted({m for k in ("C1", "C2") if k in pairs for m in pairs[k]}); os.makedirs(out, exist_ok=True)
    df, boots, _ = run({m: P[m] for m in models if m in P}, G, A, B, 5, out, primary=CTRL_FACTORS); r = _ctrl_claims(df, boots, pairs, out, "")
    if matched_dir and os.path.isdir(matched_dir):
        PM = _load_dir([matched_dir], pm, G); pp = {k: v for k, v in pairs.items() if k in ("C1", "C2") and all(m in PM for m in v)}
        if pp: os.makedirs(out + "/matched", exist_ok=True); dfm, bm, _ = run(PM, G, A, B, 5, out + "/matched", primary=CTRL_FACTORS); _ctrl_claims(dfm, bm, pp, out + "/matched", "_matched")
    print("controlled done", out, len(r))

VS_OLD = "vit_base_patch16_224.augreg_in21k_ft_in1k"; VS_NEW = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"
VS_CELLS = [(224, 0.875), (224, 1.0), (448, 0.875), (448, 1.0)]
def viewsplit_main(preds_dir, matched_dir, vs_dir, B, out):
    """v0.6: resolution x field-of-view split for the ViT-B/16 -> EVA-02-B smaller-object change. Never writes into results/."""
    assert B >= 10000 or os.environ.get("P8_TEST") == "1"; assert os.path.basename(os.path.normpath(out)) != "results"
    lab = pd.read_csv(f"{preds_dir}/labels.csv"); G = pd.DataFrame({"y": lab.label.values}, index=pd.Index(lab.file_name, name="file_name")).sort_index(); A = load_ann("top")
    P = {}
    for (res, fov) in VS_CELLS:
        for m in (VS_OLD, VS_NEW):
            d, nm = ((matched_dir, m) if (res, fov) == (224, 0.875) else (vs_dir, f"{m}.r{res}_f{int(fov * 1000)}"))
            P.update({f"{m}@{res}_{fov}": _load_dir([d], [nm], G)[nm]})
    os.makedirs(out, exist_ok=True); df, boots, _ = run(P, G, A, B, 5, out, primary=["smaller"])
    lg = lambda v: np.where(np.asarray(v, float) > 0, np.log(np.where(np.asarray(v, float) > 0, v, 1)), np.nan)
    ch = {}; rows = []
    for (res, fov) in VS_CELLS:
        ko, kn = (f"{VS_OLD}@{res}_{fov}", "smaller"), (f"{VS_NEW}@{res}_{fov}", "smaller"); o, n = df[(df.model == ko[0]) & (df.factor == "smaller")].iloc[0], df[(df.model == kn[0]) & (df.factor == "smaller")].iloc[0]
        dg = np.asarray(boots[kn]["gap"], float) - np.asarray(boots[ko]["gap"], float); dl = lg(boots[kn]["ratio"]) - lg(boots[ko]["ratio"]); tg, tl = n.gap - o.gap, np.log(n.ratio) - np.log(o.ratio)
        ch[(res, fov)] = (tg, dg, tl, dl); glo, ghi = S.basic_ci(tg, dg); llo, lhi = S.basic_ci(tl, dl)
        rows.append(dict(res=res, fov=fov, err_old=o.overall_err, err_new=n.overall_err, d_gap=tg, d_gap_lo=glo, d_gap_hi=ghi, d_logratio=tl, d_logratio_lo=llo, d_logratio_hi=lhi))
    pd.DataFrame(rows).to_csv(f"{out}/viewsplit_cells.csv", index=False)
    spec = [("resolution effect at fov 0.875", (448, 0.875), (224, 0.875)), ("resolution effect at fov 1.0", (448, 1.0), (224, 1.0)), ("fov effect at res 224", (224, 1.0), (224, 0.875)), ("fov effect at res 448", (448, 1.0), (448, 0.875))]; cr = []
    for nm, a, b in spec:
        d_obs = ch[a][0] - ch[b][0]; d_b = ch[a][1] - ch[b][1]; dl_obs = ch[a][2] - ch[b][2]; dl_b = ch[a][3] - ch[b][3]
        p = 2 * min(S.p_gt(d_obs, d_b, 0), S.p_lt(d_obs, d_b, 0)); lo, hi = S.basic_ci(d_obs, d_b); llo, lhi = S.basic_ci(dl_obs, dl_b)
        cr.append(dict(contrast=nm, d_gap_diff=d_obs, lo=lo, hi=hi, p_raw=min(1.0, p) if np.isfinite(p) else 1.0, d_logratio_diff=dl_obs, lr_lo=llo, lr_hi=lhi))
    cr = pd.DataFrame(cr); cr["p_holm"] = S.holm_adjust(cr.p_raw.values); cr["supported"] = cr.p_holm <= 0.05; cr.to_csv(f"{out}/viewsplit_contrasts.csv", index=False)
    res_ok = cr.supported.iloc[:2].all(); fov_ok = cr.supported.iloc[2:].all(); res_any = cr.supported.iloc[:2].any(); fov_any = cr.supported.iloc[2:].any()
    verdict = "resolution-driven" if (res_ok and not fov_any) else "field-of-view-driven" if (fov_ok and not res_any) else "not separable in this grid"
    open(f"{out}/viewsplit_verdict.txt", "w").write(verdict + "\n"); print("viewsplit done:", verdict)
def load_real(preds_dir):
    lab = pd.read_csv(f"{preds_dir}/labels.csv"); assert lab.file_name.is_unique and len(lab) == 50000
    G = pd.DataFrame({"y": lab.label.values}, index=pd.Index(lab.file_name, name="file_name")).sort_index()
    meta = pd.read_csv("models.csv"); P = {}
    for m in meta.model:
        f = f"{preds_dir}/{m}.csv"
        if not os.path.exists(f): print("MISSING", m); continue
        p = pd.read_csv(f).set_index("file_name").sort_index(); assert p.index.equals(G.index) and np.array_equal(p.label.values, G.y.values), m
        k = np.array([[int(x) for x in t.split()] for t in p.top5]); assert k.shape == (50000, 5) and (k[:, 0] == p.pred.values).all() and all(len(set(r)) == 5 for r in k), m
        assert not p[["label", "pred", "top5"]].isna().any().any() and k.min() >= 0 and k.max() <= 999 and p.pred.between(0, 999).all(), m + ": NaN or class id outside 0..999"
        P[m] = (p.pred.values != G.y.values)
    return P, G, meta
def main_real(preds_dir, B, out, seed=5, cluster=False):
    assert B >= 10000 or os.environ.get('P8_TEST') == '1', 'protocol v0.4: real runs require B >= 10000'
    P, G, meta = load_real(preds_dir); A = load_ann("top"); assert len(P) == 13 and set(P) == set(meta.model), "need exactly 13 prediction files"
    old_new = {}
    for reg, g in meta.groupby("regime"):
        o = g[g.endpoint == "old"].model.tolist(); n = g[g.endpoint == "new"].model.tolist()
        if o and n: old_new[reg] = (o[0], n[0])
    assert len(old_new) == 3, old_new
    for reg, (o, n) in old_new.items(): assert o in P and n in P, f"missing endpoint prediction file for {reg}: {o}, {n}"
    assert len(PRIMARY) == 8 and set(P) == set(meta.model), 'all 13 roster files required'
    df, boots, obs = run(P, G, A, B, seed, out, primary=PRIMARY, raw_only=[f for f in FACTORS if f not in PRIMARY], cluster=cluster)
    dec, ch, ex = decisions(df, boots, meta, PRIMARY, old_new, expect_claims=len(PRIMARY) * 3 * 3)
    dec.to_csv(f"{out}/decisions.csv", index=False); ch.to_csv(f"{out}/paired_changes.csv", index=False); ex.to_csv(f"{out}/exploratory_equivalence.csv", index=False)
    # secondary: Kendall tau_b of standardised penalties old vs new per regime, bootstrap CI (shared stream)
    rows = []
    for reg, (o, n) in old_new.items():
        x = np.array([df[(df.model == o) & (df.factor == f)]["std"].iloc[0] for f in PRIMARY]); y = np.array([df[(df.model == n) & (df.factor == f)]["std"].iloc[0] for f in PRIMARY])
        def tau(a, b_):
            a, b_ = np.asarray(a, float), np.asarray(b_, float)
            return S.kendall_tau_b(a, b_) if np.isfinite(a).all() and np.isfinite(b_).all() and len(set(a)) > 1 and len(set(b_)) > 1 else np.nan
        bt = [tau([boots[(o, f)]["std"][b] for f in PRIMARY], [boots[(n, f)]["std"][b] for f in PRIMARY]) for b in range(B)]
        t = tau(x, y); lo, hi = S.basic_ci(t, bt); loo = [tau(np.delete(x, i), np.delete(y, i)) for i in range(len(PRIMARY))]
        rows.append(dict(regime=reg, tau_b=t, lo=lo, hi=hi, finite_B=int(np.isfinite(bt).sum()), loo_min=np.nanmin(loo), loo_max=np.nanmax(loo), observed_defined=bool(np.isfinite(t))))
    pd.DataFrame(rows).to_csv(f"{out}/kendall_tau.csv", index=False)
    ki = G.index.get_indexer(A.index); om = np.ones(len(G), bool); om[ki] = False
    pd.DataFrame({m: {"acc_full": 100 * (1 - P[m].mean()), "acc_annotated": 100 * (1 - P[m][ki].mean()), "acc_omitted": 100 * (1 - P[m][om].mean()), "n_omitted": int(om.sum())} for m in P}).T.to_csv(f"{out}/accuracy_sets.csv")
    print(dec[dec.holm_reject].to_string()); print("done", out, "claims", len(dec), "B", B)

def real_labels():
    import timm
    r = json.load(open(os.path.join(os.path.dirname(timm.__file__), "data", "_info", "imagenet_real_labels.json"))); assert len(r) == 50000; return r
def endpoints(meta):
    d = {}
    for reg, g in meta.groupby("regime"):
        o = g[g.endpoint == "old"].model.tolist(); n = g[g.endpoint == "new"].model.tolist()
        if o and n: d[reg] = (o[0], n[0])
    return d

def real_main(preds_dir, B, out):
    """ReaL sensitivity (planned, v0.4c): original-label and ReaL errors on the SAME eligible annotated images (non-empty ReaL set), same bootstrap stream (seed 5);
    paired endpoint changes for both. Descriptive (no Holm). Outputs in out_orig_eligible/ and out_real/."""
    assert B >= 10000 or os.environ.get('P8_TEST') == '1', 'protocol v0.4: real runs require B >= 10000'
    P0, G, meta = load_real(preds_dir); R = real_labels(); eligible = np.array([len(x) > 0 for x in R]); old_new = endpoints(meta)
    assert set(P0) == set(meta.model), "all 13 files required"
    PR = {}
    for m in meta.model:
        p = pd.read_csv(f"{preds_dir}/{m}.csv").set_index("file_name").sort_index(); assert p.index.equals(G.index)
        PR[m] = np.array([int(p.pred.values[i]) not in R[i] for i in range(len(G))])
    A = load_ann("top"); A = A[eligible[G.index.get_indexer(A.index)]]
    res = {}
    for tag, P in (("orig_eligible", P0), ("real", PR)):
        o = f"{out}_{tag}"; df, boots, _ = run(P, G, A, B, 5, o, primary=PRIMARY, raw_only=[f for f in FACTORS if f not in PRIMARY])
        dec, ch, ex = decisions(df, boots, meta, PRIMARY, old_new, expect_claims=len(PRIMARY) * 3 * 3); ch.to_csv(f"{o}/paired_changes.csv", index=False); dec.to_csv(f"{o}/decisions_descriptive.csv", index=False); res[tag] = ch
    print("ReaL sensitivity done; eligible annotated images:", len(A), "of", 48868)

def multi_main(preds_dir, B, out):
    """All-recorded-factors sensitivity (planned, v0.2/v0.4c): same pipeline and bootstrap stream on the multi-flag annotations (an image can carry several factors). Descriptive (no confirmatory claims); outputs in out_multi/."""
    assert B >= 10000 or os.environ.get('P8_TEST') == '1', 'protocol v0.4: real runs require B >= 10000'
    P, G, meta = load_real(preds_dir); A = load_ann("multi"); old_new = endpoints(meta); assert len(P) == 13 and len(old_new) == 3
    o = f"{out}_multi"; df, boots, _ = run(P, G, A, B, 5, o, primary=PRIMARY, raw_only=[f for f in FACTORS if f not in PRIMARY])
    dec, ch, ex = decisions(df, boots, meta, PRIMARY, old_new, expect_claims=len(PRIMARY) * 3 * 3); ch.to_csv(f"{o}/paired_changes.csv", index=False); dec.to_csv(f"{o}/decisions_descriptive.csv", index=False)
    print("multi-flag sensitivity done; annotated images:", len(A))

def matched_main(preds_dir, B, out):
    """Matched-preprocessing sensitivity (planned): the six endpoint checkpoints re-scored under one common view (predict_matched.py). Same pipeline, claim family and bootstrap stream (seed 5) as the main run; descriptive (no confirmatory claims). Outputs in out_matched/."""
    assert B >= 10000 or os.environ.get('P8_TEST') == '1', 'protocol v0.4: real runs require B >= 10000'
    meta = pd.read_csv("models.csv"); old_new = endpoints(meta); need = sorted({m for p in old_new.values() for m in p}); assert len(need) == 6, need
    lab = pd.read_csv(f"{preds_dir}/labels.csv"); G = pd.DataFrame({"y": lab.label.values}, index=pd.Index(lab.file_name, name="file_name")).sort_index(); P = {}
    for m in need:
        p = pd.read_csv(f"{preds_dir}/{m}.csv").set_index("file_name").sort_index(); assert p.index.equals(G.index) and np.array_equal(p.label.values, G.y.values), m
        assert p.pred.between(0, 999).all() and not p.isna().any().any(), m; P[m] = (p.pred.values != G.y.values)
    A = load_ann("top"); o = f"{out}_matched"
    df, boots, _ = run(P, G, A, B, 5, o, primary=PRIMARY, raw_only=[f for f in FACTORS if f not in PRIMARY])
    dec, ch, ex = decisions(df, boots, meta, PRIMARY, old_new, expect_claims=len(PRIMARY) * 3 * 3); ch.to_csv(f"{o}/paired_changes.csv", index=False); dec.to_csv(f"{o}/decisions_descriptive.csv", index=False)
    print("matched-view sensitivity done; models:", need)

def simulate(n_img=50000, seed=0):
    """planted truth: model m has base error e_m; factor 'pose' multiplies odds by 1.5 for old model, 1.5 for new (persistent ratio, shrinking gap); 'background' ratio 1.0 for new (equivalent)."""
    rng = np.random.default_rng(seed)
    names = [f"val_{i:08d}" for i in range(n_img)]; y = rng.integers(0, 1000, n_img)
    G = pd.DataFrame({"y": y}, index=pd.Index([f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(1, n_img + 1)], name="file_name")).sort_index()
    keep = rng.random(n_img) < 0.977; keep &= y != 899
    A = pd.DataFrame({f: 0 for f in FACTORS}, index=G.index[keep]); A["class"] = y[keep]
    A.loc[:, "pose"] = (rng.random(keep.sum()) < 0.33).astype(int); A.loc[:, "background"] = (rng.random(keep.sum()) < 0.31).astype(int)
    for f in PRIMARY:
        if f not in ("pose", "background"): A[f] = (rng.random(keep.sum()) < 0.1).astype(int)
    P = {}; TRUTH = {}
    for m, e, rp, rb in [("old", 0.40, 1.5, 1.4), ("new", 0.15, 1.5, 1.0)]:
        pe = np.full(n_img, e); ia = np.where(keep)[0]
        pe[ia] = np.where(A["pose"].values == 1, e * rp, e) ; pe[ia] = np.where(A["background"].values == 1, pe[ia] * rb / 1.0, pe[ia])
        pe = np.minimum(pe, 0.95); P[m] = rng.random(n_img) < pe; TRUTH[m] = pe[ia]
    return P, G, A, TRUTH
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true"); ap.add_argument("--preds"); ap.add_argument("--real", action="store_true"); ap.add_argument("--multi", action="store_true"); ap.add_argument("--matched", action="store_true"); ap.add_argument("--B", type=int, default=0); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--clusterboot", action="store_true"); ap.add_argument("--altpairs", action="store_true"); ap.add_argument("--controlled", action="store_true"); ap.add_argument("--viewsplit", action="store_true"); ap.add_argument("--vsdir"); ap.add_argument("--matcheddir"); ap.add_argument("--ctrl"); ap.add_argument("--ctrlmatched"); ap.add_argument("--out", default="results_sim"); a = ap.parse_args()
    a.B = a.B or (10000 if a.preds else 300)
    if a.preds and a.viewsplit: viewsplit_main(a.preds, a.matcheddir, a.vsdir, a.B, a.out); sys.exit(0)
    if a.preds and a.controlled: controlled_main(a.preds, a.ctrl, a.B, a.out, a.ctrlmatched); sys.exit(0)
    if a.preds and a.altpairs: altpairs_main(a.preds, a.B, a.out); sys.exit(0)
    if a.preds and a.matched: matched_main(a.preds, a.B, a.out); sys.exit(0)
    if a.preds and a.multi: multi_main(a.preds, a.B, a.out); sys.exit(0)
    if a.preds and a.real: real_main(a.preds, a.B, a.out); sys.exit(0)
    if a.preds:
        assert (a.seed == 5 and not a.clusterboot) or os.path.basename(os.path.normpath(a.out)) != 'results', 'v0.4e/f: alternative seeds and cluster bootstrap must not write to results/'
        main_real(a.preds, a.B, a.out, a.seed, a.clusterboot); sys.exit(0)
    if a.sim:
        P, G, A, T = simulate(); df, b, o = run(P, G, A, a.B, 5, a.out, primary=["pose", "background", "pattern"])
        print(df[["model", "factor", "ratio", "ratio_lo", "ratio_hi", "gap", "std", "n", "overall_err"]].round(3).to_string())
        for _, r in df.iterrows():   # truth = expected ratio/gap from the planted error probabilities on the annotated images
            fl = A[r.factor].values.astype(bool); pe = T[r.model]; tr = pe[fl].mean() / pe.mean(); tg = 100 * (pe[fl].mean() - pe.mean())
            hw = (r.ratio_hi - r.ratio_lo) / 2; assert abs(r.ratio - tr) < 2 * hw, (r.model, r.factor, r.ratio, tr, hw)
            hg = (r.gap_hi - r.gap_lo) / 2; assert abs(r.gap - tg) < 2 * hg, (r.model, r.factor, r.gap, tg, hg)
        dec, chg, exq = decisions(df, b, None, ["pose", "background", "pattern"], {"sim": ("old", "new")}, expect_claims=9); print(dec.round(4).to_string()); print(chg.round(2).to_string())
        g = dec.set_index(["factor", "claim"]).holm_reject
        assert g[("pose", "persistent_both")] and g[("pose", "decrease_signed_gap")], "pose: persistent ratio, shrinking gap"
        assert g[("background", "decrease_signed_gap")] and not g[("background", "remaining_penalty")], "background: gap narrowed, no remaining penalty"
        assert not g[("pattern", "remaining_penalty")], "null factor: no remaining penalty"
        d = df.set_index(["model", "factor"]); assert d.loc[("new", "pose"), "gap"] < d.loc[("old", "pose"), "gap"]
        assert d.loc[("new", "pattern"), "ratio_lo"] < 1.0 < d.loc[("new", "pattern"), "ratio_hi"]
        print("SIM OK: pipeline recovers planted ratio and gap within 2 half-widths for every model/factor; null covers 1; gap shrinks old->new")
