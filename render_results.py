"""All results displays from results/*.csv. Usage: python render_results.py RESULTS_DIR [--sim].  Writes paper/results_macros.tex, paper/tab_claims.tex, paper/tab_models_acc.tex, figures/fig_changes.pdf, figures/fig_rank.pdf.
Nothing is typed by hand: every number in Results comes from here."""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = sys.argv[1] if len(sys.argv) > 1 else "results"; os.makedirs("figures", exist_ok=True); REAL = os.path.basename(os.path.normpath(res)) == "results"
if not REAL: print("NOT results/: writing to paper_test/ instead of paper/ (synthetic outputs never enter the manuscript)"); os.makedirs("paper_test", exist_ok=True)
PD = "paper" if REAL else "paper_test"; FD = "figures" if REAL else "figures_sim"; os.makedirs(FD, exist_ok=True)
D = pd.read_csv(f"{res}/decisions.csv"); C = pd.read_csv(f"{res}/paired_changes.csv"); M = pd.read_csv(f"{res}/per_model_factor.csv"); K = pd.read_csv(f"{res}/kendall_tau.csv"); AC = pd.read_csv(f"{res}/accuracy_sets.csv", index_col=0)
meta = pd.read_csv("models.csv"); REG = {"A_supervised_1k": "ImageNet-1k only", "A2_in21k_pretrained": "Larger pretraining", "B_zeroshot": "Zero-shot"}
FAC = ["background", "pose", "pattern", "color", "smaller", "shape", "partial_view", "subcategory"]; nm = lambda f: f.replace("_", " ")
# ---- macros
mac = []; add = lambda k, v: mac.append(f"\\newcommand{{\\{k}}}{{{v}}}")
add("nClaims", len(D)); add("nReject", int(D.holm_reject.sum())); add("nUndefined", int((D.status == "undefined").sum()))
for c in D.claim.unique(): add("nReject" + "".join(w.capitalize() for w in c.split("_")), int(D[D.claim == c].holm_reject.sum()))
for r, row in K.set_index("regime").iterrows(): st = {"A_supervised_1k": "Sup", "A2_in21k_pretrained": "Pretrain", "B_zeroshot": "Zero"}[r]; add("tau" + st, f"{row.tau_b:.2f}"); add("tau" + st + "lo", f"{max(row.lo, -1):.2f}"); add("tau" + st + "hi", f"{min(row.hi, 1):.2f}")  # tau_b lies in [-1,1]: basic-interval limits are clipped
# ---- per-endpoint and per-change macros (letters only in names): \m<Model><factor><Stat>, \c<Regime><factor><Stat>, \a<Model>err
TAG = {"alexnet.tv_in1k": "AN", "convnext_base.fb_in1k": "CN", "vit_base_patch16_224.augreg_in21k_ft_in1k": "ViT", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k": "EVA", "clip_b16_openai": "CLIPB", "siglip2_b16_webli": "SigLIP"}
RT = {"A_supervised_1k": "Sup", "A2_in21k_pretrained": "Pretrain", "B_zeroshot": "Zero"}; fk = lambda f: f.replace("_", "")
f1 = lambda v: "NA" if not np.isfinite(v) else f"{v:.1f}".replace("-", "$-$"); f2 = lambda v: "NA" if not np.isfinite(v) else f"{v:.2f}".replace("-", "$-$")
for _, r in M[M.model.isin(TAG)].iterrows():
    t = TAG[r.model]; k = "m" + t + fk(r.factor)
    for sx, x, fm in (("R", "ratio", f2), ("Rlo", "ratio_lo", f2), ("Rhi", "ratio_hi", f2), ("Gap", "gap", f1), ("Gaplo", "gap_lo", f1), ("Gaphi", "gap_hi", f1), ("Std", "std", f1), ("Stdlo", "std_lo", f1), ("Stdhi", "std_hi", f1), ("N", "n", lambda v: f"{int(v):,}".replace(",", "{,}"))): add(k + sx, fm(r[x]))
for _, r in M.drop_duplicates("model").iterrows():
    if r.model in TAG: add("a" + TAG[r.model] + "err", f1(100 * r.overall_err))
for _, r in C.iterrows():
    k = "c" + RT[r.regime] + fk(r.factor)
    for sx, x, fm in (("Gap", "d_gap", f1), ("Gaplo", "d_gap_lo", f1), ("Gaphi", "d_gap_hi", f1), ("Std", "d_std", f1), ("Stdlo", "d_std_lo", f1), ("Stdhi", "d_std_hi", f1), ("Lr", "d_logratio", f2), ("Lrlo", "d_logratio_lo", f2), ("Lrhi", "d_logratio_hi", f2)): add(k + sx, fm(r[x]))
for f, r in M.drop_duplicates("factor").set_index("factor").iterrows():  # support: \sc<factor> classes, \sx<factor> % of factor-present images excluded, \sn<factor> leading-factor images
    add("supn" + fk(f), f"{int(r.n):,}".replace(",", "{,}"))
    if np.isfinite(r.sup_classes): add("supcls" + fk(f), int(r.sup_classes)); add("supexcl" + fk(f), f"{100 * r.excl_frac:.0f}")
# ---- ReaL sensitivity (planned, v0.4c): \co<Regime><factor><Stat> original labels on eligible images, \cr... ReaL labels; \sens<Orig|Real>Reject<Claim>
for tag, pre in (("orig_eligible", "co"), ("real", "cr"), ("multi", "cm")):
    if not os.path.exists(f"{res}_{tag}/paired_changes.csv"): continue
    Cs = pd.read_csv(f"{res}_{tag}/paired_changes.csv"); Ds = pd.read_csv(f"{res}_{tag}/decisions_descriptive.csv")
    for _, r in Cs.iterrows():
        k = pre + RT[r.regime] + fk(r.factor)
        for sx, x, fm in (("Gap", "d_gap", f1), ("Gaplo", "d_gap_lo", f1), ("Gaphi", "d_gap_hi", f1), ("Lr", "d_logratio", f2), ("Lrlo", "d_logratio_lo", f2), ("Lrhi", "d_logratio_hi", f2)): add(k + sx, fm(r[x]))
    for c in Ds.claim.unique(): add("sens" + {"orig_eligible": "Orig", "real": "Real", "multi": "Multi"}[tag] + "Reject" + "".join(w.capitalize() for w in c.split("_")), int(Ds[Ds.claim == c].holm_reject.sum()))
_k = ["regime", "factor", "claim"]   # post hoc robustness (v0.4e seeds, v0.4f class resampling, v0.4g multiplicity): macros for the robustness subsection
for _sd in (11, 23):
    if os.path.exists(f"{res}_seed{_sd}/decisions.csv"):
        _m = D.merge(pd.read_csv(f"{res}_seed{_sd}/decisions.csv"), on=_k, suffixes=("", "_s")); add(f"seed{ {11:'Eleven',23:'TwentyThree'}[_sd] }Same", int((_m.holm_reject == _m.holm_reject_s).sum())); add(f"seed{ {11:'Eleven',23:'TwentyThree'}[_sd] }MaxDp", f"{(_m.p_holm - _m.p_holm_s).abs().max():.2f}")
if os.path.exists(f"{res}_cluster/decisions.csv"):
    _c = pd.read_csv(f"{res}_cluster/decisions.csv"); add("clusterReject", int(_c.holm_reject.sum()))
    for _cl, _nm in (("remaining_penalty", "RemainingPenalty"), ("persistent_both", "PersistentBoth"), ("decrease_signed_gap", "DecreaseSignedGap")): add("cluster" + _nm, int(_c[_c.claim == _cl].holm_reject.sum()))
    _cc = pd.read_csv(f"{res}_cluster/paired_changes.csv"); _r = _cc[(_cc.regime == "A_supervised_1k") & (_cc.factor == "smaller")].iloc[0]
    add("clusterSupSmallerLr", f2(_r.d_logratio)); add("clusterSupSmallerLrlo", f2(_r.d_logratio_lo)); add("clusterSupSmallerLrhi", f2(_r.d_logratio_hi))
if os.path.exists(f"{res}_matched/paired_changes.csv"):
    _m = pd.read_csv(f"{res}_matched/paired_changes.csv")
    import json, re as _re; _v = json.load(open("preds_matched/alexnet.tv_in1k.recipe.json"))["view"]; add("mvResize", _re.search(r"Resize\(size=(\d+)", _v).group(1)); add("mvCrop", _re.search(r"CenterCrop\(size=\((\d+)", _v).group(1))
    _dm = pd.read_csv(f"{res}_matched/decisions_descriptive.csv"); _dn = pd.read_csv(f"{res}/decisions.csv"); _j = _dn.merge(_dm, on=["regime", "factor", "claim"], suffixes=("", "_m")); _j = _j[_j.holm_reject]
    add("mvKept", int(_j.holm_reject_m.sum())); add("mvNative", len(_j))
    for _t, _mm in (("EVA", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"), ("ViT", "vit_base_patch16_224.augreg_in21k_ft_in1k")):
        _q = pd.read_csv(f"preds_matched/{_mm}.csv"); add("mvTop" + _t, f"{100 * (_q.label == _q.pred).mean():.2f}"); _n0 = pd.read_csv(f"preds/{_mm}.csv"); add("mvNat" + _t, f"{100 * (_n0.label == _n0.pred).mean():.2f}")
    _g = pd.read_csv("preds_matched/alexnet.tv_in1k.csv"); add("mvAlexTop", f"{100 * (_g.label == _g.pred).mean():.2f}"); add("mvNImages", f"{len(_g):,}".replace(",", "{,}"))
    for _rg, _p in (("A_supervised_1k", "Sup"), ("A2_in21k_pretrained", "Lp"), ("B_zeroshot", "Zs")):
        for _f, _n in (("smaller", "Smaller"), ("subcategory", "Subcat")):
            _r = _m[(_m.regime == _rg) & (_m.factor == _f)].iloc[0]
            for _k, _c in (("Gap", "d_gap"), ("Lr", "d_logratio")):
                add(f"mv{_p}{_n}{_k}", f2(_r[_c])); add(f"mv{_p}{_n}{_k}lo", f2(_r[_c + "_lo"])); add(f"mv{_p}{_n}{_k}hi", f2(_r[_c + "_hi"]))
if os.path.exists("results_viewsplit/viewsplit_cells.csv"):
    _vc = pd.read_csv("results_viewsplit/viewsplit_cells.csv"); _vt = pd.read_csv("results_viewsplit/viewsplit_contrasts.csv")
    for _i, _nm in enumerate(("LoA", "LoB", "HiA", "HiB")):
        _r = _vc.iloc[_i]; add(f"vs{_nm}Gap", f2(_r.d_gap)); add(f"vs{_nm}Gaplo", f2(_r.d_gap_lo)); add(f"vs{_nm}Gaphi", f2(_r.d_gap_hi)); add(f"vs{_nm}Lr", f2(_r.d_logratio)); add(f"vs{_nm}Lrlo", f2(_r.d_logratio_lo)); add(f"vs{_nm}Lrhi", f2(_r.d_logratio_hi)); add(f"vs{_nm}ErrOld", f1(100 * _r.err_old)); add(f"vs{_nm}ErrNew", f1(100 * _r.err_new))
    for _i, _nm in enumerate(("ResA", "ResB", "FovA", "FovB")):
        _r = _vt.iloc[_i]; add(f"vs{_nm}Diff", f2(_r.d_gap_diff)); add(f"vs{_nm}lo", f2(_r.lo)); add(f"vs{_nm}hi", f2(_r.hi)); add(f"vs{_nm}P", f"{_r.p_holm:.4f}" if _r.p_holm < 0.001 else f"{_r.p_holm:.2f}")
    add("vsVerdict", open("results_viewsplit/viewsplit_verdict.txt").read().strip())
    for _mm, _t in (("vit_base_patch16_224.augreg_in21k_ft_in1k", "Vit"), ("eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "Eva")):
        for _res_, _f_, _nm in ((224, 1000, "LoB"), (448, 875, "HiA"), (448, 1000, "HiB")):
            _q = pd.read_csv(f"preds_viewsplit/{_mm}.r{_res_}_f{_f_}.csv"); add(f"vsTop{_t}{_nm}", f"{100 * (_q.label == _q.pred).mean():.2f}")
_pm = pd.read_csv(f"{res}/per_model_factor.csv")
for _f, _n in (("color", "Color"), ("shape", "Shape")):
    _r = _pm[(_pm.model == "siglip2_b16_webli") & (_pm.factor == _f)].iloc[0]
    for _k, _v in (("Gap", _r.gap), ("SupGap", _r.sup_gap), ("Std", _r["std"]), ("Stdlo", _r.std_lo), ("Stdhi", _r.std_hi)): add(f"sig{_n}{_k}", f2(_v))
    add(f"sig{_n}Cls", int(_r.sup_classes))
_SV = {"primary": f"{res}/decisions.csv", "original labels, ReaL-eligible images": f"{res}_orig_eligible/decisions_descriptive.csv", "seed 11": f"{res}_seed11/decisions.csv", "seed 23": f"{res}_seed23/decisions.csv", "all recorded flags": f"{res}_multi/decisions_descriptive.csv", "ReaL labels (eligible images)": f"{res}_real/decisions_descriptive.csv", "class resampling": f"{res}_cluster/decisions.csv", "common view": f"{res}_matched/decisions_descriptive.csv"}
if all(os.path.exists(v) for v in _SV.values()):
    _K = ["regime", "factor", "claim"]; _S = None
    for _n, _f in _SV.items():
        _d = pd.read_csv(_f)[_K + ["holm_reject"]].rename(columns={"holm_reject": _n}); _S = _d if _S is None else _S.merge(_d, on=_K)
    _P = _S[_S["primary"]]; _core = _P[_P[list(_SV)].all(axis=1)]
    add("nCore", len(_core)); add("nCoreOf", len(_P))
    add("nCoreGapDec", int((_core.claim == "decrease_signed_gap").sum())); add("nGapDecAll", int((_P.claim == "decrease_signed_gap").sum()))
    
    for _rg, _p in (("A_supervised_1k", "Sup"), ("A2_in21k_pretrained", "Lp"), ("B_zeroshot", "Zs")): add("nCore" + _p, int((_core.regime == _rg).sum()))
    _rows = [f"{_n} & {int(_P[_n].sum())} & {int(_P[_P.claim == 'remaining_penalty'][_n].sum())} & {int(_P[_P.claim == 'persistent_both'][_n].sum())} & {int(_P[_P.claim == 'decrease_signed_gap'][_n].sum())} \\\\" for _n in _SV]
    _rows.append(f"\\textbf{{supported in every listed run}} & {len(_core)} & {int((_core.claim == 'remaining_penalty').sum())} & {int((_core.claim == 'persistent_both').sum())} & {int((_core.claim == 'decrease_signed_gap').sum())} \\\\\\\\")
    open(PD + "/tab_survival.tex", "w").write("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\caption{Claims supported in the main analysis and still supported in each run, by claim type.}\\label{tab:survival}\\begin{tabular}{@{}lrrrr@{}}\\toprule Run & All & Penalty & Both & Gap  \\\\\\midrule " + " ".join(_rows) + "\\bottomrule\\end{tabular}\\end{table}\n")
    _t = open(PD + "/tab_survival.tex").read().replace("\\\\\\\\bottomrule", "\\\\\\bottomrule"); open(PD + "/tab_survival.tex", "w").write(_t)
if os.path.exists(f"{res}_altpairs/year_trend.csv"):
    _y = pd.read_csv(f"{res}_altpairs/year_trend.csv"); _y = _y[_y.year == "arch_year"]
    for _r in _y.itertuples(): add("yr" + ("Lr" if _r.measure == "log_ratio" else "Gap") + "".join(w.capitalize() for w in _r.factor.split("_")), f"{_r.spearman:.2f}")
if os.path.exists(f"{res}_altpairs/paired_changes.csv"):
    _a = pd.read_csv(f"{res}_altpairs/paired_changes.csv"); _a = _a[_a.regime != "alexnet>convnext_b"]; add("altNPairs", int(_a.regime.nunique()))
    for _f, _n in (("smaller", "Smaller"), ("subcategory", "Subcategory"), ("pose", "Pose")):
        _x = _a[_a.factor == _f]; add("alt" + _n + "GapNeg", int((_x.d_gap_hi < 0).sum())); add("alt" + _n + "LrPos", int((_x.d_logratio_lo > 0).sum())); add("alt" + _n + "LrPoint", int((_x.d_logratio > 0).sum()))
if os.path.exists("supplement/multiplicity_sensitivity.csv"):
    _u = pd.read_csv("supplement/multiplicity_sensitivity.csv").iloc[0]; add("multBonf", int(_u.bonferroni)); add("multBH", int(_u.benjamini_hochberg_q005)); add("multUnadj", int(_u.unadjusted_005))
if os.path.exists(f"{res}_orig_eligible/decisions_descriptive.csv"):  # zero-shot background both-endpoints claim: all images vs eligible images, original labels
    _p = lambda d: float(d[(d.factor == "background") & (d.claim == "persistent_both") & (d.regime == "B_zeroshot")].p_holm.iloc[0])
    add("pAllZeroBgBoth", f"{_p(D):.3f}"); add("pEligZeroBgBoth", f"{_p(pd.read_csv(f'{res}_orig_eligible/decisions_descriptive.csv')):.3f}")
if os.path.exists(f"{res}_real/paired_changes.csv"):  # recompute eligible annotated image count exactly as analyze.py --real does
    import analyze as AZ; R_ = AZ.real_labels(); _, G_, _ = AZ.load_real("preds"); A_ = AZ.load_ann("top"); el = np.array([len(x) > 0 for x in R_])[G_.index.get_indexer(A_.index)]; add("nEligible", f"{int(el.sum()):,}".replace(",", "{,}")); add("nAnnotated", f"{len(A_):,}".replace(",", "{,}"))
for tag, pre in (("orig_eligible", "mo"), ("real", "mr")):   # endpoint ratios on the ReaL-eligible images: \mo<Model><factor>R (original labels), \mr... (ReaL labels)
    if not os.path.exists(f"{res}_{tag}/per_model_factor.csv"): continue
    for _, r in pd.read_csv(f"{res}_{tag}/per_model_factor.csv").query("model in @TAG").iterrows(): add(pre + TAG[r.model] + fk(r.factor) + "R", f2(r.ratio))

# ---- v0.5 controlled contrasts (results_controlled/) ----
if os.path.exists("results_controlled/controlled_claims.csv"):
    _c = pd.read_csv("results_controlled/controlled_claims.csv"); _m = pd.read_csv("results_controlled/matched/controlled_claims_matched.csv")
    _nm = {"C1": "C1", "C2": "C2", "C3": "C3", "C4": "C4", "C5": "C5"}
    _p = _c[(_c.family == "primary")]; _s = _c[(_c.family == "secondary")]
    mac += [f"\\newcommand{{\\ctrlPlo}}{{{_p.p_holm.min():.2f}}}", f"\\newcommand{{\\ctrlPhi}}{{{_p.p_holm.max():.2f}}}", "\\newcommand{\\ctrlTol}{0.6}", f"\\newcommand{{\\ctrlKprim}}{{{int(_p.reject_D.sum())}}}", f"\\newcommand{{\\ctrlKsec}}{{{int(_s.reject_D.sum())}}}", f"\\newcommand{{\\ctrlNsec}}{{{len(_s)}}}"]
    _gapneg = int(((_p.d_gap_hi < 0)).sum()); _lrpos = int((_p.d_logratio_lo > 0).sum()); _pt = int(((_p.d_gap < 0) & (_p.d_logratio > 0)).sum())
    mac += [f"\\newcommand{{\\ctrlGapNeg}}{{{_gapneg}}}", f"\\newcommand{{\\ctrlLrPos}}{{{_lrpos}}}", f"\\newcommand{{\\ctrlPointBoth}}{{{_pt}}}"]
    _L = {"C1": "ResNet-50 TV $\\to$ A1", "C2": "ResNet-50 TV $\\to$ TV2", "C3": "ViT-B/16 original $\\to$ AugReg", "C4": "ConvNeXt-B 1k $\\to$ 22k", "C5": "Swin-B 1k $\\to$ 22k"}
    _rows = []
    for _k, _lab in _L.items():
        _x = _p[_p.pair == _k].iloc[0]
        _rows.append(f"{_lab} & {100*(_x.err_new-_x.err_old):.1f} & {_x.d_gap:.2f} [{_x.d_gap_lo:.2f}, {_x.d_gap_hi:.2f}] & {_x.d_logratio:.3f} [{_x.d_logratio_lo:.3f}, {_x.d_logratio_hi:.3f}] & {_x.p_holm:.2f} \\\\")
    for _k, _lab in (("C1", "ResNet-50 TV $\\to$ A1, common view"), ("C2", "ResNet-50 TV $\\to$ TV2, common view")):
        _x = _m[(_m.pair == _k) & (_m.factor == "smaller")].iloc[0]
        _rows.append(f"{_lab} & {100*(_x.err_new-_x.err_old):.1f} & {_x.d_gap:.2f} [{_x.d_gap_lo:.2f}, {_x.d_gap_hi:.2f}] & {_x.d_logratio:.3f} [{_x.d_logratio_lo:.3f}, {_x.d_logratio_hi:.3f}] & {_x.p_D:.2f}$^\\dagger$ \\\\")
    open(PD + "/tab_controlled.tex", "w").write("\\begin{table*}[t]\\centering\\small\\caption{Controlled contrasts, smaller objects (leading-flag annotations). Paired changes with pointwise 95\\% intervals; $p$ is Holm-adjusted over the five native-view contrasts for the joint claim (gap decrease and log-ratio increase). $^\\dagger$Common-view sensitivity, unadjusted $p$ for the joint claim.}\\label{tab:controlled}\\begin{tabular}{@{}lcccc@{}}\\toprule Contrast & Overall error change (pp) & Gap change (pp) & Log-ratio change & Holm $p$ \\\\\\midrule " + " ".join(_rows) + "\\bottomrule\\end{tabular}\\end{table*}\n")
open(PD + "/results_macros.tex", "w").write("\n".join(mac) + "\n")
# ---- claims table (Holm-adjusted p, tick = rejected)
CL = ["remaining_penalty", "persistent_both", "decrease_signed_gap"]; rows = []
for f in FAC:
    cells = []
    for reg in REG:
        for c in CL:
            r = D[(D.regime == reg) & (D.factor == f) & (D.claim == c)].iloc[0]; cells.append("undef." if r.status == "undefined" else (f"\\textbf{{{r.p_holm:.3f}}}" if r.holm_reject else f"{r.p_holm:.3f}"))
    rows.append(f"{nm(f)} & " + " & ".join(cells) + " \\\\")
hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{v}}}" for v in REG.values())
open(PD + "/tab_claims.tex", "w").write("\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\caption{Holm-adjusted $p$-values of the 72 confirmatory claims. Bold indicates rejection at 0.05. R = remaining penalty at the newer endpoint, P = penalty at both endpoints, D = decrease of the signed raw gap.}\\label{tab:claims}\n\\begin{tabular}{@{}l" + "ccc" * 3 + "@{}}\\toprule Factor & " + hdr + " \\\\\n & " + " & ".join(["R & P & D"] * 3) + " \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
# ---- accuracy table
a = AC.join(meta.set_index("model")[["display", "regime"]]).reset_index(); a = a.sort_values(["regime", "display"])
body = "\n".join(f"{r.display} & {REG.get(r.regime, r.regime)} & {r.acc_full:.2f} & {r.acc_annotated:.2f} & {r.acc_omitted:.2f} \\\\" for r in a.itertuples())
open(PD + "/tab_models_acc.tex", "w").write("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\\caption{Top-1 accuracy (\\%) on the full set, annotated images and omitted images.}\\label{tab:acc}\n\\begin{tabular}{@{}llrrr@{}}\\toprule Checkpoint & Regime & Full & Annot. & Omitted \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")
# ---- fig 1: paired changes (forest), one panel per regime
fig, ax = plt.subplots(1, 3, figsize=(7.16, 3.5), sharey=True, sharex=True); col = {"gap": "#1b6ca8", "supgap": "#d98c00", "std": "#2a9d5c"}; lab = {"gap": "raw gap (vs all)", "supgap": "present minus absent, supported classes", "std": "within-class weighted, same support"}
for k, (reg, name) in enumerate(REG.items()):
    g = C[C.regime == reg].set_index("factor").loc[FAC]
    for j, (x, off) in enumerate((("gap", -.22), ("supgap", 0), ("std", .22))):
        y = np.arange(len(FAC)) + off; v = g["d_" + x].values
        ax[k].errorbar(v, y, xerr=[np.maximum(0, v - g["d_" + x + "_lo"].values), np.maximum(0, g["d_" + x + "_hi"].values - v)], fmt="o", ms=3, capsize=1.5, color=col[x], label=lab[x] if k == 0 else None, lw=1)
    ax[k].axvline(0, color="grey", lw=.7, ls="--"); ax[k].set_title(name, fontsize=8); ax[k].set_xlabel("new $-$ old (pp)", fontsize=8); ax[k].tick_params(labelsize=7)
ax[0].set_yticks(range(len(FAC))); ax[0].set_yticklabels([nm(f) for f in FAC]); ax[0].invert_yaxis(); fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(FD + "/fig_changes.pdf"); fig.savefig(FD + "/fig_changes.png", dpi=150); plt.close(fig)
# ---- fig 1b: headline = paired raw-gap change and paired log-ratio change, side by side (kept as fig_changes; full three-gap forest saved as fig_changes_all)
import shutil; shutil.copy(FD + "/fig_changes.pdf", FD + "/fig_changes_all.pdf"); shutil.copy(FD + "/fig_changes.png", FD + "/fig_changes_all.png")
fig, ax = plt.subplots(2, 3, figsize=(7.16, 4.6), sharey=True)
rej = {(r.regime, r.factor): bool(r.holm_reject) for r in D[D.claim == "decrease_signed_gap"].itertuples()}
for k, (reg, name) in enumerate(REG.items()):
    g = C[C.regime == reg].set_index("factor").loc[FAC]; y = np.arange(len(FAC))
    for row, (x, xl) in enumerate((("gap", "raw gap, new $-$ old (pp)"), ("logratio", "log error ratio, new $-$ old"))):
        v = g["d_" + x].values; lo = g["d_" + x + "_lo"].values; hi = g["d_" + x + "_hi"].values
        ax[row, k].errorbar(v, y, xerr=[np.maximum(0, v - lo), np.maximum(0, hi - v)], fmt="none", ecolor="#555", capsize=1.5, lw=1)
        for yi, vi, f in zip(y, v, FAC):
            solid = (x == "gap") and rej.get((reg, f), False)
            ax[row, k].plot(vi, yi, "o", ms=4.5, mfc="#1b6ca8" if solid else "white", mec="#1b6ca8", mew=1)
        ax[row, k].axvline(0, color="grey", lw=.7, ls="--"); ax[row, k].tick_params(labelsize=7); ax[row, k].set_xlabel(xl, fontsize=7.5)
        if row == 0: ax[row, k].set_title(name, fontsize=8)
for _row, _x in enumerate(("gap", "logratio")):
    _lims = [min(C["d_" + _x + "_lo"].min(), 0) - .05 * abs(C["d_" + _x + "_lo"].min()), max(C["d_" + _x + "_hi"].max(), 0) * 1.05]
    for _k in range(3): ax[_row, _k].set_xlim(_lims)
ax[0, 0].set_yticks(range(len(FAC))); ax[0, 0].set_yticklabels([nm(f) for f in FAC]); ax[0, 0].invert_yaxis(); ax[1, 0].set_yticks(range(len(FAC))); ax[1, 0].set_yticklabels([nm(f) for f in FAC])
fig.text(.5, .005, "Top row: filled markers are Holm-supported signed-gap decreases. Bottom row: all log-ratio changes are descriptive. Bars: pointwise 95% intervals.", ha="center", fontsize=6.5)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FD + "/fig_changes.pdf"); fig.savefig(FD + "/fig_changes.png", dpi=150); plt.close(fig)
# ---- fig 2: old vs new standardised penalty
en = {}
for reg, g in meta[meta.endpoint.isin(["old", "new"])].groupby("regime"): en[reg] = (g[g.endpoint == "old"].model.iloc[0], g[g.endpoint == "new"].model.iloc[0])
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.7)); 
for k, (reg, name) in enumerate(REG.items()):
    o, n = en[reg]; mo = M[M.model == o].set_index("factor").loc[FAC]; mn = M[M.model == n].set_index("factor").loc[FAC]
    ax[k].errorbar(mo["std"], mn["std"], xerr=[np.maximum(0, mo["std"] - mo.std_lo), np.maximum(0, mo.std_hi - mo["std"])], yerr=[np.maximum(0, mn["std"] - mn.std_lo), np.maximum(0, mn.std_hi - mn["std"])], fmt="o", ms=3, lw=.7, color="#444")
    fig.canvas.draw(); _placed = []
    for f in sorted(FAC, key=lambda q: mo.loc[q, "std"]):
        _px, _py = ax[k].transData.transform((mo.loc[f, "std"], mn.loc[f, "std"])); _w = 4.2 * len(nm(f)) * fig.dpi / 72 * .75
        for _dx, _dy in ((3, 3), (3, -8), (-_w / fig.dpi * 72 - 3, 3), (-_w / fig.dpi * 72 - 3, -8), (3, 11), (3, -15), (-_w / fig.dpi * 72 - 3, 11), (-_w / fig.dpi * 72 - 3, -15), (3, 19), (3, -23)):
            _x0 = _px + _dx * fig.dpi / 72; _y0 = _py + _dy * fig.dpi / 72
            if all(abs(_x0 - a0) > (_w + b0) / 2 + 2 or abs(_y0 - c0) > 9 * fig.dpi / 72 for a0, b0, c0 in _placed): break
        _placed.append((_x0 + _w / 2, _w, _y0)) if False else _placed.append((_x0 + _w / 2 - _w / 2, _w, _y0))
        ax[k].annotate(nm(f), (mo.loc[f, "std"], mn.loc[f, "std"]), fontsize=5.5, xytext=(_dx, _dy), textcoords="offset points")
    lim = [min(ax[k].get_xlim()[0], ax[k].get_ylim()[0]), max(ax[k].get_xlim()[1], ax[k].get_ylim()[1])]; ax[k].plot(lim, lim, color="grey", lw=.7, ls="--")
    t = K[K.regime == reg].iloc[0]; ax[k].set_title(f"{name} ($\\tau_b$={t.tau_b:.2f})", fontsize=8); ax[k].set_xlabel("older endpoint (pp)", fontsize=8); ax[k].tick_params(labelsize=7)
ax[0].set_ylabel("newer endpoint (pp)", fontsize=8); fig.tight_layout(); fig.savefig(FD + "/fig_rank.pdf"); fig.savefig(FD + "/fig_rank.png", dpi=150); plt.close(fig)
print("render ok", len(D), "claims;", int(D.holm_reject.sum()), "rejected")
