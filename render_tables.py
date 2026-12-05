"""Script-produced LaTeX tables. Table 2 (factor support) needs only the annotation files. Other tables read results/*.csv when they exist."""
import numpy as np, pandas as pd, os, stats as S, analyze as an
F = an.FACTORS
def table_support():
    T = an.load_ann("top"); M = an.load_ann("multi"); cls = T["class"].values.astype(int); rows = []
    for f in sorted(F, key=lambda x: -int(T[x].sum())):
        fl = T[f].values.astype(bool); sup = S.class_support(cls, fl, 3, 1000); n = fl.sum()
        hw = {p: 1.96 * np.sqrt((1 - p) / p * (1 / n - 1 / len(T))) for p in (0.10, 0.30)}      # ratio half-width under parity (delta method, see PROTOCOL notes)
        rows.append(dict(factor=f.replace("_", " "), top_n=int(n), multi_n=int(M[f].sum()), top_classes=int(len(np.unique(cls[fl]))), sup_classes=int(sup["ok"].sum()), excl_pct=100 * sup["excluded_frac"], hw10=hw[0.10], hw30=hw[0.30], primary="primary" if f in an.PRIMARY else "descriptive"))
    d = pd.DataFrame(rows); d.to_csv("supplement/results_tables_support.csv", index=False)
    body = "\n".join(f"{r.factor} & {r.top_n:,} & {r.multi_n:,} & {r.top_classes} & {r.sup_classes} & {r.excl_pct:.0f} & {r.hw10:.2f} & {r.hw30:.2f} & {r.primary} \\\\" for r in d.itertuples())
    open("paper/tab_support.tex", "w").write("\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\caption{Annotation support per factor (ImageNet-X validation annotations). Top = leading-factor labels, multi = all recorded factors. Supported classes have at least three factor-present and three factor-absent images. $\\pm$ columns: approximate 95\\% half-width of the error ratio under parity at 10\\% and 30\\% overall error.}\\label{tab:support}\n\\begin{tabular}{@{}lrrrrrrrl@{}}\\toprule Factor & Top $n$ & Multi $n$ & Classes & Supp. classes & Excl.\\ \\% & $\\pm$ (10\\%) & $\\pm$ (30\\%) & Role \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    return d
if __name__ == "__main__":
    print(table_support().round(3).to_string())
