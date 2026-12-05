"""v0.4c equivalence gate (annotation only): per primary factor, number of seed-5 bootstrap replicates (of B=10,000) in which at least one supported class loses an arm."""
import numpy as np, pandas as pd, stats as S, analyze as an
A = an.load_ann("top"); cls = A["class"].values.astype(int); n = len(A); B = 10000; rows = []
sups = {f: S.class_support(cls, A[f].values.astype(bool), 3, 1000) for f in an.PRIMARY}; FL = {f: A[f].values.astype(bool) for f in an.PRIMARY}
cnt = {f: 0 for f in an.PRIMARY}
for b, h in enumerate(S.replicate_weights(n, B, 5)):
    if b == 0: continue
    for f in an.PRIMARY:
        sp = np.bincount(cls, h * FL[f], 1000); sa = np.bincount(cls, h * ~FL[f], 1000); ok = sups[f]["ok"]
        cnt[f] += bool(((sp[ok] == 0) | (sa[ok] == 0)).any())
df = pd.DataFrame({"factor": list(cnt), "replicates_losing_an_arm": list(cnt.values()), "of": B, "gate_pass(<500)": [v < 500 for v in cnt.values()]}); df.to_csv("supplement/gate_check.csv", index=False); print(df.to_string())
