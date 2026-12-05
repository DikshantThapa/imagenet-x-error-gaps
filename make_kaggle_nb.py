import json
code_predict = open('predict.py').read()
md = lambda t: {"cell_type":"markdown","metadata":{},"source":t.splitlines(True)}
code = lambda t: {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":t.splitlines(True)}
cells = [
md("# P8 inference on Kaggle GPU (protocol v0.2)\nBefore Run All: (1) accept the rules of competition `imagenet-object-localization-challenge` once on your Kaggle account; (2) sidebar Add Input -> Competition -> that competition; (3) Settings: Accelerator GPU T4/P100, Internet ON. The notebook STOPS at the first failed check. Download `/kaggle/working/preds.zip` at the end."),
code("import subprocess, sys\nr = subprocess.run([sys.executable,'-m','pip','install','-q','timm>=1.0','open_clip_torch','transformers','sentencepiece','certifi'],capture_output=True,text=True); print(r.stdout[-500:], r.stderr[-500:]); r.check_returncode()\nimport timm, open_clip, torch, torchvision; print(timm.__version__, open_clip.__version__, torch.__version__, torchvision.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"),
code("%%writefile predict.py\n" + code_predict),
code('''import pandas as pd, os, glob, re, timm
hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/LOC_val_solution.csv", recursive=True)]
assert len(hits) == 1, f"LOC_val_solution.csv not found exactly once under /kaggle/input: {hits}. Add the competition via Add Input -> Competitions and accept its rules."
root = hits[0]; print("root:", root)
syn = [l.split()[0] for l in open(f"{root}/LOC_synset_mapping.txt")]
canon = timm.data.ImageNetInfo().label_names() if False else None
tsyn = list(syn)   # LOC_synset_mapping.txt is in canonical sorted-wnid order (asserted below); no timm data file needed
assert len(tsyn) == 1000 and tsyn == sorted(tsyn) and set(syn) == set(tsyn), "synset set/order mismatch"
assert tsyn[134] == "n02012849" and tsyn[517] == "n03126707", "canonical anchors wrong"
idx = {w: i for i, w in enumerate(tsyn)}                                    # canonical class index (timm sorted-wnid order)
sol = pd.read_csv(f"{root}/LOC_val_solution.csv")
def one_wnid(ps):
    t = ps.split(); assert len(t) % 5 == 0 and len(t) > 0, ps
    ws = {t[i] for i in range(0, len(t), 5)}; assert len(ws) == 1 and next(iter(ws)) in idx, ps
    return next(iter(ws))
sol["wnid"] = sol.PredictionString.map(one_wnid); sol["label"] = sol.wnid.map(idx); sol["file_name"] = sol.ImageId + ".JPEG"
exp = [f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(1, 50001)]
assert sorted(sol.file_name) == exp and sol.file_name.is_unique and (sol.label.value_counts() == 50).all() and sol.label.nunique() == 1000
IMG = f"{root}/ILSVRC/Data/CLS-LOC/val"; assert sorted(os.listdir(IMG)) == exp
sol = sol.set_index("file_name").loc[exp].reset_index()
sol[["file_name","label"]].to_csv("labels.csv", index=False); print("ground truth ok:", len(sol))'''),
code('''import csv, json, hashlib, shutil
# ImageNet-X class agreement is checked later on the laptop (annotations are not on Kaggle).
GATE = {"resnet50.tv_in1k": (76.13, 0.30), "clip_b16_openai": (68.35, 0.60)}   # published top-1 %, tolerance pp: accuracy sanity gate before the full roster
def run(m, limit=0):
    cmd = [sys.executable, "predict.py", "--images", IMG, "--labels", "labels.csv", "--model", m, "--device", "cuda", "--bs", "128", "--out", "preds"] + (["--limit", str(limit)] if limit else [])
    r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout[-400:]); 
    if r.returncode: print(r.stderr[-3000:]); r.check_returncode()
    return r.stdout
def acc(m):
    rows = list(csv.DictReader(open(f"preds/{m}.csv"))); assert len(rows) == 50000 and len({x["file_name"] for x in rows}) == 50000
    return 100 * sum(int(x["label"]) == int(x["pred"]) for x in rows) / len(rows)
for m, (ref, tol) in GATE.items():
    if not os.path.exists(f"preds/{m}.csv"): run(m)
    a = acc(m); print("GATE", m, round(a, 2), "published", ref); assert abs(a - ref) <= tol, f"{m}: {a:.2f} vs published {ref} -> pipeline bug, STOP"'''),
code('''MODELS = ["alexnet.tv_in1k","vgg16.tv_in1k","densenet121.tv_in1k","efficientnet_b0.ra_in1k","vit_base_patch16_224.augreg_in21k_ft_in1k","deit_base_patch16_224.fb_in1k",
          "swin_base_patch4_window7_224.ms_in1k","convnext_base.fb_in1k","eva02_base_patch14_448.mim_in22k_ft_in22k_in1k","clip_l14_openai","siglip2_b16_webli"]
for m in MODELS:
    if os.path.exists(f"preds/{m}.csv"):
        try: acc(m); continue
        except Exception: os.remove(f"preds/{m}.csv")
    run(m); print(m, "top1 %.2f" % acc(m))'''),
code('''need = list(GATE) + MODELS
for m in need: assert os.path.exists(f"preds/{m}.csv") and os.path.exists(f"preds/{m}.recipe.json"), m
shutil.copy("labels.csv", "preds/labels.csv"); shutil.copy("predict.py", "preds/predict_used.py")
if os.path.exists("/kaggle/working/preds.zip"): os.remove("/kaggle/working/preds.zip")
subprocess.run(["zip", "-qr", "/kaggle/working/preds.zip", "preds"], check=True); print(os.path.getsize("/kaggle/working/preds.zip"))'''),
]
json.dump({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},"nbformat":4,"nbformat_minor":5}, open('kaggle_p8_inference.ipynb','w'), indent=1)
print("ok", len(cells))
