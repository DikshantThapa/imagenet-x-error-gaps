"""P8 matched-preprocessing sensitivity (protocol v0.4 note 2026-12-04; planned secondary analysis). Same models and weights as predict.py, but ONE common view for every endpoint:
Resize(shorter side 256, each model's native interpolation, antialias) -> CenterCrop 224 -> each model's native mean/std. EVA-02-B (native 448 squash) runs at 224 with timm position-embedding resampling.
Output: preds_matched/<model>.csv in the same format as predict.py. usage: python predict_matched.py --images DIR --labels labels.csv --model NAME [--limit N]"""
import os as _os, certifi as _c; _os.environ.setdefault('SSL_CERT_FILE', _c.where())
import argparse, csv, os, time, json
import numpy as np, torch
from PIL import Image
from torchvision import transforms as T
import predict as P
INTERP = {"bilinear": T.InterpolationMode.BILINEAR, "bicubic": T.InterpolationMode.BICUBIC}
def view(interp, mean, std): return T.Compose([T.Resize(256, interpolation=INTERP[interp], antialias=True), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
def load(name, dev):
    if name in P.ZS:
        m, _, W = P.load_zs(name, dev); pc = m.visual.preprocess_cfg; interp = str(pc.get("interpolation", "bicubic")).replace("InterpolationMode.", "").lower()
        return m, view(interp if interp in INTERP else "bicubic", pc["mean"], pc["std"]), (lambda x: (lambda f: (f / f.norm(dim=-1, keepdim=True)) @ W)(m.encode_image(x))), {"native": str(pc)}
    if name == "alexnet.tv_in1k":
        m, tf, cfg = P.load_timm(name, dev); return m, view("bilinear", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), m, cfg
    import timm
    kw = {"img_size": 224} if "eva02" in name else {}
    m = timm.create_model(name, pretrained=True, **kw).eval().to(dev); cfg = timm.data.resolve_data_config({}, model=m)
    return m, view(cfg["interpolation"], cfg["mean"], cfg["std"]), m, cfg
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images"); ap.add_argument("--labels"); ap.add_argument("--model"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--out", default="preds_matched"); a = ap.parse_args()
    rows = list(csv.DictReader(open(a.labels))); rows = rows[:a.limit] if a.limit else rows; assert len({r["file_name"] for r in rows}) == len(rows)
    m, tf, fwd, cfg = load(a.model, a.device); os.makedirs(a.out, exist_ok=True); out = []; t0 = time.time()
    for i in range(0, len(rows), a.bs):
        b = rows[i:i + a.bs]; x = torch.stack([tf(Image.open(os.path.join(a.images, r["file_name"])).convert("RGB")) for r in b]).to(a.device); assert x.shape[1:] == (3, 224, 224), x.shape
        try:
            with torch.inference_mode(): lg = fwd(x).float()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            with torch.inference_mode(): lg = torch.cat([fwd(x[j:j + 8]).float() for j in range(0, len(x), 8)])
        assert lg.shape == (len(b), 1000) and torch.isfinite(lg).all(), lg.shape
        t5 = lg.topk(5, dim=1).indices.cpu().numpy(); assert all(len(set(r)) == 5 and r.min() >= 0 and r.max() < 1000 for r in t5)
        out += [(r["file_name"], int(r["label"]), int(t[0]), " ".join(map(str, t))) for r, t in zip(b, t5)]
    tag = a.model + (f".limit{a.limit}" if a.limit else "")
    json.dump({"model": a.model, "n": len(out), "view": str(tf), "cfg": {k: str(v) for k, v in cfg.items()}, "torch": torch.__version__}, open(os.path.join(a.out, tag + ".recipe.json"), "w"), indent=1)
    dst = os.path.join(a.out, tag + ".csv"); tmp = dst + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file_name", "label", "pred", "top5"]); w.writerows(out)
    os.replace(tmp, dst); print(f"{a.model}: n={len(out)} top1={np.mean([o[1] == o[2] for o in out]):.4f} {time.time()-t0:.0f}s")
if __name__ == "__main__": main()
