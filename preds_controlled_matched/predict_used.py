"""Inference-only predictions for P8 (protocol v0.2). One CSV per model: file_name,label,pred,top5(space-sep).
usage: python predict.py --images DIR --labels labels.csv --model resnet50.tv_in1k [--limit N] [--device mps|cuda|cpu]
labels.csv: file_name,label  (label 0..999 = sorted-wnid order, from an INDEPENDENT source of ground truth, not from ImageNet-X)
Recipes: timm models use their documented pretrained_cfg (resize=size/crop_pct, interpolation, crop, mean/std); CLIP/SigLIP via open_clip native preprocess."""
import os as _os, certifi as _c; _os.environ.setdefault('SSL_CERT_FILE', _c.where())
import argparse, csv, os, sys, time, json, hashlib
import numpy as np, torch
from PIL import Image
ZS = {"clip_b16_openai": ("ViT-B-16", "openai"), "clip_l14_openai": ("ViT-L-14", "openai"), "siglip2_b16_webli": ("ViT-B-16-SigLIP2", "webli")}
def load_timm(name, dev):
    if name == "alexnet.tv_in1k":      # torchvision weights (timm has no AlexNet); documented recipe: resize 256, center crop 224, bilinear
        import torchvision
        from torchvision import transforms as T
        w = torchvision.models.AlexNet_Weights.IMAGENET1K_V1; m = torchvision.models.alexnet(weights=w).eval().to(dev)
        return m, w.transforms(), {"recipe": "torchvision AlexNet_Weights.IMAGENET1K_V1.transforms()"}
    import timm
    m = timm.create_model(name, pretrained=True).eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=m, use_test_size=True); tf = timm.data.create_transform(**cfg)
    return m, tf, cfg
def load_zs(key, dev):
    import open_clip
    from open_clip import zero_shot_metadata as zm
    arch, tag = ZS[key]; m, _, tf = open_clip.create_model_and_transforms(arch, pretrained=tag, force_quick_gelu=(tag == 'openai')); m = m.eval().to(dev)
    tok = open_clip.get_tokenizer(arch)
    fp = hashlib.sha256(json.dumps([arch, tag, zm.IMAGENET_CLASSNAMES, [f("X") for f in zm.OPENAI_IMAGENET_TEMPLATES]]).encode()).hexdigest()[:12]
    cache = f"zs_text_{key}_{fp}.pt"
    with torch.no_grad():
        W = []
        for c in zm.IMAGENET_CLASSNAMES:
            t = tok([f(c) for f in zm.OPENAI_IMAGENET_TEMPLATES]).to(dev)
            e = m.encode_text(t); e = e / e.norm(dim=-1, keepdim=True); e = e.mean(0); W.append(e / e.norm())
        W = torch.stack(W).T      # (D,1000), class order = zm.IMAGENET_CLASSNAMES (sorted wnid)
    assert W.shape == (W.shape[0], 1000) and torch.isfinite(W).all() and torch.allclose(W.norm(dim=0), torch.ones(1000, device=W.device), atol=1e-3), "text bank invalid"
    ids = tok(["a photo of a crane"]).tolist(); print("tokenizer ids:", ids[0][:12], "ctx", len(ids[0]))
    return m, tf, W
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images"); ap.add_argument("--labels"); ap.add_argument("--model"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--out", default="preds")
    a = ap.parse_args(); dev = a.device; assert a.bs > 0
    rows = list(csv.DictReader(open(a.labels))); rows = rows[:a.limit] if a.limit else rows
    assert len({r["file_name"] for r in rows}) == len(rows), "duplicate file names"
    if a.model in ZS: m, tf, W = load_zs(a.model, dev); fwd = lambda x: (lambda f: (f / f.norm(dim=-1, keepdim=True)) @ W)(m.encode_image(x))
    else:
        m, tf, cfg = load_timm(a.model, dev); fwd = m
    os.makedirs(a.out, exist_ok=True); out = []; t0 = time.time()
    for i in range(0, len(rows), a.bs):
        b = rows[i:i + a.bs]
        x = torch.stack([tf(Image.open(os.path.join(a.images, r["file_name"])).convert("RGB")) for r in b]).to(dev)
        try:
            with torch.inference_mode(): lg = fwd(x).float()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            with torch.inference_mode(): lg = torch.cat([fwd(x[j:j + 8]).float() for j in range(0, len(x), 8)])
        assert lg.shape == (len(b), 1000) and torch.isfinite(lg).all(), lg.shape
        t5 = lg.topk(5, dim=1).indices.cpu().numpy(); assert all(len(set(r)) == 5 and r.min() >= 0 and r.max() < 1000 for r in t5)
        out += [(r["file_name"], int(r["label"]), int(t[0]), " ".join(map(str, t))) for r, t in zip(b, t5)]
    tag = a.model + (f".limit{a.limit}" if a.limit else "")
    json.dump({"model": a.model, "n": len(out), "recipe": str(tf) if a.model not in ZS else "open_clip native preprocess: " + str(tf), "cfg": {k: str(v) for k, v in (cfg.items() if a.model not in ZS else [])}, "device": dev, "torch": torch.__version__}, open(os.path.join(a.out, tag + ".recipe.json"), "w"), indent=1)
    dst = os.path.join(a.out, tag + ".csv"); tmp = dst + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file_name", "label", "pred", "top5"]); w.writerows(out)
    chk = list(csv.DictReader(open(tmp))); assert len(chk) == len(rows) and all(int(c["pred"]) == int(c["top5"].split()[0]) for c in chk)
    os.replace(tmp, dst)
    acc = np.mean([o[1] == o[2] for o in out]); print(f"{a.model}: n={len(out)} top1={acc:.4f} {time.time()-t0:.0f}s")
if __name__ == "__main__": main()
