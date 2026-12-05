# P8 protocol v0.1 (DRAFT, 2026-12-03): How hard is vision, still?
Lead: Claude. Critic/teammate: Codex (read-only bridge). Status: nothing run. Freeze (git tag + hash) before any evaluation.
First author: Dikshant Bikram Thapa. Rule: no number goes in the paper unless a script produced it and the checker passed.

## 1. Question (narrow, falsifiable)
As ImageNet-1k classifiers improved from 2012 to 2025, which of the classical difficulties (viewpoint/pose, occlusion, partial view, background, lighting, scale, colour, texture, pattern, shape, style, subcategory, multiple objects) cost less in ABSOLUTE terms but still cost more than average in RELATIVE terms?
Scope: image classification only (cannot speak for detection, 3D, ill-posedness in general).

## 2. Data (all free)
- ImageNet-1k validation images (50k) [BLOCKER: access needs the user's HF/Kaggle login + acceptance of ImageNet terms].
- ImageNet-X annotations (Idrissi et al. 2022, arXiv 2211.01866; CC BY-NC 4.0): 48,868 val images with 16 binary factors (multi + top variants). Downloaded to data/ (from pip package imagenet-x 0.0.7).
- ObjectNet (viewpoint, rotation, background) as external check of model ordering (not for occlusion claims). Access: objectnet.dev (check licence).
- Optional: ImageNet-A/R/Sketch/C later.

## 3. Models (inference only, predeclared roster; checkpoint ids verified in timm 1.0.31 / open_clip 4.2.2)
Regime A, ImageNet-1k supervised heads (year = original release): AlexNet 2012*, VGG16 2014 (vgg16.tv_in1k), ResNet50 2015 (resnet50.tv_in1k), DenseNet121 2016, EfficientNet-B0 2019, ViT-B/16 2021 (vit_base_patch16_224.augreg_in21k_ft_in1k), DeiT-B 2021, Swin-B 2021, ConvNeXt-B 2022, EVA02-B 2023 (eva02_base_patch14_448.mim_in22k_ft_in22k_in1k).
Regime B, zero-shot image-text (no ImageNet training): CLIP ViT-B/16 openai 2021, CLIP ViT-L/14 openai 2021, SigLIP ViT-B/16 (vit_base_patch16_siglip_224.v2_webli), prompt templates fixed to the standard 80 OpenAI templates.
Regime C (optional): DINOv2-B frozen features + official linear head only if the official head can be loaded; otherwise excluded (a probe fitted by us would change the design).
*AlexNet: torchvision, not in timm list; verify weights.
Regimes are never pooled in one trend line. Year is descriptive: size, data, supervision change together (no causal claim).

## 4. Metrics (predeclared)
Per model and factor f: error on images with f, error on all annotated images. Reproduce ImageNet-X error ratio = (1 - acc_f)/(1 - acc_avg) and add ABSOLUTE gap = err_f - err_avg in percentage points. Paired image-bootstrap 95% CIs (10,000 resamples, images resampled once for all models). Report n per factor (small factors flagged). Use "top-factor" annotations as primary, "multi-factor" as sensitivity. Sensitivity: filter_prototypes on/off, ImageNet-ReaL relabel not used (unavailable offline) unless obtained.
Decision rules (set now): per regime, a factor is "persistent" if its relative ratio CI excludes 1 in the newest model; "narrowing" if absolute gap fell significantly (paired CI on difference between oldest and newest model excludes 0) while the ratio CI still excludes 1; "no detectable penalty" only if the ratio CI lies within [0.9, 1.1] AND n is large enough that the CI half-width <= 0.1. Never the word "solved".

## 5. Headline figure
One panel row per factor: absolute gap and relative ratio vs release year, lines within regime. Shows both results equally.

## 6. Falsifiers / go-no-go
- Pilot gate: reproduce published ImageNet-X error ratios for ResNet50 and ViT within 0.05 (their Table/plots). If not, stop and find the bug.
- If all factor ratios stay within CI of 1 for all models, there is no story: drop.
- If ordering by year is explained by annotated-subset shift (accuracy on annotated subset differs from the full val), report it and stop the trend claim.

## 7. Risks
Annotation noise (human labels, one annotator per image), small cells, confounded model size/data, prior-art overlap (ImageNet-X, 2311.09215, ObjectNet, "Are we done with ImageNet?"), licence NC for annotations (paper is academic, fine).

## 8. Pre-submission gates (global rules)
Checker script (numbering/citations), recompute every number from scripts, verify every reference, critic on target-journal rules, AI-use disclosure, humanised prose, 3 independent critic rounds, no upload/submit without the user's go.

## 9. Title (decide after results; headline must match the finding)
Candidates: "Is Vision Still Hard? A Decade of Progress on the Classical Challenges of Recognition"; "Vision Is Hard, Still: What Twelve Years of ImageNet Progress Left Behind"; "Better Is Not Solved: Tracking Classical Recognition Challenges from AlexNet to SigLIP 2". Not "...all you need" (too cute, and it implies a causal claim we cannot make).
