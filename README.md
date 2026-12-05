# ImageNet-X error ratios and gaps: predictions, code and derived results

Companion deposit for the manuscript on the sensitivity of ImageNet-X error ratios and gaps to labels and evaluation view.

## Contents
- `preds*/`: per-image predictions (file name, ImageNet label, top-1, top-5) of every checkpoint, with recipes and hashes.
- `results*/`: derived tables for the main analysis and each sensitivity analysis.
- `protocol/`: dated protocol files and amendments (v0.2-v0.6).
- `*.py`, `kaggle_p8_*.ipynb`: inference and analysis code.

## Not included
The ImageNet-X annotation files (`data/imagenet_x_val_*_factor.jsonl`) are third-party data under their own licence; obtain them from the ImageNet-X authors and place them in `data/`. ImageNet validation images are obtained from their original source under its terms.

## Licences
Code: MIT. Predictions and derived tables: CC BY 4.0.

---

# P8: Do better ImageNet classifiers still struggle on the same kinds of photographs?
Private. Lead: Claude, critic: Codex (read-only). Nothing submitted.

| Folder / file | What |
|---|---|
| `protocol/` | frozen designs v0.1 to v0.4 (git tags protocol-v0.2 .. v0.4c); the v0.4 amendment is the binding one |
| `data/` | ImageNet-X annotations (CC BY-NC 4.0) |
| `stats.py`, `analyze.py` | estimators, bootstrap, Holm; `python analyze.py --sim --B 4000` self-test |
| `predict.py`, `models.csv`, `make_kaggle_nb.py`, `kaggle_p8_inference.ipynb`, `USER_STEPS_ImageNet.md` | GPU inference on Kaggle (user runs it) |
| `render_tables.py`, `render_results.py`, `make_figures.py` | all tables, figures, numbers (nothing typed by hand) |
| `gate_check.py`, `calibrate.py`, `e2e_test.py` | pre-data gate, calibration, synthetic end-to-end test |
| `supplement/` | calibration and gate outputs, logs |
| `preds/` | predictions from Kaggle, 13 model CSVs + labels.csv (checked 2026-12-03) |
| `results/`, `results_real/`, `results_orig_eligible/`, `results_multi/` | outputs of `analyze.py --preds preds --B 10000 --out results` (+ `--real`, `--multi`); `results_seed11/`, `results_seed23/` are seed-stability checks only (amendment v0.4e) |
| `refs/` | reference verification scripts and verified ids |
| `paper/` | IEEEtran manuscript (`main.tex`), tables, `refs.bib` |
| `figures_sim/`, `results_sim/` | synthetic test outputs only, never results |

## Reproduce the paper from the supplied predictions
Environment used locally: Python 3.13.5, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, matplotlib 3.11.2 (analysis and figures); tectonic for LaTeX. The ReaL labels come from the timm release used on Kaggle (timm 1.0.30 there; 1.0.31 locally). Run from this folder, each B = 10,000:

1. Primary: `python analyze.py --preds preds --B 10000 --out results`
2. Sensitivities (the --out value is a prefix; the code appends the suffix): `python analyze.py --preds preds --real --B 10000 --out results` (writes results_orig_eligible/ and results_real/), `--multi --out results` (results_multi/), `python analyze.py --preds preds_matched --matched --B 10000 --out results` (results_matched/; needs the six matched prediction files).
3. Post hoc (amendments v0.4e-v0.4g): `--seed 11 --out results_seed11`, `--seed 23 --out results_seed23`, `--clusterboot --out results_cluster`, `--altpairs --out results_altpairs`, then `python make_supplement_tables.py` (multiplicity and architecture-year tables). Alternative seeds and cluster bootstrap refuse to write to `results/`.
4. Tables, figures, numbers: `python render_results.py results` (writes paper/results_macros.tex, tables, figures).
5. Manuscript: `cd paper && tectonic main.tex`; `python check_paper.py` checks references, macros and hand-typed numbers.

## Regenerate the predictions from ImageNet
Predictions come from `predict.py` (see `kaggle_p8_inference.ipynb` and `USER_STEPS_ImageNet.md`); labels come from an independent ground-truth source, not ImageNet-X. The matched-view recipe is `predict_matched.py` (`kaggle_p8_matched.ipynb`, amendment v0.4d). Source images are not redistributed.

## Amendments v0.5 and v0.6 (controlled contrasts; resolution x field-of-view split)
Tags protocol-v0.5 and protocol-v0.6 were set before the corresponding predictions existed. Predictions: `kaggle_p8_controlled.ipynb`, `kaggle_p8_viewsplit.ipynb` (`predict.py`, `predict_matched.py`, `predict_view.py`). Analysis: `python analyze.py --preds preds --controlled --ctrl preds_controlled --ctrlmatched preds_controlled_matched --B 10000 --out results_controlled` and `python analyze.py --preds preds --viewsplit --matcheddir preds_matched --vsdir preds_viewsplit --B 10000 --out results_viewsplit`. Pair definitions: `controlled_pairs.json`; prediction hashes: `controlled_manifest.json`.
