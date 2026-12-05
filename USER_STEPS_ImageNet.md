# What only you can do to unblock P8 (about 5 minutes, free)
1. Open https://www.kaggle.com/competitions/imagenet-object-localization-challenge/rules and press "I Understand and Accept" (needs your Kaggle login, phone-verified for GPU + internet).
2. Kaggle -> New Notebook -> File -> Import Notebook -> upload `kaggle_p8_inference.ipynb` from this folder.
3. Right sidebar: Add Input -> Competitions -> imagenet-object-localization-challenge. Settings: Accelerator GPU T4/P100, Internet On.
4. Run All. It stops by itself if a check fails (label check, accuracy gates: ResNet-50 must give 76.13% +- 0.3, CLIP B/16 68.35% +- 0.6).
5. Download /kaggle/working/preds.zip, unzip into this folder as `preds/`, tell Claude. Claude then runs: .venv/bin/python analyze.py --preds preds --B 10000 --out results
Alternative without Kaggle: Hugging Face login + accept https://huggingface.co/datasets/ILSVRC/imagenet-1k (then type `! huggingface-cli login`).
