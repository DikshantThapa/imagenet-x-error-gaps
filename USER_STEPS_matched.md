# Matched-view GPU run (about 1 to 1.5 GPU hours, free Kaggle GPU)
Same account and competition access as before (rules already accepted).
1. Kaggle -> New Notebook -> File -> Import Notebook -> upload `kaggle_p8_matched.ipynb` from this folder.
2. Add Input -> Competitions -> imagenet-object-localization-challenge. Settings: GPU T4/P100, Internet On.
3. Run All. It stops by itself if the AlexNet gate fails (must reproduce 56.56%).
4. Download /kaggle/working/preds_matched.zip and put it in ~/Downloads, then tell Claude. Claude extracts it into a fresh folder, validates it, and runs `.venv/bin/python analyze.py --preds preds_matched --matched --B 10000 --out results`.
