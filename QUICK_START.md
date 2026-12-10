# Quick start

## Open the scorecard

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Then open `http://127.0.0.1:8000`. Presets on the page jump to a current account, a paid-in-full account, one late month, and a repeatedly late account.

## Rebuild the numbers

```bash
pip install pandas numpy scikit-learn
python3 scripts/export_scorecard.py
```

The script refits the logistic scorecard on `data/train.csv` and rewrites `web/model.json`. Customer rows are not copied into that file.

## Check the Python project

```bash
pip install -r requirements.txt
python3 validate_project.py
```

`validate_project.py` confirms the data file, imports the preprocessing and feature modules, and engineers features on a 1,000-row sample.

## Read the notebook

`notebooks/creditcard_default_predictor.ipynb` is the analysis notebook. The modeling code it sits on is in `src/`.
