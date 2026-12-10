# CreditGuard

CreditGuard predicts whether a credit-card account defaults next month. The useful public surface is the browser scorecard in `web/`. The Python package under `src/` is the longer modeling pipeline.

## Data

- 25,247 accounts in `data/train.csv`, 26 inputs plus the target `next_month_default`
- About 19.0% of accounts default
- One column with gaps: `age` is missing on 126 rows, filled with the training-split median (34) inside the scorecard fit
- Six months of bills, payments, and repayment codes. There is no `pay_1` column; the latest code is `pay_0`

Repayment codes dominate the raw rates. Revolving accounts that are current default at about 10.8%. Accounts two months late default at about 65.1%. Utilization moves the same direction on its own, from about 15.4% under 20% of the limit to about 27.8% between 80% and 100%. Age is quietest in the 30s (about 17.3%) and higher from 61 to 79 (about 24.9%). Graduate school (about 16.2%) sits a little under university (about 20.9%).

## Scorecard

`scripts/export_scorecard.py` fits a logistic regression on the log of the credit limit, age, the latest repayment code, and the count of late months. Revolving-and-current is the baseline code. The fit uses 80% of the rows. The other 20% is a stratified holdout.

Measured on that holdout, and written into `web/model.json`:

- ROC-AUC about 0.77
- Brier score about 0.122
- Best F2 about 0.59, at a threshold of 12.5%
- At that threshold, recall is about 77% and precision is about 31%, flagging roughly 47% of holdout accounts

Adding utilization and the payment-to-bill ratio changes holdout AUC by about +0.001, so the scorecard does not ask for them. The page still charts the raw utilization rates.

The page applies the exported coefficients in the browser. It also shows the default rate of the closest training cohort (latest code crossed with a late-month bucket) when that cohort has at least 30 accounts.

## Python pipeline

- `src/data_preprocessing.py` loads the file, fills gaps, and encodes sex, education, and marriage
- `src/feature_engineering.py` builds utilization, payment-gap, delinquency, and stability features
- `src/model_training.py` compares logistic regression, trees, random forests, XGBoost, and LightGBM, with optional resampling for the class imbalance
- `src/evaluation.py` reports classification metrics
- `notebooks/creditcard_default_predictor.ipynb` is the notebook walkthrough
- `validate_project.py` checks the tree, the data, the imports, and a short feature-engineering run

Those modules are the place for a heavier model. The public page stays on the logistic scorecard so a visitor can see which input moved the figure.

## What this is not

The scorecard is a study tool. It does not approve credit, store what a visitor types, or ship customer-level rows. A threshold that catches most defaults also flags a large share of accounts that stay current, which is why the page shows a probability.
