# CreditGuard

Github: https://github.com/skx56/CreditGuard

Live scorecard: https://creditguard.apps.grok.bot

Memorize the code path, not the README. If an interviewer opens the repo, the version below is the one that matches the files.

The README still calls this a fraud-and-default pipeline. The only label in the data is `next_month_default`. There is no fraud column.

## The 90-second answer

CreditGuard has two products that share one CSV and do not call each other.

The thing a visitor can open is a static page in `web/`. It loads `web/model.json`, builds an 8-number vector in `web/score.js`, and applies a logistic regression in the browser. Nothing is uploaded. The model was fit by `scripts/export_scorecard.py` on `data/train.csv`: log credit limit, age, a count of late months, and the latest repayment code. On a stratified 20% holdout the ROC-AUC is 0.77. At the F2 threshold of 12.5%, recall is 77% and precision is 31%, and that threshold flags about 47% of holdout accounts. The page shows the probability, not a yes or no.

The other product is the Python package in `src/`. `ModelTrainer` can fit logistic regression, a decision tree, a random forest, XGBoost, and LightGBM, each inside an imbalanced-learn pipeline that applies SMOTE by default. Search uses F1. The winner is chosen by F2 on the test split, and the threshold is then tuned on that same test split. `validate_project.py` does not run this. The notebook does not run this. No fitted `.joblib` is in the repo.

Say this before they ask: the green number on the website is not the XGBoost model. It is the small logistic scorecard. The heavier trainer is source code you have to run yourself.

## The trace to draw from memory

### A move on the live page

1. `web/index.html` loads `score.js`, then `app.js`.
2. `app.js` fetches `model.json` from the same origin.
3. It checks the five saved examples. If the browser probability drifts from the stored probability by more than 0.002, it throws and the page says the scorecard file did not load.
4. A control change calls `readForm`. Limit is a log slider from 10,000 to 1,000,000, snapped to the nearest thousand. Age is 21 to 79.
5. If the latest code is one or two months late, late months are forced to at least 1. If it is three or more months late, late months are forced to at least 2. That matches how this file is actually filled.
6. `CreditGuard.scoreAccount` builds `[log1p(limit), age, late, nobill, paid, late1, late2, late3]`. Revolving-and-current is the baseline, so all five status flags are 0.
7. Each value is standardized with the training mean and scale stored in `model.json`, multiplied by its coefficient, added to the intercept, and passed through a sigmoid.
8. The band is Quiet under 12%, Near the book under 22%, Elevated under 40%, otherwise High. The book rate drawn on the bar is 19.0%.
9. A second sentence looks up `cohorts[status|bucket]` and is shown only when that cell has at least 30 accounts. The bucket is 0, 1, 2, or 3+, not the exact count the user typed.

### The Python training path, only if someone runs it

1. `python src/model_training.py` adds `../src` to the path and calls `load_and_preprocess_data("../data/train.csv")`. The path is relative to the working directory. From the repo root those paths do not resolve.
2. `DataPreprocessor.preprocess_dataset` fills gaps, warns on bad repayment codes, and replaces `sex`, `education`, and `marriage` with dummy columns. The originals are dropped.
3. `engineer_features_for_dataset` adds the engineered columns, then keeps the 50 features with the largest absolute correlation with `next_month_default`.
4. `train_models_pipeline` does a stratified 80/20 split (`random_state=42`), fits every model in `define_models` with `RandomizedSearchCV` (`n_iter=20`, 5-fold, scoring `f1`), and keeps the pipeline with the highest test-set F2 at the default 0.5 cutoff.
5. `optimize_threshold` then scans 0.10 to 0.85 in steps of 0.05 on that same test set, maximizing F2.
6. `save_model` writes `../models/<name>.joblib`. That directory is not in the tree until this script creates it.

`validate_project.py` stops at step 3, on a 1,000-row sample, and it imports only `DataPreprocessor` and `FeatureEngineer`. Importing `ModelTrainer` would pull in XGBoost, LightGBM, and imbalanced-learn. The validator was changed so it does not.

## Scorecard logic

### What was fit — `scripts/export_scorecard.py`

`data/train.csv` has 25,247 rows and 27 columns. The target mean is 0.1904. The only missing values are 126 ages.

The split happens before imputation. The training-split median age is 34, and that value fills the gaps. Limit enters as `log1p(LIMIT_BAL)`. Late months are how many of `pay_0, pay_2, pay_3, pay_4, pay_5, pay_6` are at least 1. There is no `pay_1` column. The latest code is dummy-coded:

| Latest `pay_0` | Flag | Baseline |
| --- | --- | --- |
| 0 | none | revolving, current |
| −2 or lower | `st_nobill` | |
| −1 | `st_paid` | |
| 1 | `st_late1` | |
| 2 | `st_late2` | |
| 3 or more | `st_late3` | |

`StandardScaler` is fit on the training split only. `LogisticRegression` uses the library defaults: no class weight, no SMOTE. Holdout numbers stored in `web/model.json`:

| | |
| --- | --- |
| ROC-AUC | 0.769 |
| Brier | 0.122 |
| Best F2 | 0.594 at probability 0.125 |
| Precision at that cut | 0.312 |
| Recall at that cut | 0.766 |
| Share of holdout flagged | 0.467 |
| Train / test rows | 20,197 / 5,050 |

Adding clipped utilization and clipped payment-to-bill ratio moves holdout AUC by +0.001. That is why the page charts utilization and does not put it on a slider.

Largest standardized coefficients, in order: two months late (+0.51), late-month count (+0.40), log limit (−0.26), one month late (+0.20). “Three or more months late” is only +0.18 because those rows already have a high late-month count, so the two features share the signal. Do not read a single coefficient as the whole effect.

Sex, marriage, and education are not in the scorecard. Education is a chart only. The “Other” education bar is 427 leftover codes and is called out on the page as too mixed to treat as its own class.

### What the page adds on top of the probability

`web/app.js` turns contributions into at most three sentences. A status dummy is narrated only when it is on. A continuous feature is narrated only when the absolute contribution is at least 0.08. A limit of 140,000 is the median and usually stays quiet. Zero late months is below the training mean of about 0.79, so “fewer late months than a typical account” is the line you should expect on the default preset.

The four presets are fixed inputs, not samples from the CSV:

| Preset | Limit | Age | Code | Late months | Score |
| --- | --- | --- | --- | --- | --- |
| Current | 140,000 | 34 | revolving | 0 | 9.2% |
| Paid in full | 180,000 | 36 | paid | 0 | 13.0% |
| One slip | 80,000 | 29 | one month late | 1 | 21.6% |
| Falling behind | 50,000 | 32 | two months late | 4 | 71.5% |

The cohort line for Falling behind is the 3+ bucket, 1,178 accounts, 69.4% defaulted. It is not “exactly four late months.”

### Raw rates worth being able to say

Latest repayment code, all accounts:

| Code | Default rate |
| --- | --- |
| Revolving, current | 10.8% |
| No balance | 11.1% |
| Paid in full | 14.6% |
| One month late | 29.9% |
| Two months late | 65.1% |
| Three or more months late | 68.7% |

Paid-in-full defaults a bit more often than revolving. That is the file, not a sign the slider is backwards.

Utilization, observed, not in the model: 15.4% under 20% of the limit, 27.8% between 80% and 100%. Age is quietest at 31–40 (17.3%) and higher at 61–79 (24.9%). Graduate school is 16.2%, university is 20.9%.

## Python pipeline

### Preprocess — `src/data_preprocessing.py`

`load_and_preprocess_data` fits encodings on train and, if you pass a second path, applies the same maps to validation. Nothing in the repo calls it with `data/validate.csv`.

Categorical maps, from the code, not from a data dictionary file:

- `sex`: 0 female, 1 male
- `education`: 1 graduate school, 2 university, 3 high school, 4 others
- `marriage`: 1 married, 2 single, 3 others

Unknown codes become NaN in the category column and then disappear into the dropped original. They do not get their own dummy.

Repayment-status checks use `pay_0, pay_2, pay_3, pay_4, pay_5, pay_6` only. An older version of this function treated `pay_amt*` as status codes and reported tens of thousands of “invalid” values. Those amounts are also no longer cast to int. A ratio above 5 is still counted as an anomaly. The training file has 136 of those.

### Features — `src/feature_engineering.py`

`engineer_features` always runs six builders, in this order: utilization, payment behavior, delinquency, financial stability, temporal, interaction. On the preprocessed training frame that is 30 columns to 78, so 48 new columns. `select_features` then keeps 50 by absolute correlation. Correlation is Pearson through pandas. Dummy columns and the target are numeric, so this runs, but it is not a model-based importance.

Delinquency is `pay_* >= 1`. The scorecard uses that same rule for its late-month count. The rest of the engineered columns (utilization ratio capped at 5, payment gaps, streaks, a stability score) exist only on this path.

### Models — `src/model_training.py`

`define_models` builds five estimators. Logistic regression is the only one with scaling (`RobustScaler` inside the pipeline). The others are not scaled. Every pipeline gets SMOTE unless the caller changes `sampling_strategy`. The search spaces are the grids in that function. `RandomizedSearchCV` samples 20 of them. `n_jobs=-1`.

The comment above `scoring='f1'` says you could use F2. The code does not. F2 is computed afterwards, on the test predictions at probability 0.5, and that test F2 picks `best_model`. Threshold search then reuses the test set. A number you get from `train_models_pipeline` is not a clean holdout number.

`scale_pos_weight` is inside the XGBoost search grid, and SMOTE is also on. Those two imbalance treatments can stack. LightGBM is given `class_weight='balanced'` the same way.

### Evaluation — `src/evaluation.py`

`ModelEvaluator.calculate_comprehensive_metrics` reports accuracy, precision, recall, F1, F2, ROC-AUC, and the confusion counts. `create_business_impact_analysis` prices a missed default at 100 and a false alarm at 10 unless the caller overrides those. The dollars in an evaluation printout are that assumption, not a loss study.

SHAP and LIME are imported at module import. `create_shap_explanations` exists. `generate_evaluation_report` does not call it. Opening evaluation imports SHAP even when you only want a confusion matrix.

### What is not wired up

- `notebooks/creditcard_default_predictor.ipynb` is exploratory. It prints the class balance and recommends SMOTE and boosting. It does not call `ModelTrainer`.
- `data/validate.csv` has 5,016 rows, the same input columns, no target, and `Customer_ID` 1 through 5016.
- `final predictions.csv` has those same ids and a `next_month_default` column. About 51.4% of the values are 1. No script in the repo writes this file, so you cannot say which model produced it.
- `src/__init__.py` imports the trainer, the evaluator, SHAP, XGBoost, and LightGBM. `import src` fails if those packages are missing, even if you only wanted the preprocessor.

## Questions, and the answer that matches the code

Why is the live model logistic regression if the source lists XGBoost? The page has to score with arithmetic in the browser. A tree ensemble would mean shipping the trees or running a server. The logistic scorecard is the model that was actually fit and exported. The boosting code has not been run as part of this repo’s checked-in artifacts.

Why not SMOTE on the scorecard? SMOTE changes the training distribution. The page is showing a probability next to a 19% book rate. A balanced or oversampled fit would push those probabilities up and make “near the book” meaningless. The `src/` trainer does use SMOTE. Say both sentences.

Why is F2 the headline in `src/` but the search scores F1? Because that is what the two lines do. Search optimizes F1. Selection and `optimize_threshold` optimize F2, and they do it on the test split.

Why leave utilization off the scorecard when the chart shows it matters? Univariate, high utilization defaults more often. Conditional on the late-month count and the latest code, adding it changes holdout AUC by about a thousandth, and the coefficient is not a clean “higher is riskier” story. The chart is the raw rate. The slider would have been the partial effect. Those are different claims.

Why can “paid in full” score higher than “revolving”? In this file, `pay_0 == -1` defaults at 14.6% and `pay_0 == 0` defaults at 10.8%. The dummy for paid-in-full is positive against the revolving baseline. The slider is following the fit.

Why is there no `pay_1`? The file uses the usual credit-default naming: `pay_0`, then `pay_2` through `pay_6`. Code that loops `range(7)` invents a column the CSV does not have.

Is the website a credit decision? No. The copy on the page says so, and the implementation matches it: no account, no storage, no request except `GET model.json`.

What is unused if they ask about the README stack? A saved model, a results folder, SHAP on the request path, and the four-notebook sequence the older docs used to name. One notebook is in `notebooks/`. SHAP is an import in `evaluation.py`.

## What you would fix, in the order an interviewer respects

1. Stop choosing the model and the threshold on the same test split in `train_models_pipeline`. Hold out a third slice, or nest the threshold search inside the training fold.
2. Make the search metric the metric you claim. Either score the search with F2 or stop saying the search was for F2.
3. Point `save_model` at a path inside the repo and commit the evaluation next to the file, or delete the claim that a production model is already saved.
4. Record which script wrote `final predictions.csv`. Right now the ids join to `validate.csv` and the labels do not join to a training run you can rerun.
5. Call SHAP from the report, or stop importing it at the top of `evaluation.py` so a metrics-only environment can import the module.
6. Teach the scorecard and the five-model trainer as different tools. The page is the one a stranger can run.

If you can walk the nine-step browser trace, say that search scores F1 and selection scores F2 on the test set, and explain why utilization is a chart and not a slider, you are ahead of the README.

# CreditGuard — teach this project

One sentence. CreditGuard estimates whether a credit-card account defaults next month, and the public page does that with a logistic scorecard anyone can move.

> Read this first. The live site is the logistic scorecard. The XGBoost and LightGBM classes are in `src/model_training.py` and are not what the site runs. A probability on the site is computed in the browser from `web/model.json`.

Five sections

1. What the user actually experiences
2. How to draw it, and where the files sit
3. The scorecard: what was fit
4. The Python trainer: what it would do if you ran it
5. Why these choices, and where a claim breaks

## 1. What the user actually experiences

Two different products share `data/train.csv`.

| | Live page | Python package |
| --- | --- | --- |
| Who runs it | Anyone with the URL | Someone with the libraries installed |
| What they touch | Limit, age, latest code, late months | `src/*.py` or the notebook |
| What comes back | A probability, a band, a cohort rate, three reasons | Whatever the script prints, if they run it |
| Model | Logistic regression, eight inputs | Five model families, fifty correlated features, SMOTE |

The page is `web/index.html`. Shared numbers for the charts and the formula are `web/model.json`. There is no account and no `localStorage`. A refresh keeps nothing, because nothing was stored. Move a slider and the figure updates from the same JSON.

The Python side does not have a server. `validate_project.py` is the only command the README’s “getting started” block actually exercises, and it stops after feature engineering on 1,000 rows.

## 2. How to draw it, and where the files sit

Draw two boxes. They do not have an arrow between them.

Box 1 — Browser. `index.html` → `app.js` reads controls → `score.js` applies `model.json` → the dark panel.

Box 2 — A laptop with Python. `data/train.csv` → `data_preprocessing.py` → `feature_engineering.py` → `model_training.py` → a `.joblib` that is not in the repo until you create it. `evaluation.py` sits beside that last step and is not called by the trainer.

The sentence to say while pointing:

> The browser never trains. It multiplies eight standardized numbers by eight coefficients. The training script that produced those coefficients is `scripts/export_scorecard.py`. The bigger trainer in `src/` is a separate program.

### Files that carry logic

Backend, meaning the Python that defines models:

| File | Role on a real run |
| --- | --- |
| `scripts/export_scorecard.py` | Fits the logistic scorecard and writes `web/model.json` |
| `src/data_preprocessing.py` | Load, fill, dummy-encode |
| `src/feature_engineering.py` | Forty-eight extra columns, then top 50 by correlation |
| `src/model_training.py` | Five models, SMOTE, random search, F2 pick, threshold search, save |
| `src/evaluation.py` | Metrics, plots, optional SHAP helpers |
| `validate_project.py` | Structure, data, import the first two modules, engineer a sample |
| `notebooks/creditcard_default_predictor.ipynb` | Charts and a written recommendation to try SMOTE and boosting |

Frontend:

| File | Role |
| --- | --- |
| `web/index.html` | The form and the empty score panel |
| `web/app.js` | Controls, bands, cohort sentence, charts |
| `web/score.js` | The vector and the sigmoid |
| `web/model.json` | Coefficients, means, scales, rates, cohorts, the five checks |
| `web/styles.css` | Layout only |

> Install trap. `requirements.txt` pins old versions, including `numpy==1.24.3`, that do not build on Python 3.12. The scorecard script only needs current pandas, numpy, and scikit-learn. A failed `pip install -r requirements.txt` does not mean the website is broken. The website does not use that file.

## 3. The scorecard: what was fit

`export_scorecard.py` is the script worth teaching line by line.

1. Read `data/train.csv`.
2. Count late months from the six repayment-status columns.
3. Stratified split, `test_size=0.2`, `random_state=42`, before filling age.
4. Fill age with the training median.
5. Build the eight columns. Do not include utilization.
6. Scale on the training split. Fit logistic regression. Write probabilities on the test split.
7. Scan thresholds from 0.05 to 0.80 and keep the one with the highest F2.
8. Fit a second logistic model with utilization and payment-to-bill added, only to record the AUC change. Those coefficients are not exported.
9. Write aggregate rates and the coefficient vector. No customer row is copied.

The browser repeats steps 5 and the linear predictor. It does not repeat the split. The five `checks` in the JSON are how you know the two implementations match.

Preset “Falling behind” is the demo to click while teaching. 71.5% on the scorecard, and 69.4% of the 1,178 similar accounts in the file. If those two numbers ever diverge by a lot, the scorecard and the cohort lookup have come apart. Today they are close because lateness dominates both.

## 4. The Python trainer: what it would do if you ran it

`train_single_model` is the function worth teaching after the scorecard.

1. Build an imbalanced-learn pipeline: optional `RobustScaler`, then SMOTE, then the estimator.
2. `RandomizedSearchCV` with 5 stratified folds, 20 draws, scoring F1.
3. Predict the test set at the default 0.5 cutoff.
4. Record accuracy, precision, recall, F1, F2, ROC-AUC, and the search’s best CV F1 under the name `cv_score`.
5. After all five models, keep the one with the best test F2.
6. Sweep thresholds on that same test set for F2.
7. `joblib.dump` the pipeline to `../models`.

SMOTE is inside the pipeline, so the search fits the sampler on each training fold rather than on the whole frame before the split. That part is the right shape. The threshold sweep in step 6 is not, because the test labels choose the cutoff you would then quote.

`create_business_impact_analysis` is not on this path. If someone calls it later, a false negative costs 100 and a false positive costs 10 unless they pass something else. Do not quote those as the project’s measured loss.

## 5. Why these choices, and where a claim breaks

### Why this shape

The public question is “what is the chance of default next month, and which input moved it?” A logistic scorecard answers that with a coefficient. A five-model search answers a different question, “which family wins on F2?”, and it answers it only after a long fit that the site cannot host.

The data really is imbalanced, at about 19% positive, so F2 and a low threshold are a coherent choice if the goal is to catch defaults and tolerate false alarms. The scorecard’s 12.5% cut does that, and it flags nearly half the holdout. That is why the page refuses to print a yes or no.

### Checklist — where a claim breaks

- The README’s first description still says fraud and default. The column is `next_month_default` only.
- “The model” is ambiguous. The site’s model is the logistic scorecard. The trainer’s model is whichever of the five wins a test-set F2 comparison that has not been saved.
- Search metric and selection metric disagree: F1 inside `RandomizedSearchCV`, F2 outside it.
- The threshold for the Python trainer is chosen on the test set. The scorecard threshold is also chosen on its holdout. Both numbers are slightly optimistic. The scorecard at least publishes the split size and the seed.
- Utilization “predicts default” in the bar chart and is absent from the formula. Both statements are true. They are not the same statement.
- `final predictions.csv` joins to `data/validate.csv` by id and is not produced by any script you can rerun.
- `import src` imports SHAP, XGBoost, and LightGBM. `validate_project.py` avoids that by importing the modules from `src/` on `sys.path` directly.
- Business cost 100 and 10 are default arguments, not data.
- The notebook tells the reader to use SMOTE and boosting. Running the notebook does not do either.

## If you only have ten minutes

1. Open https://creditguard.apps.grok.bot and click Falling behind, then Current. Read the cohort sentence out loud.
2. Open `web/score.js` and show the eight-element vector and the sigmoid.
3. Open `src/model_training.py` at `scoring='f1'` and then at the line that keeps the best test F2.

Once they understand that the website and `ModelTrainer` are different models, the rest of the project is easy to read.
