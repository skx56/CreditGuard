# CreditGuard

<p align="center">
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge" />
  <img alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge" />
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge" />
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge" />
  <img alt="Machine Learning" src="https://img.shields.io/badge/Machine%20Learning-102230?style=for-the-badge" />
  <img alt="Data Science" src="https://img.shields.io/badge/Data%20Science-1F77B4?style=for-the-badge" />
</p>

<p align="center">
  <strong>A credit-card fraud and default-risk modeling pipeline for imbalanced financial datasets.</strong>
</p>

CreditGuard provides an end-to-end machine learning workflow for identifying high-risk credit-card behavior. It includes preprocessing, feature engineering, model training, evaluation, project validation, and final prediction artifacts.

The scorecard is live at https://creditguard.apps.grok.bot.

## Core Capabilities

- Preprocesses and engineers features from financial tabular data.
- Trains machine learning models on imbalanced datasets.
- Evaluates model behavior with explainability-ready tooling.
- Produces final prediction files and validation scripts.

## Technical Architecture

The project separates source modules for preprocessing, feature engineering, model training, and evaluation. Notebook and CSV artifacts support experimentation and result review.

## Architecture Diagram

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 55, "rankSpacing": 70, "curve": "basis"}, "themeVariables": {"fontSize": "16px", "fontFamily": "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"}}}%%
flowchart TD
  Data["Credit Card Dataset"] --> Preprocess["Data Preprocessing"]
  Preprocess --> Features["Feature Engineering"]
  Features --> Balance["Imbalance Handling"]
  Balance --> Models["ML Models"]
  Models --> Evaluate["Evaluation and<br/>Explainability"]
  Evaluate --> Predictions["Final Predictions"]

  classDef inputs fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2.5px;
  classDef process fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2.5px;
  classDef data fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:2.5px;
  classDef agent fill:#F3E8FF,stroke:#9333EA,color:#581C87,stroke-width:2.5px;
  classDef output fill:#FFE4E6,stroke:#E11D48,color:#881337,stroke-width:2.5px;
  class Data inputs;
  class Preprocess,Features,Balance,Evaluate process;
  class Models data;
  class Predictions output;
  linkStyle default stroke:#64748B,stroke-width:2.5px;
```

## Technology Stack

- Pandas and NumPy for financial data handling.
- scikit-learn, XGBoost, and LightGBM for modeling.
- imbalanced-learn for class imbalance workflows.
- SHAP and LIME for interpretability support.
- Plotly, Matplotlib, and Seaborn for analysis visuals.

## Repository Structure

- `src/data_preprocessing.py` - Data cleaning and preparation.
- `src/feature_engineering.py` - Feature construction.
- `src/model_training.py` - Model training workflow.
- `src/evaluation.py` - Evaluation utilities.
- `notebooks/creditcard_default_predictor.ipynb` - Notebook analysis.
- `validate_project.py` - Project validation script.

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python validate_project.py
```

## Professional Context

This project demonstrates financial machine learning, class-imbalance handling, model evaluation, and explainability-aware pipeline design.
