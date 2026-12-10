#!/usr/bin/env python3
"""Fit the public CreditGuard scorecard and write web/model.json.

The page scores in the browser from this file. It stores coefficients,
holdout metrics, and aggregate rates only — never customer rows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train.csv"
OUT = ROOT / "web" / "model.json"

FEATURES = [
    "log_limit",
    "age",
    "late_months",
    "st_nobill",
    "st_paid",
    "st_late1",
    "st_late2",
    "st_late3",
]
FEATURE_LABELS = {
    "log_limit": "Credit limit",
    "age": "Age",
    "late_months": "Late-month count",
    "st_nobill": "No balance",
    "st_paid": "Paid in full",
    "st_late1": "One month late",
    "st_late2": "Two months late",
    "st_late3": "Three or more months late",
}
STATUS_LABELS = [
    ("revolving", "Revolving, current"),
    ("nobill", "No balance"),
    ("paid", "Paid in full"),
    ("late1", "One month late"),
    ("late2", "Two months late"),
    ("late3", "Three or more months late"),
]
CHECKS = [
    {"name": "current", "limit": 140000, "age": 34, "late": 0, "status": "revolving"},
    {"name": "paid", "limit": 180000, "age": 36, "late": 0, "status": "paid"},
    {"name": "slip", "limit": 80000, "age": 29, "late": 1, "status": "late1"},
    {"name": "behind", "limit": 50000, "age": 32, "late": 4, "status": "late2"},
    {"name": "severe", "limit": 60000, "age": 47, "late": 5, "status": "late3"},
]


def status_of(pay0: float) -> str:
    if pay0 <= -2:
        return "nobill"
    if pay0 == -1:
        return "paid"
    if pay0 == 0:
        return "revolving"
    if pay0 == 1:
        return "late1"
    if pay0 == 2:
        return "late2"
    return "late3"


def late_bucket(n: int) -> str:
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    if n == 2:
        return "2"
    return "3+"


def design_matrix(frame: pd.DataFrame) -> np.ndarray:
    pay0 = frame["pay_0"].to_numpy()
    columns = [
        np.log1p(frame["LIMIT_BAL"].to_numpy(dtype=float)),
        frame["age"].to_numpy(dtype=float),
        frame["late_months"].to_numpy(dtype=float),
        (pay0 <= -2).astype(float),
        (pay0 == -1).astype(float),
        (pay0 == 1).astype(float),
        (pay0 == 2).astype(float),
        (pay0 >= 3).astype(float),
    ]
    return np.column_stack(columns)


def vector_for(limit: float, age: float, late: int, status: str) -> np.ndarray:
    flags = {
        "nobill": [1, 0, 0, 0, 0],
        "paid": [0, 1, 0, 0, 0],
        "revolving": [0, 0, 0, 0, 0],
        "late1": [0, 0, 1, 0, 0],
        "late2": [0, 0, 0, 1, 0],
        "late3": [0, 0, 0, 0, 1],
    }[status]
    return np.array([math.log1p(limit), age, late, *flags], dtype=float)


def logistic(mean, scale, coef, intercept, values) -> float:
    z = float(intercept)
    for i, value in enumerate(values):
        z += float(coef[i]) * ((float(value) - float(mean[i])) / float(scale[i]))
    return 1.0 / (1.0 + math.exp(-z))


def rate_rows(frame: pd.DataFrame, key: str, order: list[tuple[str, str]]) -> list[dict]:
    grouped = frame.groupby(key)["next_month_default"].agg(["mean", "count"])
    rows = []
    for group_id, label in order:
        if group_id not in grouped.index:
            continue
        rows.append(
            {
                "id": group_id,
                "label": label,
                "rate": float(grouped.loc[group_id, "mean"]),
                "count": int(grouped.loc[group_id, "count"]),
            }
        )
    return rows


def f2_score(precision: float, recall: float) -> float:
    denom = 4 * precision + recall
    if denom == 0:
        return 0.0
    return (5 * precision * recall) / denom


def main() -> None:
    df = pd.read_csv(DATA)
    pay_cols = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    df["late_months"] = (df[pay_cols] >= 1).sum(axis=1)
    y = df["next_month_default"].astype(int).to_numpy()

    index = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        index, test_size=0.2, random_state=42, stratify=y
    )
    age_median = float(df.iloc[train_idx]["age"].median())
    missing_ages = int(df["age"].isna().sum())
    df["age"] = df["age"].fillna(age_median)

    x = design_matrix(df)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[train_idx])
    x_test = scaler.transform(x[test_idx])
    y_train = y[train_idx]
    y_test = y[test_idx]

    clf = LogisticRegression(max_iter=2000)
    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_test)[:, 1]

    best = None
    for threshold in np.linspace(0.05, 0.80, 151):
        pred = (proba >= threshold).astype(int)
        precision, recall, _, _ = precision_recall_fscore_support(
            y_test, pred, average="binary", zero_division=0
        )
        score = f2_score(float(precision), float(recall))
        if best is None or score > best["f2"]:
            best = {
                "f2": score,
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "accuracy": float(accuracy_score(y_test, pred)),
                "flagRate": float(pred.mean()),
            }

    # Utilization and payment ratio, added only to see whether they move holdout AUC.
    extra = np.column_stack(
        [
            x,
            (df["AVG_Bill_amt"] / df["LIMIT_BAL"]).clip(0, 2).to_numpy(dtype=float),
            df["PAY_TO_BILL_ratio"].clip(0, 2).to_numpy(dtype=float),
        ]
    )
    extra_scaler = StandardScaler()
    extra_clf = LogisticRegression(max_iter=2000)
    extra_clf.fit(extra_scaler.fit_transform(extra[train_idx]), y_train)
    extra_proba = extra_clf.predict_proba(extra_scaler.transform(extra[test_idx]))[:, 1]
    auc = float(roc_auc_score(y_test, proba))
    auc_with_utilization = float(roc_auc_score(y_test, extra_proba))

    df["status"] = df["pay_0"].map(status_of)
    df["late_bucket"] = df["late_months"].map(lambda n: late_bucket(int(n)))
    util = (df["AVG_Bill_amt"] / df["LIMIT_BAL"]).clip(lower=0)
    df["util_band"] = pd.cut(
        util,
        [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0, 10],
        labels=["Under 20%", "20–40%", "40–60%", "60–80%", "80–100%", "Over 100%"],
    )
    df["age_band"] = pd.cut(
        df["age"],
        [20, 30, 40, 50, 60, 80],
        labels=["21–30", "31–40", "41–50", "51–60", "61–79"],
    )
    df["edu_band"] = df["education"].map(
        lambda v: {1: "Graduate school", 2: "University", 3: "High school"}.get(int(v), "Other")
    )

    status_rows = rate_rows(df, "status", STATUS_LABELS)
    util_order = [(label, label) for label in ["Under 20%", "20–40%", "40–60%", "60–80%", "80–100%", "Over 100%"]]
    age_order = [(label, label) for label in ["21–30", "31–40", "41–50", "51–60", "61–79"]]
    edu_order = [(label, label) for label in ["Graduate school", "University", "High school", "Other"]]

    def by_label(rows: list[dict], label: str) -> dict:
        return next(row for row in rows if row["label"] == label)

    status_rate = {row["id"]: row for row in status_rows}
    util_rows = rate_rows(df, "util_band", util_order)
    age_rows = rate_rows(df, "age_band", age_order)
    edu_rows = rate_rows(df, "edu_band", edu_order)

    cohorts = {}
    grouped = df.groupby(["status", "late_bucket"])["next_month_default"].agg(["mean", "count"])
    for (status, bucket), row in grouped.iterrows():
        cohorts[f"{status}|{bucket}"] = {"rate": float(row["mean"]), "count": int(row["count"])}

    mean = scaler.mean_.tolist()
    scale = scaler.scale_.tolist()
    coef = clf.coef_[0].tolist()
    intercept = float(clf.intercept_[0])

    checks = []
    for spec in CHECKS:
        values = vector_for(spec["limit"], spec["age"], spec["late"], spec["status"])
        # Compare the published formula with the fitted estimator.
        standardized = (values - scaler.mean_) / scaler.scale_
        sklearn_p = float(clf.predict_proba(standardized.reshape(1, -1))[0, 1])
        formula_p = logistic(mean, scale, coef, intercept, values)
        if abs(sklearn_p - formula_p) > 1e-9:
            raise SystemExit(f"Formula drifted for {spec['name']}: {sklearn_p} vs {formula_p}")
        checks.append({**spec, "p": formula_p})

    low_util = by_label(util_rows, "Under 20%")
    high_util = by_label(util_rows, "80–100%")
    quiet_age = min(age_rows, key=lambda row: row["rate"])
    older_age = by_label(age_rows, "61–79")
    graduate = by_label(edu_rows, "Graduate school")
    university = by_label(edu_rows, "University")
    other_edu = by_label(edu_rows, "Other")

    auc_delta = auc_with_utilization - auc
    if abs(auc_delta) < 0.01:
        utilization_note = (
            f"Default rates rise from {low_util['rate'] * 100:.1f}% under 20% of the limit "
            f"to {high_util['rate'] * 100:.1f}% between 80% and 100%. "
            "The scorecard leaves utilization out. Added beside late payments, "
            f"it changes holdout AUC by {auc_delta:+.3f}."
        )
    else:
        utilization_note = (
            f"Default rates rise from {low_util['rate'] * 100:.1f}% under 20% of the limit "
            f"to {high_util['rate'] * 100:.1f}% between 80% and 100%."
        )

    observations = {
        "status": (
            f"Revolving accounts that are current default at {status_rate['revolving']['rate'] * 100:.1f}%. "
            f"Two months late, the rate is {status_rate['late2']['rate'] * 100:.1f}%."
        ),
        "utilization": utilization_note,
        "age": (
            f"The quietest band is {quiet_age['label']} at {quiet_age['rate'] * 100:.1f}%. "
            f"Ages {older_age['label']} sit at {older_age['rate'] * 100:.1f}%."
        ),
        "education": (
            f"Graduate school defaults at {graduate['rate'] * 100:.1f}%, "
            f"university at {university['rate'] * 100:.1f}%. "
            "The gap is small next to a late payment. "
            f"Other mixes the remaining codes ({other_edu['count']:,} accounts) and is too uneven to treat as its own risk class."
        ),
    }

    importance = [
        {"key": name, "label": FEATURE_LABELS[name], "coef": float(weight)}
        for name, weight in sorted(zip(FEATURES, coef), key=lambda item: -abs(item[1]))
    ]

    payload = {
        "dataset": {
            "accounts": int(len(df)),
            "defaultRate": float(y.mean()),
            "medianLimit": float(df["LIMIT_BAL"].median()),
            "medianAge": float(df["age"].median()),
            "missingAges": missing_ages,
            "ageImputedWith": age_median,
        },
        "metrics": {
            "auc": auc,
            "aucWithUtilization": auc_with_utilization,
            "brier": float(brier_score_loss(y_test, proba)),
            "f2": best["f2"],
            "threshold": best["threshold"],
            "precision": best["precision"],
            "recall": best["recall"],
            "accuracy": best["accuracy"],
            "flagRate": best["flagRate"],
            "testAccounts": int(len(test_idx)),
            "trainAccounts": int(len(train_idx)),
        },
        "model": {
            "features": FEATURES,
            "mean": mean,
            "scale": scale,
            "coef": coef,
            "intercept": intercept,
        },
        "importance": importance,
        "charts": {
            "status": status_rows,
            "utilization": util_rows,
            "age": age_rows,
            "education": edu_rows,
        },
        "observations": observations,
        "cohorts": cohorts,
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
    print(
        f"AUC {auc:.4f}  with utilization {auc_with_utilization:.4f}  "
        f"F2 {best['f2']:.4f} at {best['threshold']:.3f}"
    )
    for check in checks:
        print(f"  {check['name']:8} {check['p'] * 100:5.1f}%")


if __name__ == "__main__":
    main()
