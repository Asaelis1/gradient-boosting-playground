#!/usr/bin/env python3
"""Precompute the development choice of k and a CatBoost fit on Bank Marketing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "public" / "data"
KS = [1, 3, 5, 11, 21, 51, 101, 201, 501]


def credit_cv_k() -> dict:
    payload = json.loads((DATA / "credit-default.json").read_text())
    features = payload["features"]
    x = pd.DataFrame({name: payload["cols"][name] for name in features})
    y = np.asarray(payload["y"], dtype=int)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=1, stratify=y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    rows = []
    for k in KS:
        scores = []
        for train_idx, val_idx in folds.split(xtr, ytr):
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
            model.fit(xtr.iloc[train_idx], ytr[train_idx])
            prob = model.predict_proba(xtr.iloc[val_idx])[:, 1]
            scores.append(float(roc_auc_score(ytr[val_idx], prob)))
        rows.append({"k": k, "cvAuc": float(np.mean(scores)), "foldAuc": scores})
    best = max(rows, key=lambda row: row["cvAuc"])
    chosen = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best["k"], n_jobs=-1))
    chosen.fit(xtr, ytr)
    test_auc = float(roc_auc_score(yte, chosen.predict_proba(xte)[:, 1]))
    return {
        "label": "5-fold CV on the notebook training half. The test rows did not choose k.",
        "notebookTestK": 201,
        "notebookTestAuc": 0.754,
        "cvK": best["k"],
        "cvAuc": best["cvAuc"],
        "testAucOnce": test_auc,
        "rows": rows,
        "trainRows": int(len(ytr)),
        "testRows": int(len(yte)),
    }


def bank_catboost() -> dict:
    payload = json.loads((DATA / "bank-full.json").read_text())
    cols = payload["cols"]
    dicts = payload["dicts"]
    n = payload["fullRows"]
    frame = pd.DataFrame({
        "age": cols["age"],
        "balance": cols["balance"],
        "day": cols["day"],
        "campaign": cols["campaign"],
        "pdays": cols["pdays"],
        "previous": cols["previous"],
        "year": cols["year"],
        "job": [dicts["job"][i] for i in cols["job"]],
        "marital": [dicts["marital"][i] for i in cols["marital"]],
        "education": [dicts["education"][i] for i in cols["education"]],
        "default": [dicts["default"][i] for i in cols["default"]],
        "housing": [dicts["housing"][i] for i in cols["housing"]],
        "loan": [dicts["loan"][i] for i in cols["loan"]],
        "contact": [dicts["contact"][i] for i in cols["contact"]],
        "month": [dicts["month"][i] for i in cols["month"]],
        "poutcome": [dicts["poutcome"][i] for i in cols["poutcome"]],
    })
    y = np.asarray(cols["y"], dtype=int)
    cat = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
    xtr, xte, ytr, yte = train_test_split(frame, y, test_size=0.3, random_state=1, stratify=y)
    xfit, xval, yfit, yval = train_test_split(xtr, ytr, test_size=0.2, random_state=1, stratify=ytr)
    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.03,
        depth=6,
        eval_metric="AUC",
        early_stopping_rounds=100,
        use_best_model=True,
        random_seed=1,
        verbose=False,
    )
    model.fit(Pool(xfit, yfit, cat_features=cat), eval_set=Pool(xval, yval, cat_features=cat))
    train_auc = float(roc_auc_score(ytr, model.predict_proba(Pool(xtr, cat_features=cat))[:, 1]))
    test_auc = float(roc_auc_score(yte, model.predict_proba(Pool(xte, cat_features=cat))[:, 1]))
    return {
        "label": "Site CatBoost precompute on Bank Marketing. Not a notebook result. duration excluded.",
        "split": "stratified 70/30, random_state 1",
        "rows": n,
        "bestIteration": int(model.get_best_iteration()),
        "trainAuc": train_auc,
        "validationAuc": float(model.get_best_score()["validation"]["AUC"]),
        "testAuc": test_auc,
        "catFeatures": cat,
        "settings": {
            "iterations": 2000,
            "learning_rate": 0.03,
            "depth": 6,
            "early_stopping_rounds": 100,
            "use_best_model": True,
        },
    }


def main() -> None:
    cv = credit_cv_k()
    (DATA / "unit2-cv-k.json").write_text(json.dumps(cv, indent=2))
    print("cv k", cv["cvK"], "cvAuc", round(cv["cvAuc"], 4), "test once", round(cv["testAucOnce"], 4))
    bank = bank_catboost()
    (DATA / "bank-catboost.json").write_text(json.dumps(bank, indent=2))
    print("bank catboost", bank["bestIteration"], round(bank["testAuc"], 4))


if __name__ == "__main__":
    main()
