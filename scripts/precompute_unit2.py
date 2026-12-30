#!/usr/bin/env python3
"""Fit Unit 2 models on the notebook split and save labelled site reruns.

Notebook scoreboard numbers stay in the TypeScript content. This file stores
test probabilities for the money curves, a development-only threshold choice,
and a compact exported scorer for the credit-risk tool.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "public" / "data"
FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def load_xy():
    payload = json.loads((DATA / "credit-default.json").read_text())
    x = pd.DataFrame({name: payload["cols"][name] for name in FEATURES})
    y = np.asarray(payload["y"], dtype=int)
    return x, y


def export_logit(model: LogisticRegression) -> dict:
    return {"coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def export_scaler(scaler: StandardScaler) -> dict:
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}


def export_forest(forest: RandomForestClassifier) -> dict:
    trees = []
    for est in forest.estimators_:
        tree = est.tree_
        trees.append({
            "feature": tree.feature.astype(int).tolist(),
            "threshold": tree.threshold.astype(float).tolist(),
            "left": tree.children_left.astype(int).tolist(),
            "right": tree.children_right.astype(int).tolist(),
            "value": tree.value[:, 0, :].astype(float).tolist(),
        })
    return {"trees": trees}


def cheapest(y, prob, cost_fn, cost_fp):
    """Exact search over observed scores, plus approve-all and refuse-all."""
    y = np.asarray(y)
    prob = np.asarray(prob, dtype=float)
    candidates = [("approve-all", np.inf), ("refuse-all", -np.inf)]
    for score in np.unique(prob[np.isfinite(prob)]):
        candidates.append(("score", float(score)))
    best_t, best = np.inf, float("inf")
    for policy, t in candidates:
        refuse = prob >= t
        fn = int(((y == 1) & ~refuse).sum())
        fp = int(((y == 0) & refuse).sum())
        cost = fn * cost_fn + fp * cost_fp
        if cost < best or (cost == best and policy == "approve-all"):
            best, best_t = cost, 1.0 if policy == "approve-all" else (0.0 if policy == "refuse-all" else float(t))
    return best_t, best


def main() -> None:
    x, y = load_xy()
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=1, stratify=y)
    xfit, xval, yfit, yval = train_test_split(xtr, ytr, test_size=0.2, random_state=1, stratify=ytr)

    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    logit.fit(xtr, ytr)
    rf = RandomForestClassifier(n_estimators=80, max_depth=12, max_features="sqrt", n_jobs=-1, random_state=1)
    rf.fit(xtr, ytr)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=51, n_jobs=-1))
    knn.fit(xtr, ytr)

    members = {
        "logreg": logit.predict_proba(xte)[:, 1],
        "rf": rf.predict_proba(xte)[:, 1],
        "knn": knn.predict_proba(xte)[:, 1],
    }
    xgb_model = None
    try:
        from xgboost import XGBClassifier
        xgb_model = XGBClassifier(
            n_estimators=187, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", random_state=1, n_jobs=-1,
            eval_metric="auc",
        )
        xgb_model.fit(xtr, ytr)
        members["xgb"] = xgb_model.predict_proba(xte)[:, 1]
    except Exception as exc:
        print("xgboost skipped", exc)

    # Site stacking uses the members that fitted. Labelled as a site rerun.
    estimators = [
        ("rf", RandomForestClassifier(n_estimators=80, max_depth=12, max_features="sqrt", n_jobs=-1, random_state=1)),
        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=51, n_jobs=-1))),
    ]
    if xgb_model is not None:
        estimators.insert(1, ("xgb", XGBClassifier(
            n_estimators=187, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", random_state=1, n_jobs=-1, eval_metric="auc",
        )))
    stack = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(), cv=5, stack_method="predict_proba", n_jobs=-1)
    stack.fit(xtr, ytr)
    members["stacking"] = stack.predict_proba(xte)[:, 1]

    # Thresholds use models fitted on xfit only. xval was excluded from that fit.
    # After the threshold is frozen, members above are refit on all of xtr and scored on xte.
    from sklearn.base import clone

    honest = {}
    dev_models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "rf": RandomForestClassifier(n_estimators=80, max_depth=12, max_features="sqrt", n_jobs=-1, random_state=1),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=51, n_jobs=-1)),
        "stacking": StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(), cv=5, stack_method="predict_proba", n_jobs=-1),
    }
    if xgb_model is not None:
        dev_models["xgb"] = XGBClassifier(
            n_estimators=187, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", random_state=1, n_jobs=-1, eval_metric="auc",
        )
    for name, model in dev_models.items():
        fitted = clone(model)
        fitted.fit(xfit, yfit)
        val_prob = fitted.predict_proba(xval)[:, 1]
        t, _ = cheapest(yval, val_prob, 15000, 1500)
        test_prob = members[name]
        honest[name] = {
            "devThreshold": t,
            "testCostAtDevThreshold": int(
                (((yte == 1) & ~(test_prob >= t)).sum() * 15000)
                + (((yte == 0) & (test_prob >= t)).sum() * 1500)
            ),
            "note": "threshold chosen on xval after fitting only on xfit; test scored after refit on xtr",
            "fitRows": "xfit",
            "thresholdRows": "xval",
            "testCheapest": {"threshold": cheapest(yte, test_prob, 15000, 1500)[0], "cost": int(cheapest(yte, test_prob, 15000, 1500)[1])},
        }

    curves = {
        "label": "Site rerun on the notebook split. Not the notebook scoreboard.",
        "yTest": yte.astype(int).tolist(),
        "prob": {name: np.round(prob, 5).tolist() for name, prob in members.items()},
        "honest": honest,
        "approveEveryoneCost": int((yte == 1).sum() * 15000),
    }
    (DATA / "unit2-curves.json").write_text(json.dumps(curves, separators=(",", ":")))

    fitted = stack.named_estimators_
    logit_fit = fitted["logreg"]
    knn_fit = fitted["knn"]
    scaler = logit_fit.named_steps["standardscaler"]
    knn_scaler = knn_fit.named_steps["standardscaler"]
    knn_x = knn_scaler.transform(xtr).astype(np.float32)
    export = {
        "label": "Site stacking rerun used by the live tool. The two notebook examples keep the notebook stacking probabilities.",
        "threshold": 0.10,
        "features": FEATURES,
        "logit": {"scaler": export_scaler(scaler), **export_logit(logit_fit.named_steps["logisticregression"])},
        "forest": export_forest(fitted["rf"]),
        "knn": {
            "scaler": export_scaler(knn_scaler),
            "k": 51,
            "x": np.round(knn_x, 5).tolist(),
            "y": ytr.astype(int).tolist(),
        },
        "meta": export_logit(stack.final_estimator_),
        "memberOrder": [name for name, _ in stack.estimators],
    }
    if "xgb" in fitted:
        import math
        booster = fitted["xgb"].get_booster()
        config = json.loads(booster.save_config())
        base = float(config["learner"]["learner_model_param"]["base_score"].strip("[]"))
        dump = booster.get_dump(dump_format="json")
        export["xgb"] = {"trees": [json.loads(item) for item in dump], "baseMargin": math.log(base / (1 - base))}
    (DATA / "unit2-tool-model.json").write_text(json.dumps(export, separators=(",", ":")))
    print("wrote curves", (DATA / "unit2-curves.json").stat().st_size, "model", (DATA / "unit2-tool-model.json").stat().st_size)
    print("members", list(members), "stack honest", honest["stacking"])


if __name__ == "__main__":
    main()
