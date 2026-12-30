export interface HyperRow {
  name: string;
  notebook: string;
  range: string;
}

export const LAB_HYPER: Record<string, HyperRow[]> = {
  reference: [
    { name: "Dummy strategy", notebook: "most_frequent", range: "fixed" },
    { name: "Logistic regression", notebook: "StandardScaler, max_iter 5000", range: "fixed scaler; live fit uses up to 400 steps" },
    { name: "Tree max_depth", notebook: "unlimited; bootstrap trees use 2", range: "2–40 and unlimited-style 40" },
  ],
  bagging: [
    { name: "n_estimators", notebook: "1, 2, 5, 10, 20, 50, 100, 200; scoreboard 200", range: "those values; live sample up to 40" },
    { name: "base estimator", notebook: "unlimited decision tree", range: "fixed" },
    { name: "bootstrap, max_samples, bootstrap_features", notebook: "true, 1.0, false", range: "shown defaults" },
    { name: "resample seed", notebook: "RandomState(0) for the three depth-2 trees", range: "live seed 1" },
  ],
  rf: [
    { name: "n_estimators", notebook: "300; depth sweep uses 200", range: "10–300; live sample up to 40" },
    { name: "max_features", notebook: "sqrt, about 5 of 23", range: "sqrt, log2, all" },
    { name: "oob_score", notebook: "true; OOB accuracy 0.816", range: "on / off, notebook value shown" },
    { name: "max_depth", notebook: "unlimited; sweep 2, 3, 5, 8, 12, 20, 40", range: "those depths" },
    { name: "class_weight", notebook: "exercise: balanced", range: "none / balanced, exercise" },
    { name: "permutation importance", notebook: "roc_auc, 5 repeats, test set", range: "repeats 1–20; test or validation" },
  ],
  adaboost: [
    { name: "base depth", notebook: "1", range: "1–3" },
    { name: "n_estimators", notebook: "200", range: "1–200; live sample up to 40" },
    { name: "learning_rate", notebook: "1.0", range: "0.01–2" },
  ],
  xgboost: [
    { name: "n_estimators", notebook: "1000 max; refit 187; long run 1000", range: "10–1000" },
    { name: "learning_rate", notebook: "0.05; exercise 0.3 and 0.01", range: "0.01, 0.05, 0.1, 0.3" },
    { name: "max_depth", notebook: "3", range: "1–10" },
    { name: "subsample", notebook: "0.8", range: "0.5–1.0" },
    { name: "colsample_bytree", notebook: "0.8", range: "0.5–1.0" },
    { name: "eval_metric", notebook: "auc", range: "fixed" },
    { name: "early_stopping_rounds", notebook: "50; stopped after 237, best 187", range: "off, 10–100" },
    { name: "tree_method", notebook: "hist", range: "fixed" },
    { name: "scale_pos_weight", notebook: "exercise 3.5", range: "1 / 3.5" },
  ],
  catboost: [
    { name: "iterations", notebook: "2000; best 490", range: "precomputed; scrub is not live" },
    { name: "learning_rate", notebook: "0.03", range: "shown" },
    { name: "depth", notebook: "6", range: "shown" },
    { name: "early_stopping_rounds", notebook: "100", range: "shown" },
    { name: "use_best_model", notebook: "true", range: "shown" },
    { name: "cat_features", notebook: "SEX, EDUCATION, MARRIAGE", range: "credit only" },
  ],
  stacking: [
    { name: "base models", notebook: "RF 300, XGB 187, scaled LR, scaled KNN k=51", range: "shown" },
    { name: "cv", notebook: "5", range: "shown" },
    { name: "stack_method", notebook: "predict_proba", range: "fixed" },
    { name: "passthrough", notebook: "false; exercise true", range: "off / on, exercise" },
    { name: "final_estimator", notebook: "LogisticRegression defaults", range: "fixed" },
  ],
  knn: [
    { name: "n_neighbors", notebook: "15; sweep 1–501; best test 201; regions 1, 21, 201; stacking 51; digits 5", range: "those values" },
    { name: "weights, metric, p", notebook: "uniform, minkowski, 2", range: "shown defaults" },
    { name: "scaling", notebook: "unscaled vs StandardScaler", range: "on / off" },
  ],
  gbdt: [
    { name: "Unit 1 booster", notebook: "learning rate 0.05, depth 4", range: "Unit 1 lab controls" },
  ],
};
