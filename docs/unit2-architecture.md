# Unit 2 architecture and pipelines

This note describes the Unit 2 (`/ensembles`) teaching site after the review fixes on branch `cursor/unit2-ensembles-f32d`.

## Result sources

| Source | How it is produced | What it means |
|---|---|---|
| Notebook scoreboard | Saved numbers in `src/content/unit2.ts` | Reference outputs of the supplied notebook |
| Site rerun artifacts | Offline Python in `scripts/precompute_unit2.py` | A separately fitted pipeline with its own settings |
| Live sample fit | Custom TypeScript models, or Pyodide XGBoost | Results on a smaller selected sample and that path's actual algorithm |

These sources stay labelled separately. A live score is never presented as a notebook score.

## Application architecture

```mermaid
flowchart TD
    User["Learner"] --> Router["React + React Router"]
    Router --> Course["Unit 2 lessons and checkpoints"]
    Router --> Lab["Unit2Lab"]
    Router --> Accounts["Auth and progress"]
    Course --> Registry["Model capability registry"]
    Lab --> Registry
    Registry --> Spec["ExperimentSpec unit2-experiment-v1"]
    Spec --> Data["Dataset sample and stratified split"]
    Data --> Fit["TypeScript fit or Pyodide XGBoost"]
    Fit --> Result["FitResult with algorithm, backend, metric"]
    Result --> Views["Train / evaluate / decide / explain"]
    Result --> Store["Saved comparison runs"]
    Course --> Tool["Scripted credit-tool demo"]
    Tool --> Assess["POST /api/agent/assess"]
    Assess --> Scorer["Exported stack scorer"]
```

Lessons and the lab share:

- `src/ml/unit2/scaler.ts` — population StandardScaler, fit on training rows only
- `src/ml/unit2/capabilities.ts` — task, dataset, backend, and unavailable states
- `src/ml/unit2/experiment.ts` — versioned experiment and saved-run contract
- `src/ml/unit2/money.ts` — exact policy search, including approve-all and refuse-all

Unsupported combinations are refused. The ordinary Fit button does not substitute a depth-3 tree for XGBoost, CatBoost, or Unit 1 GBDT.

## Live training pipeline

1. Load the selected public dataset.
2. Credit: seeded 1,800-row sample, seed 1. Bank: first 2,500 encoded rows. Digits: first 800 training images.
3. Stratified 70/30 split, seed 1.
4. If any value is non-finite, fill with training-column medians.
5. Check the capability registry. If the live model is unavailable, stop with the reason.
6. Fit the named algorithm. KNN and logistic regression fit the shared scaler on training rows only.
7. Score with AUC for binary tasks and accuracy for digits.
8. Save the run with requested and effective settings.

Credit decisions are an educational cost-policy illustration. A schema and a probability do not establish suitability for actual lending.

## Offline threshold pipeline

The site rerun keeps the outer test labels out of threshold choice.

1. Split the notebook training half into `xfit` and `xval`.
2. Fit each candidate on `xfit` only, including fold-local scaling inside pipelines.
3. Choose the exact development threshold on `xval`.
4. Freeze that threshold.
5. Refit the reported members on all of `xtr`.
6. Score the frozen threshold once on `xte`.

`public/data/unit2-curves.json` stores `fitRows: xfit` and `thresholdRows: xval`.

## Statistical training pipeline

```mermaid
flowchart TD
    Raw["Raw rows and outcome definition"] --> Outer["Reserve outer test rows"]
    Outer --> Dev["Development rows"]
    Dev --> Fit["Fit preprocessing on fit rows only"]
    Fit --> Train["Fit candidate model"]
    Train --> Val["Predict held-out development rows"]
    Val --> Policy["Choose calibration and threshold"]
    Policy --> Freeze["Freeze the procedure"]
    Freeze --> Refit["Refit on permitted development rows"]
    Refit --> Final["Evaluate once on the outer test"]
```

## Model-specific notes

- AdaBoost is binary SAMME. Each stump is fit with the current sample weights. A stump with weighted error at least 0.5 stops boosting. A perfect stump stops with a finite weight.
- Live stacking members are a forest, a depth-3 tree, logistic regression, and KNN. That is not the notebook RF/XGBoost/LR/KNN stack.
- Digits use multiclass leaves and accuracy. Binary AUC is not labelled as accuracy.
- The credit-risk endpoint stays scripted. It does not call a paid language model.

## Identifiers

The footer and the reproducibility page show the deployed commit. Dataset and model artifact hashes are listed in `public/data/unit2-identifiers.json`.
