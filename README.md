# Gradient Boosting Playground

An interactive browser lab for **histogram gradient boosting**, built for students who want to see the math move while a real model trains. The story follows a Portuguese bank that sold term deposits by phone. Each call costs money, and only about one customer in nine says yes. The playground grows one Newton tree at a time on a sample of that campaign, then shows the ensemble, the ROC curve, and the euro profit of a call / skip rule.

The model is a real binary log-loss GBDT written in TypeScript. Training runs in a Web Worker, so the page stays responsive while trees are added.

## The Bank Marketing problem

A bank wants to decide **whom to call** before the phone rings.

- **Target.** `y = 1` if the customer subscribed to a term deposit, otherwise `y = 0`.
- **Honest inputs.** Age, job, marital status, education, balance, housing loan, personal loan, contact type, day and month of the call, campaign contacts, previous outcome, and a reconstructed `year` (2008 / 2009 / 2010).
- **The leak.** `duration` is the length of the call. It is unknown until after the call, so a model that uses it cannot help the bank choose whom to dial. Turn on **+ duration (LEAK)** and watch test ROC-AUC jump toward `0.94. That score looks excellent and is useless for the decision.
- **Money.** The notebook’s Part B4 rule uses a call cost of €8 and a deposit value of €60. Break-even probability is `cost / value = 8/60 ≈ 0.133`. Calling everyone with `p ≥ 0.50` is the usual default and the wrong business rule on this imbalanced data.

Source: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), `bank-full.csv` (45,211 rows, CC BY 4.0). The app ships a 5,201-row sample that keeps chronological order and the reconstructed year mix: 2008 ≈ 5.1% yes, 2009 ≈ 17.1% yes, 2010 ≈ 51.6% yes.

## Run it locally

You need Node.js 20+ and npm.

```bash
npm install
npm run dev
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). Then:

1. Press **Play** or **Step +1 tree** and watch the decision surface, AUC, and profit update.
2. Open the three math tabs: **Summary Tree**, **Boosting Step Math**, and **One Customer’s Math**.
3. Drag the profit **Threshold** slider and watch the black operating-point dot slide along the test ROC curve.
4. Change **L1 (α)** and grow a few trees to see small leaf updates shrink to exact zero.
5. Switch **Cross-validation** to **K-Fold CV** and change **K** from 2 to 10. CV re-runs automatically when K or a hyperparameter changes.
6. Open **Boosting Step Math** and read **Math Behind This Step**: the four core equations with this round’s live numbers.
7. Watch **Class separation** under the scatter: the No and Yes probability curves start stacked near the base rate and pull apart as trees are added.
8. Under the scatter, **Choosing the right threshold** draws smooth empirical KDE curves of the test-set scores for Not subscribed (blue) and Subscribed (coral), each normalized per class. The dashed **Classification Threshold** line splits them into the shaded **TN / FN / FP / TP** regions with live counts. Drag the line (or focus it and use the arrow keys) to move the threshold; switch the x-axis between **Probability p** and **Log-odds F(x)**.
9. Right below it, the live **2×2 Confusion Matrix** shows TP, FN, FP, and TN with counts, share of the test set, and euro impact at the current threshold, followed by a **Compare Thresholds (p)** table (break-even, current slider, default 0.50). Click a row to snap the slider to that threshold. The chart, matrix, ROC operating point, scatter contour, and Business Profit all share one threshold.
10. Read **Feature importance**: the header shows `X / Y features used · Z pruned`, and a **Regularization impact** line counts `L1 (α) zeroed … leaves · γ blocked … splits · … features pruned`. Every enabled feature group is listed; groups no tree ever split on sink to the bottom with a grey `pruned (0 splits)` badge.
11. Turn on **+ random_noise (demo)**, a deterministic random column unrelated to `y`. With `α = λ = γ = 0` and 31 leaves, unregularized trees split on it freely; raise **L1 (α)** or **Min split gain (γ)** and watch its split count fall while weak real features become pruned.
12. Change **Max depth** (1–8, default 4) next to **Max leaves**. Depth 1 grows stumps (one split, two leaves) and prunes many features; deeper trees add interactions, and the train/test AUC gap widens.

Other useful commands:

```bash
npm run build      # typecheck, then production bundle
npm run preview    # serve the production bundle
npx tsx scripts/smoke_gbdt.ts
```

The sample is already in `public/data/bank-sample.json`. To rebuild it from the original UCI file, place `bank-full.csv` at `/tmp/bankdata/bank-full.csv` and run `python3 scripts/prepare_sample.py`.

## Gradient boosting math

### Additive log-odds

The model predicts a log-odds score `F(x)` and a probability

```text
p(x) = 1 / (1 + exp(−F(x)))
```

Training starts from the base rate of the training set:

```text
F₀ = log( p̄ / (1 − p̄) )
```

Each boosting round adds one regression tree, shrunk by the learning rate `η`:

```text
Fₘ(x) = Fₘ₋₁(x) + η · hₘ(x)
```

`hₘ` is fit to the current mistakes. For log-loss those mistakes are the gradient and Hessian

```text
gᵢ = pᵢ − yᵢ
hᵢ = pᵢ (1 − pᵢ)
```

A customer with a large residual `|yᵢ − pᵢ|` is hard for the current ensemble. On the **Boosting Step Math** tab, turn on residual sizing to see those customers drawn larger, the same visual idea as Alex Rogozhnikov’s gradient-boosting playground.

### L1 / L2 Newton leaf weights

For a leaf `j`, let `Gⱼ = Σ gᵢ` and `Hⱼ = Σ hᵢ` over the training rows that land in that leaf. With L1 penalty `α` and L2 penalty `λ`, the leaf weight is the XGBoost-style soft-threshold update

```text
wⱼ = −sign(Gⱼ) · max(0, |Gⱼ| − α) / (Hⱼ + λ)
```

If `|Gⱼ| ≤ α`, the leaf weight becomes **exactly zero**. The tree still has that leaf, but it contributes nothing. Split gain uses the same soft threshold:

```text
score(G, H) = max(0, |G| − α)² / (H + λ)
gain = ½ [ score(G_L, H_L) + score(G_R, H_R) − score(G, H) ] − γ
```

A split is accepted only when that gain stays positive. L2 (`λ`) shrinks every leaf. L1 (`α`) can prune noisy leaves to zero. Min split gain (`γ`) refuses weak splits. **Subsample** fits each tree on a random fraction of the training rows.

The default knobs are intentionally regularized (`η = 0.05`, 15 leaves, min leaf 25, `α = 0.5`, `λ = 5`, `γ = 0.05`, subsample 80%) so the first look at the playground is not an immediate overfit. The controls still include `α = 0`, `λ = 0`, `γ = 0`, and 31 leaves if you want to turn regularization off and watch train AUC race ahead of test AUC.

The **Boosting Step Math** tab shows **Math Behind This Step**: additive log-odds and the sigmoid, row gradient and Hessian, the L1/L2 Newton leaf weight, and split gain, with this round’s `G`, `H`, `α`, `λ`, and `γ` plugged in.

The **One Customer’s Math** tab writes the same sum for a single test customer:

```text
F(x) = F₀ + η h₁(x) + η h₂(x) + … + η h_M(x)
p = sigmoid(F(x))
call if p ≥ threshold, otherwise skip
```

An additive ensemble of many trees is not literally one small tree. The **Summary Tree** tab fits a compact depth-4 **surrogate** tree to the ensemble’s current predicted probabilities and reports how often that surrogate matches the ensemble’s call / skip decisions, plus R² against those probabilities.

### ROC curve and the operating point

ROC-AUC measures ranking quality: the chance that a random subscriber gets a higher score than a random non-subscriber. The ROC curve plots

```text
FPR = false positives / all actual non-subscribers
TPR = true positives  / all actual subscribers
```

as the classification threshold sweeps from high to low. The dashed diagonal is random ranking (AUC = 0.5). A live black dot marks the **operating point** of the current profit threshold. Dragging the threshold moves that dot along the test ROC curve: a lower threshold calls more people, which raises both TPR and FPR.

Train vs test AUC and log-loss over boosting rounds stay on the **AUC / loss** tab next to the ROC chart. If train AUC keeps climbing while test AUC stalls, the ensemble is overfitting.

### Profit threshold

On the test customers the playground counts true positives `TP` and calls `C`, then reports

```text
profit = 60 · TP − 8 · C
```

You can change the euro amounts. The break-even line is `call cost / deposit value`. **Optimal test** picks the threshold that maximises test profit on the current ensemble. That number is for teaching; a real bank would choose the threshold on validation data, then score a held-out test set once.

### Cross-validation

**Holdout** uses the current train / test split. **K-Fold CV** lets you choose `K` from 2 to 10 and re-runs automatically, after a short debounce, whenever `K` or a hyperparameter changes:

- **Random (stratified)** split → stratified K-fold, so each fold keeps the subscribe rate.
- **Chronological** split → expanding-window folds, so a fold never trains on the future and validates on the past.

The panel plots mean validation ROC-AUC and log-loss across boosting rounds, with a shaded ±1 standard-deviation band, mean train AUC, and a per-fold table of validation AUC and log-loss.

Under the 2D scatter, **Class separation** draws overlapping test-set probability curves for non-subscribers and subscribers, with a dashed line at the live profit threshold. At tree 0 both classes sit near the base rate; later trees pull the Yes curve to the right of the No curve. The scatter itself can switch between a **Probability Heatmap**, with a contour where `p = threshold`, and a **Residual / Error View** that sizes points by `|p − y|` and rings misclassified customers.

## Codebase map

Students can read the engine without the UI. Start in `src/ml/`.

```text
src/
  App.tsx                      playground layout, controls, worker messages
  types.ts                     shared types, default hyperparameters
  ml/
    features.ts                toggles → numeric / one-hot columns, missing-value cleanup
    split.ts                   stratified or chronological holdout, K-fold, subsample
    gbdt.ts                    histogram GBDT: bins, split gain, L1/L2 Newton leaves, min split gain γ
    metrics.ts                 sigmoid, log-loss, ROC-AUC, ROC curve, profit, R²
    surrogate.ts               depth-4 tree fit to ensemble probabilities
    cv.ts                      K-fold runner used by the worker
  worker/
    boost.worker.ts            trains trees, heatmaps, surrogate, CV off the UI thread
    protocol.ts                messages between the page and the worker
  components/
    Heatmap.tsx                2D decision surface, threshold contour, residual view
    ClassSeparation.tsx        test-set No/Yes probability histograms
    MathPanel.tsx              live GBDT formulas with this round’s numbers
    TreeDiagram.tsx            SVG tree drawing
    Waterfall.tsx              one customer’s additive log-odds
    RocChart.tsx               train / test ROC and the live operating point
    CvChart.tsx                CV mean curves with a ±1 std band
    LineChart.tsx              AUC, log-loss, and profit curves
    ImportanceChart.tsx        split-gain feature importance
public/data/bank-sample.json   bundled Bank Marketing sample
scripts/prepare_sample.py      rebuild the sample from bank-full.csv
scripts/smoke_gbdt.ts          command-line check of AUC, L1, ROC, surrogate, and CV
```

A useful reading order:

1. `src/ml/metrics.ts` — how probability, loss, AUC, and profit are defined.
2. `src/ml/gbdt.ts` — `softThreshold`, `nodeValue`, `splitGain`, `growTree`, and `GradientBooster.step`.
3. `src/worker/boost.worker.ts` — how one click of **Step** becomes one new tree.
4. `src/App.tsx` — how the math tabs, ROC dot, and CV panel bind to those numbers.

Default knobs live in `DEFAULT_HYPER` in `src/types.ts`: learning rate 0.05, 15 max leaves, min leaf 25, `α = 0.5`, `λ = 5`, `γ = 0.05`, subsample 80%, 70% train, stratified split, max depth 4. The playground grows at most 100 trees.

## Review fixes (statistical audit)

- **Cross-validation** builds its folds only from the development split (`booster.trainIdx`); the holdout test set is never part of a CV fold.
- **Hindsight best (test)** replaces the old "Optimal test" button. It is the profit-maximizing threshold on the test labels, so it is optimistic hindsight, not an out-of-sample estimate. **Break-even** (cost / value) stays the theory-based policy.
- **Boosting Step Math** scrubbing now shows the residuals *before* the scrubbed tree on the residual scatter, with a badge saying which round is shown; stale inspect responses are ignored.
- **Regularization & L2 impact** reports L2 same-leaf shrinkage (median / mean / range of λ / (Hⱼ + λ)), L2 lost split opportunities versus λ = 0, L1-zeroed leaves, naturally zero leaves, γ-blocked terminal nodes, root-only trees, zero-update rounds, and why final leaves stopped (depth, leaf budget, min samples, gain).
- Feature groups with no splits are labeled **unused (0 splits)**. A leaf counts as L1-zeroed only when α > 0, its gradient is nonzero, and |G| ≤ α.
- The profit search evaluates every distinct predicted score plus explicit call-all and call-none policies.
- ROC-AUC is **N/A (1 class)** when a sample has only one class, and CV means skip undefined folds. Class counts are shown beside the AUC numbers.
- Numeric features can split **missing vs observed** explicitly, even when all observed values are identical.
- Every hyperparameter (η, max leaves, max depth, min leaf, α, λ, γ, subsample) and K has an exact numeric input with clamping, plus **Reset defaults**.

## What to try in class

- Train with only numeric features, then turn categorical features and year back on. Watch test AUC rise.
- Switch from **Random (stratified)** to **Chronological**. The test set becomes the later campaign months, which is a harder and more realistic exam.
- Compare threshold 0.50 with break-even ≈ 0.133. Profit usually rises even if accuracy falls.
- Set **L1 (α)** to 5 or 10 and inspect grey zeroed leaves on the step tab.
- Raise **Min split gain (γ)** and watch trees stop making weak splits.
- Turn regularization off (`α = 0`, `λ = 0`, `γ = 0`, 31 leaves, `η = 0.1`) and compare the train/test AUC gap with the defaults.
- Turn on **duration (LEAK)** and explain why the jump in AUC is not a better calling policy.

## Citation

Moro, S., Laureano, R. & Cortez, P. (2011). Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology.

Moro, S., Cortez, P. & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems.

Dataset: S. Moro, P. Cortez & P. Rita, UCI Machine Learning Repository, Bank Marketing, CC BY 4.0.

## Review #2 fixes (correctness, fold-local preprocessing, baselines & 3D surface)

- **Full 45,211-row UCI Bank Marketing dataset & stratified sample control:** Replaced the fixed 5,201-row sample with a compact columnar encoding of the full 45,211-row `bank-full.csv` (`public/data/bank-full.json`, 2.07 MB raw / ~330 KB gzipped) with reconstructed chronological year (2008–2010) and `duration` excluded by default. Added a deterministic stratified **Sample size** control (presets `2,000`, `5,200`, `15,000`, `45,211 (Full)` plus exact numeric input) preserving the 11.70% subscription rate and chronological order.
- **Chronological default split with shift visibility:** Evaluation defaults to the chronological split (2008 recession dev vs 2009–2010 test) with a visible dev vs test positive-rate shift banner, keeping stratified random beside it for comparison.
- **Exact decision policies:** Replaced clamped `[0.02, 0.85]` and 3-decimal-rounded thresholds with an explicit `DecisionPolicy` union (`call-none | call-all | threshold(full precision)`) shared consistently across the confusion matrix, policy table, ROC operating point, class-separation chart, customer math, profit KPIs, and 3D threshold plane. Verified against all three brief regression cases (C=8, V=60).
- **Pre-tree residuals for the newest tree:** Step-mode residual view now shows residuals *before* the selected tree for 1 tree, the newest of several trees, and older scrubbed rounds, with a Before/After toggle, pending state, and `runId`/`requestId` stale-response guards.
- **Development-only OOF policy selection:** Added **Select policy (dev OOF)** to optimize the decision policy on fold-local out-of-fold development predictions and freeze it before holdout test evaluation, keeping **Hindsight best (test)** visually separated with an optimism warning.
- **Unified fold-local preprocessing pipeline (`src/ml/preprocess.ts`):** Single reusable `FittedPreprocessor` contract (version-tracked per run; changes restart training and invalidate stale plots) used by CV, final model, customer explanations, and both 2D and 3D surfaces:
  - **Extreme values:** None (default), train-fitted Winsorization (editable lower/upper percentiles, per-feature selection on `age, balance, day, campaign, previous`), and Signed log (`sign(x) * log1p(|x|)`). `pdays = -1` ("never contacted") is guarded as a structural sentinel and never capped or imputed as elapsed days. Reports fitted bounds, changed counts/percentages, before/after summary stats, and example changed rows.
  - **Missing values:** Native tree routing (default), fold-local Median, and real **scikit-learn `IterativeImputer(BayesianRidge)`** lazily loaded in the browser worker via pinned **Pyodide 0.27.5** (`scikit-learn 1.6.1`). Honestly reports 0 genuinely missing numeric cells in Bank Marketing (excluding structural `pdays = -1` and categorical `"unknown"`) and includes a clearly labeled **Artificial-Masking Demo (10% MCAR on dev)** to compare Median vs scikit-learn `IterativeImputer` reconstruction error.
- **Side-by-side baselines (`src/ml/baselines.ts`):** Evaluates L2-regularized **Logistic Regression** and a **Single CART Decision Tree** on the exact same development split / CV folds and holdout test set as GBDT.
- **Interactive 2D / 3D probability surface (`src/components/Surface3D.tsx`):** Three.js 3D surface sharing the exact worker-computed `SurfaceGrid` with the 2D heatmap (0.00 max deviation at shared grid points), explicit 0–1 Z height and colorbar, rotate/zoom/pan/reset/top-view, numeric hover readout with axis units + run ID + round, optional threshold plane consistent with `call-none`/`call-all`, and 2D fallback.
- **Small fixes:** Updated Hessian explanation in `MathPanel` to describe log-loss curvature; aligned step-math split & leaf examples with the selected customer's actual path through tree `#m`; fixed the smoke-script `m`/`dm` logging mismatch; injected build SHA into the site footer (`__BUILD_SHA__`).

## Unit 2 architecture

Unit 2 lives under `/ensembles`. Lessons and the lab share a capability registry, a population StandardScaler fitted on training rows only, and the experiment contract `unit2-experiment-v1`. Development thresholds are chosen on held-out `xval` rows after fitting only on `xfit`. See `docs/unit2-architecture.md`.
