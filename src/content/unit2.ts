/** Teaching order from the UI/UX lead. Change this list to reorder the course. */
export const UNIT2_ORDER = [
  "baselines-and-costs",
  "bagging",
  "random-forest",
  "adaboost",
  "gradient-boosting",
  "distances",
  "knn",
  "stacking",
  "money-and-honest-selection",
  "credit-risk-agent",
  "digits",
  "review-and-reproducibility",
] as const;

export type Unit2Slug = (typeof UNIT2_ORDER)[number];

export interface Unit2Chapter {
  slug: Unit2Slug;
  title: string;
  question: string;
  concept: string[];
  formula: string;
  reading: string;
  lab: string;
  checkpoint: { prompt: string; choices: string[]; answer: string; explain: string };
}

export const UNIT2_CHAPTERS: Record<Unit2Slug, Unit2Chapter> = {
  "baselines-and-costs": {
    slug: "baselines-and-costs",
    title: "Baselines and costs",
    question: "Why can a tree with train AUC 1.000 still have a high decision cost?",
    concept: [
      "The credit file has 30,000 clients and a 22.1% default rate. The notebook splits it 70/30 with seed 1: 21,000 train and 9,000 test.",
      "Approve everyone scores AUC 0.500. The unlimited tree's test AUC is 0.598, which is above that constant-score AUC. Ranking and decision cost are different questions: under NT$ 15,000 / 1,500, a poorly ranked tree can still cost more than a named policy such as approve-all.",
      "A missed defaulter costs NT$ 15,000. Refusing a good customer costs NT$ 1,500. Those prices are assumptions, and they make the two errors unequal.",
    ],
    formula: "\\text{cost} = 15000\\,FN + 1500\\,FP",
    reading: "AUC compares ranking. The later money decision uses these two costs, not a 0.50 cut-off.",
    lab: "/lab?dataset=credit&model=reference&tab=evaluate",
    checkpoint: {
      prompt: "Why can a tree with train AUC 1.000 still have a high decision cost?",
      choices: ["It memorised training rows, so its ranking and decision cost on new customers can both be poor", "AUC cannot be 1", "The test set has no defaulters", "A test AUC above 0.5 always beats approve-all on cost"],
      answer: "It memorised training rows, so its ranking and decision cost on new customers can both be poor",
      explain: "The unlimited tree's test AUC is 0.598, above the constant-score AUC of 0.5 and below logistic regression at 0.722. Cost needs the named 15,000 / 1,500 matrix, not the AUC column alone.",
    },
  },
  bagging: {
    slug: "bagging",
    title: "Bagging",
    question: "Why does averaging help only when the trees disagree?",
    concept: [
      "The shirt-shop product 0.5 × 0.3 × 0.1 = 0.015 is the chance that three independent shops all miss. It is an analogy for disagreement, not a derivation of majority-vote accuracy. Bagged trees are correlated: if each tree has variance σ² and pairwise correlation ρ, the average has variance σ²[ρ + (1−ρ)/B]. More trees shrink the second term and leave the correlated part.",
      "Bagging fits unlimited trees on bootstrap samples. The notebook sweeps 1, 2, 5, 10, 20, 50, 100 and 200 trees. With 200 trees, test AUC is 0.758.",
      "Three depth-2 bootstrap trees keep 13,288, 13,271 and 13,317 distinct customers of 21,000. The root is always PAY_1, but the next questions differ.",
    ],
    formula: "p(x) = \\frac{1}{B}\\sum_{b=1}^{B} p_b(x)",
    reading: "Each tree still memorises its own sample. The memorisation differs, so the average is stabler.",
    lab: "/lab?dataset=credit&model=bagging&tab=train&preset=credit-bagging-200",
    checkpoint: {
      prompt: "Why does averaging help only when the trees disagree?",
      choices: ["Identical trees repeat the same mistakes", "Averaging always raises train AUC", "Bootstrap samples are identical", "AUC ignores ranking"],
      answer: "Identical trees repeat the same mistakes",
      explain: "Independence is the point of the three-shops example.",
    },
  },
  "random-forest": {
    slug: "random-forest",
    title: "Random forest",
    question: "Why does impurity importance favour BILL_AMT columns?",
    concept: [
      "The notebook forest uses 300 trees, max_features sqrt, and oob_score on. Sqrt considers about 5 of 23 features at each split. Test AUC is 0.765. Out-of-bag accuracy is 0.816 and test accuracy is 0.817.",
      "The depth sweep uses depths 2, 3, 5, 8, 12, 20 and 40 for one tree and for a 200-tree forest. The single tree's best test depth is 5. The forest's best test depth is 12, labelled notebook, chosen on test.",
      "Impurity importance is computed on the training fit. Permutation importance shuffles test columns 5 times and scores ROC-AUC. PAY_1 loses 0.0688 AUC.",
    ],
    formula: "\\text{Gini} = 1 - \\sum_c p_c^2",
    reading: "Quote permutation importance for a business question. The exercise setting class_weight balanced is not the default forest.",
    lab: "/lab?dataset=credit&model=rf&tab=explain",
    checkpoint: {
      prompt: "Why does impurity importance favour BILL_AMT columns?",
      choices: ["They have many distinct values, so they get more chances to split", "They are the label", "Permutation importance is computed on training rows only", "Forests ignore PAY_1"],
      answer: "They have many distinct values, so they get more chances to split",
      explain: "Permutation importance ranks BILL_AMT1 much lower than impurity does.",
    },
  },
  adaboost: {
    slug: "adaboost",
    title: "AdaBoost",
    question: "What does the first stump ask, and how much say does it get?",
    concept: [
      "AdaBoost uses a depth-1 stump, 200 rounds, and the default learning rate 1.0. One stump scores test AUC 0.641. Two hundred stumps score 0.773.",
      "The first stump asks PAY_1 <= 1.5, with weighted error 0.179 and vote weight 1.52.",
    ],
    formula: "\\alpha = \\ln\\frac{1-\\varepsilon}{\\varepsilon}",
    reading: "Stumps cannot memorise, so train and test curves stay close. Later stumps get less weight.",
    lab: "/lab?dataset=credit&model=adaboost&tab=train",
    checkpoint: {
      prompt: "What is the first stump's question?",
      choices: ["PAY_1 <= 1.5", "LIMIT_BAL <= 145000", "AGE <= 30", "PAY_AMT1 <= 0"],
      answer: "PAY_1 <= 1.5",
      explain: "Its weighted error is 0.179 and its vote weight is 1.52.",
    },
  },
  "gradient-boosting": {
    slug: "gradient-boosting",
    title: "Gradient boosting: XGBoost and CatBoost",
    question: "Where does early stopping stop?",
    concept: [
      "XGBoost fits the gradient of the loss. The notebook uses learning_rate 0.05, max_depth 3, subsample 0.8, colsample_bytree 0.8, eval_metric auc, tree_method hist, and early_stopping_rounds 50. It stopped after 237 rounds; the best validation round was 187. Refit test AUC is 0.781. A 1,000-round run scores test AUC 0.774.",
      "The exercise learning rates are 0.3 and 0.01, and scale_pos_weight 3.5. CatBoost uses iterations 2000, learning_rate 0.03, depth 6, eval_metric AUC, early_stopping_rounds 100, use_best_model true, and native categories SEX, EDUCATION and MARRIAGE. Best iteration is 490 and test AUC is 0.782. CatBoost is precomputed on this site.",
      "Unit 1 teaches the same gradient-boosting idea on Bank Marketing: each tree fits the current mistakes, scaled by the learning rate.",
    ],
    formula: "F_m(x) = F_{m-1}(x) + \\eta\\, h_m(x)",
    reading: "Validation curves are labelled validation. The notebook helper called that second curve a test score.",
    lab: "/lab?dataset=credit&model=xgboost&tab=train",
    checkpoint: {
      prompt: "XGBoost early stopping watches which rows?",
      choices: ["A validation slice taken from the training half", "The test set", "The full 30,000 rows", "Only defaulters"],
      answer: "A validation slice taken from the training half",
      explain: "The notebook holds out 20% of the training rows for early stopping. Best round 187.",
    },
  },
  distances: {
    slug: "distances",
    title: "Distances",
    question: "Why does scaling change John's nearest neighbours?",
    concept: [
      "Raw Euclidean distance from John to Michael is 5.477. After dividing by each feature maximum, Andrea becomes nearest at 0.340.",
      "Michael versus John, scaled: Euclidean 0.500, Manhattan 0.526, Chebyshev 0.500, cosine similarity 0.945.",
      "On the mixed example, Hamming distances are A–B 0.5, A–C 1.0, B–C 0.5. Gower distances are 0.444, 1.0 and 0.556.",
    ],
    formula: "d_2(a,b)=\\sqrt{\\sum_j (a_j-b_j)^2}",
    reading: "Income dominates the raw distance because it is measured in thousands while age is not.",
    lab: "/lab?dataset=credit&model=knn&tab=explain",
    checkpoint: {
      prompt: "Why does scaling change John's nearest neighbours?",
      choices: ["Raw distance is dominated by the feature with the largest units", "Scaling changes the labels", "Cosine similarity ignores the lecture features", "k changes when features are scaled"],
      answer: "Raw distance is dominated by the feature with the largest units",
      explain: "After scaling, Andrea moves from fourth to first.",
    },
  },
  knn: {
    slug: "knn",
    title: "KNN on credit data",
    question: "Why is small k the complex end for KNN?",
    concept: [
      "Unscaled KNN with k=15 scores test AUC 0.648. After standardisation it scores 0.738. Defaults left unchanged: uniform weights, Minkowski p=2.",
      "The k sweep is 1, 3, 5, 11, 21, 51, 101, 201 and 501. The notebook chose k=201 by the best test AUC, 0.754. That choice is labelled notebook, chosen on test.",
      "Decision regions use k = 1, 21 and 201 on standardised AGE and LIMIT_BAL. Predicting 9,000 test customers took 0.516 seconds for KNN k=201, against 0.001 seconds for logistic regression.",
    ],
    formula: "\\hat{y}(x) = \\text{majority vote of the } k \\text{ nearest training rows}",
    reading: "Small-k training AUC is a resubstitution diagnostic. A large k smooths the neighbourhood; it predicts the base rate only when the neighbourhood effectively covers the reference sample.",
    lab: "/lab?dataset=credit&model=knn&tab=evaluate&preset=credit-knn-k",
    checkpoint: {
      prompt: "Why is small k the complex end for KNN?",
      choices: ["A small neighbourhood can follow individual training customers", "Small k stores more trees", "Small k ignores distance", "Small k always has higher test AUC"],
      answer: "A small neighbourhood can follow individual training customers",
      explain: "k=1 scores train AUC 0.999 and test AUC 0.602 in the notebook.",
    },
  },
  stacking: {
    slug: "stacking",
    title: "Stacking",
    question: "Why must the meta-model train on out-of-fold predictions?",
    concept: [
      "The base models are a 300-tree forest, XGBoost with 187 rounds, scaled logistic regression, and scaled KNN with k=51. The meta-model is logistic regression. cv is 5 and stack_method is predict_proba.",
      "That is 24 base fits plus the meta-model. Test AUC is 0.782. Coefficients: rf 1.34, xgb 3.83, logreg −0.33, knn 0.49. These are conditional logistic coefficients, not normalised trust percentages, and they can move across folds. The exercise turns passthrough on.",
    ],
    formula: "p = \\sigma(b + \\beta_{rf} p_{rf} + \\beta_{xgb} p_{xgb} + \\beta_{lr} p_{lr} + \\beta_{knn} p_{knn})",
    reading: "Stacking comes after every base model, including KNN with k=51.",
    lab: "/lab?dataset=credit&model=stacking&tab=explain",
    checkpoint: {
      prompt: "Why must the meta-model train on out-of-fold predictions?",
      choices: ["Otherwise it sees predictions from models that already trained on those rows", "Out-of-fold means the test set", "Stacking cannot use probabilities", "Five folds are required by AUC"],
      answer: "Otherwise it sees predictions from models that already trained on those rows",
      explain: "That leak makes the meta-model trust the base model that memorised hardest.",
    },
  },
  "money-and-honest-selection": {
    slug: "money-and-honest-selection",
    title: "Money and honest selection",
    question: "Why are all cheapest thresholds far below 0.5?",
    concept: [
      "Approving everyone costs NT$ 29,865,000 on the 9,000 test customers. Stacking's cheapest notebook threshold is 0.10, with cost NT$ 9,369,000. That threshold was chosen on the test set.",
      "The site shows that notebook choice beside a development choice. Settings and thresholds used for a claim about future customers must be picked without the test rows, then scored once.",
      "Versus logistic regression at its cheapest threshold, stacking saves NT$ 1,087,500, or 121 per application.",
    ],
    formula: "p > \\frac{1500}{15000+1500} \\approx 0.091",
    reading: "A miss costs ten times a false alarm, so the cheapest thresholds sit far below 0.5.",
    lab: "/lab?dataset=credit&model=stacking&tab=decide&preset=credit-money",
    checkpoint: {
      prompt: "Why are all cheapest thresholds far below 0.5?",
      choices: ["A missed default costs ten times a refused good customer", "AUC requires a threshold of 0.1", "The default rate is 50%", "NT$ costs cannot use 0.5"],
      answer: "A missed default costs ten times a refused good customer",
      explain: "The theoretical break-even is about 0.091. The notebook's 0.10 was chosen on test.",
    },
  },
  "credit-risk-agent": {
    slug: "credit-risk-agent",
    title: "Credit-risk agent",
    question: "Who chooses the threshold: the LLM or the tool?",
    concept: [
      "The tool assess_credit_risk uses the capstone stacking model and the frozen threshold 0.10 from the money chapter.",
      "The pays-on-time example scores p = 0.087 and approves. The behind-on-payments example scores p = 0.682 and refuses.",
      "The form is stricter than the notebook: every field has a type, range or enum check, and the server repeats those checks. The agent demo is scripted. The server does not call a language model.",
    ],
    formula: "\\text{refuse if } p \\ge 0.10",
    reading: "The scripted demo may fill the form. The tool scores the applicant and applies the frozen cut-off.",
    lab: "/ensembles/learn/credit-risk-agent",
    checkpoint: {
      prompt: "Who chooses the threshold?",
      choices: ["The tool, using the frozen threshold", "The language model, from the sentence", "The applicant", "A new threshold for every call"],
      answer: "The tool, using the frozen threshold",
      explain: "The LLM may fill the form. It does not score the applicant or pick the cut-off.",
    },
  },
  digits: {
    slug: "digits",
    title: "Handwritten digits",
    question: "Why does KNN prediction slow down as stored images grow?",
    concept: [
      "An image is a point in 784 dimensions. On the notebook split of 10,000 train and 2,000 test images, KNN with k=5 scores accuracy 0.952 and a 200-tree forest scores 0.955. The commonest digit scores 0.113.",
      "KNN compares a query with every stored image. A forest evaluates a fixed number of trees.",
    ],
    formula: "\\text{image} \\in \\mathbb{R}^{784}",
    reading: "The shipped file is that 12,000-image subset, not all 70,000 images.",
    lab: "/lab?dataset=digits&model=knn&tab=explain&preset=digits-knn-5",
    checkpoint: {
      prompt: "Why does KNN prediction slow down as stored images grow?",
      choices: ["Each query is compared with the stored training images", "KNN fits a new forest per query", "Digits have no labels", "Accuracy requires 70,000 images"],
      answer: "Each query is compared with the stored training images",
      explain: "The forest's prediction cost does not grow the same way.",
    },
  },
  "review-and-reproducibility": {
    slug: "review-and-reproducibility",
    title: "Review and reproducibility",
    question: "Which results depend on library versions?",
    concept: [
      "Bagging and forests can reduce variance; they do not create independent models, and a deep forest can still overfit while adding latency and memory. Boosting reduces bias and can overfit if it runs too long. KNN needs a declared metric and representation, and it pays at prediction time. Native categorical handling does not make CatBoost immune to leakage or a bad split.",
      "The five notebook exercises are on this chapter: balanced class weights, early stopping at learning rates 0.3 and 0.01, stacking passthrough, choosing k by 5-fold cross-validation, and a missed-default cost of NT$ 5,000.",
      "Notebook AUCs are quoted from the saved outputs. A different library version can move the third decimal. Credit data is CC BY 4.0. The MNIST subset follows the CC BY-SA 3.0 statement in the Keras dataset documentation.",
    ],
    formula: "\\text{choose settings on development rows, then score the test set once}",
    reading: "Live browser timings are not the notebook fit times.",
    lab: "/lab?dataset=credit&model=rf&tab=train",
    checkpoint: {
      prompt: "Where should k be chosen?",
      choices: ["On development or cross-validation rows", "On the test AUC, as the notebook did", "By the language model", "By the default rate alone"],
      answer: "On development or cross-validation rows",
      explain: "The notebook's k=201 is labelled chosen on test. The exercise asks for cross-validation.",
    },
  },
};

export const NOTEBOOK_BOARD = [
  ["Stacking (rf+xgb+logreg+knn)", "0.953", "0.782", "0.476"],
  ["CatBoost, 490 iterations", "0.826", "0.782", "0.472"],
  ["XGBoost, 187 rounds", "0.805", "0.781", "0.471"],
  ["AdaBoost, 200 stumps", "0.784", "0.773", "0.450"],
  ["Random forest, 300 trees", "1.000", "0.765", "0.481"],
  ["Bagging, 200 trees", "1.000", "0.758", "0.477"],
  ["KNN k=201, scaled", "0.769", "0.754", "0.373"],
  ["KNN k=15, scaled", "0.822", "0.738", "0.437"],
  ["Logistic regression", "0.725", "0.722", "0.365"],
  ["KNN k=15, unscaled", "0.747", "0.648", "0.174"],
  ["Tree, unlimited depth", "1.000", "0.598", "0.375"],
  ["Approve everyone", "0.500", "0.500", "0.000"],
];

export const MONEY_ROWS = [
  ["Stacking", "0.10", "9,369,000", "19,384,500"],
  ["XGBoost", "0.08", "9,421,500", "19,533,000"],
  ["CatBoost", "0.09", "9,511,500", "19,483,500"],
  ["KNN k=201", "0.08", "9,784,500", "22,531,500"],
  ["Random forest", "0.08", "9,825,000", "19,038,000"],
  ["Logistic regression", "0.03", "10,456,500", "22,942,500"],
];

export const BAGGING_CURVE = [
  [1, 0.856, 0.609],
  [2, 0.94, 0.659],
  [5, 0.991, 0.7],
  [10, 0.999, 0.726],
  [20, 1.0, 0.742],
  [50, 1.0, 0.753],
  [100, 1.0, 0.756],
  [200, 1.0, 0.758],
];

export const DEPTH_SWEEP = [
  [2, 0.694, 0.692, 0.769, 0.767],
  [3, 0.735, 0.729, 0.773, 0.769],
  [5, 0.765, 0.753, 0.784, 0.774],
  [8, 0.801, 0.739, 0.821, 0.778],
  [12, 0.871, 0.69, 0.911, 0.778],
  [20, 0.984, 0.587, 0.997, 0.769],
  [40, 1.0, 0.604, 1.0, 0.764],
];

export const IMPORTANCE_TOP = [
  ["PAY_1", 0.0999, 0.0688],
  ["LIMIT_BAL", 0.0597, 0.0224],
  ["PAY_2", 0.0464, 0.0131],
  ["BILL_AMT1", 0.0605, 0.0104],
  ["PAY_AMT1", 0.0513, 0.0068],
  ["PAY_3", 0.0251, 0.0051],
  ["PAY_4", 0.0244, 0.0043],
  ["PAY_AMT2", 0.0472, 0.003],
];

export const ADABOOST_STUMPS = [
  [1, "PAY_1 <= 1.5", 0.179, 1.52],
  [2, "PAY_AMT1 <= 1227.5", 0.41, 0.36],
  [3, "PAY_4 <= 1.0", 0.444, 0.23],
  [4, "PAY_1 <= 1.5", 0.441, 0.24],
  [5, "LIMIT_BAL <= 145000.0", 0.443, 0.23],
];

export const ADABOOST_AUC = [
  [1, 0.641],
  [2, 0.696],
  [5, 0.739],
  [20, 0.76],
  [50, 0.766],
  [200, 0.773],
];

export const KNN_CURVE = [
  [1, 0.999, 0.602],
  [3, 0.915, 0.677],
  [5, 0.878, 0.703],
  [11, 0.835, 0.733],
  [21, 0.811, 0.746],
  [51, 0.788, 0.751],
  [101, 0.778, 0.754],
  [201, 0.769, 0.754],
  [501, 0.76, 0.753],
];

export const PREDICT_COST = [
  ["Logistic regression", "0.001", "under 0.1"],
  ["Random forest, 300 trees", "0.073", "8.0"],
  ["XGBoost", "0.011", "1.0"],
  ["KNN k=201", "0.516", "57.0"],
];

export const UNIT2_EXERCISES = [
  {
    id: "u2-ex-1",
    prompt: "Refit the forest with class_weight balanced and XGBoost with scale_pos_weight 3.5. What moves: AUC, or F1 at 0.5?",
    choices: [
      "F1 at 0.5 can move while AUC, a ranking score, often barely moves",
      "AUC must jump by the class ratio",
      "Neither metric can change",
      "Only the default rate changes",
    ],
    answer: "F1 at 0.5 can move while AUC, a ranking score, often barely moves",
    explain: "Class weights change the 0.5 cut more than the ranking. The notebook leaves the refit as an exercise, so this page does not invent a fitted number.",
  },
  {
    id: "u2-ex-2",
    prompt: "At learning rates 0.3 and 0.01, where does early stopping stop?",
    choices: [
      "A larger learning rate usually stops after fewer rounds; 0.01 needs more rounds",
      "Both rates always stop at round 187",
      "Early stopping ignores the learning rate",
      "The test set chooses the round",
    ],
    answer: "A larger learning rate usually stops after fewer rounds; 0.01 needs more rounds",
    explain: "The notebook's 0.05 run stopped after 237 rounds, with best validation round 187. The exercise rates are left for the student to try; the site does not invent those stop points.",
  },
  {
    id: "u2-ex-3",
    prompt: "What does passthrough=True give the stacking meta-model?",
    choices: [
      "The raw features as well as the base-model probabilities",
      "The test labels",
      "A second random forest",
      "The frozen threshold",
    ],
    answer: "The raw features as well as the base-model probabilities",
    explain: "That can help the score and makes the meta-model harder to read, because coefficients then mix features and model probabilities.",
  },
  {
    id: "u2-ex-4",
    prompt: "Choose k with 5-fold cross-validation on the training half. Which rows may choose k?",
    choices: [
      "Training-half folds only; the test curve is not the chooser",
      "The test AUC curve, as the notebook did",
      "The language model",
      "The digit images",
    ],
    answer: "Training-half folds only; the test curve is not the chooser",
    explain: "The notebook's k=201 is labelled notebook, chosen on test. The lab shows a development choice beside it.",
  },
  {
    id: "u2-ex-5",
    prompt: "If a missed default costs NT$ 5,000 instead of NT$ 15,000, what happens to the thresholds?",
    choices: [
      "They move up, because a miss is no longer ten times a false alarm",
      "They stay at 0.10",
      "They all become 0.50",
      "AUC changes",
    ],
    answer: "They move up, because a miss is no longer ten times a false alarm",
    explain: "Break-even becomes 1500 / (5000 + 1500) ≈ 0.231. Who owns that cost is a bank decision, not a model output.",
  },
];

export const HYPERPARAMETERS = [
  ["Dummy", "strategy", "most_frequent"],
  ["Logistic regression", "scaler and max_iter", "StandardScaler, 5000"],
  ["Decision tree", "max_depth", "unlimited; sweep 2–40; bootstrap trees use 2"],
  ["Bagging", "n_estimators", "1, 2, 5, 10, 20, 50, 100, 200"],
  ["Bagging", "bootstrap, max_samples, bootstrap_features", "true, 1.0, false"],
  ["Bootstrap trees", "resample seed", "RandomState(0)"],
  ["Random forest", "n_estimators, max_features, oob_score", "300, sqrt, true"],
  ["Random forest", "max_depth sweep", "2, 3, 5, 8, 12, 20, 40 on 200 trees"],
  ["Random forest", "class_weight", "exercise: balanced"],
  ["Permutation importance", "scoring, n_repeats", "roc_auc, 5, on the test set"],
  ["AdaBoost", "base depth, n_estimators, learning_rate", "1, 200, 1.0"],
  ["XGBoost", "n_estimators, learning_rate, max_depth", "1000 max, refit 187, 0.05, 3"],
  ["XGBoost", "subsample, colsample_bytree, eval_metric", "0.8, 0.8, auc"],
  ["XGBoost", "early_stopping_rounds, tree_method", "50, hist"],
  ["XGBoost", "scale_pos_weight", "exercise: 3.5"],
  ["CatBoost", "iterations, learning_rate, depth", "2000, 0.03, 6"],
  ["CatBoost", "early_stopping_rounds, use_best_model", "100, true"],
  ["CatBoost", "cat_features", "SEX, EDUCATION, MARRIAGE"],
  ["Stacking", "base models", "RF 300, XGB 187, scaled LR, scaled KNN k=51"],
  ["Stacking", "cv, stack_method, passthrough", "5, predict_proba, exercise true"],
  ["KNN", "n_neighbors", "15; sweep through 501; regions 1, 21, 201; stacking 51; digits 5"],
  ["KNN", "weights, metric, p", "uniform, minkowski, 2"],
  ["Money", "COST_FN, COST_FP", "15000 and 1500; exercise 5000"],
  ["Agent tool", "model, threshold", "Stacking, 0.10"],
  ["All", "random_state", "1"],
];
