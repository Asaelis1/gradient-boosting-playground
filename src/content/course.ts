export interface ChapterMeta {
  id: string;
  num: string;
  title: string;
  question: string;
  path: string;
  labHref: string;
  labLabel: string;
}

export interface LensMeta {
  id: string;
  title: string;
  question: string;
}

export const CHAPTERS: ChapterMeta[] = [
  { id: "01", num: "1", title: "Business question", question: "Whom should we call, and at what probability?", path: "/learn/01", labHref: "/lab?tab=decide&preset=ch1-breakeven", labLabel: "Decide" },
  { id: "02", num: "2", title: "The data", question: "What is each column, and what may the model see?", path: "/learn/02", labHref: "/lab?tab=evaluate&preset=ch2-leak", labLabel: "Evaluate" },
  { id: "03", num: "3", title: "Preparing the data", question: "How do extremes and missing values change the inputs?", path: "/learn/03", labHref: "/lab?tab=train&preset=ch3-prep", labLabel: "Train" },
  { id: "04", num: "4", title: "Choosing features", question: "Which features carry information, and which only look useful?", path: "/learn/04", labHref: "/lab?tab=explain&preset=ch4-noise", labLabel: "Explain" },
  { id: "05", num: "5", title: "The method", question: "How does one tree become a boosted ensemble?", path: "/learn/05", labHref: "/lab?tab=explain&preset=ch5-step", labLabel: "Explain" },
  { id: "06", num: "6", title: "360° model view", question: "Can I trust this model, and what should it decide?", path: "/learn/06", labHref: "/lab?tab=evaluate&preset=ch6-chrono", labLabel: "Evaluate" },
  { id: "07", num: "7", title: "Lab", question: "What happens if I change this?", path: "/lab", labHref: "/lab", labLabel: "Lab" },
  { id: "08", num: "8", title: "Exercises", question: "Can I explain it myself?", path: "/exercises", labHref: "/lab", labLabel: "Lab" },
  { id: "09", num: "9", title: "Reproducibility", question: "Can someone else repeat this?", path: "/reproducibility", labHref: "/lab", labLabel: "Lab" },
];

export const LENSES: LensMeta[] = [
  { id: "validation", title: "Validation design", question: "Which rows chose the model, and which judged it?" },
  { id: "roc", title: "ROC / AUC and PR / AP", question: "Does it rank subscribers above others, and are they concentrated at the top?" },
  { id: "calibration", title: "Calibration", question: "Do predicted probabilities match observed frequencies?" },
  { id: "policy", title: "Threshold and policy", question: "Whom do we call, and what does it earn?" },
  { id: "surface", title: "2D / 3D probability surface", question: "How does predicted probability vary with two features?" },
  { id: "explanations", title: "Explanations", question: "Why did this customer get this score?" },
  { id: "regularization", title: "Regularization and stability", question: "What did α, λ and γ actually do?" },
  { id: "baselines", title: "Baselines comparison", question: "Is boosting better than something simpler?" },
  { id: "limitations", title: "Limitations and ethics", question: "Who might be harmed by the call list?" },
];

export const GLOSSARY: { term: string; def: string }[] = [
  { term: "AUC", def: "Area under the ROC curve: the chance a random subscriber is ranked above a random non-subscriber." },
  { term: "break-even", def: "The probability C/V at which a call’s expected value is zero." },
  { term: "calibration", def: "Agreement between predicted probabilities and observed frequencies." },
  { term: "call-all", def: "The policy that phones every customer, stored exactly rather than as a tiny threshold." },
  { term: "call-none", def: "The policy that phones nobody, stored exactly rather than as a threshold of 1." },
  { term: "chronological split", def: "Development rows come before test rows in campaign time." },
  { term: "duration", def: "Call length in seconds. Known only after the call, so it is leakage for a pre-call decision." },
  { term: "gain", def: "The regularized improvement from a split, after L1, L2 and the minimum-gain hurdle γ." },
  { term: "Hessian", def: "The curvature of the loss with respect to the score. For log-loss it equals p(1−p)." },
  { term: "leakage", def: "Using information that will not be known when the decision is made." },
  { term: "log-odds", def: "The score F(x). Probability is the sigmoid of that score." },
  { term: "OOF", def: "Out-of-fold predictions on development rows, used to choose a policy before touching the test set." },
  { term: "pdays", def: "Days since a previous contact. −1 means never contacted and is a sentinel, not a day count." },
  { term: "precision", def: "Among customers the policy calls, the share who subscribe." },
  { term: "recall", def: "Among subscribers, the share the policy calls." },
  { term: "residual", def: "The leftover error y − p, or for boosting the gradient p − y." },
  { term: "η", def: "Learning rate. Each tree’s leaf values are multiplied by η before they enter the ensemble." },
  { term: "α", def: "L1 penalty. It can set a weak leaf exactly to zero." },
  { term: "λ", def: "L2 penalty. It shrinks every leaf." },
  { term: "γ", def: "Minimum split gain. A split is kept only if its gain clears this hurdle." },
];

export interface Exercise {
  id: string;
  chapter: string;
  prompt: string;
  choices: string[];
  answer: string;
  explain: string;
  labHref: string;
}

export const EXERCISES: Exercise[] = [
  { id: "c1q1", chapter: "01", prompt: "If a call costs €4 and a deposit is worth €60, what is the break-even probability?", choices: ["0.067", "0.133", "0.50", "4"], answer: "0.067", explain: "Break-even is C/V = 4/60 ≈ 0.067. A cheaper call is worth making at a lower probability.", labHref: "/lab?tab=decide&preset=ch1-breakeven&cost=4&value=60" },
  { id: "c2q1", chapter: "02", prompt: "Why can duration raise AUC and still be useless for choosing whom to call?", choices: ["AUC ignores ranking", "Duration is known only after the call", "Duration is always missing", "AUC cannot exceed 0.9"], answer: "Duration is known only after the call", explain: "A pre-call policy cannot use a field that exists only after the phone is answered.", labHref: "/lab?tab=evaluate&preset=ch2-leak&duration=1" },
  { id: "c3q1", chapter: "03", prompt: "Why must winsorization caps be refitted inside each CV fold?", choices: ["Caps are decorative", "Otherwise validation rows leak into the fitted bounds", "Trees cannot split capped values", "The sample is too small"], answer: "Otherwise validation rows leak into the fitted bounds", explain: "Every learned statistic, including a percentile cap, must come from the training rows of that fold.", labHref: "/lab?tab=train&preset=ch3-prep" },
  { id: "c4q1", chapter: "04", prompt: "Why can a pure noise column receive splits when α = λ = γ = 0?", choices: ["Noise is correlated with year", "Unregularized trees will split on chance patterns", "The noise column is the label", "AUC requires every column"], answer: "Unregularized trees will split on chance patterns", explain: "With no L1, L2 or gain hurdle, a tree can spend splits on accidental structure in noise.", labHref: "/lab?tab=explain&preset=ch4-noise" },
  { id: "c5q1", chapter: "05", prompt: "For p = 0.9 and y = 1, what are g and h?", choices: ["g = 0.1, h = 0.09", "g = −0.1, h = 0.09", "g = 0.9, h = 0.25", "g = −0.1, h = 0.25"], answer: "g = −0.1, h = 0.09", explain: "g = p − y = 0.9 − 1 = −0.1. h = p(1−p) = 0.09, a modest curvature because p is already near 1.", labHref: "/lab?tab=explain&preset=ch5-step" },
  { id: "c6q1", chapter: "06", prompt: "A policy calls nobody. Which threshold, if any, represents it exactly?", choices: ["A threshold of 0.85", "A threshold of 1.00", "No threshold: it is its own policy", "The break-even threshold"], answer: "No threshold: it is its own policy", explain: "call-none is stored as its own policy. Rewriting it as 0.85 would call a customer whose probability is 0.99.", labHref: "/lab?tab=decide&preset=call-none" },
  { id: "c6q2", chapter: "06", prompt: "Why is Hindsight best (test) optimistic?", choices: ["It uses development labels only", "It chooses the policy after seeing the test labels", "It ignores profit", "It uses duration"], answer: "It chooses the policy after seeing the test labels", explain: "The test set is supposed to judge a frozen policy. Choosing on those same labels peeks at the exam.", labHref: "/lab?tab=decide&preset=ch6-chrono" },
  { id: "c7q1", chapter: "07", prompt: "Lower η and increase trees: what usually happens to the validation curve?", choices: ["It jumps in one step", "It usually rises more slowly and can keep improving later", "AUC becomes undefined", "The test set is discarded"], answer: "It usually rises more slowly and can keep improving later", explain: "A smaller learning rate takes smaller steps, so more trees are needed to reach a similar fit.", labHref: "/lab?tab=train&preset=defaults" },
];

export const NOTEBOOK_PARITY = [
  ["Call everyone", "13,564", "1,587", "−13,292", "−0.98"],
  ["Call nobody", "0", "0", "0", "0.00"],
  ["Threshold 0.50", "520", "358", "17,320", "1.28"],
  ["Threshold 0.15", "2,285", "990", "41,120", "3.03"],
  ["TunedThresholdClassifierCV (0.147)", "2,301", "990", "40,992", "3.02"],
];
