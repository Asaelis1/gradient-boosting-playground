import { useMemo, useState, type FormEvent, type ReactNode } from "react";
import { Link, Navigate, useNavigate, useParams } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";
import { CalibrationChart } from "../components/CalibrationChart";
import { Formula } from "../components/Formula";
import { Heatmap } from "../components/Heatmap";
import { ImportanceChart } from "../components/ImportanceChart";
import { PrChart } from "../components/PrChart";
import { RocChart } from "../components/RocChart";
import { CHAPTERS, EXERCISES, GLOSSARY, LENSES, NOTEBOOK_PARITY } from "../content/course";
import { euro, fmt, NumKnob, Toggle, useLab } from "../lab/LabProvider";
import { averagePrecision, brierScore, calibrationBins, evaluatePolicy, prCurve } from "../ml/metrics";

function Checkpoint({
  id,
  prompt,
  choices,
  answer,
  explain,
  onDone,
}: {
  id: string;
  prompt: string;
  choices: string[];
  answer: string;
  explain: string;
  onDone: () => void;
}) {
  const { progress, saveExercise } = useAuth();
  const saved = progress.exercises[id] ?? progress.chapters[id]?.checkpoint;
  const [choice, setChoice] = useState(saved?.choice ?? "");
  const revealed = Boolean(saved?.revealed);
  return (
    <section className="checkpoint" id="checkpoint">
      <h2>Checkpoint · predict, then reveal</h2>
      <p>{prompt}</p>
      <div className="choice-list">
        {choices.map((c) => (
          <label key={c} className={choice === c ? "choice on" : "choice"}>
            <input type="radio" name={id} checked={(revealed ? saved?.choice : choice) === c} onChange={() => setChoice(c)} disabled={revealed} />
            {c}
          </label>
        ))}
      </div>
      {!revealed ? (
        <button
          className="btn play"
          disabled={!choice}
          onClick={() => {
            saveExercise(id, { choice, revealed: true });
            onDone();
          }}
        >
          Commit answer
        </button>
      ) : (
        <div className="reveal">
          <strong>{saved?.choice === answer ? "Correct." : `Answer: ${answer}.`}</strong>
          <p>{explain}</p>
        </div>
      )}
    </section>
  );
}

function ChapterFrame({
  id,
  title,
  question,
  toc,
  children,
  prev,
  next,
}: {
  id: string;
  title: string;
  question: string;
  toc: { href: string; label: string }[];
  children: ReactNode;
  prev?: { to: string; label: string };
  next?: { to: string; label: string };
}) {
  const { progress } = useAuth();
  const doneCount = CHAPTERS.filter((c) => progress.chapters[c.id]?.done).length;
  return (
    <div className="course-layout">
      <aside className="chapter-rail">
        <p className="fine">Course · {doneCount} of 9 done</p>
        {CHAPTERS.map((c) => (
          <Link key={c.id} to={c.path} className={c.id === id ? "rail-link on" : "rail-link"}>
            {c.num} {c.title} {progress.chapters[c.id]?.done ? "✓" : ""}
          </Link>
        ))}
        <Link to="/glossary" className="rail-link">Glossary A–Z</Link>
      </aside>
      <article className="reading">
        <p className="crumb">Course › {title}</p>
        <h1>{title}</h1>
        <p className="question">{question}</p>
        {children}
        <nav className="prev-next">
          {prev ? <Link to={prev.to}>{prev.label}</Link> : <span />}
          {next ? <Link className="btn play" to={next.to}>{next.label}</Link> : <span />}
        </nav>
      </article>
      <aside className="toc">
        <h2>On this page</h2>
        {toc.map((item) => (
          <a key={item.href} href={item.href}>{item.label}</a>
        ))}
      </aside>
    </div>
  );
}

export function HomePage() {
  const lab = useLab<any>();
  const { progress, account } = useAuth();
  const done = CHAPTERS.filter((c) => progress.chapters[c.id]?.done).length;
  const next = CHAPTERS.find((c) => !progress.chapters[c.id]?.done) ?? CHAPTERS[0];
  return (
    <div className="home">
      <section className="hero">
        <div>
          <h1>Learn gradient boosting by running it</h1>
          <p>Nine chapters, one bank campaign, one live model you can step tree by tree.</p>
          <div className="hero-actions">
            <Link className="btn play" to={next.path}>Continue: {next.title} →</Link>
            <Link className="btn" to="/lab">Open the lab</Link>
            <Link className="btn" to="/ensembles">Unit 2 · Ensembles</Link>
          </div>
          <p className="fine">{account ? `Signed in as ${account.name}` : "Reading works signed out. Progress stays in this browser until you sign in."} · {done} / 9 chapters marked done</p>
        </div>
        <div className="card">
          <h2>Live preview</h2>
          {lab.fullData ? (
            <Heatmap rows={lab.activeRows} trainIdx={lab.split.trainIdx} testIdx={lab.split.testIdx} xAxis={lab.xAxis} yAxis={lab.yAxis} grid={lab.surfaceGrid} testResiduals={null} residualPending={false} residualBadge={null} view="probability" policy={lab.policy} />
          ) : (
            <p>Loading the campaign…</p>
          )}
        </div>
      </section>
      <div className="chapter-cards">
        {CHAPTERS.map((c) => (
          <Link key={c.id} to={c.path} className="card chapter-card">
            <strong>{c.num} · {c.title}</strong>
            <span>{c.question}</span>
            <small>{progress.chapters[c.id]?.done ? "done" : "not started"}</small>
          </Link>
        ))}
      </div>
    </div>
  );
}

function yearRates(rows: { year: number; y: number }[]) {
  const counts: Record<number, { n: number; pos: number }> = {};
  for (const r of rows) {
    counts[r.year] ??= { n: 0, pos: 0 };
    counts[r.year].n++;
    counts[r.year].pos += r.y;
  }
  return [2008, 2009, 2010].map((year) => ({
    year,
    n: counts[year]?.n ?? 0,
    rate: counts[year]?.n ? counts[year].pos / counts[year].n : 0,
  }));
}

export function ChapterPage() {
  const { id = "01" } = useParams();
  const lab = useLab<any>();
  const { markChapter } = useAuth();
  const chapter = CHAPTERS.find((c) => c.id === id);
  if (!chapter || id === "06" || id === "07" || id === "08" || id === "09") {
    if (id === "06") return <Navigate to="/learn/06/validation" replace />;
    if (id === "07") return <Navigate to="/lab" replace />;
    if (id === "08") return <Navigate to="/exercises" replace />;
    if (id === "09") return <Navigate to="/reproducibility" replace />;
    return <Navigate to="/" replace />;
  }
  const idx = CHAPTERS.findIndex((c) => c.id === id);
  const prev = CHAPTERS[idx - 1];
  const next = CHAPTERS[idx + 1];
  const rates = lab.activeRows.length ? yearRates(lab.activeRows) : [];
  const livePolicies = lab.yTest.length
    ? [
        { name: "Call all", policy: { kind: "call-all" as const } },
        { name: "Call none", policy: { kind: "call-none" as const } },
        { name: "Threshold 0.50", policy: { kind: "threshold" as const, value: 0.5 } },
        { name: "Break-even", policy: lab.breakEvenPolicy },
      ].map((row) => ({ ...row, ev: evaluatePolicy(lab.yTest, lab.testProb, row.policy, lab.callCost, lab.depositValue) }))
    : [];

  return (
    <ChapterFrame
      id={id}
      title={`Chapter ${chapter.num} · ${chapter.title}`}
      question={chapter.question}
      toc={[
        { href: "#concept", label: "Concept" },
        { href: "#formula", label: "Formula" },
        { href: "#try", label: "Try it" },
        { href: "#checkpoint", label: "Checkpoint" },
      ]}
      prev={prev ? { to: prev.path, label: `← Chapter ${prev.num} · ${prev.title}` } : undefined}
      next={next ? { to: next.path, label: `Chapter ${next.num} · ${next.title} →` } : undefined}
    >
      <section id="concept">
        <h2>Concept</h2>
        {id === "01" && (
          <>
            <p>Calling a customer with subscription probability p earns V if the customer subscribes and costs C either way. The call is worth making when its expected value is positive. A threshold of 0.50 is a classification habit, not a business rule.</p>
            <p>The notebook’s saved outputs on 13,564 test customers show the point: calling everyone loses money, and moving the threshold from 0.50 toward 0.15 raises profit without changing the model. The notebook prose and its saved outputs disagree in places; this course quotes the saved outputs.</p>
          </>
        )}
        {id === "02" && (
          <>
            <p>The source is the UCI Bank Marketing file: 45,211 phone calls from May 2008 to November 2010. The lab loads every row and lets you draw a stratified sample that keeps the subscriber rate and the original order.</p>
            <p>Duration is the length of the call. It is unknown until after the call, so a model that uses it cannot help the bank choose whom to dial. No evaluation trick catches that; only thinking about prediction time does.</p>
          </>
        )}
        {id === "03" && (
          <>
            <p>Preprocessing is part of the model. Caps, transforms and imputers must be fitted on training rows only, separately inside every cross-validation fold, then applied unchanged to validation and test rows.</p>
            <p>pdays = −1 means never contacted. It is a sentinel, not a day count, and it is not imputed as if it were a hidden number. A monotone transform does not change which rows fall on either side of a tree split.</p>
          </>
        )}
        {id === "04" && (
          <>
            <p>Features add information, not just columns. On the notebook’s full file, adding one-hot text columns is the largest honest jump. Adding duration produces a suspicious jump, because the model is seeing the future.</p>
            <p>A pure noise column can still receive splits when regularization is off. Importance is not causation, and unused columns are labelled as unused rather than hidden.</p>
          </>
        )}
        {id === "05" && (
          <>
            <p>The ensemble starts from the training base rate and adds one tree per round, scaled by the learning rate η. Each row contributes a gradient and a Hessian. The Hessian is the curvature of the loss with respect to the score.</p>
            <p>Where p is near 0 or 1 the loss is flat in the score and h is small. Where p is near 0.5 the curvature is largest, at most 0.25. Residuals beside a selected tree are those from before that tree, including the newest tree.</p>
          </>
        )}
      </section>
      <section id="formula">
        <h2>Formula</h2>
        {id === "01" && (
          <>
            <Formula tex={"p \\cdot V - C > 0 \\iff p > \\frac{C}{V} = \\frac{8}{60} \\approx 0.133"} />
            <p>Profit = V · TP − C · Calls. With the default €8 call and €60 deposit, break-even is about 0.133.</p>
          </>
        )}
        {id === "02" && <Formula tex={"\\text{base rate} = \\frac{\\#\\{y=1\\}}{n}"} />}
        {id === "03" && <Formula tex={"\\tilde{x} = \\operatorname{sign}(x)\\cdot\\log(1+|x|)"} />}
        {id === "04" && <Formula tex={"\\text{importance}(f) = \\sum_{\\text{splits on } f} \\text{gain}"} />}
        {id === "05" && (
          <>
            <Formula tex={"F_0 = \\log\\frac{\\bar p}{1-\\bar p},\\quad F_m(x)=F_{m-1}(x)+\\eta\\,h_m(x),\\quad p(x)=\\frac{1}{1+e^{-F(x)}}"} />
            <Formula tex={"g_i = p_i - y_i,\\quad h_i = p_i(1-p_i)"} />
            <Formula tex={"w_j^{*}=-\\frac{S_\\alpha(G_j)}{H_j+\\lambda},\\quad S_\\alpha(G)=\\operatorname{sign}(G)\\max(|G|-\\alpha,0)"} />
          </>
        )}
      </section>
      <section id="try" className="card">
        <h2>Try it</h2>
        {id === "01" && (
          <>
            <label className="stack">Call cost € <NumKnob ariaLabel="Chapter call cost" value={lab.callCost} min={0} max={200} step={1} onCommit={lab.setCallCost} /></label>
            <label className="stack">Deposit value € <NumKnob ariaLabel="Chapter deposit value" value={lab.depositValue} min={1} max={1000} step={5} onCommit={lab.setDepositValue} /></label>
            <p>Live break-even on the current test split: {lab.breakEvenPolicy.kind === "threshold" ? lab.breakEvenPolicy.value.toFixed(3) : lab.breakEvenPolicy.kind}. Grow trees in the lab if the table is still at zero trees.</p>
            <table className="data-table">
              <thead><tr><th>Policy</th><th>Calls</th><th>Won</th><th>Profit</th></tr></thead>
              <tbody>
                {livePolicies.map((row) => (
                  <tr key={row.name}><td>{row.name}</td><td>{row.ev.called}</td><td>{row.ev.tp}</td><td>{euro(row.ev.profit)}</td></tr>
                ))}
              </tbody>
            </table>
          </>
        )}
        {id === "02" && (
          <>
            <label className="stack">Sample size <NumKnob ariaLabel="Chapter sample size" value={lab.sampleSize} min={500} max={lab.fullData?.fullRows ?? 45211} step={100} integer onCommit={lab.setSampleSize} /></label>
            <Toggle label="+ duration (LEAK)" hint="Watch the lab ROC after you open it" leak checked={lab.toggles.durationLeak} onChange={(durationLeak: boolean) => lab.setToggles({ ...lab.toggles, durationLeak })} />
            <ul>
              {rates.map((r) => (
                <li key={r.year}>{r.year}: {r.n.toLocaleString()} rows, {(r.rate * 100).toFixed(1)}% subscribed</li>
              ))}
            </ul>
            <p className="fine">Active rows {lab.activeRows.length.toLocaleString()} · positive rate {(lab.activeSubscribeRate * 100).toFixed(2)}%</p>
          </>
        )}
        {id === "03" && (
          <>
            <div className="seg small">
              {(["none", "winsorize", "signed_log"] as const).map((mode) => (
                <button key={mode} type="button" className={lab.preprocess.extremeMode === mode ? "active" : ""} onClick={() => lab.setPreprocess({ ...lab.preprocess, extremeMode: mode })}>
                  {mode}
                </button>
              ))}
            </div>
            <div className="seg small">
              {(["native", "median", "iterative_sklearn"] as const).map((mode) => (
                <button key={mode} type="button" className={lab.preprocess.imputeMode === mode ? "active" : ""} onClick={() => lab.setPreprocess({ ...lab.preprocess, imputeMode: mode })}>
                  {mode}
                </button>
              ))}
            </div>
            <p className="fine">Current fit: {lab.preprocess.extremeMode} / {lab.preprocess.imputeMode}. Learned imputation loads Pyodide only when chosen.</p>
          </>
        )}
        {id === "04" && (
          <>
            <Toggle label="Numeric features" hint="age, balance, day, campaign, pdays, previous" checked={lab.toggles.numeric} onChange={(numeric: boolean) => lab.setToggles({ ...lab.toggles, numeric })} />
            <Toggle label="+ random_noise (demo)" hint="Independent of y" checked={lab.toggles.randomNoise} onChange={(randomNoise: boolean) => lab.setToggles({ ...lab.toggles, randomNoise })} />
            <ImportanceChart items={lab.importance} regStats={lab.regStats} trees={lab.metrics.trees} />
          </>
        )}
        {id === "05" && (
          <>
            <button className="btn play" onClick={lab.stepOnce} disabled={!lab.ready}>Step +1 tree</button>
            <p>Trees grown: {lab.metrics.trees}. Test AUC {fmt(lab.metrics.testAuc)}.</p>
            <p className="fine">Open the lab’s Explain tab to scrub the round and read this step’s live G, H, α, λ and γ.</p>
          </>
        )}
        <p><Link to={chapter.labHref}>Open in lab · {chapter.labLabel}</Link></p>
      </section>
      <Checkpoint
        id={`ch${id}`}
        prompt={EXERCISES.find((e) => e.chapter === id)?.prompt ?? chapter.question}
        choices={EXERCISES.find((e) => e.chapter === id)?.choices ?? ["Yes", "No"]}
        answer={EXERCISES.find((e) => e.chapter === id)?.answer ?? "Yes"}
        explain={EXERCISES.find((e) => e.chapter === id)?.explain ?? ""}
        onDone={() => markChapter(id)}
      />
    </ChapterFrame>
  );
}

export function ChapterSixPage() {
  const { lens = "validation" } = useParams();
  const lab = useLab<any>();
  const { markChapter } = useAuth();
  const meta = LENSES.find((l) => l.id === lens) ?? LENSES[0];
  const pr = useMemo(() => prCurve(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const ap = useMemo(() => averagePrecision(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const bins = useMemo(() => calibrationBins(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const brier = useMemo(() => brierScore(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const lensIndex = LENSES.findIndex((l) => l.id === meta.id);
  const prevLens = LENSES[lensIndex - 1];
  const nextLens = LENSES[lensIndex + 1];

  return (
    <ChapterFrame
      id="06"
      title={`Chapter 6 · ${meta.title}`}
      question={meta.question}
      toc={LENSES.map((l) => ({ href: `/learn/06/${l.id}`, label: l.title }))}
      prev={prevLens ? { to: `/learn/06/${prevLens.id}`, label: `← ${prevLens.title}` } : { to: "/learn/05", label: "← Chapter 5 · The method" }}
      next={nextLens ? { to: `/learn/06/${nextLens.id}`, label: `${nextLens.title} →` } : { to: "/lab", label: "Chapter 7 · Lab →" }}
    >
      <nav className="lens-nav">
        {LENSES.map((l) => (
          <Link key={l.id} to={`/learn/06/${l.id}`} className={l.id === meta.id ? "chip on" : "chip"}>{l.title}</Link>
        ))}
      </nav>
      <section id="concept">
        <h2>Concept</h2>
        {meta.id === "validation" && <p>This chapter opens on the chronological split: train on earlier calls and judge the model on later ones. The honest order is split off the test set, choose the threshold on development data, freeze the model and the policy, then evaluate on the test set once.</p>}
        {meta.id === "roc" && <p>ROC-AUC asks whether subscribers are ranked above non-subscribers. Precision–recall asks whether subscribers are concentrated at the top of the call list. On this imbalanced campaign the second question is closer to the decision.</p>}
        {meta.id === "calibration" && <p>A ranking can be useful even when the probabilities are off. Calibration asks whether a predicted 0.20 behaves like a 20% subscription rate. The chronological split can shift those frequencies between development and test.</p>}
        {meta.id === "policy" && <p>A policy is call-none, call-all, or a threshold t stored at full precision. Hindsight best on the test labels stays labelled as optimistic.</p>}
        {meta.id === "surface" && <p>The surface is a prediction surface, not a causal effect. X and Y are selectable features; colour and height are predicted probability on a fixed 0–1 scale.</p>}
        {meta.id === "explanations" && <p>The waterfall writes one customer’s score as the base log-odds plus each tree’s contribution. The surrogate tree is a compact stand-in for the ensemble, not the ensemble itself.</p>}
        {meta.id === "regularization" && <p>L2 shrinks every leaf. L1 can set a weak leaf to zero. γ refuses a split whose gain is too small. A result that collapses under another seed is not yet a finding.</p>}
        {meta.id === "baselines" && <p>Boosting has to earn its complexity against logistic regression and a single tree on the same split, the same folds, and the same fold-local preprocessing.</p>}
        {meta.id === "limitations" && (
          <ul>
            <li>Profit uses illustrative costs; real campaign value depends on margin, capacity and customer experience.</li>
            <li>Age and job drive predictions, so a call policy can favour some groups.</li>
            <li>The data has no customer identifier, so repeated customers cannot be ruled out.</li>
            <li>A model trained on 2008–2010 may not carry to a later year.</li>
          </ul>
        )}
      </section>
      <section id="try" className="card">
        <h2>Try it</h2>
        {meta.id === "validation" && (
          <>
            <div className="seg small">
              <button type="button" className={lab.hyper.splitMode === "chronological" ? "active" : ""} onClick={() => lab.setHyper({ ...lab.hyper, splitMode: "chronological" })}>Chronological</button>
              <button type="button" className={lab.hyper.splitMode === "stratified" ? "active" : ""} onClick={() => lab.setHyper({ ...lab.hyper, splitMode: "stratified" })}>Stratified random</button>
            </div>
            <p>Dev positive rate {(lab.devPosRate * 100).toFixed(1)}% · test positive rate {(lab.testPosRate * 100).toFixed(1)}% · {lab.nTrain} dev / {lab.nTest} test.</p>
          </>
        )}
        {meta.id === "roc" && (
          <>
            <RocChart train={lab.roc.train} test={lab.roc.test} trainAuc={lab.metrics.trainAuc} testAuc={lab.metrics.testAuc} operating={lab.roc.operating} policy={lab.policy} />
            <PrChart points={pr} ap={ap} baseline={lab.yTest.length ? lab.testPos / lab.yTest.length : 0} rows={lab.yTest.length} />
          </>
        )}
        {meta.id === "calibration" && <CalibrationChart bins={bins} brier={brier} rows={lab.yTest.length} />}
        {meta.id === "policy" && <p>Live test profit {euro(lab.profit.live.profit)} · calls {lab.profit.live.called} · policy source {lab.policySource}.</p>}
        {meta.id === "surface" && lab.fullData && (
          <Heatmap rows={lab.activeRows} trainIdx={lab.split.trainIdx} testIdx={lab.split.testIdx} xAxis={lab.xAxis} yAxis={lab.yAxis} grid={lab.surfaceGrid} testResiduals={null} residualPending={false} residualBadge={null} view="probability" policy={lab.policy} />
        )}
        {meta.id === "explanations" && <p>Selected customer probability {lab.customerMath ? lab.customerMath.probability.toFixed(3) : "grows after the first tree"}.</p>}
        {meta.id === "regularization" && <ImportanceChart items={lab.importance} regStats={lab.regStats} trees={lab.metrics.trees} />}
        {meta.id === "baselines" && <p>GBDT test AUC {fmt(lab.metrics.testAuc)}. Open the lab Evaluate tab for the logistic and single-tree rows on this same split.</p>}
        {meta.id === "limitations" && <p>These limits stay visible beside the metrics. A high AUC does not answer who is called.</p>}
        <p><Link to="/lab?tab=evaluate&preset=ch6-chrono">Open in lab</Link></p>
      </section>
      <Checkpoint
        id={`lens-${meta.id}`}
        prompt={meta.question}
        choices={["Yes, after checking this lens on the current split", "No, one metric is enough", "Only if duration is included"]}
        answer="Yes, after checking this lens on the current split"
        explain="No single metric certifies a model. This lens answers one question; the others still have to be asked."
        onDone={() => markChapter("06")}
      />
    </ChapterFrame>
  );
}

export function ExercisesPage() {
  const { progress } = useAuth();
  const answered = EXERCISES.filter((e) => progress.exercises[e.id]?.revealed).length;
  return (
    <div className="course-layout">
      <aside className="chapter-rail">
        <p>Score {answered} / {EXERCISES.length}</p>
        {EXERCISES.map((e) => (
          <a key={e.id} href={`#${e.id}`} className="rail-link">{e.chapter} · {e.id}</a>
        ))}
      </aside>
      <article className="reading">
        <h1>Chapter 8 · Exercises</h1>
        {EXERCISES.map((ex) => (
          <div key={ex.id} id={ex.id}>
            <Checkpoint id={ex.id} prompt={ex.prompt} choices={ex.choices} answer={ex.answer} explain={ex.explain} onDone={() => undefined} />
            <p><Link to={ex.labHref}>Try in lab</Link></p>
          </div>
        ))}
      </article>
    </div>
  );
}

export function GlossaryPage() {
  return (
    <article className="reading solo">
      <h1>Glossary</h1>
      <dl className="glossary">
        {GLOSSARY.map((g) => (
          <div key={g.term} id={g.term}>
            <dt>{g.term}</dt>
            <dd>{g.def}</dd>
          </div>
        ))}
      </dl>
    </article>
  );
}

export function ReproducibilityPage() {
  const lab = useLab<any>();
  const exportRun = () => {
    const payload = {
      build: typeof __BUILD_SHA__ === "string" ? __BUILD_SHA__ : "dev",
      sampleSize: lab.sampleSize,
      split: lab.hyper.splitMode,
      trainRatio: lab.hyper.trainRatio,
      toggles: lab.toggles,
      hyper: lab.hyper,
      preprocess: lab.preprocess,
      policy: lab.policy,
      trees: lab.metrics.trees,
      testAuc: lab.metrics.testAuc,
      profit: lab.profit.live.profit,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "gb-run.json";
    a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <article className="reading solo">
      <h1>Chapter 9 · Reproducibility</h1>
      <p>A result is repeatable when the data version, sample, split, preprocessing, hyperparameters, policy and build are written down. The browser engine is a custom histogram GBDT. The notebook uses scikit-learn’s HistGradientBoostingClassifier. They are different implementations.</p>
      <p>Build: <code>{__BUILD_SHA__}</code></p>
      <button className="btn play" onClick={exportRun}>Export current run</button>
      <h2>Notebook parity · saved test-half policies</h2>
      <p>These figures are the lecturer notebook’s saved outputs on 13,564 test customers, not a live rerun of that notebook.</p>
      <table className="data-table">
        <thead><tr><th>Policy</th><th>Calls</th><th>Won</th><th>Profit €</th><th>€ / customer</th></tr></thead>
        <tbody>
          {NOTEBOOK_PARITY.map((row) => (
            <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>
          ))}
        </tbody>
      </table>
      <p>The notebook prose says the tuned threshold was about 0.13 and that 601 calls were made at 0.50. The saved outputs say 0.150 and 520. Quote the saved outputs.</p>
    </article>
  );
}

export function AuthPage({ mode }: { mode: "in" | "up" }) {
  const auth = useAuth();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      if (mode === "up") await auth.signUp(name, email, password);
      else await auth.signIn(email, password);
      navigate("/");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };
  return (
    <form className="auth-card card" onSubmit={onSubmit}>
      <h1>{mode === "up" ? "Create a student account" : "Sign in"}</h1>
      <p>Only name, email and password are collected. The password is checked on the server and is never stored in this browser. Signed-out progress is merged into the account on sign-in.</p>
      {mode === "up" && (
        <label className="stack">Name <input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" required /></label>
      )}
      <label className="stack">Email <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" required /></label>
      <label className="stack">Password <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete={mode === "up" ? "new-password" : "current-password"} required minLength={8} /></label>
      {error && <p className="boot-error">{error}</p>}
      <button className="btn play" type="submit">{mode === "up" ? "Sign up" : "Sign in"}</button>
      <p>{mode === "up" ? <Link to="/sign-in">Already have an account?</Link> : <Link to="/sign-up">Create an account</Link>}</p>
    </form>
  );
}
