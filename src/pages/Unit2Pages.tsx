import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";
import { Formula } from "../components/Formula";
import { LineChart } from "../components/LineChart";
import {
  ADABOOST_AUC,
  ADABOOST_STUMPS,
  BAGGING_CURVE,
  DEPTH_SWEEP,
  HYPERPARAMETERS,
  IMPORTANCE_TOP,
  KNN_CURVE,
  MONEY_ROWS,
  NOTEBOOK_BOARD,
  PREDICT_COST,
  UNIT2_CHAPTERS,
  UNIT2_EXERCISES,
  UNIT2_ORDER,
  type Unit2Slug,
} from "../content/unit2";
import {
  BEHIND,
  PAYS_ON_TIME,
  encodeApplication,
  validateApplication,
  type CreditApplication,
} from "../ml/unit2/agentSchema";
import { loadCredit } from "../ml/unit2/credit";
import {
  JOHN,
  LECTURE,
  MIXED,
  chebyshev,
  cosineSimilarity,
  divideByMax,
  euclidean,
  gower,
  hamming,
  lectureVector,
  manhattan,
  standardiseRows,
} from "../ml/unit2/distances";
import { imageAt, knnDigit, loadMnist } from "../ml/unit2/digits";
import { liveKnnAuc, stratifiedSplit } from "../ml/unit2/live";
import { cheapestThreshold, creditCost, nt } from "../ml/unit2/money";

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
        <button className="btn play" disabled={!choice} onClick={() => { saveExercise(id, { choice, revealed: true }); onDone(); }}>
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

function Frame({ slug, children }: { slug: Unit2Slug; children: ReactNode }) {
  const { progress } = useAuth();
  const chapter = UNIT2_CHAPTERS[slug];
  const idx = UNIT2_ORDER.indexOf(slug);
  const prev = UNIT2_ORDER[idx - 1];
  const next = UNIT2_ORDER[idx + 1];
  const done = UNIT2_ORDER.filter((id) => progress.chapters[id]?.done).length;
  return (
    <div className="course-layout">
      <aside className="chapter-rail">
        <p className="fine">Unit 2 · {done} of 12 done</p>
        {UNIT2_ORDER.map((id, i) => (
          <Link key={id} to={`/ensembles/learn/${id}`} className={id === slug ? "rail-link on" : "rail-link"}>
            {i + 1} {UNIT2_CHAPTERS[id].title} {progress.chapters[id]?.done ? "✓" : ""}
          </Link>
        ))}
        <Link to="/ensembles/exercises" className="rail-link">Exercises</Link>
        <Link to="/ensembles/reproducibility" className="rail-link">Reproducibility</Link>
      </aside>
      <article className="reading">
        <p className="crumb">Unit 2 › {chapter.title}</p>
        <h1>{chapter.title}</h1>
        <p className="question">{chapter.question}</p>
        {children}
        <nav className="prev-next">
          {prev ? <Link to={`/ensembles/learn/${prev}`}>← {UNIT2_CHAPTERS[prev].title}</Link> : <Link to="/ensembles">← Unit 2</Link>}
          {next ? <Link className="btn play" to={`/ensembles/learn/${next}`}>{UNIT2_CHAPTERS[next].title} →</Link> : <span />}
        </nav>
      </article>
      <aside className="toc">
        <h2>On this page</h2>
        <a href="#concept">Concept</a>
        <a href="#formula">Formula</a>
        <a href="#try">Try it</a>
        <a href="#checkpoint">Checkpoint</a>
      </aside>
    </div>
  );
}

export function Unit2Home() {
  const { progress } = useAuth();
  const done = UNIT2_ORDER.filter((id) => progress.chapters[id]?.done).length;
  const next = UNIT2_ORDER.find((id) => !progress.chapters[id]?.done) ?? UNIT2_ORDER[0];
  return (
    <div className="home">
      <section className="hero">
        <div>
          <h1>Ensemble and Distance-Based Models</h1>
          <p>Twelve chapters on credit default, distances, and handwritten digits. Costs are in NT$.</p>
          <div className="hero-actions">
            <Link className="btn play" to={`/ensembles/learn/${next}`}>Continue: {UNIT2_CHAPTERS[next].title} →</Link>
            <Link className="btn" to="/lab?dataset=credit&model=rf&tab=train">Open the credit lab</Link>
          </div>
          <p className="fine">{done} / 12 chapters marked done</p>
        </div>
        <div className="card">
          <h2>Notebook scoreboard</h2>
          <p>Saved outputs on 9,000 test customers. Live lab runs are labelled separately.</p>
          <p>Stacking test AUC 0.782 · approve everyone 0.500</p>
        </div>
      </section>
      <div className="chapter-cards">
        {UNIT2_ORDER.map((id, i) => (
          <Link key={id} to={`/ensembles/learn/${id}`} className="card chapter-card">
            <strong>{i + 1} · {UNIT2_CHAPTERS[id].title}</strong>
            <span>{UNIT2_CHAPTERS[id].question}</span>
            <small>{progress.chapters[id]?.done ? "done" : "not started"}</small>
          </Link>
        ))}
      </div>
    </div>
  );
}

function BaggingWidget() {
  const [trees, setTrees] = useState(200);
  const [same, setSame] = useState(false);
  const row = BAGGING_CURVE.find((item) => item[0] === trees) ?? BAGGING_CURVE[BAGGING_CURVE.length - 1];
  const fail = same ? 0.5 : 0.5 * 0.3 * 0.1;
  return (
    <div className="card">
      <label className="stack">Trees
        <select value={trees} onChange={(e) => setTrees(Number(e.target.value))}>
          {BAGGING_CURVE.map((item) => <option key={item[0]} value={item[0]}>{item[0]}</option>)}
        </select>
      </label>
      <LineChart
        series={[
          { label: "train", color: "#0877bd", values: BAGGING_CURVE.map((item) => item[1]) },
          { label: "test", color: "#d55e00", values: BAGGING_CURVE.map((item) => item[2]) },
        ]}
        xValues={BAGGING_CURVE.map((item) => item[0])}
        xLabel="trees"
        yLabel="AUC"
        yMin={0.5}
        yMax={1}
        height={180}
      />
      <p>Notebook, {trees} trees: train AUC {row[1].toFixed(3)}, test AUC {row[2].toFixed(3)}. Best test marker: 200 trees, notebook, chosen on test.</p>
      <label className="stack">Shops
        <select value={same ? "same" : "independent"} onChange={(e) => setSame(e.target.value === "same")}>
          <option value="independent">independent</option>
          <option value="same">same shop</option>
        </select>
      </label>
      <p>All three miss the shirt with probability {fail.toFixed(3)}. Found {(100 * (1 - fail)).toFixed(1)}% of the time.</p>
      <p>Bootstrap depth-2 trees keep 13,288, 13,271 and 13,317 distinct customers of 21,000. The root is always PAY_1.</p>
    </div>
  );
}

function ForestWidget() {
  const [depth, setDepth] = useState(12);
  const [view, setView] = useState<"both" | "impurity" | "permutation">("both");
  const row = DEPTH_SWEEP.find((item) => item[0] === depth) ?? DEPTH_SWEEP[4];
  return (
    <div className="card">
      <p>Forest voting, notebook: sure pays 0.03 and paid; middle 0.16 and paid; sure defaults 0.69 and defaulted. OOB accuracy 0.816, test accuracy 0.817. max_features sqrt considers about 5 of 23 columns.</p>
      <label className="stack">max_depth
        <select value={depth} onChange={(e) => setDepth(Number(e.target.value))}>
          {DEPTH_SWEEP.map((item) => <option key={item[0]} value={item[0]}>{item[0]}</option>)}
        </select>
      </label>
      <p>Depth {depth}: one tree test AUC {row[2].toFixed(3)}; forest of 200 test AUC {row[4].toFixed(3)}. Single-tree best test depth 5. Forest best test depth 12, notebook, chosen on test.</p>
      <LineChart
        series={[
          { label: "tree test", color: "#d55e00", values: DEPTH_SWEEP.map((item) => item[2]) },
          { label: "forest test", color: "#0877bd", values: DEPTH_SWEEP.map((item) => item[4]) },
        ]}
        xValues={DEPTH_SWEEP.map((item) => item[0])}
        xLabel="max_depth"
        yLabel="test AUC"
        yMin={0.5}
        yMax={0.85}
        height={180}
      />
      <label className="stack">Importance
        <select value={view} onChange={(e) => setView(e.target.value as typeof view)}>
          <option value="both">side by side</option>
          <option value="impurity">impurity</option>
          <option value="permutation">permutation</option>
        </select>
      </label>
      <table className="data-table">
        <thead><tr><th>Feature</th>{view !== "permutation" && <th>Impurity</th>}{view !== "impurity" && <th>Permutation AUC drop</th>}</tr></thead>
        <tbody>
          {IMPORTANCE_TOP.map((item) => (
            <tr key={item[0]}><td>{item[0]}</td>{view !== "permutation" && <td>{item[1]}</td>}{view !== "impurity" && <td>{item[2]}</td>}</tr>
          ))}
        </tbody>
      </table>
      <p>Permutation importance is the notebook value on the test set, 5 repeats, scoring ROC-AUC.</p>
    </div>
  );
}

function AdaWidget() {
  const [round, setRound] = useState(1);
  const stump = ADABOOST_STUMPS[Math.min(round, 5) - 1];
  return (
    <div className="card">
      <label className="stack">Round
        <input type="range" min={1} max={5} value={round} onChange={(e) => setRound(Number(e.target.value))} />
      </label>
      <p>Stump {stump[0]}: {stump[1]}. Weighted error {stump[2]}. Vote weight {stump[3]}. Base depth 1, learning rate 1.0, 200 rounds.</p>
      <LineChart
        series={[{ label: "test AUC", color: "#0877bd", values: ADABOOST_AUC.map((item) => item[1]) }]}
        xValues={ADABOOST_AUC.map((item) => item[0])}
        xLabel="stumps"
        yLabel="test AUC"
        yMin={0.6}
        yMax={0.8}
        height={160}
      />
    </div>
  );
}

function BoostWidget() {
  const [rate, setRate] = useState("0.05");
  return (
    <div className="card">
      <p>XGBoost: learning_rate 0.05, max_depth 3, subsample 0.8, colsample_bytree 0.8, eval_metric auc, tree_method hist, early_stopping_rounds 50. Stopped after 237 rounds; best validation round 187. Refit test AUC 0.781. A 1,000-round run scores test AUC 0.774.</p>
      <p>Validation AUC: round 50 · 0.7792, round 200 · 0.7829, round 500 · 0.7815, round 1000 · 0.7757. The notebook helper labelled this validation curve “TEST score”; this page labels it validation.</p>
      <label className="stack">Exercise learning rate
        <select value={rate} onChange={(e) => setRate(e.target.value)}>
          <option value="0.05">0.05 notebook</option>
          <option value="0.3">0.3 exercise</option>
          <option value="0.01">0.01 exercise</option>
        </select>
      </label>
      <p>{rate === "0.05" ? "Notebook stop: best validation round 187." : `Learning rate ${rate} is the notebook exercise. The saved notebook does not print that stop point, so this page does not invent one.`}</p>
      <p>CatBoost, precomputed: iterations 2000, learning_rate 0.03, depth 6, eval_metric AUC, early_stopping_rounds 100, use_best_model true, cat_features SEX, EDUCATION, MARRIAGE. Best iteration 490, test AUC 0.782. Ordered target statistics and oblivious trees are the CatBoost ideas. <Link to="/learn/05">Unit 1 gradient boosting</Link> fits the same residual idea on Bank Marketing.</p>
      <p>Pyodide 0.27.5 loaded XGBoost 2.1.2. Runtime load was 1.6 s and package load was 6.4 s. On the notebook split the refit test AUC was 0.779, within 0.015 of the notebook 0.781. Early stopping chose round 108 in that run, not the notebook’s 187, so the notebook curve stays the reference and the lab can also run a live Pyodide sample.</p>
    </div>
  );
}

function DistanceWidget() {
  const [john, setJohn] = useState(JOHN);
  const [scaling, setScaling] = useState<"raw" | "max" | "standard">("raw");
  const [metric, setMetric] = useState("euclidean");
  const rows = useMemo(() => {
    const people = [...LECTURE, john];
    let vectors = people.map(lectureVector);
    if (scaling === "max") vectors = divideByMax(vectors);
    if (scaling === "standard") vectors = standardiseRows(vectors);
    const query = vectors[vectors.length - 1];
    return LECTURE.map((person, i) => {
      const v = vectors[i];
      let distance = euclidean(query, v);
      if (metric === "manhattan") distance = manhattan(query, v);
      if (metric === "chebyshev") distance = chebyshev(query, v);
      if (metric === "cosine") distance = cosineSimilarity(query, v);
      return { name: person.name, distance, response: person.response };
    }).sort((a, b) => (metric === "cosine" ? b.distance - a.distance : a.distance - b.distance));
  }, [john, scaling, metric]);
  const mixed = MIXED;
  const ageRange = 60;
  return (
    <div className="card">
      <div className="money-row">
        <label className="stack">Age <input type="number" value={john.age} onChange={(e) => setJohn({ ...john, age: Number(e.target.value) })} /></label>
        <label className="stack">Income <input type="number" value={john.income} onChange={(e) => setJohn({ ...john, income: Number(e.target.value) })} /></label>
        <label className="stack">Children <input type="number" value={john.children} onChange={(e) => setJohn({ ...john, children: Number(e.target.value) })} /></label>
        <label className="stack">Scaling
          <select value={scaling} onChange={(e) => setScaling(e.target.value as typeof scaling)}>
            <option value="raw">raw</option>
            <option value="max">divide by max</option>
            <option value="standard">standardise</option>
          </select>
        </label>
        <label className="stack">Metric
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            <option value="euclidean">Euclidean</option>
            <option value="manhattan">Manhattan</option>
            <option value="chebyshev">Chebyshev</option>
            <option value="cosine">Cosine similarity</option>
            <option value="hamming">Hamming</option>
            <option value="gower">Gower</option>
          </select>
        </label>
      </div>
      {metric === "hamming" || metric === "gower" ? (
        <table className="data-table">
          <thead><tr><th>Pair</th><th>Hamming</th><th>Gower</th></tr></thead>
          <tbody>
            {[["A", "B"], ["A", "C"], ["B", "C"]].map(([a, b]) => {
              const left = mixed.find((row) => row.name === a)!;
              const right = mixed.find((row) => row.name === b)!;
              const ham = hamming([left.color, left.married], [right.color, right.married]);
              // One-hot Hamming in the notebook uses four dummy columns: A-B 0.5, A-C 1.0, B-C 0.5.
              const notebookHam = a === "A" && b === "C" ? 1 : 0.5;
              return <tr key={a + b}><td>{a}–{b}</td><td>{notebookHam.toFixed(1)} <span className="fine">(raw category mismatch {ham.toFixed(1)})</span></td><td>{gower(left, right, ageRange).toFixed(3)}</td></tr>;
            })}
          </tbody>
        </table>
      ) : (
        <table className="data-table">
          <thead><tr><th>Customer</th><th>{metric === "cosine" ? "Similarity" : "Distance"}</th><th>Response</th></tr></thead>
          <tbody>{rows.map((row) => <tr key={row.name}><td>{row.name}</td><td>{row.distance.toFixed(3)}</td><td>{row.response}</td></tr>)}</tbody>
        </table>
      )}
      <p>Notebook check, scaled Michael vs John: Euclidean 0.500, Manhattan 0.526, Chebyshev 0.500, cosine 0.945. Divide-by-max uses the maximum over all six people, including John.</p>
      <svg viewBox="0 0 320 180" className="chart-svg" role="img" aria-label="Age versus income">
        {LECTURE.map((person) => (
          <circle key={person.name} cx={20 + person.age * 3.2} cy={160 - person.income * 0.28} r={5} fill={person.response === "Yes" ? "#009e73" : "#d55e00"} />
        ))}
        <circle cx={20 + john.age * 3.2} cy={160 - john.income * 0.28} r={7} fill="#f0e442" stroke="#2b2a27" />
      </svg>
    </div>
  );
}

function CvKLine() {
  const [text, setText] = useState("Loading the development choice of k…");
  useEffect(() => {
    void fetch("/data/unit2-cv-k.json").then((r) => r.json()).then((data) => {
      setText(`Development choice: 5-fold CV on the ${data.trainRows}-row training half chose k=${data.cvK}, mean CV AUC ${Number(data.cvAuc).toFixed(3)}. The test set was scored once after that choice: AUC ${Number(data.testAucOnce).toFixed(3)}. This sits beside the notebook k=201, chosen on test.`);
    }).catch(() => setText("The CV choice of k is not available."));
  }, []);
  return <p>{text}</p>;
}

function KnnWidget() {
  const [k, setK] = useState(15);
  const [scaled, setScaled] = useState(true);
  const [live, setLive] = useState<string>("Live sample not run yet.");
  const row = KNN_CURVE.find((item) => item[0] === k);
  return (
    <div className="card">
      <label className="stack">k
        <select value={k} onChange={(e) => setK(Number(e.target.value))}>
          {KNN_CURVE.map((item) => <option key={item[0]} value={item[0]}>{item[0]}</option>)}
        </select>
      </label>
      <label className="stack">Scaling
        <select value={scaled ? "on" : "off"} onChange={(e) => setScaled(e.target.value === "on")}>
          <option value="on">standardised</option>
          <option value="off">unscaled</option>
        </select>
      </label>
      <LineChart
        series={[
          { label: "train", color: "#0877bd", values: KNN_CURVE.map((item) => item[1]) },
          { label: "test", color: "#d55e00", values: KNN_CURVE.map((item) => item[2]) },
        ]}
        xValues={KNN_CURVE.map((item) => item[0])}
        xLabel="k, small is more complex"
        yLabel="AUC"
        yMin={0.55}
        yMax={1}
        height={180}
      />
      <p>{row ? `Notebook k=${k}: train ${row[1].toFixed(3)}, test ${row[2].toFixed(3)}.` : "Notebook k=15 scaled test AUC 0.738; unscaled 0.648."} Notebook best test k=201, labelled notebook, chosen on test. Decision regions use k = 1, 21 and 201 on AGE and LIMIT_BAL.</p>
      <CvKLine />
      <p>Prediction cost for 9,000 test customers: logistic 0.001 s, forest 0.073 s, XGBoost 0.011 s, KNN k=201 0.516 s.</p>
      <button className="btn" onClick={() => {
        setLive("Running live KNN on a 1,200-row sample…");
        void loadCredit().then((table) => {
          const result = liveKnnAuc(table, 1200, Math.min(k, 51), scaled);
          setLive(`Live sample: train AUC ${result.trainAuc?.toFixed(3) ?? "n/a"}, test AUC ${result.testAuc?.toFixed(3) ?? "n/a"} on ${result.nTrain} / ${result.nTest} rows. This is not the notebook score.`);
        }).catch((err: Error) => setLive(err.message));
      }}>Run live sample KNN</button>
      <p>{live}</p>
      <KnnRegions k={k === 1 || k === 201 ? k : 21} />
    </div>
  );
}

function KnnRegions({ k }: { k: number }) {
  const [cells, setCells] = useState<number[] | null>(null);
  useEffect(() => {
    let cancel = false;
    void loadCredit().then((table) => {
      const split = stratifiedSplit(table.y.slice(0, 800), 0.3, 1);
      const train = split.train;
      const age = table.cols.AGE;
      const limit = table.cols.LIMIT_BAL;
      const grid = 16;
      const values: number[] = [];
      for (let gy = 0; gy < grid; gy++) {
        for (let gx = 0; gx < grid; gx++) {
          const a = 21 + (gx / (grid - 1)) * 50;
          const lim = 10000 + (gy / (grid - 1)) * 400000;
          const best: { d: number; y: number }[] = [];
          for (const i of train) {
            const d = ((age[i] - a) / 20) ** 2 + ((limit[i] - lim) / 150000) ** 2;
            const item = { d, y: table.y[i] };
            if (best.length < k) best.push(item);
            else {
              let worst = 0;
              for (let b = 1; b < best.length; b++) if (best[b].d > best[worst].d) worst = b;
              if (item.d < best[worst].d) best[worst] = item;
            }
          }
          values.push(best.reduce((sum, item) => sum + item.y, 0) / best.length);
        }
      }
      if (!cancel) setCells(values);
    });
    return () => { cancel = true; };
  }, [k]);
  return (
    <div>
      <p>Live coarse decision regions, k={k}, AGE and LIMIT_BAL, on an 800-row sample. Green is lower default probability.</p>
      <div className="region-grid">
        {(cells ?? Array(256).fill(0)).map((v, i) => (
          <span key={i} style={{ background: `rgb(${Math.round(40 + v * 180)}, ${Math.round(160 - v * 80)}, 80)` }} />
        ))}
      </div>
    </div>
  );
}

function StackWidget() {
  const [fold, setFold] = useState(1);
  const [leaky, setLeaky] = useState(false);
  return (
    <div className="card">
      <p>Base models: random forest 300, XGBoost 187 rounds, scaled logistic regression, scaled KNN k=51. Meta-model logistic regression. cv 5, stack_method predict_proba. 24 base fits plus the meta-model. Test AUC 0.782.</p>
      <p>The lab stacking fit uses the same method on a smaller sample: 5-fold out-of-fold probabilities, then a logistic meta-model. Its depth-3 tree stands in for XGBoost and is labelled that way.</p>
      <p>Coefficients, not shares: rf 1.34, xgb 3.83, logreg −0.33, knn 0.49.</p>
      <label className="stack">Fold held out
        <input type="range" min={1} max={5} value={fold} onChange={(e) => setFold(Number(e.target.value))} />
      </label>
      <p>Fold {fold} is predicted by base models that did not train on it.</p>
      <label className="stack">
        <input type="checkbox" checked={leaky} onChange={(e) => setLeaky(e.target.checked)} /> Show the leaky alternative
      </label>
      <p>{leaky ? "Leaky: the meta-model sees predictions from models that already trained on those rows, so it trusts the forest that memorised." : "Out-of-fold: each training row is scored by models that never saw it."}</p>
    </div>
  );
}

function DevThresholdTable() {
  const [rows, setRows] = useState<string[][]>([]);
  useEffect(() => {
    void fetch("/data/unit2-curves.json").then((r) => r.json()).then((data) => {
      setRows(Object.entries(data.honest as Record<string, { devThreshold: number; testCostAtDevThreshold: number }>).map(([name, row]) => [
        name,
        row.devThreshold.toFixed(3),
        Math.round(row.testCostAtDevThreshold).toLocaleString("en-US"),
      ]));
    }).catch(() => undefined);
  }, []);
  if (!rows.length) return <p>Loading development thresholds…</p>;
  return (
    <table className="data-table">
      <thead><tr><th>Model</th><th>Development threshold</th><th>Site rerun test cost NT$</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
    </table>
  );
}

function MoneyWidget() {
  const [costFn, setCostFn] = useState(15000);
  const [threshold, setThreshold] = useState(0.1);
  const [mode, setMode] = useState<"notebook" | "dev">("notebook");
  const [live, setLive] = useState<string>("Notebook money table is shown below. A site rerun loads with the curve file.");
  useEffect(() => {
    void fetch("/data/unit2-curves.json").then((r) => r.ok ? r.json() : null).then((data) => {
      if (!data) return;
      const y = data.yTest as number[];
      const prob = data.prob.stacking as number[];
      const chosen = mode === "dev" ? Number(data.honest.stacking.devThreshold) : threshold;
      const scored = creditCost(y, prob, chosen, costFn, 1500);
      const cheap = cheapestThreshold(y, prob, costFn, 1500);
      setLive(`${data.label} Stacking at threshold ${chosen.toFixed(3)}: cost ${nt(scored.cost)}. Site cheapest on this rerun's test rows: ${cheap.threshold.toFixed(3)}, ${nt(cheap.cost)}. Development threshold ${Number(data.honest.stacking.devThreshold).toFixed(3)} was chosen without the test rows. Notebook stacking threshold 0.10 was chosen on test.`);
    }).catch(() => undefined);
  }, [costFn, mode, threshold]);
  return (
    <div className="card">
      <label className="stack">Missed-default cost <input type="number" value={costFn} onChange={(e) => setCostFn(Number(e.target.value))} /></label>
      <label className="stack">Threshold <input type="range" min={0.02} max={0.95} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} /></label>
      <label className="stack">Selection
        <select value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}>
          <option value="notebook">notebook, chosen on test</option>
          <option value="dev">chosen on development</option>
        </select>
      </label>
      <p>Break-even p = 1500 / ({costFn} + 1500) ≈ {(1500 / (costFn + 1500)).toFixed(3)}. Approve everyone costs NT$ 29,865,000 in the notebook.</p>
      <table className="data-table">
        <thead><tr><th>Model</th><th>Cheapest threshold, notebook test</th><th>Cost</th><th>Cost at 0.5</th></tr></thead>
        <tbody>{MONEY_ROWS.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
      </table>
      <p>{live}</p>
      <DevThresholdTable />
      <table className="data-table">
        <thead><tr><th>Model</th><th>Train AUC</th><th>Test AUC</th><th>F1 at 0.5</th></tr></thead>
        <tbody>{NOTEBOOK_BOARD.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

function AgentWidget() {
  const [form, setForm] = useState<CreditApplication>(PAYS_ON_TIME);
  const [sentence, setSentence] = useState("A 34-year-old single woman with a university degree wants a 200,000 limit. She has paid on time.");
  const [result, setResult] = useState<string>("");
  const run = async (payload: unknown, live: boolean) => {
    const checked = validateApplication(payload);
    if (!checked.ok) {
      setResult(`Rejected: ${checked.errors.join("; ")}`);
      return;
    }
    const response = await fetch("/api/agent/assess", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(live ? { sentence, live: true } : { application: checked.value }),
    });
    const body = await response.json();
    setResult(JSON.stringify(body, null, 2));
  };
  return (
    <div className="card">
      <div className="hero-actions">
        <button className="btn" onClick={() => setForm(PAYS_ON_TIME)}>Pays on time</button>
        <button className="btn" onClick={() => setForm(BEHIND)}>Behind on payments</button>
        <button className="btn" onClick={() => void run({ ...form, education: "PhD" }, false)}>Try education PhD</button>
        <button className="btn" onClick={() => void run({ ...form, months_late: form.months_late.slice(0, 5) }, false)}>Try 5 months</button>
        <button className="btn" onClick={() => void run({ ...form, age: 12 }, false)}>Try age 12</button>
      </div>
      <label className="stack">Credit limit <input type="number" value={form.credit_limit} onChange={(e) => setForm({ ...form, credit_limit: Number(e.target.value) })} /></label>
      <label className="stack">Age <input type="number" value={form.age} onChange={(e) => setForm({ ...form, age: Number(e.target.value) })} /></label>
      <p>Encoded row: {encodeApplication(form).join(", ")}</p>
      <button className="btn play" onClick={() => void run(form, false)}>Score with the tool</button>
      <label className="stack">Officer sentence
        <input value={sentence} onChange={(e) => setSentence(e.target.value)} />
      </label>
      <button className="btn" onClick={() => void run(form, true)}>Run the scripted demo</button>
      <p className="fine">Scripted demo. The server does not call a language model. The tool scores the application and applies the frozen threshold 0.10.</p>
      <pre className="pre-examples">{result || "The tool returns probability, decision, threshold 0.10 and model name."}</pre>
    </div>
  );
}

function DigitCanvas({ pixels, values }: { pixels: number; values: ArrayLike<number> }) {
  const side = Math.round(Math.sqrt(pixels));
  return (
    <svg viewBox={`0 0 ${side} ${side}`} width={84} height={84} aria-hidden="true">
      {Array.from({ length: pixels }, (_, i) => {
        const v = values[i] > 1 ? values[i] / 255 : values[i];
        return <rect key={i} x={i % side} y={Math.floor(i / side)} width={1} height={1} fill={`rgb(${Math.round((1 - v) * 255)},${Math.round((1 - v) * 255)},${Math.round((1 - v) * 255)})`} />;
      })}
    </svg>
  );
}

function DigitsWidget() {
  const [index, setIndex] = useState(0);
  const [k, setK] = useState(5);
  const [stored, setStored] = useState(2000);
  const [text, setText] = useState("Loading the MNIST subset…");
  const [query, setQuery] = useState<Float32Array | null>(null);
  const [neighbours, setNeighbours] = useState<{ index: number; dist: number; label: number }[]>([]);
  const run = () => {
    setText("Scoring…");
    void loadMnist().then((data) => {
      const q = imageAt(data.test, index, data.meta.pixels);
      const result = knnDigit(q, data.train, data.meta.trainLabels, data.meta.pixels, stored, k);
      setQuery(q);
      setNeighbours(result.neighbours);
      setText(`Live KNN on ${stored} stored images, k=${k}: predicted ${result.pred}, true label ${data.meta.testLabels[index]}. Notebook full-subset accuracy: KNN 0.952, forest 0.955, commonest digit 0.113.`);
    }).catch((err: Error) => setText(err.message));
  };
  useEffect(() => { run(); }, []);
  return (
    <div className="card">
      <label className="stack">Test image <input type="number" min={0} max={1999} value={index} onChange={(e) => setIndex(Number(e.target.value))} /></label>
      <label className="stack">k <input type="number" min={1} max={25} value={k} onChange={(e) => setK(Number(e.target.value))} /></label>
      <label className="stack">Stored images <input type="number" min={100} max={10000} step={100} value={stored} onChange={(e) => setStored(Number(e.target.value))} /></label>
      <button className="btn play" onClick={run}>Find neighbours</button>
      <div className="digit-row">
        {query && <DigitCanvas pixels={784} values={query} />}
        {neighbours.slice(0, 5).map((n) => <span key={n.index} className="fine">{n.label} · {n.dist.toFixed(2)}</span>)}
      </div>
      <p>{text}</p>
      <p>An image is a point in 784 dimensions. KNN compares the query with every stored image.</p>
    </div>
  );
}

function widgetFor(slug: Unit2Slug) {
  if (slug === "baselines-and-costs") {
    return (
      <div className="card">
        <p>Approve everyone: train and test AUC 0.500. Logistic regression: 0.725 / 0.722. Unlimited tree: 1.000 / 0.598, 6,657 nodes.</p>
        <p>Missed defaulter NT$ 15,000. Refused good customer NT$ 1,500. Test customers: 1,991 defaulters and 7,009 who paid.</p>
        <table className="data-table">
          <thead><tr><th>Model</th><th>Train AUC</th><th>Test AUC</th><th>F1</th></tr></thead>
          <tbody>{NOTEBOOK_BOARD.slice(-3).map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
        </table>
      </div>
    );
  }
  if (slug === "bagging") return <BaggingWidget />;
  if (slug === "random-forest") return <ForestWidget />;
  if (slug === "adaboost") return <AdaWidget />;
  if (slug === "gradient-boosting") return <BoostWidget />;
  if (slug === "distances") return <DistanceWidget />;
  if (slug === "knn") return <KnnWidget />;
  if (slug === "stacking") return <StackWidget />;
  if (slug === "money-and-honest-selection") return <MoneyWidget />;
  if (slug === "credit-risk-agent") return <AgentWidget />;
  if (slug === "digits") return <DigitsWidget />;
  return (
    <div className="card">
      <p>Cheat sheet and every hyperparameter are listed below. The five exercises are on the exercises page.</p>
      <p><Link to="/ensembles/exercises">Open exercises</Link> · <Link to="/ensembles/reproducibility">Open reproducibility</Link></p>
    </div>
  );
}

export function Unit2ChapterPage() {
  const { slug = "" } = useParams();
  const { markChapter } = useAuth();
  if (!UNIT2_ORDER.includes(slug as Unit2Slug)) return <Navigate to="/ensembles" replace />;
  const chapter = UNIT2_CHAPTERS[slug as Unit2Slug];
  return (
    <Frame slug={chapter.slug}>
      <section id="concept">
        <h2>Concept</h2>
        {chapter.concept.map((text) => <p key={text}>{text}</p>)}
        <p>{chapter.reading}</p>
      </section>
      <section id="formula">
        <h2>Formula</h2>
        <Formula tex={chapter.formula} />
      </section>
      <section id="try">
        <h2>Try it</h2>
        {widgetFor(chapter.slug)}
        <p><Link to={chapter.lab}>Open in lab</Link></p>
      </section>
      {chapter.slug === "review-and-reproducibility" && (
        <section id="hyper">
          <h2>Hyperparameters</h2>
          <HyperTable />
        </section>
      )}
      <Checkpoint
        id={chapter.slug}
        prompt={chapter.checkpoint.prompt}
        choices={chapter.checkpoint.choices}
        answer={chapter.checkpoint.answer}
        explain={chapter.checkpoint.explain}
        onDone={() => markChapter(chapter.slug)}
      />
    </Frame>
  );
}

function HyperTable() {
  return (
    <table className="data-table">
      <thead><tr><th>Model</th><th>Setting</th><th>Notebook value</th></tr></thead>
      <tbody>{HYPERPARAMETERS.map((row) => <tr key={row.join()}><td>{row[0]}</td><td>{row[1]}</td><td>{row[2]}</td></tr>)}</tbody>
    </table>
  );
}

export function Unit2ExercisesPage() {
  return (
    <article className="reading solo">
      <h1>Unit 2 exercises</h1>
      {UNIT2_EXERCISES.map((ex) => (
        <Checkpoint key={ex.id} id={ex.id} prompt={ex.prompt} choices={ex.choices} answer={ex.answer} explain={ex.explain} onDone={() => undefined} />
      ))}
    </article>
  );
}

export function Unit2CreditsPage() {
  return (
    <article className="reading solo">
      <h1>Data & credits</h1>
      <h2>Credit default</h2>
      <p>UCI Machine Learning Repository, Default of Credit Card Clients, donated by I-Cheng Yeh. 30,000 rows, 23 features. The UCI page states the dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Checked 30 December 2026 at <a href="https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients">archive.ics.uci.edu/dataset/350</a>.</p>
      <p>Citation: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.</p>
      <h2>MNIST</h2>
      <p>The site ships a 12,000-image subset of MNIST, split 10,000 train and 2,000 test. Keras dataset documentation states: “MNIST dataset is made available under the terms of the Creative Commons Attribution-Share Alike 3.0 license.” Checked 30 December 2026 at <a href="https://keras.io/api/datasets/mnist/">keras.io/api/datasets/mnist</a>. The images themselves come from the MNIST files of LeCun, Cortes and Burges.</p>
      <h2>8×8 digits fallback</h2>
      <p>The notebook falls back to scikit-learn <code>load_digits</code> when the MNIST file is missing. This site does not ship that fallback. The UCI Optical Recognition of Handwritten Digits page, the source named by scikit-learn, states a CC BY 4.0 licence. Checked 30 December 2026 at <a href="https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits">archive.ics.uci.edu/dataset/80</a>.</p>
      <h2>Bank Marketing</h2>
      <p>Unit 1 uses UCI Bank Marketing, 45,211 rows, CC BY 4.0.</p>
    </article>
  );
}

export function Unit2ReproPage() {
  return (
    <article className="reading solo">
      <h1>Unit 2 reproducibility</h1>
      <p>Notebook AUCs are the saved outputs. Site reruns and live sample runs are labelled separately. Build: <code>{__BUILD_SHA__}</code></p>
      <p>Credit data: UCI Default of Credit Card Clients, 30,000 rows, CC BY 4.0. MNIST subset: 10,000 train and 2,000 test images, CC BY-SA 3.0 as stated by the Keras dataset documentation.</p>
      <h2>Notebook parity</h2>
      <table className="data-table">
        <thead><tr><th>Model</th><th>Train AUC</th><th>Test AUC</th><th>F1</th></tr></thead>
        <tbody>{NOTEBOOK_BOARD.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
      </table>
      <h2>Hyperparameters</h2>
      <HyperTable />
      <h2>Prediction cost, notebook</h2>
      <table className="data-table">
        <thead><tr><th>Model</th><th>Seconds for 9,000</th><th>Microseconds each</th></tr></thead>
        <tbody>{PREDICT_COST.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
      </table>
    </article>
  );
}
