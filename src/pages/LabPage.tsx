import { Link, useSearchParams } from "react-router-dom";
import { Unit2Lab } from "./Unit2Lab";
import { useEffect, useMemo, useState } from "react";
import { BaselinesPanel } from "../components/BaselinesPanel";
import { CalibrationChart } from "../components/CalibrationChart";
import { ClassSeparation } from "../components/ClassSeparation";
import { ConfusionMatrix } from "../components/ConfusionMatrix";
import { CvChart } from "../components/CvChart";
import { Heatmap } from "../components/Heatmap";
import { ImportanceChart } from "../components/ImportanceChart";
import { LineChart } from "../components/LineChart";
import { MathPanel } from "../components/MathPanel";
import { PrChart } from "../components/PrChart";
import { PreprocessPanel } from "../components/PreprocessPanel";
import { RocChart } from "../components/RocChart";
import { Surface3D } from "../components/Surface3D";
import { TreeDiagram } from "../components/TreeDiagram";
import { Waterfall } from "../components/Waterfall";
import { useAuth } from "../auth/AuthContext";
import { fmt, Kpi, NumKnob, Toggle, euro, useLab, type LabTab } from "../lab/LabProvider";
import { averagePrecision, brierScore, calibrationBins, policyLabel, prCurve } from "../ml/metrics";
import { AXIS_FEATURES, DEFAULT_HYPER, DEFAULT_PREPROCESS, DEFAULT_TOGGLES, MAX_TREES, type AxisFeature } from "../types";

const TABS: { id: LabTab; label: string; chapter: string; href: string }[] = [
  { id: "train", label: "Train", chapter: "Chapter 5", href: "/learn/05" },
  { id: "evaluate", label: "Evaluate", chapter: "Chapter 6", href: "/learn/06/roc" },
  { id: "decide", label: "Decide", chapter: "Chapter 1", href: "/learn/01" },
  { id: "explain", label: "Explain", chapter: "Chapter 5", href: "/learn/05" },
];

export function LabPage() {
  const [params] = useSearchParams();
  const dataset = params.get("dataset");
  const model = params.get("model");
  if (dataset === "credit" || dataset === "digits" || (dataset === "bank" && model && model !== "gbdt")) return <Unit2Lab />;
  return <BankLabPage />;
}

function BankLabPage() {
  const lab = useLab<any>();
  const { savePreset } = useAuth();
  const [params, setParams] = useSearchParams();
  const tab = (params.get("tab") as LabTab) || "train";
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [prepOpen, setPrepOpen] = useState(false);

  useEffect(() => {
    if (!params.get("tab")) {
      const next = new URLSearchParams(params);
      next.set("tab", "train");
      setParams(next, { replace: true });
    }
  }, [params, setParams]);

  useEffect(() => {
    const preset = params.get("preset");
    if (!preset || !lab.fullData) return;
    if (preset === "ch1-breakeven" || preset === "breakeven") {
      lab.setCallCost(Number(params.get("cost") ?? 8));
      lab.setDepositValue(Number(params.get("value") ?? 60));
      lab.setPolicy(lab.breakEvenPolicy);
      lab.setPolicySource("break-even");
    } else if (preset === "ch2-leak" || preset === "leak") {
      lab.setToggles({ ...lab.toggles, durationLeak: params.get("duration") !== "0" });
    } else if (preset === "ch3-prep") {
      setPrepOpen(true);
    } else if (preset === "ch4-noise" || preset === "noreg") {
      lab.setToggles({ ...lab.toggles, randomNoise: true });
      lab.setHyper({ ...lab.hyper, l1: 0, l2: 0, minSplitGain: 0, maxLeafNodes: 31 });
    } else if (preset === "ch6-chrono") {
      lab.setHyper({ ...lab.hyper, splitMode: "chronological" });
    } else if (preset === "call-none") {
      lab.setPolicy({ kind: "call-none" });
      lab.setPolicySource("manual");
    } else if (preset === "defaults") {
      lab.resetDefaults();
      lab.setToggles(DEFAULT_TOGGLES);
      lab.setPreprocess(DEFAULT_PREPROCESS);
      lab.setHyper(DEFAULT_HYPER);
    }
    // Apply a preset once when the query changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params.get("preset"), lab.fullData]);

  const pr = useMemo(() => prCurve(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const ap = useMemo(() => averagePrecision(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const bins = useMemo(() => calibrationBins(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);
  const brier = useMemo(() => brierScore(lab.yTest, lab.testProb), [lab.yTest, lab.testProb]);

  if (lab.loadError) return <div className="boot-error">Failed to load dataset: {lab.loadError}</div>;
  if (!lab.fullData) return <div className="boot">Loading full 45,211-row UCI Bank Marketing dataset…</div>;

  const setTab = (next: LabTab) => {
    const q = new URLSearchParams(params);
    q.set("tab", next);
    setParams(q);
  };

  const share = () => {
    const url = window.location.href;
    void navigator.clipboard?.writeText(url);
  };

  return (
    <div className="lab-shell">
      <div className="lab-status">
        <label className="stack">Dataset
          <select value="bank" onChange={(e) => {
            if (e.target.value !== "bank") window.location.assign(`/lab?dataset=${e.target.value}&model=rf&tab=train`);
          }}>
            <option value="bank">Bank Marketing</option>
            <option value="credit">Credit default</option>
            <option value="digits">Digits</option>
          </select>
        </label>
        <button className="btn play" onClick={lab.togglePlay} disabled={!lab.ready || lab.metrics.trees >= MAX_TREES}>
          {lab.playing ? "Pause" : lab.metrics.trees === 0 ? "Play" : "Resume"}
        </button>
        <button className="btn" onClick={lab.stepOnce} disabled={!lab.ready || lab.playing || lab.busy || lab.metrics.trees >= MAX_TREES}>
          Step +1 tree
        </button>
        <button className="btn" onClick={() => lab.setResetTick((t: number) => t + 1)} disabled={!lab.ready}>
          Reset trees
        </button>
        <span className="tree-counter">
          {String(lab.metrics.trees).padStart(3, "0")} / {MAX_TREES}
        </span>
        <span className="status-readout">
          Test AUC {fmt(lab.metrics.testAuc)} · Profit {euro(lab.profit.live.profit)} · {policyLabel(lab.policy)}
        </span>
        {!lab.ready && <span className="status-note">Settings changed · fitting the development split…</span>}
        <button className="btn" onClick={share}>
          Share link
        </button>
        <button
          className="btn"
          onClick={() =>
            savePreset({
              id: crypto.randomUUID(),
              name: `Lab ${new Date().toISOString().slice(0, 16)}`,
              query: params.toString(),
              savedAt: new Date().toISOString(),
            })
          }
        >
          Save preset
        </button>
      </div>

      <div className="lab-body">
        <aside className="lab-panel">
          <div className="panel-head">
            <label>
              Preset
              <select
                defaultValue="defaults"
                onChange={(e) => {
                  const q = new URLSearchParams(params);
                  q.set("preset", e.target.value);
                  setParams(q);
                }}
              >
                <option value="defaults">Defaults</option>
                <option value="leak">Leakage demo</option>
                <option value="noreg">No regularization</option>
                <option value="ch6-chrono">Chronological exam</option>
                <option value="breakeven">Break-even policy</option>
              </select>
            </label>
            <button className="btn" onClick={lab.resetDefaults}>
              Reset
            </button>
          </div>

          <section>
            <h2>Data</h2>
            <div className="seg small">
              {[2000, 5200, 15000, lab.fullData.fullRows].map((n: number) => (
                <button key={n} type="button" className={lab.sampleSize === n ? "active" : ""} onClick={() => lab.setSampleSize(n)}>
                  {n === lab.fullData.fullRows ? "45,211" : n.toLocaleString()}
                </button>
              ))}
            </div>
            <label className="stack">
              Exact sample N
              <NumKnob ariaLabel="Exact sample size" value={lab.sampleSize} min={500} max={lab.fullData.fullRows} step={100} integer onCommit={lab.setSampleSize} />
            </label>
            <div className="seg small">
              <button type="button" className={lab.hyper.splitMode === "chronological" ? "active" : ""} onClick={() => lab.setHyper({ ...lab.hyper, splitMode: "chronological" })}>
                Chronological
              </button>
              <button type="button" className={lab.hyper.splitMode === "stratified" ? "active" : ""} onClick={() => lab.setHyper({ ...lab.hyper, splitMode: "stratified" })}>
                Random
              </button>
            </div>
            <label className="stack">
              Train share
              <NumKnob ariaLabel="Train share" value={lab.hyper.trainRatio} min={0.5} max={0.9} step={0.05} onCommit={(trainRatio: number) => lab.setHyper({ ...lab.hyper, trainRatio })} />
            </label>
            <p className="fine">
              {lab.activeRows.length.toLocaleString()} rows · {(lab.activeSubscribeRate * 100).toFixed(2)}% yes · {lab.nTrain.toLocaleString()} dev / {lab.nTest.toLocaleString()} test
            </p>
          </section>

          <section>
            <h2>Features</h2>
            <Toggle label="Numeric features" hint="age, balance, day, campaign, pdays, previous" checked={lab.toggles.numeric} onChange={(numeric: boolean) => lab.setToggles({ ...lab.toggles, numeric })} />
            <Toggle label="Categorical features" hint="job, marital, education, contact, month, poutcome, housing, loan, default" checked={lab.toggles.categorical} onChange={(categorical: boolean) => lab.setToggles({ ...lab.toggles, categorical })} />
            <Toggle label="Missing-value cleanup" hint="unknown → missing; pdays = −1 → never_contacted" checked={lab.toggles.missingCleanup} onChange={(missingCleanup: boolean) => lab.setToggles({ ...lab.toggles, missingCleanup })} />
            <Toggle label="Reconstructed year" hint="2008 vs 2009–2010" checked={lab.toggles.year} onChange={(year: boolean) => lab.setToggles({ ...lab.toggles, year })} />
            <Toggle
              label="+ duration (LEAK)"
              hint="Known only after the call"
              leak
              checked={lab.toggles.durationLeak}
              onChange={(durationLeak: boolean) => lab.setToggles({ ...lab.toggles, durationLeak })}
            />
            <Toggle label="+ random_noise (demo)" hint="Independent of y" checked={lab.toggles.randomNoise} onChange={(randomNoise: boolean) => lab.setToggles({ ...lab.toggles, randomNoise })} />
          </section>

          <section>
            <button className="group-toggle" onClick={() => setPrepOpen((v) => !v)}>
              Preprocessing {prepOpen ? "▾" : "▸"} · {lab.preprocess.extremeMode} / {lab.preprocess.imputeMode}
            </button>
            {prepOpen && (
              <PreprocessPanel
                config={lab.preprocess}
                report={lab.preprocessReport}
                pyodideStatus={lab.pyodideStatus}
                maskDemoReport={lab.maskDemoReport}
                maskDemoRunning={lab.maskDemoRunning}
                onChange={lab.setPreprocess}
                onRunMaskDemo={lab.runMaskDemo}
              />
            )}
          </section>

          <section>
            <h2>Model</h2>
            <label className="stack">η <NumKnob ariaLabel="Learning rate" value={lab.hyper.learningRate} min={0.01} max={0.5} step={0.01} onCommit={(learningRate: number) => lab.setHyper({ ...lab.hyper, learningRate })} /></label>
            <label className="stack">Max leaves <NumKnob ariaLabel="Max leaves" value={lab.hyper.maxLeafNodes} min={2} max={63} step={1} integer onCommit={(maxLeafNodes: number) => lab.setHyper({ ...lab.hyper, maxLeafNodes })} /></label>
            <label className="stack">Max depth <NumKnob ariaLabel="Max depth" value={lab.hyper.maxDepth} min={1} max={12} step={1} integer onCommit={(maxDepth: number) => lab.setHyper({ ...lab.hyper, maxDepth })} /></label>
            <label className="stack">Min leaf <NumKnob ariaLabel="Min samples leaf" value={lab.hyper.minSamplesLeaf} min={1} max={200} step={1} integer onCommit={(minSamplesLeaf: number) => lab.setHyper({ ...lab.hyper, minSamplesLeaf })} /></label>
            <label className="stack">L1 (α) <NumKnob ariaLabel="L1 alpha" value={lab.hyper.l1} min={0} max={50} step={0.1} onCommit={(l1: number) => lab.setHyper({ ...lab.hyper, l1 })} /></label>
            <label className="stack">L2 (λ) <NumKnob ariaLabel="L2 lambda" value={lab.hyper.l2} min={0} max={100} step={0.5} onCommit={(l2: number) => lab.setHyper({ ...lab.hyper, l2 })} /></label>
            <label className="stack">Min gain (γ) <NumKnob ariaLabel="Min split gain gamma" value={lab.hyper.minSplitGain} min={0} max={20} step={0.05} onCommit={(minSplitGain: number) => lab.setHyper({ ...lab.hyper, minSplitGain })} /></label>
            <label className="stack">Subsample <NumKnob ariaLabel="Subsample" value={lab.hyper.subsample} min={0.2} max={1} step={0.05} onCommit={(subsample: number) => lab.setHyper({ ...lab.hyper, subsample })} /></label>
            <button className="group-toggle" onClick={() => setAdvancedOpen((v) => !v)}>
              Advanced {advancedOpen ? "▾" : "▸"}
            </button>
            {advancedOpen && <p className="fine">Histogram bins and the split seed stay at the engine defaults from 6641d7a. Early stopping is not in this build.</p>}
          </section>

          <section>
            <h2>Decision</h2>
            <label className="stack">Call cost € <NumKnob ariaLabel="Call cost" value={lab.callCost} min={0} max={200} step={1} onCommit={lab.setCallCost} /></label>
            <label className="stack">Deposit value € <NumKnob ariaLabel="Subscription value" value={lab.depositValue} min={1} max={1000} step={5} onCommit={lab.setDepositValue} /></label>
            <label className="stack">
              Threshold
              <input
                type="range"
                min={0}
                max={1}
                step={0.001}
                value={lab.sliderVal}
                onChange={(e) => {
                  lab.setPolicy({ kind: "threshold", value: Number(e.target.value) });
                  lab.setPolicySource("manual");
                }}
              />
            </label>
            <p className="fine">Active policy: {policyLabel(lab.policy, 4)}</p>
          </section>
        </aside>

        <section className="lab-main">
          <div className="lab-tabs">
            {TABS.map((t) => (
              <button key={t.id} className={tab === t.id ? "tab on" : "tab"} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
            <Link className="explained" to={TABS.find((t) => t.id === tab)?.href ?? "/learn/05"}>
              Explained in {TABS.find((t) => t.id === tab)?.chapter}
            </Link>
          </div>

          {lab.workerError && <div className="banner-err">Worker error: {lab.workerError}</div>}

          {tab === "train" && (
            <div className="lab-grid">
              <article className="card">
                <div className="card-head">
                  <h2>Decision surface</h2>
                  <p className="fine">What am I looking at? Predicted probability over two features. <Link to="/learn/06/surface">Explained in Chapter 6</Link></p>
                </div>
                <div className="axis-picks">
                  <label>
                    X
                    <select value={lab.xAxis} onChange={(e) => lab.setXAxis(e.target.value as AxisFeature)}>
                      {AXIS_FEATURES.map((f) => (
                        <option key={f}>{f}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Y
                    <select value={lab.yAxis} onChange={(e) => lab.setYAxis(e.target.value as AxisFeature)}>
                      {AXIS_FEATURES.map((f) => (
                        <option key={f}>{f}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <div className="tab-row compact">
                  <button className={lab.scatterView === "probability" ? "tab on" : "tab"} onClick={() => { lab.setSurfaceDim("2d"); lab.setScatterView("probability"); }}>
                    Probability heatmap
                  </button>
                  <button className={lab.scatterView === "residual" ? "tab on" : "tab"} onClick={() => { lab.setSurfaceDim("2d"); lab.setScatterView("residual"); }}>
                    Residual view
                  </button>
                </div>
                {lab.scatterView === "residual" && lab.selectedRound >= 1 && (
                  <div className="seg small">
                    <button type="button" className={lab.residualTiming === "before" ? "active" : ""} onClick={() => lab.setResidualTiming("before")}>
                      Before tree #{lab.selectedRound}
                    </button>
                    <button type="button" className={lab.residualTiming === "after" ? "active" : ""} onClick={() => lab.setResidualTiming("after")}>
                      After tree #{lab.selectedRound}
                    </button>
                  </div>
                )}
                <Heatmap
                  rows={lab.activeRows}
                  trainIdx={lab.split.trainIdx}
                  testIdx={lab.split.testIdx}
                  xAxis={lab.xAxis}
                  yAxis={lab.yAxis}
                  grid={lab.surfaceGrid}
                  testResiduals={lab.activeTestResiduals}
                  residualPending={lab.residualPending}
                  residualBadge={lab.residualBadge}
                  view={lab.scatterView}
                  policy={lab.policy}
                />
                <p className="fine">Orange circles: not subscribed. Sky-blue circles: subscribed. Train points have a dark edge; test points have a white edge.</p>
              </article>
              <article className="card">
                <h2>Learning curves</h2>
                <p className="fine">Train solid blue, test dashed vermillion. <Link to="/learn/05">Explained in Chapter 5</Link></p>
                <LineChart
                  series={[
                    { label: "Dev AUC", color: "#0072B2", values: lab.history.map((h: { trainAuc: number | null }) => h.trainAuc) },
                    { label: "Test AUC", color: "#D55E00", values: lab.history.map((h: { testAuc: number | null }) => h.testAuc) },
                  ]}
                  xValues={lab.history.map((h: { trees: number }) => h.trees)}
                  xLabel="Trees"
                  yLabel="ROC-AUC"
                  yMin={0.5}
                  yMax={1}
                />
                <div className="kpis">
                  <Kpi label="Dev AUC" value={fmt(lab.metrics.trainAuc)} />
                  <Kpi label="Test AUC" value={fmt(lab.metrics.testAuc)} />
                  <Kpi label="Dev log-loss" value={fmt(lab.metrics.trainLoss)} />
                  <Kpi label="Test log-loss" value={fmt(lab.metrics.testLoss)} />
                </div>
              </article>
              <article className="card wide">
                <h2>Cross-validation</h2>
                <p className="fine">Folds use development rows only. <Link to="/learn/06/validation">Explained in Chapter 6</Link></p>
                <div className="seg small">
                  <button type="button" className={lab.cvMode === "holdout" ? "active" : ""} onClick={() => lab.setCvMode("holdout")}>Holdout</button>
                  <button type="button" className={lab.cvMode === "kfold" ? "active" : ""} onClick={() => lab.setCvMode("kfold")}>K-fold CV</button>
                </div>
                {lab.cvMode === "kfold" && (
                  <div>
                    <label className="stack">
                      K folds
                      <NumKnob ariaLabel="K folds" value={lab.cvFolds} min={2} max={10} step={1} integer onCommit={lab.setCvFolds} />
                    </label>
                    {!lab.cvBusy ? (
                      <button className="btn play" onClick={lab.runCv} disabled={!lab.ready}>Run {lab.cvFolds}-fold CV</button>
                    ) : (
                      <button className="btn" onClick={lab.cancelCv}>Cancel</button>
                    )}
                    {lab.cvReport && <CvChart rounds={lab.cvReport.rounds} metric="auc" />}
                  </div>
                )}
              </article>
            </div>
          )}

          {tab === "evaluate" && (
            <div className="lab-grid">
              <article className="card">
                <h2>ROC · train vs test</h2>
                <p className="fine">Train solid, test dashed. <Link to="/learn/06/roc">Explained in Chapter 6</Link></p>
                <RocChart train={lab.roc.train} test={lab.roc.test} trainAuc={lab.metrics.trainAuc} testAuc={lab.metrics.testAuc} operating={lab.roc.operating} policy={lab.policy} />
              </article>
              <article className="card">
                <h2>Precision–recall</h2>
                <PrChart points={pr} ap={ap} baseline={lab.yTest.length ? lab.testPos / lab.yTest.length : 0} rows={lab.yTest.length} />
              </article>
              <article className="card">
                <h2>Calibration</h2>
                <CalibrationChart bins={bins} brier={brier} rows={lab.yTest.length} />
              </article>
              <article className="card">
                <h2>Baselines</h2>
                <BaselinesPanel
                  gbdtMetrics={lab.metrics}
                  gbdtTestProb={lab.testProb}
                  gbdtCvAuc={lab.gbdtCvAtCurrent}
                  baselines={lab.baselines}
                  baselineCv={lab.cvReport?.baselines}
                  yTest={lab.yTest}
                  policy={lab.policy}
                  callCost={lab.callCost}
                  depositValue={lab.depositValue}
                />
              </article>
              <article className="card wide">
                <div className="card-head">
                  <h2>Probability surface</h2>
                  <div className="tab-row compact">
                    <button className={lab.surfaceDim === "2d" ? "tab on" : "tab"} onClick={() => lab.setSurfaceDim("2d")}>2D</button>
                    <button className={lab.surfaceDim === "3d" ? "tab on" : "tab"} onClick={() => lab.setSurfaceDim("3d")}>3D</button>
                  </div>
                </div>
                {lab.surfaceDim === "3d" ? (
                  <Surface3D grid={lab.surfaceGrid} policy={lab.policy} showThresholdPlane={lab.showThresholdPlane} onToggleThresholdPlane={lab.setShowThresholdPlane} onSwitchTo2D={() => lab.setSurfaceDim("2d")} />
                ) : (
                  <Heatmap rows={lab.activeRows} trainIdx={lab.split.trainIdx} testIdx={lab.split.testIdx} xAxis={lab.xAxis} yAxis={lab.yAxis} grid={lab.surfaceGrid} testResiduals={null} residualPending={false} residualBadge={null} view="probability" policy={lab.policy} />
                )}
              </article>
            </div>
          )}

          {tab === "decide" && (
            <div className="lab-grid">
              <article className="card">
                <h2>Class separation</h2>
                <p className="fine">Orange: not subscribed. Sky blue, dashed: subscribed. <Link to="/learn/06/policy">Explained in Chapter 6</Link></p>
                <ClassSeparation yTest={lab.yTest} testProb={lab.testProb} policy={lab.policy} trees={lab.metrics.trees} onChangePolicy={(p) => { lab.setPolicy(p); lab.setPolicySource("manual"); }} />
              </article>
              <article className="card">
                <h2>Profit vs threshold</h2>
                <LineChart
                  series={[{ label: "Test profit (€)", color: "#0072B2", values: lab.profit.curve.points.map((pt: { profit: number }) => pt.profit) }]}
                  xValues={lab.profit.curve.points.map((pt: { threshold: number }) => pt.threshold)}
                  xLabel="Threshold"
                  yLabel="Profit (€)"
                  vLines={[
                    ...(lab.policy.kind === "threshold" ? [{ x: lab.policy.value, color: "#1c1b19", label: "Active" }] : []),
                    ...(lab.breakEvenPolicy.kind === "threshold" ? [{ x: lab.breakEvenPolicy.value, color: "#0072B2", label: "C/V" }] : []),
                  ]}
                />
              </article>
              <article className="card">
                <h2>Confusion matrix</h2>
                <ConfusionMatrix
                  yTest={lab.yTest}
                  testProb={lab.testProb}
                  policy={lab.policy}
                  policySource={lab.policySource}
                  devOofPolicy={lab.devOofPolicy}
                  hindsightPolicy={lab.profit.curve.bestPolicy}
                  callCost={lab.callCost}
                  depositValue={lab.depositValue}
                  trees={lab.metrics.trees}
                  onSelectPolicy={(p, src) => { lab.setPolicy(p); lab.setPolicySource(src); }}
                />
              </article>
              <article className="card">
                <h2>Policy</h2>
                <div className="policy-btns">
                  <button className={lab.policySource === "break-even" ? "chip on" : "chip"} onClick={() => { lab.setPolicy(lab.breakEvenPolicy); lab.setPolicySource("break-even"); }}>Break-even</button>
                  <button className={lab.policySource === "dev-oof" ? "chip on" : "chip"} onClick={lab.selectDevOofPolicy} disabled={!lab.ready || lab.devPolicyBusy}>Select policy (dev OOF)</button>
                  <button className={lab.policy.kind === "call-all" ? "chip on" : "chip"} onClick={() => { lab.setPolicy({ kind: "call-all" }); lab.setPolicySource("manual"); }}>Call all</button>
                  <button className={lab.policy.kind === "call-none" ? "chip on" : "chip"} onClick={() => { lab.setPolicy({ kind: "call-none" }); lab.setPolicySource("manual"); }}>Call none</button>
                  <button className="chip warn" onClick={() => { lab.setPolicy(lab.profit.curve.bestPolicy); lab.setPolicySource("hindsight-test"); }}>Hindsight best (test)</button>
                </div>
                <div className="kpis">
                  <Kpi label="Calls made" value={lab.profit.live.called.toLocaleString()} />
                  <Kpi label="Subscriptions won" value={lab.profit.live.tp.toLocaleString()} />
                  <Kpi label="Total profit" value={euro(lab.profit.live.profit)} />
                  <Kpi label="€ per customer" value={`€${lab.profit.live.profitPerCustomer.toFixed(2)}`} />
                </div>
              </article>
            </div>
          )}

          {tab === "explain" && (
            <div className="lab-grid">
              <article className="card wide">
                <div className="tab-row">
                  <button className={lab.mathTab === "summary" ? "tab on" : "tab"} onClick={() => lab.setMathTab("summary")}>Summary tree</button>
                  <button className={lab.mathTab === "step" ? "tab on" : "tab"} onClick={() => lab.setMathTab("step")}>Boosting step math</button>
                  <button className={lab.mathTab === "customer" ? "tab on" : "tab"} onClick={() => lab.setMathTab("customer")}>One customer</button>
                </div>
                {lab.mathTab === "summary" && (
                  <>
                    <p className="fine">Surrogate match {(lab.surrogateMatch * 100).toFixed(1)}% · R² = {fmt(lab.surrogate?.r2 ?? 0)}</p>
                    <TreeDiagram tree={lab.surrogate?.tree ?? null} mode="surrogate" empty="Grow at least one tree to fit the surrogate." />
                  </>
                )}
                {lab.mathTab === "step" && (
                  <>
                    <label className="slider-label">
                      Round {lab.selectedRound} / {lab.metrics.trees}
                      <input type="range" min={0} max={Math.max(0, lab.metrics.trees)} step={1} value={lab.selectedRound} onChange={(e) => lab.setSelectedRound(Number(e.target.value))} />
                    </label>
                    <MathPanel math={lab.stepMath} hyper={lab.hyper} />
                    <TreeDiagram tree={lab.stepTree} empty="Grow at least one tree, then scrub the round." />
                  </>
                )}
                {lab.mathTab === "customer" && (
                  <>
                    <div className="customer-picks">
                      <select value={lab.customerIndex ?? ""} onChange={(e) => lab.setCustomerIndex(Number(e.target.value))}>
                        {lab.testCustomers.map((c: { rowIndex: number; label: string }) => (
                          <option key={c.rowIndex} value={c.rowIndex}>{c.label}</option>
                        ))}
                      </select>
                      <button className="chip" onClick={() => lab.pickRandom(true)}>Random subscriber</button>
                      <button className="chip" onClick={() => lab.pickRandom(false)}>Random non-subscriber</button>
                    </div>
                    <Waterfall math={lab.customerMath} />
                  </>
                )}
              </article>
              <article className="card">
                <h2>Regularization impact</h2>
                <p className="fine">L1 zeroed leaves, γ-blocked splits, L2 shrinkage. <Link to="/learn/06/regularization">Explained in Chapter 6</Link></p>
                <ImportanceChart items={lab.importance} regStats={lab.regStats} trees={lab.metrics.trees} />
              </article>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
