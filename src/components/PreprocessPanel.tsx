import {
  CONTINUOUS_PREPROCESS_FEATURES,
  type ContinuousPreprocessFeature,
  type ExtremeMode,
  type ImputeMode,
  type MaskDemoReport,
  type PreprocessConfig,
  type PreprocessReport,
} from "../types";

interface Props {
  config: PreprocessConfig;
  report: PreprocessReport | null;
  pyodideStatus: string | null;
  maskDemoReport: MaskDemoReport | null;
  maskDemoRunning: boolean;
  onChange: (next: PreprocessConfig) => void;
  onRunMaskDemo: () => void;
}

function fmtNum(v: number | null | undefined, d = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return v.toFixed(d);
}

export function PreprocessPanel({
  config,
  report,
  pyodideStatus,
  maskDemoReport,
  maskDemoRunning,
  onChange,
  onRunMaskDemo,
}: Props) {
  const toggleFeature = (feat: ContinuousPreprocessFeature) => {
    const has = config.extremeFeatures.includes(feat);
    const next = has
      ? config.extremeFeatures.filter((f) => f !== feat)
      : [...config.extremeFeatures, feat];
    onChange({ ...config, extremeFeatures: next });
  };

  return (
    <div className="preprocess-panel">
      <div className="pre-grid">
        {/* Extreme Values */}
        <div className="pre-section">
          <div className="pre-head">
            <h3>Preprocessing → Extreme values</h3>
            {report && <span className="pre-ver">Pipeline v{report.version}</span>}
          </div>
          <p className="pre-sub">
            Fit on training/fold rows only; validation &amp; test transformed without refitting. Separate from display-only plot-axis clipping.
          </p>

          <div className="seg small">
            {(
              [
                ["none", "None (raw)"],
                ["winsorize", "Winsorize (train-fitted)"],
                ["signed_log", "Signed log"],
              ] as [ExtremeMode, string][]
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                className={config.extremeMode === mode ? "active" : ""}
                onClick={() => onChange({ ...config, extremeMode: mode })}
              >
                {label}
              </button>
            ))}
          </div>

          {config.extremeMode === "winsorize" && (
            <div className="pre-inline-knobs">
              <label>
                Lower %
                <input
                  type="number"
                  min={0.1}
                  max={49}
                  step={0.5}
                  value={config.winsorLowerPct}
                  onChange={(e) => {
                    const v = Math.min(49, Math.max(0.1, Number(e.target.value) || 1));
                    onChange({ ...config, winsorLowerPct: v });
                  }}
                />
              </label>
              <label>
                Upper %
                <input
                  type="number"
                  min={51}
                  max={99.9}
                  step={0.5}
                  value={config.winsorUpperPct}
                  onChange={(e) => {
                    const v = Math.min(99.9, Math.max(51, Number(e.target.value) || 99));
                    onChange({ ...config, winsorUpperPct: v });
                  }}
                />
              </label>
            </div>
          )}

          {config.extremeMode !== "none" && (
            <div className="pre-feat-checks">
              <span>Eligible numeric features:</span>
              {CONTINUOUS_PREPROCESS_FEATURES.map((feat) => (
                <label key={feat} className="pre-check">
                  <input
                    type="checkbox"
                    checked={config.extremeFeatures.includes(feat)}
                    onChange={() => toggleFeature(feat)}
                  />
                  {feat}
                </label>
              ))}
              <small className="pre-guard-note">
                <code>pdays = -1</code> (“never contacted”) is a structural sentinel and is never capped or log-transformed; categories, year, and flags are excluded.
              </small>
            </div>
          )}

          {report && report.extremeReports.length > 0 && (
            <div className="pre-report">
              <table className="pre-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Fitted bounds</th>
                    <th>Changed (dev)</th>
                    <th>Before [min / med / max]</th>
                    <th>After [min / med / max]</th>
                  </tr>
                </thead>
                <tbody>
                  {report.extremeReports.map((er) => (
                    <tr key={er.feature}>
                      <td><strong>{er.feature}</strong></td>
                      <td>
                        {er.lowerBound !== null && er.upperBound !== null
                          ? `[${fmtNum(er.lowerBound, 1)}, ${fmtNum(er.upperBound, 1)}]`
                          : "sign(x)·log1p(|x|)"}
                      </td>
                      <td>
                        {er.changedCount} ({er.pctChanged.toFixed(1)}%)
                        {er.mode === "winsorize" && (
                          <small> · ↓{er.cappedLowCount} ↑{er.cappedHighCount}</small>
                        )}
                      </td>
                      <td>
                        {fmtNum(er.before.min, 1)} / {fmtNum(er.before.median, 1)} / {fmtNum(er.before.max, 1)}
                      </td>
                      <td>
                        {fmtNum(er.after.min, 2)} / {fmtNum(er.after.median, 2)} / {fmtNum(er.after.max, 2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {report.extremeReports[0]?.examples.length > 0 && (
                <div className="pre-examples">
                  <strong>Example changed dev rows ({report.extremeReports[0].feature}):</strong>{" "}
                  {report.extremeReports[0].examples
                    .slice(0, 4)
                    .map((ex) => `#${ex.rowId}: ${fmtNum(ex.before, 1)} → ${fmtNum(ex.after, 2)}`)
                    .join(" · ")}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Missing Values */}
        <div className="pre-section">
          <div className="pre-head">
            <h3>Preprocessing → Missing values</h3>
            {report?.imputeReport.sklearnVersion && (
              <span className="pre-ver">
                sklearn {report.imputeReport.sklearnVersion} · Pyodide {report.imputeReport.pyodideVersion}
              </span>
            )}
          </div>
          <p className="pre-sub">
            Fit inside each CV training fold &amp; dev split only; never uses label <code>y</code> or leakage feature <code>duration</code>.
          </p>

          <div className="seg small">
            {(
              [
                ["native", "Native tree routing"],
                ["median", "Median (fold-local)"],
                ["iterative_sklearn", "Learned: sklearn IterativeImputer"],
              ] as [ImputeMode, string][]
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                className={config.imputeMode === mode ? "active" : ""}
                onClick={() => onChange({ ...config, imputeMode: mode })}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="pre-inline-knobs">
            <label className="pre-check">
              <input
                type="checkbox"
                checked={config.addMissingIndicators}
                onChange={(e) => onChange({ ...config, addMissingIndicators: e.target.checked })}
              />
              Add missingness indicators
            </label>
            {config.imputeMode === "iterative_sklearn" && (
              <>
                <label>
                  Max iter
                  <input
                    type="number"
                    min={1}
                    max={50}
                    step={1}
                    value={config.iterMaxIter}
                    onChange={(e) => onChange({ ...config, iterMaxIter: Math.max(1, Math.min(50, Number(e.target.value) || 10)) })}
                  />
                </label>
                <label>
                  Seed
                  <input
                    type="number"
                    min={0}
                    max={9999}
                    step={1}
                    value={config.iterSeed}
                    onChange={(e) => onChange({ ...config, iterSeed: Math.max(0, Number(e.target.value) || 42) })}
                  />
                </label>
                <label>
                  Init
                  <select
                    value={config.iterInitialStrategy}
                    onChange={(e) => onChange({ ...config, iterInitialStrategy: e.target.value as "mean" | "median" })}
                  >
                    <option value="median">median</option>
                    <option value="mean">mean</option>
                  </select>
                </label>
              </>
            )}
          </div>

          {pyodideStatus && <div className="pyodide-status">{pyodideStatus}</div>}

          {report && (
            <div className="pre-report">
              <div className="pre-meta-line">
                <span><strong>Runtime:</strong> {report.imputeReport.runtimeLabel}</span>
                <span><strong>Fit time:</strong> {report.imputeReport.runtimeMs.toFixed(1)} ms</span>
                {report.imputeReport.iterations !== null && (
                  <span><strong>Iterations:</strong> {report.imputeReport.iterations}</span>
                )}
                <span>
                  <strong>Filled cells:</strong> {report.imputeReport.filledCellsTrain} dev / {report.imputeReport.filledCellsTest} test
                </span>
              </div>

              {report.imputeReport.warnings.length > 0 && (
                <div className="pre-warnings">
                  {report.imputeReport.warnings.map((w, idx) => (
                    <div key={idx} className="pre-warn-item">⚠ {w}</div>
                  ))}
                </div>
              )}

              <details className="pre-details">
                <summary>Missingness eligibility summary ({report.imputeReport.missingSummaries.length} items)</summary>
                <table className="pre-table">
                  <thead>
                    <tr>
                      <th>Column</th>
                      <th>Dev missing</th>
                      <th>Test missing</th>
                      <th>Eligible?</th>
                      <th>Treatment</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.imputeReport.missingSummaries.map((ms) => (
                      <tr key={ms.column}>
                        <td><code>{ms.column}</code></td>
                        <td>{ms.trainMissing.toLocaleString()}</td>
                        <td>{ms.testMissing.toLocaleString()}</td>
                        <td>{ms.eligible ? "Yes" : "No"}</td>
                        <td>{ms.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </details>

              <div className="mask-demo-bar">
                <button type="button" onClick={onRunMaskDemo} disabled={maskDemoRunning}>
                  {maskDemoRunning
                    ? "Running MCAR Masking Demo (Pyodide sklearn)…"
                    : "Run Artificial-Masking Demo (10% MCAR on dev)"}
                </button>
                <small>
                  Hides 10% of known dev numeric values to measure Median vs scikit-learn IterativeImputer (BayesianRidge) reconstruction error.
                </small>
              </div>

              {maskDemoReport && (
                <div className="mask-demo-results">
                  <div className="pre-warn-item">
                    <strong>Demo assumptions:</strong> {maskDemoReport.assumptionNote} (n={maskDemoReport.nDevRows}, seed={maskDemoReport.seed}, {maskDemoReport.runtimeMs.toFixed(0)} ms
                    {maskDemoReport.sklearnVersion ? `, sklearn ${maskDemoReport.sklearnVersion}, ${maskDemoReport.learnedIterations} iter` : ""})
                  </div>
                  <table className="pre-table">
                    <thead>
                      <tr>
                        <th>Column</th>
                        <th>Masked</th>
                        <th>Median RMSE / MAE</th>
                        <th>sklearn IterativeImputer RMSE / MAE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {maskDemoReport.columns.map((c) => (
                        <tr key={c.column}>
                          <td><strong>{c.column}</strong></td>
                          <td>{c.maskedCount}</td>
                          <td>{fmtNum(c.medianRmse, 2)} / {fmtNum(c.medianMae, 2)}</td>
                          <td>
                            {c.learnedRmse !== null
                              ? `${fmtNum(c.learnedRmse, 2)} / ${fmtNum(c.learnedMae, 2)}`
                              : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {maskDemoReport.examples.length > 0 && (
                    <div className="pre-examples">
                      <strong>Example masked dev cells:</strong>{" "}
                      {maskDemoReport.examples.slice(0, 3).map((ex) => (
                        <span key={`${ex.rowId}-${ex.column}`}>
                          #{ex.rowId} {ex.column}: truth={fmtNum(ex.truth, 1)}, median={fmtNum(ex.medianPred, 1)}, sklearn={fmtNum(ex.learnedPred, 1)}{" · "}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
