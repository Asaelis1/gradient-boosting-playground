import type { Hyperparams, StepMath } from "../types";

function n(v: number, d = 3): string {
  return Number.isFinite(v) ? v.toFixed(d) : "—";
}

function sign(v: number): string {
  return v > 0 ? "+" : v < 0 ? "−" : "";
}

export function MathPanel({ math, hyper }: { math: StepMath | null; hyper: Hyperparams }) {
  const alpha = hyper.l1;
  const lambda = hyper.l2;
  const gamma = hyper.minSplitGain;
  const ex = math?.example;
  const split = math?.split;
  const leaf = math?.leaf;

  const soft = leaf ? Math.max(0, Math.abs(leaf.g) - alpha) : 0;
  const leafSign = leaf ? (leaf.g > 0 ? "−" : leaf.g < 0 ? "+" : "") : "";

  return (
    <div className="math-panel">
      <h3>Math Behind This Step</h3>
      {math && (
        <div className="math-align-badge">
          {math.customerLabel}
        </div>
      )}
      <div className="math-eq">
        <div className="math-formula">
          F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + <span className="sym eta">η</span> · h<sub>m</sub>(x)
          {"   "}
          p<sub>m</sub>(x) = 1 / (1 + e<sup>−F<sub>m</sub>(x)</sup>)
        </div>
        <p>Each tree nudges the log-odds, then the sigmoid turns that score into P(subscribe).</p>
        {ex && (
          <div className="math-live">
            Customer #{ex.rowIndex}: F<sub>m−1</sub> = {n(ex.fPrev)} → F<sub>m</sub> = {n(ex.fNow)}, p
            <sub>m−1</sub> = {n(ex.pPrev)} → p<sub>m</sub> = {n(ex.pNow)}
          </div>
        )}
      </div>

      <div className="math-eq">
        <div className="math-formula">
          g<sub>i</sub> = ∂ℓ/∂F = p<sub>i</sub> − y<sub>i</sub>
          {"    "}
          h<sub>i</sub> = ∂²ℓ/∂F² = p<sub>i</sub>(1 − p<sub>i</sub>)
        </div>
        <p>
          The gradient is the first derivative (probability error); the Hessian is the <strong>second derivative (curvature)</strong> of log-loss with respect to log-odds — steepest (0.25) at p = 0.5 and flat near 0 or 1, scaling each Newton step by 1 / (H<sub>j</sub> + λ).
        </p>
        {ex && (
          <div className="math-live">
            y = {ex.y}, p = {n(ex.pPrev)} → g = {n(ex.pPrev)} − {ex.y} = {n(ex.g)}, h = {n(ex.pPrev)}(1 − {n(ex.pPrev)}) ={" "}
            {n(ex.h)}
          </div>
        )}
      </div>

      <div className="math-eq">
        <div className="math-formula">
          w<sub>j</sub>* = − sign(G<sub>j</sub>) · max(|G<sub>j</sub>| − <span className="sym alpha">α</span>, 0) / (H
          <sub>j</sub> + <span className="sym lambda">λ</span>)
        </div>
        <p>
          The leaf weight moves opposite the summed gradient, damped by curvature H<sub>j</sub> + λ; L1 (α) shrinks weak leaves to exact zero.
        </p>
        {leaf && (
          <div className="math-live">
            {math?.alignedWithCustomer ? "Customer's leaf: " : "Example leaf: "}
            G<sub>j</sub> = {n(leaf.g)}, H<sub>j</sub> = {n(leaf.h)}, <span className="sym alpha">α</span> = {alpha},{" "}
            <span className="sym lambda">λ</span> = {lambda} → w<sub>j</sub>* = {leafSign}
            {n(soft)} / ({n(leaf.h)} + {lambda}) = {n(leaf.weight)}
            {" · "}
            <span className="sym eta">η</span> w = {n(leaf.shrunk)}
          </div>
        )}
      </div>

      <div className="math-eq">
        <div className="math-formula">
          Gain = ½ · [ G̃<sub>L</sub>²/(H<sub>L</sub>+<span className="sym lambda">λ</span>) + G̃
          <sub>R</sub>²/(H<sub>R</sub>+<span className="sym lambda">λ</span>) − G̃<sub>P</sub>²/(H
          <sub>P</sub>+<span className="sym lambda">λ</span>) ] − <span className="sym gamma">γ</span>
        </div>
        <p>A split is kept only when it improves the regularized leaf scores by more than the min-split-gain hurdle γ.</p>
        {split && (
          <div className="math-live">
            {math?.alignedWithCustomer ? "First split on customer's path" : "Split"} ({split.feature}): G<sub>L</sub>={n(split.leftG)}, H<sub>L</sub>={n(split.leftH)}, G<sub>R</sub>=
            {n(split.rightG)}, H<sub>R</sub>={n(split.rightH)}, G<sub>P</sub>={n(split.parentG)}, H<sub>P</sub>=
            {n(split.parentH)} → raw gain {n(split.rawGain)} − <span className="sym gamma">γ</span> {gamma} ={" "}
            {sign(split.gainAfterGamma)}
            {n(Math.abs(split.gainAfterGamma))}
          </div>
        )}
        {!split && <div className="math-live">Root-only tree or no split on this round.</div>}
      </div>
    </div>
  );
}
