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
          g<sub>i</sub> = p<sub>i</sub> − y<sub>i</sub>
          {"    "}
          h<sub>i</sub> = p<sub>i</sub>(1 − p<sub>i</sub>)
        </div>
        <p>The gradient is the current probability error; the Hessian says how confident that probability already is.</p>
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
        <p>A leaf moves opposite the summed gradient, and L1 can shrink a weak leaf update to exact zero.</p>
        {leaf && (
          <div className="math-live">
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
            Split on {split.feature}: G<sub>L</sub>={n(split.leftG)}, H<sub>L</sub>={n(split.leftH)}, G<sub>R</sub>=
            {n(split.rightG)}, H<sub>R</sub>={n(split.rightH)}, G<sub>P</sub>={n(split.parentG)}, H<sub>P</sub>=
            {n(split.parentH)} → raw gain {n(split.rawGain)} − <span className="sym gamma">γ</span> {gamma} ={" "}
            {sign(split.gainAfterGamma)}
            {n(Math.abs(split.gainAfterGamma))}
          </div>
        )}
        {!split && <div className="math-live">Grow a tree to plug this round’s split numbers into the gain formula.</div>}
      </div>
    </div>
  );
}
