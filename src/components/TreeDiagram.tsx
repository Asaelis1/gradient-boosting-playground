import type { TreeNodeJSON } from "../types";

interface Laid {
  node: TreeNodeJSON;
  x: number;
  y: number;
  children: Laid[];
}

function layout(node: TreeNodeJSON, depth: number, cursor: { x: number }): Laid {
  if (node.leaf || !node.left || !node.right) {
    const x = cursor.x;
    cursor.x += 1;
    return { node, x, y: depth, children: [] };
  }
  const left = layout(node.left, depth + 1, cursor);
  const right = layout(node.right, depth + 1, cursor);
  return { node, x: (left.x + right.x) / 2, y: depth, children: [left, right] };
}

function collect(laid: Laid, nodes: Laid[], edges: { a: Laid; b: Laid }[]): void {
  nodes.push(laid);
  for (const child of laid.children) {
    edges.push({ a: laid, b: child });
    collect(child, nodes, edges);
  }
}

function label(node: TreeNodeJSON, mode: "boost" | "surrogate"): string {
  if (node.leaf) {
    if (mode === "surrogate") return `p = ${node.value.toFixed(2)}`;
    if (node.zeroed) return "leaf 0.00 · L1";
    return `leaf ${node.value >= 0 ? "+" : ""}${node.value.toFixed(2)}`;
  }
  if (node.missingOnly) {
    const nm = (node.feature ?? "").length > 14 ? (node.feature ?? "").slice(0, 13) + "…" : (node.feature ?? "");
    return node.missingLeft ? nm + " missing? →L" : nm + " missing? →R";
  }
  const thr = node.threshold ?? 0;
  const t = Math.abs(thr) >= 100 ? thr.toFixed(0) : thr.toFixed(2);
  const name = (node.feature ?? "").length > 16 ? `${(node.feature ?? "").slice(0, 15)}…` : (node.feature ?? "");
  return `${name} ≤ ${t}`;
}

export function TreeDiagram({
  tree,
  mode = "boost",
  empty = "Step or play to grow the first tree from the residuals.",
}: {
  tree: TreeNodeJSON | null;
  mode?: "boost" | "surrogate";
  empty?: string;
}) {
  if (!tree) {
    return <div className="tree-empty">{empty}</div>;
  }
  const cursor = { x: 0 };
  const root = layout(tree, 0, cursor);
  const nodes: Laid[] = [];
  const edges: { a: Laid; b: Laid }[] = [];
  collect(root, nodes, edges);
  const width = Math.max(640, cursor.x * 132 + 40);
  const height = Math.max(200, (Math.max(...nodes.map((n) => n.y)) + 1) * 78);
  const X = (x: number) => 66 + x * 132;
  const Y = (y: number) => 30 + y * 78;
  const hint =
    mode === "surrogate"
      ? "Leaves are the surrogate’s predicted P(subscribe). This compact tree distills the whole additive ensemble."
      : "Scroll sideways to inspect every split. Leaf values are the shrunk log-odds update η · h(x). Grey leaves were driven to zero by L1.";

  return (
    <div className="tree-scroll">
      <div className="tree-hint">{hint}</div>
      <svg width={width} height={height} className="tree-svg">
        {edges.map((e, i) => (
          <line
            key={i}
            x1={X(e.a.x)}
            y1={Y(e.a.y) + 16}
            x2={X(e.b.x)}
            y2={Y(e.b.y) - 16}
            stroke="#cfc6b6"
            strokeWidth={1.4}
          />
        ))}
        {nodes.map((n, i) => {
          const leaf = n.node.leaf;
          const pos = n.node.value >= (mode === "surrogate" ? 0.12 : 0);
          const zeroed = Boolean(n.node.zeroed);
          return (
            <g key={i} transform={`translate(${X(n.x)}, ${Y(n.y)})`}>
              <rect
                x={-60}
                y={-16}
                width={120}
                height={32}
                rx={6}
                fill={zeroed ? "#ece7dc" : leaf ? (pos ? "#d7ebf7" : "#fde4d2") : "#fff"}
                stroke={zeroed ? "#9a9386" : leaf ? (pos ? "#0877bd" : "#f47521") : "#b9b1a3"}
              />
              <text textAnchor="middle" y={4} fontSize={10} fill="#2b2a27" fontFamily="IBM Plex Sans, sans-serif">
                {label(n.node, mode)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
