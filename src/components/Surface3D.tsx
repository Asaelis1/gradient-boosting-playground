import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { formatAxisTick } from "../ml/features";
import { policyLabel } from "../ml/metrics";
import { FEATURE_UNITS, type DecisionPolicy, type SurfaceGrid } from "../types";

interface Props {
  grid: SurfaceGrid | null;
  policy: DecisionPolicy;
  showThresholdPlane: boolean;
  onToggleThresholdPlane: (v: boolean) => void;
  onSwitchTo2D: () => void;
}

/** Explicit 0..1 probability color map (orange -> cream -> deep blue) matching 0..1 scale. */
function probColor01(p: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, p));
  // 0.0: #e86b25 (232,107,37), 0.35: #f7f4eb (247,244,235), 1.0: #0a6eb4 (10,110,180)
  if (u < 0.35) {
    const k = u / 0.35;
    return [
      (232 + (247 - 232) * k) / 255,
      (107 + (244 - 107) * k) / 255,
      (37 + (235 - 37) * k) / 255,
    ];
  }
  const k = (u - 0.35) / 0.65;
  return [
    (247 + (10 - 247) * k) / 255,
    (244 + (110 - 244) * k) / 255,
    (235 + (180 - 235) * k) / 255,
  ];
}

interface HoverInfo {
  x: number;
  y: number;
  z: number;
  ix: number;
  iy: number;
}

export function Surface3D({
  grid,
  policy,
  showThresholdPlane,
  onToggleThresholdPlane,
  onSwitchTo2D,
}: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [hover, setHover] = useState<HoverInfo | null>(null);

  const resetCamera = () => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    cam.position.set(1.55, 1.35, 1.55);
    ctrl.target.set(0, 0.35, 0);
    ctrl.update();
  };

  const topView = () => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    cam.position.set(0, 2.5, 0.01);
    ctrl.target.set(0, 0.35, 0);
    ctrl.update();
  };

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !grid) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : "WebGL unavailable in this browser.");
      return;
    }
    setWebglError(null);

    const width = Math.max(300, host.clientWidth || 420);
    const height = 340;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xfaf8f4);

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 50);
    camera.position.set(1.55, 1.35, 1.55);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = true;
    controls.enableZoom = true;
    controls.target.set(0, 0.35, 0);
    controls.update();
    controlsRef.current = controls;

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.78));
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.55);
    dirLight.position.set(2.5, 4.0, 2.0);
    scene.add(dirLight);

    // Base grid & 0..1 Z axis frame (X in [-0.7, 0.7], Y_axis -> Z_world in [-0.7, 0.7], Prob -> Y_world in [0, 1])
    const SPAN = 1.4;
    const HALF = SPAN / 2;
    const baseGrid = new THREE.GridHelper(SPAN, 6, 0xc8c0b4, 0xe4dfd5);
    baseGrid.position.y = 0;
    scene.add(baseGrid);

    // Vertical Z-axis ticks at 0, 0.25, 0.5, 0.75, 1.0
    const frameMat = new THREE.LineBasicMaterial({ color: 0x9c9488 });
    const zAxisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-HALF, 0, -HALF),
      new THREE.Vector3(-HALF, 1, -HALF),
      new THREE.Vector3(-HALF, 1, HALF),
      new THREE.Vector3(-HALF, 0, HALF),
    ]);
    scene.add(new THREE.Line(zAxisGeo, frameMat));

    // Build exact surface mesh from shared SurfaceGrid (zero interpolation mismatch vs 2D!)
    const N = grid.size;
    const positions = new Float32Array(N * N * 3);
    const colors = new Float32Array(N * N * 3);

    for (let iy = 0; iy < N; iy++) {
      // iy=0 is yMax, iy=N-1 is yMin (same convention as 2D Heatmap!)
      const fy = 1 - iy / (N - 1); // 1 at yMax, 0 at yMin
      const worldZ = HALF - fy * SPAN; // yMin at +HALF (front), yMax at -HALF (back)
      for (let ix = 0; ix < N; ix++) {
        const fx = ix / (N - 1);
        const worldX = -HALF + fx * SPAN;
        const p = Math.max(0, Math.min(1, grid.values[iy * N + ix] ?? 0));
        const idx = (iy * N + ix) * 3;
        positions[idx] = worldX;
        positions[idx + 1] = p; // Explicit 0..1 Z height!
        positions[idx + 2] = worldZ;
        const [r, g, b] = probColor01(p);
        colors[idx] = r;
        colors[idx + 1] = g;
        colors[idx + 2] = b;
      }
    }

    const indices: number[] = [];
    for (let iy = 0; iy < N - 1; iy++) {
      for (let ix = 0; ix < N - 1; ix++) {
        const a = iy * N + ix;
        const b = a + 1;
        const c = (iy + 1) * N + ix;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }

    const surfGeo = new THREE.BufferGeometry();
    surfGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    surfGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    surfGeo.setIndex(indices);
    surfGeo.computeVertexNormals();

    const surfMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.65,
      metalness: 0.05,
      side: THREE.DoubleSide,
    });
    const surfMesh = new THREE.Mesh(surfGeo, surfMat);
    scene.add(surfMesh);

    // Subtle wireframe overlay
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x3b3630,
      wireframe: true,
      transparent: true,
      opacity: 0.12,
    });
    const wireMesh = new THREE.Mesh(surfGeo, wireMat);
    scene.add(wireMesh);

    // Optional threshold plane consistent with explicit DecisionPolicy
    let planeMesh: THREE.Mesh | null = null;
    if (showThresholdPlane) {
      if (policy.kind === "threshold" && policy.value >= 0 && policy.value <= 1) {
        const pGeo = new THREE.PlaneGeometry(SPAN, SPAN);
        const pMat = new THREE.MeshBasicMaterial({
          color: 0xd9480f,
          transparent: true,
          opacity: 0.24,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        planeMesh = new THREE.Mesh(pGeo, pMat);
        planeMesh.rotation.x = -Math.PI / 2;
        planeMesh.position.y = policy.value;
        scene.add(planeMesh);
      } else if (policy.kind === "call-all") {
        const pGeo = new THREE.PlaneGeometry(SPAN, SPAN);
        const pMat = new THREE.MeshBasicMaterial({
          color: 0x16803c,
          transparent: true,
          opacity: 0.2,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        planeMesh = new THREE.Mesh(pGeo, pMat);
        planeMesh.rotation.x = -Math.PI / 2;
        planeMesh.position.y = 0.002;
        scene.add(planeMesh);
      }
      // For call-none: no region is called, so no plane intersects [0, 1]
    }

    // Raycaster for exact numeric hover readout
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const onPointerMove = (ev: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(surfMesh, false);
      if (hits.length === 0) {
        setHover(null);
        return;
      }
      const pt = hits[0].point;
      const fx = Math.max(0, Math.min(1, (pt.x + HALF) / SPAN));
      const fy = Math.max(0, Math.min(1, (HALF - pt.z) / SPAN));
      const ix = Math.round(fx * (N - 1));
      const iy = Math.round((1 - fy) * (N - 1));
      const xv = grid.xMin + fx * (grid.xMax - grid.xMin);
      const yv = grid.yMin + fy * (grid.yMax - grid.yMin);
      const zv = grid.values[iy * N + ix] ?? pt.y;
      setHover({ x: xv, y: yv, z: zv, ix, iy });
    };
    const onPointerLeave = () => setHover(null);
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("pointerleave", onPointerLeave);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      const w = Math.max(300, host.clientWidth || 420);
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    });
    ro.observe(host);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerleave", onPointerLeave);
      controls.dispose();
      surfGeo.dispose();
      surfMat.dispose();
      wireMat.dispose();
      if (planeMesh) {
        planeMesh.geometry.dispose();
        (planeMesh.material as THREE.Material).dispose();
      }
      renderer.dispose();
    };
  }, [grid, policy, showThresholdPlane]);

  if (webglError) {
    return (
      <div className="surface3d-fallback">
        <p>3D WebGL view unavailable ({webglError}).</p>
        <button type="button" onClick={onSwitchTo2D}>
          Switch to 2D surface
        </button>
      </div>
    );
  }

  const xUnit = grid ? FEATURE_UNITS[grid.xAxis] : "";
  const yUnit = grid ? FEATURE_UNITS[grid.yAxis] : "";

  return (
    <div className="surface3d-wrap">
      <div className="surface3d-toolbar">
        <div className="surface3d-btns">
          <button type="button" onClick={resetCamera}>
            Reset camera
          </button>
          <button type="button" onClick={topView}>
            Top view
          </button>
          <label className="surface3d-check">
            <input
              type="checkbox"
              checked={showThresholdPlane}
              onChange={(e) => onToggleThresholdPlane(e.target.checked)}
            />
            Threshold plane ({policyLabel(policy)})
          </label>
        </div>
        {grid && (
          <span className="surface3d-meta">
            Run #{grid.runId} · Pre v{grid.preprocessorVersion} · Tree #{grid.round} · {grid.size}×{grid.size} grid
          </span>
        )}
      </div>

      <div className="surface3d-canvas" ref={hostRef} aria-label="Interactive 3D probability surface" />

      <div className="surface3d-readout">
        {hover && grid ? (
          <span>
            <strong>Hover:</strong> {grid.xAxis} ({xUnit}) = <code>{formatAxisTick(grid.xAxis, hover.x)}</code> ·{" "}
            {grid.yAxis} ({yUnit}) = <code>{formatAxisTick(grid.yAxis, hover.y)}</code> ·{" "}
            <strong>P(subscribe)</strong> = <code>{hover.z.toFixed(4)}</code>
          </span>
        ) : (
          <span>
            Drag to rotate · Scroll to zoom · Right-drag to pan · Z axis = P(subscribe) on explicit 0.0–1.0 scale
          </span>
        )}
      </div>

      <div className="surface3d-legend">
        <span className="cbar-label">0.00</span>
        <span className="cbar-grad" />
        <span className="cbar-label">1.00</span>
        <span className="surface3d-note">
          {policy.kind === "call-none" && showThresholdPlane
            ? "Policy: Call none — no plane inside [0, 1] (no region called). "
            : policy.kind === "call-all" && showThresholdPlane
              ? "Policy: Call all — plane at Z = 0 (entire surface called). "
              : ""}
          {grid
            ? `Averaged over ${grid.backgroundSize} fixed dev background rows (prediction surface, not causal). X: ${grid.xAxis} (${xUnit}), Y: ${grid.yAxis} (${yUnit}).`
            : "Computing 3D surface…"}
        </span>
      </div>
    </div>
  );
}
