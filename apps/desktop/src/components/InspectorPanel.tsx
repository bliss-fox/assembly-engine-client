import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpFromLine,
  CheckCircle2,
  Cpu,
  Eye,
  EyeOff,
  Hammer,
  Magnet,
  Pause,
  Play,
  Plus,
  Server,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Wrench,
  Zap,
} from "lucide-react";
import type {
  ComputeCapabilities,
  CorridorReport,
  EngineStateSnapshot,
  L4ADynamicsResult,
  L4BInsertionResult,
  L4BMonteCarloResult,
  MechanismSolveResult,
  PickedTarget,
  PortDatum,
  StaticVerificationReport,
  SweepResult,
  SweptVerificationReport,
} from "../types/engine";
import { InsertionForceChart, MonteCarloScatterChart } from "./InsertionForceChart";
import { MotorTorqueChart } from "./MotorTorqueChart";

export type InspectorTab = "snap" | "edit" | "stack" | "ports" | "l2" | "l3" | "l4a" | "l4b" | "stm";

interface InspectorPanelProps {
  snapshot: EngineStateSnapshot | null;
  activeTab: InspectorTab;
  onChangeTab: (tab: InspectorTab) => void;
  selectedInstanceId: string | null;
  selectedPortUuid: string | null;
  pickedTarget: PickedTarget | null;
  busy: boolean;
  lastSolve: MechanismSolveResult | null;
  lastSweep: SweepResult | null;
  sweepPlaying: boolean;
  sweepFraction: number;
  staticReport: StaticVerificationReport | null;
  sweptReport: SweptVerificationReport | null;
  corridorReport: CorridorReport | null;
  dynamicsResult: L4ADynamicsResult | null;
  dynamicsFrameIdx: number;
  computeCaps: ComputeCapabilities | null;
  l4bInsertion: L4BInsertionResult | null;
  l4bMonteCarlo: L4BMonteCarloResult | null;
  onSnapMate: (params: {
    parent_instance_id: string;
    parent_port_uuid: string;
    child_instance_id: string;
    child_port_uuid: string;
    flipped?: boolean;
    step_rotation_deg?: number;
  }) => void;
  onProjectHolesAndFasteners: (params: {
    source_instance_id: string;
    source_port_uuid: string;
    target_instance_id: string;
    target_port_uuid?: string;
    hole_kind: string;
    auto_fasteners: boolean;
    include_washers: boolean;
  }) => void;
  onAddModifier: (definitionId: string, modifier: Record<string, unknown>, instanceId?: string) => void;
  onCreateStockBridge: (params: Record<string, unknown>) => void;
  onToggleModifier: (definitionId: string, opId: string, enabled: boolean) => void;
  onRemoveModifier: (definitionId: string, opId: string) => void;
  onCreatePortFromFace: (definitionId: string, faceId: number, interfaceType: string) => void;
  onUpdateStiffness: (definitionId: string, portUuid: string, kDiag: number[]) => void;
  onSolveKinematics: (driveTargets?: Record<string, number>) => void;
  onSweepKinematics: (driveJointId?: string) => void;
  onScrubDrive: (jointId: string, value: number, fraction: number) => void;
  onToggleSweepPlay: () => void;
  onToggleObstacle: () => void;
  onVerifyL3Static: () => void;
  onVerifyL3Swept: () => void;
  onVerifyL3Corridor: (instanceId: string, axis: [number, number, number], distanceMm: number) => void;
  onJumpToCollisionFrame: (stepIndex: number) => void;
  onRunL4ADynamics: (config: Record<string, unknown>) => void;
  onRunL4BInsertion: (params: {
    config: Record<string, unknown>;
    definition_id?: string | null;
    port_uuid?: string | null;
    inject_l4a_deflection: boolean;
  }) => void;
  onRunL4BMonteCarlo: (params: {
    config: Record<string, unknown>;
    num_trials: number;
    sigma_offset_mm: number;
    sigma_tilt_mrad: number;
    inject_l4a_deflection: boolean;
  }) => void;
  onConfigureRemoteOffload: (url: string | null, enabled: boolean) => void;
}

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  snapshot,
  activeTab,
  onChangeTab,
  selectedInstanceId,
  selectedPortUuid,
  pickedTarget,
  busy,
  lastSolve,
  lastSweep,
  sweepPlaying,
  sweepFraction,
  staticReport,
  sweptReport,
  corridorReport,
  dynamicsResult,
  dynamicsFrameIdx,
  computeCaps,
  l4bInsertion,
  l4bMonteCarlo,
  onSnapMate,
  onProjectHolesAndFasteners,
  onAddModifier,
  onCreateStockBridge,
  onToggleModifier,
  onRemoveModifier,
  onCreatePortFromFace,
  onUpdateStiffness,
  onSolveKinematics,
  onSweepKinematics,
  onScrubDrive,
  onToggleSweepPlay,
  onToggleObstacle,
  onVerifyL3Static,
  onVerifyL3Swept,
  onVerifyL3Corridor,
  onJumpToCollisionFrame,
  onRunL4ADynamics,
  onRunL4BInsertion,
  onRunL4BMonteCarlo,
  onConfigureRemoteOffload,
}) => {
  const doc = snapshot?.document ?? null;
  const selectedInst = selectedInstanceId && doc ? doc.instances[selectedInstanceId] : null;
  const selectedDef = selectedInst && doc ? doc.definitions[selectedInst.definition_id] : null;
  const selectedPort: PortDatum | null =
    selectedDef?.ports.find((p) => p.port_uuid === selectedPortUuid) ?? selectedDef?.ports[0] ?? null;

  // In-Place 5 Ops form states
  const [holeKind, setHoleKind] = useState("tapped");
  const [autoFasteners, setAutoFasteners] = useState(true);
  const [includeWashers, setIncludeWashers] = useState(true);

  const [cutShape, setCutShape] = useState("obround_slot");
  const [cutWidth, setCutWidth] = useState(12);
  const [cutLength, setCutLength] = useState(32);
  const [cutOffX, setCutOffX] = useState(64);
  const [cutOffY, setCutOffY] = useState(0);

  const [cfMode, setCfMode] = useState("chamfer");
  const [cfSize, setCfSize] = useState(1.0);

  const [faceOffsetMm, setFaceOffsetMm] = useState(4.0);

  const [bridgeKind, setBridgeKind] = useState("plate");
  const [bridgeW, setBridgeW] = useState(90);
  const [bridgeD, setBridgeD] = useState(90);
  const [bridgeT, setBridgeT] = useState(10);

  // Port stiffness editor
  const [kScale, setKScale] = useState(1.0);

  // L3 axial insertion corridor form state
  const [corridorAxisKey, setCorridorAxisKey] = useState("+Z");
  const [corridorDistMm, setCorridorDistMm] = useState(80);

  // L4-A Multibody Dynamics & Motor τ-ω form state
  const [motorPreset, setMotorPreset] = useState("servo_400w_standard");
  const [dynProfile, setDynProfile] = useState("trapezoidal");
  const [dynMoveTime, setDynMoveTime] = useState(0.45);
  const [dynPayloadKg, setDynPayloadKg] = useState(5.0);
  const [dynPayloadY, setDynPayloadY] = useState(85.0);
  const [dynProcessN, setDynProcessN] = useState(30.0);

  // L4-B Tight-Fit Contact Insertion & LAN Offload form state
  const [holeDiamMm, setHoleDiamMm] = useState(14.018);
  const [pegDiamMm, setPegDiamMm] = useState(13.994);
  const [holeChamferMm, setHoleChamferMm] = useState(1.0);
  const [pegChamferMm, setPegChamferMm] = useState(0.8);
  const [initOffX, setInitOffX] = useState(0.35);
  const [initOffY, setInitOffY] = useState(0.25);
  const [initTiltX, setInitTiltX] = useState(1.2);
  const [contactMu, setContactMu] = useState(0.14);
  const [preferGpu, setPreferGpu] = useState(true);
  const [injectL4A, setInjectL4A] = useState(true);
  const [mcTrials, setMcTrials] = useState(512);
  const [lanUrl, setLanUrl] = useState("http://192.168.1.50:18430");
  const [lanEnabled, setLanEnabled] = useState(false);

  const primaryDriveJoint = useMemo(() => {
    if (!doc) return null;
    const joints = Object.values(doc.kinematic_joints || {});
    return (
      joints.find((j) => j.is_driven && j.enabled) ??
      joints.find((j) => j.enabled && (j.joint_type === "prismatic" || j.joint_type === "revolute")) ??
      null
    );
  }, [doc]);

  const obstacleInst = doc?.instances["inst-obstacle"] ?? null;

  // Discover mated bolted flange -> blank plate pair for 1-click projection
  const projectableMate = useMemo(() => {
    if (!doc) return null;
    for (const mate of Object.values(doc.mates)) {
      const pInst = doc.instances[mate.parent_instance_id];
      const cInst = doc.instances[mate.child_instance_id];
      if (!pInst || !cInst) continue;
      const pPort = doc.definitions[pInst.definition_id]?.ports.find((p) => p.port_uuid === mate.parent_port_uuid);
      const cPort = doc.definitions[cInst.definition_id]?.ports.find((p) => p.port_uuid === mate.child_port_uuid);
      if (cPort?.pattern && pPort?.kind === "plane") {
        return {
          sourceInstanceId: cInst.instance_id,
          sourceName: cInst.name,
          sourcePort: cPort,
          targetInstanceId: pInst.instance_id,
          targetName: pInst.name,
          targetPort: pPort,
        };
      }
      if (pPort?.pattern && cPort?.kind === "plane") {
        return {
          sourceInstanceId: pInst.instance_id,
          sourceName: pInst.name,
          sourcePort: pPort,
          targetInstanceId: cInst.instance_id,
          targetName: cInst.name,
          targetPort: cPort,
        };
      }
    }
    return null;
  }, [doc]);

  return (
    <aside className="side-panel right">
      <div className="tab-bar">
        {(
          [
            ["snap", "Snap"],
            ["edit", "5 Ops"],
            ["stack", "Stack"],
            ["ports", "Ports"],
            ["l2", "L2"],
            ["l3", "L3"],
            ["l4a", "L4A"],
            ["l4b", "L4B"],
            ["stm", "STM"],
          ] as Array<[InspectorTab, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            className={`tab-btn ${activeTab === id ? "active" : ""}`}
            onClick={() => onChangeTab(id)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="panel-scroll">
        {/* TAB 1: MAGNETIC SNAP MATE */}
        {activeTab === "snap" && snapshot && (
          <>
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <Sparkles size={12} color="#38bdf8" /> AI Semantic Snap Recommendations
                </span>
                <span className="chip chip-accent">{snapshot.recommendations.length}</span>
              </div>
              <div className="muted">
                Filtered by L1 exact Decimal Port compatibility matrix (Zero dimension guessing).
              </div>
              {snapshot.recommendations.map((rec, idx) => {
                const pInst = doc?.instances[rec.parent_instance_id];
                const cInst = doc?.instances[rec.child_instance_id];
                const pPort = pInst
                  ? doc?.definitions[pInst.definition_id]?.ports.find((p) => p.port_uuid === rec.parent_port_uuid)
                  : null;
                const cPort = cInst
                  ? doc?.definitions[cInst.definition_id]?.ports.find((p) => p.port_uuid === rec.child_port_uuid)
                  : null;
                return (
                  <div key={idx} className="card" style={{ background: "rgba(11,15,21,0.55)" }}>
                    <div className="card-title" style={{ fontSize: 11 }}>
                      <span>{cInst?.name}</span>
                      <span className="chip chip-ok">{Math.round(rec.score * 100)}%</span>
                    </div>
                    <div className="muted mono" style={{ fontSize: 10.5 }}>
                      {cPort?.name} → {pPort?.name}
                    </div>
                    <div className="muted">{rec.rationale}</div>
                    <button
                      className="btn btn-primary btn-xs"
                      disabled={busy}
                      onClick={() =>
                        onSnapMate({
                          parent_instance_id: rec.parent_instance_id,
                          parent_port_uuid: rec.parent_port_uuid,
                          child_instance_id: rec.child_instance_id,
                          child_port_uuid: rec.child_port_uuid,
                        })
                      }
                    >
                      <Magnet size={11} /> Snap Align ({rec.mate_kind})
                    </button>
                  </div>
                );
              })}
            </div>
          </>
        )}

        {/* TAB 2: 5 WHITELISTED IN-PLACE LIGHTWEIGHT FEATURE EDITING OPERATORS */}
        {activeTab === "edit" && doc && (
          <>
            {/* OP 1: HolePatternOp + 1-Click Projection & Auto Fasteners */}
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <Wrench size={12} color="#38bdf8" /> 1. HolePatternOp (Counter-Part Projection)
                </span>
              </div>
              {projectableMate ? (
                <>
                  <div className="muted">
                    Detected mated flange <b>{projectableMate.sourceName}</b> →{" "}
                    <b>{projectableMate.targetName}</b>
                  </div>
                  <div className="field-grid">
                    <div className="field">
                      <label>Hole Type</label>
                      <select value={holeKind} onChange={(e) => setHoleKind(e.target.value)}>
                        <option value="tapped">Tapped Thread Drill</option>
                        <option value="through">ISO 273 Clearance</option>
                        <option value="counterbore">DIN 974 Counterbore</option>
                      </select>
                    </div>
                    <div className="field" style={{ justifyContent: "flex-end" }}>
                      <label style={{ display: "flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                        <input
                          type="checkbox"
                          checked={autoFasteners}
                          onChange={(e) => setAutoFasteners(e.target.checked)}
                          style={{ width: "auto" }}
                        />
                        Auto ISO Screws
                      </label>
                      <label style={{ display: "flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                        <input
                          type="checkbox"
                          checked={includeWashers}
                          onChange={(e) => setIncludeWashers(e.target.checked)}
                          style={{ width: "auto" }}
                        />
                        Include Washers
                      </label>
                    </div>
                  </div>
                  <button
                    className="btn btn-primary"
                    disabled={busy}
                    onClick={() =>
                      onProjectHolesAndFasteners({
                        source_instance_id: projectableMate.sourceInstanceId,
                        source_port_uuid: projectableMate.sourcePort.port_uuid,
                        target_instance_id: projectableMate.targetInstanceId,
                        target_port_uuid: projectableMate.targetPort.port_uuid,
                        hole_kind: holeKind,
                        auto_fasteners: autoFasteners,
                        include_washers: includeWashers,
                      })
                    }
                  >
                    <Hammer size={12} /> 1-Click Project Holes & Match Fasteners
                  </button>
                </>
              ) : (
                <div className="muted">
                  Snap a bolted flange onto a blank plate first (Snap tab) to project its hole pattern & auto-instantiate ISO screws.
                </div>
              )}
            </div>

            {/* OP 2: CutoutSlotOp */}
            <div className="card">
              <div className="card-title">2. CutoutSlotOp (Relief / Clearance Cut)</div>
              <div className="field-grid">
                <div className="field">
                  <label>Profile</label>
                  <select value={cutShape} onChange={(e) => setCutShape(e.target.value)}>
                    <option value="circle">Circular Bore</option>
                    <option value="obround_slot">Obround Slot</option>
                    <option value="rect">Rectangular Pocket</option>
                  </select>
                </div>
                <div className="field">
                  <label>Width / Ø (mm)</label>
                  <input type="number" value={cutWidth} onChange={(e) => setCutWidth(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Length (mm)</label>
                  <input type="number" value={cutLength} onChange={(e) => setCutLength(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Offset X / Y (mm)</label>
                  <div style={{ display: "flex", gap: 4 }}>
                    <input type="number" value={cutOffX} onChange={(e) => setCutOffX(Number(e.target.value))} />
                    <input type="number" value={cutOffY} onChange={(e) => setCutOffY(Number(e.target.value))} />
                  </div>
                </div>
              </div>
              <button
                className="btn"
                disabled={busy || !selectedDef}
                onClick={() =>
                  selectedDef &&
                  onAddModifier(
                    selectedDef.definition_id,
                    {
                      op_type: "CutoutSlotOp",
                      shape: cutShape,
                      target_port_uuid: selectedPort?.port_uuid ?? null,
                      width_mm: cutWidth,
                      length_mm: cutLength,
                      offset_2d_mm: [cutOffX, cutOffY],
                    },
                    selectedInst?.instance_id
                  )
                }
              >
                Apply CutoutSlotOp on {selectedDef?.name ?? "Selected Part"}
              </button>
            </div>

            {/* OP 3: ChamferFilletOp */}
            <div className="card">
              <div className="card-title">3. ChamferFilletOp (L4-B Guide Chamfer / Fillet)</div>
              <div className="muted mono">
                {pickedTarget?.kind === "edge"
                  ? `Picked Edge #${pickedTarget.brepId} on ${pickedTarget.instanceId}`
                  : selectedPort
                  ? `Target Port: ${selectedPort.name}`
                  : "Pick an Edge in 3D Viewport or select a cylindrical Port"}
              </div>
              <div className="field-grid">
                <div className="field">
                  <label>Mode</label>
                  <select value={cfMode} onChange={(e) => setCfMode(e.target.value)}>
                    <option value="chamfer">Guide Chamfer (C)</option>
                    <option value="fillet">Stress Fillet (R)</option>
                  </select>
                </div>
                <div className="field">
                  <label>Size (mm)</label>
                  <input
                    type="number"
                    step="0.2"
                    value={cfSize}
                    onChange={(e) => setCfSize(Number(e.target.value))}
                  />
                </div>
              </div>
              <button
                className="btn"
                disabled={busy || !selectedDef}
                onClick={() =>
                  selectedDef &&
                  onAddModifier(selectedDef.definition_id, {
                    op_type: "ChamferFilletOp",
                    mode: cfMode,
                    size_mm: cfSize,
                    target_edge_ids: pickedTarget?.kind === "edge" ? [pickedTarget.brepId] : [],
                    target_port_uuid: pickedTarget?.kind === "edge" ? null : selectedPort?.port_uuid ?? null,
                  })
                }
              >
                Apply {cfMode === "chamfer" ? `C${cfSize}mm Chamfer` : `R${cfSize}mm Fillet`}
              </button>
            </div>

            {/* OP 4: FaceOffsetOp */}
            <div className="card">
              <div className="card-title">4. FaceOffsetOp (Thickness Push / Pull)</div>
              <div className="muted mono">
                {pickedTarget?.kind === "face"
                  ? `Picked Face #${pickedTarget.brepId} (${pickedTarget.instanceId})`
                  : selectedPort
                  ? `Target Port Face: #${selectedPort.anchor_face_id ?? "?"}`
                  : "Pick a planar face in 3D viewport or select a plane Port"}
              </div>
              <div className="field">
                <label>Offset along outward normal (+/- mm)</label>
                <input
                  type="number"
                  step="1"
                  value={faceOffsetMm}
                  onChange={(e) => setFaceOffsetMm(Number(e.target.value))}
                />
              </div>
              <button
                className="btn"
                disabled={busy || !selectedDef}
                onClick={() =>
                  selectedDef &&
                  onAddModifier(selectedDef.definition_id, {
                    op_type: "FaceOffsetOp",
                    offset_mm: faceOffsetMm,
                    target_face_id:
                      pickedTarget?.kind === "face" && pickedTarget.definitionId === selectedDef.definition_id
                        ? pickedTarget.brepId
                        : null,
                    target_port_uuid:
                      pickedTarget?.kind === "face" && pickedTarget.definitionId === selectedDef.definition_id
                        ? null
                        : selectedPort?.port_uuid ?? null,
                  })
                }
              >
                Push/Pull Face ({faceOffsetMm >= 0 ? `+${faceOffsetMm}` : faceOffsetMm} mm)
              </button>
            </div>

            {/* OP 5: StockBridgeOp */}
            <div className="card">
              <div className="card-title">5. StockBridgeOp (Transition Plate / Shim / Bushing)</div>
              <div className="field-grid">
                <div className="field">
                  <label>Stock Kind</label>
                  <select value={bridgeKind} onChange={(e) => setBridgeKind(e.target.value)}>
                    <option value="plate">Transition Plate</option>
                    <option value="shim">Precision Shim</option>
                    <option value="bushing">Cylindrical Bushing</option>
                  </select>
                </div>
                <div className="field">
                  <label>Thickness (mm)</label>
                  <input type="number" value={bridgeT} onChange={(e) => setBridgeT(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>{bridgeKind === "bushing" ? "OD (mm)" : "Width (mm)"}</label>
                  <input type="number" value={bridgeW} onChange={(e) => setBridgeW(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>{bridgeKind === "bushing" ? "ID (mm)" : "Depth (mm)"}</label>
                  <input type="number" value={bridgeD} onChange={(e) => setBridgeD(Number(e.target.value))} />
                </div>
              </div>
              <button
                className="btn btn-ok"
                disabled={busy}
                onClick={() =>
                  onCreateStockBridge({
                    stock_kind: bridgeKind,
                    port_a_instance_id: selectedInst?.instance_id ?? null,
                    port_a_uuid: selectedPort?.port_uuid ?? null,
                    width_mm: bridgeW,
                    depth_mm: bridgeD,
                    thickness_mm: bridgeT,
                    outer_diameter_mm: bridgeW,
                    inner_diameter_mm: Math.min(bridgeD, bridgeW - 4),
                  })
                }
              >
                <Plus size={12} /> Generate Stock Bridge Part
              </button>
            </div>
          </>
        )}

        {/* TAB 3: NON-DESTRUCTIVE MODIFIER STACK & ZERO-TNP LOG */}
        {activeTab === "stack" && selectedDef && (
          <>
            <div className="card">
              <div className="card-title">
                <span>Modifier Stack — {selectedDef.name}</span>
                <span className="chip">{selectedDef.modifiers.length} ops</span>
              </div>
              {selectedDef.modifiers.length === 0 ? (
                <div className="muted">No in-place modifiers yet. Base STEP/B-Rep is unmodified.</div>
              ) : (
                selectedDef.modifiers.map((op) => (
                  <div key={op.op_id} className="card" style={{ background: "rgba(11,15,21,0.55)" }}>
                    <div className="card-title">
                      <span style={{ fontSize: 11 }}>{op.label || op.op_type}</span>
                      <span
                        className={`chip ${
                          op.status === "applied"
                            ? "chip-ok"
                            : op.status === "failed"
                            ? "chip-err"
                            : "chip-warn"
                        }`}
                      >
                        {op.status}
                      </span>
                    </div>
                    <div className="muted mono">{op.diagnostic || op.op_type}</div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        className="btn btn-xs"
                        disabled={busy}
                        onClick={() => onToggleModifier(selectedDef.definition_id, op.op_id, !op.enabled)}
                      >
                        {op.enabled ? <EyeOff size={10} /> : <Eye size={10} />}
                        {op.enabled ? "Suppress" : "Enable"}
                      </button>
                      <button
                        className="btn btn-xs btn-danger"
                        disabled={busy}
                        onClick={() => onRemoveModifier(selectedDef.definition_id, op.op_id)}
                      >
                        <Trash2 size={10} /> Delete
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>

            <div className="card">
              <div className="card-title">
                <span>Zero-TNP Port Inheritance Log</span>
                <span className="chip chip-ok">OCCT Modified/Gen</span>
              </div>
              {selectedDef.inheritance_log.length === 0 ? (
                <div className="muted">Apply a modifier or hot-reload STEP to view topological Port tracking.</div>
              ) : (
                selectedDef.inheritance_log.slice(-12).map((entry, idx) => (
                  <div key={idx} className="port-row" style={{ flexDirection: "column", alignItems: "stretch" }}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span className="mono">{entry.port_uuid}</span>
                      <span className={`chip ${entry.status === "broken" ? "chip-err" : "chip-ok"}`}>
                        {entry.strategy}
                      </span>
                    </div>
                    <div className="muted mono">
                      Face #{entry.previous_face_id ?? "-"} → #{entry.new_face_id ?? "LOST"}
                    </div>
                  </div>
                ))
              )}
            </div>
          </>
        )}

        {/* TAB 4: PORTS, DECIMAL DIMENSIONS & K_6x6 STIFFNESS */}
        {activeTab === "ports" && selectedDef && (
          <>
            {pickedTarget?.kind === "face" && pickedTarget.definitionId === selectedDef.definition_id && (
              <div className="card card-active">
                <div className="card-title">
                  <span>Picked B-Rep Face #{pickedTarget.brepId}</span>
                  <span className="chip chip-accent">{pickedTarget.pickTimeUs} µs</span>
                </div>
                <div className="muted mono">
                  {(() => {
                    const fm = selectedDef.face_metadata[String(pickedTarget.brepId)];
                    if (!fm) return "Exact face metadata ready";
                    return `${fm.surface_kind} · area ${fm.area_mm2} mm²${
                      fm.diameter_mm ? ` · Ø${fm.diameter_mm} mm` : ""
                    }`;
                  })()}
                </div>
                <button
                  className="btn btn-primary btn-xs"
                  disabled={busy}
                  onClick={() => onCreatePortFromFace(selectedDef.definition_id, pickedTarget.brepId, "clamp-plane")}
                >
                  <Plus size={11} /> Promote Face #{pickedTarget.brepId} to Port
                </button>
              </div>
            )}

            {selectedPort && (
              <div className="card">
                <div className="card-title">
                  <span>{selectedPort.name}</span>
                  <span className="chip chip-accent">{selectedPort.interface_type}</span>
                </div>
                <div className="muted mono">UUID: {selectedPort.port_uuid}</div>
                <div className="muted mono">
                  Anchor Face: #{selectedPort.anchor_face_id ?? "None"} · Source: {selectedPort.semantic_source}
                </div>
                {selectedPort.pattern && (
                  <div className="muted mono">Pattern: {JSON.stringify(selectedPort.pattern)}</div>
                )}
                {Object.keys(selectedPort.size).length > 0 && (
                  <div className="muted mono">Size: {JSON.stringify(selectedPort.size)}</div>
                )}

                {selectedPort.stiffness && (
                  <div style={{ marginTop: 6, display: "flex", flexDirection: "column", gap: 6 }}>
                    <div className="card-title" style={{ fontSize: 11 }}>
                      <span>K_6x6 Contact Stiffness (L4-A ChLinkBushing)</span>
                    </div>
                    <div className="muted mono">
                      K_trans (N/mm): [{selectedPort.stiffness.k_diag.slice(0, 3).map((v) => v.toExponential(1)).join(", ")}]
                    </div>
                    <div className="muted mono">
                      K_rot (N·mm/rad): [{selectedPort.stiffness.k_diag.slice(3, 6).map((v) => v.toExponential(1)).join(", ")}]
                    </div>
                    <div className="field-grid">
                      <div className="field">
                        <label>Stiffness Multiplier</label>
                        <input
                          type="number"
                          step="0.25"
                          min="0.1"
                          value={kScale}
                          onChange={(e) => setKScale(Number(e.target.value))}
                        />
                      </div>
                      <div className="field" style={{ justifyContent: "flex-end" }}>
                        <button
                          className="btn btn-xs"
                          disabled={busy}
                          onClick={() =>
                            selectedPort.stiffness &&
                            onUpdateStiffness(
                              selectedDef.definition_id,
                              selectedPort.port_uuid,
                              selectedPort.stiffness.k_diag.map((v) => Math.round(v * kScale))
                            )
                          }
                        >
                          Scale K_6x6
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {/* TAB 5: L2 VIRTUAL-CONSTRAINT KINEMATICS & LIVE MOTION */}
        {activeTab === "l2" && doc && (
          <>
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <SlidersHorizontal size={12} color="#38bdf8" /> L2 QR/SVD Virtual Constraint Solver
                </span>
                <span className={`chip ${lastSolve?.reduction.is_consistent ?? true ? "chip-ok" : "chip-err"}`}>
                  {lastSolve ? `${lastSolve.reduction.actual_dof} DOF` : `${Object.keys(doc.kinematic_joints || {}).length} Jnt`}
                </span>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button className="btn btn-primary btn-xs" disabled={busy} onClick={() => onSolveKinematics()}>
                  Analyze DOF & SVD
                </button>
                <button className="btn btn-xs" disabled={busy} onClick={() => onSweepKinematics(primaryDriveJoint?.joint_id)}>
                  Compute 0–100% Sweep
                </button>
              </div>

              {lastSolve && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                  <div className="port-row" style={{ cursor: "default" }}>
                    <span>Jacobian Rank / Vars</span>
                    <span className="mono">
                      {lastSolve.reduction.numerical_rank} / {lastSolve.reduction.total_variables} (Eqs {lastSolve.reduction.total_equations})
                    </span>
                  </div>
                  <div className="port-row" style={{ cursor: "default" }}>
                    <span>Virtual Constraints Eliminated</span>
                    <span className="chip chip-ok">{lastSolve.reduction.virtual_redundant_count}</span>
                  </div>
                  <div className="port-row" style={{ cursor: "default" }}>
                    <span>Over-Constraint Conflicts</span>
                    <span className={`chip ${lastSolve.reduction.overconstraint_conflict_count === 0 ? "chip-ok" : "chip-err"}`}>
                      {lastSolve.reduction.overconstraint_conflict_count}
                    </span>
                  </div>
                  <div className="muted mono">
                    Status: {lastSolve.status} · Max residual: {lastSolve.max_residual_mm.toFixed(5)} mm
                  </div>

                  {lastSolve.reduction.overconstraint_conflicts.map((c) => (
                    <div key={c.conflict_index} className="chip chip-err" style={{ borderRadius: 4, whiteSpace: "normal" }}>
                      <AlertTriangle size={11} /> {c.message}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {primaryDriveJoint && (
              <div className="card">
                <div className="card-title">
                  <span>Drive Stroke: {primaryDriveJoint.label}</span>
                  <span className="mono">
                    {Math.round(sweepFraction * 100)}%
                  </span>
                </div>
                {(() => {
                  const lo = primaryDriveJoint.limit_min ?? 0;
                  const hi = primaryDriveJoint.limit_max ?? 110;
                  const curVal = lo + (hi - lo) * sweepFraction;
                  const unit = primaryDriveJoint.joint_type === "revolute" ? "deg" : "mm";
                  return (
                    <>
                      <input
                        type="range"
                        min={lo}
                        max={hi}
                        step={(hi - lo) / 100}
                        value={curVal}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          onScrubDrive(primaryDriveJoint.joint_id, v, (v - lo) / Math.max(hi - lo, 1e-6));
                        }}
                      />
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <span className="mono">
                          {curVal.toFixed(1)} {unit} [{lo}..{hi}]
                        </span>
                        <button className="btn btn-xs btn-ok" onClick={onToggleSweepPlay}>
                          {sweepPlaying ? <Pause size={11} /> : <Play size={11} />}
                          {sweepPlaying ? "Pause" : "Play 0→100%"}
                        </button>
                      </div>
                    </>
                  );
                })()}

                {lastSolve && Object.keys(lastSolve.joint_coordinates).length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 3, marginTop: 4 }}>
                    <div className="muted">Live Coupled Coordinates (Ballscrew / Belt / Rails):</div>
                    {Object.entries(lastSolve.joint_coordinates).map(([jid, val]) => {
                      const j = doc.kinematic_joints[jid];
                      const u = j?.joint_type === "revolute" ? "°" : "mm";
                      return (
                        <div key={jid} className="port-row" style={{ cursor: "default" }}>
                          <span className="mono" style={{ fontSize: 10.5 }}>{jid}</span>
                          <span className="mono">{val.toFixed(2)} {u}</span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            <div className="card">
              <div className="card-title">
                <span>Phase Couplings (Screw / Belt / Gear)</span>
                <span className="chip">{Object.keys(doc.couplings || {}).length}</span>
              </div>
              {Object.values(doc.couplings || {}).length === 0 ? (
                <div className="muted">Load M2 Gantry Demo to inspect live ballscrew & 2:1 timing-belt couplings.</div>
              ) : (
                Object.values(doc.couplings).map((c) => (
                  <div key={c.coupling_id} className="port-row" style={{ cursor: "default" }}>
                    <span>{c.label}</span>
                    <span className="chip chip-accent">
                      {c.coupling_type === "screw" ? `lead ${c.lead_mm}mm` : `ratio ${c.ratio}`}
                    </span>
                  </div>
                ))
              )}
              {obstacleInst && (
                <button className="btn btn-xs btn-warn" disabled={busy} onClick={onToggleObstacle}>
                  {obstacleInst.visible ? "Hide Travel Obstacle Bracket" : "Show Travel Obstacle Bracket (Collision Test)"}
                </button>
              )}
            </div>
          </>
        )}

        {/* TAB 6: L3 TWO-STAGE EXACT INTERFERENCE & AXIAL INSERTION CORRIDOR */}
        {activeTab === "l3" && doc && (
          <>
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <ShieldCheck size={12} color="#34d399" /> L3 Stage 1 (FCL BVH) + Stage 2 (OCCT mm³)
                </span>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <button className="btn btn-primary btn-xs" disabled={busy} onClick={onVerifyL3Static}>
                  Static Interference
                </button>
                <button className="btn btn-ok btn-xs" disabled={busy} onClick={onVerifyL3Swept}>
                  0–100% Swept Envelope
                </button>
              </div>

              {(sweptReport || staticReport) && (() => {
                const rep = sweptReport ?? staticReport!;
                return (
                  <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 6 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span className={`chip ${rep.passed ? "chip-ok" : "chip-err"}`}>
                        {rep.passed ? "PASS · ZERO INTERFERENCE" : `FAIL · ${rep.interference_count} COLLISION(S)`}
                      </span>
                      <span className="muted mono">{rep.elapsed_ms.toFixed(1)} ms</span>
                    </div>
                    <div className="muted mono">
                      Broadphase pairs: {rep.broadphase_candidate_count} · Whitelisted: {rep.whitelisted_count}
                    </div>

                    {rep.pairs.map((p, idx) => (
                      <div
                        key={idx}
                        className="port-row"
                        style={{
                          flexDirection: "column",
                          alignItems: "stretch",
                          cursor: p.frame_index !== null ? "pointer" : "default",
                        }}
                        onClick={() => p.frame_index !== null && onJumpToCollisionFrame(p.frame_index)}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <span className="mono" style={{ fontSize: 10.5 }}>
                            {p.instance_a_id} ↔ {p.instance_b_id}
                          </span>
                          <span
                            className={`chip ${
                              p.is_failure
                                ? "chip-err"
                                : p.status.startsWith("whitelisted")
                                ? "chip-accent"
                                : "chip-ok"
                            }`}
                          >
                            {p.status}
                          </span>
                        </div>
                        <div className="muted mono">
                          {p.interference_volume_mm3 > 0
                            ? `Vol: ${p.interference_volume_mm3.toFixed(2)} mm³`
                            : `Gap: ${p.min_distance_mm.toFixed(3)} mm`}
                          {p.fraction !== null ? ` · @ ${Math.round(p.fraction * 100)}% stroke (click)` : ""}
                        </div>
                        {p.whitelist_reason && (
                          <div className="muted" style={{ fontSize: 10.5 }}>{p.whitelist_reason}</div>
                        )}
                      </div>
                    ))}
                  </div>
                );
              })()}
            </div>

            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <ArrowUpFromLine size={12} color="#38bdf8" /> Axial Insertion / Withdrawal Corridor
                </span>
              </div>
              <div className="muted">
                Target Part: <b>{selectedInst?.name ?? "Select a part"}</b>
              </div>
              <div className="field-grid">
                <div className="field">
                  <label>Withdrawal Axis</label>
                  <select value={corridorAxisKey} onChange={(e) => setCorridorAxisKey(e.target.value)}>
                    <option value="+Z">+Z (Lift Up)</option>
                    <option value="-Z">-Z (Drop Down)</option>
                    <option value="+X">+X (Forward)</option>
                    <option value="-X">-X (Backward)</option>
                    <option value="+Y">+Y (Right)</option>
                    <option value="-Y">-Y (Left)</option>
                  </select>
                </div>
                <div className="field">
                  <label>Retreat (mm)</label>
                  <input
                    type="number"
                    value={corridorDistMm}
                    onChange={(e) => setCorridorDistMm(Number(e.target.value))}
                  />
                </div>
              </div>
              <button
                className="btn btn-xs"
                disabled={busy || !selectedInst}
                onClick={() => {
                  if (!selectedInst) return;
                  const axisMap: Record<string, [number, number, number]> = {
                    "+Z": [0, 0, 1],
                    "-Z": [0, 0, -1],
                    "+X": [1, 0, 0],
                    "-X": [-1, 0, 0],
                    "+Y": [0, 1, 0],
                    "-Y": [0, -1, 0],
                  };
                  onVerifyL3Corridor(selectedInst.instance_id, axisMap[corridorAxisKey], corridorDistMm);
                }}
              >
                Check Axial Insertability
              </button>

              {corridorReport && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                  <span className={`chip ${corridorReport.insertable ? "chip-ok" : "chip-err"}`}>
                    {corridorReport.insertable
                      ? `CLEAR · Insertable along ${corridorAxisKey} (${corridorReport.retreat_distance_mm}mm)`
                      : `BLOCKED · ${corridorReport.obstructions.length} obstruction(s)`}
                  </span>
                  {corridorReport.obstructions.map((o, idx) => (
                    <div key={idx} className="port-row" style={{ cursor: "default" }}>
                      <span className="mono">{o.blocking_instance_id}</span>
                      <span className="chip chip-err">@ {o.distance_along_axis_mm.toFixed(1)} mm</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}

        {/* TAB 7: L4-A WHOLE-MACHINE MULTIBODY DYNAMICS & MOTOR τ(t)-ω(t) ENVELOPE */}
        {activeTab === "l4a" && doc && (
          <>
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <Zap size={12} color="#f59e0b" /> L4-A Chrono / ChLinkBushing Dynamics
                </span>
              </div>
              <div className="field-grid">
                <div className="field">
                  <label>Servo Motor</label>
                  <select value={motorPreset} onChange={(e) => setMotorPreset(e.target.value)}>
                    <option value="servo_100w_compact">100W Compact (0.32/0.96 N·m)</option>
                    <option value="servo_400w_standard">400W Standard (1.27/3.82 N·m)</option>
                    <option value="servo_750w_heavy">750W Heavy (2.39/7.16 N·m)</option>
                  </select>
                </div>
                <div className="field">
                  <label>Motion Profile</label>
                  <select value={dynProfile} onChange={(e) => setDynProfile(e.target.value)}>
                    <option value="trapezoidal">Trapezoidal</option>
                    <option value="s_curve">S-Curve (C2 Jerk)</option>
                    <option value="triangular">Triangular</option>
                  </select>
                </div>
                <div className="field">
                  <label>Move Time (s)</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0.08"
                    value={dynMoveTime}
                    onChange={(e) => setDynMoveTime(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label>Payload Mass (kg)</label>
                  <input
                    type="number"
                    step="0.5"
                    min="0"
                    value={dynPayloadKg}
                    onChange={(e) => setDynPayloadKg(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label>Cantilever Y (mm)</label>
                  <input
                    type="number"
                    step="10"
                    value={dynPayloadY}
                    onChange={(e) => setDynPayloadY(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label>Process Force (N)</label>
                  <input
                    type="number"
                    step="5"
                    value={dynProcessN}
                    onChange={(e) => setDynProcessN(Number(e.target.value))}
                  />
                </div>
              </div>
              <button
                className="btn btn-primary"
                disabled={busy}
                onClick={() =>
                  onRunL4ADynamics({
                    motor_preset_id: motorPreset,
                    profile: dynProfile,
                    move_time_s: dynMoveTime,
                    payload_mass_kg: dynPayloadKg,
                    payload_offset_local_mm: [0, dynPayloadY, 90],
                    process_opposing_force_n: dynProcessN,
                    steps: 45,
                  })
                }
              >
                <Zap size={12} /> Run L4-A Multibody Dynamics
              </button>
            </div>

            {dynamicsResult && (() => {
              const env = dynamicsResult.motor_envelope;
              const curFrame =
                dynamicsResult.frames[
                  Math.max(0, Math.min(dynamicsResult.frames.length - 1, dynamicsFrameIdx))
                ];
              return (
                <>
                  <div className="card">
                    <div className="card-title">
                      <span>Motor τ(t)–ω(t) Envelope</span>
                      <span
                        className={`chip ${
                          env.status === "pass"
                            ? "chip-ok"
                            : env.status === "warning"
                            ? "chip-warn"
                            : "chip-err"
                        }`}
                      >
                        {env.status.toUpperCase()} · RMS {env.rms_utilization_pct.toFixed(0)}%
                      </span>
                    </div>

                    <MotorTorqueChart envelope={env} activeFrameIndex={dynamicsFrameIdx} />

                    <div className="port-row" style={{ cursor: "default" }}>
                      <span>RMS / Peak Torque</span>
                      <span className="mono">
                        {env.rms_torque_nm.toFixed(3)} / {env.peak_torque_nm.toFixed(3)} N·m
                      </span>
                    </div>
                    <div className="port-row" style={{ cursor: "default" }}>
                      <span>Peak Speed / Power</span>
                      <span className="mono">
                        {env.peak_speed_rpm.toFixed(0)} rpm · {env.peak_power_w.toFixed(1)} W
                      </span>
                    </div>
                    <div className="port-row" style={{ cursor: "default" }}>
                      <span>OCCT Mass / J_eq</span>
                      <span className="mono">
                        {dynamicsResult.total_translating_mass_kg.toFixed(2)} kg ·{" "}
                        {(dynamicsResult.equivalent_motor_inertia_kg_m2 * 1e4).toFixed(2)} kg·cm²
                      </span>
                    </div>
                    {env.diagnostics.map((d, i) => (
                      <div
                        key={i}
                        className={`chip ${d.startsWith("FAIL") ? "chip-err" : d.startsWith("WARNING") ? "chip-warn" : "chip-ok"}`}
                        style={{ borderRadius: 4, whiteSpace: "normal" }}
                      >
                        {d}
                      </div>
                    ))}
                  </div>

                  <div className="card">
                    <div className="card-title">
                      <span>ChLinkBushing Reactions @ t={curFrame.time_s.toFixed(2)}s</span>
                      <span className="chip chip-accent">
                        Δtip {dynamicsResult.max_tip_deflection_um.toFixed(2)} µm
                      </span>
                    </div>
                    <div className="muted mono">
                      L4-B Handoff Δx=[{dynamicsResult.l4b_handoff_deflection_mm.map((v) => (v * 1000).toFixed(2)).join(", ")}] µm · Δθ=[
                      {dynamicsResult.l4b_handoff_tilt_mrad.map((v) => v.toFixed(3)).join(", ")}] mrad
                    </div>
                    {curFrame.bushing.reactions.map((r) => (
                      <div key={r.support_id} className="port-row" style={{ cursor: "default" }}>
                        <span className="mono" style={{ fontSize: 10.5 }}>{r.support_id}</span>
                        <span className="mono">
                          Fz={r.reaction_force_world_n[2].toFixed(1)}N · |F|={r.normal_load_n.toFixed(1)}N
                        </span>
                      </div>
                    ))}
                  </div>
                </>
              );
            })()}
          </>
        )}

        {/* TAB 8: L4-B LOCAL PORT ROI SDF TIGHT-FIT CONTACT, JAMMING & LAN OFFLOAD */}
        {activeTab === "l4b" && doc && (
          <>
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <Cpu size={12} color="#38bdf8" /> L4-B Tight-Fit SDF Insertion (Warp GPU / CPU)
                </span>
                <span className="chip chip-accent">
                  {computeCaps?.local_device === "cuda:0" ? "CUDA GPU" : "CPU"}
                </span>
              </div>

              <div className="field-grid">
                <div className="field">
                  <label>Hole Ø (mm)</label>
                  <input type="number" step="0.005" value={holeDiamMm} onChange={(e) => setHoleDiamMm(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Peg Ø (mm)</label>
                  <input type="number" step="0.005" value={pegDiamMm} onChange={(e) => setPegDiamMm(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Hole Chamfer (mm)</label>
                  <input type="number" step="0.1" min="0" value={holeChamferMm} onChange={(e) => setHoleChamferMm(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Peg Chamfer (mm)</label>
                  <input type="number" step="0.1" min="0" value={pegChamferMm} onChange={(e) => setPegChamferMm(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Offset X / Y (mm)</label>
                  <div style={{ display: "flex", gap: 4 }}>
                    <input type="number" step="0.05" value={initOffX} onChange={(e) => setInitOffX(Number(e.target.value))} />
                    <input type="number" step="0.05" value={initOffY} onChange={(e) => setInitOffY(Number(e.target.value))} />
                  </div>
                </div>
                <div className="field">
                  <label>Tilt (mrad) / µ</label>
                  <div style={{ display: "flex", gap: 4 }}>
                    <input type="number" step="0.5" value={initTiltX} onChange={(e) => setInitTiltX(Number(e.target.value))} />
                    <input type="number" step="0.02" value={contactMu} onChange={(e) => setContactMu(Number(e.target.value))} />
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                  <input type="checkbox" checked={injectL4A} onChange={(e) => setInjectL4A(e.target.checked)} style={{ width: "auto" }} />
                  Inject L4-A Elastic Sag
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                  <input type="checkbox" checked={preferGpu} onChange={(e) => setPreferGpu(e.target.checked)} style={{ width: "auto" }} />
                  GPU Warp SDF
                </label>
              </div>

              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className="btn btn-primary btn-xs"
                  style={{ flex: 1 }}
                  disabled={busy}
                  onClick={() =>
                    onRunL4BInsertion({
                      definition_id: selectedDef?.definition_id ?? null,
                      port_uuid: selectedPort?.port_uuid ?? null,
                      inject_l4a_deflection: injectL4A,
                      config: {
                        hole_diameter_mm: holeDiamMm,
                        peg_diameter_mm: pegDiamMm,
                        hole_chamfer_mm: holeChamferMm,
                        peg_chamfer_mm: pegChamferMm,
                        init_offset_x_mm: initOffX,
                        init_offset_y_mm: initOffY,
                        init_tilt_x_mrad: initTiltX,
                        init_tilt_y_mrad: initTiltX * 0.5,
                        friction_mu: contactMu,
                        prefer_gpu: preferGpu,
                      },
                    })
                  }
                >
                  Run Tight-Fit Insertion
                </button>
                <button
                  className="btn btn-ok btn-xs"
                  disabled={busy}
                  onClick={() =>
                    onRunL4BMonteCarlo({
                      num_trials: mcTrials,
                      sigma_offset_mm: 0.22,
                      sigma_tilt_mrad: 1.4,
                      inject_l4a_deflection: injectL4A,
                      config: {
                        hole_diameter_mm: holeDiamMm,
                        peg_diameter_mm: pegDiamMm,
                        hole_chamfer_mm: holeChamferMm,
                        peg_chamfer_mm: pegChamferMm,
                        init_offset_x_mm: initOffX,
                        init_offset_y_mm: initOffY,
                        init_tilt_x_mrad: initTiltX,
                        init_tilt_y_mrad: initTiltX * 0.5,
                        friction_mu: contactMu,
                        prefer_gpu: preferGpu,
                      },
                    })
                  }
                >
                  MC {mcTrials}×
                </button>
              </div>
            </div>

            {l4bInsertion && (
              <div className="card">
                <div className="card-title">
                  <span>Insertion & Jamming Diagnosis</span>
                  <span className={`chip ${l4bInsertion.passed ? "chip-ok" : "chip-err"}`}>
                    {l4bInsertion.outcome}
                  </span>
                </div>
                <InsertionForceChart result={l4bInsertion} />
                <div className="port-row" style={{ cursor: "default" }}>
                  <span>F_max / Depth / Clear</span>
                  <span className="mono">
                    {l4bInsertion.peak_insertion_force_n.toFixed(1)}N · {l4bInsertion.final_depth_mm.toFixed(1)}mm · {l4bInsertion.diametral_clearance_um.toFixed(0)}µm
                  </span>
                </div>
                <div className="muted mono">
                  Run on: {l4bInsertion.executed_on} ({l4bInsertion.elapsed_ms.toFixed(1)}ms)
                  {l4bInsertion.roi ? ` · ROI ${l4bInsertion.roi.grid_shape.join("×")}` : ""}
                </div>
                <div
                  className={`chip ${l4bInsertion.passed ? "chip-ok" : "chip-err"}`}
                  style={{ borderRadius: 4, whiteSpace: "normal" }}
                >
                  {l4bInsertion.diagnosis}
                </div>
              </div>
            )}

            {l4bMonteCarlo && (
              <div className="card">
                <div className="card-title">
                  <span>Monte Carlo Yield ({l4bMonteCarlo.num_trials} Trials)</span>
                  <span className={`chip ${l4bMonteCarlo.yield_pct >= 95 ? "chip-ok" : l4bMonteCarlo.yield_pct >= 80 ? "chip-warn" : "chip-err"}`}>
                    Yield {l4bMonteCarlo.yield_pct.toFixed(1)}%
                  </span>
                </div>
                <MonteCarloScatterChart mc={l4bMonteCarlo} />
                <div className="port-row" style={{ cursor: "default" }}>
                  <span>OK / Miss / Jam / Force</span>
                  <span className="mono">
                    {l4bMonteCarlo.counts.inserted_smooth} / {l4bMonteCarlo.counts.missed_chamfer} / {l4bMonteCarlo.counts.jammed} / {l4bMonteCarlo.counts.force_exceeded}
                  </span>
                </div>
                <div className="muted mono">
                  F_p95={l4bMonteCarlo.peak_force_p95_n}N · {l4bMonteCarlo.executed_on} · {l4bMonteCarlo.elapsed_ms.toFixed(1)}ms
                </div>
              </div>
            )}

            {/* LAN Heavy-Compute Node Offload Switch */}
            <div className="card">
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <Server size={12} color="#38bdf8" /> LAN Heavy-Compute Offload (DGX / GPU)
                </span>
                <span className={`chip ${computeCaps?.remote_offload_enabled ? "chip-ok" : ""}`}>
                  {computeCaps?.remote_offload_enabled ? "OFFLOAD ON" : "LOCAL"}
                </span>
              </div>
              <div className="field-grid">
                <div className="field">
                  <label>Worker Node URL</label>
                  <input value={lanUrl} onChange={(e) => setLanUrl(e.target.value)} />
                </div>
                <div className="field">
                  <label>MC Batch Trials</label>
                  <input type="number" step="128" min="64" max="4096" value={mcTrials} onChange={(e) => setMcTrials(Number(e.target.value))} />
                </div>
              </div>
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <button
                  className={`btn btn-xs ${lanEnabled ? "btn-ok" : ""}`}
                  disabled={busy}
                  onClick={() => {
                    const next = !lanEnabled;
                    setLanEnabled(next);
                    onConfigureRemoteOffload(lanUrl, next);
                  }}
                >
                  {lanEnabled ? "Disable LAN Offload" : "Enable LAN Offload"}
                </button>
                <span className="muted mono" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                  {computeCaps?.remote_status
                    ? computeCaps.remote_status.reachable
                      ? `Online (${computeCaps.remote_status.device})`
                      : "Offline (local fallback)"
                    : computeCaps?.local_backend ?? "Ready"}
                </span>
              </div>
            </div>
          </>
        )}

        {/* TAB 9: STM ATOMIC TRANSACTION HISTORY */}
        {activeTab === "stm" && snapshot && (
          <div className="card">
            <div className="card-title">
              <span>STM Atomic Transactions</span>
              <span className="chip chip-ok">rev {snapshot.history.current_revision}</span>
            </div>
            <div className="muted">
              Every operation executes atomically with disk WAL checkpoint for &lt;0.2s crash recovery.
            </div>
            {[...snapshot.history.entries].reverse().map((e) => (
              <div key={e.tx_id} className="port-row" style={{ cursor: "default" }}>
                <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <CheckCircle2 size={11} color="#34d399" />
                  <span>{e.label}</span>
                </span>
                <span className="chip">r{e.revision}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
};
