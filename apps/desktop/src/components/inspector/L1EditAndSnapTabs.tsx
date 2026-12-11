import React, { useMemo, useState } from "react";
import {
  Eye,
  EyeOff,
  Hammer,
  Magnet,
  Plus,
  Sparkles,
  Trash2,
  Wrench,
} from "lucide-react";
import type {
  EngineStateSnapshot,
  PartDefinition,
  PartInstance,
  PickedTarget,
  PortDatum,
} from "../../types/engine";

interface L1EditAndSnapTabsProps {
  tab: "snap" | "edit" | "stack" | "ports";
  snapshot: EngineStateSnapshot;
  selectedInst: PartInstance | null;
  selectedDef: PartDefinition | null;
  selectedPort: PortDatum | null;
  pickedTarget: PickedTarget | null;
  busy: boolean;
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
}

export const L1EditAndSnapTabs: React.FC<L1EditAndSnapTabsProps> = ({
  tab,
  snapshot,
  selectedInst,
  selectedDef,
  selectedPort,
  pickedTarget,
  busy,
  onSnapMate,
  onProjectHolesAndFasteners,
  onAddModifier,
  onCreateStockBridge,
  onToggleModifier,
  onRemoveModifier,
  onCreatePortFromFace,
  onUpdateStiffness,
}) => {
  const doc = snapshot.document;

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

  const [kScale, setKScale] = useState(1.0);

  const projectableMate = useMemo(() => {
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

  if (tab === "snap") {
    return (
      <div className="card">
        <div className="card-title">
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <Sparkles size={12} color="#38bdf8" /> Semantic Snap Recommendations
          </span>
          <span className="chip chip-accent">{snapshot.recommendations.length}</span>
        </div>
        <div className="muted">
          Filtered by L1 exact Decimal Port compatibility matrix (Zero dimension guessing).
        </div>
        {snapshot.recommendations.map((rec, idx) => {
          const pInst = doc.instances[rec.parent_instance_id];
          const cInst = doc.instances[rec.child_instance_id];
          const pPort = pInst
            ? doc.definitions[pInst.definition_id]?.ports.find((p) => p.port_uuid === rec.parent_port_uuid)
            : null;
          const cPort = cInst
            ? doc.definitions[cInst.definition_id]?.ports.find((p) => p.port_uuid === rec.child_port_uuid)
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
    );
  }

  if (tab === "edit") {
    return (
      <>
        <div className="card">
          <div className="card-title">
            <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <Wrench size={12} color="#38bdf8" /> 1. HolePatternOp (Counter-Part Projection)
            </span>
          </div>
          {projectableMate ? (
            <>
              <div className="muted">
                Detected mated flange <b>{projectableMate.sourceName}</b> → <b>{projectableMate.targetName}</b>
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
              <input type="number" step="0.2" value={cfSize} onChange={(e) => setCfSize(Number(e.target.value))} />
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
    );
  }

  if (tab === "stack" && selectedDef) {
    return (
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
    );
  }

  if (tab === "ports" && selectedDef) {
    return (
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
    );
  }

  return null;
};
