import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpFromLine,
  Pause,
  Play,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import type {
  AssemblyDocument,
  CorridorReport,
  MechanismSolveResult,
  PartInstance,
  StaticVerificationReport,
  SweptVerificationReport,
} from "../../types/engine";

interface L2L3VerificationTabsProps {
  tab: "l2" | "l3";
  doc: AssemblyDocument;
  selectedInst: PartInstance | null;
  busy: boolean;
  lastSolve: MechanismSolveResult | null;
  sweepPlaying: boolean;
  sweepFraction: number;
  staticReport: StaticVerificationReport | null;
  sweptReport: SweptVerificationReport | null;
  corridorReport: CorridorReport | null;
  onSolveKinematics: (driveTargets?: Record<string, number>) => void;
  onSweepKinematics: (driveJointId?: string) => void;
  onScrubDrive: (jointId: string, value: number, fraction: number) => void;
  onToggleSweepPlay: () => void;
  onToggleObstacle: () => void;
  onVerifyL3Static: () => void;
  onVerifyL3Swept: () => void;
  onVerifyL3Corridor: (instanceId: string, axis: [number, number, number], distanceMm: number) => void;
  onJumpToCollisionFrame: (stepIndex: number) => void;
}

export const L2L3VerificationTabs: React.FC<L2L3VerificationTabsProps> = ({
  tab,
  doc,
  selectedInst,
  busy,
  lastSolve,
  sweepPlaying,
  sweepFraction,
  staticReport,
  sweptReport,
  corridorReport,
  onSolveKinematics,
  onSweepKinematics,
  onScrubDrive,
  onToggleSweepPlay,
  onToggleObstacle,
  onVerifyL3Static,
  onVerifyL3Swept,
  onVerifyL3Corridor,
  onJumpToCollisionFrame,
}) => {
  const [corridorAxisKey, setCorridorAxisKey] = useState("+Z");
  const [corridorDistMm, setCorridorDistMm] = useState(80);

  const primaryDriveJoint = useMemo(() => {
    const joints = Object.values(doc.kinematic_joints || {});
    return (
      joints.find((j) => j.is_driven && j.enabled) ??
      joints.find((j) => j.enabled && (j.joint_type === "prismatic" || j.joint_type === "revolute")) ??
      null
    );
  }, [doc]);

  const obstacleInst = doc.instances["inst-obstacle"] ?? null;

  if (tab === "l2") {
    return (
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
              <span className="mono">{Math.round(sweepFraction * 100)}%</span>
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
    );
  }

  return (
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
  );
};
