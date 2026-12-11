import React, { useState } from "react";
import { Cpu, Server, Zap } from "lucide-react";
import type {
  ComputeCapabilities,
  L4ADynamicsResult,
  L4BInsertionResult,
  L4BMonteCarloResult,
  PartDefinition,
  PortDatum,
} from "../../types/engine";
import { InsertionForceChart, MonteCarloScatterChart } from "../InsertionForceChart";
import { MotorTorqueChart } from "../MotorTorqueChart";

interface L4PhysicsTabsProps {
  tab: "l4a" | "l4b";
  selectedDef: PartDefinition | null;
  selectedPort: PortDatum | null;
  busy: boolean;
  dynamicsResult: L4ADynamicsResult | null;
  dynamicsFrameIdx: number;
  computeCaps: ComputeCapabilities | null;
  l4bInsertion: L4BInsertionResult | null;
  l4bMonteCarlo: L4BMonteCarloResult | null;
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
  onConfigureRemoteOffload: (url: string | null, enabled: boolean, authToken?: string | null) => void;
}

export const L4PhysicsTabs: React.FC<L4PhysicsTabsProps> = ({
  tab,
  selectedDef,
  selectedPort,
  busy,
  dynamicsResult,
  dynamicsFrameIdx,
  computeCaps,
  l4bInsertion,
  l4bMonteCarlo,
  onRunL4ADynamics,
  onRunL4BInsertion,
  onRunL4BMonteCarlo,
  onConfigureRemoteOffload,
}) => {
  const [motorPreset, setMotorPreset] = useState("servo_400w_standard");
  const [dynProfile, setDynProfile] = useState("trapezoidal");
  const [dynMoveTime, setDynMoveTime] = useState(0.45);
  const [dynPayloadKg, setDynPayloadKg] = useState(5.0);
  const [dynPayloadY, setDynPayloadY] = useState(85.0);
  const [dynProcessN, setDynProcessN] = useState(30.0);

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
  const [lanToken, setLanToken] = useState("");
  const [lanEnabled, setLanEnabled] = useState(false);

  if (tab === "l4a") {
    return (
      <>
        <div className="card">
          <div className="card-title">
            <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <Zap size={12} color="#f59e0b" /> L4-A ChLinkBushing Dynamics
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
              <input type="number" step="0.05" min="0.08" value={dynMoveTime} onChange={(e) => setDynMoveTime(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>Payload Mass (kg)</label>
              <input type="number" step="0.5" min="0" value={dynPayloadKg} onChange={(e) => setDynPayloadKg(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>Cantilever Y (mm)</label>
              <input type="number" step="10" value={dynPayloadY} onChange={(e) => setDynPayloadY(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>Process Force (N)</label>
              <input type="number" step="5" value={dynProcessN} onChange={(e) => setDynProcessN(Number(e.target.value))} />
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
    );
  }

  return (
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
        <div className="field">
          <label>Offload Auth Token (optional)</label>
          <input
            type="password"
            placeholder="X-Asmk-Offload-Token"
            value={lanToken}
            onChange={(e) => setLanToken(e.target.value)}
          />
        </div>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            className={`btn btn-xs ${lanEnabled ? "btn-ok" : ""}`}
            disabled={busy}
            onClick={() => {
              const next = !lanEnabled;
              setLanEnabled(next);
              onConfigureRemoteOffload(lanUrl, next, lanToken.trim() || null);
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
  );
};
