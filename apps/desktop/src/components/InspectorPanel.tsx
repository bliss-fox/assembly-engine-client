import React from "react";
import { CheckCircle2 } from "lucide-react";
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
  SweptVerificationReport,
} from "../types/engine";
import { L1EditAndSnapTabs } from "./inspector/L1EditAndSnapTabs";
import { L2L3VerificationTabs } from "./inspector/L2L3VerificationTabs";
import { L4PhysicsTabs } from "./inspector/L4PhysicsTabs";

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
  onConfigureRemoteOffload: (url: string | null, enabled: boolean, authToken?: string | null) => void;
}

const TABS: Array<[InspectorTab, string]> = [
  ["snap", "Snap"],
  ["edit", "5 Ops"],
  ["stack", "Stack"],
  ["ports", "Ports"],
  ["l2", "L2"],
  ["l3", "L3"],
  ["l4a", "L4A"],
  ["l4b", "L4B"],
  ["stm", "STM"],
];

export const InspectorPanel: React.FC<InspectorPanelProps> = (props) => {
  const { snapshot, activeTab, onChangeTab, selectedInstanceId, selectedPortUuid } = props;
  const doc = snapshot?.document ?? null;
  const selectedInst = selectedInstanceId && doc ? doc.instances[selectedInstanceId] : null;
  const selectedDef = selectedInst && doc ? doc.definitions[selectedInst.definition_id] : null;
  const selectedPort: PortDatum | null =
    selectedDef?.ports.find((p) => p.port_uuid === selectedPortUuid) ?? selectedDef?.ports[0] ?? null;

  return (
    <aside className="side-panel right">
      <div className="tab-bar">
        {TABS.map(([id, label]) => (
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
        {snapshot && (activeTab === "snap" || activeTab === "edit" || activeTab === "stack" || activeTab === "ports") && (
          <L1EditAndSnapTabs
            tab={activeTab}
            snapshot={snapshot}
            selectedInst={selectedInst}
            selectedDef={selectedDef}
            selectedPort={selectedPort}
            pickedTarget={props.pickedTarget}
            busy={props.busy}
            onSnapMate={props.onSnapMate}
            onProjectHolesAndFasteners={props.onProjectHolesAndFasteners}
            onAddModifier={props.onAddModifier}
            onCreateStockBridge={props.onCreateStockBridge}
            onToggleModifier={props.onToggleModifier}
            onRemoveModifier={props.onRemoveModifier}
            onCreatePortFromFace={props.onCreatePortFromFace}
            onUpdateStiffness={props.onUpdateStiffness}
          />
        )}

        {doc && (activeTab === "l2" || activeTab === "l3") && (
          <L2L3VerificationTabs
            tab={activeTab}
            doc={doc}
            selectedInst={selectedInst}
            busy={props.busy}
            lastSolve={props.lastSolve}
            sweepPlaying={props.sweepPlaying}
            sweepFraction={props.sweepFraction}
            staticReport={props.staticReport}
            sweptReport={props.sweptReport}
            corridorReport={props.corridorReport}
            onSolveKinematics={props.onSolveKinematics}
            onSweepKinematics={props.onSweepKinematics}
            onScrubDrive={props.onScrubDrive}
            onToggleSweepPlay={props.onToggleSweepPlay}
            onToggleObstacle={props.onToggleObstacle}
            onVerifyL3Static={props.onVerifyL3Static}
            onVerifyL3Swept={props.onVerifyL3Swept}
            onVerifyL3Corridor={props.onVerifyL3Corridor}
            onJumpToCollisionFrame={props.onJumpToCollisionFrame}
          />
        )}

        {doc && (activeTab === "l4a" || activeTab === "l4b") && (
          <L4PhysicsTabs
            tab={activeTab}
            selectedDef={selectedDef}
            selectedPort={selectedPort}
            busy={props.busy}
            dynamicsResult={props.dynamicsResult}
            dynamicsFrameIdx={props.dynamicsFrameIdx}
            computeCaps={props.computeCaps}
            l4bInsertion={props.l4bInsertion}
            l4bMonteCarlo={props.l4bMonteCarlo}
            onRunL4ADynamics={props.onRunL4ADynamics}
            onRunL4BInsertion={props.onRunL4BInsertion}
            onRunL4BMonteCarlo={props.onRunL4BMonteCarlo}
            onConfigureRemoteOffload={props.onConfigureRemoteOffload}
          />
        )}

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
