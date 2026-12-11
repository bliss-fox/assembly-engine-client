import React from "react";
import {
  Activity,
  Box,
  Cpu,
  Download,
  FileJson,
  FolderOpen,
  Hand,
  Layers,
  Redo2,
  RefreshCw,
  ShieldAlert,
  Undo2,
} from "lucide-react";
import type { KernelHealth, TauriKernelStatus } from "../ipc/client";
import type { HistoryInfo } from "../types/engine";

interface TopToolbarProps {
  health: KernelHealth | null;
  sidecarStatus: TauriKernelStatus | null;
  history: HistoryInfo | null;
  busy: boolean;
  dragMode: boolean;
  onLoadDemo: () => void;
  onLoadM2GantryDemo: () => void;
  onToggleDragMode: () => void;
  onImportStep: () => void;
  onHotReload: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onExportStep: () => void;
  onExportUsd: () => void;
  onExportReport: () => void;
  onSimulateCrash: () => void;
  onRestartKernel: () => void;
}

export const TopToolbar: React.FC<TopToolbarProps> = ({
  health,
  sidecarStatus,
  history,
  busy,
  dragMode,
  onLoadDemo,
  onLoadM2GantryDemo,
  onToggleDragMode,
  onImportStep,
  onHotReload,
  onUndo,
  onRedo,
  onExportStep,
  onExportUsd,
  onExportReport,
  onSimulateCrash,
  onRestartKernel,
}) => {
  return (
    <header className="top-toolbar">
      <div className="toolbar-group">
        <div className="brand-mark">
          <Box size={16} color="#38bdf8" />
          <span>Assembly Engine Client</span>
          <span className="brand-badge">M4 · L0–L4B</span>
        </div>

        <button className="btn" disabled={busy} onClick={onLoadDemo} title="Load M1 4-part real OCCT demo subassembly">
          <Box size={13} />
          M1 Demo
        </button>

        <button className="btn btn-ok" disabled={busy} onClick={onLoadM2GantryDemo} title="Load M2 Dual-Rail 4-Carriage Ballscrew + Timing-Belt Gantry (15 virtual constraints -> 1 DOF)">
          <Cpu size={13} />
          M2 Gantry
        </button>

        <button
          className={`btn ${dragMode ? "btn-primary" : ""}`}
          disabled={busy}
          onClick={onToggleDragMode}
          title="Drag moving parts directly in 3D viewport along L2 constrained kinematic manifold"
        >
          <Hand size={13} />
          {dragMode ? "Drag: ON" : "Drag Mode"}
        </button>

        <button className="btn" disabled={busy} onClick={onImportStep} title="Import external STEP AP214/AP242 file">
          <FolderOpen size={13} />
          STEP
        </button>

        <button className="btn" disabled={busy} onClick={onHotReload} title="Reload modified external STEP files and replay non-destructive Modifier Stack">
          <RefreshCw size={13} />
          Hot-Reload
        </button>

        <button
          className="btn"
          disabled={busy || !history?.can_undo}
          onClick={onUndo}
          title="STM Atomic Undo (Ctrl+Z)"
        >
          <Undo2 size={13} />
          Undo
        </button>

        <button
          className="btn"
          disabled={busy || !history?.can_redo}
          onClick={onRedo}
          title="STM Atomic Redo (Ctrl+Y)"
        >
          <Redo2 size={13} />
          Redo
        </button>

        <button className="btn btn-primary" disabled={busy} onClick={onExportStep} title="Export modified assembly to ISO 10303-242 STEP AP242">
          <Download size={13} />
          STEP
        </button>

        <button className="btn" disabled={busy} onClick={onExportUsd} title="Export OpenUSD (.usda) collaboration scene">
          <Layers size={13} />
          USD
        </button>

        <button className="btn" disabled={busy} onClick={onExportReport} title="Export structured L0-L4 Engineering Verification Bill JSON">
          <FileJson size={13} />
          Bill
        </button>
      </div>

      <div className="toolbar-group">
        <span
          className={`chip ${health?.ok ? "chip-ok" : "chip-err"}`}
          title={sidecarStatus?.last_error ?? undefined}
        >
          <Activity size={11} />
          {health?.ok
            ? `${health.backend} · PID ${health.pid} · ${health.transport}`
            : sidecarStatus?.circuit_open
            ? "Kernel Halted (Circuit Open)"
            : "Kernel Reconnecting..."}
        </span>
        {sidecarStatus?.circuit_open && (
          <button
            className="btn btn-xs btn-primary"
            onClick={onRestartKernel}
            title={sidecarStatus.last_error ?? "Restart Python microkernel sidecar"}
          >
            <RefreshCw size={11} />
            Restart Kernel
          </button>
        )}
        {health?.debug_crash_enabled && (
          <button
            className="btn btn-xs btn-warn"
            disabled={busy || !health?.ok}
            onClick={onSimulateCrash}
            title="Test sidecar crash isolation & STM checkpoint recovery"
          >
            <ShieldAlert size={12} />
            Crash-Test
          </button>
        )}
      </div>
    </header>
  );
};
