import React from "react";
import { Anchor, Compass, Eye, Grid } from "lucide-react";
import type { AssemblyDocument, PickedTarget, ShmMetadata } from "../types/engine";
import type { ViewportStats } from "../viewport/CadViewport";

interface ViewportHudProps {
  doc: AssemblyDocument | null;
  hoverTarget: PickedTarget | null;
  stats: ViewportStats;
  shm: ShmMetadata | null;
  showPorts: boolean;
  showEdges: boolean;
  wireframe: boolean;
  onTogglePorts: () => void;
  onToggleEdges: () => void;
  onToggleWireframe: () => void;
  onCameraPreset: (preset: "iso" | "top" | "front" | "right" | "fit") => void;
}

export const ViewportHud: React.FC<ViewportHudProps> = ({
  doc,
  hoverTarget,
  stats,
  shm,
  showPorts,
  showEdges,
  wireframe,
  onTogglePorts,
  onToggleEdges,
  onToggleWireframe,
  onCameraPreset,
}) => {
  const describeHover = (): string => {
    if (!hoverTarget || hoverTarget.kind === "none" || !doc || !hoverTarget.definitionId) {
      return "GPU ID-Buffer Ready · Hover any B-Rep Face, Edge, or Port Anchor";
    }
    const defn = doc.definitions[hoverTarget.definitionId];
    const partLabel = defn?.name ?? hoverTarget.instanceId;
    if (hoverTarget.kind === "port" && hoverTarget.portUuid) {
      const p = defn?.ports.find((x) => x.port_uuid === hoverTarget.portUuid);
      return `ID-Buf ${hoverTarget.pickTimeUs}µs · PORT [${p?.interface_type ?? "?"}] ${p?.name ?? hoverTarget.portUuid}`;
    }
    if (hoverTarget.kind === "face") {
      const fm = defn?.face_metadata[String(hoverTarget.brepId)];
      if (!fm) return `ID-Buf ${hoverTarget.pickTimeUs}µs · ${partLabel} · Face #${hoverTarget.brepId}`;
      const geom =
        fm.surface_kind === "cylinder"
          ? `Cylinder Ø${fm.diameter_mm?.toFixed(2)}mm${fm.thread_guess ? ` (${fm.thread_guess.thread_size} ${fm.thread_guess.hole_role})` : ""}`
          : `${fm.surface_kind} · ${fm.area_mm2.toFixed(0)} mm²`;
      return `ID-Buf ${hoverTarget.pickTimeUs}µs · ${partLabel} · Face #${hoverTarget.brepId} · ${geom}`;
    }
    if (hoverTarget.kind === "edge") {
      const em = defn?.edge_metadata[String(hoverTarget.brepId)];
      const geom = em?.curve_kind === "circle" ? `Circle Ø${em.diameter_mm?.toFixed(2)}mm` : `${em?.curve_kind ?? "Edge"} L=${em?.length_mm?.toFixed(1)}mm`;
      return `ID-Buf ${hoverTarget.pickTimeUs}µs · ${partLabel} · Edge #${hoverTarget.brepId} · ${geom}`;
    }
    return "GPU ID-Buffer Ready";
  };

  return (
    <>
      <div className="hud-top-left">
        <div className="hud-pill">
          <Compass size={12} color="#38bdf8" />
          {(["iso", "top", "front", "right", "fit"] as const).map((preset) => (
            <button
              key={preset}
              className="btn btn-xs"
              onClick={() => onCameraPreset(preset)}
            >
              {preset.toUpperCase()}
            </button>
          ))}
        </div>

        <div className="hud-pill">
          <button
            className={`btn btn-xs ${showPorts ? "btn-primary" : ""}`}
            onClick={onTogglePorts}
          >
            <Anchor size={11} /> Ports
          </button>
          <button
            className={`btn btn-xs ${showEdges ? "btn-primary" : ""}`}
            onClick={onToggleEdges}
          >
            <Grid size={11} /> B-Rep Edges
          </button>
          <button
            className={`btn btn-xs ${wireframe ? "btn-primary" : ""}`}
            onClick={onToggleWireframe}
          >
            <Eye size={11} /> Wire
          </button>
        </div>
      </div>

      <div className="hud-bottom-left">
        <div className="hud-pill" style={{ maxWidth: "65%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {describeHover()}
        </div>

        <div className="hud-pill">
          <span>{stats.rendererLabel}</span>
          <span>· {stats.fps} FPS</span>
          <span>· {stats.instancedGroups} Inst</span>
          {shm && (
            <span>
              · SHM {(shm.mesh_payload_bytes / 1024).toFixed(1)}KB / Pose {shm.pose_payload_bytes}B
            </span>
          )}
        </div>
      </div>
    </>
  );
};
