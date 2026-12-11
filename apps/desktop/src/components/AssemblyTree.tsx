import React from "react";
import { Anchor, FlipHorizontal2, Layers, Link2, Lock, RotateCw } from "lucide-react";
import type { AssemblyDocument, PartInstance } from "../types/engine";

interface AssemblyTreeProps {
  doc: AssemblyDocument | null;
  selectedInstanceId: string | null;
  selectedPortUuid: string | null;
  onSelectInstance: (instanceId: string) => void;
  onSelectPort: (instanceId: string, portUuid: string) => void;
  onFlipMate: (mateId: string) => void;
  onRotateMate: (mateId: string) => void;
}

export const AssemblyTree: React.FC<AssemblyTreeProps> = ({
  doc,
  selectedInstanceId,
  selectedPortUuid,
  onSelectInstance,
  onSelectPort,
  onFlipMate,
  onRotateMate,
}) => {
  if (!doc) {
    return (
      <aside className="side-panel">
        <div className="panel-header">Assembly Tree</div>
        <div className="panel-scroll muted">Waiting for local microkernel...</div>
      </aside>
    );
  }

  const standalone: PartInstance[] = [];
  const instancedCounts = new Map<string, { label: string; count: number; defId: string }>();

  for (const inst of Object.values(doc.instances)) {
    if (inst.instancing_group_id) {
      const existing = instancedCounts.get(inst.instancing_group_id);
      if (existing) existing.count += 1;
      else {
        const defn = doc.definitions[inst.definition_id];
        instancedCounts.set(inst.instancing_group_id, {
          label: defn?.name || inst.name,
          count: 1,
          defId: inst.definition_id,
        });
      }
    } else {
      standalone.push(inst);
    }
  }

  const mates = Object.values(doc.mates);

  return (
    <aside className="side-panel">
      <div className="panel-header">
        <span>Assembly Scene Graph (L0)</span>
        <span className="mono">rev {doc.revision}</span>
      </div>

      <div className="panel-scroll">
        {standalone.map((inst) => {
          const defn = doc.definitions[inst.definition_id];
          if (!defn) return null;
          const active = inst.instance_id === selectedInstanceId;
          return (
            <div
              key={inst.instance_id}
              className={`card ${active ? "card-active" : ""}`}
              onClick={() => onSelectInstance(inst.instance_id)}
              style={{ cursor: "pointer" }}
            >
              <div className="card-title">
                <span style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                  <span
                    style={{
                      width: 9,
                      height: 9,
                      borderRadius: 2,
                      background: defn.color_hex,
                      flexShrink: 0,
                    }}
                  />
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {inst.name}
                  </span>
                </span>
                {inst.fixed && (
                  <span className="chip">
                    <Lock size={9} /> FIX
                  </span>
                )}
              </div>

              <div className="muted mono" style={{ display: "flex", justifyContent: "space-between" }}>
                <span>
                  {defn.geometry_cache.face_count}F / {defn.geometry_cache.edge_count}E ·{" "}
                  {(defn.geometry_cache.volume_mm3 / 1000).toFixed(1)} cm³
                </span>
                {defn.modifiers.length > 0 && (
                  <span style={{ color: "#38bdf8" }}>{defn.modifiers.length} mod</span>
                )}
              </div>

              {defn.hot_reload_warnings.length > 0 && (
                <div className="chip chip-warn" style={{ borderRadius: 4, whiteSpace: "normal" }}>
                  ⚠ {defn.hot_reload_warnings[0]}
                </div>
              )}

              <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                {defn.ports.map((p) => (
                  <div
                    key={p.port_uuid}
                    className={`port-row ${selectedPortUuid === p.port_uuid && active ? "selected" : ""}`}
                    onClick={(ev) => {
                      ev.stopPropagation();
                      onSelectPort(inst.instance_id, p.port_uuid);
                    }}
                  >
                    <span style={{ display: "flex", alignItems: "center", gap: 5, overflow: "hidden" }}>
                      <Anchor size={10} color={p.health === "broken" ? "#f87171" : "#38bdf8"} />
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {p.name}
                      </span>
                    </span>
                    <span
                      className={`chip ${
                        p.health === "broken" ? "chip-err" : p.health === "evolved" ? "chip-ok" : ""
                      }`}
                    >
                      {p.interface_type}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          );
        })}

        {instancedCounts.size > 0 && (
          <div className="card">
            <div className="card-title">
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                <Layers size={12} color="#34d399" /> Hardware Instanced Fasteners
              </span>
              <span className="chip chip-ok">GPU InstancedMesh</span>
            </div>
            {Array.from(instancedCounts.entries()).map(([gid, info]) => (
              <div key={gid} className="port-row" style={{ cursor: "default" }}>
                <span>{info.label}</span>
                <span className="chip chip-accent">×{info.count}</span>
              </div>
            ))}
          </div>
        )}

        <div className="card">
          <div className="card-title">
            <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <Link2 size={12} color="#38bdf8" /> Active Mates (Port UUID Bound)
            </span>
            <span className="mono">{mates.length}</span>
          </div>
          {mates.length === 0 ? (
            <div className="muted">No mates yet. Use Snap Mate tab or click a recommendation.</div>
          ) : (
            mates.map((m) => (
              <div key={m.mate_id} className="port-row" style={{ flexDirection: "column", alignItems: "stretch" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="mono" style={{ fontSize: 10.5 }}>
                    {m.child_instance_id} → {m.parent_instance_id}
                  </span>
                  <span className={`chip ${m.health === "valid" ? "chip-ok" : "chip-err"}`}>
                    {m.health}
                  </span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 4 }}>
                  <span className="muted mono">
                    {m.mate_kind} · {m.step_rotation_deg}° {m.flipped ? "· FLIP" : ""}
                  </span>
                  <div style={{ display: "flex", gap: 4 }}>
                    <button
                      className="btn btn-xs"
                      onClick={() => onFlipMate(m.mate_id)}
                      title="Flip mate normal (F)"
                    >
                      <FlipHorizontal2 size={10} /> F
                    </button>
                    <button
                      className="btn btn-xs"
                      onClick={() => onRotateMate(m.mate_id)}
                      title="Step-rotate 90° (R)"
                    >
                      <RotateCw size={10} /> R
                    </button>
                  </div>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </aside>
  );
};
