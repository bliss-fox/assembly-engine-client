import React from "react";
import type { L4BInsertionResult, L4BMonteCarloResult } from "../types/engine";

export const InsertionForceChart: React.FC<{ result: L4BInsertionResult }> = ({ result }) => {
  const W = 296;
  const H = 148;
  const padL = 36;
  const padR = 10;
  const padT = 12;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const trace = result.trace;
  if (!trace.length) return null;

  const zMin = trace[0].z_cmd_mm;
  const zMax = Math.max(result.config.target_depth_mm, trace[trace.length - 1].z_cmd_mm, 5);
  const fLimit = result.config.force_limit_n;
  const fMax = Math.max(fLimit * 1.15, result.peak_insertion_force_n * 1.15, 40);

  const sx = (z: number) => padL + ((z - zMin) / Math.max(zMax - zMin, 1e-3)) * plotW;
  const sy = (f: number) => padT + plotH - (Math.min(f, fMax) / fMax) * plotH;

  const forcePath = trace
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.z_cmd_mm).toFixed(1)} ${sy(pt.force_z_n).toFixed(1)}`)
    .join(" ");

  const entryX0 = sx(0);
  const entryX1 = sx(Math.max(0.4, result.config.hole_chamfer_mm + result.config.peg_chamfer_mm));
  const limitY = sy(fLimit);

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: "block", background: "#0b0f15", borderRadius: 5, border: "1px solid #253347" }}>
      {/* Chamfer lead-in band */}
      <rect
        x={Math.max(padL, entryX0)}
        y={padT}
        width={Math.max(2, entryX1 - Math.max(padL, entryX0))}
        height={plotH}
        fill="rgba(56, 189, 248, 0.14)"
      />

      {/* Horizontal grid */}
      {[0, 0.5, 1].map((g) => {
        const y = padT + plotH * (1 - g);
        return (
          <g key={g}>
            <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1b2636" strokeWidth="1" />
            <text x={padL - 4} y={y + 3} textAnchor="end" fill="#6b7f99" fontSize="8" fontFamily="monospace">
              {Math.round(fMax * g)}
            </text>
          </g>
        );
      })}

      {/* Force limit threshold */}
      <line x1={padL} y1={limitY} x2={W - padR} y2={limitY} stroke="#f87171" strokeWidth="1.2" strokeDasharray="4 3" />

      {/* Insertion force Fz(z) trajectory */}
      <path
        d={forcePath}
        fill="none"
        stroke={result.passed ? "#34d399" : "#f87171"}
        strokeWidth="1.8"
      />

      {/* Jam depth marker */}
      {result.jam_depth_mm !== null && (
        <line
          x1={sx(result.jam_depth_mm)}
          y1={padT}
          x2={sx(result.jam_depth_mm)}
          y2={padT + plotH}
          stroke="#f59e0b"
          strokeWidth="1.3"
          strokeDasharray="3 2"
        />
      )}

      <text x={padL + 3} y={padT + 9} fill="#f87171" fontSize="8" fontFamily="monospace">
        -- F_lim {fLimit}N
      </text>
      <text x={W - padR} y={H - 4} textAnchor="end" fill="#9eb0c7" fontSize="8" fontFamily="monospace">
        z_cmd (mm) → {zMax.toFixed(0)}mm
      </text>
    </svg>
  );
};

export const MonteCarloScatterChart: React.FC<{ mc: L4BMonteCarloResult }> = ({ mc }) => {
  const W = 296;
  const H = 136;
  const padL = 34;
  const padR = 10;
  const padT = 12;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxOff = Math.max(0.5, ...mc.scatter.map((s) => s.radial_offset_mm)) * 1.08;
  const maxTilt = Math.max(2.0, ...mc.scatter.map((s) => s.tilt_mrad)) * 1.08;

  const sx = (v: number) => padL + (v / maxOff) * plotW;
  const sy = (v: number) => padT + plotH - (v / maxTilt) * plotH;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: "block", background: "#0b0f15", borderRadius: 5, border: "1px solid #253347" }}>
      {[0, 0.5, 1].map((g) => {
        const y = padT + plotH * (1 - g);
        return (
          <g key={g}>
            <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1b2636" strokeWidth="1" />
            <text x={padL - 4} y={y + 3} textAnchor="end" fill="#6b7f99" fontSize="8" fontFamily="monospace">
              {(maxTilt * g).toFixed(1)}
            </text>
          </g>
        );
      })}
      {mc.scatter.map((pt, i) => (
        <circle
          key={i}
          cx={sx(pt.radial_offset_mm)}
          cy={sy(pt.tilt_mrad)}
          r="2.4"
          opacity="0.88"
          fill={
            pt.outcome === "inserted_smooth"
              ? "#34d399"
              : pt.outcome === "force_exceeded"
              ? "#f59e0b"
              : "#f87171"
          }
        />
      ))}
      <text x={padL + 3} y={padT + 9} fill="#34d399" fontSize="8" fontFamily="monospace">
        ● OK  <tspan fill="#f87171">● Jam/Miss</tspan>
      </text>
      <text x={W - padR} y={H - 4} textAnchor="end" fill="#9eb0c7" fontSize="8" fontFamily="monospace">
        Radial Offset (mm) vs Tilt (mrad)
      </text>
    </svg>
  );
};
