import React from "react";
import type { MotorEnvelopeReport } from "../types/engine";

interface MotorTorqueChartProps {
  envelope: MotorEnvelopeReport;
  activeFrameIndex: number;
}

export const MotorTorqueChart: React.FC<MotorTorqueChartProps> = ({
  envelope,
  activeFrameIndex,
}) => {
  const W = 296;
  const H = 176;
  const padL = 38;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const nodes = envelope.motor.nodes;
  const pts = envelope.operating_points;
  const maxRpm = Math.max(
    envelope.motor.max_speed_rpm * 1.05,
    envelope.peak_speed_rpm * 1.08,
    1000
  );
  const maxTorque = Math.max(
    ...nodes.map((n) => n.peak_torque_nm),
    envelope.peak_torque_nm * 1.15,
    0.5
  );

  const sx = (rpm: number) => padL + (Math.abs(rpm) / maxRpm) * plotW;
  const sy = (tau: number) => padT + plotH - (Math.abs(tau) / maxTorque) * plotH;

  const peakPath = nodes
    .map((n, i) => `${i === 0 ? "M" : "L"} ${sx(n.speed_rpm).toFixed(1)} ${sy(n.peak_torque_nm).toFixed(1)}`)
    .join(" ");

  const contPath = nodes
    .map((n, i) => `${i === 0 ? "M" : "L"} ${sx(n.speed_rpm).toFixed(1)} ${sy(n.continuous_torque_nm).toFixed(1)}`)
    .join(" ");

  const contFill =
    contPath +
    ` L ${sx(nodes[nodes.length - 1].speed_rpm).toFixed(1)} ${sy(0).toFixed(1)} L ${sx(0).toFixed(1)} ${sy(0).toFixed(1)} Z`;

  const trajPath = pts
    .map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.speed_rpm).toFixed(1)} ${sy(p.torque_nm).toFixed(1)}`)
    .join(" ");

  const clamped = Math.max(0, Math.min(pts.length - 1, activeFrameIndex));
  const activePt = pts[clamped];

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: "block", background: "#0b0f15", borderRadius: 5, border: "1px solid #253347" }}>
      {/* Grid lines */}
      {[0, 0.25, 0.5, 0.75, 1].map((g) => {
        const y = padT + plotH * (1 - g);
        return (
          <g key={g}>
            <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1b2636" strokeWidth="1" />
            <text x={padL - 4} y={y + 3} textAnchor="end" fill="#6b7f99" fontSize="8.5" fontFamily="monospace">
              {(maxTorque * g).toFixed(2)}
            </text>
          </g>
        );
      })}
      {[0, 0.5, 1].map((g) => {
        const x = padL + plotW * g;
        return (
          <text key={g} x={x} y={H - 8} textAnchor="middle" fill="#6b7f99" fontSize="8.5" fontFamily="monospace">
            {Math.round(maxRpm * g)}
          </text>
        );
      })}

      {/* Continuous zone fill & curve */}
      <path d={contFill} fill="rgba(52, 211, 153, 0.12)" />
      <path d={contPath} fill="none" stroke="#34d399" strokeWidth="1.6" />

      {/* Peak torque envelope */}
      <path d={peakPath} fill="none" stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="4 3" />

      {/* Dynamic operating trajectory */}
      <path d={trajPath} fill="none" stroke="#38bdf8" strokeWidth="1.4" opacity="0.85" />

      {/* Operating sample dots */}
      {pts.map((p, idx) => (
        <circle
          key={idx}
          cx={sx(p.speed_rpm)}
          cy={sy(p.torque_nm)}
          r={p.zone === "peak_exceeded" || p.zone === "speed_exceeded" ? 2.8 : 1.7}
          fill={
            p.zone === "peak_exceeded" || p.zone === "speed_exceeded"
              ? "#f87171"
              : p.zone === "intermittent_peak"
              ? "#f59e0b"
              : "#38bdf8"
          }
        />
      ))}

      {/* Active timeline operating point highlight */}
      {activePt && (
        <g>
          <circle
            cx={sx(activePt.speed_rpm)}
            cy={sy(activePt.torque_nm)}
            r="6.5"
            fill="rgba(56, 189, 248, 0.25)"
            stroke="#38bdf8"
            strokeWidth="1.2"
          />
          <circle
            cx={sx(activePt.speed_rpm)}
            cy={sy(activePt.torque_nm)}
            r="3.2"
            fill="#ffffff"
          />
        </g>
      )}

      {/* Axis Labels & Legend */}
      <text x={padL + 3} y={padT + 9} fill="#f59e0b" fontSize="8" fontFamily="monospace">
        -- Peak (N·m)
      </text>
      <text x={padL + 78} y={padT + 9} fill="#34d399" fontSize="8" fontFamily="monospace">
        — Cont
      </text>
      <text x={W - padR} y={H - 2} textAnchor="end" fill="#9eb0c7" fontSize="8" fontFamily="monospace">
        |ω| (rpm)
      </text>
    </svg>
  );
};
