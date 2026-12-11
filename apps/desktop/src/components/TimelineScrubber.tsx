import React from "react";
import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import type { L4ADynamicsResult } from "../types/engine";

interface TimelineScrubberProps {
  dynamics: L4ADynamicsResult;
  frameIndex: number;
  playing: boolean;
  onSeek: (idx: number) => void;
  onTogglePlay: () => void;
}

export const TimelineScrubber: React.FC<TimelineScrubberProps> = ({
  dynamics,
  frameIndex,
  playing,
  onSeek,
  onTogglePlay,
}) => {
  const frames = dynamics.frames;
  const clampedIdx = Math.max(0, Math.min(frames.length - 1, frameIndex));
  const cur = frames[clampedIdx];
  const maxTorque = Math.max(
    0.05,
    ...frames.map((f) => Math.abs(f.motor_torque_nm))
  );

  // Build SVG sparkline path of |τ(t)| across timeline
  const sparkPath = frames
    .map((f, i) => {
      const x = (i / Math.max(1, frames.length - 1)) * 100;
      const y = 26 - (Math.abs(f.motor_torque_nm) / maxTorque) * 22;
      return `${i === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
    })
    .join(" ");

  const cursorX = (clampedIdx / Math.max(1, frames.length - 1)) * 100;
  const tipSagUm =
    Math.hypot(
      cur.bushing.tip_deflection_mm[0],
      cur.bushing.tip_deflection_mm[1],
      cur.bushing.tip_deflection_mm[2]
    ) * 1000;

  return (
    <div className="timeline-dock">
      <div className="timeline-controls">
        <button
          className="btn btn-xs"
          onClick={() => onSeek(Math.max(0, clampedIdx - 1))}
          title="Previous dynamics frame"
        >
          <SkipBack size={11} />
        </button>
        <button className="btn btn-xs btn-primary" onClick={onTogglePlay}>
          {playing ? <Pause size={11} /> : <Play size={11} />}
          {playing ? "Pause" : "Play L4-A"}
        </button>
        <button
          className="btn btn-xs"
          onClick={() => onSeek(Math.min(frames.length - 1, clampedIdx + 1))}
          title="Next dynamics frame"
        >
          <SkipForward size={11} />
        </button>
        <span className="chip chip-accent">
          t = {cur.time_s.toFixed(3)}s / {dynamics.total_duration_s.toFixed(2)}s
        </span>
        <span className="chip">{cur.phase.toUpperCase()}</span>
      </div>

      <div className="timeline-track-wrap">
        <svg className="timeline-spark" viewBox="0 0 100 28" preserveAspectRatio="none">
          <path d={sparkPath} fill="none" stroke="#38bdf8" strokeWidth="1.2" vectorEffect="non-scaling-stroke" />
          <line
            x1={cursorX}
            y1={0}
            x2={cursorX}
            y2={28}
            stroke="#f59e0b"
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <input
          className="timeline-slider"
          type="range"
          min={0}
          max={Math.max(0, frames.length - 1)}
          value={clampedIdx}
          onChange={(e) => onSeek(Number(e.target.value))}
        />
      </div>

      <div className="timeline-metrics mono">
        <span>s={cur.stroke_mm.toFixed(1)}mm</span>
        <span>ω={cur.motor_speed_rpm.toFixed(0)}rpm</span>
        <span>τ={cur.motor_torque_nm.toFixed(3)}N·m</span>
        <span>Fmax={cur.bushing.max_support_load_n.toFixed(1)}N</span>
        <span>Δtip={tipSagUm.toFixed(2)}µm</span>
      </div>
    </div>
  );
};
