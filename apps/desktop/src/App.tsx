import React, { useCallback, useEffect, useRef, useState } from "react";
import { AssemblyTree } from "./components/AssemblyTree";
import { InspectorPanel, type InspectorTab } from "./components/InspectorPanel";
import { TimelineScrubber } from "./components/TimelineScrubber";
import { TopToolbar } from "./components/TopToolbar";
import { ViewportHud } from "./components/ViewportHud";
import { EngineClient, type KernelHealth, type TauriKernelStatus } from "./ipc/client";
import type {
  ComputeCapabilities,
  CorridorReport,
  EngineStateSnapshot,
  L4ADynamicsResult,
  L4BInsertionResult,
  L4BMonteCarloResult,
  MechanismSolveResult,
  PickedTarget,
  StaticVerificationReport,
  SweepResult,
  SweptVerificationReport,
} from "./types/engine";
import { CadViewport, type ViewportStats } from "./viewport/CadViewport";

const client = new EngineClient();

export const App: React.FC = () => {
  const viewportHostRef = useRef<HTMLDivElement | null>(null);
  const viewportRef = useRef<CadViewport | null>(null);
  const lastMeshRevRef = useRef<number>(-1);
  const lastPoseRevRef = useRef<number>(-1);
  const lastDocRevRef = useRef<number>(-1);

  const [health, setHealth] = useState<KernelHealth | null>(null);
  const [sidecarStatus, setSidecarStatus] = useState<TauriKernelStatus | null>(null);
  const [snapshot, setSnapshot] = useState<EngineStateSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<{ text: string; isError?: boolean } | null>(null);

  const [activeTab, setActiveTab] = useState<InspectorTab>("snap");
  const [selectedInstanceId, setSelectedInstanceId] = useState<string | null>(null);
  const [selectedPortUuid, setSelectedPortUuid] = useState<string | null>(null);
  const [hoverTarget, setHoverTarget] = useState<PickedTarget | null>(null);
  const [pickedTarget, setPickedTarget] = useState<PickedTarget | null>(null);

  const [showPorts, setShowPorts] = useState(true);
  const [showEdges, setShowEdges] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [dragMode, setDragMode] = useState(false);

  // M2 L2 Kinematics & L3 Verification state
  const [lastSolve, setLastSolve] = useState<MechanismSolveResult | null>(null);
  const [lastSweep, setLastSweep] = useState<SweepResult | null>(null);
  const [sweepFraction, setSweepFraction] = useState(0);
  const [sweepPlaying, setSweepPlaying] = useState(false);
  const [staticReport, setStaticReport] = useState<StaticVerificationReport | null>(null);
  const [sweptReport, setSweptReport] = useState<SweptVerificationReport | null>(null);
  const [corridorReport, setCorridorReport] = useState<CorridorReport | null>(null);

  // M3 L4-A Whole-Machine Multibody Dynamics & Timeline Scrubber state
  const [dynamicsResult, setDynamicsResult] = useState<L4ADynamicsResult | null>(null);
  const [dynamicsFrameIdx, setDynamicsFrameIdx] = useState(0);
  const [dynamicsPlaying, setDynamicsPlaying] = useState(false);

  // M4 L4-B Tight-Fit Contact Insertion & LAN Offload state
  const [computeCaps, setComputeCaps] = useState<ComputeCapabilities | null>(null);
  const [l4bInsertion, setL4bInsertion] = useState<L4BInsertionResult | null>(null);
  const [l4bMonteCarlo, setL4bMonteCarlo] = useState<L4BMonteCarloResult | null>(null);

  const dragInFlightRef = useRef(false);
  const scrubInFlightRef = useRef(false);
  const pendingScrubRef = useRef<{ jointId: string; value: number } | null>(null);
  const dynamicsFrameIdxRef = useRef(0);
  const sweepFractionRef = useRef(0);

  useEffect(() => {
    dynamicsFrameIdxRef.current = dynamicsFrameIdx;
  }, [dynamicsFrameIdx]);

  useEffect(() => {
    sweepFractionRef.current = sweepFraction;
  }, [sweepFraction]);

  const [stats, setStats] = useState<ViewportStats>({
    rendererLabel: "Initializing...",
    fps: 0,
    drawCalls: 0,
    triangles: 0,
    instancedGroups: 0,
  });

  const showNotice = useCallback((text: string, isError = false) => {
    setToast({ text, isError });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 4200);
    return () => window.clearTimeout(id);
  }, [toast]);

  const applySnapshotAndStreams = useCallback(async (next: EngineStateSnapshot, forceMeshes = false) => {
    setSnapshot(next);
    const vp = viewportRef.current;

    // Clear stale L2/L3/L4 UI reports & 3D overlays whenever the STM document revision changes!
    const nextDocRev = next.document.revision;
    if (lastDocRevRef.current !== -1 && nextDocRev !== lastDocRevRef.current) {
      setSweepPlaying(false);
      setDynamicsPlaying(false);
      setLastSolve(null);
      setLastSweep(null);
      setStaticReport(null);
      setSweptReport(null);
      setCorridorReport(null);
      setDynamicsResult(null);
      setL4bInsertion(null);
      setL4bMonteCarlo(null);
      vp?.setVerificationOverlays({});
      vp?.setReactionForceVectors(null);
    }
    lastDocRevRef.current = nextDocRev;

    if (!vp) return;

    const meshRev = next.shm.mesh_revision;
    const poseRev = next.shm.pose_revision;
    if (forceMeshes || meshRev !== lastMeshRevRef.current) {
      const bundle = await client.fetchMeshBundle(next.shm.mesh_tag);
      vp.syncScene(next.document, bundle);
      lastMeshRevRef.current = meshRev;
      lastPoseRevRef.current = poseRev;
    } else if (poseRev !== lastPoseRevRef.current) {
      const poses = await client.fetchPoseStream(next.shm.pose_tag);
      vp.applyPoseStream(poses);
      lastPoseRevRef.current = poseRev;
    }

    setSelectedInstanceId((prev) => {
      if (prev && next.document.instances[prev]) return prev;
      return Object.keys(next.document.instances)[0] ?? null;
    });
  }, []);

  const refreshPosesOnly = useCallback(async (poseTag?: string) => {
    const vp = viewportRef.current;
    if (!vp) return;
    const poses = await client.fetchPoseStream(poseTag);
    vp.applyPoseStream(poses);
    lastPoseRevRef.current = poses.revision;
  }, []);

  // Mount Three.js 120FPS Viewport & GPU ID-Buffer (+ Live L2 Interactive Drag!)
  useEffect(() => {
    const host = viewportHostRef.current;
    if (!host) return;
    const vp = new CadViewport(host, {
      onHover: (target) => setHoverTarget(target),
      onSelect: (target) => {
        setPickedTarget(target);
        if (target.instanceId) {
          setSelectedInstanceId(target.instanceId);
          if (target.kind === "port" && target.portUuid) {
            setSelectedPortUuid(target.portUuid);
            setActiveTab("ports");
          } else if (target.kind === "face" || target.kind === "edge") {
            setActiveTab("edit");
          }
        }
      },
      onDragMove: (instanceId, targetPos) => {
        if (dragInFlightRef.current) return;
        dragInFlightRef.current = true;
        client
          .dragKinematics(instanceId, targetPos)
          .then(async (res) => {
            setLastSolve(res.drag.solve);
            await refreshPosesOnly(res.shm.pose_tag);
          })
          .catch(() => {})
          .finally(() => {
            dragInFlightRef.current = false;
          });
      },
      onStats: (s) => setStats(s),
    });
    viewportRef.current = vp;
    return () => {
      vp.dispose();
      viewportRef.current = null;
    };
  }, [refreshPosesOnly]);

  const seekDynamicsFrame = useCallback(
    async (idx: number, resultOverride?: L4ADynamicsResult | null) => {
      const dyn = resultOverride ?? dynamicsResult;
      if (!dyn || dyn.frames.length === 0) return;
      const clamped = Math.max(0, Math.min(dyn.frames.length - 1, idx));
      setDynamicsFrameIdx(clamped);
      const res = await client.applyDynamicsFrame(clamped);
      await refreshPosesOnly(res.shm.pose_tag);
      viewportRef.current?.setReactionForceVectors(res.frame.bushing.reactions);
    },
    [dynamicsResult, refreshPosesOnly]
  );

  // Live L4-A Timeline playback loop (strictly serialized recursive timeout — zero overlapping RPCs!)
  useEffect(() => {
    if (!dynamicsPlaying || !dynamicsResult || dynamicsResult.frames.length < 2) return;
    let cancelled = false;
    let timerId = 0;
    let idx = dynamicsFrameIdxRef.current;

    const tick = async () => {
      if (cancelled) return;
      idx = (idx + 1) % dynamicsResult.frames.length;
      try {
        await seekDynamicsFrame(idx, dynamicsResult);
      } catch {
        if (!cancelled) setDynamicsPlaying(false);
        return;
      }
      if (!cancelled) {
        timerId = window.setTimeout(tick, 65);
      }
    };

    timerId = window.setTimeout(tick, 65);
    return () => {
      cancelled = true;
      window.clearTimeout(timerId);
    };
  }, [dynamicsPlaying, dynamicsResult, seekDynamicsFrame]);

  // Smooth 0% -> 100% Sweep playback loop (strictly serialized recursive timeout!)
  useEffect(() => {
    if (!sweepPlaying || !lastSweep || lastSweep.frames.length < 2) return;
    let cancelled = false;
    let timerId = 0;
    let idx = Math.round(sweepFractionRef.current * (lastSweep.frames.length - 1));
    let dir = 1;

    const tick = async () => {
      if (cancelled) return;
      idx += dir;
      if (idx >= lastSweep.frames.length - 1) {
        idx = lastSweep.frames.length - 1;
        dir = -1;
      } else if (idx <= 0) {
        idx = 0;
        dir = 1;
      }
      try {
        const res = await client.applySweepFrame(idx);
        if (cancelled) return;
        setSweepFraction(res.frame.fraction);
        await refreshPosesOnly(res.shm.pose_tag);
      } catch {
        if (!cancelled) setSweepPlaying(false);
        return;
      }
      if (!cancelled) {
        timerId = window.setTimeout(tick, 90);
      }
    };

    timerId = window.setTimeout(tick, 90);
    return () => {
      cancelled = true;
      window.clearTimeout(timerId);
    };
  }, [sweepPlaying, lastSweep, refreshPosesOnly]);

  // Kernel heartbeat & automatic crash-recovery synchronization
  useEffect(() => {
    let cancelled = false;
    let lastPid: number | null = null;

    const poll = async () => {
      if (client.isTauri) {
        const st = await client.getTauriKernelStatus();
        if (!cancelled && st) {
          setSidecarStatus(st);
          if (st.circuit_open && st.last_error) {
            setHealth(null);
            return;
          }
        }
      }
      try {
        const h = await client.health();
        if (cancelled) return;
        setHealth(h);
        if (lastPid === null || lastPid !== h.pid) {
          const restarted = lastPid !== null;
          lastPid = h.pid;
          const st = await client.getState();
          if (cancelled) return;
          await applySnapshotAndStreams(st, true);
          client.getComputeCapabilities().then((caps) => !cancelled && setComputeCaps(caps)).catch(() => {});
          if (restarted) {
            showNotice(`Kernel auto-recovered (PID ${h.pid}) — STM rev ${st.document.revision} restored!`);
          }
        }
      } catch {
        if (!cancelled) {
          setHealth(null);
        }
      }
    };

    poll();
    const timer = window.setInterval(poll, 1200);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [applySnapshotAndStreams, showNotice]);

  // Action wrapper
  const runAction = useCallback(
    async (fn: () => Promise<void>) => {
      setBusy(true);
      try {
        await fn();
      } catch (err) {
        showNotice(err instanceof Error ? err.message : String(err), true);
      } finally {
        setBusy(false);
      }
    },
    [showNotice]
  );

  // Global CAD Keyboard Shortcuts (Ctrl+Z Undo, Ctrl+Y Redo, F Flip latest mate, R Rotate 90°)
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        runAction(async () => {
          const st = await client.undo();
          await applySnapshotAndStreams(st);
          showNotice(`STM Undo → rev ${st.document.revision}`);
        });
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
        ev.preventDefault();
        runAction(async () => {
          const st = await client.redo();
          await applySnapshotAndStreams(st);
          showNotice(`STM Redo → rev ${st.document.revision}`);
        });
      } else if ((ev.key.toLowerCase() === "f" || ev.key.toLowerCase() === "r") && snapshot) {
        const mates = Object.values(snapshot.document.mates);
        const targetMate =
          (selectedInstanceId
            ? mates.find(
                (m) =>
                  m.child_instance_id === selectedInstanceId ||
                  m.parent_instance_id === selectedInstanceId
              )
            : undefined) ?? mates[mates.length - 1];
        if (targetMate) {
          const isFlip = ev.key.toLowerCase() === "f";
          runAction(async () => {
            const st = await client.adjustMate(
              targetMate.mate_id,
              isFlip ? { flip_toggle: true } : { delta_rotation_deg: 90 }
            );
            await applySnapshotAndStreams(st);
            showNotice(
              isFlip
                ? `Flipped mate ${targetMate.child_instance_id}`
                : `Rotated mate ${targetMate.child_instance_id} +90°`
            );
          });
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [applySnapshotAndStreams, runAction, selectedInstanceId, showNotice, snapshot]);

  return (
    <div className="workbench-root">
      <TopToolbar
        health={health}
        sidecarStatus={sidecarStatus}
        history={snapshot?.history ?? null}
        busy={busy}
        dragMode={dragMode}
        onLoadDemo={() =>
          runAction(async () => {
            setSweepPlaying(false);
            setDynamicsPlaying(false);
            setDynamicsResult(null);
            setLastSolve(null);
            setLastSweep(null);
            setStaticReport(null);
            setSweptReport(null);
            setCorridorReport(null);
            viewportRef.current?.setVerificationOverlays({});
            viewportRef.current?.setReactionForceVectors(null);
            const st = await client.loadDemo();
            await applySnapshotAndStreams(st, true);
            viewportRef.current?.setCameraPreset("fit");
            showNotice("Loaded M1 4-part real OCCT 7.9 Demo Subassembly");
          })
        }
        onLoadM2GantryDemo={() =>
          runAction(async () => {
            setSweepPlaying(false);
            setDynamicsPlaying(false);
            setDynamicsResult(null);
            setStaticReport(null);
            setSweptReport(null);
            setCorridorReport(null);
            viewportRef.current?.setVerificationOverlays({});
            viewportRef.current?.setReactionForceVectors(null);
            const st = await client.loadM2GantryDemo(false);
            await applySnapshotAndStreams(st, true);
            viewportRef.current?.setCameraPreset("fit");
            const solved = await client.solveKinematics({ "jnt-rail-L1": 0 });
            setLastSolve(solved.solve);
            setSweepFraction(0);
            await refreshPosesOnly(solved.shm.pose_tag);
            setActiveTab("l2");
            showNotice(
              `Loaded M2 Dual-Rail Gantry: ${solved.solve.reduction.virtual_redundant_count} virtual constraints reduced → ${solved.solve.reduction.actual_dof} DOF!`
            );
          })
        }
        onToggleDragMode={() => {
          const next = !dragMode;
          setDragMode(next);
          viewportRef.current?.setDragMode(next);
          showNotice(next ? "Drag Mode ON: drag moving parts directly in 3D viewport!" : "Drag Mode OFF (Orbit mode)");
        }}
        onImportStep={() => {
          const path = window.prompt("Enter local STEP (.step/.stp) file path:");
          if (!path) return;
          runAction(async () => {
            const res = await client.importStep(path.trim());
            await applySnapshotAndStreams(res.snapshot, true);
            viewportRef.current?.setCameraPreset("fit");
            showNotice(`Imported external STEP (${res.instance_id})`);
          });
        }}
        onHotReload={() =>
          runAction(async () => {
            const res = await client.hotReload(undefined, true);
            await applySnapshotAndStreams(res.snapshot, true);
            showNotice(`Hot-Reload complete (${res.reloaded.length} external STEP part(s) replayed)`);
          })
        }
        onUndo={() =>
          runAction(async () => {
            const st = await client.undo();
            await applySnapshotAndStreams(st);
            showNotice(`STM Undo → rev ${st.document.revision}`);
          })
        }
        onRedo={() =>
          runAction(async () => {
            const st = await client.redo();
            await applySnapshotAndStreams(st);
            showNotice(`STM Redo → rev ${st.document.revision}`);
          })
        }
        onExportStep={() =>
          runAction(async () => {
            const res = await client.exportStepAp242();
            showNotice(
              `Exported STEP AP242 (${res.exported_count} bodies, ${(res.file_size_bytes / 1024).toFixed(1)} KB) → ${res.output_path}`
            );
          })
        }
        onExportUsd={() =>
          runAction(async () => {
            const res = await client.exportOpenUsd();
            showNotice(
              `Exported OpenUSD (${res.exported_instances} prims, ${res.total_triangles} tris) → ${res.output_path}`
            );
          })
        }
        onExportReport={() =>
          runAction(async () => {
            const res = await client.exportVerificationReport();
            showNotice(
              `Exported L0–L4 Verification Bill (${res.overall_passed ? "PASS" : "CHECK"}) → ${res.output_path}`
            );
          })
        }
        onSimulateCrash={() =>
          runAction(async () => {
            await client.simulateCrash();
            showNotice("Simulated kernel crash — sidecar watchdog will restore STM snapshot...");
          })
        }
        onRestartKernel={() =>
          runAction(async () => {
            const st = await client.restartTauriKernel();
            if (st) setSidecarStatus(st);
            showNotice("Restarting local microkernel sidecar...");
          })
        }
      />

      <main className="workbench-body">
        <AssemblyTree
          doc={snapshot?.document ?? null}
          selectedInstanceId={selectedInstanceId}
          selectedPortUuid={selectedPortUuid}
          onSelectInstance={(id) => {
            setSelectedInstanceId(id);
            const inst = snapshot?.document.instances[id];
            const firstPort = inst ? snapshot?.document.definitions[inst.definition_id]?.ports[0] : null;
            setSelectedPortUuid(firstPort?.port_uuid ?? null);
          }}
          onSelectPort={(instId, portUuid) => {
            setSelectedInstanceId(instId);
            setSelectedPortUuid(portUuid);
          }}
          onFlipMate={(mateId) =>
            runAction(async () => {
              const st = await client.adjustMate(mateId, { flip_toggle: true });
              await applySnapshotAndStreams(st);
            })
          }
          onRotateMate={(mateId) =>
            runAction(async () => {
              const st = await client.adjustMate(mateId, { delta_rotation_deg: 90 });
              await applySnapshotAndStreams(st);
            })
          }
        />

        <section className="viewport-stage">
          <div ref={viewportHostRef} className="viewport-canvas-host" />
          <ViewportHud
            doc={snapshot?.document ?? null}
            hoverTarget={hoverTarget}
            stats={stats}
            shm={snapshot?.shm ?? null}
            showPorts={showPorts}
            showEdges={showEdges}
            wireframe={wireframe}
            onTogglePorts={() => {
              const next = !showPorts;
              setShowPorts(next);
              viewportRef.current?.setDisplayOptions({ showPorts: next });
            }}
            onToggleEdges={() => {
              const next = !showEdges;
              setShowEdges(next);
              viewportRef.current?.setDisplayOptions({ showEdges: next });
            }}
            onToggleWireframe={() => {
              const next = !wireframe;
              setWireframe(next);
              viewportRef.current?.setDisplayOptions({ wireframe: next });
            }}
            onCameraPreset={(preset) => viewportRef.current?.setCameraPreset(preset)}
          />
          {toast && (
            <div className={`toast-banner ${toast.isError ? "error" : ""}`}>{toast.text}</div>
          )}
        </section>

        <InspectorPanel
          snapshot={snapshot}
          activeTab={activeTab}
          onChangeTab={setActiveTab}
          selectedInstanceId={selectedInstanceId}
          selectedPortUuid={selectedPortUuid}
          pickedTarget={pickedTarget}
          busy={busy}
          lastSolve={lastSolve}
          sweepPlaying={sweepPlaying}
          sweepFraction={sweepFraction}
          staticReport={staticReport}
          sweptReport={sweptReport}
          corridorReport={corridorReport}
          dynamicsResult={dynamicsResult}
          dynamicsFrameIdx={dynamicsFrameIdx}
          computeCaps={computeCaps}
          l4bInsertion={l4bInsertion}
          l4bMonteCarlo={l4bMonteCarlo}
          onSnapMate={(params) =>
            runAction(async () => {
              const res = await client.snapMate(params);
              await applySnapshotAndStreams(res.snapshot);
              showNotice("Magnetic Snap Mate aligned! Switch to 5 Ops tab to project counter-part holes.");
            })
          }
          onProjectHolesAndFasteners={(params) =>
            runAction(async () => {
              const res = await client.projectHolesAndFasteners(params);
              await applySnapshotAndStreams(res.snapshot);
              showNotice(
                `Projected holes & hardware-instanced ${res.fastener_instance_ids.length} ISO fastener(s) (Zero TNP)!`
              );
            })
          }
          onAddModifier={(defId, mod, instId) =>
            runAction(async () => {
              const res = await client.addModifier(defId, mod, instId);
              await applySnapshotAndStreams(res.snapshot);
              showNotice(`Applied ${String(mod.op_type)} (Zero-TNP Port inheritance verified)`);
            })
          }
          onCreateStockBridge={(params) =>
            runAction(async () => {
              const res = await client.createStockBridge(params);
              await applySnapshotAndStreams(res.snapshot);
              setSelectedInstanceId(res.instance_id);
              showNotice(`Generated parametric StockBridgeOp (${res.instance_id})`);
            })
          }
          onToggleModifier={(defId, opId, enabled) =>
            runAction(async () => {
              const st = await client.toggleModifier(defId, opId, enabled);
              await applySnapshotAndStreams(st);
            })
          }
          onRemoveModifier={(defId, opId) =>
            runAction(async () => {
              const st = await client.removeModifier(defId, opId);
              await applySnapshotAndStreams(st);
            })
          }
          onCreatePortFromFace={(defId, faceId, itype) =>
            runAction(async () => {
              const res = await client.createPortFromFace(defId, faceId, itype);
              await applySnapshotAndStreams(res.snapshot, true);
              setSelectedPortUuid(res.port_uuid);
              showNotice(`Promoted B-Rep Face #${faceId} to Port ${res.port_uuid}`);
            })
          }
          onUpdateStiffness={(defId, portUuid, kDiag) =>
            runAction(async () => {
              const st = await client.updatePortStiffness(defId, portUuid, kDiag);
              await applySnapshotAndStreams(st);
              showNotice(`Updated K_6x6 stiffness matrix on ${portUuid}`);
            })
          }
          onSolveKinematics={(driveTargets) =>
            runAction(async () => {
              const res = await client.solveKinematics(driveTargets);
              setLastSolve(res.solve);
              await refreshPosesOnly(res.shm.pose_tag);
              showNotice(
                `L2 Solved (${res.solve.status}): ${res.solve.reduction.actual_dof} DOF, ${res.solve.reduction.virtual_redundant_count} virtual constraints eliminated`
              );
            })
          }
          onSweepKinematics={(driveJointId) =>
            runAction(async () => {
              const res = await client.sweepKinematics(driveJointId, 25);
              setLastSweep(res.sweep);
              showNotice(`Swept ${res.sweep.steps} frames (0% → 100%) — click Play to animate!`);
            })
          }
          onScrubDrive={(jointId, value, fraction) => {
            setSweepPlaying(false);
            setSweepFraction(fraction);
            pendingScrubRef.current = { jointId, value };
            if (scrubInFlightRef.current) return;
            const drain = async () => {
              scrubInFlightRef.current = true;
              try {
                while (pendingScrubRef.current) {
                  const next = pendingScrubRef.current;
                  pendingScrubRef.current = null;
                  const res = await client.solveKinematics({ [next.jointId]: next.value });
                  setLastSolve(res.solve);
                  await refreshPosesOnly(res.shm.pose_tag);
                }
              } catch {
                pendingScrubRef.current = null;
              } finally {
                scrubInFlightRef.current = false;
              }
            };
            void drain();
          }}
          onToggleSweepPlay={() => {
            if (sweepPlaying) {
              setSweepPlaying(false);
              return;
            }
            if (!lastSweep) {
              runAction(async () => {
                const res = await client.sweepKinematics(undefined, 25);
                setLastSweep(res.sweep);
                setSweepPlaying(true);
              });
            } else {
              setSweepPlaying(true);
            }
          }}
          onToggleObstacle={() =>
            runAction(async () => {
              const cur = snapshot?.document.instances["inst-obstacle"]?.visible ?? false;
              const st = await client.toggleInstanceVisibility("inst-obstacle", !cur);
              await applySnapshotAndStreams(st, true);
              showNotice(!cur ? "Obstacle Bracket ENABLED — run L3 Swept Envelope to catch collision!" : "Obstacle Bracket hidden");
            })
          }
          onVerifyL3Static={() =>
            runAction(async () => {
              setSweptReport(null);
              const res = await client.verifyL3Static();
              setStaticReport(res.static_report);
              const pts = res.static_report.pairs
                .filter((p) => p.is_failure && p.witness_point_a_mm)
                .map((p) => p.witness_point_a_mm!);
              viewportRef.current?.setVerificationOverlays({ collisionPoints: pts });
              showNotice(
                res.static_report.passed
                  ? `L3 Static PASS (${res.static_report.whitelisted_count} whitelisted thread/fit pairs)`
                  : `L3 Static FAIL: ${res.static_report.interference_count} interference(s) detected!`
              );
            })
          }
          onVerifyL3Swept={() =>
            runAction(async () => {
              setStaticReport(null);
              const res = await client.verifyL3Swept(undefined, 17);
              setLastSweep(res.sweep);
              setSweptReport(res.swept_report);
              const pts = res.swept_report.pairs
                .filter((p) => p.is_failure && p.witness_point_a_mm)
                .map((p) => p.witness_point_a_mm!);
              viewportRef.current?.setVerificationOverlays({ collisionPoints: pts });
              showNotice(
                res.swept_report.passed
                  ? `L3 0–100% Swept Envelope PASS (${res.swept_report.whitelisted_count} whitelisted)`
                  : `L3 Swept FAIL: ${res.swept_report.interference_count} mid-travel collision(s)! Click row to inspect.`
              );
            })
          }
          onVerifyL3Corridor={(instanceId, axis, distMm) =>
            runAction(async () => {
              const res = await client.verifyL3Corridor(instanceId, axis, distMm);
              setCorridorReport(res.corridor_report);
              const inst = snapshot?.document.instances[instanceId];
              const origin: [number, number, number] = inst
                ? [
                    inst.transform.translation_mm[0],
                    inst.transform.translation_mm[1],
                    inst.transform.translation_mm[2] + 35,
                  ]
                : [0, 0, 35];
              const hitPts = res.corridor_report.obstructions
                .filter((o) => o.witness_point_mm)
                .map((o) => o.witness_point_mm!);
              viewportRef.current?.setVerificationOverlays({
                collisionPoints: hitPts,
                corridor: {
                  origin,
                  axis,
                  distance: distMm,
                  insertable: res.corridor_report.insertable,
                },
              });
              showNotice(
                res.corridor_report.insertable
                  ? `Corridor CLEAR for ${instanceId} (${distMm}mm)`
                  : `Corridor BLOCKED by ${res.corridor_report.obstructions[0]?.blocking_instance_id}`
              );
            })
          }
          onJumpToCollisionFrame={(stepIndex) =>
            runAction(async () => {
              setSweepPlaying(false);
              setDynamicsPlaying(false);
              const res = await client.applySweepFrame(stepIndex);
              setSweepFraction(res.frame.fraction);
              await refreshPosesOnly(res.shm.pose_tag);
              showNotice(`Jumped to collision frame #${stepIndex} (${Math.round(res.frame.fraction * 100)}% stroke)`);
            })
          }
          onRunL4ADynamics={(cfg) =>
            runAction(async () => {
              setSweepPlaying(false);
              setDynamicsPlaying(false);
              const res = await client.runL4ASimulation(cfg);
              setDynamicsResult(res.dynamics);
              setDynamicsFrameIdx(0);
              await refreshPosesOnly(res.shm.pose_tag);
              if (res.dynamics.frames[0]) {
                viewportRef.current?.setReactionForceVectors(res.dynamics.frames[0].bushing.reactions);
              }
              const env = res.dynamics.motor_envelope;
              showNotice(
                `L4-A Done (${env.status.toUpperCase()}): RMS ${env.rms_torque_nm.toFixed(3)} N·m (${env.rms_utilization_pct.toFixed(0)}%), Max Support ${res.dynamics.max_support_reaction_n.toFixed(1)} N, Δtip ${res.dynamics.max_tip_deflection_um.toFixed(2)} µm`
              );
            })
          }
          onRunL4BInsertion={(params) =>
            runAction(async () => {
              const res = await client.runL4BInsertion(params);
              setL4bInsertion(res.insertion);
              showNotice(
                `L4-B [${res.insertion.executed_on}]: ${res.insertion.outcome.toUpperCase()} · F_max=${res.insertion.peak_insertion_force_n.toFixed(1)} N (${res.insertion.elapsed_ms.toFixed(1)} ms)`
              );
            })
          }
          onRunL4BMonteCarlo={(params) =>
            runAction(async () => {
              const res = await client.runL4BMonteCarlo(params);
              setL4bMonteCarlo(res.monte_carlo);
              showNotice(
                `L4-B Monte Carlo [${res.monte_carlo.executed_on}]: ${res.monte_carlo.num_trials} trials → Yield ${res.monte_carlo.yield_pct.toFixed(1)}% (${res.monte_carlo.elapsed_ms.toFixed(1)} ms)`
              );
            })
          }
          onConfigureRemoteOffload={(url, enabled, authToken) =>
            runAction(async () => {
              const caps = await client.configureRemoteOffload(url, enabled, authToken);
              setComputeCaps(caps);
              showNotice(
                caps.remote_offload_enabled
                  ? `LAN Compute Offload ON → ${caps.remote_compute_url}`
                  : "LAN Compute Offload OFF (using Local GPU/CPU)"
              );
            })
          }
        />
      </main>

      {dynamicsResult && (
        <TimelineScrubber
          dynamics={dynamicsResult}
          frameIndex={dynamicsFrameIdx}
          playing={dynamicsPlaying}
          onSeek={(idx) => {
            setDynamicsPlaying(false);
            seekDynamicsFrame(idx).catch(() => {});
          }}
          onTogglePlay={() => setDynamicsPlaying((p) => !p)}
        />
      )}

      <footer className="status-bar">
        <span>
          Keys: [F] Flip Mate · [R] Rotate +90° · [Ctrl+Z] STM Undo · [Ctrl+Y] STM Redo · LMB Pick / Orbit · RMB Pan
        </span>
        <span>
          Local-First Offline · OCCT 7.9 (LGPL-2.1) · SHM Tag: {snapshot?.shm.mesh_tag ?? "-"}
        </span>
      </footer>
    </div>
  );
};
