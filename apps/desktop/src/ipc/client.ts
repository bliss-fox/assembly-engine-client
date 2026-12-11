/**
 * Dual-transport IPC Client:
 * - Inside Tauri v2: reads Windows Shared Memory (`ASMK`) via Rust zero-copy binary IPC commands
 *   and sends control RPC transactions to the local Sidecar process.
 * - In standalone WebView/Browser dev mode: fetches exact same `ASMK` binary buffers via HTTP.
 */

import {
  decodeMeshBundle,
  decodePoseStream,
  type DecodedMeshBundle,
  type DecodedPoseStream,
} from "./binaryProtocol";
import type {
  ComputeCapabilities,
  CorridorReport,
  DynamicsFrameSummary,
  EngineStateSnapshot,
  L4ADynamicsResult,
  L4BInsertionResult,
  L4BMonteCarloResult,
  MechanismSolveResult,
  MotorCurveSpec,
  ShmMetadata,
  StaticVerificationReport,
  SweepFrameSummary,
  SweepResult,
  SweptVerificationReport,
  Transform3D,
} from "../types/engine";

interface TauriInternals {
  invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
}

declare global {
  interface Window {
    __TAURI_INTERNALS__?: TauriInternals;
  }
}

export interface KernelHealth {
  ok: boolean;
  pid: number;
  uptime_s: number;
  backend: string;
  debug_crash_enabled?: boolean;
  revision: number;
  transport: "tauri-shm" | "local-http-binary";
}

export interface TauriKernelStatus {
  running: boolean;
  pid: number | null;
  restart_count: number;
  rpc_url: string;
  auth_token: string;
  mesh_tag: string;
  pose_tag: string;
  circuit_open: boolean;
  last_error: string | null;
}

export class EngineClient {
  private baseUrl: string;
  private authToken: string | null;
  private authPromise: Promise<void> | null = null;
  private authLoaded = false;

  constructor(baseUrl = "http://127.0.0.1:18420") {
    this.baseUrl = baseUrl;
    const envToken = (import.meta as unknown as { env?: Record<string, string | undefined> }).env
      ?.VITE_ASM_ENGINE_TOKEN;
    this.authToken = envToken && envToken.trim().length > 0 ? envToken.trim() : null;
  }

  get isTauri(): boolean {
    return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__?.invoke);
  }

  private ensureAuth(): Promise<void> {
    if (this.authLoaded || !this.isTauri || !window.__TAURI_INTERNALS__) {
      this.authLoaded = true;
      return Promise.resolve();
    }
    if (!this.authPromise) {
      this.authPromise = window.__TAURI_INTERNALS__
        .invoke<TauriKernelStatus>("kernel_status")
        .then((status) => {
          if (status?.rpc_url) {
            this.baseUrl = status.rpc_url;
          }
          if (status?.auth_token) {
            this.authToken = status.auth_token;
          }
          this.authLoaded = true;
        })
        .catch(() => {
          // Allow future calls to retry rather than permanently locking out auth
          this.authPromise = null;
        });
    }
    return this.authPromise;
  }

  async getTauriKernelStatus(): Promise<TauriKernelStatus | null> {
    if (!this.isTauri || !window.__TAURI_INTERNALS__) return null;
    try {
      const st = await window.__TAURI_INTERNALS__.invoke<TauriKernelStatus>("kernel_status");
      if (st?.rpc_url) this.baseUrl = st.rpc_url;
      if (st?.auth_token) {
        this.authToken = st.auth_token;
        this.authLoaded = true;
      }
      return st;
    } catch {
      return null;
    }
  }

  async restartTauriKernel(): Promise<TauriKernelStatus | null> {
    if (!this.isTauri || !window.__TAURI_INTERNALS__) return null;
    return window.__TAURI_INTERNALS__.invoke<TauriKernelStatus>("restart_kernel");
  }

  private buildHeaders(extra: Record<string, string> = {}): Record<string, string> {
    const headers: Record<string, string> = { ...extra };
    if (this.authToken) {
      headers["X-Asmk-Token"] = this.authToken;
    }
    return headers;
  }

  async health(): Promise<KernelHealth> {
    await this.ensureAuth();
    const res = await fetch(`${this.baseUrl}/health`, {
      cache: "no-store",
      headers: this.buildHeaders(),
    });
    if (!res.ok) {
      throw new Error(`Kernel health check failed (${res.status})`);
    }
    const data = await res.json();
    return {
      ...data,
      transport: this.isTauri ? "tauri-shm" : "local-http-binary",
    };
  }

  async rpc<T = unknown>(method: string, params: Record<string, unknown> = {}): Promise<T> {
    await this.ensureAuth();
    const res = await fetch(`${this.baseUrl}/rpc`, {
      method: "POST",
      headers: this.buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ method, params }),
    });
    const payload = await res.json();
    if (!res.ok || !payload.ok) {
      throw new Error(payload.error || `RPC ${method} failed (${res.status})`);
    }
    return payload.result as T;
  }

  async fetchMeshBundle(meshTag?: string): Promise<DecodedMeshBundle> {
    await this.ensureAuth();
    if (this.isTauri && window.__TAURI_INTERNALS__) {
      const raw = await window.__TAURI_INTERNALS__.invoke<ArrayBuffer>("read_shm_meshes", {
        tag: meshTag ?? null,
      });
      return decodeMeshBundle(raw);
    }
    const res = await fetch(`${this.baseUrl}/stream/meshes`, {
      cache: "no-store",
      headers: this.buildHeaders(),
    });
    if (!res.ok) throw new Error(`Mesh stream failed (${res.status})`);
    return decodeMeshBundle(await res.arrayBuffer());
  }

  async fetchPoseStream(poseTag?: string): Promise<DecodedPoseStream> {
    await this.ensureAuth();
    if (this.isTauri && window.__TAURI_INTERNALS__) {
      const raw = await window.__TAURI_INTERNALS__.invoke<ArrayBuffer>("read_shm_poses", {
        tag: poseTag ?? null,
      });
      return decodePoseStream(raw);
    }
    const res = await fetch(`${this.baseUrl}/stream/poses`, {
      cache: "no-store",
      headers: this.buildHeaders(),
    });
    if (!res.ok) throw new Error(`Pose stream failed (${res.status})`);
    return decodePoseStream(await res.arrayBuffer());
  }

  // Typed high-level M1 operations
  getState(): Promise<EngineStateSnapshot> {
    return this.rpc<EngineStateSnapshot>("get_state");
  }

  loadDemo(): Promise<EngineStateSnapshot> {
    return this.rpc<EngineStateSnapshot>("load_demo");
  }

  loadM2GantryDemo(includeObstacle = false): Promise<EngineStateSnapshot> {
    return this.rpc<EngineStateSnapshot>("load_m2_gantry_demo", { include_obstacle: includeObstacle });
  }

  toggleInstanceVisibility(instanceId: string, visible: boolean): Promise<EngineStateSnapshot> {
    return this.rpc<EngineStateSnapshot>("toggle_instance_visibility", {
      instance_id: instanceId,
      visible,
    });
  }

  solveKinematics(driveTargets?: Record<string, number>, commitStm = false): Promise<{
    solve: MechanismSolveResult;
    shm: ShmMetadata;
    snapshot: EngineStateSnapshot | null;
  }> {
    return this.rpc("solve_kinematics", {
      drive_targets: driveTargets ?? null,
      commit_stm: commitStm,
    });
  }

  dragKinematics(instanceId: string, targetTranslationMm: [number, number, number]): Promise<{
    drag: {
      instance_id: string;
      achieved_position_mm: [number, number, number];
      target_position_mm: [number, number, number];
      solve: MechanismSolveResult;
    };
    shm: ShmMetadata;
  }> {
    return this.rpc("drag_kinematics", {
      instance_id: instanceId,
      target_translation_mm: targetTranslationMm,
    });
  }

  sweepKinematics(driveJointId?: string, steps = 21): Promise<{ sweep: SweepResult }> {
    return this.rpc("sweep_kinematics", {
      drive_joint_id: driveJointId ?? null,
      steps,
    });
  }

  applySweepFrame(stepIndex: number): Promise<{ frame: SweepFrameSummary; shm: ShmMetadata }> {
    return this.rpc("apply_sweep_frame", { step_index: stepIndex });
  }

  verifyL3Static(clearanceEpsMm = 0.25): Promise<{ static_report: StaticVerificationReport }> {
    return this.rpc("verify_l3_static", { clearance_eps_mm: clearanceEpsMm });
  }

  verifyL3Swept(driveJointId?: string, steps = 21): Promise<{
    sweep: SweepResult;
    swept_report: SweptVerificationReport;
  }> {
    return this.rpc("verify_l3_swept", {
      drive_joint_id: driveJointId ?? null,
      steps,
    });
  }

  verifyL3Corridor(
    instanceId: string,
    axisWorld: [number, number, number],
    retreatDistanceMm = 80
  ): Promise<{ corridor_report: CorridorReport }> {
    return this.rpc("verify_l3_corridor", {
      instance_id: instanceId,
      axis_world: axisWorld,
      retreat_distance_mm: retreatDistanceMm,
    });
  }

  listMotorPresets(): Promise<{ motor_presets: MotorCurveSpec[] }> {
    return this.rpc("list_motor_presets");
  }

  runL4ASimulation(config?: Record<string, unknown>): Promise<{
    dynamics: L4ADynamicsResult;
    motor_presets: MotorCurveSpec[];
    shm: ShmMetadata;
  }> {
    return this.rpc("run_l4a_simulation", { config: config ?? {} });
  }

  applyDynamicsFrame(frameIndex: number): Promise<{
    frame: DynamicsFrameSummary;
    shm: ShmMetadata;
  }> {
    return this.rpc("apply_dynamics_frame", { frame_index: frameIndex });
  }

  getComputeCapabilities(): Promise<ComputeCapabilities> {
    return this.rpc("get_compute_capabilities");
  }

  configureRemoteOffload(
    remoteUrl: string | null,
    enabled: boolean,
    authToken?: string | null
  ): Promise<ComputeCapabilities> {
    return this.rpc("configure_remote_offload", {
      remote_url: remoteUrl,
      enabled,
      auth_token: authToken ?? null,
    });
  }

  runL4BInsertion(params: {
    config: Record<string, unknown>;
    definition_id?: string | null;
    port_uuid?: string | null;
    inject_l4a_deflection?: boolean;
  }): Promise<{ insertion: L4BInsertionResult }> {
    return this.rpc("run_l4b_insertion", params);
  }

  runL4BMonteCarlo(params: {
    config: Record<string, unknown>;
    num_trials: number;
    sigma_offset_mm?: number;
    sigma_tilt_mrad?: number;
    inject_l4a_deflection?: boolean;
  }): Promise<{ monte_carlo: L4BMonteCarloResult }> {
    return this.rpc("run_l4b_monte_carlo", params);
  }

  exportOpenUsd(outputPath?: string): Promise<{
    output_path: string;
    format: string;
    exported_instances: number;
    total_triangles: number;
    file_size_bytes: number;
  }> {
    return this.rpc("export_openusd", { output_path: outputPath ?? null });
  }

  exportVerificationReport(outputPath?: string): Promise<{
    output_path: string;
    format: string;
    overall_passed: boolean;
    file_size_bytes: number;
  }> {
    return this.rpc("export_verification_report", { output_path: outputPath ?? null });
  }

  importStep(stepPath: string, name?: string): Promise<{ definition_id: string; instance_id: string; snapshot: EngineStateSnapshot }> {
    return this.rpc("import_step", { step_path: stepPath, name });
  }

  hotReload(definitionId?: string, force = false): Promise<{ reloaded: Array<Record<string, unknown>>; snapshot: EngineStateSnapshot }> {
    return this.rpc("hot_reload", { definition_id: definitionId ?? null, force });
  }

  moveInstance(instanceId: string, transform: Transform3D): Promise<EngineStateSnapshot> {
    return this.rpc("move_instance", { instance_id: instanceId, transform });
  }

  snapMate(params: {
    parent_instance_id: string;
    parent_port_uuid: string;
    child_instance_id: string;
    child_port_uuid: string;
    flipped?: boolean;
    step_rotation_deg?: number;
    axial_offset_mm?: number;
  }): Promise<{ mate_id: string; snapshot: EngineStateSnapshot }> {
    return this.rpc("snap_mate", params);
  }

  adjustMate(
    mateId: string,
    opts: { flip_toggle?: boolean; delta_rotation_deg?: number; axial_offset_mm?: number }
  ): Promise<EngineStateSnapshot> {
    return this.rpc("adjust_mate", { mate_id: mateId, ...opts });
  }

  projectHolesAndFasteners(params: {
    source_instance_id: string;
    source_port_uuid: string;
    target_instance_id: string;
    target_port_uuid?: string;
    hole_kind: string;
    depth_mm?: number | null;
    auto_fasteners: boolean;
    include_washers: boolean;
    flange_thickness_mm?: number;
  }): Promise<{ op_id: string; fastener_instance_ids: string[]; snapshot: EngineStateSnapshot }> {
    return this.rpc("project_holes_and_fasteners", params);
  }

  addModifier(definitionId: string, modifier: Record<string, unknown>, targetInstanceId?: string): Promise<{ op_id: string; snapshot: EngineStateSnapshot }> {
    return this.rpc("add_modifier", {
      definition_id: definitionId,
      modifier,
      target_instance_id: targetInstanceId ?? null,
    });
  }

  createStockBridge(params: Record<string, unknown>): Promise<{ definition_id: string; instance_id: string; snapshot: EngineStateSnapshot }> {
    return this.rpc("create_stock_bridge", params);
  }

  toggleModifier(definitionId: string, opId: string, enabled: boolean): Promise<EngineStateSnapshot> {
    return this.rpc("toggle_modifier", { definition_id: definitionId, op_id: opId, enabled });
  }

  removeModifier(definitionId: string, opId: string): Promise<EngineStateSnapshot> {
    return this.rpc("remove_modifier", { definition_id: definitionId, op_id: opId });
  }

  createPortFromFace(definitionId: string, faceId: number, interfaceType: string, name?: string): Promise<{ port_uuid: string; snapshot: EngineStateSnapshot }> {
    return this.rpc("create_port_from_face", {
      definition_id: definitionId,
      face_id: faceId,
      interface_type: interfaceType,
      name,
    });
  }

  updatePortStiffness(definitionId: string, portUuid: string, kDiag: number[]): Promise<EngineStateSnapshot> {
    return this.rpc("update_port_stiffness", {
      definition_id: definitionId,
      port_uuid: portUuid,
      k_diag: kDiag,
    });
  }

  undo(): Promise<EngineStateSnapshot> {
    return this.rpc("undo");
  }

  redo(): Promise<EngineStateSnapshot> {
    return this.rpc("redo");
  }

  exportStepAp242(outputPath?: string, instanceId?: string): Promise<{ output_path: string; schema: string; exported_count: number; file_size_bytes: number }> {
    return this.rpc("export_step_ap242", {
      output_path: outputPath ?? null,
      instance_id: instanceId ?? null,
    });
  }

  simulateCrash(): Promise<{ scheduled: boolean; pid: number }> {
    return this.rpc("simulate_crash");
  }
}
