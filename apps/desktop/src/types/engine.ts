export interface Transform3D {
  translation_mm: [number, number, number];
  quaternion_xyzw: [number, number, number, number];
}

export interface StiffnessMatrix6x6 {
  k_6x6: number[][];
  c_6x6: number[][];
  k_diag: [number, number, number, number, number, number];
  c_diag: [number, number, number, number, number, number];
  units: { trans: string; rot: string };
}

export interface GeometricFingerprint {
  surface_kind: string;
  normal_or_axis: [number, number, number];
  centroid_mm: [number, number, number];
  radius_mm: number | null;
  area_mm2: number | null;
  plane_offset_mm: number | null;
  is_internal: boolean | null;
}

export interface PortDatum {
  port_uuid: string;
  id: string;
  name: string;
  interface_type: string;
  kind: string;
  role: string;
  allowed_mates: string[];
  origin_mm: [number, number, number];
  x_axis: [number, number, number];
  z_axis: [number, number, number];
  size: Record<string, unknown>;
  pattern: Record<string, unknown> | null;
  stiffness: StiffnessMatrix6x6 | null;
  anchor_face_id: number | null;
  anchor_edge_ids: number[];
  fingerprint: GeometricFingerprint | null;
  semantic_source: string;
  confidence: number;
  health: "valid" | "evolved" | "broken";
  health_note: string;
}

export interface ModifierOp {
  op_type: "HolePatternOp" | "CutoutSlotOp" | "ChamferFilletOp" | "FaceOffsetOp" | "StockBridgeOp";
  op_id: string;
  label: string;
  enabled: boolean;
  status: "pending" | "applied" | "skipped" | "warning" | "failed";
  diagnostic: string;
  [key: string]: unknown;
}

export interface GeometryFidelityCache {
  shape_revision: number;
  exact_brep_ready: boolean;
  visual_mesh_ready: boolean;
  collision_bvh_ready: boolean;
  local_port_sdf_rois: string[];
  vertex_count: number;
  triangle_count: number;
  edge_segment_count: number;
  face_count: number;
  edge_count: number;
  volume_mm3: number;
  center_of_mass_mm: [number, number, number];
  bbox_min_mm: [number, number, number];
  bbox_max_mm: [number, number, number];
}

export interface FaceMetadata {
  face_id: number;
  surface_kind: string;
  area_mm2: number;
  centroid_mm: [number, number, number];
  normal_or_axis: [number, number, number];
  radius_mm: number | null;
  diameter_mm: number | null;
  is_internal: boolean | null;
  plane_offset_mm: number | null;
  thread_guess: {
    thread_size: string;
    diameter_mm: number;
    pitch_mm: number;
    hole_role: string;
  } | null;
}

export interface EdgeMetadata {
  edge_id: number;
  curve_kind: string;
  length_mm: number;
  start_mm?: [number, number, number];
  end_mm?: [number, number, number];
  midpoint_mm?: [number, number, number];
  radius_mm?: number | null;
  diameter_mm?: number | null;
  center_mm?: [number, number, number] | null;
}

export interface InheritanceLogEntry {
  port_uuid: string;
  previous_face_id: number | null;
  new_face_id: number | null;
  strategy: string;
  status: string;
  message: string;
  modifier_op_id?: string;
}

export interface PartDefinition {
  definition_id: string;
  name: string;
  source: {
    kind: string;
    path: string | null;
    sha256: string;
    mtime_ns: number;
    schema: string;
    generator_params: Record<string, unknown>;
  };
  color_hex: string;
  metallic: number;
  roughness: number;
  material_name: string;
  density_kg_m3: number;
  modifiers: ModifierOp[];
  ports: PortDatum[];
  geometry_cache: GeometryFidelityCache;
  face_metadata: Record<string, FaceMetadata>;
  edge_metadata: Record<string, EdgeMetadata>;
  inheritance_log: InheritanceLogEntry[];
  hot_reload_warnings: string[];
}

export interface PartInstance {
  instance_id: string;
  definition_id: string;
  name: string;
  transform: Transform3D;
  fixed: boolean;
  visible: boolean;
  instancing_group_id: string | null;
  owner_modifier_id: string | null;
}

export interface AssemblyMate {
  mate_id: string;
  parent_instance_id: string;
  parent_port_uuid: string;
  child_instance_id: string;
  child_port_uuid: string;
  mate_kind: string;
  flipped: boolean;
  step_rotation_deg: number;
  axial_offset_mm: number;
  health: "valid" | "warning" | "broken";
  health_note: string;
}

export interface KinematicJoint {
  joint_id: string;
  joint_type: string;
  parent_instance_id: string;
  parent_port_uuid: string;
  child_instance_id: string;
  child_port_uuid: string;
  center_instance_id: string | null;
  center_port_uuid: string | null;
  label: string;
  flipped: boolean;
  step_rotation_deg: number;
  axial_offset_mm: number;
  limit_min: number | null;
  limit_max: number | null;
  drive_value: number | null;
  is_driven: boolean;
  enabled: boolean;
}

export interface KinematicCoupling {
  coupling_id: string;
  coupling_type: "screw" | "belt" | "gear";
  joint_a_id: string;
  joint_b_id: string;
  lead_mm: number;
  ratio: number;
  phase_constant: number;
  label: string;
  enabled: boolean;
}

export interface InterferenceWhitelistEntry {
  entry_id: string;
  instance_a_id: string;
  instance_b_id: string;
  kind: "nominal_thread" | "press_fit";
  max_volume_mm3: number;
  fit_grade: string | null;
  note: string;
}

export interface AssemblyDocument {
  document_id: string;
  name: string;
  revision: number;
  definitions: Record<string, PartDefinition>;
  instances: Record<string, PartInstance>;
  mates: Record<string, AssemblyMate>;
  kinematic_joints: Record<string, KinematicJoint>;
  couplings: Record<string, KinematicCoupling>;
  interference_whitelist: InterferenceWhitelistEntry[];
}

export interface JacobianReductionReport {
  total_variables: number;
  total_equations: number;
  numerical_rank: number;
  actual_dof: number;
  independent_count: number;
  virtual_redundant_count: number;
  virtual_redundant_constraints: Array<{
    constraint_id: string;
    constraint_kind: string;
    eq_name: string;
    parent_instance_id: string;
    child_instance_id: string;
    residual_mm: number;
  }>;
  overconstraint_conflict_count: number;
  overconstraint_conflicts: Array<{
    conflict_index: number;
    residual_mm: number;
    involved_constraint_ids: string[];
    involved_part_pairs: [string, string][];
    message: string;
  }>;
  is_consistent: boolean;
  max_residual_mm: number;
  singular_values: number[];
}

export interface MechanismSolveResult {
  converged: boolean;
  status: string;
  iterations: number;
  max_residual_mm: number;
  joint_coordinates: Record<string, number>;
  hard_limit_hits: Array<Record<string, unknown>>;
  reduction: JacobianReductionReport;
}

export interface SweepFrameSummary {
  step_index: number;
  fraction: number;
  command_value: number;
  converged: boolean;
  max_residual_mm: number;
  joint_coordinates: Record<string, number>;
}

export interface SweepResult {
  drive_joint_id: string;
  drive_joint_type: string;
  units: string;
  limit_min: number;
  limit_max: number;
  steps: number;
  all_converged: boolean;
  virtual_redundant_count: number;
  actual_dof_free: number;
  frames: SweepFrameSummary[];
}

export interface NarrowphasePairResult {
  instance_a_id: string;
  instance_b_id: string;
  status: "clear" | "touching" | "interference" | "whitelisted_thread" | "whitelisted_press_fit";
  is_failure: boolean;
  min_distance_mm: number;
  interference_volume_mm3: number;
  outside_whitelist_volume_mm3: number;
  witness_point_a_mm: [number, number, number] | null;
  witness_point_b_mm: [number, number, number] | null;
  whitelist_reason: string;
  frame_index: number | null;
  fraction: number | null;
}

export interface StaticVerificationReport {
  passed: boolean;
  broadphase_candidate_count: number;
  interference_count: number;
  whitelisted_count: number;
  touching_count: number;
  elapsed_ms: number;
  pairs: NarrowphasePairResult[];
}

export interface SweptVerificationReport {
  passed: boolean;
  drive_joint_id: string;
  frames_checked: number;
  broadphase_candidate_count: number;
  interference_count: number;
  whitelisted_count: number;
  elapsed_ms: number;
  pairs: NarrowphasePairResult[];
}

export interface CorridorReport {
  instance_id: string;
  axis_world: [number, number, number];
  retreat_distance_mm: number;
  insertable: boolean;
  elapsed_ms: number;
  obstructions: Array<{
    distance_along_axis_mm: number;
    blocking_instance_id: string;
    bvh_distance_mm: number;
    witness_point_mm: [number, number, number] | null;
  }>;
}

export interface SupportReaction {
  support_id: string;
  label: string;
  world_position_mm: [number, number, number];
  reaction_force_world_n: [number, number, number];
  reaction_moment_world_nm: [number, number, number];
  normal_load_n: number;
  friction_force_n: number;
  local_deflection_um: [number, number, number];
}

export interface BushingFrameResult {
  com_deflection_mm: [number, number, number];
  com_rotation_mrad: [number, number, number];
  tip_deflection_mm: [number, number, number];
  tip_rotation_mrad: [number, number, number];
  total_friction_n: number;
  max_support_load_n: number;
  reactions: SupportReaction[];
}

export interface MotorCurveSpec {
  motor_id: string;
  name: string;
  rated_power_w: number;
  rotor_inertia_kg_m2: number;
  allowed_overload_duration_s: number;
  max_speed_rpm: number;
  nodes: Array<{
    speed_rpm: number;
    continuous_torque_nm: number;
    peak_torque_nm: number;
  }>;
}

export interface MotorEnvelopeReport {
  motor: MotorCurveSpec;
  status: "pass" | "warning" | "fail";
  passed: boolean;
  rms_torque_nm: number;
  continuous_limit_at_rms_speed_nm: number;
  rms_utilization_pct: number;
  peak_torque_nm: number;
  peak_speed_rpm: number;
  peak_power_w: number;
  regenerative_power_peak_w: number;
  longest_overload_s: number;
  allowed_overload_s: number;
  overload_intervals: [number, number][];
  peak_violation_count: number;
  speed_violation_count: number;
  diagnostics: string[];
  operating_points: Array<{
    time_s: number;
    speed_rpm: number;
    torque_nm: number;
    continuous_limit_nm: number;
    peak_limit_nm: number;
    zone: "continuous" | "intermittent_peak" | "peak_exceeded" | "speed_exceeded";
    power_w: number;
  }>;
}

export interface DynamicsFrameSummary {
  frame_index: number;
  time_s: number;
  phase: "outbound" | "dwell" | "return";
  stroke_mm: number;
  velocity_mm_s: number;
  acceleration_mm_s2: number;
  motor_speed_rpm: number;
  motor_torque_nm: number;
  axial_thrust_n: number;
  bushing: BushingFrameResult;
}

export interface L4ADynamicsResult {
  backend: string;
  drive_joint_id: string;
  moving_body_id: string;
  total_duration_s: number;
  moving_structure_mass_kg: number;
  total_translating_mass_kg: number;
  equivalent_motor_inertia_kg_m2: number;
  effective_lead_mm_per_motor_rev: number;
  max_tip_deflection_um: number;
  max_tip_tilt_mrad: number;
  max_support_reaction_n: number;
  l4b_handoff_deflection_mm: [number, number, number];
  l4b_handoff_tilt_mrad: [number, number, number];
  motor_envelope: MotorEnvelopeReport;
  elapsed_ms: number;
  frames: DynamicsFrameSummary[];
}

export interface ComputeCapabilities {
  local_device: string;
  local_backend: string;
  remote_compute_url: string | null;
  remote_offload_enabled: boolean;
  remote_status: {
    reachable: boolean;
    url: string;
    hostname?: string;
    device?: string;
    backend?: string;
    error?: string;
  } | null;
}

export interface L4BInsertionResult {
  backend: string;
  device: string;
  executed_on: string;
  outcome: "inserted_smooth" | "missed_chamfer" | "jammed" | "force_exceeded";
  passed: boolean;
  peak_insertion_force_n: number;
  final_depth_mm: number;
  final_lateral_error_um: number;
  jam_depth_mm: number | null;
  diametral_clearance_um: number;
  chamfer_capture_radius_mm: number;
  diagnosis: string;
  elapsed_ms: number;
  l4a_deflection_injected?: boolean;
  fallback_note?: string;
  roi?: {
    roi_id: string;
    roi_box_mm: [number, number, number];
    grid_shape: [number, number, number];
    voxel_size_mm: number;
    voxel_count: number;
  };
  config: {
    hole_diameter_mm: number;
    peg_diameter_mm: number;
    hole_chamfer_mm: number;
    peg_chamfer_mm: number;
    target_depth_mm: number;
    force_limit_n: number;
    friction_mu: number;
  };
  trace: Array<{
    z_cmd_mm: number;
    z_actual_mm: number;
    force_z_n: number;
    lateral_error_mm: number;
    tilt_mrad: number;
  }>;
}

export interface L4BMonteCarloResult {
  backend: string;
  device: string;
  executed_on: string;
  num_trials: number;
  yield_pct: number;
  counts: {
    inserted_smooth: number;
    missed_chamfer: number;
    jammed: number;
    force_exceeded: number;
  };
  peak_force_mean_n: number;
  peak_force_p95_n: number;
  peak_force_max_n: number;
  elapsed_ms: number;
  fallback_note?: string;
  scatter: Array<{
    radial_offset_mm: number;
    tilt_mrad: number;
    peak_force_n: number;
    outcome: string;
  }>;
}

export interface SnapRecommendation {
  parent_instance_id: string;
  parent_port_uuid: string;
  child_instance_id: string;
  child_port_uuid: string;
  score: number;
  mate_kind: string;
  rationale: string;
  needs_counterpart_holes: boolean;
}

export interface HistoryInfo {
  current_revision: number;
  can_undo: boolean;
  can_redo: boolean;
  undo_depth: number;
  redo_depth: number;
  entries: Array<{
    tx_id: number;
    revision: number;
    label: string;
    timestamp: number;
  }>;
}

export interface ShmMetadata {
  mesh_tag: string;
  pose_tag: string;
  mesh_capacity_bytes: number;
  pose_capacity_bytes: number;
  mesh_payload_bytes: number;
  pose_payload_bytes: number;
  mesh_revision: number;
  pose_revision: number;
}

export interface EngineStateSnapshot {
  kernel_backend: string;
  document: AssemblyDocument;
  history: HistoryInfo;
  recommendations: SnapRecommendation[];
  shm: ShmMetadata;
}

export interface PickedTarget {
  kind: "none" | "face" | "edge" | "port";
  instanceId: string | null;
  definitionId: string | null;
  brepId: number;
  portUuid: string | null;
  pickTimeUs: number;
}
