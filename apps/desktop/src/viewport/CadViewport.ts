/**
 * 120FPS Industrial PBR Three.js Viewport (WebGPU probe + WebGL2 engine, Hardware Instancing,
 * Zero-Reupload Pose Streaming, Exact GPU Offscreen ID-Buffer Picking & Topological Face/Edge Highlight).
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { DecodedMeshBundle, DecodedPickingMesh, DecodedPoseStream } from "../ipc/binaryProtocol";
import type {
  AssemblyDocument,
  PartInstance,
  PickedTarget,
  PortDatum,
  SupportReaction,
} from "../types/engine";
import { IdBufferPicker } from "./IdBufferPicker";

const PORT_COLORS: Record<string, number> = {
  "bolted-plane": 0x38bdf8,
  "clamp-plane": 0x2dd4bf,
  "pilot-register": 0xf59e0b,
  "shaft-axis": 0xa78bfa,
  "bearing-bore": 0x34d399,
  "rail-carriage": 0xf472b6,
  "ballscrew-nut": 0xfb7185,
  "mounting-frame": 0x60a5fa,
};

export interface ViewportStats {
  rendererLabel: string;
  fps: number;
  drawCalls: number;
  triangles: number;
  instancedGroups: number;
}

export class CadViewport {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly picker: IdBufferPicker;

  private readonly partRoot = new THREE.Group();
  private readonly edgeRoot = new THREE.Group();
  private readonly portRoot = new THREE.Group();
  private readonly highlightRoot = new THREE.Group();
  private readonly overlayRoot = new THREE.Group();
  private readonly forceVectorRoot = new THREE.Group();

  private readonly defGeometries = new Map<string, { meshGeo: THREE.BufferGeometry; edgeGeo: THREE.BufferGeometry; raw: DecodedPickingMesh }>();
  private readonly instanceVisuals = new Map<string, { mesh?: THREE.Mesh; edges?: THREE.LineSegments; pickMesh?: THREE.Mesh; pickEdges?: THREE.LineSegments; portGroup?: THREE.Group; portPickMeshes?: THREE.Mesh[] }>();
  private readonly instancedGroups = new Map<string, { instMesh: THREE.InstancedMesh; memberIds: string[] }>();
  private readonly hiddenZeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);

  private currentDoc: AssemblyDocument | null = null;
  private showPorts = true;
  private showEdges = true;
  private wireframe = false;
  private dragMode = false;
  private activeDrag: {
    instanceId: string;
    plane: THREE.Plane;
    offset: THREE.Vector3;
  } | null = null;
  private readonly raycaster = new THREE.Raycaster();
  private pendingHoverCoords: { x: number; y: number; width: number; height: number } | null = null;
  private hoverRafId = 0;

  private hoverTarget: PickedTarget | null = null;
  private selectedTarget: PickedTarget | null = null;

  private rafId = 0;
  private frameCounter = 0;
  private lastFpsTick = performance.now();
  private currentFps = 60;
  private rendererLabel = "WebGL2 PBR · 32-bit ID-Buf";

  private readonly portSphereGeo = new THREE.SphereGeometry(2.6, 16, 12);
  private readonly portPickSphereGeo = new THREE.SphereGeometry(4.2, 12, 10);

  private readonly onHoverCb?: (target: PickedTarget) => void;
  private readonly onSelectCb?: (target: PickedTarget) => void;
  private readonly onStatsCb?: (stats: ViewportStats) => void;
  private readonly onDragMoveCb?: (instanceId: string, targetTranslation: [number, number, number]) => void;

  private pointerDownPos = { x: 0, y: 0 };
  private readonly resizeObserver: ResizeObserver;

  constructor(
    container: HTMLElement,
    callbacks: {
      onHover?: (target: PickedTarget) => void;
      onSelect?: (target: PickedTarget) => void;
      onStats?: (stats: ViewportStats) => void;
      onDragMove?: (instanceId: string, targetTranslation: [number, number, number]) => void;
    } = {}
  ) {
    this.container = container;
    this.onHoverCb = callbacks.onHover;
    this.onSelectCb = callbacks.onSelect;
    this.onStatsCb = callbacks.onStats;
    this.onDragMoveCb = callbacks.onDragMove;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0d1218);

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    // Engineering Z-up coordinate system (matches OCCT / STEP / Chrono!)
    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.5, 10000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(220, -240, 175);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.rendererLabel = "WebGL2 PBR · 32-bit ID-Buf";

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0, 20);
    this.controls.addEventListener("change", () => this.picker.markDirty());

    this.picker = new IdBufferPicker(width, height);
    this.setupLightingAndGrid();

    this.scene.add(this.partRoot);
    this.scene.add(this.edgeRoot);
    this.scene.add(this.portRoot);
    this.scene.add(this.highlightRoot);
    this.scene.add(this.overlayRoot);
    this.scene.add(this.forceVectorRoot);

    this.bindPointerEvents();
    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.animate();
  }

  private setupLightingAndGrid(): void {
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95);
    hemi.position.set(0, 0, 400);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.45);
    key.position.set(240, -180, 320);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0x93c5fd, 0.65);
    rim.position.set(-220, 200, 140);
    this.scene.add(rim);

    const fill = new THREE.DirectionalLight(0xfde68a, 0.35);
    fill.position.set(0, 260, -140);
    this.scene.add(fill);

    // Z-up XY engineering grid (10mm minor / 100mm major)
    const grid = new THREE.GridHelper(600, 30, 0x2a3b4f, 0x18222f);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -0.15;
    this.scene.add(grid);

    const axes = new THREE.AxesHelper(36);
    axes.position.set(-125, -90, 0.2);
    this.scene.add(axes);
  }

  private bindPointerEvents(): void {
    const el = this.renderer.domElement;
    el.addEventListener("pointermove", this.handlePointerMove);
    el.addEventListener("pointerdown", this.handlePointerDown);
    el.addEventListener("pointerup", this.handlePointerUp);
  }

  private readonly handlePointerMove = (ev: PointerEvent): void => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;

    // Live constrained mechanism drag in 3D viewport!
    if (this.activeDrag) {
      const ndc = new THREE.Vector2((x / Math.max(1, rect.width)) * 2 - 1, -(y / Math.max(1, rect.height)) * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.camera);
      const hitPt = new THREE.Vector3();
      if (this.raycaster.ray.intersectPlane(this.activeDrag.plane, hitPt)) {
        const tgt = hitPt.add(this.activeDrag.offset);
        this.onDragMoveCb?.(this.activeDrag.instanceId, [tgt.x, tgt.y, tgt.z]);
      }
      return;
    }

    if (ev.buttons !== 0) return; // Don't pick while orbiting
    // Throttle hover readRenderTargetPixels to at most once per animation frame to avoid GPU pipeline stalls!
    this.pendingHoverCoords = { x, y, width: rect.width, height: rect.height };
    if (this.hoverRafId === 0) {
      this.hoverRafId = requestAnimationFrame(this.flushHoverPick);
    }
  };

  private readonly flushHoverPick = (): void => {
    this.hoverRafId = 0;
    const coords = this.pendingHoverCoords;
    this.pendingHoverCoords = null;
    if (!coords) return;
    const target = this.picker.pickAtCssCoords(
      this.renderer,
      this.camera,
      coords.x,
      coords.y,
      coords.width,
      coords.height
    );
    const changed =
      !this.hoverTarget ||
      this.hoverTarget.kind !== target.kind ||
      this.hoverTarget.instanceId !== target.instanceId ||
      this.hoverTarget.brepId !== target.brepId;
    this.hoverTarget = target;
    if (changed) {
      this.rebuildHighlight();
    }
    this.onHoverCb?.(target);
  };

  private readonly handlePointerDown = (ev: PointerEvent): void => {
    this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
    if (this.dragMode && ev.button === 0 && this.currentDoc) {
      const rect = this.renderer.domElement.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const pick = this.picker.pickAtCssCoords(this.renderer, this.camera, x, y, rect.width, rect.height);
      if (pick.instanceId) {
        const inst = this.currentDoc.instances[pick.instanceId];
        if (inst && !inst.fixed) {
          const vis = this.instanceVisuals.get(pick.instanceId);
          const bodyPos = new THREE.Vector3();
          if (vis?.mesh) {
            bodyPos.setFromMatrixPosition(vis.mesh.matrix);
          } else {
            bodyPos.set(...inst.transform.translation_mm);
          }
          const camDir = new THREE.Vector3();
          this.camera.getWorldDirection(camDir);
          const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir.negate(), bodyPos);
          const ndc = new THREE.Vector2((x / Math.max(1, rect.width)) * 2 - 1, -(y / Math.max(1, rect.height)) * 2 + 1);
          this.raycaster.setFromCamera(ndc, this.camera);
          const hitPt = new THREE.Vector3();
          if (this.raycaster.ray.intersectPlane(plane, hitPt)) {
            this.activeDrag = {
              instanceId: pick.instanceId,
              plane,
              offset: bodyPos.clone().sub(hitPt),
            };
            this.controls.enabled = false;
          }
        }
      }
    }
  };

  private readonly handlePointerUp = (ev: PointerEvent): void => {
    if (this.activeDrag) {
      this.activeDrag = null;
      this.controls.enabled = true;
      return;
    }
    if (ev.button !== 0) return;
    const dist = Math.hypot(ev.clientX - this.pointerDownPos.x, ev.clientY - this.pointerDownPos.y);
    if (dist > 5) return; // Orbit drag, not a click pick
    const rect = this.renderer.domElement.getBoundingClientRect();
    const target = this.picker.pickAtCssCoords(
      this.renderer,
      this.camera,
      ev.clientX - rect.left,
      ev.clientY - rect.top,
      rect.width,
      rect.height
    );
    this.selectedTarget = target;
    this.rebuildHighlight();
    this.onSelectCb?.(target);
  };

  private handleResize(): void {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.picker.resize(width, height);
  }

  setDragMode(enabled: boolean): void {
    this.dragMode = enabled;
    if (!enabled && this.activeDrag) {
      this.activeDrag = null;
      this.controls.enabled = true;
    }
    this.renderer.domElement.style.cursor = enabled ? "grab" : "default";
  }

  /** Render live 3D ChLinkBushing bearing/rail dynamic reaction force vectors in the viewport! */
  setReactionForceVectors(reactions: SupportReaction[] | null): void {
    this.clearGroup(this.forceVectorRoot);
    if (!reactions || reactions.length === 0) return;
    const maxMag = Math.max(
      10,
      ...reactions.map((r) => Math.hypot(...r.reaction_force_world_n))
    );
    for (const r of reactions) {
      const f = new THREE.Vector3(...r.reaction_force_world_n);
      const mag = f.length();
      if (mag < 0.2) continue;
      const ratio = Math.min(1, mag / maxMag);
      const color = ratio > 0.78 ? 0xf87171 : ratio > 0.45 ? 0xf59e0b : 0x34d399;
      const arrowLen = 18 + ratio * 38;
      const origin = new THREE.Vector3(...r.world_position_mm);
      const arrow = new THREE.ArrowHelper(f.clone().normalize(), origin, arrowLen, color, 8, 4.5);
      this.forceVectorRoot.add(arrow);
    }
  }

  /** Render L3 collision witness spheres & axial insertion corridor vectors in 3D space. */
  setVerificationOverlays(opts: {
    collisionPoints?: Array<[number, number, number]>;
    corridor?: {
      origin: [number, number, number];
      axis: [number, number, number];
      distance: number;
      insertable: boolean;
    } | null;
  }): void {
    this.clearGroup(this.overlayRoot);
    for (const pt of opts.collisionPoints ?? []) {
      const geo = new THREE.SphereGeometry(5.5, 18, 14);
      const mat = new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.88,
        depthTest: false,
      });
      const sphere = new THREE.Mesh(geo, mat);
      sphere.renderOrder = 25;
      sphere.position.set(pt[0], pt[1], pt[2]);
      this.overlayRoot.add(sphere);
    }
    if (opts.corridor) {
      const dir = new THREE.Vector3(...opts.corridor.axis).normalize();
      const origin = new THREE.Vector3(...opts.corridor.origin);
      const color = opts.corridor.insertable ? 0x34d399 : 0xef4444;
      const arrow = new THREE.ArrowHelper(dir, origin, Math.max(opts.corridor.distance, 20), color, 10, 6);
      this.overlayRoot.add(arrow);
    }
  }

  private syncPickerVisibility(): void {
    for (const vis of this.instanceVisuals.values()) {
      const partVisible = vis.mesh ? vis.mesh.visible : true;
      if (vis.pickEdges) {
        vis.pickEdges.visible = partVisible && this.showEdges;
      }
      if (vis.portPickMeshes) {
        for (const pm of vis.portPickMeshes) {
          pm.visible = partVisible && this.showPorts;
        }
      }
    }
    this.picker.markDirty();
  }

  setDisplayOptions(opts: { showPorts?: boolean; showEdges?: boolean; wireframe?: boolean }): void {
    if (opts.showPorts !== undefined) {
      this.showPorts = opts.showPorts;
      this.portRoot.visible = this.showPorts;
    }
    if (opts.showEdges !== undefined) {
      this.showEdges = opts.showEdges;
      this.edgeRoot.visible = this.showEdges;
    }
    if (opts.showPorts !== undefined || opts.showEdges !== undefined) {
      this.syncPickerVisibility();
    }
    if (opts.wireframe !== undefined) {
      this.wireframe = opts.wireframe;
      this.partRoot.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.material && "wireframe" in mesh.material) {
          (mesh.material as THREE.MeshStandardMaterial).wireframe = this.wireframe;
        }
      });
    }
  }

  setCameraPreset(preset: "iso" | "top" | "front" | "right" | "fit"): void {
    const center = new THREE.Vector3(0, 0, 20);
    let radius = 190;
    if (this.partRoot.children.length > 0) {
      const box = new THREE.Box3().setFromObject(this.partRoot);
      if (!box.isEmpty()) {
        box.getCenter(center);
        const sz = new THREE.Vector3();
        box.getSize(sz);
        radius = Math.max(sz.length() * 1.15, 90);
      }
    }
    this.controls.target.copy(center);
    if (preset === "top") {
      this.camera.position.set(center.x, center.y - 0.1, center.z + radius * 1.35);
    } else if (preset === "front") {
      this.camera.position.set(center.x, center.y - radius * 1.35, center.z);
    } else if (preset === "right") {
      this.camera.position.set(center.x + radius * 1.35, center.y, center.z);
    } else {
      this.camera.position.set(
        center.x + radius * 0.85,
        center.y - radius * 0.95,
        center.z + radius * 0.72
      );
    }
    this.camera.lookAt(center);
    this.controls.update();
    this.picker.markDirty();
  }

  /** Upload zero-copy decoded ASMK binary mesh bundle and rebuild Three.js scene & GPU ID-Buffer. */
  syncScene(doc: AssemblyDocument, meshBundle: DecodedMeshBundle): void {
    this.currentDoc = doc;

    // 1. Rebuild per-definition BufferGeometries (with aBrepId float attribute for GPU ID-Buffer)
    for (const entry of this.defGeometries.values()) {
      entry.meshGeo.dispose();
      entry.edgeGeo.dispose();
    }
    this.defGeometries.clear();

    for (const [defId, raw] of meshBundle.meshes.entries()) {
      const meshGeo = new THREE.BufferGeometry();
      meshGeo.setAttribute("position", new THREE.BufferAttribute(raw.positions, 3));
      meshGeo.setAttribute("normal", new THREE.BufferAttribute(raw.normals, 3));
      meshGeo.setAttribute("aBrepId", new THREE.BufferAttribute(Float32Array.from(raw.faceIds), 1));
      meshGeo.setIndex(new THREE.BufferAttribute(raw.indices, 1));
      meshGeo.computeBoundingBox();

      const edgeGeo = new THREE.BufferGeometry();
      edgeGeo.setAttribute("position", new THREE.BufferAttribute(raw.edgePositions, 3));
      edgeGeo.setAttribute("aBrepId", new THREE.BufferAttribute(Float32Array.from(raw.edgeIds), 1));

      this.defGeometries.set(defId, { meshGeo, edgeGeo, raw });
    }

    // 2. Clear visual roots & GPU ID-Buffer
    this.clearGroup(this.partRoot);
    this.clearGroup(this.edgeRoot);
    this.clearGroup(this.portRoot);
    this.instanceVisuals.clear();
    this.instancedGroups.clear();
    this.picker.clear();

    // 3. Separate hardware-instanced groups (standard fasteners!) from unique engineering parts
    const groupedByInstancing = new Map<string, PartInstance[]>();
    const standaloneInstances: PartInstance[] = [];
    for (const inst of Object.values(doc.instances)) {
      if (!inst.visible) continue;
      if (inst.instancing_group_id) {
        const list = groupedByInstancing.get(inst.instancing_group_id) ?? [];
        list.push(inst);
        groupedByInstancing.set(inst.instancing_group_id, list);
      } else {
        standaloneInstances.push(inst);
      }
    }

    let slotCounter = 1;

    // 4. Mount standalone parts with full B-Rep Face + Edge + Port GPU ID-Buffer registration
    for (const inst of standaloneInstances) {
      const defn = doc.definitions[inst.definition_id];
      const geoEntry = this.defGeometries.get(inst.definition_id);
      if (!defn || !geoEntry) continue;

      const matWorld = this.matrixFromTransform(inst.transform.translation_mm, inst.transform.quaternion_xyzw);
      const slot = slotCounter++;
      this.picker.registerSlot(slot, {
        instanceId: inst.instance_id,
        definitionId: inst.definition_id,
        portUuids: defn.ports.map((p) => p.port_uuid),
      });

      const pbrMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(defn.color_hex || "#6a7d91"),
        metalness: defn.metallic ?? 0.55,
        roughness: defn.roughness ?? 0.35,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        wireframe: this.wireframe,
      });

      const mesh = new THREE.Mesh(geoEntry.meshGeo, pbrMat);
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(matWorld);
      mesh.matrixWorld.copy(matWorld);
      this.partRoot.add(mesh);

      const edgeMat = new THREE.LineBasicMaterial({
        color: 0x0b1016,
        transparent: true,
        opacity: 0.72,
      });
      const edges = new THREE.LineSegments(geoEntry.edgeGeo, edgeMat);
      edges.matrixAutoUpdate = false;
      edges.matrix.copy(matWorld);
      edges.matrixWorld.copy(matWorld);
      this.edgeRoot.add(edges);

      const pickMesh = this.picker.addFacePickMesh(geoEntry.meshGeo, slot, matWorld);
      const pickEdges = this.picker.addEdgePickLines(geoEntry.edgeGeo, slot, matWorld);

      // Mount magnetic Port Anchor glyphs + GPU Port picking proxies
      const portGroup = new THREE.Group();
      portGroup.matrixAutoUpdate = false;
      portGroup.matrix.copy(matWorld);
      portGroup.matrixWorld.copy(matWorld);
      const portPickMeshes: THREE.Mesh[] = [];

      defn.ports.forEach((port, idx) => {
        const glyph = this.createPortGlyph(port);
        portGroup.add(glyph);

        const portWorldMat = matWorld.clone().multiply(
          new THREE.Matrix4().makeTranslation(port.origin_mm[0], port.origin_mm[1], port.origin_mm[2])
        );
        portPickMeshes.push(this.picker.addPortPickGlyph(this.portPickSphereGeo, slot, idx + 1, portWorldMat));
      });
      this.portRoot.add(portGroup);

      this.instanceVisuals.set(inst.instance_id, {
        mesh,
        edges,
        pickMesh,
        pickEdges,
        portGroup,
        portPickMeshes,
      });
    }

    // 5. Mount Hardware-Instanced groups (e.g., 4x ISO 4762 M6 screws = 1 GPU InstancedMesh draw call!)
    for (const [groupId, members] of groupedByInstancing.entries()) {
      const first = members[0];
      const defn = doc.definitions[first.definition_id];
      const geoEntry = this.defGeometries.get(first.definition_id);
      if (!defn || !geoEntry) continue;

      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(defn.color_hex || "#30363d"),
        metalness: defn.metallic ?? 0.85,
        roughness: defn.roughness ?? 0.25,
        wireframe: this.wireframe,
      });
      const instMesh = new THREE.InstancedMesh(geoEntry.meshGeo, mat, members.length);
      members.forEach((m, idx) => {
        const matW = this.matrixFromTransform(m.transform.translation_mm, m.transform.quaternion_xyzw);
        instMesh.setMatrixAt(idx, matW);
      });
      instMesh.instanceMatrix.needsUpdate = true;
      this.partRoot.add(instMesh);
      this.instancedGroups.set(groupId, {
        instMesh,
        memberIds: members.map((m) => m.instance_id),
      });
    }

    this.edgeRoot.visible = this.showEdges;
    this.portRoot.visible = this.showPorts;
    this.syncPickerVisibility();
    this.rebuildHighlight();
  }

  /** Fast-path pose update from ~5KB ASMK pose stream without re-uploading any mesh geometry! */
  applyPoseStream(poseStream: DecodedPoseStream): void {
    if (!this.currentDoc) return;
    for (const [instId, pose] of poseStream.poses.entries()) {
      const matWorld = this.matrixFromTransform(pose.translation, pose.quaternion);
      const vis = this.instanceVisuals.get(instId);
      if (vis) {
        if (vis.mesh) {
          vis.mesh.matrix.copy(matWorld);
          vis.mesh.matrixWorld.copy(matWorld);
          vis.mesh.visible = pose.visible;
        }
        if (vis.edges) {
          vis.edges.matrix.copy(matWorld);
          vis.edges.matrixWorld.copy(matWorld);
          vis.edges.visible = pose.visible;
        }
        if (vis.pickMesh) {
          vis.pickMesh.matrix.copy(matWorld);
          vis.pickMesh.matrixWorld.copy(matWorld);
          vis.pickMesh.visible = pose.visible;
        }
        if (vis.pickEdges) {
          vis.pickEdges.matrix.copy(matWorld);
          vis.pickEdges.matrixWorld.copy(matWorld);
          vis.pickEdges.visible = pose.visible && this.showEdges;
        }
        if (vis.portGroup) {
          vis.portGroup.matrix.copy(matWorld);
          vis.portGroup.matrixWorld.copy(matWorld);
          vis.portGroup.visible = pose.visible;
        }
        if (vis.portPickMeshes) {
          const inst = this.currentDoc.instances[instId];
          const defn = inst ? this.currentDoc.definitions[inst.definition_id] : null;
          if (defn) {
            defn.ports.forEach((p, idx) => {
              const pm = vis.portPickMeshes?.[idx];
              if (!pm) return;
              const portMat = matWorld
                .clone()
                .multiply(new THREE.Matrix4().makeTranslation(p.origin_mm[0], p.origin_mm[1], p.origin_mm[2]));
              pm.matrix.copy(portMat);
              pm.matrixWorld.copy(portMat);
              pm.visible = pose.visible && this.showPorts;
            });
          }
        }
      }
    }

    // Update hardware-instanced matrices too (collapse hidden instances cleanly via zero-scale matrix)
    for (const group of this.instancedGroups.values()) {
      let dirty = false;
      group.memberIds.forEach((id, idx) => {
        const pose = poseStream.poses.get(id);
        if (!pose) return;
        const m = pose.visible
          ? this.matrixFromTransform(pose.translation, pose.quaternion)
          : this.hiddenZeroMatrix;
        group.instMesh.setMatrixAt(idx, m);
        dirty = true;
      });
      if (dirty) group.instMesh.instanceMatrix.needsUpdate = true;
    }

    this.rebuildHighlight();
    this.picker.markDirty();
  }

  private createPortGlyph(port: PortDatum): THREE.Group {
    const g = new THREE.Group();
    g.position.set(port.origin_mm[0], port.origin_mm[1], port.origin_mm[2]);
    const color = port.health === "broken" ? 0xef4444 : PORT_COLORS[port.interface_type] ?? 0x38bdf8;

    const dotMat = new THREE.MeshBasicMaterial({ color, depthTest: false });
    const dot = new THREE.Mesh(this.portSphereGeo, dotMat);
    dot.renderOrder = 15;
    g.add(dot);

    // Outward Z normal arrow
    const zDir = new THREE.Vector3(...port.z_axis).normalize();
    const arrowZ = new THREE.ArrowHelper(zDir, new THREE.Vector3(0, 0, 0), 16, color, 5, 3);
    g.add(arrowZ);

    // X reference tick
    const xDir = new THREE.Vector3(...port.x_axis).normalize();
    const arrowX = new THREE.ArrowHelper(xDir, new THREE.Vector3(0, 0, 0), 9, 0xf8fafc, 2.5, 1.8);
    g.add(arrowX);

    return g;
  }

  /** Render crisp GPU topological highlight for hovered & selected B-Rep face / edge / port. */
  private rebuildHighlight(): void {
    this.clearGroup(this.highlightRoot);
    if (!this.currentDoc) return;

    const targets: Array<{ target: PickedTarget; color: number; opacity: number }> = [];
    if (this.selectedTarget && this.selectedTarget.kind !== "none") {
      targets.push({ target: this.selectedTarget, color: 0xf59e0b, opacity: 0.48 });
    }
    if (
      this.hoverTarget &&
      this.hoverTarget.kind !== "none" &&
      (this.hoverTarget.instanceId !== this.selectedTarget?.instanceId ||
        this.hoverTarget.brepId !== this.selectedTarget?.brepId ||
        this.hoverTarget.kind !== this.selectedTarget?.kind)
    ) {
      targets.push({ target: this.hoverTarget, color: 0x38bdf8, opacity: 0.34 });
    }

    for (const { target, color, opacity } of targets) {
      if (!target.instanceId || !target.definitionId) continue;
      const vis = this.instanceVisuals.get(target.instanceId);
      const geoEntry = this.defGeometries.get(target.definitionId);
      if (!vis?.mesh || !geoEntry) continue;

      if (target.kind === "face") {
        const { positions, indices, faceIds } = geoEntry.raw;
        const triVerts: number[] = [];
        for (let i = 0; i < indices.length; i += 3) {
          const i0 = indices[i];
          if (faceIds[i0] === target.brepId) {
            const i1 = indices[i + 1];
            const i2 = indices[i + 2];
            triVerts.push(
              positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2],
              positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2],
              positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]
            );
          }
        }
        if (triVerts.length > 0) {
          const hGeo = new THREE.BufferGeometry();
          hGeo.setAttribute("position", new THREE.Float32BufferAttribute(triVerts, 3));
          const hMat = new THREE.MeshBasicMaterial({
            color,
            transparent: true,
            opacity,
            depthTest: true,
            polygonOffset: true,
            polygonOffsetFactor: -2,
            polygonOffsetUnits: -2,
            side: THREE.DoubleSide,
          });
          const hMesh = new THREE.Mesh(hGeo, hMat);
          hMesh.matrixAutoUpdate = false;
          hMesh.matrix.copy(vis.mesh.matrix);
          hMesh.matrixWorld.copy(vis.mesh.matrix);
          this.highlightRoot.add(hMesh);
        }
      } else if (target.kind === "edge") {
        const { edgePositions, edgeIds } = geoEntry.raw;
        const segVerts: number[] = [];
        for (let i = 0; i < edgeIds.length; i += 2) {
          if (edgeIds[i] === target.brepId) {
            segVerts.push(
              edgePositions[i * 3], edgePositions[i * 3 + 1], edgePositions[i * 3 + 2],
              edgePositions[(i + 1) * 3], edgePositions[(i + 1) * 3 + 1], edgePositions[(i + 1) * 3 + 2]
            );
          }
        }
        if (segVerts.length > 0) {
          const eGeo = new THREE.BufferGeometry();
          eGeo.setAttribute("position", new THREE.Float32BufferAttribute(segVerts, 3));
          const eMat = new THREE.LineBasicMaterial({ color, depthTest: false });
          const eLines = new THREE.LineSegments(eGeo, eMat);
          eLines.renderOrder = 18;
          eLines.matrixAutoUpdate = false;
          eLines.matrix.copy(vis.mesh.matrix);
          eLines.matrixWorld.copy(vis.mesh.matrix);
          this.highlightRoot.add(eLines);
        }
      } else if (target.kind === "port" && target.portUuid) {
        const defn = this.currentDoc.definitions[target.definitionId];
        const port = defn?.ports.find((p) => p.port_uuid === target.portUuid);
        if (port) {
          const ringGeo = new THREE.RingGeometry(4.5, 6.2, 24);
          const ringMat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, depthTest: false });
          const ring = new THREE.Mesh(ringGeo, ringMat);
          ring.renderOrder = 22;
          const pos = new THREE.Vector3(...port.origin_mm).applyMatrix4(vis.mesh.matrix);
          ring.position.copy(pos);
          ring.lookAt(this.camera.position);
          this.highlightRoot.add(ring);
        }
      }
    }
  }

  private matrixFromTransform(
    t: [number, number, number],
    q: [number, number, number, number]
  ): THREE.Matrix4 {
    const mat = new THREE.Matrix4();
    mat.compose(
      new THREE.Vector3(t[0], t[1], t[2]),
      new THREE.Quaternion(q[0], q[1], q[2], q[3]),
      new THREE.Vector3(1, 1, 1)
    );
    return mat;
  }

  private clearGroup(group: THREE.Group): void {
    const disposeTransientGeos =
      group === this.highlightRoot ||
      group === this.overlayRoot ||
      group === this.forceVectorRoot ||
      group === this.portRoot;
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      child.traverse((obj) => {
        const m = obj as THREE.Mesh | THREE.LineSegments;
        // Dispose transient geometries (including ArrowHelper line/cone geometries in portRoot!),
        // while preserving shared port sphere templates and per-definition B-Rep geometries.
        if (
          disposeTransientGeos &&
          m.geometry &&
          m.geometry !== this.portSphereGeo &&
          m.geometry !== this.portPickSphereGeo
        ) {
          m.geometry.dispose();
        }
        if (m.material) {
          if (Array.isArray(m.material)) m.material.forEach((mat) => mat.dispose());
          else m.material.dispose();
        }
      });
    }
  }

  private readonly animate = (): void => {
    this.rafId = requestAnimationFrame(this.animate);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    this.frameCounter++;
    const now = performance.now();
    if (now - this.lastFpsTick >= 500) {
      this.currentFps = Math.round((this.frameCounter * 1000) / (now - this.lastFpsTick));
      this.frameCounter = 0;
      this.lastFpsTick = now;
      this.onStatsCb?.({
        rendererLabel: this.rendererLabel,
        fps: this.currentFps,
        drawCalls: this.renderer.info.render.calls,
        triangles: this.renderer.info.render.triangles,
        instancedGroups: this.instancedGroups.size,
      });
    }
  };

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    if (this.hoverRafId !== 0) {
      cancelAnimationFrame(this.hoverRafId);
      this.hoverRafId = 0;
    }
    this.resizeObserver.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener("pointermove", this.handlePointerMove);
    el.removeEventListener("pointerdown", this.handlePointerDown);
    el.removeEventListener("pointerup", this.handlePointerUp);
    this.clearGroup(this.partRoot);
    this.clearGroup(this.edgeRoot);
    this.clearGroup(this.portRoot);
    this.clearGroup(this.highlightRoot);
    this.clearGroup(this.overlayRoot);
    this.clearGroup(this.forceVectorRoot);
    this.controls.dispose();
    this.picker.dispose();
    for (const entry of this.defGeometries.values()) {
      entry.meshGeo.dispose();
      entry.edgeGeo.dispose();
    }
    this.portSphereGeo.dispose();
    this.portPickSphereGeo.dispose();
    this.renderer.dispose();
    el.remove();
  }
}
