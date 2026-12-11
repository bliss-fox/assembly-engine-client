/**
 * GPU Offscreen ID-Buffer Picker — Microsecond Exact B-Rep Face / Edge / Port Topological Picking.
 *
 * Encodes 24-bit integer topology IDs directly in GPU shaders:
 *   bits [23..15] (9 bits)  -> instanceSlot (1..511)
 *   bits [14..13] (2 bits)  -> targetKind   (1 = B-Rep Face, 2 = B-Rep Edge, 3 = Port Anchor)
 *   bits [12..0]  (13 bits) -> brepId       (1..8191: OCCT face_id, edge_id, or port index)
 *
 * Zero CPU triangle raycasting and zero cross-process IPC latency!
 */

import * as THREE from "three";
import type { PickedTarget } from "../types/engine";

export const KIND_FACE = 1;
export const KIND_EDGE = 2;
export const KIND_PORT = 3;

const FACE_PICK_VERT = /* glsl */ `
attribute float aBrepId;
uniform float uInstanceSlot;
uniform float uTargetKind;
varying vec3 vEncodedColor;

vec3 encode24(float slot, float kind, float bid) {
  float code = floor(slot + 0.5) * 32768.0 + floor(kind + 0.5) * 8192.0 + floor(bid + 0.5);
  float r = floor(code / 65536.0);
  float rem = code - r * 65536.0;
  float g = floor(rem / 256.0);
  float b = rem - g * 256.0;
  return vec3(r, g, b) / 255.0;
}

void main() {
  vEncodedColor = encode24(uInstanceSlot, uTargetKind, aBrepId);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const PICK_FRAG = /* glsl */ `
varying vec3 vEncodedColor;
void main() {
  gl_FragColor = vec4(vEncodedColor, 1.0);
}
`;

const UNIFORM_PICK_VERT = /* glsl */ `
uniform float uInstanceSlot;
uniform float uTargetKind;
uniform float uBrepId;
varying vec3 vEncodedColor;

vec3 encode24(float slot, float kind, float bid) {
  float code = floor(slot + 0.5) * 32768.0 + floor(kind + 0.5) * 8192.0 + floor(bid + 0.5);
  float r = floor(code / 65536.0);
  float rem = code - r * 65536.0;
  float g = floor(rem / 256.0);
  float b = rem - g * 256.0;
  return vec3(r, g, b) / 255.0;
}

void main() {
  vEncodedColor = encode24(uInstanceSlot, uTargetKind, uBrepId);
  #ifdef USE_INSTANCING
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  #else
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  #endif
}
`;

export interface SlotRecord {
  instanceId: string;
  definitionId: string;
  portUuids: string[];
}

export class IdBufferPicker {
  private readonly target: THREE.WebGLRenderTarget;
  private readonly pickScene: THREE.Scene;
  private readonly pixelBuf = new Uint8Array(4);
  private readonly slotTable = new Map<number, SlotRecord>();
  private dirty = true;

  constructor(width = 1, height = 1) {
    this.target = new THREE.WebGLRenderTarget(Math.max(1, width), Math.max(1, height), {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
      stencilBuffer: false,
    });
    this.pickScene = new THREE.Scene();
    this.pickScene.background = new THREE.Color(0x000000);
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (this.target.width !== w || this.target.height !== h) {
      this.target.setSize(w, h);
      this.dirty = true;
    }
  }

  markDirty(): void {
    this.dirty = true;
  }

  clear(): void {
    while (this.pickScene.children.length > 0) {
      const child = this.pickScene.children[0];
      this.pickScene.remove(child);
      const mesh = child as THREE.Mesh | THREE.LineSegments;
      if (mesh.material) {
        if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose());
        else mesh.material.dispose();
      }
    }
    this.slotTable.clear();
    this.dirty = true;
  }

  registerSlot(slot: number, record: SlotRecord): void {
    this.slotTable.set(slot, record);
  }

  addFacePickMesh(
    geometry: THREE.BufferGeometry,
    slot: number,
    matrixWorld: THREE.Matrix4
  ): THREE.Mesh {
    const mat = new THREE.ShaderMaterial({
      vertexShader: FACE_PICK_VERT,
      fragmentShader: PICK_FRAG,
      uniforms: {
        uInstanceSlot: { value: slot },
        uTargetKind: { value: KIND_FACE },
      },
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geometry, mat);
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(matrixWorld);
    mesh.matrixWorld.copy(matrixWorld);
    this.pickScene.add(mesh);
    this.dirty = true;
    return mesh;
  }

  addEdgePickLines(
    edgeGeometry: THREE.BufferGeometry,
    slot: number,
    matrixWorld: THREE.Matrix4
  ): THREE.LineSegments {
    const mat = new THREE.ShaderMaterial({
      vertexShader: FACE_PICK_VERT,
      fragmentShader: PICK_FRAG,
      uniforms: {
        uInstanceSlot: { value: slot },
        uTargetKind: { value: KIND_EDGE },
      },
      depthTest: true,
    });
    const lines = new THREE.LineSegments(edgeGeometry, mat);
    lines.matrixAutoUpdate = false;
    lines.matrix.copy(matrixWorld);
    lines.matrixWorld.copy(matrixWorld);
    this.pickScene.add(lines);
    this.dirty = true;
    return lines;
  }

  addPortPickGlyph(
    sphereGeometry: THREE.BufferGeometry,
    slot: number,
    portIndex1Based: number,
    matrixWorld: THREE.Matrix4
  ): THREE.Mesh {
    const mat = new THREE.ShaderMaterial({
      vertexShader: UNIFORM_PICK_VERT,
      fragmentShader: PICK_FRAG,
      uniforms: {
        uInstanceSlot: { value: slot },
        uTargetKind: { value: KIND_PORT },
        uBrepId: { value: portIndex1Based },
      },
      depthTest: false,
    });
    const mesh = new THREE.Mesh(sphereGeometry, mat);
    mesh.renderOrder = 20;
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(matrixWorld);
    mesh.matrixWorld.copy(matrixWorld);
    this.pickScene.add(mesh);
    this.dirty = true;
    return mesh;
  }

  pickAtCssCoords(
    renderer: THREE.WebGLRenderer,
    camera: THREE.Camera,
    cssX: number,
    cssY: number,
    viewportWidth: number,
    viewportHeight: number
  ): PickedTarget {
    const t0 = performance.now();
    if (this.dirty) {
      const prevTarget = renderer.getRenderTarget();
      const prevTone = renderer.toneMapping;
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.setRenderTarget(this.target);
      renderer.clear(true, true, false);
      renderer.render(this.pickScene, camera);
      renderer.setRenderTarget(prevTarget);
      renderer.toneMapping = prevTone;
      this.dirty = false;
    }

    const px = Math.min(
      this.target.width - 1,
      Math.max(0, Math.floor((cssX / Math.max(1, viewportWidth)) * this.target.width))
    );
    const py = Math.min(
      this.target.height - 1,
      Math.max(0, Math.floor(((viewportHeight - cssY) / Math.max(1, viewportHeight)) * this.target.height))
    );

    renderer.readRenderTargetPixels(this.target, px, py, 1, 1, this.pixelBuf);
    const pickTimeUs = Math.round((performance.now() - t0) * 1000);

    const code = (this.pixelBuf[0] << 16) | (this.pixelBuf[1] << 8) | this.pixelBuf[2];
    if (code === 0) {
      return {
        kind: "none",
        instanceId: null,
        definitionId: null,
        brepId: 0,
        portUuid: null,
        pickTimeUs,
      };
    }

    const slot = (code >> 15) & 0x1ff;
    const kindCode = (code >> 13) & 0x03;
    const brepId = code & 0x1fff;
    const rec = this.slotTable.get(slot);
    if (!rec) {
      return {
        kind: "none",
        instanceId: null,
        definitionId: null,
        brepId: 0,
        portUuid: null,
        pickTimeUs,
      };
    }

    if (kindCode === KIND_PORT) {
      return {
        kind: "port",
        instanceId: rec.instanceId,
        definitionId: rec.definitionId,
        brepId,
        portUuid: rec.portUuids[brepId - 1] ?? null,
        pickTimeUs,
      };
    }
    if (kindCode === KIND_EDGE) {
      return {
        kind: "edge",
        instanceId: rec.instanceId,
        definitionId: rec.definitionId,
        brepId,
        portUuid: null,
        pickTimeUs,
      };
    }
    return {
      kind: "face",
      instanceId: rec.instanceId,
      definitionId: rec.definitionId,
      brepId,
      portUuid: null,
      pickTimeUs,
    };
  }

  dispose(): void {
    this.clear();
    this.target.dispose();
  }
}
