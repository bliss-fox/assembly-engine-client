/**
 * GPU Offscreen 32-bit ID-Buffer Picker — WebGL2 GLSL3 `flat` Exact B-Rep Face / Edge / Port Picking.
 *
 * Encodes 32-bit integer topology IDs across RGBA8 with `NoBlending` & `flat` interpolation (zero interpolation drift!):
 *   bits [31..20] (12 bits) -> instanceSlot (1..4095)
 *   bits [19..18] (2 bits)  -> targetKind   (1 = B-Rep Face, 2 = B-Rep Edge, 3 = Port Anchor)
 *   bits [17..0]  (18 bits) -> brepId       (1..262143: OCCT face_id, edge_id, or port index)
 *
 * Face pick meshes apply positive `polygonOffset` so coplanar B-Rep edge pick lines never Z-fight!
 */

import * as THREE from "three";
import type { PickedTarget } from "../types/engine";

export const KIND_FACE = 1;
export const KIND_EDGE = 2;
export const KIND_PORT = 3;

export const MAX_SLOT = 4095;
export const MAX_BREP_ID = 262143;

export function encodeId32ToRgbaBytes(slot: number, kind: number, brepId: number): [number, number, number, number] {
  const s = Math.max(0, Math.min(MAX_SLOT, Math.trunc(slot))) >>> 0;
  const k = (Math.trunc(kind) & 3) >>> 0;
  const b = Math.max(0, Math.min(MAX_BREP_ID, Math.trunc(brepId))) >>> 0;
  const code = (((s << 20) >>> 0) | ((k << 18) >>> 0) | b) >>> 0;
  return [(code >>> 24) & 0xff, (code >>> 16) & 0xff, (code >>> 8) & 0xff, code & 0xff];
}

export function decodeRgbaBytesToId32(r: number, g: number, b: number, a: number): {
  code: number;
  slot: number;
  kindCode: number;
  brepId: number;
} {
  const code = ((((r & 0xff) << 24) >>> 0) | ((g & 0xff) << 16) | ((b & 0xff) << 8) | (a & 0xff)) >>> 0;
  return {
    code,
    slot: (code >>> 20) & 0xfff,
    kindCode: (code >>> 18) & 0x03,
    brepId: code & 0x3ffff,
  };
}

const FACE_PICK_VERT_GLSL3 = /* glsl */ `
in float aBrepId;
uniform uint uInstanceSlot;
uniform uint uTargetKind;
flat out vec4 vEncodedRgba;

vec4 encode32(uint slot, uint kind, uint bid) {
  uint s = min(slot, 4095u);
  uint k = kind & 3u;
  uint b = min(bid, 262143u);
  uint code = (s << 20u) | (k << 18u) | b;
  float r = float((code >> 24u) & 255u) / 255.0;
  float g = float((code >> 16u) & 255u) / 255.0;
  float bl = float((code >> 8u) & 255u) / 255.0;
  float a = float(code & 255u) / 255.0;
  return vec4(r, g, bl, a);
}

void main() {
  uint bid = uint(max(0.0, floor(aBrepId + 0.5)));
  vEncodedRgba = encode32(uInstanceSlot, uTargetKind, bid);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const UNIFORM_PICK_VERT_GLSL3 = /* glsl */ `
uniform uint uInstanceSlot;
uniform uint uTargetKind;
uniform uint uBrepId;
flat out vec4 vEncodedRgba;

vec4 encode32(uint slot, uint kind, uint bid) {
  uint s = min(slot, 4095u);
  uint k = kind & 3u;
  uint b = min(bid, 262143u);
  uint code = (s << 20u) | (k << 18u) | b;
  float r = float((code >> 24u) & 255u) / 255.0;
  float g = float((code >> 16u) & 255u) / 255.0;
  float bl = float((code >> 8u) & 255u) / 255.0;
  float a = float(code & 255u) / 255.0;
  return vec4(r, g, bl, a);
}

void main() {
  vEncodedRgba = encode32(uInstanceSlot, uTargetKind, uBrepId);
  #ifdef USE_INSTANCING
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  #else
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  #endif
}
`;

const PICK_FRAG_GLSL3 = /* glsl */ `
precision highp float;
flat in vec4 vEncodedRgba;
out vec4 fragColor;
void main() {
  fragColor = vEncodedRgba;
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
      colorSpace: THREE.NoColorSpace,
      depthBuffer: true,
      stencilBuffer: false,
    });
    this.pickScene = new THREE.Scene();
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
    if (slot < 1 || slot > MAX_SLOT) {
      console.warn(`IdBufferPicker slot ${slot} exceeds 12-bit limit (${MAX_SLOT})`);
      return;
    }
    this.slotTable.set(slot, record);
  }

  addFacePickMesh(
    geometry: THREE.BufferGeometry,
    slot: number,
    matrixWorld: THREE.Matrix4
  ): THREE.Mesh {
    const mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FACE_PICK_VERT_GLSL3,
      fragmentShader: PICK_FRAG_GLSL3,
      uniforms: {
        uInstanceSlot: { value: Math.min(slot, MAX_SLOT) },
        uTargetKind: { value: KIND_FACE },
      },
      blending: THREE.NoBlending,
      side: THREE.DoubleSide,
      // Push faces slightly back in depth buffer so B-Rep edge lines sit crisply in front with zero Z-fighting!
      polygonOffset: true,
      polygonOffsetFactor: 2,
      polygonOffsetUnits: 2,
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
      glslVersion: THREE.GLSL3,
      vertexShader: FACE_PICK_VERT_GLSL3,
      fragmentShader: PICK_FRAG_GLSL3,
      uniforms: {
        uInstanceSlot: { value: Math.min(slot, MAX_SLOT) },
        uTargetKind: { value: KIND_EDGE },
      },
      blending: THREE.NoBlending,
      depthTest: true,
    });
    const lines = new THREE.LineSegments(edgeGeometry, mat);
    lines.renderOrder = 5;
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
      glslVersion: THREE.GLSL3,
      vertexShader: UNIFORM_PICK_VERT_GLSL3,
      fragmentShader: PICK_FRAG_GLSL3,
      uniforms: {
        uInstanceSlot: { value: Math.min(slot, MAX_SLOT) },
        uTargetKind: { value: KIND_PORT },
        uBrepId: { value: Math.min(portIndex1Based, MAX_BREP_ID) },
      },
      blending: THREE.NoBlending,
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
      const prevClearColor = new THREE.Color();
      renderer.getClearColor(prevClearColor);
      const prevClearAlpha = renderer.getClearAlpha();

      renderer.toneMapping = THREE.NoToneMapping;
      renderer.setRenderTarget(this.target);
      renderer.setClearColor(0x000000, 0);
      renderer.clear(true, true, false);
      renderer.render(this.pickScene, camera);

      renderer.setClearColor(prevClearColor, prevClearAlpha);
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

    // Unsigned 32-bit reconstruction across R, G, B, A bytes
    const { code, slot, kindCode, brepId } = decodeRgbaBytesToId32(
      this.pixelBuf[0],
      this.pixelBuf[1],
      this.pixelBuf[2],
      this.pixelBuf[3]
    );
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
