/**
 * Zero-copy binary decoder for ASMK v1 Shared Memory / Binary Stream packets.
 * Byte-for-byte identical to Python `shm_stream.py`, C++ `shm_writer.cpp`, and Rust `shm.rs`.
 */

export interface DecodedPickingMesh {
  definitionId: string;
  vertexCount: number;
  indexCount: number;
  edgeVertexCount: number;
  positions: Float32Array;
  normals: Float32Array;
  faceIds: Uint32Array;
  indices: Uint32Array;
  edgePositions: Float32Array;
  edgeIds: Uint32Array;
}

export interface DecodedMeshBundle {
  revision: number;
  totalBytes: number;
  meshes: Map<string, DecodedPickingMesh>;
}

export interface DecodedInstancePose {
  instanceId: string;
  visible: boolean;
  fixed: boolean;
  instanced: boolean;
  translation: [number, number, number];
  quaternion: [number, number, number, number];
}

export interface DecodedPoseStream {
  revision: number;
  totalBytes: number;
  timestampMs: number;
  poses: Map<string, DecodedInstancePose>;
}

const HEADER_BYTES = 32;
const textDecoder = new TextDecoder("utf-8");

function pad4(n: number): number {
  return (4 - (n % 4)) % 4;
}

function checkMagic(view: DataView): void {
  const m0 = view.getUint8(0);
  const m1 = view.getUint8(1);
  const m2 = view.getUint8(2);
  const m3 = view.getUint8(3);
  if (m0 !== 0x41 || m1 !== 0x53 || m2 !== 0x4d || m3 !== 0x4b) {
    throw new Error(`Invalid ASMK magic: ${m0},${m1},${m2},${m3}`);
  }
}

export function decodeMeshBundle(buffer: ArrayBuffer): DecodedMeshBundle {
  if (buffer.byteLength < HEADER_BYTES) {
    return { revision: 0, totalBytes: 0, meshes: new Map() };
  }
  const view = new DataView(buffer);
  checkMagic(view);

  const version = view.getUint32(4, true);
  const kind = view.getUint32(8, true);
  if (version !== 1 || kind !== 1) {
    throw new Error(`Unexpected ASMK mesh header version=${version} kind=${kind}`);
  }

  const revision = view.getUint32(12, true);
  const meshCount = view.getUint32(16, true);
  const totalBytes = view.getUint32(20, true);
  const commitSeq = view.getUint32(28, true);
  if ((commitSeq & 1) !== 0) {
    throw new Error(`Torn ASMK mesh packet detected (odd commitSeq=${commitSeq})`);
  }
  if (totalBytes < HEADER_BYTES || totalBytes > buffer.byteLength) {
    throw new Error(`Truncated ASMK mesh packet: totalBytes=${totalBytes}, byteLength=${buffer.byteLength}`);
  }

  let offset = HEADER_BYTES;
  const meshes = new Map<string, DecodedPickingMesh>();

  for (let i = 0; i < meshCount; i++) {
    const idLen = view.getUint32(offset, true);
    const vertexCount = view.getUint32(offset + 4, true);
    const indexCount = view.getUint32(offset + 8, true);
    const edgeVertexCount = view.getUint32(offset + 12, true);
    offset += 16;

    const definitionId = textDecoder.decode(new Uint8Array(buffer, offset, idLen));
    offset += idLen + pad4(idLen);

    // Zero-copy TypedArray views straight over the 4-byte-aligned ArrayBuffer!
    const positions = new Float32Array(buffer, offset, vertexCount * 3);
    offset += vertexCount * 3 * 4;

    const normals = new Float32Array(buffer, offset, vertexCount * 3);
    offset += vertexCount * 3 * 4;

    const faceIds = new Uint32Array(buffer, offset, vertexCount);
    offset += vertexCount * 4;

    const indices = new Uint32Array(buffer, offset, indexCount);
    offset += indexCount * 4;

    const edgePositions = new Float32Array(buffer, offset, edgeVertexCount * 3);
    offset += edgeVertexCount * 3 * 4;

    const edgeIds = new Uint32Array(buffer, offset, edgeVertexCount);
    offset += edgeVertexCount * 4;

    meshes.set(definitionId, {
      definitionId,
      vertexCount,
      indexCount,
      edgeVertexCount,
      positions,
      normals,
      faceIds,
      indices,
      edgePositions,
      edgeIds,
    });
  }

  return { revision, totalBytes, meshes };
}

export function decodePoseStream(buffer: ArrayBuffer): DecodedPoseStream {
  if (buffer.byteLength < HEADER_BYTES) {
    return { revision: 0, totalBytes: 0, timestampMs: 0, poses: new Map() };
  }
  const view = new DataView(buffer);
  checkMagic(view);

  const version = view.getUint32(4, true);
  const kind = view.getUint32(8, true);
  if (version !== 1 || kind !== 2) {
    throw new Error(`Unexpected ASMK pose header version=${version} kind=${kind}`);
  }

  const revision = view.getUint32(12, true);
  const count = view.getUint32(16, true);
  const totalBytes = view.getUint32(20, true);
  const timestampMs = view.getUint32(24, true);
  const commitSeq = view.getUint32(28, true);
  if ((commitSeq & 1) !== 0) {
    throw new Error(`Torn ASMK pose packet detected (odd commitSeq=${commitSeq})`);
  }
  if (totalBytes < HEADER_BYTES || totalBytes > buffer.byteLength) {
    throw new Error(`Truncated ASMK pose packet: totalBytes=${totalBytes}, byteLength=${buffer.byteLength}`);
  }

  let offset = HEADER_BYTES;
  const poses = new Map<string, DecodedInstancePose>();

  for (let i = 0; i < count; i++) {
    const idLen = view.getUint32(offset, true);
    const flags = view.getUint32(offset + 4, true);
    offset += 8;

    const instanceId = textDecoder.decode(new Uint8Array(buffer, offset, idLen));
    offset += idLen + pad4(idLen);

    const tx = view.getFloat32(offset, true);
    const ty = view.getFloat32(offset + 4, true);
    const tz = view.getFloat32(offset + 8, true);
    const qx = view.getFloat32(offset + 12, true);
    const qy = view.getFloat32(offset + 16, true);
    const qz = view.getFloat32(offset + 20, true);
    const qw = view.getFloat32(offset + 24, true);
    offset += 28;

    poses.set(instanceId, {
      instanceId,
      visible: (flags & 1) !== 0,
      fixed: (flags & 2) !== 0,
      instanced: (flags & 4) !== 0,
      translation: [tx, ty, tz],
      quaternion: [qx, qy, qz, qw],
    });
  }

  return { revision, totalBytes, timestampMs, poses };
}
