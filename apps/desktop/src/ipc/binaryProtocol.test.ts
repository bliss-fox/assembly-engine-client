import assert from "node:assert/strict";
import test from "node:test";
import { decodeMeshBundle, decodePoseStream } from "./binaryProtocol.ts";
import {
  KIND_EDGE,
  KIND_FACE,
  KIND_PORT,
  MAX_BREP_ID,
  MAX_SLOT,
  decodeRgbaBytesToId32,
  encodeId32ToRgbaBytes,
} from "../viewport/IdBufferPicker.ts";

function buildPosePacket(opts: {
  revision?: number;
  commitSeq?: number;
  truncateTo?: number;
}): ArrayBuffer {
  const idBytes = new TextEncoder().encode("inst-gantry-bridge");
  const pad = (4 - (idBytes.length % 4)) % 4;
  const totalBytes = 32 + 8 + idBytes.length + pad + 28;
  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  // Header
  u8.set([0x41, 0x53, 0x4d, 0x4b], 0); // "ASMK"
  dv.setUint32(4, 1, true); // version
  dv.setUint32(8, 2, true); // kind = pose
  dv.setUint32(12, opts.revision ?? 5, true);
  dv.setUint32(16, 1, true); // count
  dv.setUint32(20, totalBytes, true);
  dv.setUint32(24, 1234, true); // timestamp_ms
  dv.setUint32(28, opts.commitSeq ?? 10, true); // Seqlock even commit_seq

  // Entry
  let off = 32;
  dv.setUint32(off, idBytes.length, true);
  dv.setUint32(off + 4, 1 | 4, true); // visible + instanced
  off += 8;
  u8.set(idBytes, off);
  off += idBytes.length + pad;
  dv.setFloat32(off + 0, 45.5, true);
  dv.setFloat32(off + 4, -12.25, true);
  dv.setFloat32(off + 8, 26.0, true);
  dv.setFloat32(off + 12, 0.0, true);
  dv.setFloat32(off + 16, 0.0, true);
  dv.setFloat32(off + 20, 0.0, true);
  dv.setFloat32(off + 24, 1.0, true);

  return opts.truncateTo !== undefined ? buf.slice(0, opts.truncateTo) : buf;
}

function buildMeshPacket(commitSeq = 4): ArrayBuffer {
  const idBytes = new TextEncoder().encode("def-plate");
  const pad = (4 - (idBytes.length % 4)) % 4;
  const vCnt = 3;
  const iCnt = 3;
  const eCnt = 2;
  const totalBytes = 32 + 16 + idBytes.length + pad + vCnt * 28 + iCnt * 4 + eCnt * 16;
  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  u8.set([0x41, 0x53, 0x4d, 0x4b], 0);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, 1, true); // mesh
  dv.setUint32(12, 2, true);
  dv.setUint32(16, 1, true);
  dv.setUint32(20, totalBytes, true);
  dv.setUint32(24, 0, true);
  dv.setUint32(28, commitSeq, true);

  let off = 32;
  dv.setUint32(off + 0, idBytes.length, true);
  dv.setUint32(off + 4, vCnt, true);
  dv.setUint32(off + 8, iCnt, true);
  dv.setUint32(off + 12, eCnt, true);
  off += 16;
  u8.set(idBytes, off);
  off += idBytes.length + pad;

  const pos = new Float32Array(buf, off, vCnt * 3);
  pos.set([0, 0, 0, 10, 0, 0, 0, 10, 0]);
  off += vCnt * 12;
  const nrm = new Float32Array(buf, off, vCnt * 3);
  nrm.set([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  off += vCnt * 12;
  const fids = new Uint32Array(buf, off, vCnt);
  fids.set([7, 7, 7]);
  off += vCnt * 4;
  const idxs = new Uint32Array(buf, off, iCnt);
  idxs.set([0, 1, 2]);
  off += iCnt * 4;
  const epos = new Float32Array(buf, off, eCnt * 3);
  epos.set([0, 0, 0, 10, 0, 0]);
  off += eCnt * 12;
  const eids = new Uint32Array(buf, off, eCnt);
  eids.set([15, 15]);

  return buf;
}

test("ASMK v1 pose stream decodes committed packet and rejects torn/truncated buffers", () => {
  const valid = decodePoseStream(buildPosePacket({ revision: 9, commitSeq: 18 }));
  assert.equal(valid.revision, 9);
  const rec = valid.poses.get("inst-gantry-bridge");
  assert.ok(rec);
  assert.equal(rec.visible, true);
  assert.equal(rec.fixed, false);
  assert.equal(rec.instanced, true);
  assert.deepEqual(rec.translation, [45.5, -12.25, 26.0]);

  assert.throws(
    () => decodePoseStream(buildPosePacket({ commitSeq: 17 })),
    /Torn ASMK pose packet/
  );
  assert.throws(
    () => decodePoseStream(buildPosePacket({ truncateTo: 48 })),
    /Truncated ASMK pose packet/
  );
});

test("ASMK v1 mesh bundle zero-copy views & Seqlock torn check", () => {
  const decoded = decodeMeshBundle(buildMeshPacket(4));
  assert.equal(decoded.revision, 2);
  const m = decoded.meshes.get("def-plate");
  assert.ok(m);
  assert.equal(m.vertexCount, 3);
  assert.deepEqual(Array.from(m.faceIds), [7, 7, 7]);
  assert.deepEqual(Array.from(m.edgeIds), [15, 15]);

  assert.throws(() => decodeMeshBundle(buildMeshPacket(3)), /Torn ASMK mesh packet/);
});

test("32-bit RGBA ID-Buffer encoding handles full 4095 slots x 262143 brepIds without bit collision", () => {
  const cases: Array<[number, number, number]> = [
    [1, KIND_FACE, 1],
    [512, KIND_EDGE, 9000], // exceeds old 9-bit/13-bit 24-bit limits!
    [MAX_SLOT, KIND_PORT, MAX_BREP_ID],
    [2048, KIND_FACE, 131071],
  ];
  for (const [slot, kind, brepId] of cases) {
    const [r, g, b, a] = encodeId32ToRgbaBytes(slot, kind, brepId);
    // Simulate GPU RGBA8 float normalization roundtrip (v / 255.0 -> round(v * 255.0))
    const rtR = Math.round((r / 255.0) * 255.0);
    const rtG = Math.round((g / 255.0) * 255.0);
    const rtB = Math.round((b / 255.0) * 255.0);
    const rtA = Math.round((a / 255.0) * 255.0);
    const dec = decodeRgbaBytesToId32(rtR, rtG, rtB, rtA);
    assert.equal(dec.slot, slot);
    assert.equal(dec.kindCode, kind);
    assert.equal(dec.brepId, brepId);
  }
});
