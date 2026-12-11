"""Zero-copy Windows Shared Memory (`mmap`) binary mesh & ~5KB per-frame pose stream protocol (`ASMK` v1).

All typed numeric arrays are strictly 4-byte aligned so TypeScript (`Float32Array`/`Uint32Array`),
Rust (`bytemuck`/slices), and C++20 can map buffers directly with zero copy or JSON overhead.

Synchronization:
- Header word #7 (bytes 28..32) carries a Seqlock `commit_seq`:
    * Odd value  -> writer is actively updating shared memory (reader retries);
    * Even value -> consistent committed snapshot.
- Dynamic growth allocates a new generation-suffixed Windows SHM tag (`_g2`, `_g3`, ...)
  instead of reopening the same tag name (Windows preserves the old section size while any reader
  still holds a handle to the previous mapping).
"""

from __future__ import annotations

import mmap
import struct
import time
from typing import Any

import numpy as np

from ..domain.scene_graph import PartInstance
from ..kernel.occt_backend import VisualPickingMesh

ASMK_MAGIC = b"ASMK"
ASMK_VERSION = 1
PACKET_KIND_MESH = 1
PACKET_KIND_POSE = 2
HEADER_STRUCT = struct.Struct("<4sIIIIIII")
SEQ_OFFSET = 28
SEQ_STRUCT = struct.Struct("<I")
MESH_ENTRY_STRUCT = struct.Struct("<IIII")
POSE_ENTRY_HEADER = struct.Struct("<II")
POSE_DATA_STRUCT = struct.Struct("<7f")
MAX_ASMK_PACKET_BYTES = 128 * 1024 * 1024  # 128 MB hard safety ceiling (matches Rust shm.rs)


def _pad4(n: int) -> int:
    return (4 - (n % 4)) % 4


def encode_mesh_bundle(
    meshes: dict[str, VisualPickingMesh],
    *,
    revision: int,
) -> bytes:
    """Pack all part VisualPickingMeshes (positions, normals, face_ids, indices, edges, edge_ids) into ASMK binary."""
    chunks: list[bytes] = []
    body_size = 0
    ordered_ids = sorted(meshes.keys())

    for def_id in ordered_ids:
        mesh = meshes[def_id]
        id_bytes = def_id.encode("utf-8")
        pad = _pad4(len(id_bytes))

        pos = np.ascontiguousarray(mesh.positions, dtype="<f4")
        nrm = np.ascontiguousarray(mesh.normals, dtype="<f4")
        fids = np.ascontiguousarray(mesh.face_ids, dtype="<u4")
        idxs = np.ascontiguousarray(mesh.indices, dtype="<u4")
        epos = np.ascontiguousarray(mesh.edge_positions, dtype="<f4")
        eids = np.ascontiguousarray(mesh.edge_ids, dtype="<u4")

        entry_hdr = MESH_ENTRY_STRUCT.pack(
            len(id_bytes),
            int(pos.shape[0]),
            int(idxs.shape[0]),
            int(epos.shape[0]),
        )
        part_chunks = [
            entry_hdr,
            id_bytes,
            b"\x00" * pad,
            pos.tobytes(),
            nrm.tobytes(),
            fids.tobytes(),
            idxs.tobytes(),
            epos.tobytes(),
            eids.tobytes(),
        ]
        for c in part_chunks:
            body_size += len(c)
            chunks.append(c)

    total_bytes = HEADER_STRUCT.size + body_size
    commit_seq = (int(revision) * 2) & 0xFFFFFFFF
    header = HEADER_STRUCT.pack(
        ASMK_MAGIC,
        ASMK_VERSION,
        PACKET_KIND_MESH,
        int(revision),
        len(ordered_ids),
        total_bytes,
        0,
        commit_seq,
    )
    return header + b"".join(chunks)


def decode_mesh_bundle(buf: bytes | memoryview) -> tuple[int, dict[str, VisualPickingMesh]]:
    """Decode an ASMK mesh bundle back into revision + VisualPickingMesh dict."""
    mv = memoryview(buf)
    if len(mv) < HEADER_STRUCT.size:
        raise ValueError(f"Truncated ASMK mesh buffer: {len(mv)} < {HEADER_STRUCT.size}")
    magic, version, kind, revision, mesh_count, total_bytes, _, commit_seq = HEADER_STRUCT.unpack_from(mv, 0)
    if magic != ASMK_MAGIC or version != ASMK_VERSION or kind != PACKET_KIND_MESH:
        raise ValueError(f"Invalid ASMK mesh header: magic={magic!r}, version={version}, kind={kind}")
    if (commit_seq & 1) != 0:
        raise ValueError(f"Torn ASMK mesh packet detected (odd commit_seq={commit_seq})")
    if total_bytes < HEADER_STRUCT.size or total_bytes > len(mv):
        raise ValueError(f"Truncated ASMK mesh payload: total_bytes={total_bytes}, available={len(mv)}")

    offset = HEADER_STRUCT.size
    result: dict[str, VisualPickingMesh] = {}
    for _ in range(mesh_count):
        if offset + MESH_ENTRY_STRUCT.size > total_bytes:
            raise ValueError("Corrupt ASMK mesh entry header (out of bounds)")
        id_len, v_cnt, i_cnt, e_cnt = MESH_ENTRY_STRUCT.unpack_from(mv, offset)
        offset += MESH_ENTRY_STRUCT.size
        pad = _pad4(id_len)
        entry_end = offset + id_len + pad + (v_cnt * 28) + (i_cnt * 4) + (e_cnt * 16)
        if entry_end > total_bytes:
            raise ValueError("Corrupt ASMK mesh entry payload (out of bounds)")
        def_id = bytes(mv[offset : offset + id_len]).decode("utf-8")
        offset += id_len + pad

        pos_bytes = v_cnt * 3 * 4
        positions = np.frombuffer(mv[offset : offset + pos_bytes], dtype="<f4").reshape((v_cnt, 3)).copy()
        offset += pos_bytes

        normals = np.frombuffer(mv[offset : offset + pos_bytes], dtype="<f4").reshape((v_cnt, 3)).copy()
        offset += pos_bytes

        fid_bytes = v_cnt * 4
        face_ids = np.frombuffer(mv[offset : offset + fid_bytes], dtype="<u4").copy()
        offset += fid_bytes

        idx_bytes = i_cnt * 4
        indices = np.frombuffer(mv[offset : offset + idx_bytes], dtype="<u4").copy()
        offset += idx_bytes

        epos_bytes = e_cnt * 3 * 4
        edge_positions = np.frombuffer(mv[offset : offset + epos_bytes], dtype="<f4").reshape((e_cnt, 3)).copy()
        offset += epos_bytes

        eid_bytes = e_cnt * 4
        edge_ids = np.frombuffer(mv[offset : offset + eid_bytes], dtype="<u4").copy()
        offset += eid_bytes

        result[def_id] = VisualPickingMesh(
            positions=positions,
            normals=normals,
            indices=indices,
            face_ids=face_ids,
            edge_positions=edge_positions,
            edge_ids=edge_ids,
        )
    return revision, result


def encode_pose_stream(
    instances: dict[str, PartInstance],
    *,
    revision: int,
    pose_overrides: dict[str, Any] | None = None,
) -> bytes:
    """Pack per-frame rigid-body transforms into compact ~5KB ASMK pose stream packet."""
    chunks: list[bytes] = []
    body_size = 0
    ordered_ids = sorted(instances.keys())
    overrides = pose_overrides or {}

    for inst_id in ordered_ids:
        inst = instances[inst_id]
        id_bytes = inst_id.encode("utf-8")
        pad = _pad4(len(id_bytes))
        flags = (1 if inst.visible else 0) | (2 if inst.fixed else 0) | (4 if inst.instancing_group_id else 0)
        tf = overrides.get(inst_id, inst.transform)
        tx, ty, tz = tf.translation_mm
        qx, qy, qz, qw = tf.quaternion_xyzw

        entry = (
            POSE_ENTRY_HEADER.pack(len(id_bytes), flags)
            + id_bytes
            + (b"\x00" * pad)
            + POSE_DATA_STRUCT.pack(tx, ty, tz, qx, qy, qz, qw)
        )
        body_size += len(entry)
        chunks.append(entry)

    total_bytes = HEADER_STRUCT.size + body_size
    ts_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF
    commit_seq = (int(revision) * 2) & 0xFFFFFFFF
    header = HEADER_STRUCT.pack(
        ASMK_MAGIC,
        ASMK_VERSION,
        PACKET_KIND_POSE,
        int(revision),
        len(ordered_ids),
        total_bytes,
        ts_ms,
        commit_seq,
    )
    return header + b"".join(chunks)


def decode_pose_stream(buf: bytes | memoryview) -> tuple[int, dict[str, dict[str, Any]]]:
    """Decode an ASMK pose stream packet back into revision + per-instance poses."""
    mv = memoryview(buf)
    if len(mv) < HEADER_STRUCT.size:
        raise ValueError(f"Truncated ASMK pose buffer: {len(mv)} < {HEADER_STRUCT.size}")
    magic, version, kind, revision, inst_count, total_bytes, _, commit_seq = HEADER_STRUCT.unpack_from(mv, 0)
    if magic != ASMK_MAGIC or version != ASMK_VERSION or kind != PACKET_KIND_POSE:
        raise ValueError(f"Invalid ASMK pose header: magic={magic!r}, version={version}, kind={kind}")
    if (commit_seq & 1) != 0:
        raise ValueError(f"Torn ASMK pose packet detected (odd commit_seq={commit_seq})")
    if total_bytes < HEADER_STRUCT.size or total_bytes > len(mv):
        raise ValueError(f"Truncated ASMK pose payload: total_bytes={total_bytes}, available={len(mv)}")

    offset = HEADER_STRUCT.size
    poses: dict[str, dict[str, Any]] = {}
    for _ in range(inst_count):
        if offset + POSE_ENTRY_HEADER.size > total_bytes:
            raise ValueError("Corrupt ASMK pose entry header (out of bounds)")
        id_len, flags = POSE_ENTRY_HEADER.unpack_from(mv, offset)
        offset += POSE_ENTRY_HEADER.size
        pad = _pad4(id_len)
        if offset + id_len + pad + POSE_DATA_STRUCT.size > total_bytes:
            raise ValueError("Corrupt ASMK pose entry payload (out of bounds)")
        inst_id = bytes(mv[offset : offset + id_len]).decode("utf-8")
        offset += id_len + pad
        tx, ty, tz, qx, qy, qz, qw = POSE_DATA_STRUCT.unpack_from(mv, offset)
        offset += POSE_DATA_STRUCT.size
        poses[inst_id] = {
            "visible": bool(flags & 1),
            "fixed": bool(flags & 2),
            "instanced": bool(flags & 4),
            "translation_mm": [tx, ty, tz],
            "quaternion_xyzw": [qx, qy, qz, qw],
        }
    return revision, poses


class SharedMemoryChannel:
    """Named Windows Shared Memory (mmap) publisher with Seqlock framing & generation-safe growth."""

    def __init__(
        self,
        *,
        mesh_tag: str = "Local\\AsmEngineMeshSHM_v1",
        pose_tag: str = "Local\\AsmEnginePoseSHM_v1",
        mesh_capacity_bytes: int = 32 * 1024 * 1024,
        pose_capacity_bytes: int = 256 * 1024,
    ) -> None:
        self._mesh_tag_base = mesh_tag
        self._pose_tag_base = pose_tag
        self._mesh_generation = 1
        self._pose_generation = 1
        self.mesh_tag = mesh_tag
        self.pose_tag = pose_tag
        self.mesh_capacity = mesh_capacity_bytes
        self.pose_capacity = pose_capacity_bytes
        self._mesh_mmap: mmap.mmap | None = None
        self._pose_mmap: mmap.mmap | None = None
        self._last_mesh_bytes: bytes = b""
        self._last_pose_bytes: bytes = b""
        self.mesh_revision = 0
        self.pose_revision = 0
        self._mesh_seq = 0
        self._pose_seq = 0
        self._open()

    def _open(self) -> None:
        self._mesh_mmap = mmap.mmap(-1, self.mesh_capacity, tagname=self.mesh_tag)
        self._pose_mmap = mmap.mmap(-1, self.pose_capacity, tagname=self.pose_tag)

    @staticmethod
    def _write_seqlock(mm: mmap.mmap, payload: bytes, commit_seq_even: int) -> None:
        """Write payload using Seqlock framing (odd seq -> body+header -> even commit_seq)."""
        odd_seq = (commit_seq_even - 1) & 0xFFFFFFFF
        # 1. Mark writing-in-progress with odd sequence number at offset 28
        mm.seek(SEQ_OFFSET)
        mm.write(SEQ_STRUCT.pack(odd_seq))
        # 2. Write body first, then first 28 bytes of header
        if len(payload) > HEADER_STRUCT.size:
            mm.seek(HEADER_STRUCT.size)
            mm.write(payload[HEADER_STRUCT.size :])
        mm.seek(0)
        mm.write(payload[:SEQ_OFFSET])
        # 3. Publish committed even sequence number last
        mm.seek(SEQ_OFFSET)
        mm.write(SEQ_STRUCT.pack(commit_seq_even & 0xFFFFFFFF))

    def publish_meshes(self, meshes: dict[str, VisualPickingMesh], *, revision: int) -> bytes:
        payload = encode_mesh_bundle(meshes, revision=revision)
        if len(payload) > MAX_ASMK_PACKET_BYTES:
            raise ValueError(f"Mesh bundle size {len(payload)} exceeds safety ceiling {MAX_ASMK_PACKET_BYTES}")
        if len(payload) > self.mesh_capacity:
            # Allocate replacement mapping BEFORE closing the previous one so a failed resize stays intact!
            next_capacity = min(
                MAX_ASMK_PACKET_BYTES,
                max(self.mesh_capacity * 2, len(payload) + 1024 * 1024),
            )
            next_gen = self._mesh_generation + 1
            next_tag = f"{self._mesh_tag_base}_g{next_gen}"
            new_mm = mmap.mmap(-1, next_capacity, tagname=next_tag)
            if self._mesh_mmap is not None:
                self._mesh_mmap.close()
            self._mesh_mmap = new_mm
            self.mesh_capacity = next_capacity
            self._mesh_generation = next_gen
            self.mesh_tag = next_tag
        self._mesh_seq += 2
        # Patch payload header commit_seq to match monotonic Seqlock counter
        payload = payload[:SEQ_OFFSET] + SEQ_STRUCT.pack(self._mesh_seq & 0xFFFFFFFF) + payload[HEADER_STRUCT.size :]
        if self._mesh_mmap is not None:
            self._write_seqlock(self._mesh_mmap, payload, self._mesh_seq)
        self._last_mesh_bytes = payload
        self.mesh_revision = revision
        return payload

    def publish_poses(
        self,
        instances: dict[str, PartInstance],
        *,
        revision: int,
        pose_overrides: dict[str, Any] | None = None,
    ) -> bytes:
        payload = encode_pose_stream(instances, revision=revision, pose_overrides=pose_overrides)
        if len(payload) > MAX_ASMK_PACKET_BYTES:
            raise ValueError(f"Pose packet size {len(payload)} exceeds safety ceiling {MAX_ASMK_PACKET_BYTES}")
        if len(payload) > self.pose_capacity:
            next_capacity = min(
                MAX_ASMK_PACKET_BYTES,
                max(self.pose_capacity * 2, len(payload) + 64 * 1024),
            )
            next_gen = self._pose_generation + 1
            next_tag = f"{self._pose_tag_base}_g{next_gen}"
            new_mm = mmap.mmap(-1, next_capacity, tagname=next_tag)
            if self._pose_mmap is not None:
                self._pose_mmap.close()
            self._pose_mmap = new_mm
            self.pose_capacity = next_capacity
            self._pose_generation = next_gen
            self.pose_tag = next_tag
        self._pose_seq += 2
        payload = payload[:SEQ_OFFSET] + SEQ_STRUCT.pack(self._pose_seq & 0xFFFFFFFF) + payload[HEADER_STRUCT.size :]
        if self._pose_mmap is not None:
            self._write_seqlock(self._pose_mmap, payload, self._pose_seq)
        self._last_pose_bytes = payload
        self.pose_revision = revision
        return payload

    def get_mesh_bytes(self) -> bytes:
        return self._last_mesh_bytes

    def get_pose_bytes(self) -> bytes:
        return self._last_pose_bytes

    def metadata(self) -> dict[str, Any]:
        return {
            "mesh_tag": self.mesh_tag,
            "pose_tag": self.pose_tag,
            "mesh_generation": self._mesh_generation,
            "pose_generation": self._pose_generation,
            "mesh_capacity_bytes": self.mesh_capacity,
            "pose_capacity_bytes": self.pose_capacity,
            "mesh_payload_bytes": len(self._last_mesh_bytes),
            "pose_payload_bytes": len(self._last_pose_bytes),
            "mesh_revision": self.mesh_revision,
            "pose_revision": self.pose_revision,
        }

    def close(self) -> None:
        if self._mesh_mmap is not None:
            self._mesh_mmap.close()
            self._mesh_mmap = None
        if self._pose_mmap is not None:
            self._pose_mmap.close()
            self._pose_mmap = None
