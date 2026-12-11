"""Zero-copy Windows Shared Memory (`mmap`) binary mesh & ~5KB per-frame pose stream protocol (`ASMK` v1).

All typed numeric arrays are strictly 4-byte aligned so TypeScript (`Float32Array`/`Uint32Array`),
Rust (`bytemuck`/slices), and C++20 can map buffers directly with zero copy or JSON overhead.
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
MESH_ENTRY_STRUCT = struct.Struct("<IIII")
POSE_ENTRY_HEADER = struct.Struct("<II")
POSE_DATA_STRUCT = struct.Struct("<7f")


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
    header = HEADER_STRUCT.pack(
        ASMK_MAGIC,
        ASMK_VERSION,
        PACKET_KIND_MESH,
        int(revision),
        len(ordered_ids),
        total_bytes,
        0,
        0,
    )
    return header + b"".join(chunks)


def decode_mesh_bundle(buf: bytes | memoryview) -> tuple[int, dict[str, VisualPickingMesh]]:
    """Decode an ASMK mesh bundle back into revision + VisualPickingMesh dict."""
    mv = memoryview(buf)
    magic, version, kind, revision, mesh_count, total_bytes, _, _ = HEADER_STRUCT.unpack_from(mv, 0)
    if magic != ASMK_MAGIC or version != ASMK_VERSION or kind != PACKET_KIND_MESH:
        raise ValueError(f"Invalid ASMK mesh header: magic={magic!r}, version={version}, kind={kind}")

    offset = HEADER_STRUCT.size
    result: dict[str, VisualPickingMesh] = {}
    for _ in range(mesh_count):
        id_len, v_cnt, i_cnt, e_cnt = MESH_ENTRY_STRUCT.unpack_from(mv, offset)
        offset += MESH_ENTRY_STRUCT.size
        def_id = bytes(mv[offset : offset + id_len]).decode("utf-8")
        offset += id_len + _pad4(id_len)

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
) -> bytes:
    """Pack per-frame rigid-body transforms into compact ~5KB ASMK pose stream packet."""
    chunks: list[bytes] = []
    body_size = 0
    ordered_ids = sorted(instances.keys())

    for inst_id in ordered_ids:
        inst = instances[inst_id]
        id_bytes = inst_id.encode("utf-8")
        pad = _pad4(len(id_bytes))
        flags = (1 if inst.visible else 0) | (2 if inst.fixed else 0) | (4 if inst.instancing_group_id else 0)
        tx, ty, tz = inst.transform.translation_mm
        qx, qy, qz, qw = inst.transform.quaternion_xyzw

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
    header = HEADER_STRUCT.pack(
        ASMK_MAGIC,
        ASMK_VERSION,
        PACKET_KIND_POSE,
        int(revision),
        len(ordered_ids),
        total_bytes,
        ts_ms,
        0,
    )
    return header + b"".join(chunks)


def decode_pose_stream(buf: bytes | memoryview) -> tuple[int, dict[str, dict[str, Any]]]:
    """Decode an ASMK pose stream packet back into revision + per-instance poses."""
    mv = memoryview(buf)
    magic, version, kind, revision, inst_count, total_bytes, _, _ = HEADER_STRUCT.unpack_from(mv, 0)
    if magic != ASMK_MAGIC or version != ASMK_VERSION or kind != PACKET_KIND_POSE:
        raise ValueError(f"Invalid ASMK pose header: magic={magic!r}, version={version}, kind={kind}")

    offset = HEADER_STRUCT.size
    poses: dict[str, dict[str, Any]] = {}
    for _ in range(inst_count):
        id_len, flags = POSE_ENTRY_HEADER.unpack_from(mv, offset)
        offset += POSE_ENTRY_HEADER.size
        inst_id = bytes(mv[offset : offset + id_len]).decode("utf-8")
        offset += id_len + _pad4(id_len)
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
    """Named Windows Shared Memory (mmap) publisher for zero-copy mesh & pose streaming to Tauri Rust."""

    def __init__(
        self,
        *,
        mesh_tag: str = "Local\\AsmEngineMeshSHM_v1",
        pose_tag: str = "Local\\AsmEnginePoseSHM_v1",
        mesh_capacity_bytes: int = 32 * 1024 * 1024,
        pose_capacity_bytes: int = 256 * 1024,
    ) -> None:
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
        self._open()

    def _open(self) -> None:
        self._mesh_mmap = mmap.mmap(-1, self.mesh_capacity, tagname=self.mesh_tag)
        self._pose_mmap = mmap.mmap(-1, self.pose_capacity, tagname=self.pose_tag)

    def publish_meshes(self, meshes: dict[str, VisualPickingMesh], *, revision: int) -> bytes:
        payload = encode_mesh_bundle(meshes, revision=revision)
        if len(payload) > self.mesh_capacity:
            # Grow mapping seamlessly if an enormous CAD assembly exceeds initial 32MB budget
            self.mesh_capacity = max(self.mesh_capacity * 2, len(payload) + 1024 * 1024)
            if self._mesh_mmap is not None:
                self._mesh_mmap.close()
            self._mesh_mmap = mmap.mmap(-1, self.mesh_capacity, tagname=self.mesh_tag)
        if self._mesh_mmap is not None:
            self._mesh_mmap.seek(0)
            self._mesh_mmap.write(payload)
        self._last_mesh_bytes = payload
        self.mesh_revision = revision
        return payload

    def publish_poses(self, instances: dict[str, PartInstance], *, revision: int) -> bytes:
        payload = encode_pose_stream(instances, revision=revision)
        if len(payload) > self.pose_capacity:
            self.pose_capacity = max(self.pose_capacity * 2, len(payload) + 64 * 1024)
            if self._pose_mmap is not None:
                self._pose_mmap.close()
            self._pose_mmap = mmap.mmap(-1, self.pose_capacity, tagname=self.pose_tag)
        if self._pose_mmap is not None:
            self._pose_mmap.seek(0)
            self._pose_mmap.write(payload)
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
