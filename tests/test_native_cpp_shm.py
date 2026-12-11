"""Native C++20 asm_kernel.pyd Windows Shared Memory Zero-Copy Interoperability Test."""

from __future__ import annotations

import mmap

import pytest

from assembly_engine.ipc.shm_stream import decode_mesh_bundle, decode_pose_stream


def test_native_cpp20_asm_kernel_shm_binary_compat() -> None:
    asm_kernel = pytest.importorskip("asm_kernel")
    tag = "Local\\TestNativeCppShm_v1"
    writer = asm_kernel.ShmWriter(tag, 65536)

    mesh = asm_kernel.PickingMeshData()
    mesh.positions = [0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0, 0.0]
    mesh.normals = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    mesh.face_ids = [3, 3, 3]
    mesh.indices = [0, 1, 2]
    mesh.edge_positions = [0.0, 0.0, 0.0, 20.0, 0.0, 0.0]
    mesh.edge_ids = [9, 9]

    raw_mesh = bytes(writer.publish_meshes({"def-cpp-cube": mesh}, 7))
    mm = mmap.mmap(-1, 65536, tagname=tag)
    try:
        rev, meshes = decode_mesh_bundle(mm[: len(raw_mesh)])
        assert rev == 7
        assert "def-cpp-cube" in meshes
        assert meshes["def-cpp-cube"].vertex_count == 3
        assert list(meshes["def-cpp-cube"].face_ids) == [3, 3, 3]
        assert list(meshes["def-cpp-cube"].edge_ids) == [9, 9]

        pose_rec = asm_kernel.InstancePoseRecord()
        pose_rec.instance_id = "inst-cpp-1"
        pose_rec.flags = 3
        pose_rec.translation_mm = [12.5, -4.0, 8.0]
        pose_rec.quaternion_xyzw = [0.0, 0.0, 0.0, 1.0]
        raw_pose = bytes(writer.publish_poses([pose_rec], 11))

        p_rev, poses = decode_pose_stream(mm[: len(raw_pose)])
        assert p_rev == 11
        assert poses["inst-cpp-1"]["translation_mm"] == [12.5, -4.0, 8.0]
        assert poses["inst-cpp-1"]["fixed"] is True

        # Verify native capability probe & mesh buffer length validation
        assert isinstance(asm_kernel.has_eigen_support(), bool)
        bad_mesh = asm_kernel.PickingMeshData()
        bad_mesh.positions = [0.0, 0.0, 0.0]
        bad_mesh.normals = []  # mismatch!
        with pytest.raises(ValueError):
            writer.publish_meshes({"bad": bad_mesh}, 12)
    finally:
        mm.close()
