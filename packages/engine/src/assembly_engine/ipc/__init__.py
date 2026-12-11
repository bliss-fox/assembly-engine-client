"""Dual-channel local IPC: Binary/JSON RPC control channel + Windows Shared Memory (mmap) data stream."""

from .shm_stream import (
    ASMK_MAGIC,
    PACKET_KIND_MESH,
    PACKET_KIND_POSE,
    SharedMemoryChannel,
    decode_mesh_bundle,
    decode_pose_stream,
    encode_mesh_bundle,
    encode_pose_stream,
)

__all__ = [
    "ASMK_MAGIC",
    "PACKET_KIND_MESH",
    "PACKET_KIND_POSE",
    "SharedMemoryChannel",
    "decode_mesh_bundle",
    "decode_pose_stream",
    "encode_mesh_bundle",
    "encode_pose_stream",
]
