#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace asm_kernel {

// Binary-identical header matching Python `shm_stream.py`, Rust `shm.rs`, and TS `binaryProtocol.ts`.
inline constexpr char kAsmkMagic[4] = {'A', 'S', 'M', 'K'};
inline constexpr uint32_t kAsmkVersion = 1;
inline constexpr uint32_t kPacketKindMesh = 1;
inline constexpr uint32_t kPacketKindPose = 2;

#pragma pack(push, 1)
struct AsmkHeader {
    char magic[4];
    uint32_t version;
    uint32_t packet_kind;
    uint32_t revision;
    uint32_t count;
    uint32_t total_bytes;
    uint32_t timestamp_ms;
    uint32_t commit_seq;  // Seqlock sequence: odd = writing, even = committed snapshot
};

struct AsmkMeshEntryHeader {
    uint32_t def_id_len;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t edge_vertex_count;
};

struct AsmkPoseEntryHeader {
    uint32_t inst_id_len;
    uint32_t flags;
};

struct AsmkPosePayload {
    float tx, ty, tz;
    float qx, qy, qz, qw;
};
#pragma pack(pop)

static_assert(sizeof(AsmkHeader) == 32, "AsmkHeader must be 32 bytes");
static_assert(sizeof(AsmkMeshEntryHeader) == 16, "AsmkMeshEntryHeader must be 16 bytes");
static_assert(sizeof(AsmkPoseEntryHeader) == 8, "AsmkPoseEntryHeader must be 8 bytes");
static_assert(sizeof(AsmkPosePayload) == 28, "AsmkPosePayload must be 28 bytes");

struct PickingMeshData {
    std::vector<float> positions;      // 3 * N
    std::vector<float> normals;        // 3 * N
    std::vector<uint32_t> face_ids;    // N (1-based brep_face_id)
    std::vector<uint32_t> indices;     // 3 * T
    std::vector<float> edge_positions; // 3 * E
    std::vector<uint32_t> edge_ids;    // E (1-based brep_edge_id)
};

struct InstancePoseRecord {
    std::string instance_id;
    uint32_t flags = 1; // bit 0: visible, bit 1: fixed, bit 2: instanced
    std::array<float, 3> translation_mm{0.0f, 0.0f, 0.0f};
    std::array<float, 4> quaternion_xyzw{0.0f, 0.0f, 0.0f, 1.0f};
};

struct FaceEvolutionEntry {
    int32_t old_face_id = 0;
    std::vector<int32_t> modified_face_ids;
    std::vector<int32_t> generated_face_ids;
    bool deleted = false;
};

struct BRepMassProperties {
    double volume_mm3 = 0.0;
    std::array<double, 3> center_of_mass_mm{0.0, 0.0, 0.0};
    std::array<double, 3> bbox_min_mm{0.0, 0.0, 0.0};
    std::array<double, 3> bbox_max_mm{0.0, 0.0, 0.0};
    int32_t face_count = 0;
    int32_t edge_count = 0;
};

} // namespace asm_kernel
