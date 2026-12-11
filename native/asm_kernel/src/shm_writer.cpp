#include "asm_kernel/shm_writer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace asm_kernel {

namespace {

inline size_t pad4(size_t n) {
    return (4 - (n % 4)) % 4;
}

template <typename T>
void append_raw(std::vector<uint8_t>& out, const T* data, size_t count) {
    if (count == 0) return;
    const size_t nbytes = count * sizeof(T);
    const size_t pos = out.size();
    out.resize(pos + nbytes);
    std::memcpy(out.data() + pos, data, nbytes);
}

void append_zeros(std::vector<uint8_t>& out, size_t count) {
    if (count > 0) {
        out.insert(out.end(), count, 0);
    }
}

} // namespace

ShmWriter::ShmWriter(std::string tag_name, size_t capacity_bytes)
    : base_tag_name_(tag_name), tag_name_(std::move(tag_name)) {
    open_mapping_atomic(tag_name_, capacity_bytes);
}

ShmWriter::~ShmWriter() {
    close_mapping();
}

void ShmWriter::open_mapping_atomic(const std::string& new_tag, size_t new_capacity_bytes) {
    // Open the replacement mapping BEFORE closing the previous mapping so a failed allocation
    // leaves the existing channel completely intact!
    const size_t cap = std::max<size_t>(new_capacity_bytes, 4096);
    void* new_handle = nullptr;
    void* new_ptr = nullptr;
#ifdef _WIN32
    const uint64_t cap64 = static_cast<uint64_t>(cap);
    const DWORD hi = static_cast<DWORD>((cap64 >> 32) & 0xFFFFFFFFULL);
    const DWORD lo = static_cast<DWORD>(cap64 & 0xFFFFFFFFULL);
    HANDLE h = CreateFileMappingA(
        INVALID_HANDLE_VALUE,
        nullptr,
        PAGE_READWRITE,
        hi,
        lo,
        new_tag.c_str()
    );
    if (!h) {
        throw std::runtime_error("CreateFileMappingA failed for SHM tag: " + new_tag);
    }
    void* ptr = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, cap);
    if (!ptr) {
        CloseHandle(h);
        throw std::runtime_error("MapViewOfFile failed for SHM tag: " + new_tag);
    }
    new_handle = static_cast<void*>(h);
    new_ptr = ptr;
#else
    int fd = shm_open(new_tag.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(cap)) != 0) {
        if (fd >= 0) close(fd);
        throw std::runtime_error("shm_open failed for SHM tag: " + new_tag);
    }
    void* ptr = mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error("mmap failed for SHM tag: " + new_tag);
    }
    new_ptr = ptr;
#endif
    close_mapping();
    tag_name_ = new_tag;
    capacity_bytes_ = cap;
    handle_ = new_handle;
    mapped_ptr_ = new_ptr;
}

void ShmWriter::close_mapping() {
#ifdef _WIN32
    if (mapped_ptr_) {
        UnmapViewOfFile(mapped_ptr_);
        mapped_ptr_ = nullptr;
    }
    if (handle_) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (mapped_ptr_) {
        munmap(mapped_ptr_, capacity_bytes_);
        mapped_ptr_ = nullptr;
    }
#endif
}

void ShmWriter::write_bytes_seqlock(const std::vector<uint8_t>& payload, uint32_t commit_seq_even) {
    if (payload.size() > capacity_bytes_) {
        // Rotate to a new generation-suffixed tag atomically so Windows doesn't pin the old section size
        const uint32_t next_gen = generation_ + 1u;
        const std::string next_tag = base_tag_name_ + "_g" + std::to_string(next_gen);
        open_mapping_atomic(next_tag, std::max(capacity_bytes_ * 2, payload.size() + 65536));
        generation_ = next_gen;
    }
    if (!mapped_ptr_ || payload.size() < sizeof(AsmkHeader)) {
        return;
    }
    auto* base = static_cast<uint8_t*>(mapped_ptr_);
    constexpr size_t kSeqOffset = offsetof(AsmkHeader, commit_seq);
    const uint32_t odd_seq = commit_seq_even - 1u;

    // 1. Publish odd sequence number to signal active write
    std::memcpy(base + kSeqOffset, &odd_seq, sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_release);

    // 2. Write payload body and header prefix bytes [0..28)
    if (payload.size() > sizeof(AsmkHeader)) {
        std::memcpy(base + sizeof(AsmkHeader), payload.data() + sizeof(AsmkHeader), payload.size() - sizeof(AsmkHeader));
    }
    std::memcpy(base, payload.data(), kSeqOffset);
    std::atomic_thread_fence(std::memory_order_release);

    // 3. Publish even commit sequence last
    std::memcpy(base + kSeqOffset, &commit_seq_even, sizeof(uint32_t));
}

std::vector<uint8_t> ShmWriter::publish_meshes(
    const std::unordered_map<std::string, PickingMeshData>& meshes,
    uint32_t revision
) {
    std::vector<std::string> keys;
    keys.reserve(meshes.size());
    for (const auto& kv : meshes) {
        keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());

    std::vector<uint8_t> out;
    out.resize(sizeof(AsmkHeader));

    for (const auto& def_id : keys) {
        const auto& m = meshes.at(def_id);
        if (m.positions.size() % 3 != 0 || m.normals.size() != m.positions.size()) {
            throw std::invalid_argument("Mesh positions/normals buffer size mismatch for " + def_id);
        }
        const size_t v_cnt = m.positions.size() / 3;
        if (m.face_ids.size() != v_cnt) {
            throw std::invalid_argument("Mesh face_ids length must match vertex_count for " + def_id);
        }
        if (m.edge_positions.size() % 3 != 0) {
            throw std::invalid_argument("Mesh edge_positions must be a multiple of 3 for " + def_id);
        }
        const size_t e_cnt = m.edge_positions.size() / 3;
        if (m.edge_ids.size() != e_cnt) {
            throw std::invalid_argument("Mesh edge_ids length must match edge_vertex_count for " + def_id);
        }

        AsmkMeshEntryHeader entry{};
        entry.def_id_len = static_cast<uint32_t>(def_id.size());
        entry.vertex_count = static_cast<uint32_t>(v_cnt);
        entry.index_count = static_cast<uint32_t>(m.indices.size());
        entry.edge_vertex_count = static_cast<uint32_t>(e_cnt);

        append_raw(out, &entry, 1);
        append_raw(out, def_id.data(), def_id.size());
        append_zeros(out, pad4(def_id.size()));
        append_raw(out, m.positions.data(), m.positions.size());
        append_raw(out, m.normals.data(), m.normals.size());
        append_raw(out, m.face_ids.data(), m.face_ids.size());
        append_raw(out, m.indices.data(), m.indices.size());
        append_raw(out, m.edge_positions.data(), m.edge_positions.size());
        append_raw(out, m.edge_ids.data(), m.edge_ids.size());
    }

    commit_seq_ += 2u;
    AsmkHeader hdr{};
    std::memcpy(hdr.magic, kAsmkMagic, 4);
    hdr.version = kAsmkVersion;
    hdr.packet_kind = kPacketKindMesh;
    hdr.revision = revision;
    hdr.count = static_cast<uint32_t>(keys.size());
    hdr.total_bytes = static_cast<uint32_t>(out.size());
    hdr.timestamp_ms = 0;
    hdr.commit_seq = commit_seq_;
    std::memcpy(out.data(), &hdr, sizeof(AsmkHeader));

    write_bytes_seqlock(out, commit_seq_);
    return out;
}

std::vector<uint8_t> ShmWriter::publish_poses(
    const std::vector<InstancePoseRecord>& poses,
    uint32_t revision
) {
    std::vector<InstancePoseRecord> ordered = poses;
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.instance_id < b.instance_id;
    });

    std::vector<uint8_t> out;
    out.resize(sizeof(AsmkHeader));

    for (const auto& rec : ordered) {
        AsmkPoseEntryHeader eh{};
        eh.inst_id_len = static_cast<uint32_t>(rec.instance_id.size());
        eh.flags = rec.flags;
        append_raw(out, &eh, 1);
        append_raw(out, rec.instance_id.data(), rec.instance_id.size());
        append_zeros(out, pad4(rec.instance_id.size()));

        AsmkPosePayload p{
            rec.translation_mm[0], rec.translation_mm[1], rec.translation_mm[2],
            rec.quaternion_xyzw[0], rec.quaternion_xyzw[1], rec.quaternion_xyzw[2], rec.quaternion_xyzw[3]
        };
        append_raw(out, &p, 1);
    }

    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();

    commit_seq_ += 2u;
    AsmkHeader hdr{};
    std::memcpy(hdr.magic, kAsmkMagic, 4);
    hdr.version = kAsmkVersion;
    hdr.packet_kind = kPacketKindPose;
    hdr.revision = revision;
    hdr.count = static_cast<uint32_t>(ordered.size());
    hdr.total_bytes = static_cast<uint32_t>(out.size());
    hdr.timestamp_ms = static_cast<uint32_t>(now_ms & 0xFFFFFFFFULL);
    hdr.commit_seq = commit_seq_;
    std::memcpy(out.data(), &hdr, sizeof(AsmkHeader));

    write_bytes_seqlock(out, commit_seq_);
    return out;
}

} // namespace asm_kernel
