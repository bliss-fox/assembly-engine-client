#pragma once

#include "asm_kernel/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace asm_kernel {

class ShmWriter {
public:
    ShmWriter(std::string tag_name, size_t capacity_bytes);
    ~ShmWriter();

    ShmWriter(const ShmWriter&) = delete;
    ShmWriter& operator=(const ShmWriter&) = delete;

    std::vector<uint8_t> publish_meshes(
        const std::unordered_map<std::string, PickingMeshData>& meshes,
        uint32_t revision
    );

    std::vector<uint8_t> publish_poses(
        const std::vector<InstancePoseRecord>& poses,
        uint32_t revision
    );

    const std::string& tag_name() const noexcept { return tag_name_; }
    size_t capacity_bytes() const noexcept { return capacity_bytes_; }

private:
    void open_mapping_atomic(const std::string& new_tag, size_t new_capacity_bytes);
    void close_mapping();
    void write_bytes_seqlock(const std::vector<uint8_t>& payload, uint32_t commit_seq_even);

    std::string base_tag_name_;
    std::string tag_name_;
    uint32_t generation_ = 1;
    uint32_t commit_seq_ = 0;
    size_t capacity_bytes_ = 0;
    void* handle_ = nullptr;
    void* mapped_ptr_ = nullptr;
};

} // namespace asm_kernel
