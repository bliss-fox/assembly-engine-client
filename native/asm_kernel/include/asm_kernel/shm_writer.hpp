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
    void open_mapping(size_t capacity_bytes);
    void close_mapping();
    void write_bytes(const std::vector<uint8_t>& payload);

    std::string tag_name_;
    size_t capacity_bytes_ = 0;
    void* handle_ = nullptr;
    void* mapped_ptr_ = nullptr;
};

} // namespace asm_kernel
