#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace ge {

// Dynamic binding table for `/usr/lib/habanalabs/libhl-thunk.so` (MIT hl-thunk ABI).
// Provides Host-ECB zero-DMA mapping (`hlthunk_host_memory_map`), device HBM alloc, and
// PCIe-SHM mapping for TP2/TP4/TP8 `FastArShmReducer`.
struct HlThunkApiTable {
    void* handle = nullptr;
    void* hlthunk_open = nullptr;
    void* hlthunk_open_by_module_id = nullptr;
    void* hlthunk_close = nullptr;
    void* hlthunk_get_hw_ip_info = nullptr;
    void* hlthunk_device_memory_alloc = nullptr;
    void* hlthunk_device_memory_free = nullptr;
    void* hlthunk_device_memory_map = nullptr;
    void* hlthunk_host_memory_map = nullptr;
    void* hlthunk_host_memory_map_flags = nullptr;
    void* hlthunk_memory_unmap = nullptr;

    uint32_t resolved_count = 0;
    static constexpr uint32_t kTotalSymbols = 10;
    bool all_resolved() const noexcept { return resolved_count == kTotalSymbols; }
};

// Dynamic binding table for HCCL C ABI (exported by `/usr/lib/habanalabs/libSynapse.so`).
// Used strictly for large (>512 KiB/rank) prefill collectives and CP2/CP4/CP8.
struct HcclApiTable {
    void* handle = nullptr;
    void* hcclGetUniqueId = nullptr;
    void* hcclCommInitRank = nullptr;
    void* hcclCommDestroy = nullptr;
    void* hcclAllReduce = nullptr;
    void* hcclAllGather = nullptr;
    void* hcclReduceScatter = nullptr;

    uint32_t resolved_count = 0;
    static constexpr uint32_t kTotalSymbols = 6;
    bool all_resolved() const noexcept { return resolved_count == kTotalSymbols; }
};

bool load_hlthunk_api(HlThunkApiTable& out, std::string* err_msg = nullptr);
void unload_hlthunk_api(HlThunkApiTable& tbl) noexcept;

bool load_hccl_api(HcclApiTable& out, std::string* err_msg = nullptr);
void unload_hccl_api(HcclApiTable& tbl) noexcept;

// Fail-closed sysfs topology resolution for Gaudi 2 module -> accelN + uverbsM + NUMA node.
// Permanently prevents K_NIC_UVERBS_RENUMBER_1105 / synStatus=26.
struct GaudiModuleTopology {
    uint32_t    module_id = 0;
    uint32_t    accel_index = 0;
    int32_t     numa_node = -1;
    std::string accel_dev;   // e.g. /dev/accel/accel6
    std::string control_dev; // e.g. /dev/accel/accel_controlD6
    std::string uverbs_dev;  // e.g. /dev/infiniband/uverbs6
};

std::optional<GaudiModuleTopology> resolve_gaudi_module_topology(
    uint32_t module_id,
    const std::string& sysfs_root = "/sys");

} // namespace ge
