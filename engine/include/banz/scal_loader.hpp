#pragma once

#include <cstdint>
#include <string>

namespace ge {

// Clean-room dynamic binding table for Intel's `libscal.so` (HCL/dependencies/scal/scal.h ABI).
// Resolves all 24 core Gaudi 2 Direct-SCAL C symbols (plus optional stream priority) via
// dlopen/dlsym without compile-time coupling to closed headers or opening `/dev/accel*`
// during CPU-only builds/tests.
struct ScalApiTable {
    void* handle = nullptr;

    void* scal_init = nullptr;
    void* scal_destroy = nullptr;
    void* scal_get_sram_size = nullptr;
    void* scal_get_pool_handle_by_name = nullptr;
    void* scal_pool_get_info = nullptr;
    void* scal_allocate_buffer = nullptr;
    void* scal_free_buffer = nullptr;
    void* scal_buffer_get_info = nullptr;
    void* scal_get_stream_handle_by_name = nullptr;
    void* scal_stream_set_commands_buffer = nullptr;
    void* scal_stream_get_info = nullptr;
    void* scal_stream_submit = nullptr;
    void* scal_get_completion_group_handle_by_name = nullptr;
    void* scal_completion_group_get_infoV3 = nullptr;
    void* scal_completion_group_wait = nullptr;
    void* scal_get_host_fence_counter_handle_by_name = nullptr;
    void* scal_host_fence_counter_get_info = nullptr;
    void* scal_get_sm_info = nullptr;
    void* scal_get_so_pool_handle_by_name = nullptr;
    void* scal_so_pool_get_info = nullptr;
    void* scal_get_so_monitor_handle_by_name = nullptr;
    void* scal_get_cluster_handle_by_name = nullptr;
    void* scal_cluster_get_info = nullptr;
    void* scal_bg_workV2 = nullptr;

    // Optional symbols (resolved opportunistically; do not affect `all_resolved()`).
    void* scal_stream_set_priority = nullptr;

    uint32_t resolved_count = 0;
    static constexpr uint32_t kTotalSymbols = 24;

    bool all_resolved() const noexcept { return resolved_count == kTotalSymbols; }
};

bool load_scal_api(ScalApiTable& out, std::string* err_msg = nullptr);
void unload_scal_api(ScalApiTable& tbl) noexcept;

} // namespace ge
