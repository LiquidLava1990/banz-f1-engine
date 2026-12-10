#include "banz/scal_loader.hpp"

#if defined(__unix__)
#include <dlfcn.h>
#endif

namespace ge {

bool load_scal_api(ScalApiTable& out, std::string* err_msg) {
    out = ScalApiTable{};
#if defined(__unix__)
    const char* paths[] = {
        "/usr/lib/habanalabs/libscal.so",
        "libscal.so",
    };
    for (const char* p : paths) {
        out.handle = dlopen(p, RTLD_LAZY);
        if (out.handle) break;
    }
    if (!out.handle) {
        const char* e = dlerror();
        if (err_msg) *err_msg = e ? e : "dlopen(libscal.so) failed";
        return false;
    }

    auto bind = [&](void*& slot, const char* sym) {
        slot = dlsym(out.handle, sym);
        if (slot) ++out.resolved_count;
    };

    bind(out.scal_init,                                    "scal_init");
    bind(out.scal_destroy,                                 "scal_destroy");
    bind(out.scal_get_sram_size,                           "scal_get_sram_size");
    bind(out.scal_get_pool_handle_by_name,                 "scal_get_pool_handle_by_name");
    bind(out.scal_pool_get_info,                           "scal_pool_get_info");
    bind(out.scal_allocate_buffer,                         "scal_allocate_buffer");
    bind(out.scal_free_buffer,                             "scal_free_buffer");
    bind(out.scal_buffer_get_info,                         "scal_buffer_get_info");
    bind(out.scal_get_stream_handle_by_name,               "scal_get_stream_handle_by_name");
    bind(out.scal_stream_set_commands_buffer,              "scal_stream_set_commands_buffer");
    bind(out.scal_stream_get_info,                         "scal_stream_get_info");
    bind(out.scal_stream_submit,                           "scal_stream_submit");
    bind(out.scal_get_completion_group_handle_by_name,     "scal_get_completion_group_handle_by_name");
    bind(out.scal_completion_group_get_infoV3,             "scal_completion_group_get_infoV3");
    bind(out.scal_completion_group_wait,                   "scal_completion_group_wait");
    bind(out.scal_get_host_fence_counter_handle_by_name,   "scal_get_host_fence_counter_handle_by_name");
    bind(out.scal_host_fence_counter_get_info,             "scal_host_fence_counter_get_info");
    bind(out.scal_get_sm_info,                             "scal_get_sm_info");
    bind(out.scal_get_so_pool_handle_by_name,              "scal_get_so_pool_handle_by_name");
    bind(out.scal_so_pool_get_info,                        "scal_so_pool_get_info");
    bind(out.scal_get_so_monitor_handle_by_name,           "scal_get_so_monitor_handle_by_name");
    bind(out.scal_get_cluster_handle_by_name,              "scal_get_cluster_handle_by_name");
    bind(out.scal_cluster_get_info,                        "scal_cluster_get_info");
    bind(out.scal_bg_workV2,                               "scal_bg_workV2");

    // Optional fallback: resolve `scal_stream_set_priority` without failing older builds.
    out.scal_stream_set_priority = dlsym(out.handle, "scal_stream_set_priority");

    if (!out.all_resolved()) {
        if (err_msg) {
            *err_msg = "Resolved only " + std::to_string(out.resolved_count) + "/" +
                       std::to_string(ScalApiTable::kTotalSymbols) + " libscal.so symbols";
        }
        unload_scal_api(out);
        return false;
    }
    return true;
#else
    if (err_msg) *err_msg = "libscal.so loading requires Linux Gaudi host/container";
    return false;
#endif
}

void unload_scal_api(ScalApiTable& tbl) noexcept {
#if defined(__unix__)
    if (tbl.handle) {
        dlclose(tbl.handle);
    }
#endif
    tbl = ScalApiTable{};
}

} // namespace ge
