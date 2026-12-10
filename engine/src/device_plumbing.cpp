#include "banz/device_plumbing.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(__unix__)
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

namespace ge {

bool load_hlthunk_api(HlThunkApiTable& out, std::string* err_msg) {
    out = HlThunkApiTable{};
#if defined(__unix__)
    const char* paths[] = {
        "/usr/lib/habanalabs/libhl-thunk.so",
        "libhl-thunk.so",
        "/usr/lib/habanalabs/libhlml.so",
    };
    for (const char* p : paths) {
        out.handle = dlopen(p, RTLD_LAZY);
        if (out.handle) break;
    }
    if (!out.handle) {
        const char* e = dlerror();
        if (err_msg) *err_msg = e ? e : "dlopen(libhl-thunk.so) failed";
        return false;
    }
    auto bind = [&](void*& slot, const char* sym) {
        slot = dlsym(out.handle, sym);
        if (slot) ++out.resolved_count;
    };
    bind(out.hlthunk_open,                  "hlthunk_open");
    bind(out.hlthunk_open_by_module_id,     "hlthunk_open_by_module_id");
    bind(out.hlthunk_close,                 "hlthunk_close");
    bind(out.hlthunk_get_hw_ip_info,        "hlthunk_get_hw_ip_info");
    bind(out.hlthunk_device_memory_alloc,   "hlthunk_device_memory_alloc");
    bind(out.hlthunk_device_memory_free,    "hlthunk_device_memory_free");
    bind(out.hlthunk_device_memory_map,     "hlthunk_device_memory_map");
    bind(out.hlthunk_host_memory_map,       "hlthunk_host_memory_map");
    bind(out.hlthunk_host_memory_map_flags, "hlthunk_host_memory_map_flags");
    bind(out.hlthunk_memory_unmap,          "hlthunk_memory_unmap");
    if (!out.all_resolved()) {
        if (err_msg) {
            *err_msg = "Resolved only " + std::to_string(out.resolved_count) + "/" +
                       std::to_string(HlThunkApiTable::kTotalSymbols) + " libhl-thunk.so symbols";
        }
        unload_hlthunk_api(out);
        return false;
    }
    return true;
#else
    if (err_msg) *err_msg = "libhl-thunk.so requires Linux Gaudi host/container";
    return false;
#endif
}

void unload_hlthunk_api(HlThunkApiTable& tbl) noexcept {
#if defined(__unix__)
    if (tbl.handle) dlclose(tbl.handle);
#endif
    tbl = HlThunkApiTable{};
}

bool load_hccl_api(HcclApiTable& out, std::string* err_msg) {
    out = HcclApiTable{};
#if defined(__unix__)
    const char* paths[] = {
        "/usr/lib/habanalabs/libSynapse.so",
        "libSynapse.so",
    };
    for (const char* p : paths) {
        out.handle = dlopen(p, RTLD_LAZY);
        if (out.handle) break;
    }
    if (!out.handle) {
        const char* e = dlerror();
        if (err_msg) *err_msg = e ? e : "dlopen(libSynapse.so) failed";
        return false;
    }
    auto bind = [&](void*& slot, const char* sym) {
        slot = dlsym(out.handle, sym);
        if (slot) ++out.resolved_count;
    };
    bind(out.hcclGetUniqueId,   "hcclGetUniqueId");
    bind(out.hcclCommInitRank,  "hcclCommInitRank");
    bind(out.hcclCommDestroy,   "hcclCommDestroy");
    bind(out.hcclAllReduce,     "hcclAllReduce");
    bind(out.hcclAllGather,     "hcclAllGather");
    bind(out.hcclReduceScatter, "hcclReduceScatter");
    if (!out.all_resolved()) {
        if (err_msg) {
            *err_msg = "Resolved only " + std::to_string(out.resolved_count) + "/" +
                       std::to_string(HcclApiTable::kTotalSymbols) + " HCCL C symbols";
        }
        unload_hccl_api(out);
        return false;
    }
    return true;
#else
    if (err_msg) *err_msg = "HCCL requires Linux Gaudi host/container";
    return false;
#endif
}

void unload_hccl_api(HcclApiTable& tbl) noexcept {
#if defined(__unix__)
    if (tbl.handle) dlclose(tbl.handle);
#endif
    tbl = HcclApiTable{};
}

std::optional<GaudiModuleTopology> resolve_gaudi_module_topology(
    uint32_t module_id,
    const std::string& sysfs_root) {
    const fs::path accel_root = fs::path(sysfs_root) / "class" / "accel";
    std::error_code ec;
    if (!fs::exists(accel_root, ec)) return std::nullopt;

    for (const auto& ent : fs::directory_iterator(accel_root, ec)) {
        const std::string name = ent.path().filename().string();
        if (name.rfind("accel", 0) != 0 || name.find("control") != std::string::npos) continue;
        const std::string idx_str = name.substr(5);
        if (idx_str.empty()) continue;

        const fs::path dev_dir = ent.path() / "device";
        std::ifstream mif(dev_dir / "module_id");
        if (!mif) continue;
        uint32_t found_mod = 0;
        if (!(mif >> found_mod) || found_mod != module_id) continue;

        GaudiModuleTopology topo{};
        topo.module_id = module_id;
        topo.accel_index = static_cast<uint32_t>(std::strtoul(idx_str.c_str(), nullptr, 10));
        topo.accel_dev = "/dev/accel/accel" + idx_str;
        topo.control_dev = "/dev/accel/accel_controlD" + idx_str;

        std::ifstream nif(dev_dir / "numa_node");
        if (nif) {
            int32_t nn = -1;
            if (nif >> nn) topo.numa_node = nn;
        }

        const fs::path ib_dir = dev_dir / "infiniband_verbs";
        if (fs::exists(ib_dir, ec)) {
            for (const auto& uv : fs::directory_iterator(ib_dir, ec)) {
                const std::string uname = uv.path().filename().string();
                if (uname.rfind("uverbs", 0) == 0) {
                    topo.uverbs_dev = "/dev/infiniband/" + uname;
                    break;
                }
            }
        }
        if (topo.uverbs_dev.empty()) return std::nullopt; // Fail closed: never launch without uverbs!
        return topo;
    }
    return std::nullopt;
}

} // namespace ge
