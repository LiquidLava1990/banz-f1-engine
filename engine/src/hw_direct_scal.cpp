// SPDX-License-Identifier: Apache-2.0
#include "banz/hw_direct_scal.hpp"
#include "banz/native_queue.hpp"
#include "banz/grouped_wait.hpp"
#include "banz/decode_trace.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__unix__)
#include <dlfcn.h>
#endif
#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace ge {
#ifdef BANZ_DEVICE_TIMELINE
static thread_local bool probe_enabled = true;
extern "C" bool banz_device_probe_enabled(bool enabled) {
    const bool previous = probe_enabled;
    probe_enabled = enabled;
    return previous;
}
// Diagnostic only. One active queue per op. Engine barriers perturb overlap.
// Each slot retains the latest execution of its chain, in raw device ticks.
namespace {
struct DeviceSample {
    size_t segment, index;
    unsigned lane = 0;
    char name[64]{};
};
struct DeviceTimeline {
    static constexpr size_t capacity = 65536, stride = 128;
    DirectScalCard* owner = nullptr;
    HbmAlloc buf{};
    size_t segments = 0;
    bool overflow = false;
    std::vector<DeviceSample> samples;

    uint64_t reserve(DirectScalCard& card, const std::vector<ChainOpSpec>& ops,
                     std::string* err) {
        if (!probe_enabled || overflow) return 0;
        const auto* target = std::getenv("BANZ_DEVICE_PROBE");
        if (!target || !*target || (owner && owner != &card)) return 0;
        if (std::strcmp(target,"all") && std::to_string(ops.size()) != target) return 0;
        if (ops.size() > capacity - samples.size()) {
            overflow = true;
            std::fprintf(stderr,"Device timeline full on module %u\n",card.module_id());
            return 0;
        }
        if (!owner) {
            constexpr size_t bytes = stride*capacity;
            if (card.scratch_bytes() < bytes) return 0;
            buf = card.alloc_hbm(bytes,err);
            if (!buf.valid()) return 0;
            auto* scratch = static_cast<uint8_t*>(card.scratch_host_ptr());
            std::vector<uint8_t> saved(scratch,scratch+bytes);
            std::memset(scratch,0,bytes);
            bool ok = card.memcpy_h2d(buf.dev_va,card.scratch_dev_va(),bytes,nullptr,err);
            std::memcpy(scratch,saved.data(),bytes);
            if (!ok) { card.free_hbm(buf); return 0; }
            owner = &card;
            samples.reserve(capacity);
        }
        const auto base = buf.dev_va + stride*samples.size();
        for (size_t i=0; i<ops.size(); ++i) {
            const auto& op = ops[i];
            DeviceSample r{segments,i};
            if (op.kind == ChainOpKind::kDynHbmQmanMme) {
                const uint32_t sz = std::max(op.dyn_qman_size[0], op.dyn_qman_size[1]);
                std::snprintf(r.name,sizeof(r.name),"MME_DYN_%uB",unsigned(sz));
            } else if (op.kind == ChainOpKind::kWaveMmeOp9) {
                if (op.wave_op9 && op.wave_op9->mme_tmpl) {
                    const auto& k = op.wave_op9->mme_tmpl->key;
                    std::snprintf(r.name,sizeof(r.name),"MME_OP9_%ux%ux%u",
                                  unsigned(k.m),unsigned(k.k),unsigned(k.n));
                } else {
                    std::snprintf(r.name,sizeof(r.name),"MME_OP9");
                }
            } else if (op.kind == ChainOpKind::kRoceInChainAr) {
                std::snprintf(r.name,sizeof(r.name),"ROCE_AR_%u",
                              op.roce_inchain_ar ? unsigned(op.roce_inchain_ar->ar_index) : 0u);
            } else if (op.engine_group == kScalGroupMme && op.mme_tmpl) {
                const auto& k = op.mme_tmpl->key;
                std::snprintf(r.name,sizeof(r.name),"MME_%ux%ux%u",unsigned(k.m),unsigned(k.k),unsigned(k.n));
            } else {
                std::snprintf(r.name,sizeof(r.name),"TPC_%llx",(unsigned long long)op.tpc.kernel_text_hbm_va);
            }
            samples.push_back(r);
        }
        ++segments;
        return base;
    }

    void dump(DirectScalCard& card) {
        if (owner != &card) return;
        if (!card.poisoned() && card.memcpy_d2h(card.scratch_dev_va(),buf.dev_va,
                                               samples.size()*stride,nullptr,nullptr)) {
            auto* data = static_cast<const uint32_t*>(card.scratch_host_ptr());
            for (size_t i=0;i<samples.size();++i) {
                const auto& r = samples[i];
                std::fprintf(stderr,"DEVICE_TICK,%u,%zu,%zu,%s,%u,%u,%u\n",card.module_id(),
                             r.segment,r.index,r.name,r.lane,data[32*i],data[32*i+16]);
            }
        } else std::fprintf(stderr,"Device timeline readback failed on module %u\n",card.module_id());
        card.free_hbm(buf);
        *this = {};
    }
};
DeviceTimeline timelines[8];
struct QueueProbe {
    uint64_t base = 0;
    DeviceSample* samples = nullptr;
    template <typename Buf>
    void emit(Buf& s, size_t oi, unsigned side, unsigned lane) const {
        samples[oi].lane = lane;
        QmanPacketMsgLong pkt{};
        pkt.opcode = kQmanMsgLong;
        pkt.op = 1;
        pkt.eng_barrier = 1;
        pkt.msg_barrier = 1;
        pkt.addr = base + oi*DeviceTimeline::stride + side*64;
        const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
        s.insert(s.end(),p,p+sizeof(pkt));
    }
};
thread_local QueueProbe queue_probe;
struct DeviceTimelineArmScope {
    DirectScalCard* card = nullptr;
    size_t first = 0u;
    bool armed = false;
    bool committed = false;

    DeviceTimelineArmScope(DirectScalCard& c, const std::vector<ChainOpSpec>& ops, std::string* err_msg)
        : card(&c) {
        if (c.module_id() < 8u) {
            auto& timeline = timelines[c.module_id()];
            first = timeline.samples.size();
            queue_probe.base = timeline.reserve(c, ops, err_msg);
            if (queue_probe.base != 0ULL) {
                queue_probe.samples = timeline.samples.data() + first;
                armed = true;
            }
        }
    }
    void commit() noexcept { committed = true; }
    ~DeviceTimelineArmScope() {
        queue_probe = {};
        if (armed && !committed && card && card->module_id() < 8u) {
            auto& timeline = timelines[card->module_id()];
            if (timeline.owner == card && timeline.samples.size() >= first) {
                timeline.samples.resize(first);
                if (timeline.segments > 0u) --timeline.segments;
            }
        }
    }
    DeviceTimelineArmScope(const DeviceTimelineArmScope&) = delete;
    DeviceTimelineArmScope& operator=(const DeviceTimelineArmScope&) = delete;
};
} // namespace
extern "C" void banz_device_snapshot(unsigned module, unsigned batch, unsigned sample, long long end) {
    if (module >= 8) return;
    auto& timeline = timelines[module];
    if (timeline.overflow) {
        std::fprintf(stderr,"Incomplete device timeline on module %u, skipping snapshot\n",module);
        return;
    }
    auto* card = timeline.owner;
    const char* dir = std::getenv("BANZ_TRACE_DIR");
    if (!card || !dir || card->poisoned() || timeline.samples.empty()) return;
    const size_t bytes = timeline.samples.size()*DeviceTimeline::stride;
    auto* ptr = static_cast<uint8_t*>(card->scratch_host_ptr());
    std::vector<uint8_t> saved(ptr,ptr+bytes);
    bool ok = card->memcpy_d2h(card->scratch_dev_va(),timeline.buf.dev_va,bytes,nullptr,nullptr);
    if (ok) {
        char path[4096];
        const int len = std::snprintf(path,sizeof(path),"%s/device_b%u_m%u_s%u.ticks",dir,batch,module,sample);
        FILE* f = len > 0 && size_t(len)<sizeof(path) ? std::fopen(path,"wx") : nullptr;
        if (f) {
            const auto* data = reinterpret_cast<const uint32_t*>(ptr);
            for (size_t i=0;i<timeline.samples.size();++i) {
                const auto& r = timeline.samples[i];
                std::fprintf(f,"%lld,%u,%zu,%zu,%s,%u,%u,%u\n",end,module,r.segment,r.index,r.name,
                             r.lane,data[32*i],data[32*i+16]);
            }
            if (std::fclose(f)) std::perror("device snapshot close");
        } else std::perror("device snapshot open");
    } else std::fprintf(stderr,"Device snapshot failed on module %u\n",module);
    std::memcpy(ptr,saved.data(),bytes);
}
#endif

namespace {

// SCAL's reserved long-SO monitor workaround SOB on DCORE0 (`sos_pool_long_monitor_wa`,
// index 8184 = 0xFC107FE0). Must NEVER be used as our TPC dummy completion sink.
inline constexpr uint32_t kForbiddenLongMonWaSobLbw = 0xFC107FE0u;
inline constexpr unsigned kScalHighPriorityStream   = 1u; // scal.h:32
inline constexpr unsigned kScalLowPriorityStream    = 2u; // scal.h:33

// Exact ABI structs matching Intel's HCL/dependencies/scal/scal.h (Gaudi 2 1.24.2).
struct ScalBufferInfoAbi {
    void*    pool;
    uint32_t core_address;
    void*    host_address;
    uint64_t device_address;
};

// Host-pool chain images are written through the host mapping SCAL gives the buffer.
bool copy_to_host_chain_buffer(void* host_address, const std::vector<uint8_t>& img, std::string* err_msg) {
    if (!host_address) {
        if (err_msg) *err_msg = "PreparedChain host_shared buffer has null host_address";
        return false;
    }
    std::memcpy(host_address, img.data(), img.size());
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return true;
}

struct ScalStreamInfoAbi {
    const char* name;
    void*       scheduler_handle;
    unsigned    index;
    unsigned    type;
    unsigned    current_pi;
    void*       control_core_buffer;
    unsigned    submission_alignment;
    unsigned    command_alignment;
    unsigned    priority;
    bool        isDirectMode;
    uint64_t    fenceCounterAddress;
};

struct ScalCgInfoV3Abi {
    void*    scheduler_handle;
    unsigned index_in_scheduler;
    unsigned sm;
    uint64_t sm_base_addr;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_sm;
    uint64_t long_so_sm_base_addr;
    unsigned long_so_index;
    uint64_t current_value;
    uint64_t tdr_value;
    bool     tdr_enabled;
    unsigned tdr_sos;
    uint64_t timeoutUs;
    bool     timeoutDisabled;
    bool     force_order;
    unsigned force_order_inc_value;
    unsigned num_slave_schedulers;
    void*    slave_schedulers[5];
    unsigned index_in_slave_schedulers[5];
    bool     isDirectMode;
};
static_assert(sizeof(ScalCgInfoV3Abi) == 0xA8, "ScalCgInfoV3Abi size mismatch with libscal.so 1.24.2");

// Exact layout of `_scal_host_fence_counter_info_t` (scal.h:122-133) with tail guard.
struct ScalHostFenceCounterInfoAbi {
    const char*              name;
    unsigned                 sm;
    unsigned                 cq_index;
    unsigned                 so_index;
    unsigned                 master_monitor_index;
    const volatile uint64_t* ctr;
    const uint64_t*          request_counter;
    bool                     isr_enabled;
    uint64_t                 abi_tail_guard[8];
};

struct ScalClusterInfoAbi {
    const char* name;
    void*       engines[69];
    unsigned    numEngines;
    unsigned    numCompletions;
};

// Exact layout of `_scal_so_pool_info` (scal.h:262-271).
struct ScalSoPoolInfoAbi {
    void*       scal;
    unsigned    smIndex;
    uint64_t    smBaseAddr;
    const char* name;
    unsigned    size;
    unsigned    baseIdx;
    unsigned    dcoreIndex;
};

// Exact layout of `_scal_control_core_infoV2_t` (scal.h:219-226).
struct ScalControlCoreInfoV2Abi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    dccm_message_queue_address;
    unsigned    hdCore;
};

// Gaudi 2 LBW Sync Manager & QMAN hardware base addresses (MIT gaudi2_blocks.h / *_qm_regs.h).
inline constexpr uint64_t kG2Dcore0SmObjsBase = 0x1000007FFC100000ULL;
inline constexpr uint64_t kG2DcoreStride      = 0x0000000000200000ULL;
inline constexpr uint64_t kG2Dcore0Tpc0QmBase = 0x1000007FFC00A000ULL;
inline constexpr uint64_t kG2TpcQmStride      = 0x0000000000010000ULL;
inline constexpr uint64_t kG2Dcore0MmeQmBase  = 0x1000007FFC0CA000ULL;
inline constexpr uint64_t kG2QmCpFence3Rdata4 = 0x02DCULL; // Fence ID 3 increment (SCAL uses 0, delay uses 2)
inline constexpr uint64_t kG2QmCpFence3Cnt4   = 0x032CULL; // mmDCORE0_{TPC0,MME}_QM_CP_FENCE3_CNT_4 (unsecured RW 14-bit counter)
inline constexpr uint8_t  kG2ChainQmanFenceId = 3u;
inline constexpr uint64_t kG2SmMonPayAddrLOff = 0x08000ULL;
inline constexpr uint64_t kG2SmMonPayAddrHOff = 0x0A000ULL;
inline constexpr uint64_t kG2SmMonPayDataOff  = 0x0C000ULL;
inline constexpr uint64_t kG2SmMonArmOff      = 0x0E000ULL;
inline constexpr uint64_t kG2SmMonConfigOff   = 0x10000ULL;
inline constexpr uint16_t kG2MaxSobValue      = 32700u; // Safe margin below 15-bit SOB max (32767)

// Exact layout of `struct hlthunk_hw_ip_info` (hlthunk.h:124-164, 1.24.2),
// with HL_INFO_VERSION_MAX_LEN = 128 and HL_INFO_CARD_NAME_MAX_LEN = 16.
// Trailing guard bytes absorb any minor future driver struct extension safely.
struct HlThunkHwIpInfoAbi {
    uint64_t sram_base_address;
    uint64_t dram_base_address;
    uint64_t dram_size;
    uint32_t sram_size;
    uint32_t num_of_events;
    uint32_t device_id;
    uint32_t cpld_version;
    uint32_t psoc_pci_pll_nr;
    uint32_t psoc_pci_pll_nf;
    uint32_t psoc_pci_pll_od;
    uint32_t psoc_pci_pll_div_factor;
    uint16_t tpc_enabled_mask;
    uint8_t  dram_enabled;
    uint8_t  cpucp_version[128];
    uint32_t module_id;
    uint8_t  card_name[16];
    uint32_t decoder_enabled_mask;
    uint8_t  mme_master_slave_mode;
    uint64_t tpc_enabled_mask_ext;
    uint64_t dram_page_size;
    uint16_t first_available_interrupt_id;
    uint32_t edma_enabled_mask;
    uint16_t server_type;
    uint64_t pdma_user_owned_ch_mask;
    uint16_t number_of_user_interrupts;
    uint64_t device_mem_alloc_default_page_size;
    uint64_t nic_ports_mask;
    uint8_t  interposer_version;
    uint8_t  substrate_version;
    uint64_t nic_ports_external_mask;
    uint32_t mme_enabled_mask;
    uint8_t  odp_supported;
    uint8_t  security_enabled;
    uint8_t  revision_id;
    uint16_t tpc_interrupt_id;
    uint64_t engine_core_interrupt_reg_addr;
    uint32_t rotator_enabled_mask;
    uint32_t sched_arc_enabled_mask;
    uint64_t reserved_dram_size;
    uint64_t abi_tail_guard[8];
};

using FnHltOpenMod    = int (*)(uint32_t);
using FnHltClose      = int (*)(int);
using FnHltHwIpInfo   = int (*)(int, HlThunkHwIpInfoAbi*);
using FnHltDevAlloc   = uint64_t (*)(int, uint64_t, uint64_t, bool, bool);
using FnHltDevFree    = int (*)(int, uint64_t);
using FnHltDevMap     = uint64_t (*)(int, uint64_t, uint64_t);
using FnHltHostMap    = uint64_t (*)(int, void*, uint64_t, uint64_t);
using FnHltUnmap      = int (*)(int, uint64_t);

using FnScalInit        = int (*)(int, const char*, void**, void*);
using FnScalDestroy     = void (*)(void*);
using FnScalSramSize    = uint32_t (*)(void*);
using FnScalGetByName   = int (*)(void*, const char*, void**);
using FnScalAllocBuf    = int (*)(void*, uint64_t, void**);
using FnScalFreeBuf     = int (*)(void*);
using FnScalBufInfo     = int (*)(void*, ScalBufferInfoAbi*);
using FnScalSetCcb      = int (*)(void*, void*);
using FnScalSetPrio     = int (*)(void*, unsigned);
using FnScalStrmInfo    = int (*)(void*, ScalStreamInfoAbi*);
using FnScalSubmit      = int (*)(void*, unsigned, unsigned);
using FnScalCgInfoV3    = int (*)(void*, ScalCgInfoV3Abi*);
using FnScalHfcInfo     = int (*)(void*, ScalHostFenceCounterInfoAbi*);
using FnScalClusterInfo = int (*)(void*, ScalClusterInfoAbi*);
using FnScalSoPoolInfo  = int (*)(void*, ScalSoPoolInfoAbi*);

// Self-verifying discovery of Gaudi 2 libscal.so 1.24.2 CompletionGroup host-memory counter
// pointer (`pCounter`). Returns nullptr unless all 7 ABI invariants and the initial live value
// match `cg_info` bit-for-bit, guaranteeing safe fallback to `scal_completion_group_get_infoV3`.
inline const volatile uint64_t* probe_scal_cg_counter_ptr(void* cg_handle,
                                                          const ScalCgInfoV3Abi& cg_info) noexcept {
    if (!cg_handle || cg_info.isDirectMode) return nullptr;
    const auto* base = reinterpret_cast<const uint8_t*>(cg_handle);
    auto rd_u32 = [&](size_t off) noexcept -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, base + off, sizeof(v));
        return v;
    };
    auto rd_u8 = [&](size_t off) noexcept -> uint8_t {
        return base[off];
    };
    auto rd_u64 = [&](size_t off) noexcept -> uint64_t {
        uint64_t v = 0ULL;
        std::memcpy(&v, base + off, sizeof(v));
        return v;
    };
    // Verify 7 structural fields of Scal::CompletionGroup (libscal.so 1.24.2):
    if (rd_u32(0x3cu) != cg_info.long_so_sm) return nullptr;
    if (rd_u32(0x40u) != cg_info.long_so_index) return nullptr;
    if ((rd_u8(0x50u) != 0u) != cg_info.tdr_enabled) return nullptr;
    if (cg_info.tdr_enabled && rd_u32(0x54u) != cg_info.tdr_sos) return nullptr;
    if (rd_u32(0xe0u) != cg_info.index_in_scheduler) return nullptr;
    if ((rd_u8(0xf0u) != 0u) != cg_info.force_order) return nullptr;
    if (rd_u32(0xf4u) != cg_info.force_order_inc_value) return nullptr;

    const uint64_t ptr_raw = rd_u64(0x48u);
    if (ptr_raw < 0x10000ULL || ptr_raw >= 0x0000800000000000ULL || (ptr_raw & 7ULL) != 0ULL) {
        return nullptr;
    }
    const auto* cand = reinterpret_cast<const volatile uint64_t*>(static_cast<uintptr_t>(ptr_raw));
    uint64_t observed = 0ULL;
    if (!poll_host_fence_counter_acquire(cand, observed) || observed != cg_info.current_value) {
        return nullptr;
    }
    return cand;
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

inline uint64_t fnv1a_64_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::atomic<uint64_t> g_next_scal_instance_id{1ULL};

// Fail-closed single-thread ownership guard for shared `ecb_host_` / HBM sync
// staging buffer (`stage_hbm_image`, `launch_tpc_sync`, `launch_mme_sync`).
// Active in all build modes (including `-DNDEBUG`); steady-state cost is one atomic load + cmp.
bool check_ecb_owner_thread(std::atomic<std::thread::id>& slot,
                            const char* op_name,
                            std::string* err_msg) {
    const std::thread::id self = std::this_thread::get_id();
    std::thread::id owner = slot.load(std::memory_order_acquire);
    if (owner == self) return true;
    if (owner == std::thread::id{}) {
        if (slot.compare_exchange_strong(owner, self,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire) ||
            owner == self) {
            return true;
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "DirectScalCard::%s cross-thread access on shared ecb_host_ staging buffer "
                  "(owner_tid_hash=%zu != caller_tid_hash=%zu; single owner thread required)",
                  op_name,
                  std::hash<std::thread::id>{}(owner),
                  std::hash<std::thread::id>{}(self));
    std::fprintf(stderr, "[DIRECT-SCAL ERROR] %s\n", buf);
    if (err_msg) *err_msg = buf;
    return false;
}

} // namespace

namespace {

constexpr uint32_t kOwnerReservedModule = 6u; // Card 6: the owner's live trading card

bool is_allowlist_space(char c) {
    return c == ',' || c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

// Strict unsigned decimal module id up to 63 (no sign, hex or trailing characters).
bool parse_module_id(const std::string& tok, uint32_t& id) {
    if (tok.empty() || !std::all_of(tok.begin(), tok.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        return false;
    }
    errno = 0;
    char* p_end = nullptr;
    const unsigned long val = std::strtoul(tok.c_str(), &p_end, 10);
    if (errno != 0 || p_end != tok.c_str() + tok.size() || val > 63UL) return false;
    id = static_cast<uint32_t>(val);
    return true;
}

// True when the comma separated allow list names `module_id`; `parsed_any` reports whether any id was valid.
bool allowlist_names(const std::string& s, uint32_t module_id, bool& parsed_any) {
    size_t pos = 0u;
    while (pos < s.size()) {
        while (pos < s.size() && is_allowlist_space(s[pos])) ++pos;
        if (pos >= s.size()) break;
        size_t end = s.find(',', pos);
        if (end == std::string::npos) end = s.size();
        std::string tok = s.substr(pos, end - pos);
        pos = end + 1u;
        while (!tok.empty() && is_allowlist_space(tok.back())) tok.pop_back();
        uint32_t id = 0u;
        if (!parse_module_id(tok, id)) continue;
        parsed_any = true;
        if (id == module_id) return true;
    }
    return false;
}

} // namespace

bool DirectScalCard::is_module_allowed(uint32_t module_id,
                                       const char* allowlist_override,
                                       std::string* reason) {
    // Module 6 is refused by default whatever the allow list says (`BANZ_ALLOW_MODULE_6` is not read),
    // unless explicitly released by the owner via `BANZ_OWNER_RELEASE_CARD6=1` AND named in the allowlist.
    if (module_id == kOwnerReservedModule) {
        const char* rel = std::getenv("BANZ_OWNER_RELEASE_CARD6");
        if (rel == nullptr || std::strcmp(rel, "1") != 0) {
            if (reason) *reason = "Module 6 (Card 6 / live trading) is reserved for the owner: always refused, no override";
            return false;
        }
    }
    const char* raw_env = allowlist_override ? allowlist_override : std::getenv("BANZ_ALLOWED_MODULES");
    const char* spec    = raw_env ? raw_env : kDefaultAllowedModules;
    if (spec[0] == '\0') {
        if (reason) {
            *reason = "Module " + std::to_string(module_id) +
                      " refused: BANZ_ALLOWED_MODULES is empty (fail-closed Node B guard)";
        }
        return false;
    }
    const std::string s(spec);
    bool              parsed_any = false;
    if (allowlist_names(s, module_id, parsed_any)) return true;
    if (reason) {
        *reason = "Refusing to open Gaudi module " + std::to_string(module_id) +
                  ": not in BANZ_ALLOWED_MODULES=\"" + s + "\"" +
                  (parsed_any ? " (Node B modules 0..3 are protected by default)"
                              : " (no valid module IDs parsed; fail-closed)");
    }
    return false;
}

DirectScalCard::~DirectScalCard() {
    close();
}

std::optional<SramWindow> DirectScalCard::query_sram_window() const noexcept {
    if (!is_open() || sram_base_addr_ == 0ULL || sram_size_bytes_ == 0u) {
        return std::nullopt;
    }
    return SramWindow{sram_base_addr_, static_cast<uint64_t>(sram_size_bytes_)};
}

ScalBgWorkV2Fn DirectScalCard::scal_bg_work_v2_fn() const noexcept {
    return reinterpret_cast<ScalBgWorkV2Fn>(scal_api_.scal_bg_workV2);
}

bool DirectScalCard::check_not_poisoned(std::string* err_msg) const {
    if (poisoned_.load(std::memory_order_acquire)) {
        if (err_msg) {
            *err_msg = "DirectScalCard mod=" + std::to_string(module_id_) +
                       " is poisoned after timeout/abort (requires close() + reopen/reset)";
        }
        return false;
    }
    return true;
}

uint16_t DirectScalCard::compute_all_barrier_target() const noexcept {
    const uint32_t total = mme_completions_ + tpc_completions_ + edma_completions_ + rot_completions_ +
                           (compute_.force_order ? compute_.fo_inc : 0u);
    return static_cast<uint16_t>(total);
}

uint16_t DirectScalCard::compute_mt_barrier_target() const noexcept {
    const uint32_t total = mme_completions_ + tpc_completions_ +
                           (compute_.force_order ? compute_.fo_inc : 0u);
    return static_cast<uint16_t>(total);
}

bool DirectScalCard::init_stream(StreamCtx& ctx,
                                 const char* stream_name,
                                 const char* cg_name,
                                 std::string* err_msg) {
    auto fn_stream    = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_stream_handle_by_name);
    auto fn_cg        = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_completion_group_handle_by_name);
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_set_ccb   = reinterpret_cast<FnScalSetCcb>(scal_api_.scal_stream_set_commands_buffer);
    auto fn_strm_info = reinterpret_cast<FnScalStrmInfo>(scal_api_.scal_stream_get_info);
    auto fn_cg_info   = reinterpret_cast<FnScalCgInfoV3>(scal_api_.scal_completion_group_get_infoV3);

    int rc = fn_stream(scal_, stream_name, &ctx.stream);
    if (rc != 0 || !ctx.stream) {
        if (err_msg) *err_msg = std::string("scal_get_stream_handle_by_name(") + stream_name + ") failed rc=" + std::to_string(rc);
        return false;
    }
    rc = fn_cg(scal_, cg_name, &ctx.cg);
    if (rc != 0 || !ctx.cg) {
        if (err_msg) *err_msg = std::string("scal_get_completion_group_handle_by_name(") + cg_name + ") failed rc=" + std::to_string(rc);
        return false;
    }
    rc = fn_alloc_buf(host_pool_, ctx.ccb_size, &ctx.ccb_buf);
    if (rc != 0 || !ctx.ccb_buf) {
        if (err_msg) *err_msg = std::string("scal_allocate_buffer(CCB for ") + stream_name + ") failed rc=" + std::to_string(rc);
        return false;
    }
    ScalBufferInfoAbi ccb_info{};
    rc = fn_buf_info(ctx.ccb_buf, &ccb_info);
    if (rc != 0 || !ccb_info.host_address) {
        if (err_msg) *err_msg = std::string("scal_buffer_get_info(CCB for ") + stream_name + ") failed";
        return false;
    }
    ctx.ccb_host = static_cast<uint8_t*>(ccb_info.host_address);
    std::memset(ctx.ccb_host, 0, ctx.ccb_size);

    rc = fn_set_ccb(ctx.stream, ctx.ccb_buf);
    if (rc != 0) {
        if (err_msg) *err_msg = std::string("scal_stream_set_commands_buffer(") + stream_name + ") failed rc=" + std::to_string(rc);
        return false;
    }
    // H1 Tier 1 #4: request SCAL_HIGH_PRIORITY_STREAM (1); fall back to LOW (2) if stream rejects high.
    if (scal_api_.scal_stream_set_priority) {
        auto fn_prio = reinterpret_cast<FnScalSetPrio>(scal_api_.scal_stream_set_priority);
        if (fn_prio(ctx.stream, kScalHighPriorityStream) != 0) {
            (void)fn_prio(ctx.stream, kScalLowPriorityStream);
        }
    }
    ScalStreamInfoAbi sinfo{};
    rc = fn_strm_info(ctx.stream, &sinfo);
    if (rc != 0) {
        if (err_msg) *err_msg = std::string("scal_stream_get_info(") + stream_name + ") failed rc=" + std::to_string(rc);
        return false;
    }
    ctx.sub_align = (sinfo.submission_alignment != 0u) ? sinfo.submission_alignment : 256u;
    ctx.cmd_align = (sinfo.command_alignment != 0u) ? sinfo.command_alignment : 256u;
    ctx.ccb_pi    = sinfo.current_pi;

    ScalCgInfoV3Abi cg_info{};
    rc = fn_cg_info(ctx.cg, &cg_info);
    if (rc != 0) {
        if (err_msg) *err_msg = std::string("scal_completion_group_get_infoV3(") + cg_name + ") failed rc=" + std::to_string(rc);
        return false;
    }
    ctx.cg_index            = cg_info.index_in_scheduler;
    ctx.cg_target           = cg_info.current_value;
    ctx.force_order         = cg_info.force_order;
    ctx.fo_inc              = cg_info.force_order ? cg_info.force_order_inc_value : 0u;
    ctx.host_fence_counter  = nullptr;
    ctx.host_fence_verified = false;

    // Wave 23 Exotic Lever 6A: cache direct ~5 ns host-memory completion counter pointer
    // (env `BANZ_DIRECT_CG_POLL=0` forces legacy `get_infoV3` polling; null falls back cleanly).
    const char* direct_poll_env = std::getenv("BANZ_DIRECT_CG_POLL");
    const bool allow_direct_poll = (!direct_poll_env || std::strcmp(direct_poll_env, "0") != 0);
    if (allow_direct_poll) {
        if (scal_api_.scal_get_host_fence_counter_handle_by_name &&
            scal_api_.scal_host_fence_counter_get_info) {
            auto fn_hfc_by_name = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_host_fence_counter_handle_by_name);
            auto fn_hfc_info    = reinterpret_cast<FnScalHfcInfo>(scal_api_.scal_host_fence_counter_get_info);
            void* hfc_handle = nullptr;
            if (fn_hfc_by_name(scal_, cg_name, &hfc_handle) == 0 && hfc_handle != nullptr) {
                ScalHostFenceCounterInfoAbi hfc_info{};
                constexpr uint64_t kTailGuardCanary = 0x5A5A5A5AA5A5A5A5ULL;
                for (uint64_t& g : hfc_info.abi_tail_guard) g = kTailGuardCanary;
                uint64_t obs = 0ULL;
                if (fn_hfc_info(hfc_handle, &hfc_info) == 0 &&
                    hfc_info.abi_tail_guard[0] == kTailGuardCanary &&
                    hfc_info.abi_tail_guard[7] == kTailGuardCanary &&
                    poll_host_fence_counter_acquire(hfc_info.ctr, obs) &&
                    obs == cg_info.current_value) {
                    ctx.host_fence_counter = hfc_info.ctr;
                }
            }
        }
        if (!ctx.host_fence_counter) {
            ctx.host_fence_counter = probe_scal_cg_counter_ptr(ctx.cg, cg_info);
        }
    }
    ctx.inflight.clear();
    return true;
}

TpcBinningInfo decode_tpc_binning_mask(uint64_t raw_tpc_binning_mask) noexcept {
    TpcBinningInfo info{};
    info.raw_tpc_binning_mask = raw_tpc_binning_mask;
    info.dcore0_lane_mask     = 0x3Fu;
    info.binned_primary_tpc   = -1;
    info.underloaded_dcore    = -1;
    info.preferred_tpc_start  = 0u;
    // Gaudi 2 eFuse convention (verified via `HL_INFO_DEV_SIGNED` `cpucp_info.tpc_binning_mask`):
    // - Bit 24 set (`0x01000000`) with bits 0..23 clear: spare TPC24 parked, clean 24/24 primary die.
    // - Bit 24 clear with exactly one bit `b in [0..23]` set: primary TPC `b` fused off and spare
    //   `TPC24` (`DCORE0_TPC6`) substituted. When `b >= 6`, `DCORE0` carries 7 physical TPCs
    //   (`{0..5, b}`) while `DCORE(b/6)` carries 5 physical TPCs.
    const bool spare_fused = ((raw_tpc_binning_mask & (1ULL << 24)) != 0ULL);
    const uint32_t prim_mask = static_cast<uint32_t>(raw_tpc_binning_mask & 0xFFFFFFULL);
    if (!spare_fused && prim_mask != 0u && (prim_mask & (prim_mask - 1u)) == 0u) {
        uint32_t b = 0u;
        while (b < 24u && ((prim_mask & (1u << b)) == 0u)) ++b;
        if (b < 24u) {
            info.binned_primary_tpc = static_cast<int8_t>(b);
            if (b >= 6u) {
                info.dcore0_lane_mask    = 0x3Fu | (1u << b);
                info.underloaded_dcore   = static_cast<int8_t>(b / 6u);
                const uint8_t dcore_base = static_cast<uint8_t>((b / 6u) * 6u);
                info.preferred_tpc_start = (dcore_base == b)
                                               ? static_cast<uint8_t>(dcore_base + 1u)
                                               : dcore_base;
            }
        }
    }
    return info;
}

bool binning_aware_tpc_env_enabled() noexcept {
    const char* env = std::getenv("BANZ_BINNING_AWARE_TPC");
    if (!env || !*env) return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "no") == 0 ||
        std::strcmp(env, "NO") == 0) {
        return false;
    }
    return true;
}

namespace {
#if defined(__linux__)
struct HlInfoArgsAbi {
    uint64_t return_pointer;
    uint32_t return_size;
    uint32_t op;
    uint32_t extra;
    uint32_t pad;
};
static_assert(sizeof(HlInfoArgsAbi) == 24, "hl_info_args UAPI size mismatch");

constexpr unsigned long kDrmIoctlHlInfo          = 0xC0186440UL;
constexpr uint32_t      kHlInfoDevSignedOp       = 40u;
constexpr size_t        kHlInfoSignedSize        = 7944u;
constexpr size_t        kHlInfoSignedDevLenOff   = 2820u;
constexpr size_t        kHlInfoSignedDevInfoOff  = 2822u;
constexpr size_t        kCpucpInfoSize           = 1768u;
constexpr size_t        kCpucpTpcBinningMaskOff  = 1584u;

bool query_hl_info_tpc_binning_mask_fd(int fd, uint64_t& out_mask) noexcept {
    if (fd < 0) return false;
    std::vector<uint8_t> buf(kHlInfoSignedSize, 0u);
    HlInfoArgsAbi args{};
    args.return_pointer = reinterpret_cast<uint64_t>(buf.data());
    args.return_size    = static_cast<uint32_t>(buf.size());
    args.op             = kHlInfoDevSignedOp;
    args.extra          = 0u;
    args.pad            = 0u;
    if (::ioctl(fd, kDrmIoctlHlInfo, &args) < 0) {
        return false;
    }
    uint16_t dev_info_len = 0u;
    std::memcpy(&dev_info_len, buf.data() + kHlInfoSignedDevLenOff, sizeof(dev_info_len));
    if (dev_info_len < kCpucpInfoSize ||
        kHlInfoSignedDevInfoOff + kCpucpTpcBinningMaskOff + sizeof(uint64_t) > buf.size()) {
        return false;
    }
    uint64_t mask = 0ULL;
    std::memcpy(&mask, buf.data() + kHlInfoSignedDevInfoOff + kCpucpTpcBinningMaskOff, sizeof(mask));
    out_mask = mask;
    return true;
}

bool read_sysfs_u32_file(const std::string& path, uint32_t& out_val) noexcept {
    FILE* fp = std::fopen(path.c_str(), "r");
    if (!fp) return false;
    unsigned long v = 0;
    const bool ok = (std::fscanf(fp, "%lu", &v) == 1);
    std::fclose(fp);
    if (ok) out_val = static_cast<uint32_t>(v);
    return ok;
}

bool open_control_dev_for_module(uint32_t module_id, int& out_fd) noexcept {
    out_fd = -1;
    struct SysfsSpec {
        const char* sys_dir;
        const char* entry_prefix;
        const char* dev_prefix;
    };
    static constexpr SysfsSpec kSpecs[2] = {
        {"/sys/class/accel",      "accel", "/dev/accel/accel_controlD"},
        {"/sys/class/habanalabs", "hl",    "/dev/hl_controlD"},
    };
    for (const auto& sp : kSpecs) {
        DIR* dir = ::opendir(sp.sys_dir);
        if (!dir) continue;
        const size_t pfx_len = std::strlen(sp.entry_prefix);
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(dir)) != nullptr) {
            const char* name = ent->d_name;
            if (std::strncmp(name, sp.entry_prefix, pfx_len) != 0) continue;
            const char* num_s = name + pfx_len;
            if (*num_s < '0' || *num_s > '9') continue;
            char* endp = nullptr;
            const unsigned long idx = std::strtoul(num_s, &endp, 10);
            if (!endp || *endp != '\0') continue;
            uint32_t mod_val = 0u;
            const std::string mod_path = std::string(sp.sys_dir) + "/" + name + "/device/module_id";
            if (!read_sysfs_u32_file(mod_path, mod_val) || mod_val != module_id) continue;
            const std::string ctrl_path = std::string(sp.dev_prefix) + std::to_string(idx);
            const int cfd = ::open(ctrl_path.c_str(), O_RDWR | O_CLOEXEC);
            if (cfd >= 0) {
                ::closedir(dir);
                out_fd = cfd;
                return true;
            }
        }
        ::closedir(dir);
    }
    return false;
}
#endif

TpcBinningInfo probe_tpc_binning_info(int compute_fd, uint32_t module_id) noexcept {
    TpcBinningInfo info{};
#if defined(__linux__)
    uint64_t raw_mask = 0ULL;
    bool ok = query_hl_info_tpc_binning_mask_fd(compute_fd, raw_mask);
    if (!ok) {
        int ctrl_fd = -1;
        if (open_control_dev_for_module(module_id, ctrl_fd)) {
            ok = query_hl_info_tpc_binning_mask_fd(ctrl_fd, raw_mask);
            ::close(ctrl_fd);
        }
    }
    if (ok) {
        info = decode_tpc_binning_mask(raw_mask);
        info.probed = true;
    }
#else
    (void)compute_fd;
    (void)module_id;
#endif
    return info;
}
} // namespace

bool DirectScalCard::open(uint32_t module_id, std::string* err_msg) {
    close();

    // fail-closed Node B guard BEFORE touching libhl-thunk or `/dev/accel*`.
    if (!is_module_allowed(module_id, nullptr, err_msg)) {
        return false;
    }

    module_id_ = module_id;

    if (!load_hlthunk_api(hlt_api_, err_msg)) return false;
    if (!load_scal_api(scal_api_, err_msg)) {
        unload_hlthunk_api(hlt_api_);
        return false;
    }

    auto fn_open = reinterpret_cast<FnHltOpenMod>(hlt_api_.hlthunk_open_by_module_id);
    fd_ = fn_open(module_id);
    if (fd_ < 0) {
        if (err_msg) *err_msg = "hlthunk_open_by_module_id(" + std::to_string(module_id) + ") failed: fd=" + std::to_string(fd_);
        close();
        return false;
    }

    // query live SRAM base address & raw hardware SRAM size from driver.
    HlThunkHwIpInfoAbi hw_ip{};
    auto fn_hw_ip = reinterpret_cast<FnHltHwIpInfo>(hlt_api_.hlthunk_get_hw_ip_info);
    if (!fn_hw_ip || fn_hw_ip(fd_, &hw_ip) != 0 || hw_ip.sram_base_address == 0ULL || hw_ip.sram_size == 0u) {
        if (err_msg) *err_msg = "hlthunk_get_hw_ip_info failed or returned invalid SRAM base/size";
        close();
        return false;
    }
    sram_base_addr_ = hw_ip.sram_base_address;
    tpc_binning_    = probe_tpc_binning_info(fd_, module_id_);
    if (tpc_binning_.probed && tpc_binning_.has_dcore_asymmetry()) {
        std::fprintf(stderr,
                     "[INIT] mod=%u eFuse TPC binning detected: primary_tpc=%d -> spare TPC24(DCORE0_TPC6), "
                     "underloaded_dcore=%d, preferred_tpc_start=%u (mask=0x%08llx)\n",
                     module_id_,
                     static_cast<int>(tpc_binning_.binned_primary_tpc),
                     static_cast<int>(tpc_binning_.underloaded_dcore),
                     static_cast<unsigned>(tpc_binning_.preferred_tpc_start),
                     static_cast<unsigned long long>(tpc_binning_.raw_tpc_binning_mask));
    }

    auto fn_scal_init = reinterpret_cast<FnScalInit>(scal_api_.scal_init);
    int rc = fn_scal_init(fd_, ":/default.json", &scal_, nullptr);
    if (rc != 0 || !scal_) {
        if (err_msg) *err_msg = "scal_init(:/default.json) failed rc=" + std::to_string(rc);
        close();
        return false;
    }
    scal_instance_id_ = g_next_scal_instance_id.fetch_add(1ULL, std::memory_order_relaxed);
    const char* pool_off = std::getenv("BANZ_LAUNCH_POOL");
    launch_pool_.set_limit((pool_off && pool_off[0] == '0') ? 0ULL : kLaunchPoolMaxBytes);
    owner_thread_.store(std::this_thread::get_id(), std::memory_order_release);

    sram_size_bytes_ = reinterpret_cast<FnScalSramSize>(scal_api_.scal_get_sram_size)(scal_);
    if (sram_size_bytes_ == 0u || sram_size_bytes_ > hw_ip.sram_size) {
        if (err_msg) {
            *err_msg = "Invalid SCAL usable SRAM size " + std::to_string(sram_size_bytes_) +
                       " (hw_ip.sram_size=" + std::to_string(hw_ip.sram_size) + ")";
        }
        close();
        return false;
    }

    // reserve the last SOB from SCAL's `compute_gp_sos` pool instead of
    // hardcoding SCAL's `sos_pool_long_monitor_wa` SOB 8184 (0xFC107FE0).
    {
        auto fn_so_pool      = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_so_pool_handle_by_name);
        auto fn_so_pool_info = reinterpret_cast<FnScalSoPoolInfo>(scal_api_.scal_so_pool_get_info);
        void* sp = nullptr;
        ScalSoPoolInfoAbi spi{};
        if (!fn_so_pool || !fn_so_pool_info ||
            fn_so_pool(scal_, "compute_gp_sos", &sp) != 0 || !sp ||
            fn_so_pool_info(sp, &spi) != 0 || spi.smBaseAddr == 0ULL || spi.size == 0u) {
            if (err_msg) *err_msg = "Failed to reserve owned TPC sink SOB from compute_gp_sos pool";
            close();
            return false;
        }
        tpc_sink_sob_idx_ = spi.baseIdx + spi.size - 1u;
        // SyncMgrG2::getSmBase returns 0x1000007FFC100000 + smIndex * 0x200000; lower 32b is LBW SOB_OBJ_0.
        tpc_sink_sob_lbw_ = static_cast<uint32_t>(
            (spi.smBaseAddr + 4ULL * static_cast<uint64_t>(tpc_sink_sob_idx_)) & 0xFFFFFFFFULL);
        if (tpc_sink_sob_lbw_ == 0u || tpc_sink_sob_lbw_ == kForbiddenLongMonWaSobLbw) {
            if (err_msg) {
                *err_msg = "Reserved TPC sink SOB collided with forbidden sos_pool_long_monitor_wa (0xFC107FE0)";
            }
            close();
            return false;
        }
    }

    auto fn_pool = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_pool_handle_by_name);
    if (fn_pool(scal_, "host_shared", &host_pool_) != 0 || !host_pool_) {
        if (err_msg) *err_msg = "scal_get_pool_handle_by_name(host_shared) failed";
        close();
        return false;
    }
    if (fn_pool(scal_, "global_hbm", &hbm_pool_) != 0 || !hbm_pool_) {
        (void)fn_pool(scal_, "hbm_shared", &hbm_pool_);
    }
    hbm_shared_pool_ = nullptr;
    (void)fn_pool(scal_, "hbm_shared", &hbm_shared_pool_);

    // dynamically query completion counts for ALL 4 compute clusters
    // (`compute_tpc`, `mme`, `compute_edma`, `rotator`) so binned cards never hang.
    auto fn_cluster      = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_cluster_handle_by_name);
    auto fn_cluster_info = reinterpret_cast<FnScalClusterInfo>(scal_api_.scal_cluster_get_info);
    auto query_cluster_completions = [&](const char* name, uint32_t& out_count) -> bool {
        void* cl = nullptr;
        if (fn_cluster(scal_, name, &cl) != 0 || !cl) return false;
        ScalClusterInfoAbi ci{};
        if (fn_cluster_info(cl, &ci) != 0 || ci.numCompletions == 0u) return false;
        out_count = ci.numCompletions;
        return true;
    };
    if (!query_cluster_completions("compute_tpc", tpc_completions_) ||
        !query_cluster_completions("mme", mme_completions_) ||
        !query_cluster_completions("compute_edma", edma_completions_) ||
        (!query_cluster_completions("rotator", rot_completions_) &&
         !query_cluster_completions("rot", rot_completions_))) {
        if (err_msg) {
            *err_msg = "Failed to query non-zero cluster completions for compute_tpc/mme/compute_edma/rotator";
        }
        close();
        return false;
    }

    // Initialize compute0 + dedicated pdma_tx0 + pdma_rx0 streams on compute_media_scheduler
    if (!init_stream(compute_, "compute0", "compute_completion_queue0", err_msg) ||
        !init_stream(pdma_tx_, "pdma_tx0", "pdma_tx_completion_queue0", err_msg) ||
        !init_stream(pdma_rx_, "pdma_rx0", "pdma_rx_completion_queue0", err_msg)) {
        close();
        return false;
    }

    // Verify 4-group barrier sum fits inside 14-bit `ALLOC_BARRIER_V2::target_value`.
    const uint32_t total_barrier = mme_completions_ + tpc_completions_ + edma_completions_ +
                                   rot_completions_ + (compute_.force_order ? compute_.fo_inc : 0u);
    if (total_barrier == 0u || total_barrier > 0x3FFFu) {
        if (err_msg) {
            *err_msg = "ALLOC_BARRIER_V2 target out of 14-bit range: " + std::to_string(total_barrier);
        }
        close();
        return false;
    }

    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);

    // Cache compile-time chain env flags once per card open to avoid per-chain getenv() scans.
    {
        const char* gw = std::getenv("BANZ_GROUP_EQUAL_WAITS");
        const char* ib = std::getenv("BANZ_INLINE_FIRST_BOX");
        chain_group_equal_waits_ = (gw != nullptr && std::strcmp(gw, "1") == 0);
        chain_fold_box_          = (ib != nullptr && std::strcmp(ib, "1") == 0);
    }

    // 16 MiB host_shared PDMA scratch buffer (allocated before the variable-size temp ECB ring so
    // large BANZ_TEMP_ECB_MIB defaults never starve scratch_buf_ on constrained host_shared pools).
    rc = fn_alloc_buf(host_pool_, scratch_bytes_, &scratch_buf_);
    if (rc != 0 || !scratch_buf_) {
        if (err_msg) *err_msg = "scal_allocate_buffer(scratch 16MiB) failed rc=" + std::to_string(rc);
        close();
        return false;
    }
    ScalBufferInfoAbi scr_info{};
    rc = fn_buf_info(scratch_buf_, &scr_info);
    if (rc != 0 || !scr_info.host_address) {
        if (err_msg) *err_msg = "scal_buffer_get_info(scratch) failed";
        close();
        return false;
    }
    scratch_host_   = scr_info.host_address;
    scratch_dev_va_ = scr_info.device_address;

    // Host-shared ECB + descriptor ring buffer: default 64 MiB (configurable via BANZ_TEMP_ECB_MIB
    // in [4, 128] MiB, host DRAM only / 0 HBM bytes) with graceful descending fallback down to 4 MiB.
    constexpr uint32_t kDefaultTempEcbMib = 64u;
    constexpr uint32_t kMinTempEcbMib     = 4u;
    constexpr uint32_t kMaxTempEcbMib     = 128u;
    constexpr uint32_t kHbmSyncEcbBytes   = 4u * 1024u * 1024u;
    uint32_t want_mib = kDefaultTempEcbMib;
    if (const char* env_mib = std::getenv("BANZ_TEMP_ECB_MIB")) {
        if (env_mib[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(env_mib, &endp, 10);
            if (endp != env_mib && *endp == '\0' && parsed >= kMinTempEcbMib) {
                want_mib = static_cast<uint32_t>(std::min<unsigned long>(parsed, kMaxTempEcbMib));
            }
        }
    }
    uint32_t cand_mibs[6] = {};
    uint32_t n_cands = 0u;
    auto push_cand_mib = [&](uint32_t mib) noexcept {
        for (uint32_t i = 0u; i < n_cands; ++i) {
            if (cand_mibs[i] == mib) return;
        }
        cand_mibs[n_cands++] = mib;
    };
    push_cand_mib(want_mib);
    for (uint32_t fb : {64u, 32u, 16u, 8u, kMinTempEcbMib}) {
        if (fb < want_mib) push_cand_mib(fb);
    }

    uint32_t alloc_ecb_bytes = 0u;
    int last_ecb_rc = -1;
    for (uint32_t i = 0u; i < n_cands; ++i) {
        const uint32_t bytes = cand_mibs[i] * 1024u * 1024u;
        void* try_buf = nullptr;
        last_ecb_rc = fn_alloc_buf(host_pool_, bytes, &try_buf);
        if (last_ecb_rc == 0 && try_buf) {
            ecb_buf_        = try_buf;
            alloc_ecb_bytes = bytes;
            break;
        }
    }
    if (!ecb_buf_ || alloc_ecb_bytes == 0u) {
        if (err_msg) *err_msg = "scal_allocate_buffer(ECB 4MiB) failed rc=" + std::to_string(last_ecb_rc);
        close();
        return false;
    }
    ecb_size_ = alloc_ecb_bytes;
    ScalBufferInfoAbi ecb_info{};
    rc = fn_buf_info(ecb_buf_, &ecb_info);
    if (rc != 0 || !ecb_info.host_address) {
        if (err_msg) *err_msg = "scal_buffer_get_info(ECB) failed";
        close();
        return false;
    }
    ecb_host_      = static_cast<uint8_t*>(ecb_info.host_address);
    ecb_dev_va_    = ecb_info.device_address;
    ecb_core_addr_ = ecb_info.core_address;

    // 4 MiB hbm_shared ECB + WD + QMAN staging buffer (kept fixed at 4 MiB to preserve tight hbm_shared budgets)
    ecb_hbm_size_ = 0u;
    if (hbm_shared_pool_) {
        rc = fn_alloc_buf(hbm_shared_pool_, kHbmSyncEcbBytes, &ecb_hbm_buf_);
        if (rc == 0 && ecb_hbm_buf_) {
            ScalBufferInfoAbi eh_info{};
            if (fn_buf_info(ecb_hbm_buf_, &eh_info) == 0 && eh_info.device_address != 0ULL) {
                ecb_hbm_dev_va_    = eh_info.device_address;
                ecb_hbm_core_addr_ = eh_info.core_address;
                ecb_hbm_size_      = kHbmSyncEcbBytes;
            }
        }
    }

    std::printf("[INFO] DirectScalCard mod=%u ready: sram(base=0x%llx bytes=%u) "
                "completions(tpc=%u mme=%u edma=%u rot=%u) tpc_sink_sob(idx=%u lbw=0x%08x) "
                "cg(cmp=%u tx=%u rx=%u) ecb_host(bytes=%u core=0x%x) ecb_hbm(core=0x%x va=0x%llx) scr(va=0x%llx)\n",
                module_id_,
                static_cast<unsigned long long>(sram_base_addr_), sram_size_bytes_,
                tpc_completions_, mme_completions_, edma_completions_, rot_completions_,
                tpc_sink_sob_idx_, tpc_sink_sob_lbw_,
                compute_.cg_index, pdma_tx_.cg_index, pdma_rx_.cg_index,
                ecb_size_, ecb_core_addr_,
                ecb_hbm_core_addr_, static_cast<unsigned long long>(ecb_hbm_dev_va_),
                static_cast<unsigned long long>(scratch_dev_va_));
    std::fflush(stdout);
    return true;
}

void DirectScalCard::close() noexcept {
#ifdef BANZ_DEVICE_TIMELINE
    if (module_id()<8) timelines[module_id()].dump(*this);
#endif
    (void)trim_launch_buffers();
    drop_chain_slabs();
    if (scal_api_.scal_free_buffer) {
        auto fn_free = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
        if (scratch_buf_)    { fn_free(scratch_buf_);    scratch_buf_ = nullptr; }
        if (ecb_hbm_buf_)    { fn_free(ecb_hbm_buf_);    ecb_hbm_buf_ = nullptr; }
        if (ecb_buf_)        { fn_free(ecb_buf_);        ecb_buf_ = nullptr; }
        if (pdma_rx_.ccb_buf){ fn_free(pdma_rx_.ccb_buf); pdma_rx_.ccb_buf = nullptr; }
        if (pdma_tx_.ccb_buf){ fn_free(pdma_tx_.ccb_buf); pdma_tx_.ccb_buf = nullptr; }
        if (compute_.ccb_buf){ fn_free(compute_.ccb_buf); compute_.ccb_buf = nullptr; }
    }
    if (scal_ && scal_api_.scal_destroy) {
        reinterpret_cast<FnScalDestroy>(scal_api_.scal_destroy)(scal_);
        scal_ = nullptr;
    }
    scal_instance_id_ = 0ULL;
    owner_thread_.store(std::thread::id{}, std::memory_order_release);
    if (fd_ >= 0 && hlt_api_.hlthunk_close) {
        reinterpret_cast<FnHltClose>(hlt_api_.hlthunk_close)(fd_);
        fd_ = -1;
    }
    unload_scal_api(scal_api_);
    unload_hlthunk_api(hlt_api_);
    host_pool_ = nullptr;
    hbm_pool_ = nullptr;
    hbm_shared_pool_ = nullptr;
    compute_ = StreamCtx{};
    async_chain_target_      = 0ULL;
    temp_ecb_ring_.clear();
    chain_group_equal_waits_ = false;
    chain_fold_box_          = false;
    pdma_tx_ = StreamCtx{};
    pdma_rx_ = StreamCtx{};
    sram_base_addr_   = 0ULL;
    sram_size_bytes_  = 0u;
    tpc_completions_  = 0u;
    mme_completions_  = 0u;
    edma_completions_ = 0u;
    rot_completions_  = 0u;
    tpc_sink_sob_idx_ = 0u;
    tpc_sink_sob_lbw_ = 0u;
    tpc_binning_      = TpcBinningInfo{};
    chain_sync_       = ChainSyncState{};
    poisoned_.store(false, std::memory_order_release);
    last_tpc_isa_va_       = 0ULL;
    last_recipe_base0_tpc_ = 0ULL;
    last_recipe_base1_tpc_ = 0ULL;
    last_recipe_base0_mme_ = 0ULL;
    last_recipe_base1_mme_ = 0ULL;
    ++kernel_epoch_;
    ecb_host_ = nullptr;
    scratch_host_ = nullptr;
    ecb_dev_va_ = 0;
    ecb_core_addr_ = 0;
    ecb_hbm_dev_va_ = 0;
    ecb_hbm_core_addr_ = 0;
    ecb_size_ = 16u * 1024u * 1024u;
    ecb_hbm_size_ = 0u;
    scratch_dev_va_ = 0;
    temp_compiled_ = CompiledChainImages{};
    compile_scratch_.reset();
}

HbmAlloc DirectScalCard::alloc_hbm(uint64_t bytes, std::string* err_msg) {
    HbmAlloc out{};
    if (!is_open() || poisoned() || bytes == 0u) return out;

    if (hbm_pool_) {
        const uint64_t aligned_scal = align_up_u64(bytes, 4096ULL);
        auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
        auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
        auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
        void* buf = nullptr;
        if (fn_alloc_buf(hbm_pool_, aligned_scal, &buf) == 0 && buf != nullptr) {
            ScalBufferInfoAbi info{};
            if (fn_buf_info(buf, &info) == 0 && info.device_address != 0ULL) {
                out.scal_buf = buf;
                out.dev_va   = info.device_address;
                out.bytes    = aligned_scal;
                return out;
            }
            fn_free_buf(buf);
        }
    }

    constexpr uint64_t kGaudi2DramPageBytes = 128ULL * 1024ULL * 1024ULL;
    const uint64_t aligned = align_up_u64(bytes, kGaudi2DramPageBytes);
    auto fn_alloc = reinterpret_cast<FnHltDevAlloc>(hlt_api_.hlthunk_device_memory_alloc);
    auto fn_map   = reinterpret_cast<FnHltDevMap>(hlt_api_.hlthunk_device_memory_map);
    auto fn_free  = reinterpret_cast<FnHltDevFree>(hlt_api_.hlthunk_device_memory_free);

    errno = 0;
    uint64_t handle = fn_alloc(fd_, aligned, 0ULL, false, false);
    if (handle == 0ULL) {
        if (err_msg) *err_msg = "HBM alloc failed errno=" + std::to_string(errno);
        return out;
    }
    uint64_t va = fn_map(fd_, handle, 0ULL);
    if (va == 0ULL) {
        fn_free(fd_, handle);
        if (err_msg) *err_msg = "hlthunk_device_memory_map failed";
        return out;
    }
    out.handle = handle;
    out.dev_va = va;
    out.bytes  = aligned;
    return out;
}

void DirectScalCard::free_hbm(HbmAlloc& alloc) noexcept {
    if (!alloc.valid()) return;
    if (alloc.scal_buf && scal_api_.scal_free_buffer) {
        reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer)(alloc.scal_buf);
        alloc = HbmAlloc{};
        return;
    }
    if (fd_ < 0) return;
    if (hlt_api_.hlthunk_memory_unmap) {
        reinterpret_cast<FnHltUnmap>(hlt_api_.hlthunk_memory_unmap)(fd_, alloc.dev_va);
    }
    if (hlt_api_.hlthunk_device_memory_free) {
        reinterpret_cast<FnHltDevFree>(hlt_api_.hlthunk_device_memory_free)(fd_, alloc.handle);
    }
    alloc = HbmAlloc{};
}

uint64_t DirectScalCard::map_host(void* host_ptr, uint64_t bytes, std::string* err_msg) {
    if (!is_open() || poisoned() || !host_ptr || bytes == 0u) return 0ULL;
    auto fn_hmap = reinterpret_cast<FnHltHostMap>(hlt_api_.hlthunk_host_memory_map);
    uint64_t va = fn_hmap(fd_, host_ptr, 0ULL, bytes);
    if (va == 0ULL && err_msg) {
        *err_msg = "hlthunk_host_memory_map(" + std::to_string(bytes) + ") failed";
    }
    return va;
}

void DirectScalCard::unmap_host(uint64_t dev_va) noexcept {
    if (dev_va != 0ULL && fd_ >= 0 && hlt_api_.hlthunk_memory_unmap) {
        reinterpret_cast<FnHltUnmap>(hlt_api_.hlthunk_memory_unmap)(fd_, dev_va);
    }
}

bool DirectScalCard::submit_stream_ccb(StreamCtx& ctx,
                                       const std::vector<uint8_t>& pkt,
                                       uint64_t* out_target,
                                       double* submit_us,
                                       std::string* err_msg,
                                       uint64_t cg_inc) {
    BANZ_TRACE_SPAN("scal_submit",pkt.size());
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || pkt.empty()) return false;
    if (!ctx.sub_align || ctx.ccb_size <= ctx.sub_align ||
        (pkt.size() % ctx.sub_align) != 0u ||
        pkt.size() > ctx.ccb_size - ctx.sub_align) {
        if (err_msg) *err_msg = "CCB packet size invalid or exceeds usable ring capacity";
        return false;
    }

    // enforce CCB consumer credit check so outstanding bytes never wrap
    // `(pi % ccb_size) / sub_align` back to 0 (which firmware treats as an empty ring).
    while (!ctx.inflight.empty() &&
           !native_ring_fits(ctx.ccb_pi, ctx.inflight.front().second, ctx.ccb_size,
                             ctx.sub_align, static_cast<uint32_t>(pkt.size()))) {
        const uint64_t oldest_target = ctx.inflight.front().first;
        if (!wait_stream_cg(ctx, oldest_target, 5000.0, err_msg)) {
            return false;
        }
        if (!ctx.inflight.empty() && ctx.inflight.front().first <= oldest_target) {
            if (err_msg) *err_msg = "Completion did not release CCB credits";
            return false;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto fn_submit = reinterpret_cast<FnScalSubmit>(scal_api_.scal_stream_submit);
    int rc = submit_native_ring(ctx.ccb_host, ctx.ccb_size, ctx.sub_align, ctx.ccb_pi,
        pkt.data(), static_cast<uint32_t>(pkt.size()),
        [&](uint32_t next) { return fn_submit(ctx.stream, next, ctx.sub_align); });
    const auto t1 = std::chrono::steady_clock::now();
    if (submit_us) *submit_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (rc != 0) {
        if (err_msg) *err_msg = "scal_stream_submit failed rc=" + std::to_string(rc);
        return false;
    }
    ctx.cg_target += (cg_inc == 0ULL ? 1ULL : cg_inc);
    ctx.inflight.emplace_back(ctx.cg_target, ctx.ccb_pi - static_cast<uint32_t>(pkt.size()));
    if (out_target) *out_target = ctx.cg_target;
    return true;
}

bool DirectScalCard::wait_stream_cg(StreamCtx& ctx, uint64_t target, double timeout_ms, std::string* err_msg) {
    BANZ_TRACE_SPAN("scal_wait",target);
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || !ctx.cg) return false;
    auto fn_cg_info = reinterpret_cast<FnScalCgInfoV3>(scal_api_.scal_completion_group_get_infoV3);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
    ScalCgInfoV3Abi info{};
    uint64_t spins = 0;
    for (;;) {
        uint64_t cur_val = 0ULL;
        bool used_direct = poll_host_fence_counter_acquire(ctx.host_fence_counter, cur_val);
        if (used_direct && cur_val > ctx.cg_target) {
            ctx.host_fence_counter = nullptr;
            used_direct = false;
        }
        if (!used_direct) {
            int rc = fn_cg_info(ctx.cg, &info);
            if (rc != 0) {
                poisoned_.store(true, std::memory_order_release);
                const std::string msg = "scal_completion_group_get_infoV3 failed rc=" + std::to_string(rc);
                if (err_msg) *err_msg = msg;
                if (abort_) abort_->trigger_abort(module_id_, rc, msg.c_str());
                return false;
            }
            cur_val = info.current_value;
        }
        if (cur_val >= target) {
            if (used_direct && !ctx.host_fence_verified) {
                // One-time fail-safe confirmation against SCAL on the first completed wait.
                int rc = fn_cg_info(ctx.cg, &info);
                if (rc != 0) {
                    poisoned_.store(true, std::memory_order_release);
                    const std::string msg = "scal_completion_group_get_infoV3 failed rc=" + std::to_string(rc);
                    if (err_msg) *err_msg = msg;
                    if (abort_) abort_->trigger_abort(module_id_, rc, msg.c_str());
                    return false;
                }
                if (info.current_value < cur_val) ctx.host_fence_counter = nullptr;
                else ctx.host_fence_verified = true;
                cur_val = info.current_value;
                if (cur_val < target) continue;
            }
            // Never free queue space from an unconfirmed observation.
            while (!ctx.inflight.empty() && ctx.inflight.front().first <= cur_val)
                ctx.inflight.pop_front();
            return true;
        }
        cpu_relax();
        if ((++spins & 0xFFFu) == 0u) {
            // poll cross-rank AbortCoordinator inside spin-wait loop.
            if (abort_ && abort_->is_aborted(abort_epoch_)) {
                poisoned_.store(true, std::memory_order_release);
                if (err_msg) *err_msg = "peer abort detected during CG wait (card poisoned)";
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                if (used_direct) {
                    // Final cross-check against get_infoV3 before declaring timeout.
                    if (fn_cg_info(ctx.cg, &info) == 0) {
                        cur_val = info.current_value;
                        while (!ctx.inflight.empty() && ctx.inflight.front().first <= cur_val) {
                            ctx.inflight.pop_front();
                        }
                        if (cur_val >= target) {
                            ctx.host_fence_counter = nullptr;
                            return true;
                        }
                    }
                }
                poisoned_.store(true, std::memory_order_release);
                const std::string msg = "CG timeout waiting for target=" + std::to_string(target) +
                                        " current=" + std::to_string(cur_val) +
                                        " (cg_idx=" + std::to_string(ctx.cg_index) + ")";
                if (err_msg) *err_msg = msg;
                if (abort_) abort_->trigger_abort(module_id_, kScalTimedOut, msg.c_str());
                return false;
            }
        }
    }
}

bool DirectScalCard::wait_compute_cg(uint64_t target, double timeout_ms, std::string* err_msg) {
    return wait_stream_cg(compute_, target, timeout_ms, err_msg);
}

bool DirectScalCard::try_poll_compute_cg(uint64_t target, uint64_t* out_cur_val) noexcept {
    if (!is_open() || poisoned() || !compute_.cg || !compute_.host_fence_verified) return false;
    uint64_t cur_val = 0ULL;
    if (!poll_host_fence_counter_acquire(compute_.host_fence_counter, cur_val)) return false;
    if (cur_val > compute_.cg_target) {
        compute_.host_fence_counter  = nullptr;
        compute_.host_fence_verified = false;
        return false;
    }
    while (!compute_.inflight.empty() && compute_.inflight.front().first <= cur_val) {
        compute_.inflight.pop_front();
    }
    if (out_cur_val) *out_cur_val = cur_val;
    return cur_val >= target;
}

bool DirectScalCard::submit_compute_ccb(const std::vector<uint8_t>& pkt,
                                        uint64_t* out_target,
                                        double* submit_us,
                                        std::string* err_msg) {
    // Pass-7 P0-1: Arbitrary caller-built compute0 CCBs (FlashAttn, WY, MoE, EP A2A) may update
    // hardware recipe_base0 directly; always reset host trackers so subsequent enqueue_prepared
    // / enqueue_chain calls cannot rely on a stale base cache.
    const bool ok = submit_stream_ccb(compute_, pkt, out_target, submit_us, err_msg);
    reset_recipe_base_trackers();
    return ok;
}

bool DirectScalCard::drain_temp_ecb(std::string* err_msg, double timeout_ms) {
    const uint64_t t = temp_ecb_ring_.max_target();
    if (t == 0ULL) return true;
    if (!wait_compute_cg(t, timeout_ms, err_msg)) return false;
    temp_ecb_ring_.clear();
    return true;
}

bool DirectScalCard::stage_hbm_image(uint64_t dst_hbm_va,
                                     const uint8_t* data,
                                     size_t bytes,
                                     std::string* err_msg) {
    if (!check_ecb_owner_thread(owner_thread_, "stage_hbm_image", err_msg)) return false;
    if (!drain_temp_ecb(err_msg)) return false;
    if (!data || bytes == 0u || !ecb_host_ || ecb_size_ == 0u) {
        if (err_msg) *err_msg = "Invalid HBM image staging parameters";
        return false;
    }
    size_t off = 0u;
    while (off < bytes) {
        const size_t slice = std::min<size_t>(bytes - off, static_cast<size_t>(ecb_size_));
        std::memcpy(ecb_host_, data + off, slice);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!memcpy_h2d(dst_hbm_va + off, ecb_dev_va_, slice, nullptr, err_msg)) {
            return false;
        }
        off += slice;
    }
    return true;
}

bool DirectScalCard::wait_pdma_cg(SchedPdmaDir dir, uint64_t target, double timeout_ms, std::string* err_msg) {
    StreamCtx& ctx = (dir == kPdmaHost2Dev) ? pdma_tx_ : pdma_rx_;
    return wait_stream_cg(ctx, target, timeout_ms, err_msg);
}

bool DirectScalCard::cg_reached(const StreamCtx& ctx, uint64_t target) noexcept {
    if (!is_open() || poisoned() || ctx.cg == nullptr) return false;
    ScalCgInfoV3Abi info{};
    auto fn_cg_info = reinterpret_cast<FnScalCgInfoV3>(scal_api_.scal_completion_group_get_infoV3);
    return fn_cg_info(ctx.cg, &info) == 0 && info.current_value >= target;
}

bool DirectScalCard::pdma_cg_reached(SchedPdmaDir dir, uint64_t target) noexcept {
    return cg_reached((dir == kPdmaHost2Dev) ? pdma_tx_ : pdma_rx_, target);
}

bool DirectScalCard::compute_busy() noexcept {
    return !cg_reached(compute_, compute_.cg_target);
}

bool DirectScalCard::submit_pdma_async(SchedPdmaDir dir,
                                       uint64_t dst_va,
                                       uint64_t src_va,
                                       uint64_t bytes,
                                       uint64_t* out_target,
                                       std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || bytes == 0u || bytes > 0xFFFFFFFFULL) {
        if (err_msg) *err_msg = "Invalid PDMA transfer size";
        return false;
    }
    StreamCtx& ctx = (dir == kPdmaHost2Dev) ? pdma_tx_ : pdma_rx_;
    const uint8_t grp = (dir == kPdmaHost2Dev) ? kScalGroupPdmaTxData : kScalGroupPdmaRx;

    // On Gaudi 2, PDMA_BATCH_TRANSFER with signal_to_cg=1 manages its own CG barrier allocation
    // and signals the CG completion counter ONCE upon actual DMA completion (no separate ALLOC_BARRIER_V2!).
    CommandStreamBuilder ccb;
    ccb.set_command_alignment(ctx.cmd_align);
    SchedPdmaTransferParams xfer{};
    xfer.transfer_size = static_cast<uint32_t>(bytes);
    xfer.src_addr = src_va;
    xfer.dst_addr = dst_va;
    const uint8_t wl_type = select_pdma_workload_type(bytes);
    ccb.emit_pdma_batch(grp, dir, &xfer, 1u, /*signal_to_cg=*/true, ctx.cg_index, /*pay_data=*/0u, wl_type);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder error building PDMA packet";
        return false;
    }
    return submit_stream_ccb(ctx, ccb.bytes(), out_target, nullptr, err_msg);
}

bool DirectScalCard::memcpy_h2d(uint64_t dst_hbm_va,
                                uint64_t src_host_dev_va,
                                uint64_t bytes,
                                double* elapsed_us,
                                std::string* err_msg) {
    BANZ_TRACE_SPAN("H2D",bytes);
    if (!check_not_poisoned(err_msg)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr uint64_t kMaxChunk = 64ULL * 1024ULL * 1024ULL;
    uint64_t off = 0;
    while (off < bytes) {
        const uint64_t chunk = std::min<uint64_t>(kMaxChunk, bytes - off);
        uint64_t target = 0;
        if (!submit_pdma_async(kPdmaHost2Dev, dst_hbm_va + off, src_host_dev_va + off, chunk, &target, err_msg)) {
            return false;
        }
        if (!wait_pdma_cg(kPdmaHost2Dev, target, 5000.0, err_msg)) return false;
        off += chunk;
    }
    if (elapsed_us) {
        *elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool DirectScalCard::memcpy_d2h(uint64_t dst_host_dev_va,
                                uint64_t src_hbm_va,
                                uint64_t bytes,
                                double* elapsed_us,
                                std::string* err_msg) {
    BANZ_TRACE_SPAN("D2H",bytes);
    if (!check_not_poisoned(err_msg)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr uint64_t kMaxChunk = 64ULL * 1024ULL * 1024ULL;
    uint64_t off = 0;
    while (off < bytes) {
        const uint64_t chunk = std::min<uint64_t>(kMaxChunk, bytes - off);
        uint64_t target = 0;
        if (!submit_pdma_async(kPdmaDev2Host, dst_host_dev_va + off, src_hbm_va + off, chunk, &target, err_msg)) {
            return false;
        }
        if (!wait_pdma_cg(kPdmaDev2Host, target, 5000.0, err_msg)) return false;
        off += chunk;
    }
    if (elapsed_us) {
        *elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool DirectScalCard::build_tpc_image(const TpcLaunchParams& params,
                                     bool invalidate_icache,
                                     std::vector<uint8_t>& out_img,
                                     uint32_t& out_dyn_off,
                                     uint32_t& out_stat_off,
                                     std::vector<uint32_t>* out_patch_offsets,
                                     std::string* err_msg,
                                     bool include_warm_variant,
                                     uint32_t* out_warm_stat_off,
                                     uint32_t* out_tpc_cmd_dw_off,
                                     uint32_t* out_warm_shared_delta,
                                     bool* out_single_static) const {
    if (params.kernel_text_hbm_va == 0ULL || params.tensors.empty() || params.tensors.size() > 16u) {
        if (err_msg) *err_msg = "Invalid TpcLaunchParams";
        return false;
    }
    // rate_limit_rst_token == 0 deadlocks Gaudi 2 TPC!
    if (params.wr_rate_limit_rst_token == 0u || params.rd_rate_limit_rst_token == 0u) {
        if (err_msg) {
            *err_msg = "Invalid TpcLaunchParams: wr/rd rate_limit_rst_token must be non-zero (0 deadlocks TPC)";
        }
        return false;
    }
    if (tpc_sink_sob_lbw_ == 0u || tpc_sink_sob_lbw_ == kForbiddenLongMonWaSobLbw) {
        if (err_msg) *err_msg = "Invalid unowned TPC sink SOB LBW address";
        return false;
    }

    const uint32_t n_tpcs = std::max<uint32_t>(1u, std::min<uint32_t>(tpc_completions_, 24u));
    // 16B-aligned static descriptor payload cap strictly below 13-bit EngCmdStaticDescV2::size (8191 B).
    constexpr size_t kMaxChunkBytes = 8160u;

    struct TpcBox {
        uint32_t base[5];
        uint32_t size[5];
    };
    std::vector<std::vector<TpcBox>> per_tpc_boxes(n_tpcs);
    uint32_t g_sz[5], b_sz[5];
    for (int d = 0; d < 5; ++d) {
        g_sz[d] = std::max<uint32_t>(1u, params.grid_size[d]);
        b_sz[d] = std::max<uint32_t>(1u, params.box_size[d]);
    }
    uint32_t box_idx = 0;
    for (uint32_t c4 = 0; c4 < g_sz[4]; c4 += b_sz[4])
    for (uint32_t c3 = 0; c3 < g_sz[3]; c3 += b_sz[3])
    for (uint32_t c2 = 0; c2 < g_sz[2]; c2 += b_sz[2])
    for (uint32_t c1 = 0; c1 < g_sz[1]; c1 += b_sz[1])
    for (uint32_t c0 = 0; c0 < g_sz[0]; c0 += b_sz[0]) {
        TpcBox bx{};
        bx.base[0] = params.base_cord[0] + c0; bx.size[0] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
        bx.base[1] = params.base_cord[1] + c1; bx.size[1] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
        bx.base[2] = params.base_cord[2] + c2; bx.size[2] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
        bx.base[3] = params.base_cord[3] + c3; bx.size[3] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
        bx.base[4] = params.base_cord[4] + c4; bx.size[4] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
        per_tpc_boxes[box_idx % n_tpcs].push_back(bx);
        ++box_idx;
    }

    // Build shared payload split cleanly into <= 8160B chunks at complete QMAN packet boundaries.
    struct PayloadChunk {
        uint32_t             off = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<PayloadChunk> shared_chunks;
    std::vector<std::pair<size_t, uint32_t>> shared_patch_rel; // (chunk_idx, off_in_chunk)
    auto append_shared_group = [&](const std::vector<uint8_t>& grp,
                                   uint32_t* out_chunk_idx = nullptr,
                                   uint32_t* out_in_chunk_off = nullptr) -> bool {
        if (grp.size() > kMaxChunkBytes) return false;
        if (shared_chunks.empty() || shared_chunks.back().bytes.size() + grp.size() > kMaxChunkBytes) {
            shared_chunks.push_back(PayloadChunk{});
            shared_chunks.back().bytes.reserve(std::min<size_t>(kMaxChunkBytes, 1024u));
        }
        const uint32_t cidx = static_cast<uint32_t>(shared_chunks.size() - 1u);
        const uint32_t ioff = static_cast<uint32_t>(shared_chunks.back().bytes.size());
        shared_chunks.back().bytes.insert(shared_chunks.back().bytes.end(), grp.begin(), grp.end());
        if (out_chunk_idx) *out_chunk_idx = cidx;
        if (out_in_chunk_off) *out_in_chunk_off = ioff;
        return true;
    };

    std::vector<uint8_t> grp_tmp;
    grp_tmp.reserve(256u);
    for (size_t ti = 0; ti < params.tensors.size(); ++ti) {
        grp_tmp.clear();
        const uint16_t tbase = static_cast<uint16_t>(kRegTpcTensor0Base + ti * sizeof(BlockTpcTensor));
        const auto* tw = reinterpret_cast<const uint32_t*>(&params.tensors[ti]);
        // Record patch offsets of base_addr_low (WREG32 value @ +0) and base_addr_high (first DW of WREG_BULK @ +8+8).
        const uint32_t lo_rel = static_cast<uint32_t>(grp_tmp.size());
        append_qman_wreg32(grp_tmp, tbase, tw[0], /*swtc=*/false);
        const uint32_t hi_rel = static_cast<uint32_t>(grp_tmp.size() + sizeof(QmanPacketWregBulkHdr));
        append_qman_wreg_bulk(grp_tmp, static_cast<uint16_t>(tbase + 4u), tw + 1, /*num_qwords=*/9u, /*swtc=*/false);
        append_qman_wreg32(grp_tmp, static_cast<uint16_t>(tbase + 76u), tw[19], /*swtc=*/false);
        uint32_t cidx = 0u, ioff = 0u;
        if (!append_shared_group(grp_tmp, &cidx, &ioff)) {
            if (err_msg) *err_msg = "TPC tensor packet group exceeds 8160B static desc chunk limit";
            return false;
        }
        if (out_patch_offsets) {
            shared_patch_rel.emplace_back(cidx, ioff + lo_rel);
            shared_patch_rel.emplace_back(cidx, ioff + hi_rel);
        }
    }

    // route unconsumed TPC completion write (add +0) to our OWNED `compute_gp_sos` SOB.
    grp_tmp.clear();
    append_qman_wreg32(grp_tmp, kRegTpcSyncObjMessage, 0x80000000u, /*swtc=*/false);
    append_qman_wreg32(grp_tmp, kRegTpcSyncObjAddr,    tpc_sink_sob_lbw_, /*swtc=*/false);
    BlockTpcNonTensorDesc nt = make_tpc_non_tensor_desc(
        params.kernel_text_hbm_va,
        params.srfs.empty() ? nullptr : params.srfs.data(),
        static_cast<uint32_t>(params.srfs.size()),
        params.small_vlm,
        params.wr_rate_limit_rst_token,
        params.rd_rate_limit_rst_token);
    const auto* nt_words = reinterpret_cast<const uint32_t*>(&nt);
    append_qman_wreg32(grp_tmp, kRegTpcNonTensorBase, nt_words[0], /*swtc=*/false);
    append_qman_wreg_bulk(grp_tmp, static_cast<uint16_t>(kRegTpcNonTensorBase + 4u), nt_words + 1, /*num_qwords=*/26u, /*swtc=*/false);

    // H1 Tier 1 #4 / invalidate D/L/T caches always (bits 1..3 = 0x0E);
    // set bit 0 (`icache_invalidate`) ONLY on cold kernel switch or after `invalidate_tpc_icache()`.
    const uint32_t cmd_in_grp = static_cast<uint32_t>(grp_tmp.size());
    QmanPacketWreg32 cmd_pkt{};
    cmd_pkt.value       = invalidate_icache ? 0x0Fu : 0x0Eu;
    cmd_pkt.reg_offset  = kRegTpcCmd;
    cmd_pkt.opcode      = kQmanWreg32;
    cmd_pkt.eng_barrier = 1u;
    cmd_pkt.msg_barrier = 1u;
    {
        const auto* pp = reinterpret_cast<const uint8_t*>(&cmd_pkt);
        grp_tmp.insert(grp_tmp.end(), pp, pp + sizeof(cmd_pkt));
    }
    uint32_t cmd_cidx = 0u, cmd_ioff = 0u;
    if (!append_shared_group(grp_tmp, &cmd_cidx, &cmd_ioff)) {
        if (err_msg) *err_msg = "TPC non-tensor packet group exceeds 8160B static desc chunk limit";
        return false;
    }
    cmd_ioff += cmd_in_grp;

    // Build per-TPC box payloads, splitting across multiple <= 8160B chunks at box boundaries.
    // SWTC=1 is set ONLY on the very last box of the very last chunk for each TPC.
    std::vector<std::vector<PayloadChunk>> tpc_chunks(n_tpcs);
    std::vector<uint8_t> box_tmp;
    box_tmp.reserve(112u);
    for (uint32_t tid = 0; tid < n_tpcs; ++tid) {
        auto& chunks = tpc_chunks[tid];
        const auto& boxes = per_tpc_boxes[tid];
        if (boxes.empty()) {
            PayloadChunk pc{};
            const uint32_t nop_swtc[2] = {0x00000000u, 0xCA000000u};
            const auto* np = reinterpret_cast<const uint8_t*>(nop_swtc);
            pc.bytes.insert(pc.bytes.end(), np, np + sizeof(nop_swtc));
            chunks.push_back(std::move(pc));
        } else {
            for (size_t bi = 0; bi < boxes.size(); ++bi) {
                box_tmp.clear();
                const TpcBox& bx = boxes[bi];
                for (int d = 0; d < 5; ++d) {
                    append_qman_wreg32(box_tmp, static_cast<uint16_t>(0xBAECu + d * 8u),      bx.base[d], /*swtc=*/false);
                    append_qman_wreg32(box_tmp, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), bx.size[d], /*swtc=*/false);
                }
                append_qman_wreg32(box_tmp, kRegTpcExecute, 1u, /*swtc=*/false);
                const bool is_last = (bi + 1u == boxes.size());
                const uint32_t nop_pkt[2] = {0x00000000u, is_last ? 0xEA000000u : 0xAA000000u};
                const auto* np = reinterpret_cast<const uint8_t*>(nop_pkt);
                box_tmp.insert(box_tmp.end(), np, np + sizeof(nop_pkt));
                if (chunks.empty() || chunks.back().bytes.size() + box_tmp.size() > kMaxChunkBytes) {
                    chunks.push_back(PayloadChunk{});
                    chunks.back().bytes.reserve(std::min<size_t>(kMaxChunkBytes, 256u));
                }
                chunks.back().bytes.insert(chunks.back().bytes.end(), box_tmp.begin(), box_tmp.end());
            }
        }
    }

    auto build_stat_ecb = [&](uint32_t shared_delta) {
        EngineEcbBuilder sb;
        sb.begin(/*topology_start=*/true);
        for (const auto& sc : shared_chunks) {
            sb.emit_static_desc(kCpuIndexAll, /*addr_index=*/1u, sc.off + shared_delta,
                                static_cast<uint16_t>(sc.bytes.size()), /*yield=*/false);
        }
        for (uint32_t tid = 0; tid < n_tpcs; ++tid) {
            for (const auto& tc : tpc_chunks[tid]) {
                sb.emit_static_desc(static_cast<uint8_t>(tid), /*addr_index=*/1u,
                                    tc.off, static_cast<uint16_t>(tc.bytes.size()), /*yield=*/false);
            }
        }
        sb.finish_256();
        return sb;
    };

    // Pass 1: measure multi-chunk static ECB byte length (independent of payload offsets).
    EngineEcbBuilder probe_ecb = build_stat_ecb(0u);
    if (probe_ecb.has_error() || probe_ecb.size() == 0u || (probe_ecb.size() % kEcbChunkBytes) != 0u) {
        if (err_msg) *err_msg = "TPC static ECB exceeds 24-bit list_size limit or encoding error";
        return false;
    }
    const uint32_t stat_bytes  = static_cast<uint32_t>(probe_ecb.size());
    const uint32_t stat_chunks = stat_bytes / kEcbChunkBytes;

    const bool dual_icache        = include_warm_variant && invalidate_icache;
    constexpr uint32_t kDynOff    = 0x000u;
    constexpr uint32_t kStaticOff = 0x100u;
    if (dual_icache && (1u + stat_chunks) > 0xFFFFu) {
        if (err_msg) *err_msg = "TPC warm static ECB offset exceeds 16-bit chunk limit";
        return false;
    }
    const uint32_t warm_stat_off  = dual_icache ? (kStaticOff + stat_bytes) : 0u;
    const uint32_t shared_off     = kStaticOff + (dual_icache ? 2u : 1u) * stat_bytes;
    out_dyn_off  = kDynOff;
    out_stat_off = kStaticOff;
    if (out_warm_stat_off) {
        *out_warm_stat_off = dual_icache ? warm_stat_off : (invalidate_icache ? 0u : kStaticOff);
    }
    if (out_single_static) {
        *out_single_static = (stat_chunks == 1u);
    }

    // Pass 2: assign 64B-aligned byte offsets to cold shared, optional warm shared, and per-TPC chunks.
    uint64_t cur_off = shared_off;
    for (auto& sc : shared_chunks) {
        sc.off = static_cast<uint32_t>(cur_off);
        cur_off = align_up_u64(cur_off + sc.bytes.size(), 64ULL);
    }
    const uint64_t shared_span = cur_off - shared_off;
    const uint32_t warm_delta  = dual_icache ? static_cast<uint32_t>(shared_span) : 0u;
    if (dual_icache) {
        cur_off += shared_span;
    }
    if (out_warm_shared_delta) {
        *out_warm_shared_delta = warm_delta;
    }
    if (out_tpc_cmd_dw_off) {
        *out_tpc_cmd_dw_off = shared_chunks[cmd_cidx].off + cmd_ioff;
    }
    if (out_patch_offsets) {
        out_patch_offsets->clear();
        out_patch_offsets->reserve(shared_patch_rel.size());
        for (const auto& pr : shared_patch_rel) {
            out_patch_offsets->push_back(shared_chunks[pr.first].off + pr.second);
        }
    }
    for (uint32_t tid = 0; tid < n_tpcs; ++tid) {
        for (auto& tc : tpc_chunks[tid]) {
            if (cur_off > 0xFFFFFFFFULL) {
                if (err_msg) *err_msg = "TPC ECB image exceeds 32-bit addr_offset limit";
                return false;
            }
            tc.off = static_cast<uint32_t>(cur_off);
            cur_off = align_up_u64(cur_off + tc.bytes.size(), 64ULL);
        }
    }

    const uint64_t stage_bytes64 = align_up_u64(cur_off, static_cast<uint64_t>(kEcbChunkBytes));
    // Guard against unreasonable host/device allocation (> 64 MiB).
    if (stage_bytes64 > (64ULL * 1024ULL * 1024ULL)) {
        if (err_msg) {
            *err_msg = "TPC ECB image size " + std::to_string(stage_bytes64) + " B exceeds 64 MiB safety cap";
        }
        return false;
    }
    const uint32_t stage_bytes = static_cast<uint32_t>(stage_bytes64);

    EngineEcbBuilder dyn_ecb;
    dyn_ecb.begin(/*topology_start=*/true);
    dyn_ecb.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn_ecb.finish_256();

    EngineEcbBuilder stat_ecb = build_stat_ecb(0u);
    EngineEcbBuilder stat_ecb_warm;
    if (dual_icache) {
        stat_ecb_warm = build_stat_ecb(warm_delta);
    }
    if (dyn_ecb.has_error() || stat_ecb.has_error() || (dual_icache && stat_ecb_warm.has_error()) ||
        dyn_ecb.size() != kEcbChunkBytes || stat_ecb.size() != stat_bytes ||
        (dual_icache && stat_ecb_warm.size() != stat_bytes)) {
        if (err_msg) *err_msg = "TPC ECB chunk encoding verification failed";
        return false;
    }

    out_img.assign(stage_bytes, 0u);
    std::memcpy(out_img.data() + kDynOff,    dyn_ecb.bytes().data(),  dyn_ecb.size());
    std::memcpy(out_img.data() + kStaticOff, stat_ecb.bytes().data(), stat_ecb.size());
    for (const auto& sc : shared_chunks) {
        std::memcpy(out_img.data() + sc.off, sc.bytes.data(), sc.bytes.size());
    }
    if (dual_icache) {
        std::memcpy(out_img.data() + warm_stat_off, stat_ecb_warm.bytes().data(), stat_ecb_warm.size());
        for (const auto& sc : shared_chunks) {
            std::memcpy(out_img.data() + sc.off + warm_delta, sc.bytes.data(), sc.bytes.size());
        }
        QmanPacketWreg32 warm_cmd = cmd_pkt;
        warm_cmd.value = 0x0Eu; // D/L/T invalidate ONLY; preserve warm TPC I-cache!
        std::memcpy(out_img.data() + shared_chunks[cmd_cidx].off + warm_delta + cmd_ioff,
                    &warm_cmd, sizeof(warm_cmd));
    }
    for (uint32_t tid = 0; tid < n_tpcs; ++tid) {
        for (const auto& tc : tpc_chunks[tid]) {
            std::memcpy(out_img.data() + tc.off, tc.bytes.data(), tc.bytes.size());
        }
    }
    return true;
}

bool DirectScalCard::build_mme_image(const MmeDescriptorTemplate& tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint64_t addr_cout1,
                                     std::vector<uint8_t>& out_img,
                                     uint32_t& out_dyn_off,
                                     uint32_t& out_stat_off,
                                     uint16_t& out_eng_offset_chunks,
                                     bool& out_single_static,
                                     std::vector<uint32_t>* out_patch_offsets,
                                     std::string* err_msg) const {
    // 16B-aligned static descriptor chunk cap strictly below 13-bit EngCmdStaticDescV2::size (8191 B).
    // Each MME activation is 784 B -> up to 10 complete activations (7840 B) per EngCmdStaticDescV2.
    constexpr size_t kMaxChunkBytes = 8160u;

    struct EngChunk {
        uint8_t              cpu_index = 0u;
        uint32_t             rel_off   = 0u; // Relative to payload_base
        std::vector<uint8_t> bytes;
    };
    struct EngList {
        uint8_t               cpu_index = 0u;
        std::vector<EngChunk> chunks;
    };
    std::vector<EngList> eng_lists;
    std::vector<uint32_t> rel_patches;
    uint64_t cur_rel_off = 0ULL;

    auto encode_activation = [&](std::vector<uint8_t>& act_pkt,
                                 const std::array<uint32_t, kGaudi2MmeDescDwords>& raw_dw,
                                 int64_t da, int64_t db, int64_t dc, int64_t dc1,
                                 bool is_last,
                                 uint32_t& out_cout1_rel,
                                 uint32_t& out_c0ab_rel) -> bool {
        act_pkt.clear();
        MmeDescriptorTemplate tmp = tmpl;
        tmp.dwords = raw_dw;
        std::array<uint32_t, kGaudi2MmeDescDwords> patched{};
        // propagate per-activation base deltas and reject storeEn1=1 without Cout1!
        if (!tmp.patch_into(addr_a, addr_b, addr_c, /*sob_addr=*/0u, patched,
                            addr_cout1, da, db, dc, dc1)) {
            if (err_msg) {
                *err_msg = "MME descriptor has storeEn1=1 (dual output) but addr_cout1 == 0";
            }
            return false;
        }
        // Disable MME internal SOB signaling (bit 6 = SIGNAL_EN0, bit 14 = SIGNAL_EN1, bit 17 = SLAVE_SIGNAL_EN);
        // QMAN eng_barrier + DISPATCH_BARRIER handles completion synchronization cleanly.
        patched[80] &= ~(0x40u | 0x4000u | 0x20000u);

        // Self-satisfying fence prefix on CP4 (`CP_FENCE2_RDATA_4` 0xA2C8 = 1 + FENCE id=2)
        // + Cout1(0xB008, 1 QW) + Cout0/A/B(0xB010, 3 QW) + desc body(0xB028, 87 QW)
        // + direct MME_CTRL_LO_CMD commit (0xB004 = 0x3FF) + QMAN NOP(EB=1, MB=1, SWTC=is_last).
        const uint32_t qman_delay[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
        const auto* dp = reinterpret_cast<const uint8_t*>(qman_delay);
        act_pkt.insert(act_pkt.end(), dp, dp + sizeof(qman_delay));
        out_cout1_rel = static_cast<uint32_t>(act_pkt.size() + sizeof(QmanPacketWregBulkHdr));
        append_qman_wreg_bulk(act_pkt, kRegMmeBaseAddrCout1Lo,        patched.data() + 0, /*num_qwords=*/1u,  /*swtc=*/false);
        out_c0ab_rel  = static_cast<uint32_t>(act_pkt.size() + sizeof(QmanPacketWregBulkHdr));
        append_qman_wreg_bulk(act_pkt, kRegMmeBaseAddrCout1Lo + 0x8,  patched.data() + 2, /*num_qwords=*/3u,  /*swtc=*/false);
        append_qman_wreg_bulk(act_pkt, kRegMmeBaseAddrCout1Lo + 0x20, patched.data() + 8, /*num_qwords=*/87u, /*swtc=*/false);
        append_qman_wreg32(act_pkt, kRegMmeCtrlLoCmd, kMmeCommitAllMask, /*swtc=*/false);
        const uint32_t nop_eb[2] = {0x00000000u, is_last ? 0xEA000000u : 0xAA000000u};
        const auto* np = reinterpret_cast<const uint8_t*>(nop_eb);
        act_pkt.insert(act_pkt.end(), np, np + sizeof(nop_eb));
        if (act_pkt.size() > kMaxChunkBytes) {
            if (err_msg) *err_msg = "Single MME activation exceeds 8160B static desc chunk limit";
            return false;
        }
        return true;
    };

    auto flush_chunk = [&](EngList& el, std::vector<uint8_t>& chunk_buf) -> bool {
        if (chunk_buf.empty()) return true;
        if (chunk_buf.size() > kMaxEngStaticDescBytes || cur_rel_off > 0xFFFFFFFFULL) {
            if (err_msg) *err_msg = "MME static chunk exceeds hardware size or offset limit";
            return false;
        }
        EngChunk ec{};
        ec.cpu_index = el.cpu_index;
        ec.rel_off   = static_cast<uint32_t>(cur_rel_off);
        ec.bytes     = std::move(chunk_buf);
        chunk_buf.clear();
        cur_rel_off = align_up_u64(cur_rel_off + ec.bytes.size(), 64ULL);
        el.chunks.push_back(std::move(ec));
        return true;
    };

    std::vector<uint8_t> act_pkt;
    act_pkt.reserve(832u);
    if (!tmpl.descs.empty()) {
        std::vector<const MmeEngineDesc*> per_eng[2];
        for (const auto& ed : tmpl.descs) {
            if (ed.engine_id >= 2u) {
                if (err_msg) *err_msg = "Unsupported MME engine_id=" + std::to_string(ed.engine_id);
                return false;
            }
            per_eng[ed.engine_id].push_back(&ed);
        }
        for (uint8_t eid = 0u; eid < 2u; ++eid) {
            auto& list = per_eng[eid];
            if (list.empty()) continue;
            std::sort(list.begin(), list.end(),
                      [](const MmeEngineDesc* a, const MmeEngineDesc* b) { return a->activation < b->activation; });
            EngList el{};
            el.cpu_index = eid;
            std::vector<uint8_t> chunk_buf;
            chunk_buf.reserve(std::min<size_t>(kMaxChunkBytes, list.size() * 832u));
            for (size_t ai = 0; ai < list.size(); ++ai) {
                uint32_t c1_rel = 0u, c0ab_rel = 0u;
                // SWTC=1 ONLY on the very last activation of the very last chunk for this engine.
                if (!encode_activation(act_pkt, list[ai]->dwords,
                                       list[ai]->delta_a, list[ai]->delta_b,
                                       list[ai]->delta_c, list[ai]->delta_cout1,
                                       /*is_last=*/(ai + 1u == list.size()),
                                       c1_rel, c0ab_rel)) {
                    return false;
                }
                if (!chunk_buf.empty() && chunk_buf.size() + act_pkt.size() > kMaxChunkBytes) {
                    if (!flush_chunk(el, chunk_buf)) return false;
                    chunk_buf.reserve(std::min<size_t>(kMaxChunkBytes, (list.size() - ai) * 832u));
                }
                const uint32_t act_base_rel = static_cast<uint32_t>(cur_rel_off + chunk_buf.size());
                chunk_buf.insert(chunk_buf.end(), act_pkt.begin(), act_pkt.end());
                if (out_patch_offsets) {
                    rel_patches.push_back(act_base_rel + c1_rel);          // Cout1 (64-bit)
                    rel_patches.push_back(act_base_rel + c0ab_rel + 0u);   // Cout0 (64-bit)
                    rel_patches.push_back(act_base_rel + c0ab_rel + 8u);   // A     (64-bit)
                    rel_patches.push_back(act_base_rel + c0ab_rel + 16u);  // B     (64-bit)
                }
            }
            if (!flush_chunk(el, chunk_buf)) return false;
            eng_lists.push_back(std::move(el));
        }
    }
    if (eng_lists.empty()) {
        EngList el{};
        el.cpu_index = kCpuIndexAll;
        uint32_t c1_rel = 0u, c0ab_rel = 0u;
        if (!encode_activation(act_pkt, tmpl.dwords, 0, 0, 0, 0, /*is_last=*/true, c1_rel, c0ab_rel)) {
            return false;
        }
        const uint32_t act_base_rel = static_cast<uint32_t>(cur_rel_off);
        std::vector<uint8_t> chunk_buf = act_pkt;
        if (!flush_chunk(el, chunk_buf)) return false;
        if (out_patch_offsets) {
            rel_patches.push_back(act_base_rel + c1_rel);
            rel_patches.push_back(act_base_rel + c0ab_rel + 0u);
            rel_patches.push_back(act_base_rel + c0ab_rel + 8u);
            rel_patches.push_back(act_base_rel + c0ab_rel + 16u);
        }
        eng_lists.push_back(std::move(el));
    }

    // Pass 1: measure per-engine static ECB chunk counts so eng0 & eng1 share equal chunk stride.
    uint32_t max_stat_chunks = 1u;
    for (const auto& el : eng_lists) {
        EngineEcbBuilder probe;
        probe.begin(/*topology_start=*/true);
        for (const auto& ec : el.chunks) {
            probe.emit_static_desc(ec.cpu_index, /*addr_index=*/1u, 0u,
                                   static_cast<uint16_t>(ec.bytes.size()), /*yield=*/false);
        }
        probe.finish_256();
        if (probe.has_error() || probe.size() == 0u || (probe.size() % kEcbChunkBytes) != 0u) {
            if (err_msg) *err_msg = "MME static ECB exceeds 24-bit list_size limit or encoding error";
            return false;
        }
        max_stat_chunks = std::max<uint32_t>(max_stat_chunks, probe.chunk_count());
    }
    if (max_stat_chunks > 0xFFFFu) {
        if (err_msg) *err_msg = "MME per-engine static ECB stride exceeds 16-bit chunk limit";
        return false;
    }

    const bool per_engine_static   = (eng_lists.size() == 2u);
    constexpr uint32_t kDynOff     = 0x100u;
    constexpr uint32_t kStaticOff  = 0x200u;
    const uint32_t per_eng_bytes   = max_stat_chunks * kEcbChunkBytes;
    const uint32_t total_stat_area = per_engine_static ? (2u * per_eng_bytes) : std::max<uint32_t>(0x200u, per_eng_bytes);
    const uint32_t payload_base    = kStaticOff + total_stat_area;
    const uint64_t stage_bytes64   = align_up_u64(static_cast<uint64_t>(payload_base) + cur_rel_off,
                                                  static_cast<uint64_t>(kEcbChunkBytes));
    if (stage_bytes64 > (64ULL * 1024ULL * 1024ULL)) {
        if (err_msg) {
            *err_msg = "MME ECB image size " + std::to_string(stage_bytes64) + " B exceeds 64 MiB safety cap";
        }
        return false;
    }

    out_dyn_off           = kDynOff;
    out_stat_off          = kStaticOff;
    out_eng_offset_chunks = per_engine_static ? static_cast<uint16_t>(max_stat_chunks) : 0u;
    out_single_static     = (max_stat_chunks == 1u);

    if (out_patch_offsets) {
        out_patch_offsets->clear();
        out_patch_offsets->reserve(rel_patches.size());
        for (uint32_t r : rel_patches) {
            out_patch_offsets->push_back(payload_base + r);
        }
    }

    out_img.assign(static_cast<size_t>(stage_bytes64), 0u);

    EngineEcbBuilder dyn_ecb;
    dyn_ecb.begin(/*topology_start=*/true);
    dyn_ecb.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn_ecb.finish_256();
    if (dyn_ecb.has_error() || dyn_ecb.size() != kEcbChunkBytes) {
        if (err_msg) *err_msg = "MME dynamic ECB chunk overflow";
        return false;
    }
    std::memcpy(out_img.data() + kDynOff, dyn_ecb.bytes().data(), dyn_ecb.size());

    for (size_t i = 0; i < eng_lists.size(); ++i) {
        const auto& el = eng_lists[i];
        EngineEcbBuilder stat_ecb;
        stat_ecb.begin(/*topology_start=*/true);
        for (const auto& ec : el.chunks) {
            stat_ecb.emit_static_desc(ec.cpu_index, /*addr_index=*/1u,
                                      payload_base + ec.rel_off,
                                      static_cast<uint16_t>(ec.bytes.size()), /*yield=*/false);
        }
        stat_ecb.pad_to_chunks(max_stat_chunks);
        if (stat_ecb.has_error() || stat_ecb.size() != per_eng_bytes) {
            if (err_msg) *err_msg = "MME static ECB chunk encoding verification failed";
            return false;
        }
        std::memcpy(out_img.data() + kStaticOff + i * per_eng_bytes, stat_ecb.bytes().data(), stat_ecb.size());
        for (const auto& ec : el.chunks) {
            std::memcpy(out_img.data() + payload_base + ec.rel_off, ec.bytes.data(), ec.bytes.size());
        }
    }
    return true;
}

bool DirectScalCard::prepare_tpc_launch(const TpcLaunchParams& params,
                                        PreparedLaunch& out,
                                        std::string* err_msg,
                                        bool invalidate_icache) {
    free_prepared_launch(out);
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }

    std::vector<uint8_t> img;
    uint32_t dyn_off = 0u, stat_off = 0u, warm_stat_off = 0u, cmd_dw_off = 0u, warm_delta = 0u;
    bool single_static = true;
    std::vector<uint32_t> patches;
    // Build dual cold (0x0F) + warm (0x0E) static ECB variants when `invalidate_icache == true`
    // so repeated prepared TPC launches skip bit 0 (`icache_invalidate`) with ZERO PDMA staging!
    if (!build_tpc_image(params, invalidate_icache, img, dyn_off, stat_off, &patches, err_msg,
                         /*include_warm_variant=*/invalidate_icache,
                         &warm_stat_off, &cmd_dw_off, &warm_delta, &single_static)) {
        return false;
    }

    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    bool use_hbm      = (hbm_shared_pool_ != nullptr);

    void* buf = use_hbm ? alloc_launch_buffer(hbm_shared_pool_, img.size()) : nullptr;
    if (!buf && host_pool_ != nullptr && fn_alloc_buf != nullptr) {
        if (fn_alloc_buf(host_pool_, LaunchBufferPool::class_bytes(img.size()), &buf) == 0 && buf) {
            use_hbm = false;
        } else {
            buf = nullptr;
        }
    }
    if (!buf) {
        if (err_msg) *err_msg = "scal_allocate_buffer(PreparedLaunch TPC) failed";
        return false;
    }
    ScalBufferInfoAbi info{};
    if (fn_buf_info(buf, &info) != 0 || info.device_address == 0ULL) {
        fn_free_buf(buf);
        if (err_msg) *err_msg = "scal_buffer_get_info(PreparedLaunch TPC) failed";
        return false;
    }

    if (use_hbm) {
        if (!stage_hbm_image(info.device_address, img.data(), img.size(), err_msg)) {
            fn_free_buf(buf);
            return false;
        }
    } else {
        if (!info.host_address) {
            fn_free_buf(buf);
            if (err_msg) *err_msg = "PreparedLaunch host_shared buffer has null host_address";
            return false;
        }
        std::memcpy(info.host_address, img.data(), img.size());
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }

    out.hbm_scal_buf            = buf;
    out.owner_scal              = scal_;
    out.owner_instance_id       = scal_instance_id_;
    out.exec_dev_va             = info.device_address;
    out.dyn_core_addr           = info.core_address + dyn_off;
    out.static_chunks           = static_cast<uint16_t>((stat_off - dyn_off) / kEcbChunkBytes);
    out.warm_static_chunks      = (warm_stat_off != 0u)
                                      ? static_cast<uint16_t>((warm_stat_off - dyn_off) / kEcbChunkBytes)
                                      : 0u;
    out.eng_offset_chunks       = 0u;
    out.image_bytes             = static_cast<uint32_t>(img.size());
    out.tpc_cmd_dw_offset       = cmd_dw_off;
    out.warm_shared_delta       = warm_delta;
    out.engine_group            = kScalGroupTpc;
    out.single_static           = single_static;
    out.single_dynamic          = true;
    out.has_cold_icache_variant = invalidate_icache;
    out.in_host_pool            = !use_hbm;
    out.kernel_epoch            = kernel_epoch_;
    out.code_hash               = params.code_hash;
    out.tpc_kernel_va           = params.kernel_text_hbm_va;
    out.patch_offsets           = std::move(patches);
    return true;
}

bool DirectScalCard::prepare_mme_launch(const MmeDescriptorTemplate& tmpl,
                                        uint64_t addr_a,
                                        uint64_t addr_b,
                                        uint64_t addr_c,
                                        PreparedLaunch& out,
                                        std::string* err_msg,
                                        uint64_t addr_cout1) {
    free_prepared_launch(out);
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }

    std::vector<uint8_t> img;
    uint32_t dyn_off = 0u, stat_off = 0u;
    uint16_t eng_offset_chunks = 0u;
    bool single_static = true;
    std::vector<uint32_t> patches;
    if (!build_mme_image(tmpl, addr_a, addr_b, addr_c, addr_cout1,
                         img, dyn_off, stat_off, eng_offset_chunks, single_static, &patches, err_msg)) {
        return false;
    }

    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    bool use_hbm      = (hbm_shared_pool_ != nullptr);

    void* buf = use_hbm ? alloc_launch_buffer(hbm_shared_pool_, img.size()) : nullptr;
    if (!buf && host_pool_ != nullptr && fn_alloc_buf != nullptr) {
        if (fn_alloc_buf(host_pool_, LaunchBufferPool::class_bytes(img.size()), &buf) == 0 && buf) {
            use_hbm = false;
        } else {
            buf = nullptr;
        }
    }
    if (!buf) {
        if (err_msg) *err_msg = "scal_allocate_buffer(PreparedLaunch MME) failed";
        return false;
    }
    ScalBufferInfoAbi info{};
    if (fn_buf_info(buf, &info) != 0 || info.device_address == 0ULL) {
        fn_free_buf(buf);
        if (err_msg) *err_msg = "scal_buffer_get_info(PreparedLaunch MME) failed";
        return false;
    }

    if (use_hbm) {
        if (!stage_hbm_image(info.device_address, img.data(), img.size(), err_msg)) {
            fn_free_buf(buf);
            return false;
        }
    } else {
        if (!info.host_address) {
            fn_free_buf(buf);
            if (err_msg) *err_msg = "PreparedLaunch host_shared buffer has null host_address";
            return false;
        }
        std::memcpy(info.host_address, img.data(), img.size());
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }

    out.hbm_scal_buf            = buf;
    out.owner_scal              = scal_;
    out.owner_instance_id       = scal_instance_id_;
    out.exec_dev_va             = info.device_address;
    out.dyn_core_addr           = info.core_address + dyn_off;
    out.static_chunks           = static_cast<uint16_t>((stat_off - dyn_off) / kEcbChunkBytes);
    out.warm_static_chunks      = 0u;
    out.eng_offset_chunks       = eng_offset_chunks;
    out.image_bytes             = static_cast<uint32_t>(img.size());
    out.tpc_cmd_dw_offset       = 0u;
    out.warm_shared_delta       = 0u;
    out.engine_group            = kScalGroupMme;
    out.single_static           = single_static;
    out.single_dynamic          = true;
    out.has_cold_icache_variant = true;
    out.in_host_pool            = !use_hbm;
    out.kernel_epoch            = kernel_epoch_;
    out.code_hash               = fnv1a_64_bytes(img.data(), img.size());
    out.tpc_kernel_va           = 0ULL;
    out.patch_offsets           = std::move(patches);
    return true;
}

// Launch images come from the pool of freed ones first; SCAL is asked only on a miss, and once more after the pool
// gave everything back, so kept buffers can never be the reason an allocation fails.
void* DirectScalCard::alloc_launch_buffer(void* scal_pool, uint64_t bytes) noexcept {
    if (void* kept = launch_pool_.take(bytes)) return kept;
    auto fn_alloc = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    void* buf = nullptr;
    if (fn_alloc(scal_pool, LaunchBufferPool::class_bytes(bytes), &buf) == 0 && buf) return buf;
    if (trim_launch_buffers() == 0ULL) return nullptr;
    buf = nullptr;
    return (fn_alloc(scal_pool, LaunchBufferPool::class_bytes(bytes), &buf) == 0) ? buf : nullptr;
}

uint64_t DirectScalCard::trim_launch_buffers() noexcept {
    if (!scal_ || !scal_api_.scal_free_buffer) return 0ULL;
    auto fn_free = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    return launch_pool_.drain([fn_free](void* buf) noexcept { fn_free(buf); });
}

void DirectScalCard::free_prepared_launch(PreparedLaunch& pl) noexcept {
    // skip `scal_free_buffer` if owning `scal_` instance was already closed/reopened.
    if (pl.hbm_scal_buf && scal_api_.scal_free_buffer &&
        pl.owner_scal != nullptr && pl.owner_scal == scal_ &&
        pl.owner_instance_id != 0ULL && pl.owner_instance_id == scal_instance_id_) {
        if (pl.in_host_pool || !launch_pool_.put(pl.hbm_scal_buf, pl.image_bytes)) {
            reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer)(pl.hbm_scal_buf);
        }
    }
    pl = PreparedLaunch{};
}

bool DirectScalCard::validate_and_select_prepared_chunks(const PreparedLaunch& pl,
                                                         uint64_t expected_code_hash,
                                                         uint16_t& out_static_chunks,
                                                         std::string* err_msg) const {
    if (!check_not_poisoned(err_msg)) return false;
    if (!pl.valid()) {
        if (err_msg) *err_msg = "PreparedLaunch is invalid";
        return false;
    }
    // Never skip owner check when `pl.owner_scal == nullptr` (matches
    // `enqueue_chain_impl` verbatim). On any open card (`scal_ != nullptr`, `scal_instance_id_ != 0`),
    // an unowned `owner_scal == nullptr` or zero `owner_instance_id` always fails closed.
    if (pl.owner_scal != scal_ || pl.owner_instance_id != scal_instance_id_) {
        if (err_msg) {
            *err_msg = (pl.owner_scal == nullptr)
                           ? "PreparedLaunch has null owner_scal (refusing unowned launch)"
                           : "Stale PreparedLaunch belongs to a closed or different DirectScalCard instance";
        }
        return false;
    }
    if (pl.kernel_epoch != kernel_epoch_) {
        if (err_msg) {
            *err_msg = "Stale PreparedLaunch kernel_epoch=" + std::to_string(pl.kernel_epoch) +
                       " != active kernel_epoch=" + std::to_string(kernel_epoch_) +
                       " (re-prepare after hot-swap/invalidate_tpc_icache)";
        }
        return false;
    }
    if (expected_code_hash != 0ULL && pl.code_hash != expected_code_hash) {
        if (err_msg) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "PreparedLaunch code_hash mismatch: prepared=0x%016llx != expected=0x%016llx "
                          "(re-prepare after kernel hot-swap)",
                          static_cast<unsigned long long>(pl.code_hash),
                          static_cast<unsigned long long>(expected_code_hash));
            *err_msg = buf;
        }
        return false;
    }

    out_static_chunks = pl.static_chunks;
    if (pl.engine_group == kScalGroupTpc) {
        const bool need_icache_inv =
            (pl.tpc_kernel_va == 0ULL || last_tpc_isa_va_ != pl.tpc_kernel_va);
        if (!need_icache_inv && pl.warm_static_chunks != 0u) {
            out_static_chunks = pl.warm_static_chunks;
        } else if (need_icache_inv && !pl.has_cold_icache_variant) {
            if (err_msg) {
                *err_msg = "PreparedLaunch TPC image lacks cold icache_invalidate variant "
                           "(refusing cold/post-swap launch without I-cache invalidation)";
            }
            return false;
        }
    }
    return true;
}

bool DirectScalCard::enqueue_prepared(CommandStreamBuilder& ccb,
                                      const PreparedLaunch& pl,
                                      std::string* err_msg,
                                      uint64_t expected_code_hash) {
    uint16_t dispatch_static_chunks = 0u;
    if (!validate_and_select_prepared_chunks(pl, expected_code_hash, dispatch_static_chunks, err_msg)) {
        return false;
    }
    uint64_t* last_base = (pl.engine_group == kScalGroupTpc) ? &last_recipe_base0_tpc_
                        : (pl.engine_group == kScalGroupMme) ? &last_recipe_base0_mme_
                                                             : nullptr;
    const bool emitted_base = (!last_base || *last_base != pl.exec_dev_va);
    if (emitted_base) {
        ccb.emit_update_recipe_base0(pl.exec_dev_va, &pl.engine_group, 1u);
    }
    ccb.emit_dispatch_ecb_v3(pl.engine_group,
                             pl.dyn_core_addr,
                             dispatch_static_chunks,
                             pl.single_static,
                             pl.single_dynamic,
                             pl.eng_offset_chunks);
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder error enqueuing PreparedLaunch";
        return false;
    }
    // keep recipe_base0 & TPC ISA trackers coherent after enqueuing a PreparedLaunch
    // so a subsequent normal launch can NEVER skip `UPDATE_RECIPE_BASE_V2` and run a stale ECB!
    if (last_base) *last_base = pl.exec_dev_va;
    if (emitted_base && pl.engine_group == kScalGroupTpc) {
        last_recipe_base1_tpc_ = pl.exec_dev_va;
    }
    if (emitted_base && pl.engine_group == kScalGroupMme) {
        last_recipe_base1_mme_ = pl.exec_dev_va;
    }
    if (pl.engine_group == kScalGroupTpc && pl.tpc_kernel_va != 0ULL) {
        last_tpc_isa_va_ = pl.tpc_kernel_va;
    }
    return true;
}

bool DirectScalCard::build_sync_launch_ccb(uint8_t engine_group,
                                           uint64_t exec_dev_va,
                                           uint32_t dyn_core_addr,
                                           uint16_t static_chunks,
                                           bool single_static,
                                           bool single_dynamic,
                                           uint16_t eng_offset_chunks,
                                           CommandStreamBuilder& out_ccb,
                                           std::string* err_msg) const {
    out_ccb.clear();
    if (engine_group != kScalGroupTpc && engine_group != kScalGroupMme) {
        if (err_msg) {
            *err_msg = "build_sync_launch_ccb requires TPC or MME compute engine group";
        }
        return false;
    }
    if (exec_dev_va == 0ULL) {
        if (err_msg) {
            *err_msg = "build_sync_launch_ccb requires non-zero exec_dev_va";
        }
        return false;
    }
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    const uint16_t all_target = compute_all_barrier_target();
    out_ccb.set_command_alignment(compute_.cmd_align);
    // Pass-7 P0-1: ALWAYS emit `UPDATE_RECIPE_BASE_V2` unconditionally on standalone
    // synchronous launches. External/async paths (runner raw `compute1` `scal_stream_submit`
    // streams and custom `submit_compute_ccb` callers: FlashAttn, WY, MoE, `PreparedChain`) move
    // the hardware recipe_base0 register without updating `last_recipe_base0_*_`; emitting 32B
    // inside the 256B-padded CCB adds zero extra 256B lines (64B -> 256B) and permanently
    // eliminates stale-base LowerQM undefined-opcode faults.
    out_ccb.emit_update_recipe_base0(exec_dev_va, &engine_group, 1u);
    out_ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(compute_.cg_index),
                                  all_target,
                                  all_grps, 4u, true, true, /*watch_dog_sig_value=*/1u);
    out_ccb.emit_dispatch_ecb_v3(engine_group,
                                 dyn_core_addr,
                                 static_chunks,
                                 single_static,
                                 single_dynamic,
                                 eng_offset_chunks);
    out_ccb.emit_dispatch_barrier(all_grps, 4u);
    out_ccb.pad_to_256();
    if (out_ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder error building sync launch CCB";
        return false;
    }
    return true;
}

bool DirectScalCard::launch_prepared_sync(const PreparedLaunch& pl,
                                          LaunchTimingUs* timing,
                                          std::string* err_msg,
                                          uint64_t expected_code_hash) {
    uint16_t dispatch_static_chunks = 0u;
    if (!validate_and_select_prepared_chunks(pl, expected_code_hash, dispatch_static_chunks, err_msg)) {
        return false;
    }
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }

    uint64_t* last_base = (pl.engine_group == kScalGroupTpc) ? &last_recipe_base0_tpc_
                        : (pl.engine_group == kScalGroupMme) ? &last_recipe_base0_mme_
                                                             : nullptr;
    CommandStreamBuilder ccb;
    if (!build_sync_launch_ccb(pl.engine_group,
                               pl.exec_dev_va,
                               pl.dyn_core_addr,
                               dispatch_static_chunks,
                               pl.single_static,
                               pl.single_dynamic,
                               pl.eng_offset_chunks,
                               ccb,
                               err_msg)) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t target = 0;
    double sub_us = 0.0;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &target, &sub_us, err_msg)) {
        if (last_base) *last_base = 0ULL;
        if (pl.engine_group == kScalGroupTpc) last_recipe_base1_tpc_ = 0ULL;
        if (pl.engine_group == kScalGroupMme) last_recipe_base1_mme_ = 0ULL;
        return false;
    }
    if (last_base) *last_base = pl.exec_dev_va;
    if (pl.engine_group == kScalGroupTpc) last_recipe_base1_tpc_ = pl.exec_dev_va;
    if (pl.engine_group == kScalGroupMme) last_recipe_base1_mme_ = pl.exec_dev_va;
    if (!wait_compute_cg(target, 5000.0, err_msg)) return false;
    if (pl.engine_group == kScalGroupTpc && pl.tpc_kernel_va != 0ULL) {
        last_tpc_isa_va_ = pl.tpc_kernel_va;
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->stage_us  = 0.0; // Zero per-step PDMA!
        timing->submit_us = sub_us;
        timing->total_us  = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

bool DirectScalCard::launch_prepared_async(const PreparedLaunch& pl,
                                           std::string* err_msg,
                                           uint64_t expected_code_hash) {
    if (!has_async_chain()) return launch_prepared_sync(pl, nullptr, err_msg, expected_code_hash);
    uint16_t dispatch_static_chunks = 0u;
    if (!validate_and_select_prepared_chunks(pl, expected_code_hash, dispatch_static_chunks, err_msg)) {
        return false;
    }
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    uint64_t* last_base = (pl.engine_group == kScalGroupTpc) ? &last_recipe_base0_tpc_
                        : (pl.engine_group == kScalGroupMme) ? &last_recipe_base0_mme_
                                                             : nullptr;
    CommandStreamBuilder ccb;
    if (!build_sync_launch_ccb(pl.engine_group,
                               pl.exec_dev_va,
                               pl.dyn_core_addr,
                               dispatch_static_chunks,
                               pl.single_static,
                               pl.single_dynamic,
                               pl.eng_offset_chunks,
                               ccb,
                               err_msg)) {
        return false;
    }
    uint64_t target = 0ULL;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &target, nullptr, err_msg)) {
        if (last_base) *last_base = 0ULL;
        if (pl.engine_group == kScalGroupTpc) last_recipe_base1_tpc_ = 0ULL;
        if (pl.engine_group == kScalGroupMme) last_recipe_base1_mme_ = 0ULL;
        return false;
    }
    if (last_base) *last_base = pl.exec_dev_va;
    if (pl.engine_group == kScalGroupTpc) last_recipe_base1_tpc_ = pl.exec_dev_va;
    if (pl.engine_group == kScalGroupMme) last_recipe_base1_mme_ = pl.exec_dev_va;
    async_chain_target_ = target;
    if (pl.engine_group == kScalGroupTpc && pl.tpc_kernel_va != 0ULL) {
        last_tpc_isa_va_ = pl.tpc_kernel_va;
    }
    return true;
}

bool DirectScalCard::launch_tpc_sync(const TpcLaunchParams& params,
                                     LaunchTimingUs* timing,
                                     std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (!check_ecb_owner_thread(owner_thread_, "launch_tpc_sync", err_msg)) return false;

    // H1 Tier 1 #4: skip TPC_CMD bit 0 (`icache_invalidate`) when ISA VA matches last launch.
    const bool need_icache_inv = (params.kernel_text_hbm_va != last_tpc_isa_va_);

    std::vector<uint8_t> img;
    uint32_t dyn_off = 0u, stat_off = 0u;
    bool single_static = true;
    if (!build_tpc_image(params, need_icache_inv, img, dyn_off, stat_off, nullptr, err_msg,
                         false, nullptr, nullptr, nullptr, &single_static)) {
        return false;
    }
    if (img.size() > ecb_size_) {
        if (err_msg) *err_msg = "TPC ECB image exceeds 4 MiB sync staging buffer (use prepare_tpc_launch)";
        return false;
    }

    if (!drain_temp_ecb(err_msg)) return false;
    std::memcpy(ecb_host_, img.data(), img.size());
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // honest timer starts BEFORE the synchronous `memcpy_h2d` staging PDMA!
    const auto t0 = std::chrono::steady_clock::now();
    double stage_us = 0.0;

    uint64_t exec_dev_va    = ecb_dev_va_;
    uint32_t exec_core_addr = ecb_core_addr_;
    if (ecb_hbm_dev_va_ != 0ULL && img.size() <= ecb_hbm_size_) {
        if (!memcpy_h2d(ecb_hbm_dev_va_, ecb_dev_va_, img.size(), &stage_us, err_msg)) return false;
        exec_dev_va    = ecb_hbm_dev_va_;
        exec_core_addr = ecb_hbm_core_addr_;
    }

    // Pass-7 P0-1: unconditionally emit `UPDATE_RECIPE_BASE_V2` via `build_sync_launch_ccb`.
    CommandStreamBuilder ccb;
    if (!build_sync_launch_ccb(kScalGroupTpc,
                               exec_dev_va,
                               exec_core_addr + dyn_off,
                               static_cast<uint16_t>((stat_off - dyn_off) / kEcbChunkBytes),
                               single_static,
                               /*single_dynamic=*/true,
                               /*eng_offset_chunks=*/0u,
                               ccb,
                               err_msg)) {
        return false;
    }

    uint64_t target = 0;
    double sub_us = 0.0;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &target, &sub_us, err_msg)) {
        last_recipe_base0_tpc_ = 0ULL;
        last_recipe_base1_tpc_ = 0ULL;
        return false;
    }
    last_recipe_base0_tpc_ = exec_dev_va;
    last_recipe_base1_tpc_ = exec_dev_va;
    if (!wait_compute_cg(target, 5000.0, err_msg)) return false;
    last_tpc_isa_va_ = params.kernel_text_hbm_va;
    const auto t1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->stage_us  = stage_us;
        timing->submit_us = sub_us;
        timing->total_us  = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

bool DirectScalCard::launch_mme_sync(const MmeDescriptorTemplate& tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     LaunchTimingUs* timing,
                                     std::string* err_msg,
                                     uint64_t addr_cout1) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (!check_ecb_owner_thread(owner_thread_, "launch_mme_sync", err_msg)) return false;

    std::vector<uint8_t> img;
    uint32_t dyn_off = 0u, stat_off = 0u;
    uint16_t eng_offset_chunks = 0u;
    bool single_static = true;
    if (!build_mme_image(tmpl, addr_a, addr_b, addr_c, addr_cout1,
                         img, dyn_off, stat_off, eng_offset_chunks, single_static, nullptr, err_msg)) {
        return false;
    }
    if (img.size() > ecb_size_) {
        if (err_msg) *err_msg = "MME ECB image exceeds 4 MiB sync staging buffer (use prepare_mme_launch)";
        return false;
    }

    if (!drain_temp_ecb(err_msg)) return false;
    std::memcpy(ecb_host_, img.data(), img.size());
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // honest timer starts BEFORE the synchronous `memcpy_h2d` staging PDMA!
    const auto t0 = std::chrono::steady_clock::now();
    double stage_us = 0.0;

    uint64_t exec_dev_va    = ecb_dev_va_;
    uint32_t exec_core_addr = ecb_core_addr_;
    if (ecb_hbm_dev_va_ != 0ULL && img.size() <= ecb_hbm_size_) {
        if (!memcpy_h2d(ecb_hbm_dev_va_, ecb_dev_va_, img.size(), &stage_us, err_msg)) return false;
        exec_dev_va    = ecb_hbm_dev_va_;
        exec_core_addr = ecb_hbm_core_addr_;
    }

    // Pass-7 P0-1: unconditionally emit `UPDATE_RECIPE_BASE_V2` via `build_sync_launch_ccb`.
    CommandStreamBuilder ccb;
    if (!build_sync_launch_ccb(kScalGroupMme,
                               exec_dev_va,
                               exec_core_addr + dyn_off,
                               static_cast<uint16_t>((stat_off - dyn_off) / kEcbChunkBytes),
                               single_static,
                               /*single_dynamic=*/true,
                               eng_offset_chunks,
                               ccb,
                               err_msg)) {
        return false;
    }

    uint64_t target = 0;
    double sub_us = 0.0;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &target, &sub_us, err_msg)) {
        last_recipe_base0_mme_ = 0ULL;
        last_recipe_base1_mme_ = 0ULL;
        return false;
    }
    last_recipe_base0_mme_ = exec_dev_va;
    last_recipe_base1_mme_ = exec_dev_va;
    if (!wait_compute_cg(target, 5000.0, err_msg)) return false;
    const auto t1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->stage_us  = stage_us;
        timing->submit_us = sub_us;
        timing->total_us  = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

bool DirectScalCard::ensure_chain_sync_ready(std::string* err_msg) {
    if (chain_sync_.ready) return true;
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || !scal_api_.handle) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
#if !defined(__unix__)
    if (err_msg) *err_msg = "PreparedChain requires Linux Gaudi libscal.so";
    return false;
#else
    using FnMonPoolInfo = int (*)(void*, ScalSoPoolInfoAbi*);
    using FnCoreInfoV2  = int (*)(void*, ScalControlCoreInfoV2Abi*);
    auto fn_so_pool      = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_so_pool_handle_by_name);
    auto fn_so_info      = reinterpret_cast<FnScalSoPoolInfo>(scal_api_.scal_so_pool_get_info);
    auto fn_mon_pool     = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_so_monitor_handle_by_name);
    auto fn_mon_info     = reinterpret_cast<FnMonPoolInfo>(dlsym(scal_api_.handle, "scal_monitor_pool_get_info"));
    auto fn_cluster      = reinterpret_cast<FnScalGetByName>(scal_api_.scal_get_cluster_handle_by_name);
    auto fn_cluster_info = reinterpret_cast<FnScalClusterInfo>(scal_api_.scal_cluster_get_info);
    auto fn_core_info_v2 = reinterpret_cast<FnCoreInfoV2>(dlsym(scal_api_.handle, "scal_control_core_get_infoV2"));
    if (!fn_so_pool || !fn_so_info || !fn_mon_pool || !fn_mon_info ||
        !fn_cluster || !fn_cluster_info || !fn_core_info_v2) {
        if (err_msg) *err_msg = "Required libscal.so monitor/core symbols unavailable for PreparedChain";
        return false;
    }

    // Resolve physical TPC and MME clusters dynamically (safe on binned cards with DCORE0_TPC_6).
    void* cl_tpc = nullptr;
    void* cl_mme = nullptr;
    ScalClusterInfoAbi ci_tpc{};
    ScalClusterInfoAbi ci_mme{};
    if (fn_cluster(scal_, "compute_tpc", &cl_tpc) != 0 || !cl_tpc ||
        fn_cluster_info(cl_tpc, &ci_tpc) != 0 || ci_tpc.numEngines == 0u || ci_tpc.numEngines > 24u) {
        if (err_msg) *err_msg = "Failed to query compute_tpc cluster engines for PreparedChain";
        return false;
    }
    if (fn_cluster(scal_, "mme", &cl_mme) != 0 || !cl_mme ||
        fn_cluster_info(cl_mme, &ci_mme) != 0 || ci_mme.numEngines == 0u || ci_mme.numEngines > 2u) {
        if (err_msg) *err_msg = "Failed to query mme cluster engines for PreparedChain";
        return false;
    }

    ChainSyncState st{};
    st.num_tpc = ci_tpc.numEngines;
    st.num_mme = ci_mme.numEngines;
    for (uint32_t i = 0u; i < st.num_tpc; ++i) {
        ScalControlCoreInfoV2Abi c{};
        unsigned dc = 0u, ti = 0u;
        if (fn_core_info_v2(ci_tpc.engines[i], &c) != 0 || !c.name ||
            std::sscanf(c.name, "DCORE%u_TPC_%u", &dc, &ti) != 2 || dc >= 4u || ti >= 7u) {
            if (err_msg) *err_msg = "Failed to resolve physical TPC QM address for cpu_index=" + std::to_string(i);
            return false;
        }
        st.tpc_fence_addr[i] = kG2Dcore0Tpc0QmBase + dc * kG2DcoreStride + ti * kG2TpcQmStride + kG2QmCpFence3Rdata4;
    }
    for (uint32_t j = 0u; j < st.num_mme; ++j) {
        ScalControlCoreInfoV2Abi c{};
        unsigned dc = 0u, mi = 0u;
        if (fn_core_info_v2(ci_mme.engines[j], &c) != 0 || !c.name ||
            std::sscanf(c.name, "DCORE%u_MME_%u", &dc, &mi) != 2 || dc >= 4u) {
            if (err_msg) *err_msg = "Failed to resolve physical MME QM address for cpu_index=" + std::to_string(j);
            return false;
        }
        st.mme_fence_addr[j] = kG2Dcore0MmeQmBase + dc * kG2DcoreStride + kG2QmCpFence3Rdata4;
    }

    // Guard against co-residence with Intel HCL 1.24.2: HCL claims all 3 arch stream
    // pools (numberOfArchsStreams=3), including network_gp_sos_2 and network_gp_monitors_2.
    // FastArShm does not load or initialize HCL streams and is unaffected.
    const char* allow_hcl_env = std::getenv("BANZ_ALLOW_PCHAIN_WITH_HCL");
    const bool allow_hcl_override = (allow_hcl_env != nullptr && std::strcmp(allow_hcl_env, "1") == 0);
    if (!allow_hcl_override) {
        static constexpr const char* kHclLibraries[] = {
            "libhcl.so",
            "/usr/lib/habanalabs/libhcl.so",
            "libhccl.so",
            "/usr/lib/habanalabs/libhccl.so",
        };
        for (const char* so_name : kHclLibraries) {
            void* h = dlopen(so_name, RTLD_LAZY | RTLD_NOLOAD);
            if (h != nullptr) {
                dlclose(h);
                if (err_msg) {
                    *err_msg = std::string("PreparedChain disabled because ") + so_name +
                               " is loaded in-process: Intel HCL 1.24.2 reserves all 3 arch stream pools "
                               "(numberOfArchsStreams=3, including network_gp_sos_2/network_gp_monitors_2). "
                               "Use FastArShm or set BANZ_ALLOW_PCHAIN_WITH_HCL=1 only if HCL streams are inactive.";
                }
                return false;
            }
        }
        (void)dlerror();
    }

    // Reserve owned SOBs and private per-engine monitors on the SAME Sync Manager instance
    // (Gaudi 2 SM monitors can only observe SOBs within the same DCORE Sync Manager).
    // Note: in default.json, compute_gp_sos is on sm=0 while compute_gp_monitors is on sm=3;
    // network_gp_sos_2 + network_gp_monitors_2 share sm=1 (unused by compute0 and FastArShm).
    // No fallback to network_gp_*_1.
    const struct { const char* so; const char* mon; } kPoolPairs[] = {
        {"network_gp_sos_2", "network_gp_monitors_2"},
    };
    const uint32_t need_sobs = ChainSyncState::kNumTpcSobs + ChainSyncState::kNumMmeSobs;
    const uint32_t need_mons = st.num_tpc + st.num_mme;
    bool found_pair = false;
    ScalSoPoolInfoAbi spi{};
    ScalSoPoolInfoAbi mpi{};
    for (const auto& pp : kPoolPairs) {
        void* sp = nullptr;
        void* mp = nullptr;
        if (fn_so_pool(scal_, pp.so, &sp) == 0 && sp &&
            fn_mon_pool(scal_, pp.mon, &mp) == 0 && mp &&
            fn_so_info(sp, &spi) == 0 && fn_mon_info(mp, &mpi) == 0 &&
            spi.smIndex == mpi.smIndex && spi.size >= need_sobs && mpi.size >= need_mons) {
            const uint32_t first_sob = spi.baseIdx + spi.size - need_sobs;
            const uint32_t last_sob  = spi.baseIdx + spi.size - 1u;
            // Require all reserved SOBs to share one msb_sid so MON_CONFIG never changes at runtime.
            if (last_sob < 8192u && (first_sob >> 11) == (last_sob >> 11) &&
                (mpi.baseIdx + mpi.size) <= 2048u) {
                found_pair = true;
                break;
            }
        }
    }
    if (!found_pair) {
        if (err_msg) {
            *err_msg = "Same-SM pool pair network_gp_sos_2 / network_gp_monitors_2 unavailable or insufficient for PreparedChain";
        }
        return false;
    }

    st.sm_index     = spi.smIndex;
    st.sm_base_addr = (spi.smBaseAddr != 0ULL)
                          ? spi.smBaseAddr
                          : (kG2Dcore0SmObjsBase + static_cast<uint64_t>(spi.smIndex) * kG2DcoreStride);
    // Wave 23 v2 24-SOB pool (`16` TPC + `8` MME, all within 1 `msb_sid` group):
    // Preserve legacy top-6 IDs (`tpc_sobs[0..3]=end-6..end-3`, `mme_sobs[0..1]=end-2..end-1`,
    // i.e. 2554..2559 on SM1 network_gp_sos_2) and assign the 18 expansion SOBs immediately below
    // (`tpc_sobs[4..15]=end-18..end-7`, `mme_sobs[2..7]=end-24..end-19`, i.e. 2536..2553).
    const uint32_t sob_end = spi.baseIdx + spi.size;
    for (uint32_t k = 0u; k < 4u; ++k) {
        st.tpc_sobs[k] = static_cast<uint16_t>(sob_end - 6u + k);
    }
    for (uint32_t k = 4u; k < ChainSyncState::kNumTpcSobs; ++k) {
        st.tpc_sobs[k] = static_cast<uint16_t>(sob_end - 18u + (k - 4u));
    }
    for (uint32_t k = 0u; k < 2u; ++k) {
        st.mme_sobs[k] = static_cast<uint16_t>(sob_end - 2u + k);
    }
    for (uint32_t k = 2u; k < ChainSyncState::kNumMmeSobs; ++k) {
        st.mme_sobs[k] = static_cast<uint16_t>(sob_end - 24u + (k - 2u));
    }
    const uint32_t mon_start = mpi.baseIdx + mpi.size - need_mons;
    for (uint32_t i = 0u; i < st.num_tpc; ++i) {
        st.mon_tpc[i] = static_cast<uint16_t>(mon_start + i);
    }
    for (uint32_t j = 0u; j < st.num_mme; ++j) {
        st.mon_mme[j] = static_cast<uint16_t>(mon_start + st.num_tpc + j);
    }

    // Two-pass hardware hygiene & pre-configuration:
    // Pass 1: Zero owned SOBs and force-disarm any stale armed owned monitors from a prior
    // timed-out/reopened session by directing their payload to a benign atomic +0 on tpc_sobs[0]
    // and arming GREQ >= 0 (fires immediately and disarms), then drain via barrier + CG wait.
    // Pass 2: Zero CP_FENCE3_CNT_4 on every owned TPC/MME QMAN, configure permanent monitor payloads
    // to each engine's CP_FENCE3_RDATA_4 (+1), re-zero owned SOBs, and drain via barrier + CG wait.
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    const uint32_t mon_cfg_val = make_g2_mon_config(st.tpc_sobs[0], /*wr_num=*/0u,
                                                    /*cq_en=*/false, /*lbw_en=*/false, /*long_sob=*/false);
    const uint32_t sm_lo = static_cast<uint32_t>(st.sm_base_addr & 0xFFFFFFFFULL);
    const uint64_t noop_sob_addr = st.sm_base_addr + 4ULL * st.tpc_sobs[0];
    const uint32_t disarm_arm_val = make_g2_mon_arm(st.tpc_sobs[0], /*target_val=*/0u, /*equal_mode=*/false);
    constexpr uint64_t kFenceCntDelta = kG2QmCpFence3Cnt4 - kG2QmCpFence3Rdata4;

    {
        CommandStreamBuilder ccb_disarm;
        ccb_disarm.set_command_alignment(compute_.cmd_align);
        ccb_disarm.emit_alloc_barrier_v2(static_cast<uint8_t>(compute_.cg_index),
                                         compute_all_barrier_target(), all_grps, 4u, true, true, 1u);
        for (uint32_t k = 0u; k < ChainSyncState::kNumTpcSobs; ++k) {
            ccb_disarm.emit_lbw_write(sm_lo + 4u * st.tpc_sobs[k], 0u);
        }
        for (uint32_t k = 0u; k < ChainSyncState::kNumMmeSobs; ++k) {
            ccb_disarm.emit_lbw_write(sm_lo + 4u * st.mme_sobs[k], 0u);
        }
        auto disarm_mon = [&](uint16_t m) {
            ccb_disarm.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonPayAddrLOff) + 4u * m,
                                      static_cast<uint32_t>(noop_sob_addr & 0xFFFFFFFFULL));
            ccb_disarm.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonPayAddrHOff) + 4u * m,
                                      static_cast<uint32_t>(noop_sob_addr >> 32));
            ccb_disarm.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonPayDataOff) + 4u * m,
                                      0x80000000u); // Atomic SOB add +0 (no-op disarm payload)
            ccb_disarm.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonConfigOff) + 4u * m,
                                      mon_cfg_val);
            ccb_disarm.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonArmOff) + 4u * m,
                                      disarm_arm_val);
        };
        for (uint32_t i = 0u; i < st.num_tpc; ++i) disarm_mon(st.mon_tpc[i]);
        for (uint32_t j = 0u; j < st.num_mme; ++j) disarm_mon(st.mon_mme[j]);
        ccb_disarm.emit_dispatch_barrier(all_grps, 4u);
        ccb_disarm.pad_to_256();
        if (ccb_disarm.has_error()) {
            if (err_msg) *err_msg = "CommandStreamBuilder error during PreparedChain monitor disarm pass";
            return false;
        }
        uint64_t tgt_disarm = 0ULL;
        if (!submit_stream_ccb(compute_, ccb_disarm.bytes(), &tgt_disarm, nullptr, err_msg) ||
            !wait_stream_cg(compute_, tgt_disarm, 5000.0, err_msg)) {
            return false;
        }
    }

    CommandStreamBuilder ccb;
    ccb.set_command_alignment(compute_.cmd_align);
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(compute_.cg_index),
                              compute_all_barrier_target(), all_grps, 4u, true, true, 1u);
    for (uint32_t i = 0u; i < st.num_tpc; ++i) {
        ccb.emit_lbw_write(static_cast<uint32_t>((st.tpc_fence_addr[i] + kFenceCntDelta) & 0xFFFFFFFFULL), 0u);
    }
    for (uint32_t j = 0u; j < st.num_mme; ++j) {
        ccb.emit_lbw_write(static_cast<uint32_t>((st.mme_fence_addr[j] + kFenceCntDelta) & 0xFFFFFFFFULL), 0u);
    }
    auto cfg_mon = [&](uint16_t m, uint64_t fence_addr) {
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonPayAddrLOff) + 4u * m,
                           static_cast<uint32_t>(fence_addr & 0xFFFFFFFFULL));
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonPayAddrHOff) + 4u * m,
                           static_cast<uint32_t>(fence_addr >> 32));
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonPayDataOff) + 4u * m, 1u);
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(kG2SmMonConfigOff) + 4u * m, mon_cfg_val);
    };
    for (uint32_t i = 0u; i < st.num_tpc; ++i) cfg_mon(st.mon_tpc[i], st.tpc_fence_addr[i]);
    for (uint32_t j = 0u; j < st.num_mme; ++j) cfg_mon(st.mon_mme[j], st.mme_fence_addr[j]);
    for (uint32_t k = 0u; k < ChainSyncState::kNumTpcSobs; ++k) ccb.emit_lbw_write(sm_lo + 4u * st.tpc_sobs[k], 0u);
    for (uint32_t k = 0u; k < ChainSyncState::kNumMmeSobs; ++k) ccb.emit_lbw_write(sm_lo + 4u * st.mme_sobs[k], 0u);
    ccb.emit_dispatch_barrier(all_grps, 4u);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder error during PreparedChain monitor init";
        return false;
    }
    uint64_t tgt = 0ULL;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &tgt, nullptr, err_msg) ||
        !wait_stream_cg(compute_, tgt, 5000.0, err_msg)) {
        return false;
    }
    st.ready = true;
    chain_sync_ = st;
    return true;
#endif
}

bool DirectScalCard::init_chain_sync(std::string* err_msg) {
    return ensure_chain_sync_ready(err_msg);
}

namespace {
inline TpcChainBoxAssignment assign_chain_tpc_engines_inline(const ChainOpSpec& op,
                                                             uint32_t n_tpc,
                                                             bool rotate_single_box_tpc,
                                                             uint32_t& io_group_cursor) noexcept {
    TpcChainBoxAssignment out{};
    if (n_tpc == 0u || n_tpc > 32u) return out;

    const bool explicit_same_grp = (op.flags & kChainOpSameGroupAsPrev) != 0u;
    if (!explicit_same_grp) {
        io_group_cursor = 0u;
    }

    const uint64_t cap = static_cast<uint64_t>(n_tpc) + 1ULL;
    uint64_t boxes = 1ULL;
    for (int d = 0; d < 5; ++d) {
        const uint32_t g32 = op.tpc.grid_size[d];
        const uint32_t b32 = op.tpc.box_size[d];
        if (g32 <= 1u) continue;
        const uint64_t cnt = (b32 <= 1u)
                                 ? static_cast<uint64_t>(g32)
                                 : ((static_cast<uint64_t>(g32) - 1ULL) / static_cast<uint64_t>(b32) + 1ULL);
        if (cnt >= cap || boxes > (cap / cnt)) {
            boxes = cap;
            break;
        }
        boxes *= cnt;
        if (boxes >= cap) {
            boxes = cap;
            break;
        }
    }

    out.total_boxes    = static_cast<uint32_t>(boxes);
    out.active_engines = std::min<uint32_t>(out.total_boxes, n_tpc);

    const bool explicit_start = (op.flags & kChainOpExplicitTpcStart) != 0u;
    if (explicit_start) {
        if (static_cast<uint32_t>(op.tpc_start_engine) >= n_tpc) {
            // Fail closed: never wrap an out-of-range explicit start engine silently.
            out.active_engines = 0u;
            out.engine_mask    = 0u;
            out.out_of_range   = true;
            return out;
        }
        out.start_engine = static_cast<uint32_t>(op.tpc_start_engine);
        out.rotated      = false;
        io_group_cursor  = (out.start_engine + out.active_engines) % n_tpc;
    } else if (rotate_single_box_tpc && explicit_same_grp && out.total_boxes == 1u) {
        // Rotate ONLY explicitly tagged independent same-group siblings (`kChainOpSameGroupAsPrev`)
        // when `rotate_single_box_tpc` is enabled.
        out.start_engine = io_group_cursor % n_tpc;
        out.rotated      = (out.start_engine != 0u);
        io_group_cursor  = (out.start_engine + 1u) % n_tpc;
    } else {
        // Dependent `kNone` chains, multi-box ops, and opt-out callers stay on legacy TPC 0.
        out.start_engine = 0u;
        out.rotated      = false;
        if (out.active_engines >= n_tpc) {
            io_group_cursor = 0u;
        } else {
            // Advance cursor past occupied prefix [0..active_engines-1] so trailing independent
            // `kChainOpSameGroupAsPrev` single-box siblings land on idle TPC engines.
            io_group_cursor = std::max(io_group_cursor % n_tpc, out.active_engines) % n_tpc;
        }
    }

    if (out.active_engines == 32u) {
        out.engine_mask = 0xFFFFFFFFu;
    } else if (out.start_engine == 0u) {
        out.engine_mask = (1u << out.active_engines) - 1u;
    } else {
        uint32_t mask = 0u;
        for (uint32_t k = 0u; k < out.active_engines; ++k) {
            mask |= (1u << ((out.start_engine + k) % n_tpc));
        }
        out.engine_mask = mask;
    }
    return out;
}
} // namespace

TpcChainBoxAssignment assign_chain_tpc_engines(const ChainOpSpec& op,
                                               uint32_t n_tpc,
                                               bool rotate_single_box_tpc,
                                               uint32_t& io_group_cursor) noexcept {
    return assign_chain_tpc_engines_inline(op, n_tpc, rotate_single_box_tpc, io_group_cursor);
}

namespace {

inline bool banz_core_range_ok(uint32_t addr, uint32_t len, uint32_t lo, uint32_t hi) noexcept {
    if (len == 0u || lo > hi || addr < lo || addr > hi) return false;
    return (len - 1u) <= (hi - addr);
}

inline void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Ensures an upcoming `cmd_bytes` Engine ARC ECB command will not straddle a 256B chunk boundary.
inline bool ecb_ensure_chunk_fit(std::vector<uint8_t>& s, size_t cmd_bytes) {
    if (cmd_bytes == 0u || (cmd_bytes & 3u) != 0u || cmd_bytes > kEcbChunkBytes) return false;
    const size_t rem = s.size() % kEcbChunkBytes;
    if (rem != 0u && rem + cmd_bytes > kEcbChunkBytes) {
        const size_t pad_bytes = kEcbChunkBytes - rem;
        const uint32_t pad_dw  = static_cast<uint32_t>((pad_bytes / 4u) - 1u);
        EngCmdNop nop{};
        nop.cmd_type = kEcbNop;
        nop.padding  = pad_dw & 0x007FFFFFu;
        uint32_t w = 0u;
        std::memcpy(&w, &nop, sizeof(w));
        append_u32_le(s, w);
        s.insert(s.end(), static_cast<size_t>(pad_dw) * 4u, 0u);
    }
    return true;
}

inline void ecb_pad_to_chunks(std::vector<uint8_t>& s, uint32_t target_chunks) {
    const size_t rem = s.size() % kEcbChunkBytes;
    if (rem != 0u) {
        const size_t pad_bytes = kEcbChunkBytes - rem;
        const uint32_t pad_dw  = static_cast<uint32_t>((pad_bytes / 4u) - 1u);
        EngCmdNop nop{};
        nop.cmd_type = kEcbNop;
        nop.padding  = pad_dw & 0x007FFFFFu;
        uint32_t w = 0u;
        std::memcpy(&w, &nop, sizeof(w));
        append_u32_le(s, w);
        s.insert(s.end(), static_cast<size_t>(pad_dw) * 4u, 0u);
    }
    const size_t target_bytes = static_cast<size_t>(target_chunks) * kEcbChunkBytes;
    while (s.size() < target_bytes) {
        const uint32_t pad_dw = (kEcbChunkBytes / 4u) - 1u;
        EngCmdNop nop{};
        nop.cmd_type = kEcbNop;
        nop.padding  = pad_dw & 0x007FFFFFu;
        uint32_t w = 0u;
        std::memcpy(&w, &nop, sizeof(w));
        append_u32_le(s, w);
        s.insert(s.end(), static_cast<size_t>(pad_dw) * 4u, 0u);
    }
    EngCmdListSize hdr{};
    hdr.cmd_type       = kEcbListSize;
    hdr.topology_start = 1u;
    hdr.list_size      = static_cast<uint32_t>(s.size()) & 0x00FFFFFFu;
    std::memcpy(s.data(), &hdr, sizeof(hdr));
}

} // namespace

bool validate_wave_loop_single_op9(const WaveMmeOp9ChainSpec& spec,
                                   uint32_t ctrl_flags,
                                   std::string* err_msg) {
    auto fail = [&](const char* why) -> bool {
        if (err_msg) *err_msg = std::string("wave_loop_single_op9: ") + why;
        return false;
    };
    const uint32_t loop_bits = ctrl_flags & (kBanzMoeCtrlFlagV5WaveLoop | kBanzMoeCtrlFlagV5EvenOdd);
    if (!spec.wave_loop_single_op9) {
        return (loop_bits == 0u) ||
               fail("WAVE_LOOP/EVEN_ODD ctrl flags set while wave_loop_single_op9=false "
                    "(every per-slot op9 would loop the whole wave)");
    }
    const uint8_t eff_abi = spec.use_abi_v5 ? 5u : spec.abi_version;
    if (eff_abi != 5u) {
        return fail("requires ABI v5 (set use_abi_v5=true)");
    }
    if (!spec.skip_static_desc_for_v5_dyn) {
        return fail("requires skip_static_desc_for_v5_dyn=true (no per-slot STATIC_DESC_V2 in a 1-op9 wave)");
    }
    if ((ctrl_flags & kBanzMoeCtrlFlagV5DynPatch) == 0u) {
        return fail("requires kBanzMoeCtrlFlagV5DynPatch in v5_flags");
    }
    if ((ctrl_flags & kBanzMoeCtrlFlagV5WaveLoop) == 0u) {
        return fail("requires kBanzMoeCtrlFlagV5WaveLoop in v5_flags");
    }
    if (((ctrl_flags & kBanzMoeCtrlFlagV5EvenOdd) != 0u) != spec.even_odd_2mme) {
        return fail("kBanzMoeCtrlFlagV5EvenOdd must be set exactly when even_odd_2mme=true");
    }
    if (spec.inter_eb_all_slots) {
        return fail("inter_eb_all_slots=true is unsupported (firmware emits INTER_EB only on the final slot)");
    }
    return true;
}

bool verify_chain_mme_op9_ecb_image(const std::vector<uint8_t>& mme_img,
                                    uint16_t mme_stat_chunks,
                                    uint16_t mme_eng_off_chunks,
                                    uint32_t num_mme,
                                    uint32_t expected_op9_cmds_per_eng,
                                    uint8_t min_abi_version,
                                    std::string* err_msg) {
    return verify_chain_mme_op9_ecb_image(mme_img, mme_stat_chunks, mme_eng_off_chunks,
                                          num_mme, expected_op9_cmds_per_eng, min_abi_version,
                                          err_msg, /*allow_v5_dyn_standalone_op9=*/false);
}

bool verify_chain_mme_op9_ecb_image(const std::vector<uint8_t>& mme_img,
                                    uint16_t mme_stat_chunks,
                                    uint16_t mme_eng_off_chunks,
                                    uint32_t num_mme,
                                    uint32_t expected_op9_cmds_per_eng,
                                    uint8_t min_abi_version,
                                    std::string* err_msg,
                                    bool allow_v5_dyn_standalone_op9) {
    return verify_chain_mme_op9_ecb_image_per_eng(
        mme_img, mme_stat_chunks, mme_eng_off_chunks, num_mme,
        {expected_op9_cmds_per_eng, expected_op9_cmds_per_eng},
        min_abi_version, err_msg, allow_v5_dyn_standalone_op9, /*even_odd_2mme=*/false);
}

bool verify_chain_mme_op9_ecb_image_per_eng(const std::vector<uint8_t>& mme_img,
                                            uint16_t mme_stat_chunks,
                                            uint16_t mme_eng_off_chunks,
                                            uint32_t num_mme,
                                            const std::array<uint32_t, 2>& expected_op9_cmds_per_eng,
                                            uint8_t min_abi_version,
                                            std::string* err_msg,
                                            bool allow_v5_dyn_standalone_op9,
                                            bool even_odd_2mme,
                                            bool wave_loop_single_op9,
                                            bool has_dyn_hbm_qman) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (mme_img.empty() || (mme_img.size() % kEcbChunkBytes) != 0u) {
        return fail("verify_chain_mme_op9_ecb_image: image empty or not 256B-aligned");
    }
    if (num_mme == 0u || num_mme > 2u || mme_stat_chunks == 0u || mme_eng_off_chunks == 0u) {
        return fail("verify_chain_mme_op9_ecb_image: invalid num_mme or chunk counts");
    }
    if (min_abi_version != 2u && min_abi_version != 3u && min_abi_version != 4u && min_abi_version != 5u) {
        return fail("verify_chain_mme_op9_ecb_image: unsupported min_abi_version");
    }
    const uint32_t stat_off      = static_cast<uint32_t>(mme_stat_chunks) * kEcbChunkBytes;
    const uint32_t per_eng_bytes = static_cast<uint32_t>(mme_eng_off_chunks) * kEcbChunkBytes;
    if (static_cast<size_t>(stat_off) + static_cast<size_t>(num_mme) * per_eng_bytes > mme_img.size()) {
        return fail("verify_chain_mme_op9_ecb_image: static ECB lists exceed image size");
    }

    // 1. Verify Dynamic ECB chunk 0: LIST_SIZE=256 + NOP(yield=0, switch_cq=1).
    {
        EngCmdListSize dhdr{};
        std::memcpy(&dhdr, mme_img.data(), sizeof(dhdr));
        if (dhdr.cmd_type != kEcbListSize || dhdr.list_size != kEcbChunkBytes) {
            return fail("verify_chain_mme_op9_ecb_image: invalid Dynamic ECB LIST_SIZE header");
        }
        EngCmdNop dnop{};
        std::memcpy(&dnop, mme_img.data() + 4u, sizeof(dnop));
        if (dnop.cmd_type != kEcbNop || dnop.yield != 0u || dnop.switch_cq != 1u) {
            return fail("verify_chain_mme_op9_ecb_image: Dynamic ECB must start with NOP(yield=0, switch_cq=1)");
        }
    }

    const uint32_t min_ctrl_sz = (min_abi_version == 2u)
                                     ? kBanzArcCtrlBlockBytesV2
                                     : ((min_abi_version == 3u)
                                            ? kBanzArcCtrlBlockBytesV3
                                            : ((min_abi_version == 4u) ? kBanzArcCtrlBlockBytesV4
                                                                       : kBanzArcCtrlBlockBytesV5));

    // 2. Verify each MME engine's Static ECB list byte-for-byte.
    for (uint32_t e = 0u; e < num_mme; ++e) {
        const size_t base = static_cast<size_t>(stat_off) + static_cast<size_t>(e) * per_eng_bytes;
        EngCmdListSize shdr{};
        std::memcpy(&shdr, mme_img.data() + base, sizeof(shdr));
        if (shdr.cmd_type != kEcbListSize || shdr.list_size != per_eng_bytes) {
            return fail("verify_chain_mme_op9_ecb_image: invalid Static ECB LIST_SIZE for engine " + std::to_string(e));
        }

        size_t pos = 4u;
        uint32_t op9_seen = 0u;
        bool prev_was_setup_desc = false;
        bool prev_setup_wrote_0xb004 = false;
        bool saw_qman_swtc = false;

        while (pos < per_eng_bytes) {
            if (pos + 4u > per_eng_bytes) {
                return fail("verify_chain_mme_op9_ecb_image: truncated Static ECB header");
            }
            const uint32_t w0 = read_u32_le(mme_img.data() + base + pos);
            const uint32_t op = w0 & 0xFu;

            if (op == kEcbNop) {
                EngCmdNop nop{};
                std::memcpy(&nop, mme_img.data() + base + pos, sizeof(nop));
                const size_t adv = 4u + static_cast<size_t>(nop.padding) * 4u;
                if ((pos % kEcbChunkBytes) + adv > kEcbChunkBytes || pos + adv > per_eng_bytes) {
                    return fail("verify_chain_mme_op9_ecb_image: Static ECB NOP straddles 256B chunk or overflows");
                }
                pos += adv;
                continue;
            }
            if (op == kEcbStaticDescV2) {
                if (saw_qman_swtc) {
                    return fail("verify_chain_mme_op9_ecb_image: STATIC_DESC_V2 follows mid-chain QMAN SWTC=1");
                }
                if ((pos % kEcbChunkBytes) + sizeof(EngCmdStaticDescV2) > kEcbChunkBytes ||
                    pos + sizeof(EngCmdStaticDescV2) > per_eng_bytes) {
                    return fail("verify_chain_mme_op9_ecb_image: STATIC_DESC_V2 straddles 256B chunk boundary");
                }
                EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, mme_img.data() + base + pos, sizeof(sd));
                if (sd.cpu_index != static_cast<uint8_t>(e)) {
                    return fail("verify_chain_mme_op9_ecb_image: STATIC_DESC_V2 cpu_index mismatch");
                }
                if (has_dyn_hbm_qman && sd.addr_index == kDynHbmQmanRecipeBaseIndex) {
                    if (sd.size == 0u || sd.size > kDynHbmQmanMaxStageBytes || (sd.size & 7u) != 0u ||
                        (sd.addr_offset & (kDynHbmQmanOffsetAlignBytes - 1u)) != 0u) {
                        return fail("verify_chain_mme_op9_ecb_image: dynamic HBM STATIC_DESC_V2 invalid size or offset");
                    }
                    prev_was_setup_desc = false;
                    prev_setup_wrote_0xb004 = true;
                    pos += sizeof(EngCmdStaticDescV2);
                    continue;
                }
                if (sd.size == 0u || (sd.size & 7u) != 0u ||
                    static_cast<size_t>(sd.addr_offset) + sd.size > mme_img.size()) {
                    return fail("verify_chain_mme_op9_ecb_image: STATIC_DESC_V2 payload OOB or unaligned");
                }

                // Walk QMAN packets inside payload to verify framing, 0xB004 absence, and SWTC placement.
                bool wrote_0xb004 = false;
                size_t qp = 0u;
                const uint8_t* qbase = mme_img.data() + sd.addr_offset;
                while (qp < sd.size) {
                    if (saw_qman_swtc) {
                        return fail("verify_chain_mme_op9_ecb_image: QMAN packet follows SWTC=1 inside payload");
                    }
                    if (qp + 8u > sd.size) {
                        return fail("verify_chain_mme_op9_ecb_image: truncated QMAN packet inside payload");
                    }
                    const uint32_t qw0 = read_u32_le(qbase + qp);
                    const uint32_t qw1 = read_u32_le(qbase + qp + 4u);
                    const uint32_t qop = (qw1 >> 24) & 0x1Fu;
                    const bool qswtc   = ((qw1 >> 30) & 1u) != 0u;
                    size_t qlen = 8u;
                    if (qop == kQmanWreg32) {
                        const uint16_t reg = static_cast<uint16_t>((qw1 >> 8) & 0xFFFFu);
                        if (reg == kRegMmeCtrlLoCmd) wrote_0xb004 = true;
                        qlen = 8u;
                    } else if (qop == kQmanWregBulk) {
                        const uint32_t nqw = qw0 & 0xFFFFu;
                        const uint16_t rbase = static_cast<uint16_t>((qw1 >> 8) & 0xFFFFu);
                        const uint32_t rend  = static_cast<uint32_t>(rbase) + nqw * 8u;
                        if (kRegMmeCtrlLoCmd >= rbase && kRegMmeCtrlLoCmd < rend) wrote_0xb004 = true;
                        qlen = 8u + static_cast<size_t>(nqw) * 8u;
                    } else if (qop == kQmanMsgLong) {
                        qlen = 16u;
                    } else if (qop == kQmanMsgShort || qop == kQmanFence || qop == kQmanNop) {
                        qlen = 8u;
                    } else {
                        return fail("verify_chain_mme_op9_ecb_image: unknown QMAN opcode " + std::to_string(qop));
                    }
                    if (qp + qlen > sd.size) {
                        return fail("verify_chain_mme_op9_ecb_image: QMAN packet overruns STATIC_DESC_V2 payload");
                    }
                    if (qswtc) saw_qman_swtc = true;
                    qp += qlen;
                }
                prev_was_setup_desc = true;
                prev_setup_wrote_0xb004 = wrote_0xb004;
                pos += sizeof(EngCmdStaticDescV2);
                continue;
            }
            if (op == kEcbCmdBanzMoeExec) {
                if (saw_qman_swtc) {
                    return fail("verify_chain_mme_op9_ecb_image: op9 follows QMAN SWTC=1");
                }
                if ((pos % kEcbChunkBytes) + 8u > kEcbChunkBytes || pos + 8u > per_eng_bytes) {
                    return fail("verify_chain_mme_op9_ecb_image: op9 command straddles 256B chunk boundary");
                }
                if (!prev_was_setup_desc && !(allow_v5_dyn_standalone_op9 && min_abi_version >= 5u)) {
                    return fail("verify_chain_mme_op9_ecb_image: op9 without preceding STATIC_DESC_V2");
                }
                if (prev_setup_wrote_0xb004 && !(allow_v5_dyn_standalone_op9 && min_abi_version >= 5u)) {
                    return fail("verify_chain_mme_op9_ecb_image: STATIC_DESC_V2 before op9 wrote forbidden 0xB004");
                }
                const uint32_t ctrl_ca = read_u32_le(mme_img.data() + base + pos + 4u);
                if ((w0 & (kBanzMoeW0SwtcBit | kBanzMoeW0YieldBit)) != 0u) {
                    return fail("verify_chain_mme_op9_ecb_image: forbidden mid-chain SWTC/YIELD on op9");
                }
                const uint32_t cpu_idx = (w0 >> 8) & 0xFFu;
                if (cpu_idx != e) {
                    return fail("verify_chain_mme_op9_ecb_image: op9 cpu_index mismatch");
                }
                if (even_odd_2mme) {
                    const uint32_t slot_idx = (w0 >> 16) & 0xFFu;
                    if ((slot_idx & 1u) != e) {
                        return fail("verify_chain_mme_op9_ecb_image: even_odd_2mme parity mismatch on engine " +
                                    std::to_string(e) + " slot " + std::to_string(slot_idx));
                    }
                }
                if (wave_loop_single_op9) {
                    // fw_v1.5: each wave is ONE op9 starting at the engine's first slot; the firmware
                    // owns INTER_EB / SWTC placement, so the host command never carries INTER_EB.
                    const uint32_t slot_idx  = (w0 >> 16) & 0xFFu;
                    const uint32_t exp_start = even_odd_2mme ? e : 0u;
                    if (slot_idx != exp_start || (w0 & kBanzMoeW0InterEbBit) != 0u) {
                        return fail("verify_chain_mme_op9_ecb_image: wave_loop_single_op9 op9 on engine " +
                                    std::to_string(e) + " must start at slot " + std::to_string(exp_start) +
                                    " without INTER_EB (got slot " + std::to_string(slot_idx) + ")");
                    }
                }
                if (min_abi_version == 2u && ((w0 >> 24) != 0u)) {
                    return fail("verify_chain_mme_op9_ecb_image: ABI v2 op9 must have word0[31:24] == 0");
                }
                if ((ctrl_ca & 7u) != 0u ||
                    !banz_core_range_ok(ctrl_ca, min_ctrl_sz,
                                        kBanzArcCoreAddrMinGlobal, kBanzArcCoreAddrMaxGlobal)) {
                    return fail("verify_chain_mme_op9_ecb_image: invalid or unaligned op9 ctrl_core_addr");
                }
                ++op9_seen;
                prev_was_setup_desc = false;
                prev_setup_wrote_0xb004 = false;
                pos += 8u;
                continue;
            }
            return fail("verify_chain_mme_op9_ecb_image: unexpected Static ECB opcode " + std::to_string(op));
        }

        if (op9_seen != expected_op9_cmds_per_eng[e]) {
            return fail("verify_chain_mme_op9_ecb_image: op9 count mismatch on engine " + std::to_string(e) +
                        " (expected " + std::to_string(expected_op9_cmds_per_eng[e]) +
                        ", got " + std::to_string(op9_seen) + ")");
        }
        if (!saw_qman_swtc) {
            return fail("verify_chain_mme_op9_ecb_image: missing terminal QMAN SWTC=1 on engine " + std::to_string(e));
        }
    }
    return true;
}

namespace {

// fw_v1.6 mid_wave_cfg gate (mirrors banz_validate_ctrl in arc_fw/fw_v16/banz_moe_handler_v16.c and the
// unchanged copy in arc_fw/fw_v17/banz_moe_handler_v17.c; fw_v1.7 keeps the fw_v1.6 wire ABI byte-for-byte,
// so one encoder serves both images). 0 is always valid (disabled); nonzero needs ABI v5 + wave_loop_single_op9, SIGNAL and/or WAIT,
// mid_split_slot >= 1 and reserved bits [31:23] clear. mid_sob_id <= 8191 holds by field width.
bool validate_v5_mid_wave_cfg(const WaveMmeOp9ChainSpec& spec, uint8_t eff_abi, std::string* why) {
    const uint32_t cfg = spec.v5_mid_wave_cfg;
    auto fail = [&](const char* m) {
        if (why) *why = std::string("v5_mid_wave_cfg: ") + m;
        return false;
    };
    if (cfg == 0u) return true;
    if (eff_abi != 5u || !spec.wave_loop_single_op9) {
        return fail("requires ABI v5 (use_abi_v5) and wave_loop_single_op9=true (fw_v1.6 / fw_v1.7)");
    }
    if ((cfg & kBanzV5MidCfgRsvdMask) != 0u) {
        return fail("reserved bits [31:23] set (pack_v5_mid_wave_cfg rejected its input?)");
    }
    if ((cfg & (kBanzV5MidCfgSignalBit | kBanzV5MidCfgWaitBit)) == 0u) {
        return fail("nonzero config without MID_SIGNAL or MID_WAIT bit");
    }
    if (((cfg >> kBanzV5MidCfgSplitShift) & kBanzV5MidCfgSplitMask) == 0u) {
        return fail("mid_split_slot must be 1..255 when MID_SIGNAL or MID_WAIT is set");
    }
    return true;
}

} // namespace

bool encode_wave_op9_ctrl_block(const WaveOp9CtrlBlockV4Raw& base_v4,
                                const WaveMmeOp9ChainSpec& spec,
                                std::vector<uint8_t>& out_bytes,
                                uint64_t hbm_shared_dev_va,
                                uint32_t hbm_shared_core_base,
                                uint32_t slot_meta_core_addr,
                                uint32_t dyn_cfg_core_addr,
                                std::string* err_msg) {
    auto fail = [&](const std::string& m) {
        if (err_msg) *err_msg = m;
        return false;
    };
    if (base_v4.reserved0 != 0u) {
        return fail("encode_wave_op9_ctrl_block: reserved0 must be 0");
    }
    const uint8_t eff_abi = spec.use_abi_v5 ? 5u : spec.abi_version;
    if (eff_abi != 4u && eff_abi != 5u) {
        return fail("encode_wave_op9_ctrl_block: requires effective ABI version 4 or 5");
    }
    std::string loop_why;
    if (spec.wave_loop_single_op9 &&
        !validate_wave_loop_single_op9(spec, static_cast<uint32_t>(base_v4.flags) | spec.v5_flags, &loop_why)) {
        return fail("encode_wave_op9_ctrl_block: " + loop_why);
    }
    if (!validate_v5_mid_wave_cfg(spec, eff_abi, &loop_why)) {
        return fail("encode_wave_op9_ctrl_block: " + loop_why);
    }

    if (eff_abi == 4u) {
        if (spec.v5_flags != 0u || spec.active_slots_hbm_va != 0ULL || spec.tier_tmpl_table_va != 0ULL ||
            slot_meta_core_addr != 0u || dyn_cfg_core_addr != 0u) {
            return fail("encode_wave_op9_ctrl_block: ABI v5 fields set while use_abi_v5==false");
        }
        if ((base_v4.flags & ~kBanzMoeCtrlFlagTelem) != 0u) {
            return fail("encode_wave_op9_ctrl_block: unknown ABI v4 flag bits set");
        }
        WaveOp9CtrlBlockV4Raw raw = base_v4;
        raw.abi_version = 4u;
        raw.struct_size = kBanzArcCtrlBlockBytesV4;
        out_bytes.resize(sizeof(raw));
        std::memcpy(out_bytes.data(), &raw, sizeof(raw));
        return true;
    }

    // ABI v5 (`fw_v1.2b`): 112 B exact wire struct (`struct_size == 112`) in 128 B aligned block.
    const uint32_t allowed_v5 = spec.wave_loop_single_op9 ? kBanzMoeCtrlFlagsV15Mask : kBanzMoeCtrlFlagsV5Mask;
    if ((spec.v5_flags & ~allowed_v5) != 0u ||
        (base_v4.flags & ~allowed_v5) != 0u) {
        return fail("encode_wave_op9_ctrl_block: unknown ABI v5 flag bits set");
    }
    const uint16_t merged_flags = static_cast<uint16_t>(base_v4.flags | spec.v5_flags);

    uint32_t active_ca = 0u;
    if (spec.active_slots_hbm_va != 0ULL) {
        if ((spec.active_slots_hbm_va & 7ULL) != 0ULL) {
            return fail("encode_wave_op9_ctrl_block: active_slots_hbm_va must be 8B-aligned");
        }
        if (spec.active_slots_hbm_va >= kBanzArcCoreAddrMinGlobal &&
            spec.active_slots_hbm_va <= kBanzArcCoreAddrMaxGlobal) {
            active_ca = static_cast<uint32_t>(spec.active_slots_hbm_va);
        } else if (hbm_shared_dev_va != 0ULL && spec.active_slots_hbm_va >= hbm_shared_dev_va) {
            const uint64_t rel = spec.active_slots_hbm_va - hbm_shared_dev_va;
            if (rel > (static_cast<uint64_t>(kBanzArcCoreAddrMaxGlobal) - hbm_shared_core_base)) {
                return fail("encode_wave_op9_ctrl_block: active_slots_hbm_va exceeds ARC core window");
            }
            active_ca = static_cast<uint32_t>(static_cast<uint64_t>(hbm_shared_core_base) + rel);
        } else {
            return fail("encode_wave_op9_ctrl_block: active_slots_hbm_va cannot be mapped to ARC core_addr");
        }
        if ((active_ca & 7u) != 0u ||
            !banz_core_range_ok(active_ca, 8u, base_v4.hbm_min_core_addr, base_v4.hbm_max_core_addr)) {
            return fail("encode_wave_op9_ctrl_block: active_slots_core_addr outside HBM core window");
        }
    }
    if (spec.tier_tmpl_table_va != 0ULL && (spec.tier_tmpl_table_va & 7ULL) != 0ULL) {
        return fail("encode_wave_op9_ctrl_block: tier_tmpl_table_va must be 8B-aligned");
    }

    const bool dyn_patch_on = (merged_flags & kBanzMoeCtrlFlagV5DynPatch) != 0u;
    if (dyn_patch_on) {
        const uint32_t meta_bytes = (base_v4.num_slots > 0u) ? (base_v4.num_slots * 4u) : 4u;
        const bool v13_packed = (slot_meta_core_addr == 0u && base_v4.num_experts <= 1022u);
        if (!v13_packed &&
            (slot_meta_core_addr == 0u || (slot_meta_core_addr & 7u) != 0u ||
             !banz_core_range_ok(slot_meta_core_addr, meta_bytes,
                                 base_v4.hbm_min_core_addr, base_v4.hbm_max_core_addr))) {
            return fail("encode_wave_op9_ctrl_block: V5_DYN_PATCH requires valid 8B-aligned slot_meta_core_addr (or 0 for fw_v1.3 packed)");
        }
        if (dyn_cfg_core_addr == 0u || (dyn_cfg_core_addr & 7u) != 0u ||
            !banz_core_range_ok(dyn_cfg_core_addr, 32u,
                                base_v4.hbm_min_core_addr, base_v4.hbm_max_core_addr)) {
            return fail("encode_wave_op9_ctrl_block: V5_DYN_PATCH requires valid 8B-aligned dyn_cfg_core_addr");
        }
    } else if (slot_meta_core_addr != 0u || dyn_cfg_core_addr != 0u) {
        return fail("encode_wave_op9_ctrl_block: slot_meta/dyn_cfg must be 0 when V5_DYN_PATCH is off");
    }

    WaveOp9CtrlBlockV5Raw raw5{};
    raw5.v4                     = base_v4;
    raw5.v4.abi_version         = 5u;
    raw5.v4.struct_size         = kBanzArcCtrlBlockBytesV5;
    raw5.v4.flags               = merged_flags;
    raw5.active_slots_core_addr = active_ca;
    raw5.slot_meta_core_addr    = slot_meta_core_addr;
    raw5.dyn_cfg_core_addr      = dyn_cfg_core_addr;
    raw5.v5_reserved            = spec.v5_mid_wave_cfg; // validated above; 0 keeps fw_v1.5 bit-exact
    raw5.pad128[0] = raw5.pad128[1] = raw5.pad128[2] = raw5.pad128[3] = 0u;

    out_bytes.resize(sizeof(raw5));
    std::memcpy(out_bytes.data(), &raw5, sizeof(raw5));
    return true;
}

// Reusable uninitialized byte buffer for hot-path QMAN emission (zero memset on grow/append).
struct FastByteBuf {
    uint8_t* ptr_  = nullptr;
    size_t   size_ = 0u;
    size_t   cap_  = 0u;

    FastByteBuf() noexcept = default;
    ~FastByteBuf() noexcept { std::free(ptr_); }
    FastByteBuf(const FastByteBuf&) = delete;
    FastByteBuf& operator=(const FastByteBuf&) = delete;

    void clear() noexcept { size_ = 0u; }
    bool empty() const noexcept { return size_ == 0u; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    uint8_t* end() noexcept { return ptr_ + size_; }

    void grow_for(size_t need) {
        size_t new_cap = cap_ ? cap_ * 2u : 4096u;
        while (new_cap < need) new_cap *= 2u;
        auto* p = static_cast<uint8_t*>(std::realloc(ptr_, new_cap));
        if (!p) throw std::bad_alloc();
        ptr_ = p;
        cap_ = new_cap;
    }
    void reserve(size_t n) {
        if (n > cap_) grow_for(n);
    }
    uint8_t* alloc_uninit(size_t n) {
        const size_t old = size_;
        const size_t nxt = old + n;
        if (nxt > cap_) grow_for(nxt);
        size_ = nxt;
        return ptr_ + old;
    }
    void append(const void* src, size_t n) {
        if (n == 0u) return;
        std::memcpy(alloc_uninit(n), src, n);
    }
    void insert(uint8_t* /*pos*/, const uint8_t* first, const uint8_t* last) {
        append(first, static_cast<size_t>(last - first));
    }
};

struct ChainCompileScratch {
    static constexpr uint16_t kTpcShadowBaseReg = kRegTpcTensor0Base; // 0xB5DC
    static constexpr uint32_t kTpcShadowDwords  = (kRegTpcNonTensorLast - kRegTpcTensor0Base) / 4u + 1u; // 375

    struct TpcBox {
        // Interleaved register order [base0, size0, base1, size1, ..., base4, size4] (0xBAEC..0xBB10).
        uint32_t coords[10];
    };
    struct FastTpcStep {
        uint32_t off;          // byte offset in shared_tpc_blob (shared), tpc_priv_bytes[e] (private), or tpc_rw_qman_hbm_va (dyn_hbm)
        uint32_t len_and_flag; // bit 31 = is_shared, bit 30 = is_dyn_hbm, bits [12:0] = exact byte length (<= 8160)
    };
    struct TpcEcbStep {
        bool     is_shared       = false;
        bool     is_dyn_hbm      = false;
        size_t   shared_idx      = 0u;
        size_t   byte_beg        = 0u;
        size_t   byte_end        = 0u;
        size_t   bound_beg       = 0u;
        size_t   bound_end       = 0u;
        size_t   last_ctl_off    = SIZE_MAX;
        uint32_t dyn_addr_offset = 0u;
        uint32_t dyn_size        = 0u;
    };
    struct MmeEcbStep {
        bool     is_op9             = false;
        bool     is_dyn_hbm         = false;
        uint8_t  dyn_addr_index     = 0u;
        size_t   byte_beg           = 0u;
        size_t   byte_end           = 0u;
        size_t   bound_beg          = 0u;
        size_t   bound_end          = 0u;
        size_t   last_ctl_off       = SIZE_MAX;
        uint32_t op9_word0          = 0u;
        uint32_t op9_ctrl_core_addr = 0u;
        uint32_t dyn_addr_offset    = 0u;
        uint32_t dyn_size           = 0u;
    };
    struct SharedTpcChunkSpan {
        uint32_t offset = 0u;
        uint32_t length = 0u;
        uint64_t hash   = 0ULL;
    };
    struct DeltaChunk {
        bool     is_shared  = false;
        bool     is_dyn_hbm = false;
        uint32_t rel_off    = 0u;
        size_t   step_idx   = 0u;
        size_t   src_off    = 0u;
        size_t   len        = 0u;
    };
    struct PlainChunk {
        bool     is_dyn_hbm = false;
        uint32_t rel_off    = 0u;
        size_t   src_off    = 0u;
        size_t   len        = 0u;
    };
    struct MmeEmitItem {
        bool     is_op9             = false;
        bool     is_dyn_hbm         = false;
        uint8_t  addr_index         = 1u;
        uint32_t rel_off            = 0u;
        size_t   step_idx           = 0u;
        size_t   src_off            = 0u;
        size_t   len                = 0u;
        uint32_t op9_word0          = 0u;
        uint32_t op9_ctrl_core_addr = 0u;
        uint32_t dyn_addr_offset    = 0u;
    };

    std::array<FastByteBuf, 24>                              tpc_streams;
    std::array<std::vector<size_t>, 24>                      tpc_bounds;
    std::array<FastByteBuf, 24>                              tpc_priv_bytes;
    std::array<std::vector<size_t>, 24>                      tpc_priv_bounds;
    std::array<std::vector<TpcEcbStep>, 24>                  tpc_delta_steps;
    FastByteBuf                                              shared_tpc_blob;
    std::vector<SharedTpcChunkSpan>                          shared_tpc_spans;
    std::vector<uint32_t>                                    shared_tpc_ht;
    struct UnretiredOp9Wait {
        uint32_t tpc_slot       = 0u;
        uint16_t tpc_target     = 0u;
        uint32_t max_sob_before = 0u;
        uint32_t mme_slot       = ChainSyncConfig::kTotalSobs;
        uint16_t mme_target     = 0u;
    };
    struct PendingOp9SobPatch {
        size_t            op_index   = 0u;
        WaveOp9SobPatchFn fn{};
        uint8_t           sob_dcore  = 0u;
        uint16_t          sob_id     = 0u;
        uint16_t          sob_target = 0u;
        bool              wait_sob   = false;
    };

    std::vector<std::array<uint32_t, kTpcShadowDwords>>      tpc_shadow_vals;
    std::vector<std::array<uint8_t,  kTpcShadowDwords>>      tpc_shadow_valid;
    std::vector<std::array<uint32_t, kGaudi2MmeDescDwords>>  mme_shadow_vals;
    std::vector<std::array<uint8_t,  kGaudi2MmeDescDwords>>  mme_shadow_valid;
    std::array<FastByteBuf, 2>                               mme_priv_bytes;
    std::array<std::vector<size_t>, 2>                       mme_priv_bounds;
    std::array<std::vector<MmeEcbStep>, 2>                   mme_steps;
    std::array<std::vector<TpcBox>, 24>                      per_tpc_boxes;
    std::array<std::vector<uint8_t>, 24>                     common_pkts;
    std::array<std::vector<const MmeEngineDesc*>, 2>         per_eng;
    std::array<std::vector<DeltaChunk>, 24>                  tpc_delta_chunks;
    std::array<std::vector<PlainChunk>, 24>                  tpc_plain_chunks;
    std::array<std::vector<FastTpcStep>, 24>                 tpc_fast_steps;
    std::array<std::vector<MmeEmitItem>, 2>                  mme_emit_items;
    std::array<std::vector<const ChainOpSpec*>, 2>           mme_inflight;
    struct PendingRoceArRelBinding {
        uint32_t ar_index              = 0u;
        uint32_t num_doorbells         = 0u;
        uint16_t wait_target           = 0u;
        uint16_t rx_sob_id             = 0u;
        uint32_t dw0_sentinel          = 0u;
        uint64_t mon_arm_addr          = 0ULL;
        uint64_t rx_sob_addr           = 0ULL;
        std::array<uint64_t, RoceInChainArOpSpec::kMaxDoorbells> db_fifo_lbw64{};
        std::array<uint32_t, RoceInChainArOpSpec::kMaxDoorbells> db_dw1{};
        // Byte offsets relative to TPC0 private buffer (`tpc_priv_bytes[0]` or `tpc_streams[0]`):
        std::array<size_t, RoceInChainArOpSpec::kMaxDoorbells> dw0_src_off{};
        size_t   mon_arm_src_off       = 0u;
        size_t   sob_reset_src_off     = 0u;
    };

    std::vector<UnretiredOp9Wait>                            unretired_op9s;
    std::vector<PendingOp9SobPatch>                          pending_op9_sob_patches;
    std::vector<PendingRoceArRelBinding>                     pending_roce_ar_bindings;
    std::vector<uint16_t>                                    used_sobs;
    std::vector<uint32_t>                                    shared_rel_off;
    EngineEcbBuilder                                         ecb_builder;
    std::vector<uint8_t>                                     mme_stat_buf;

    // Stage-1 planned output layout for direct-to-destination Stage-2 emission (zero intermediate copy).
    uint32_t                 plan_n_tpc              = 0u;
    uint32_t                 plan_n_mme              = 0u;
    bool                     plan_tpc_use_steps      = false;
    bool                     plan_tpc_use_fast_steps = false;
    std::array<uint32_t, 24> plan_tpc_eng_priv_base  = {};
    uint32_t                 plan_tpc_max_ch        = 0u;
    uint32_t                 plan_tpc_per_eng_bytes = 0u;
    uint32_t                 plan_tpc_payload_base  = 0u;
    size_t                   plan_tpc_cur_rel       = 0u;
    size_t                   plan_tpc_total_bytes   = 0u;
    uint32_t                 plan_mme_max_ch        = 0u;
    uint32_t                 plan_mme_per_eng_bytes = 0u;
    uint32_t                 plan_mme_payload_base  = 0u;
    size_t                   plan_mme_cur_rel       = 0u;
    size_t                   plan_mme_total_bytes   = 0u;
    bool                     plan_mme_has_dyn_hbm   = false;
    bool                     plan_tpc_has_dyn_hbm   = false;
    uint8_t                  plan_op9_abi_ver       = 0u;
    bool                     plan_op9_skip_static   = false;
    bool                     plan_op9_even_odd      = false;
    bool                     plan_op9_all_even_odd  = true;
    bool                     plan_op9_all_wave_loop = true;
    std::array<uint32_t, 2>  plan_op9_cmds_per_eng  = {0u, 0u};
};

void ChainCompileScratchDeleter::operator()(ChainCompileScratch* p) const noexcept {
    delete p;
}

namespace {

struct CompileEnvFlags {
    bool group_equal_waits = false;
    bool fold_box          = false;
};

inline bool temp_ecb_fast_compile_env() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_TEMP_ECB_FAST_COMPILE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

struct PendingTempChainPdmaWait {
    DirectScalCard* card       = nullptr;
    uint64_t*       io_target  = nullptr;
    double          timeout_ms = 5000.0;
};
thread_local PendingTempChainPdmaWait g_pending_temp_pdma_wait{};

inline void store_u32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

// Inline packed 64-bit QMAN packet writers (bit-identical to scal_packets.cpp, zero bitfield shifts).
inline uint8_t* write_qman_wreg32_ctrl_at(uint8_t* p,
                                          uint16_t reg_offset,
                                          uint32_t value,
                                          bool eb,
                                          bool mb,
                                          bool swtc = false) noexcept {
    const uint32_t hi = (static_cast<uint32_t>(reg_offset) << 8)
                      | (kQmanWreg32 << 24)
                      | (eb ? (1u << 29) : 0u)
                      | (swtc ? (1u << 30) : 0u)
                      | (mb ? (1u << 31) : 0u);
    store_u64(p, static_cast<uint64_t>(value) | (static_cast<uint64_t>(hi) << 32));
    return p + 8u;
}

inline uint8_t* write_qman_wreg32_at(uint8_t* p,
                                     uint16_t reg_offset,
                                     uint32_t value,
                                     bool swtc = false) noexcept {
    const uint32_t hi = (static_cast<uint32_t>(reg_offset) << 8)
                      | (kQmanWreg32 << 24)
                      | (swtc ? (1u << 30) : 0u)
                      | (1u << 31);
    store_u64(p, static_cast<uint64_t>(value) | (static_cast<uint64_t>(hi) << 32));
    return p + 8u;
}

inline uint8_t* write_qman_wreg_bulk_hdr_at(uint8_t* p,
                                            uint16_t reg_offset,
                                            uint16_t num_qwords,
                                            bool swtc = false) noexcept {
    const uint32_t hi = (static_cast<uint32_t>(reg_offset) << 8)
                      | (kQmanWregBulk << 24)
                      | (swtc ? (1u << 30) : 0u)
                      | (1u << 31);
    store_u64(p, static_cast<uint64_t>(num_qwords) | (static_cast<uint64_t>(hi) << 32));
    return p + 8u;
}

inline uint8_t* write_qman_wreg_bulk_at(uint8_t* p,
                                        uint16_t reg_offset,
                                        const void* data,
                                        uint16_t num_qwords,
                                        bool swtc = false) noexcept {
    p = write_qman_wreg_bulk_hdr_at(p, reg_offset, num_qwords, swtc);
    const size_t nbytes = static_cast<size_t>(num_qwords) * 8u;
    std::memcpy(p, data, nbytes);
    return p + nbytes;
}

inline uint8_t* write_qman_msg_long_at(uint8_t* p,
                                       uint64_t addr,
                                       uint32_t value,
                                       bool eb,
                                       bool mb,
                                       bool swtc = false) noexcept {
    const uint32_t hi = (kQmanMsgLong << 24)
                      | (eb ? (1u << 29) : 0u)
                      | (swtc ? (1u << 30) : 0u)
                      | (mb ? (1u << 31) : 0u);
    store_u64(p, static_cast<uint64_t>(value) | (static_cast<uint64_t>(hi) << 32));
    store_u64(p + 8u, addr);
    return p + 16u;
}

inline uint8_t* write_qman_fence_at(uint8_t* p,
                                    uint8_t fence_id,
                                    uint8_t target_val,
                                    uint8_t dec_val,
                                    bool eb,
                                    bool mb,
                                    bool swtc = false) noexcept {
    const uint32_t lo = (static_cast<uint32_t>(dec_val) & 0x0Fu)
                      | (static_cast<uint32_t>(target_val) << 16)
                      | ((static_cast<uint32_t>(fence_id) & 0x03u) << 30);
    const uint32_t hi = (kQmanFence << 24)
                      | (eb ? (1u << 29) : 0u)
                      | (swtc ? (1u << 30) : 0u)
                      | (mb ? (1u << 31) : 0u);
    store_u64(p, static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    return p + 8u;
}

inline uint8_t* write_qman_nop_at(uint8_t* p,
                                  bool eb,
                                  bool mb,
                                  bool swtc = false) noexcept {
    const uint32_t hi = (kQmanNop << 24)
                      | (eb ? (1u << 29) : 0u)
                      | (swtc ? (1u << 30) : 0u)
                      | (mb ? (1u << 31) : 0u);
    store_u64(p, static_cast<uint64_t>(hi) << 32);
    return p + 8u;
}

inline uint8_t* alloc_tail(FastByteBuf& buf, size_t n) {
    return buf.alloc_uninit(n);
}

inline uint8_t* alloc_tail(std::vector<uint8_t>& buf, size_t n) {
    const size_t old = buf.size();
    buf.resize(old + n);
    return buf.data() + old;
}

template <typename Buf>
inline void fast_append_wreg32(Buf& out, uint16_t reg_offset, uint32_t value, bool swtc = false) {
    write_qman_wreg32_at(alloc_tail(out, 8u), reg_offset, value, swtc);
}

template <typename Buf>
inline void fast_append_wreg32_ctrl(Buf& out, uint16_t reg_offset, uint32_t value, bool eb, bool mb) {
    write_qman_wreg32_ctrl_at(alloc_tail(out, 8u), reg_offset, value, eb, mb, false);
}

template <typename Buf>
inline void fast_append_wreg_bulk(Buf& out,
                                  uint16_t reg_offset,
                                  const void* data,
                                  uint16_t num_qwords,
                                  bool swtc = false) {
    const size_t nbytes = 8u + static_cast<size_t>(num_qwords) * 8u;
    write_qman_wreg_bulk_at(alloc_tail(out, nbytes), reg_offset, data, num_qwords, swtc);
}

template <typename Buf>
inline void fast_append_msg_long(Buf& out,
                                 uint64_t addr,
                                 uint32_t value,
                                 bool eb,
                                 bool mb,
                                 bool swtc = false) {
    write_qman_msg_long_at(alloc_tail(out, 16u), addr, value, eb, mb, swtc);
}

template <typename Buf>
inline void fast_append_fence(Buf& out,
                              uint8_t fence_id,
                              uint8_t target_val,
                              uint8_t dec_val,
                              bool eb,
                              bool mb,
                              bool swtc = false) {
    write_qman_fence_at(alloc_tail(out, 8u), fence_id, target_val, dec_val, eb, mb, swtc);
}

template <typename Buf>
inline void fast_append_nop(Buf& out, bool eb, bool mb, bool swtc = false) {
    write_qman_nop_at(alloc_tail(out, 8u), eb, mb, swtc);
}

inline uint32_t make_tpc_kernel_config_inline(uint32_t num_srfs,
                                              bool small_vlm,
                                              uint8_t wr_rate_limit_rst_token,
                                              uint8_t rd_rate_limit_rst_token) noexcept {
    const uint32_t n = std::min<uint32_t>(num_srfs, 32u);
    const uint8_t safe_rd_rl = (rd_rate_limit_rst_token == 0u) ? uint8_t{0x20u} : rd_rate_limit_rst_token;
    const uint8_t safe_wr_rl = (wr_rate_limit_rst_token == 0u) ? uint8_t{0x20u} : wr_rate_limit_rst_token;
    return (small_vlm ? 1u : 0u)
         | (1u << 1)
         | ((n & 0x3Fu) << 2)
         | (static_cast<uint32_t>(safe_rd_rl) << 8)
         | (static_cast<uint32_t>(safe_wr_rl) << 16)
         | (1u << 24);
}

inline BlockTpcNonTensorDesc make_tpc_non_tensor_desc_inline(uint64_t kernel_text_va,
                                                             const uint32_t* srfs,
                                                             uint32_t num_srfs,
                                                             bool small_vlm,
                                                             uint8_t wr_rate_limit_rst_token,
                                                             uint8_t rd_rate_limit_rst_token) noexcept {
    BlockTpcNonTensorDesc d{};
    d.kernel_base_address_low  = static_cast<uint32_t>(kernel_text_va & 0xFFFFFFFFULL);
    d.kernel_base_address_high = static_cast<uint32_t>(kernel_text_va >> 32);
    const uint32_t n = std::min<uint32_t>(num_srfs, 32u);
    d.kernel_config = make_tpc_kernel_config_inline(n, small_vlm, wr_rate_limit_rst_token, rd_rate_limit_rst_token);
    if (srfs && n > 0u) {
        std::memcpy(d.srf, srfs, n * sizeof(uint32_t));
    }
    return d;
}

inline void copy_to_ecb_dst(uint8_t* dst, const uint8_t* src, size_t n, bool non_temporal) noexcept {
    if (n == 0u) return;
#if defined(__x86_64__) && defined(__AVX512F__)
    if (non_temporal && n >= 256u) {
        size_t i = 0u;
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 63u;
        if (mis != 0u) {
            const size_t head = 64u - mis;
            std::memcpy(dst, src, head);
            i = head;
        }
        for (; i + 256u <= n; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64u));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128u));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192u));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64u), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128u), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192u), v3);
        }
        for (; i + 64u <= n; i += 64u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
        if (i < n) {
            std::memcpy(dst + i, src + i, n - i);
        }
        return;
    }
#elif defined(__x86_64__) && defined(__AVX2__)
    if (non_temporal && n >= 256u) {
        size_t i = 0u;
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
        if (mis != 0u) {
            const size_t head = 32u - mis;
            std::memcpy(dst, src, head);
            i = head;
        }
        for (; i + 128u <= n; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
        }
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < n) {
            std::memcpy(dst + i, src + i, n - i);
        }
        return;
    }
#else
    (void)non_temporal;
#endif
    std::memcpy(dst, src, n);
}

inline void finish_ecb_stream_stores(bool non_temporal) noexcept {
#if defined(__x86_64__) && (defined(__AVX512F__) || defined(__AVX2__))
    if (non_temporal) _mm_sfence();
#else
    (void)non_temporal;
#endif
}

inline void write_dyn_ecb_switch_cq_256(uint8_t* dst, bool non_temporal = false) noexcept {
    alignas(64) uint8_t buf[kEcbChunkBytes];
    uint8_t* const out = non_temporal ? buf : dst;
    std::memset(out, 0, kEcbChunkBytes);
    const uint32_t hdr = kEcbListSize | (1u << 5) | (kEcbChunkBytes << 8);
    const uint32_t sw  = kEcbNop | (1u << 8);
    const uint32_t pad = kEcbNop | (((kEcbChunkBytes - 8u) / 4u - 1u) << 9);
    store_u32(out, hdr);
    store_u32(out + 4u, sw);
    store_u32(out + 8u, pad);
    if (non_temporal) {
        copy_to_ecb_dst(dst, buf, kEcbChunkBytes, true);
    }
}

inline void zero_pad_gap_nt(uint8_t* dst, size_t end_off, size_t aligned_off, bool non_temporal) noexcept {
    if (aligned_off <= end_off) return;
    const size_t n = aligned_off - end_off;
    if (non_temporal && n >= 64u && n <= 256u) {
        alignas(64) static const uint8_t kZero256[256] = {};
        copy_to_ecb_dst(dst + end_off, kZero256, n, true);
        return;
    }
    std::memset(dst + end_off, 0, n);
}

inline void finish_static_ecb_tail(uint8_t* dst, size_t pos, size_t target_bytes) noexcept {
    const size_t rem = pos & (kEcbChunkBytes - 1u);
    if (rem != 0u) {
        const size_t pad_bytes = kEcbChunkBytes - rem;
        const uint32_t nop = kEcbNop | (static_cast<uint32_t>((pad_bytes / 4u - 1u) & 0x007FFFFFu) << 9);
        store_u32(dst + pos, nop);
        if (pad_bytes > 4u) std::memset(dst + pos + 4u, 0, pad_bytes - 4u);
        pos += pad_bytes;
    }
    const uint32_t full_nop = kEcbNop | (((kEcbChunkBytes / 4u) - 1u) << 9);
    while (pos < target_bytes) {
        store_u32(dst + pos, full_nop);
        std::memset(dst + pos + 4u, 0, kEcbChunkBytes - 4u);
        pos += kEcbChunkBytes;
    }
    const uint32_t hdr = kEcbListSize | (1u << 5) | ((static_cast<uint32_t>(target_bytes) & 0x00FFFFFFu) << 8);
    store_u32(dst, hdr);
}

inline void write_tpc_static_ecb_fast(uint8_t* dst,
                                      uint8_t cpu_index,
                                      uint32_t payload_base,
                                      uint32_t priv_base,
                                      uint32_t max_ch,
                                      const std::vector<ChainCompileScratch::FastTpcStep>& steps,
                                      uint8_t normal_addr_index = 1u) noexcept {
    const size_t target_bytes = static_cast<size_t>(max_ch) * kEcbChunkBytes;
    const uint32_t base_w0 = kEcbStaticDescV2 | (static_cast<uint32_t>(cpu_index) << 8) |
                             ((static_cast<uint32_t>(normal_addr_index) & 0x07u) << 29);
    const uint32_t dyn_w0  = kEcbStaticDescV2 | (static_cast<uint32_t>(cpu_index) << 8) |
                             ((static_cast<uint32_t>(kDynHbmQmanRecipeBaseIndex) & 0x07u) << 29);
    const uint32_t priv_addr_base = payload_base + priv_base;
    const size_t n = steps.size();
    const auto* st = steps.data();
    size_t idx = 0u;
    size_t pos = 4u;

    // Chunk 0 fits up to 31 8-byte STATIC_DESC_V2 entries after the 4-byte LIST_SIZE header.
    const size_t n0 = std::min<size_t>(n, 31u);
    for (; idx < n0; ++idx) {
        const uint32_t lf = st[idx].len_and_flag;
        const bool is_dyn = (lf & 0x40000000u) != 0u;
        const uint32_t w0 = (is_dyn ? dyn_w0 : base_w0) | ((lf & 0x1FFFu) << 16);
        const uint32_t w1 = is_dyn ? st[idx].off
                                   : (((lf & 0x80000000u) ? payload_base : priv_addr_base) + st[idx].off);
        store_u64(dst + pos, static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32));
        pos += 8u;
    }
    if (idx < n) {
        // Exactly 4 bytes left in chunk 0 -> 1-dword NOP (padding=0) advances to offset 256.
        store_u32(dst + 252u, kEcbNop);
        pos = kEcbChunkBytes;
        // Subsequent chunks hold 32 entries each with zero per-entry chunk boundary checks.
        for (; idx < n; ++idx) {
            const uint32_t lf = st[idx].len_and_flag;
            const bool is_dyn = (lf & 0x40000000u) != 0u;
            const uint32_t w0 = (is_dyn ? dyn_w0 : base_w0) | ((lf & 0x1FFFu) << 16);
            const uint32_t w1 = is_dyn ? st[idx].off
                                       : (((lf & 0x80000000u) ? payload_base : priv_addr_base) + st[idx].off);
            store_u64(dst + pos, static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32));
            pos += 8u;
        }
    }
    finish_static_ecb_tail(dst, pos, target_bytes);
}

template <typename ChunkVec>
inline void write_tpc_static_ecb_direct(uint8_t* dst,
                                        uint8_t cpu_index,
                                        uint32_t payload_base,
                                        uint32_t max_ch,
                                        const ChunkVec& chunks,
                                        uint8_t normal_addr_index = 1u) noexcept {
    const size_t target_bytes = static_cast<size_t>(max_ch) * kEcbChunkBytes;
    const uint32_t base_w0 = kEcbStaticDescV2 | (static_cast<uint32_t>(cpu_index) << 8) |
                             ((static_cast<uint32_t>(normal_addr_index) & 0x07u) << 29);
    const uint32_t dyn_w0  = kEcbStaticDescV2 | (static_cast<uint32_t>(cpu_index) << 8) |
                             ((static_cast<uint32_t>(kDynHbmQmanRecipeBaseIndex) & 0x07u) << 29);
    const size_t n = chunks.size();
    const auto* ch = chunks.data();
    size_t idx = 0u;
    size_t pos = 4u;

    const size_t n0 = std::min<size_t>(n, 31u);
    for (; idx < n0; ++idx) {
        const bool is_dyn = ch[idx].is_dyn_hbm;
        const uint32_t w0 = (is_dyn ? dyn_w0 : base_w0) | ((static_cast<uint32_t>(ch[idx].len) & 0x1FFFu) << 16);
        const uint32_t w1 = is_dyn ? ch[idx].rel_off : (payload_base + ch[idx].rel_off);
        store_u64(dst + pos, static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32));
        pos += 8u;
    }
    if (idx < n) {
        store_u32(dst + 252u, kEcbNop);
        pos = kEcbChunkBytes;
        for (; idx < n; ++idx) {
            const bool is_dyn = ch[idx].is_dyn_hbm;
            const uint32_t w0 = (is_dyn ? dyn_w0 : base_w0) | ((static_cast<uint32_t>(ch[idx].len) & 0x1FFFu) << 16);
            const uint32_t w1 = is_dyn ? ch[idx].rel_off : (payload_base + ch[idx].rel_off);
            store_u64(dst + pos, static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32));
            pos += 8u;
        }
    }
    finish_static_ecb_tail(dst, pos, target_bytes);
}

inline void write_mme_static_ecb_direct(uint8_t* dst,
                                        uint32_t eng,
                                        uint32_t payload_base,
                                        uint32_t max_ch,
                                        const std::vector<ChainCompileScratch::MmeEmitItem>& items,
                                        uint8_t normal_addr_index = 1u) noexcept {
    const size_t target_bytes = static_cast<size_t>(max_ch) * kEcbChunkBytes;
    const uint32_t base_w0 = kEcbStaticDescV2 | ((eng & 0xFFu) << 8) |
                             ((static_cast<uint32_t>(normal_addr_index) & 0x07u) << 29);
    const size_t n = items.size();
    const auto* it = items.data();
    size_t idx = 0u;
    size_t pos = 4u;

    auto write_item = [&](const ChainCompileScratch::MmeEmitItem& ei, uint8_t* p) noexcept {
        if (ei.is_op9) {
            store_u64(p, static_cast<uint64_t>(ei.op9_word0) | (static_cast<uint64_t>(ei.op9_ctrl_core_addr) << 32));
        } else if (ei.is_dyn_hbm) {
            const uint32_t w0 = kEcbStaticDescV2
                              | ((eng & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(ei.len) & 0x1FFFu) << 16)
                              | ((static_cast<uint32_t>(ei.addr_index) & 0x07u) << 29);
            const uint32_t w1 = ei.dyn_addr_offset;
            store_u64(p, static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32));
        } else {
            const uint32_t w0 = base_w0 | ((static_cast<uint32_t>(ei.len) & 0x1FFFu) << 16);
            const uint32_t w1 = payload_base + ei.rel_off;
            store_u64(p, static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32));
        }
    };

    const size_t n0 = std::min<size_t>(n, 31u);
    for (; idx < n0; ++idx) {
        write_item(it[idx], dst + pos);
        pos += 8u;
    }
    if (idx < n) {
        store_u32(dst + 252u, kEcbNop);
        pos = kEcbChunkBytes;
        for (; idx < n; ++idx) {
            write_item(it[idx], dst + pos);
            pos += 8u;
        }
    }
    finish_static_ecb_tail(dst, pos, target_bytes);
}

inline void zero_pad_gap(uint8_t* dst, size_t end_off, size_t aligned_off) noexcept {
    if (aligned_off > end_off) {
        std::memset(dst + end_off, 0, aligned_off - end_off);
    }
}

inline void reset_compiled_chain_images(CompiledChainImages& out) noexcept {
    out.tpc_img.clear();
    out.tpc_stat_chunks    = 0u;
    out.tpc_eng_off_chunks = 0u;
    out.tpc_single_static  = true;
    out.mme_img.clear();
    out.mme_stat_chunks    = 0u;
    out.mme_eng_off_chunks = 0u;
    out.mme_single_static  = true;
    out.op_count           = 0u;
    out.tpc_op_count       = 0u;
    out.mme_op_count       = 0u;
    out.wave_op9_count     = 0u;
    out.dyn_hbm_qman_count = 0u;
    out.mme_rw_qman_hbm_va = 0ULL;
    out.dyn_hbm_tpc_count  = 0u;
    out.tpc_rw_qman_hbm_va = 0ULL;
    out.barrier_count      = 0u;
    out.tpc_sob_rollovers  = 0u;
    out.in_chain_sob_reset = true;
    out.used_sobs.clear();
    out.wave_op9_bindings.clear();
    out.mme_eb_emitted        = 0u;
    out.mme_eb_elided         = 0u;
    out.mme_eb_deferred       = 0u;
    out.roce_inchain_ar_count = 0u;
    out.roce_inchain_ar_bindings.clear();
}

inline uint64_t hash_qman_bytes(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, data + i, sizeof(w));
        h ^= w;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 31);
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        std::memcpy(&tail, data + i, len - i);
        h ^= tail;
        h *= 0x94D049BB133111EBULL;
        h ^= (h >> 31);
    }
    return h;
}

// Patches a single MME activation descriptor directly into `out_dw` (1 copy, zero intermediate buffer).
inline bool patch_mme_desc_to_ptr(const MmeDescriptorTemplate& tmpl,
                                  const std::array<uint32_t, kGaudi2MmeDescDwords>& dwords,
                                  uint64_t addr_a,
                                  uint64_t addr_b,
                                  uint64_t addr_c,
                                  uint32_t sob_addr,
                                  uint32_t* out_dw,
                                  uint64_t addr_cout1,
                                  int64_t act_delta_a,
                                  int64_t act_delta_b,
                                  int64_t act_delta_c,
                                  int64_t act_delta_cout1) noexcept {
    if (MmeDescriptorTemplate::has_store_en1(dwords) && addr_cout1 == 0ULL) {
        return false;
    }
    std::memcpy(out_dw, dwords.data(), kGaudi2MmeDescDwords * sizeof(uint32_t));
    const uint64_t eff_a = addr_a + static_cast<uint64_t>(tmpl.delta_a) + static_cast<uint64_t>(act_delta_a);
    const uint64_t eff_b = addr_b + static_cast<uint64_t>(tmpl.delta_b) + static_cast<uint64_t>(act_delta_b);
    const uint64_t eff_c = addr_c + static_cast<uint64_t>(tmpl.delta_c) + static_cast<uint64_t>(act_delta_c);
    if (tmpl.a_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        out_dw[tmpl.a_addr_lo_idx]     = static_cast<uint32_t>(eff_a & 0xFFFFFFFFu);
        out_dw[tmpl.a_addr_lo_idx + 1] = static_cast<uint32_t>(eff_a >> 32);
    }
    if (tmpl.b_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        out_dw[tmpl.b_addr_lo_idx]     = static_cast<uint32_t>(eff_b & 0xFFFFFFFFu);
        out_dw[tmpl.b_addr_lo_idx + 1] = static_cast<uint32_t>(eff_b >> 32);
    }
    if (tmpl.c_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        out_dw[tmpl.c_addr_lo_idx]     = static_cast<uint32_t>(eff_c & 0xFFFFFFFFu);
        out_dw[tmpl.c_addr_lo_idx + 1] = static_cast<uint32_t>(eff_c >> 32);
    }
    if (addr_cout1 != 0ULL && tmpl.cout1_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        const uint64_t eff_c1 =
            addr_cout1 + static_cast<uint64_t>(tmpl.delta_cout1) + static_cast<uint64_t>(act_delta_cout1);
        out_dw[tmpl.cout1_addr_lo_idx]     = static_cast<uint32_t>(eff_c1 & 0xFFFFFFFFu);
        out_dw[tmpl.cout1_addr_lo_idx + 1] = static_cast<uint32_t>(eff_c1 >> 32);
    }
    if (tmpl.sob_addr_idx < kGaudi2MmeDescDwords && sob_addr != 0u) {
        out_dw[tmpl.sob_addr_idx] = sob_addr;
    }
    return true;
}

// Patches a single MME activation descriptor directly in-place (1 copy, zero temporary template).
inline bool patch_mme_desc_from_tmpl(const MmeDescriptorTemplate& tmpl,
                                     const std::array<uint32_t, kGaudi2MmeDescDwords>& dwords,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t sob_addr,
                                     std::array<uint32_t, kGaudi2MmeDescDwords>& out,
                                     uint64_t addr_cout1,
                                     int64_t act_delta_a,
                                     int64_t act_delta_b,
                                     int64_t act_delta_c,
                                     int64_t act_delta_cout1) noexcept {
    return patch_mme_desc_to_ptr(tmpl, dwords, addr_a, addr_b, addr_c, sob_addr, out.data(),
                                 addr_cout1, act_delta_a, act_delta_b, act_delta_c, act_delta_cout1);
}

inline uint32_t compute_chain_tpc_cmd_val(bool first_op_on_core,
                                          bool cold_ic,
                                          uint8_t op_flags,
                                          bool smart_cache_inv) noexcept {
    if (!smart_cache_inv || first_op_on_core) {
        return cold_ic ? 0x0Fu : 0x0Eu;
    }
    if ((op_flags & kChainOpSkipDltCacheInv) != 0u) {
        return cold_ic ? 0x01u : 0x00u;
    }
    if ((op_flags & kChainOpSkipDcacheInv) != 0u) {
        return cold_ic ? 0x09u : 0x08u;
    }
    return cold_ic ? 0x0Fu : 0x0Eu;
}

bool compile_chain_stage1(const std::vector<ChainOpSpec>& ops,
                          const ChainSyncConfig& sync_cfg,
                          const ChainBuildOptions& opts,
                          CompiledChainImages& out,
                          ChainCompileScratch& scratch,
                          bool fast_broadcast,
                          std::string* err_msg,
                          const CompileEnvFlags* env_flags_override = nullptr) {
    reset_compiled_chain_images(out);
    if (ops.empty()) {
        if (err_msg) *err_msg = "compile_chain_images requires at least one ChainOpSpec";
        return false;
    }
    if (sync_cfg.num_tpc == 0u || sync_cfg.num_tpc > 24u ||
        sync_cfg.num_mme == 0u || sync_cfg.num_mme > 2u ||
        sync_cfg.sm_index > kBanzArcMaxSobDcore ||
        sync_cfg.sm_base_addr == 0ULL) {
        if (err_msg) *err_msg = "compile_chain_images: invalid ChainSyncConfig";
        return false;
    }

    const uint32_t n_tpc = sync_cfg.num_tpc;
    const uint32_t n_mme = sync_cfg.num_mme;
    constexpr uint32_t kTotalSobSlots = ChainSyncConfig::kNumTpcSobs + ChainSyncConfig::kNumMmeSobs;

    auto sob_id_for_slot = [&](uint32_t slot) noexcept -> uint16_t {
        return (slot < ChainSyncConfig::kNumTpcSobs)
                   ? sync_cfg.tpc_sobs[slot]
                   : sync_cfg.mme_sobs[slot - ChainSyncConfig::kNumTpcSobs];
    };
    auto sob_addr64 = [&](uint16_t sid) noexcept -> uint64_t {
        return sync_cfg.sm_base_addr + 4ULL * static_cast<uint64_t>(sid);
    };
    auto sob_lbu32 = [&](uint16_t sid) noexcept -> uint32_t {
        return static_cast<uint32_t>(sob_addr64(sid) & 0xFFFFFFFFULL);
    };
    auto mon_arm64 = [&](uint16_t mid) noexcept -> uint64_t {
        return sync_cfg.sm_base_addr + kG2SmMonArmOff + 4ULL * static_cast<uint64_t>(mid);
    };

    // Identify last TPC and last MME (normal, kWaveMmeOp9, or kDynHbmQmanMme) op indices for in_chain_sob_reset.
    size_t last_tpc_idx = ops.size();
    size_t last_mme_idx = ops.size();
    uint32_t tpc_op_cnt = 0u;
    uint32_t mme_op_cnt = 0u;
    uint32_t wave_op9_cnt = 0u;
    uint32_t dyn_hbm_qman_cnt = 0u;
    uint32_t dyn_hbm_tpc_cnt  = 0u;
    uint32_t roce_inchain_cnt = 0u;
    scratch.pending_roce_ar_bindings.clear();
    uint8_t  op9_abi_ver  = 0u;
    bool     any_op9_skip_static_desc = false;
    bool     any_op9_even_odd         = false;
    bool     all_op9_even_odd         = true;
    bool     all_op9_wave_loop        = true;  // fw_v1.5: every op9 wave is a single-op9 wave loop
    const uint32_t valid_mme_mask     = (1u << n_mme) - 1u;
    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        if (ops[oi].kind == ChainOpKind::kWaveMmeOp9) {
            if (ops[oi].engine_group != kScalGroupMme || !ops[oi].wave_op9) {
                if (err_msg) *err_msg = "kWaveMmeOp9 requires engine_group==kScalGroupMme and non-null wave_op9 at op " + std::to_string(oi);
                return false;
            }
            const uint8_t av = ops[oi].wave_op9->use_abi_v5 ? 5u : ops[oi].wave_op9->abi_version;
            if (av != 2u && av != 3u && av != 4u && av != 5u) {
                if (err_msg) *err_msg = "kWaveMmeOp9 unsupported abi_version at op " + std::to_string(oi);
                return false;
            }
            if (op9_abi_ver == 0u) {
                op9_abi_ver = av;
            } else if (op9_abi_ver != av) {
                if (err_msg) *err_msg = "kWaveMmeOp9 cannot mix different ABI versions inside one PreparedChain";
                return false;
            }
            last_mme_idx = oi;
            ++mme_op_cnt;
            ++wave_op9_cnt;
        } else if (ops[oi].kind == ChainOpKind::kDynHbmQmanMme) {
            if (ops[oi].engine_group != kScalGroupMme) {
                if (err_msg) *err_msg = "kDynHbmQmanMme requires engine_group==kScalGroupMme at op " + std::to_string(oi);
                return false;
            }
            if (ops[oi].mme_engine_mask == 0u || (ops[oi].mme_engine_mask & ~valid_mme_mask) != 0u) {
                if (err_msg) {
                    *err_msg = "kDynHbmQmanMme invalid mme_engine_mask=" + std::to_string(ops[oi].mme_engine_mask) +
                               " for num_mme=" + std::to_string(n_mme) + " at op " + std::to_string(oi);
                }
                return false;
            }
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if ((ops[oi].mme_engine_mask & (1u << e)) == 0u) continue;
                const uint32_t sz  = ops[oi].dyn_qman_size[e];
                const uint32_t off = ops[oi].dyn_qman_off[e];
                if (sz == 0u || sz > kDynHbmQmanMaxStageBytes || (sz & 7u) != 0u) {
                    if (err_msg) {
                        *err_msg = "kDynHbmQmanMme invalid dyn_qman_size=" + std::to_string(sz) +
                                   " (must be 8B-aligned in [8..8184], < 8192) on engine " +
                                   std::to_string(e) + " at op " + std::to_string(oi);
                    }
                    return false;
                }
                if ((off & (kDynHbmQmanOffsetAlignBytes - 1u)) != 0u) {
                    if (err_msg) {
                        *err_msg = "kDynHbmQmanMme dyn_qman_off=" + std::to_string(off) +
                                   " must be 256B-aligned on engine " + std::to_string(e) +
                                   " at op " + std::to_string(oi);
                    }
                    return false;
                }
                if (static_cast<uint64_t>(off) + static_cast<uint64_t>(sz) > 0xFFFFFFFFULL) {
                    if (err_msg) {
                        *err_msg = "kDynHbmQmanMme offset+size overflows 32-bit addr_offset on engine " +
                                   std::to_string(e) + " at op " + std::to_string(oi);
                    }
                    return false;
                }
            }
            last_mme_idx = oi;
            ++mme_op_cnt;
            ++dyn_hbm_qman_cnt;
        } else if (ops[oi].kind == ChainOpKind::kRoceInChainAr) {
            if (ops[oi].engine_group != kScalGroupTpc || ops[oi].roce_inchain_ar == nullptr) {
                if (err_msg) {
                    *err_msg = "kRoceInChainAr requires engine_group==kScalGroupTpc and non-null roce_inchain_ar at op " +
                               std::to_string(oi);
                }
                return false;
            }
            const RoceInChainArOpSpec& rs = *ops[oi].roce_inchain_ar;
            if (rs.num_doorbells == 0u || rs.num_doorbells > RoceInChainArOpSpec::kMaxDoorbells) {
                if (err_msg) {
                    *err_msg = "kRoceInChainAr invalid num_doorbells=" + std::to_string(rs.num_doorbells) +
                               " at op " + std::to_string(oi);
                }
                return false;
            }
            if (rs.wait_target == 0u || rs.wait_target > kG2MaxSobValue) {
                if (err_msg) {
                    *err_msg = "kRoceInChainAr invalid wait_target=" + std::to_string(rs.wait_target) +
                               " at op " + std::to_string(oi);
                }
                return false;
            }
            if (rs.sm_dcore != sync_cfg.sm_index) {
                if (err_msg) {
                    *err_msg = "kRoceInChainAr sm_dcore=" + std::to_string(rs.sm_dcore) +
                               " must match ChainSyncConfig::sm_index=" + std::to_string(sync_cfg.sm_index) +
                               " at op " + std::to_string(oi);
                }
                return false;
            }
            if (rs.rx_sob_id >= 8192u ||
                (rs.rx_sob_id >> 11) != (sync_cfg.tpc_sobs[0] >> 11)) {
                if (err_msg) {
                    *err_msg = "kRoceInChainAr rx_sob_id=" + std::to_string(rs.rx_sob_id) +
                               " outside PreparedChain 2048-SOB msb_sid group at op " + std::to_string(oi);
                }
                return false;
            }
            for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                if (rs.rx_sob_id == sob_id_for_slot(sl)) {
                    if (err_msg) {
                        *err_msg = "kRoceInChainAr rx_sob_id=" + std::to_string(rs.rx_sob_id) +
                                   " collides with PreparedChain compute SOB at op " + std::to_string(oi);
                    }
                    return false;
                }
            }
            constexpr uint64_t kNicUmrBase = 0x1000007FFD400000ULL;
            constexpr uint64_t kNicUmrEnd  = 0x1000007FFD9AF000ULL;
            for (uint32_t di = 0u; di < rs.num_doorbells; ++di) {
                const uint64_t a = rs.db_fifo_lbw64[di];
                if (a < kNicUmrBase || a >= kNicUmrEnd || (a & 7ULL) != 0ULL || rs.db_dw1[di] == 0u) {
                    if (err_msg) {
                        *err_msg = "kRoceInChainAr invalid NIC UMR doorbell addr/dw1 at op " +
                                   std::to_string(oi) + " db " + std::to_string(di);
                    }
                    return false;
                }
            }
            last_tpc_idx = oi;
            ++tpc_op_cnt;
            ++roce_inchain_cnt;
        } else if (ops[oi].kind == ChainOpKind::kNormal) {
            if (ops[oi].engine_group == kScalGroupTpc) {
                if ((ops[oi].flags & kChainOpDynHbmTpcTrigger) != 0u) {
                    const uint32_t sz  = ops[oi].dyn_tpc_qman_size;
                    const uint32_t off = ops[oi].dyn_tpc_qman_off;
                    if (sz == 0u || sz > kDynHbmQmanMaxStageBytes || (sz & 7u) != 0u) {
                        if (err_msg) {
                            *err_msg = "kChainOpDynHbmTpcTrigger invalid dyn_tpc_qman_size=" + std::to_string(sz) +
                                       " (must be 8B-aligned in [8..8184]) at op " + std::to_string(oi);
                        }
                        return false;
                    }
                    if ((off & (kDynHbmQmanOffsetAlignBytes - 1u)) != 0u) {
                        if (err_msg) {
                            *err_msg = "kChainOpDynHbmTpcTrigger dyn_tpc_qman_off=" + std::to_string(off) +
                                       " must be 256B-aligned at op " + std::to_string(oi);
                        }
                        return false;
                    }
                    if (static_cast<uint64_t>(off) + static_cast<uint64_t>(sz) > 0xFFFFFFFFULL) {
                        if (err_msg) {
                            *err_msg = "kChainOpDynHbmTpcTrigger offset+size overflows 32-bit addr_offset at op " +
                                       std::to_string(oi);
                        }
                        return false;
                    }
                    ++dyn_hbm_tpc_cnt;
                }
                last_tpc_idx = oi;
                ++tpc_op_cnt;
            } else if (ops[oi].engine_group == kScalGroupMme) {
                last_mme_idx = oi;
                ++mme_op_cnt;
            } else {
                if (err_msg) *err_msg = "Unsupported engine_group in ChainOpSpec at index " + std::to_string(oi);
                return false;
            }
        } else {
            if (err_msg) *err_msg = "Unsupported ChainOpKind at index " + std::to_string(oi);
            return false;
        }
    }
    if (dyn_hbm_qman_cnt > 0u || opts.mme_rw_qman_hbm_va != 0ULL) {
        if (!validate_dyn_hbm_qman_va(opts.mme_rw_qman_hbm_va, err_msg)) {
            return false;
        }
        for (size_t oi = 0u; oi < ops.size(); ++oi) {
            if (ops[oi].kind != ChainOpKind::kDynHbmQmanMme) continue;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if ((ops[oi].mme_engine_mask & (1u << e)) == 0u) continue;
                const uint64_t span = static_cast<uint64_t>(ops[oi].dyn_qman_off[e]) +
                                      static_cast<uint64_t>(ops[oi].dyn_qman_size[e]);
                if (span > kG2HbmVaSpaceEnd - opts.mme_rw_qman_hbm_va) {
                    if (err_msg) {
                        *err_msg = "kDynHbmQmanMme HBM stage extends past Gaudi 2 HBM VA space at op " +
                                   std::to_string(oi);
                    }
                    return false;
                }
            }
        }
    }
    if (dyn_hbm_tpc_cnt > 0u || opts.tpc_rw_qman_hbm_va != 0ULL) {
        if (!validate_dyn_hbm_qman_va(opts.tpc_rw_qman_hbm_va, err_msg)) {
            return false;
        }
        for (size_t oi = 0u; oi < ops.size(); ++oi) {
            if (ops[oi].kind != ChainOpKind::kNormal || ops[oi].engine_group != kScalGroupTpc ||
                (ops[oi].flags & kChainOpDynHbmTpcTrigger) == 0u) {
                continue;
            }
            const uint64_t span = static_cast<uint64_t>(ops[oi].dyn_tpc_qman_off) +
                                  static_cast<uint64_t>(ops[oi].dyn_tpc_qman_size);
            if (span > kG2HbmVaSpaceEnd - opts.tpc_rw_qman_hbm_va) {
                if (err_msg) {
                    *err_msg = "kChainOpDynHbmTpcTrigger HBM stage extends past Gaudi 2 HBM VA space at op " +
                               std::to_string(oi);
                }
                return false;
            }
        }
    }
    if (wave_op9_cnt > 0u) {
        const uint64_t expected_sm_base =
            kG2Dcore0SmObjsBase + static_cast<uint64_t>(sync_cfg.sm_index) * kG2DcoreStride;
        if (sync_cfg.sm_base_addr != expected_sm_base) {
            if (err_msg) {
                *err_msg = "compile_chain_images: ChainSyncConfig sm_base_addr does not match sm_index for kWaveMmeOp9";
            }
            return false;
        }
    }

    using TpcBox             = ChainCompileScratch::TpcBox;
    using FastTpcStep        = ChainCompileScratch::FastTpcStep;
    using TpcEcbStep         = ChainCompileScratch::TpcEcbStep;
    using MmeEcbStep         = ChainCompileScratch::MmeEcbStep;
    using SharedTpcChunkSpan = ChainCompileScratch::SharedTpcChunkSpan;
    using DeltaChunk         = ChainCompileScratch::DeltaChunk;
    using PlainChunk         = ChainCompileScratch::PlainChunk;
    using MmeEmitItem        = ChainCompileScratch::MmeEmitItem;

    bool fold_box          = false;
    bool group_equal_waits = false;
    if (env_flags_override != nullptr) {
        group_equal_waits = env_flags_override->group_equal_waits;
        fold_box          = env_flags_override->fold_box;
    } else {
        const char* grouping   = std::getenv("BANZ_GROUP_EQUAL_WAITS");
        const char* inline_box = std::getenv("BANZ_INLINE_FIRST_BOX");
        fold_box          = (inline_box != nullptr && std::strcmp(inline_box, "1") == 0);
        group_equal_waits = (grouping != nullptr && std::strcmp(grouping, "1") == 0);
    }
    uint64_t folded_boxes = 0;
    uint32_t merged_waits = 0, emitted_waits = 0;

    // Per-engine shadow register state & broadcast shared TPC chunks.
    // Shadow arrays and hash tables are allocated/touched ONLY when `opts.enable_qman_delta_compaction == true`.
    // Zero-shadow broadcast (`fast_broadcast && !fold_box && !opts.enable_qman_delta_compaction`) uses
    // contiguous 64B-padded `shared_tpc_blob`/`tpc_priv_bytes` and 8B `tpc_fast_steps` (zero hashing, zero chunk split pass).
    const bool use_fast_broadcast = (fast_broadcast || dyn_hbm_tpc_cnt > 0u) &&
                                    !opts.enable_qman_delta_compaction && (!fold_box || dyn_hbm_tpc_cnt > 0u);
    const bool use_tpc_steps      = opts.enable_qman_delta_compaction || use_fast_broadcast;

    auto& tpc_streams = scratch.tpc_streams;
    auto& tpc_bounds  = scratch.tpc_bounds;
    if (!use_tpc_steps) {
        for (uint32_t t = 0u; t < n_tpc; ++t) {
            tpc_streams[t].clear();
            tpc_bounds[t].clear();
        }
    }
    std::array<size_t, 24>   tpc_last_ctl;
    std::array<uint64_t, 24> tpc_last_isa;
    std::array<bool, 24>     tpc_pending_eb;
    std::array<std::array<uint16_t, kTotalSobSlots>, 24> tpc_waited{};
    tpc_last_ctl.fill(SIZE_MAX);
    tpc_last_isa.fill(0ULL);
    tpc_pending_eb.fill(false);

    constexpr uint16_t kTpcShadowBaseReg = ChainCompileScratch::kTpcShadowBaseReg; // 0xB5DC
    auto& tpc_shadow_vals  = scratch.tpc_shadow_vals;
    auto& tpc_shadow_valid = scratch.tpc_shadow_valid;
    auto& tpc_priv_bytes   = scratch.tpc_priv_bytes;
    auto& tpc_priv_bounds  = scratch.tpc_priv_bounds;
    auto& tpc_delta_steps  = scratch.tpc_delta_steps;
    auto& tpc_fast_steps   = scratch.tpc_fast_steps;
    auto& shared_tpc_blob  = scratch.shared_tpc_blob;
    auto& shared_tpc_spans = scratch.shared_tpc_spans;
    auto& shared_tpc_ht    = scratch.shared_tpc_ht;
    auto& mme_shadow_vals  = scratch.mme_shadow_vals;
    auto& mme_shadow_valid = scratch.mme_shadow_valid;
    std::array<uint32_t, 24> tpc_common_sig{};
    uint32_t next_tpc_common_sig = 1u;
    std::array<uint32_t, 24> fast_priv_beg{};
    std::array<bool, 24>     fast_priv_open{};
    if (use_fast_broadcast) {
        const size_t reserve_steps = static_cast<size_t>(tpc_op_cnt) * 2u + 4u;
        for (uint32_t t = 0u; t < n_tpc; ++t) {
            tpc_priv_bytes[t].clear();
            tpc_fast_steps[t].clear();
            if (tpc_fast_steps[t].capacity() < reserve_steps) {
                tpc_fast_steps[t].reserve(reserve_steps);
            }
        }
        shared_tpc_blob.clear();
    } else if (use_tpc_steps) {
        for (uint32_t t = 0u; t < n_tpc; ++t) {
            tpc_priv_bytes[t].clear();
            tpc_priv_bounds[t].clear();
            tpc_delta_steps[t].clear();
        }
        shared_tpc_blob.clear();
        shared_tpc_spans.clear();
    }
    auto pad64_zero_buf = [](FastByteBuf& buf) {
        const size_t pad = (64u - (buf.size_ & 63u)) & 63u;
        if (pad != 0u) {
            if (buf.size_ + pad <= buf.cap_) {
                std::memset(buf.ptr_ + buf.size_, 0, pad);
                buf.size_ += pad;
            } else {
                std::memset(buf.alloc_uninit(pad), 0, pad);
            }
        }
    };
    auto close_fast_priv = [&](uint32_t t) {
        if (fast_priv_open[t]) {
            auto& pb = tpc_priv_bytes[t];
            const uint32_t len = static_cast<uint32_t>(pb.size_ - fast_priv_beg[t]);
            if (len > 0u) {
                tpc_fast_steps[t].push_back(FastTpcStep{fast_priv_beg[t], len});
                pad64_zero_buf(pb);
            }
            fast_priv_open[t] = false;
        }
    };
    auto push_fast_shared = [&](uint32_t t, uint32_t off, uint32_t len) {
        close_fast_priv(t);
        tpc_fast_steps[t].push_back(FastTpcStep{off, len | 0x80000000u});
        tpc_last_ctl[t] = SIZE_MAX;
    };
    auto push_fast_dyn_hbm = [&](uint32_t t, uint32_t off, uint32_t len) {
        close_fast_priv(t);
        tpc_fast_steps[t].push_back(FastTpcStep{off, len | 0x40000000u});
        tpc_last_ctl[t] = SIZE_MAX;
    };
    auto ensure_fast_priv_open = [&](uint32_t t, size_t next_pkt_bytes) {
        auto& pb = tpc_priv_bytes[t];
        if (fast_priv_open[t] && (pb.size_ - fast_priv_beg[t]) + next_pkt_bytes > 8160u) {
            close_fast_priv(t);
        }
        if (!fast_priv_open[t]) {
            fast_priv_beg[t] = static_cast<uint32_t>(pb.size_);
            fast_priv_open[t] = true;
        }
    };
    if (opts.enable_qman_delta_compaction) {
        if (tpc_shadow_vals.size() < n_tpc)  tpc_shadow_vals.resize(n_tpc);
        if (tpc_shadow_valid.size() < n_tpc) tpc_shadow_valid.resize(n_tpc);
        for (uint32_t t = 0u; t < n_tpc; ++t) {
            tpc_shadow_vals[t].fill(0u);
            tpc_shadow_valid[t].fill(0u);
        }
        if (shared_tpc_ht.empty()) {
            shared_tpc_ht.assign(1024u, UINT32_MAX);
        } else {
            std::fill(shared_tpc_ht.begin(), shared_tpc_ht.end(), UINT32_MAX);
        }
        if (mme_shadow_vals.size() < n_mme)  mme_shadow_vals.resize(n_mme);
        if (mme_shadow_valid.size() < n_mme) mme_shadow_valid.resize(n_mme);
        for (uint32_t e = 0u; e < n_mme; ++e) {
            mme_shadow_vals[e].fill(0u);
            mme_shadow_valid[e].fill(0u);
        }
    }
    auto tpc_priv_seg = [&](uint32_t t) -> TpcEcbStep& {
        if (tpc_delta_steps[t].empty() || tpc_delta_steps[t].back().is_shared ||
            tpc_delta_steps[t].back().is_dyn_hbm) {
            TpcEcbStep st{};
            st.is_shared    = false;
            st.is_dyn_hbm   = false;
            st.byte_beg     = tpc_priv_bytes[t].size();
            st.byte_end     = st.byte_beg;
            st.bound_beg    = tpc_priv_bounds[t].size();
            st.bound_end    = st.bound_beg;
            st.last_ctl_off = SIZE_MAX;
            tpc_delta_steps[t].push_back(st);
        }
        return tpc_delta_steps[t].back();
    };
    auto sync_tpc_priv_seg = [&](uint32_t t, TpcEcbStep& seg) noexcept {
        seg.byte_end  = tpc_priv_bytes[t].size();
        seg.bound_end = tpc_priv_bounds[t].size();
    };
    auto intern_shared_tpc_chunk = [&](const std::vector<uint8_t>& pkt, uint64_t h) -> size_t {
        const size_t pkt_len = pkt.size();
        if ((shared_tpc_spans.size() + 1u) * 2u > shared_tpc_ht.size()) {
            const size_t new_cap = std::max<size_t>(1024u, shared_tpc_ht.size() * 2u);
            shared_tpc_ht.assign(new_cap, UINT32_MAX);
            const size_t mask = new_cap - 1u;
            for (uint32_t idx = 0u; idx < static_cast<uint32_t>(shared_tpc_spans.size()); ++idx) {
                size_t slot = static_cast<size_t>(shared_tpc_spans[idx].hash) & mask;
                while (shared_tpc_ht[slot] != UINT32_MAX) {
                    slot = (slot + 1u) & mask;
                }
                shared_tpc_ht[slot] = idx;
            }
        }
        const size_t mask = shared_tpc_ht.size() - 1u;
        size_t slot = static_cast<size_t>(h) & mask;
        while (shared_tpc_ht[slot] != UINT32_MAX) {
            const uint32_t idx = shared_tpc_ht[slot];
            const auto& sp = shared_tpc_spans[idx];
            if (sp.hash == h && sp.length == pkt_len &&
                std::memcmp(shared_tpc_blob.data() + sp.offset, pkt.data(), pkt_len) == 0) {
                return static_cast<size_t>(idx);
            }
            slot = (slot + 1u) & mask;
        }
        const uint32_t new_idx = static_cast<uint32_t>(shared_tpc_spans.size());
        const uint32_t off = static_cast<uint32_t>(shared_tpc_blob.size());
        shared_tpc_blob.append(pkt.data(), pkt_len);
        shared_tpc_spans.push_back(SharedTpcChunkSpan{off, static_cast<uint32_t>(pkt_len), h});
        shared_tpc_ht[slot] = new_idx;
        return static_cast<size_t>(new_idx);
    };
    auto emit_delta_reg_range = [](auto& out_buf,
                                   uint16_t start_reg,
                                   const uint32_t* new_vals,
                                   uint32_t num_dw,
                                   uint32_t* shadow_vals,
                                   uint8_t* shadow_valid,
                                   uint16_t shadow_base_reg) {
        if (num_dw == 0u) return;
        const uint32_t base_idx = static_cast<uint32_t>(start_reg - shadow_base_reg) / 4u;
        auto is_dirty = [&](uint32_t idx) noexcept -> bool {
            return (shadow_valid[base_idx + idx] == 0u) || (shadow_vals[base_idx + idx] != new_vals[idx]);
        };
        uint32_t i = 0u;
        if ((start_reg & 7u) != 0u) {
            if (is_dirty(0u)) {
                fast_append_wreg32(out_buf, start_reg, new_vals[0], false);
            }
            i = 1u;
        }
        while (i + 1u < num_dw) {
            if (!is_dirty(i) && !is_dirty(i + 1u)) {
                i += 2u;
                continue;
            }
            const uint32_t run_start = i;
            uint32_t run_end = i + 2u;
            while (run_end + 1u < num_dw) {
                if (is_dirty(run_end) || is_dirty(run_end + 1u)) {
                    run_end += 2u;
                } else if (run_end + 3u < num_dw && (is_dirty(run_end + 2u) || is_dirty(run_end + 3u))) {
                    run_end += 4u;
                } else {
                    break;
                }
            }
            const uint32_t nqw = (run_end - run_start) / 2u;
            uint32_t dirty_dws = 0u;
            for (uint32_t j = run_start; j < run_end; ++j) {
                if (is_dirty(j)) ++dirty_dws;
            }
            if (nqw > 0u && (1u + nqw) <= dirty_dws) {
                fast_append_wreg_bulk(out_buf, static_cast<uint16_t>(start_reg + run_start * 4u),
                                      new_vals + run_start, static_cast<uint16_t>(nqw), false);
            } else {
                for (uint32_t j = run_start; j < run_end; ++j) {
                    if (is_dirty(j)) {
                        fast_append_wreg32(out_buf, static_cast<uint16_t>(start_reg + j * 4u), new_vals[j], false);
                    }
                }
            }
            i = run_end;
        }
        if (i < num_dw) {
            if (is_dirty(i)) {
                fast_append_wreg32(out_buf, static_cast<uint16_t>(start_reg + i * 4u), new_vals[i], false);
            }
        }
        for (uint32_t j = 0u; j < num_dw; ++j) {
            shadow_vals[base_idx + j]  = new_vals[j];
            shadow_valid[base_idx + j] = 1u;
        }
    };

    // MME per-engine Static ECB step list: flat POD steps backed by contiguous mme_priv_bytes/bounds.
    auto& mme_priv_bytes  = scratch.mme_priv_bytes;
    auto& mme_priv_bounds = scratch.mme_priv_bounds;
    auto& mme_steps       = scratch.mme_steps;
    for (uint32_t e = 0u; e < n_mme; ++e) {
        mme_priv_bytes[e].clear();
        mme_priv_bounds[e].clear();
        mme_steps[e].clear();
    }
    std::array<bool, 2>                mme_pending_eb{false, false};
    std::array<const ChainOpSpec*, 2>  mme_pending_b2b_op{nullptr, nullptr};
    // Every MME op committed on engine e since its last engine barrier (EB elision proof set).
    constexpr size_t kMaxMmeB2bInflight = 8u;
    auto& mme_inflight = scratch.mme_inflight;
    mme_inflight[0].clear();
    mme_inflight[1].clear();
    uint32_t mme_eb_emitted_cnt  = 0u;
    uint32_t mme_eb_elided_cnt   = 0u;
    uint32_t mme_eb_deferred_cnt = 0u;
    std::array<std::array<uint16_t, kTotalSobSlots>, 2> mme_waited{};
    // Dedicated MME Engine ARC-level TPC SOB watermark (`op9` firmware WAIT_SOB only, ).
    // Strictly separate from `mme_waited` (QMAN CQ-level MON_ARM+FENCE3), because QMAN CQ fences
    // do not block the Engine ARC CPU from executing `op9` and reading `s_topk_ids_shared[L]`.
    std::array<std::array<uint16_t, ChainSyncConfig::kNumTpcSobs>, 2> arc_waited{};
    // P1-4: Overrun side of 15-bit half-ring predicate `((hw - target) & 0x7FFF) < 0x4000`.
    using UnretiredOp9Wait   = ChainCompileScratch::UnretiredOp9Wait;
    using PendingOp9SobPatch = ChainCompileScratch::PendingOp9SobPatch;
    auto& unretired_op9s = scratch.unretired_op9s;
    unretired_op9s.clear();
    auto bind_unreleased_op9s_to_mme_signal = [&](uint32_t mme_slot, uint16_t mme_target) {
        for (auto& uw : unretired_op9s) {
            if (uw.mme_slot == kTotalSobSlots) {
                uw.mme_slot   = mme_slot;
                uw.mme_target = mme_target;
            }
        }
    };
    auto& pending_op9_sob_patches = scratch.pending_op9_sob_patches;
    pending_op9_sob_patches.clear();
    std::array<uint32_t, 2> op9_cmds_per_eng = {0u, 0u};

    auto qman_seg = [&](uint32_t e) -> MmeEcbStep& {
        if (mme_steps[e].empty() || mme_steps[e].back().is_op9 || mme_steps[e].back().is_dyn_hbm) {
            MmeEcbStep st{};
            st.is_op9       = false;
            st.is_dyn_hbm   = false;
            st.byte_beg     = mme_priv_bytes[e].size();
            st.byte_end     = st.byte_beg;
            st.bound_beg    = mme_priv_bounds[e].size();
            st.bound_end    = st.bound_beg;
            st.last_ctl_off = SIZE_MAX;
            mme_steps[e].push_back(st);
        }
        return mme_steps[e].back();
    };
    auto sync_mme_priv_seg = [&](uint32_t e, MmeEcbStep& seg) noexcept {
        seg.byte_end  = mme_priv_bytes[e].size();
        seg.bound_end = mme_priv_bounds[e].size();
    };

    std::array<uint16_t, kTotalSobSlots> sob_counts{};
    uint32_t nonzero_sob_mask = 0u;
    uint32_t cur_tpc_slot = 0u;
    uint32_t cur_mme_slot = ChainSyncConfig::kNumTpcSobs;
    uint32_t total_barriers = 0u;
    uint32_t tpc_sob_rollovers = 0u;

    constexpr uint32_t kAllTpcSobMask = (1u << ChainSyncConfig::kNumTpcSobs) - 1u;
    constexpr uint32_t kAllMmeSobMask =
        ((1u << ChainSyncConfig::kNumMmeSobs) - 1u) << ChainSyncConfig::kNumTpcSobs;
    constexpr uint32_t kAllSobMask = kAllTpcSobMask | kAllMmeSobMask;

    auto mark_bound = [](const auto& s, std::vector<size_t>& b) {
        if (b.empty() || b.back() != s.size()) b.push_back(s.size());
    };
    auto has_pending_wait_mask = [&](const std::array<uint16_t, kTotalSobSlots>& waited,
                                     const std::array<uint16_t, kTotalSobSlots>& target_sob,
                                     uint32_t slot_mask) -> bool {
        uint32_t rem_mask = slot_mask;
        while (rem_mask != 0u) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rem_mask));
            rem_mask &= (rem_mask - 1u);
            if (target_sob[sl] > waited[sl]) return true;
        }
        return false;
    };
    auto emit_wait_mask = [&](auto& s, std::vector<size_t>& b,
                              uint16_t mon_id,
                              std::array<uint16_t, kTotalSobSlots>& waited,
                              const std::array<uint16_t, kTotalSobSlots>& target_sob,
                              uint32_t slot_mask) -> bool {
        if (slot_mask == 0u) return false;
        bool emitted_any = false;
        uint32_t rem_mask = slot_mask;
        while (rem_mask != 0u) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rem_mask));
            rem_mask &= (rem_mask - 1u);
            if (target_sob[sl] > waited[sl]) {
                const auto arm = group_equal_waits
                    ? consume_wait_group(sl, slot_mask, target_sob, waited, sob_id_for_slot, merged_waits)
                    : make_g2_mon_arm(sob_id_for_slot(sl), target_sob[sl], false);
                ++emitted_waits;
                uint8_t* p = alloc_tail(s, 24u);
                p = write_qman_msg_long_at(p, mon_arm64(mon_id), arm,
                                           /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                write_qman_fence_at(p, kG2ChainQmanFenceId, 1u, 1u,
                                    /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                mark_bound(s, b);
                waited[sl] = target_sob[sl];
                emitted_any = true;
            }
        }
        return emitted_any;
    };
    auto emit_wait_slots = [&](auto& s, std::vector<size_t>& b,
                               uint16_t mon_id,
                               std::array<uint16_t, kTotalSobSlots>& waited,
                               const std::array<uint16_t, kTotalSobSlots>& target_sob,
                               bool wait_tpc, bool wait_mme) -> bool {
        const uint32_t mask =
            ((wait_tpc ? kAllTpcSobMask : 0u) | (wait_mme ? kAllMmeSobMask : 0u)) & nonzero_sob_mask;
        return emit_wait_mask(s, b, mon_id, waited, target_sob, mask);
    };
    auto emit_wreg32_ctrl = [](auto& s, uint16_t reg_off, uint32_t val,
                               bool eb, bool mb) {
        fast_append_wreg32_ctrl(s, reg_off, val, eb, mb);
    };

    // Group rotation & barrier-entry SOB epoch snapshot state (Fable Wave 2 #11/#12).
    uint32_t tpc_group_cursor = 0u;
    std::array<uint16_t, kTotalSobSlots> group_entry_sob{};
    uint32_t group_entry_nonzero_mask = 0u;
    bool any_prior_sob_flag = false;

    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        const ChainOpSpec& op = ops[oi];
#ifdef BANZ_DEVICE_TIMELINE
        bool traced_lane = false;
#endif
        const bool explicit_same_grp = (op.flags & kChainOpSameGroupAsPrev) != 0u;
        if (!explicit_same_grp) {
            group_entry_sob          = sob_counts;
            group_entry_nonzero_mask = nonzero_sob_mask;
        }

        const bool explicit_sobs = (op.flags & kChainOpExplicitSobSlots) != 0u;
        if (explicit_sobs && ((op.wait_sob_mask & ~kAllSobMask) != 0u)) {
            if (err_msg) {
                *err_msg = "Invalid wait_sob_mask (bits >= 24 set) in prepare_chain at op " + std::to_string(oi);
            }
            return false;
        }

        if (op.kind == ChainOpKind::kRoceInChainAr) {
            const RoceInChainArOpSpec& rs = *op.roce_inchain_ar;
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= ChainSyncConfig::kNumTpcSobs) {
                if (err_msg) {
                    *err_msg = "Explicit kRoceInChainAr signal_sob_slot=" + std::to_string(op.signal_sob_slot) +
                               " out of [0.." + std::to_string(ChainSyncConfig::kNumTpcSobs - 1u) +
                               "] at op " + std::to_string(oi);
                }
                return false;
            }
            if (!explicit_same_grp) {
                tpc_group_cursor = 0u;
            }
            const std::array<uint16_t, kTotalSobSlots>& wait_target_sob =
                explicit_same_grp ? group_entry_sob : sob_counts;
            const uint32_t wait_nonzero_mask =
                explicit_same_grp ? group_entry_nonzero_mask : nonzero_sob_mask;
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask =
                (explicit_sobs
                     ? op.wait_sob_mask
                     : ((want_wait_tpc ? kAllTpcSobMask : 0u) | (want_wait_mme ? kAllMmeSobMask : 0u))) &
                wait_nonzero_mask;

            const bool do_signal =
                op.signal_after ||
                (opts.in_chain_sob_reset && oi == last_tpc_idx);
            uint32_t sig_slot = cur_tpc_slot;
            if (explicit_sobs) {
                sig_slot = static_cast<uint32_t>(op.signal_sob_slot);
                if (do_signal && static_cast<uint32_t>(sob_counts[sig_slot]) + 1u > kG2MaxSobValue) {
                    if (err_msg) {
                        *err_msg = "kRoceInChainAr explicit TPC SOB slot " +
                                   std::to_string(op.signal_sob_slot) + " overflowed at op " + std::to_string(oi);
                    }
                    return false;
                }
            } else if (do_signal && static_cast<uint32_t>(sob_counts[cur_tpc_slot]) + 1u > kG2MaxSobValue) {
                if (cur_tpc_slot + 1u >= ChainSyncConfig::kNumTpcSobs) {
                    if (err_msg) *err_msg = "prepare_chain exceeded 16-SOB TPC hardware barrier capacity";
                    return false;
                }
                ++cur_tpc_slot;
                ++tpc_sob_rollovers;
                sig_slot = cur_tpc_slot;
            }
            const uint16_t sig_sob      = sob_id_for_slot(sig_slot);
            const uint64_t mon0_arm64   = mon_arm64(sync_cfg.mon_tpc[0]);
            const uint64_t rx_sob_a64   = sob_addr64(rs.rx_sob_id);
            const uint32_t rx_arm_val   = make_g2_mon_arm(rs.rx_sob_id, rs.wait_target, /*equal=*/false);
            const uint32_t sent_prefix  = (rs.dw0_sentinel & 0xFFFF0000u) | ((rs.ar_index & 0xFFu) << 8u);

            ChainCompileScratch::PendingRoceArRelBinding bind{};
            bind.ar_index      = rs.ar_index;
            bind.num_doorbells = rs.num_doorbells;
            bind.wait_target   = rs.wait_target;
            bind.rx_sob_id     = rs.rx_sob_id;
            bind.dw0_sentinel  = sent_prefix;
            bind.mon_arm_addr  = mon0_arm64;
            bind.rx_sob_addr   = rx_sob_a64;
            for (uint32_t di = 0u; di < rs.num_doorbells; ++di) {
                bind.db_fifo_lbw64[di] = rs.db_fifo_lbw64[di];
                bind.db_dw1[di]        = rs.db_dw1[di];
            }

            const size_t ar_seq_bytes = static_cast<size_t>(rs.num_doorbells) * 32u + 16u + 8u + 16u +
                                        (do_signal ? 16u : 0u)
#ifdef BANZ_DEVICE_TIMELINE
                                        + (queue_probe.base ? 32u : 0u)
#endif
                                        ;
            bool op_had_wait = false;

            auto emit_ar_body_to = [&](auto& buf, std::vector<size_t>* opt_bounds, size_t* opt_last_ctl) {
#ifdef BANZ_DEVICE_TIMELINE
                if (queue_probe.base) {
                    queue_probe.emit(buf, oi, 0, 0);
                    if (opt_bounds) mark_bound(buf, *opt_bounds);
                }
#endif
                for (uint32_t di = 0u; di < rs.num_doorbells; ++di) {
                    const uint32_t dw0_val = sent_prefix | (di & 0xFFu);
                    const size_t p0 = buf.size();
                    bind.dw0_src_off[di] = p0; // QmanPacketMsgLong::value is at byte offset +0
                    fast_append_msg_long(buf, rs.db_fifo_lbw64[di], dw0_val,
                                         /*eb=*/(di == 0u), /*mb=*/true, /*swtc=*/false);
                    if (opt_bounds) mark_bound(buf, *opt_bounds);
                    fast_append_msg_long(buf, rs.db_fifo_lbw64[di] + 4ULL, rs.db_dw1[di],
                                         /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                    if (opt_bounds) mark_bound(buf, *opt_bounds);
                }
                const size_t p_arm = buf.size();
                bind.mon_arm_src_off = p_arm; // QmanPacketMsgLong::value is at byte offset +0
                fast_append_msg_long(buf, mon0_arm64, rx_arm_val,
                                     /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                if (opt_bounds) mark_bound(buf, *opt_bounds);

                fast_append_fence(buf, kG2ChainQmanFenceId, 1u, 1u,
                                  /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                if (opt_bounds) mark_bound(buf, *opt_bounds);

                const size_t p_rst = buf.size();
                bind.sob_reset_src_off = p_rst + 8u; // QmanPacketMsgLong::addr is at byte offset +8
                if (opt_last_ctl) *opt_last_ctl = p_rst + 4u;
                fast_append_msg_long(buf, rx_sob_a64, 0u,
                                     /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                if (opt_bounds) mark_bound(buf, *opt_bounds);
#ifdef BANZ_DEVICE_TIMELINE
                if (queue_probe.base) {
                    queue_probe.emit(buf, oi, 1, 0);
                    if (opt_bounds) mark_bound(buf, *opt_bounds);
                }
#endif

                if (do_signal) {
                    const size_t p_sig = buf.size();
                    if (opt_last_ctl) *opt_last_ctl = p_sig + 4u;
                    fast_append_msg_long(buf, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                         /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                    if (opt_bounds) mark_bound(buf, *opt_bounds);
                }
            };

            if (use_fast_broadcast) {
                auto& pb = tpc_priv_bytes[0];
                if (wait_mask != 0u) {
                    uint32_t rm = wait_mask;
                    auto& waited_t = tpc_waited[0];
                    while (rm != 0u) {
                        const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rm));
                        rm &= (rm - 1u);
                        if (wait_target_sob[sl] > waited_t[sl]) {
                            const auto arm = group_equal_waits
                                ? consume_wait_group(sl, wait_mask, wait_target_sob, waited_t, sob_id_for_slot, merged_waits)
                                : make_g2_mon_arm(sob_id_for_slot(sl), wait_target_sob[sl], false);
                            ++emitted_waits;
                            ensure_fast_priv_open(0u, 24u);
                            uint8_t* p = alloc_tail(pb, 24u);
                            p = write_qman_msg_long_at(p, mon0_arm64, arm, false, true, false);
                            write_qman_fence_at(p, kG2ChainQmanFenceId, 1u, 1u, false, true, false);
                            waited_t[sl] = wait_target_sob[sl];
                            op_had_wait  = true;
                        }
                    }
                }
                ensure_fast_priv_open(0u, ar_seq_bytes);
                emit_ar_body_to(pb, nullptr, &tpc_last_ctl[0]);
            } else if (use_tpc_steps) {
                auto& seg = tpc_priv_seg(0u);
                auto& pb  = tpc_priv_bytes[0];
                auto& pbd = tpc_priv_bounds[0];
                if (wait_mask != 0u) {
                    if (emit_wait_mask(pb, pbd, sync_cfg.mon_tpc[0], tpc_waited[0], wait_target_sob, wait_mask)) {
                        op_had_wait = true;
                    }
                }
                emit_ar_body_to(pb, &pbd, &seg.last_ctl_off);
                sync_tpc_priv_seg(0u, seg);
            } else {
                auto& st = tpc_streams[0];
                auto& bd = tpc_bounds[0];
                if (wait_mask != 0u) {
                    if (emit_wait_mask(st, bd, sync_cfg.mon_tpc[0], tpc_waited[0], wait_target_sob, wait_mask)) {
                        op_had_wait = true;
                    }
                }
                emit_ar_body_to(st, &bd, &tpc_last_ctl[0]);
            }

            tpc_pending_eb[0] = false;
            scratch.pending_roce_ar_bindings.push_back(bind);
            ++total_barriers; // Hardware kSob receive fence
            if (op_had_wait) ++total_barriers;
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + 1u);
                nonzero_sob_mask |= (1u << sig_slot);
                tpc_waited[0][sig_slot] = sob_counts[sig_slot];
                any_prior_sob_flag = true;
            }
        } else if (op.kind == ChainOpKind::kNormal && op.engine_group == kScalGroupTpc) {
            const TpcLaunchParams& tp = op.tpc;
            if (tp.kernel_text_hbm_va == 0ULL || tp.tensors.empty() || tp.tensors.size() > 16u ||
                tp.wr_rate_limit_rst_token == 0u || tp.rd_rate_limit_rst_token == 0u) {
                if (err_msg) *err_msg = "Invalid TpcLaunchParams in prepare_chain at op " + std::to_string(oi);
                return false;
            }
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= ChainSyncConfig::kNumTpcSobs) {
                if (err_msg) {
                    *err_msg = "Explicit TPC signal_sob_slot=" + std::to_string(op.signal_sob_slot) +
                               " out of [0.." + std::to_string(ChainSyncConfig::kNumTpcSobs - 1u) +
                               "] at op " + std::to_string(oi);
                }
                return false;
            }
            const TpcChainBoxAssignment box_assign = assign_chain_tpc_engines_inline(
                op, n_tpc, opts.rotate_single_box_tpc, tpc_group_cursor);
            if (box_assign.out_of_range) {
                if (err_msg) {
                    *err_msg = "Explicit tpc_start_engine=" + std::to_string(op.tpc_start_engine) +
                               " >= n_tpc=" + std::to_string(n_tpc) +
                               " in prepare_chain at op " + std::to_string(oi);
                }
                return false;
            }

            const std::array<uint16_t, kTotalSobSlots>& wait_target_sob =
                explicit_same_grp ? group_entry_sob : sob_counts;
            const uint32_t wait_nonzero_mask =
                explicit_same_grp ? group_entry_nonzero_mask : nonzero_sob_mask;
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask =
                (explicit_sobs
                     ? op.wait_sob_mask
                     : ((want_wait_tpc ? kAllTpcSobMask : 0u) | (want_wait_mme ? kAllMmeSobMask : 0u))) &
                wait_nonzero_mask;

            auto& per_tpc_boxes = scratch.per_tpc_boxes;
            uint32_t g_sz[5], b_sz[5];
            for (int d = 0; d < 5; ++d) {
                g_sz[d] = std::max<uint32_t>(1u, tp.grid_size[d]);
                b_sz[d] = std::max<uint32_t>(1u, tp.box_size[d]);
            }
            const bool single_box_fast = (box_assign.total_boxes <= n_tpc);
            const bool grid_2d_plain =
                (g_sz[2] == 1u && g_sz[3] == 1u && g_sz[4] == 1u && !op.row_balance.active());
            const bool need_check_wait = (!op.signal_after && opts.in_chain_sob_reset && wait_mask != 0u);
            constexpr uint32_t kFastMboxCap = 8u;
            TpcBox fast_boxes[24];
            TpcBox fast_mboxes[24][kFastMboxCap];
            uint8_t fast_mbox_cnt[24];
            bool use_fast_mbox = false;
            uint32_t fast_box_mask = 0u;
            uint32_t active_tpcs = 0u;
            bool any_eng_will_wait = false;
            if (single_box_fast) {
                uint32_t box_idx = 0u;
                uint32_t t_cur   = box_assign.start_engine;
                if (grid_2d_plain) {
                    const uint32_t bc0 = tp.base_cord[0];
                    const uint32_t bc1 = tp.base_cord[1];
                    const uint32_t bc2 = tp.base_cord[2];
                    const uint32_t bc3 = tp.base_cord[3];
                    const uint32_t bc4 = tp.base_cord[4];
                    for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1]) {
                        const uint32_t s1 = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
                        for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
                            TpcBox& bx = fast_boxes[t_cur];
                            bx.coords[0] = bc0 + c0; bx.coords[1] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
                            bx.coords[2] = bc1 + c1; bx.coords[3] = s1;
                            bx.coords[4] = bc2;      bx.coords[5] = 1u;
                            bx.coords[6] = bc3;      bx.coords[7] = 1u;
                            bx.coords[8] = bc4;      bx.coords[9] = 1u;
                            fast_box_mask |= (1u << t_cur);
                            if (need_check_wait && !any_eng_will_wait &&
                                has_pending_wait_mask(tpc_waited[t_cur], wait_target_sob, wait_mask)) {
                                any_eng_will_wait = true;
                            }
                            if (++t_cur == n_tpc) t_cur = 0u;
                            ++box_idx;
                        }
                    }
                } else {
                    const bool rb_act = op.row_balance.active() && g_sz[2] == 1u && g_sz[3] == 1u && g_sz[4] == 1u;
                    const uint32_t n_boxes_d0 = (g_sz[0] - 1u) / b_sz[0] + 1u;
                    for (uint32_t c4 = 0u; c4 < g_sz[4]; c4 += b_sz[4])
                    for (uint32_t c3 = 0u; c3 < g_sz[3]; c3 += b_sz[3])
                    for (uint32_t c2 = 0u; c2 < g_sz[2]; c2 += b_sz[2])
                    for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1])
                    for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
                        TpcBox& bx = fast_boxes[t_cur];
                        bx.coords[0] = tp.base_cord[0] + c0; bx.coords[1] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
                        bx.coords[2] = tp.base_cord[1] + c1; bx.coords[3] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
                        bx.coords[4] = tp.base_cord[2] + c2; bx.coords[5] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
                        bx.coords[6] = tp.base_cord[3] + c3; bx.coords[7] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
                        bx.coords[8] = tp.base_cord[4] + c4; bx.coords[9] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
                        if (rb_act) {
                            if (op.row_balance.mode == 2u && g_sz[1] == 1u) {
                                uint32_t offset = 0u, elems = 0u;
                                if (op.row_balance.slice_dim0(g_sz[0], n_boxes_d0, n_tpc,
                                                              box_assign.start_engine, box_idx, offset, elems)) {
                                    bx.coords[0] = tp.base_cord[0] + offset;
                                    bx.coords[1] = elems;
                                }
                            } else {
                                uint32_t offset = 0u, rows = 0u;
                                if (op.row_balance.slice(n_boxes_d0, g_sz[1], b_sz[1],
                                                         n_tpc, box_assign.start_engine, box_idx, offset, rows)) {
                                    bx.coords[2] = tp.base_cord[1] + offset;
                                    bx.coords[3] = rows;
                                }
                            }
                        }
                        fast_box_mask |= (1u << t_cur);
                        if (need_check_wait && !any_eng_will_wait &&
                            has_pending_wait_mask(tpc_waited[t_cur], wait_target_sob, wait_mask)) {
                            any_eng_will_wait = true;
                        }
                        if (++t_cur == n_tpc) t_cur = 0u;
                        ++box_idx;
                    }
                }
                active_tpcs = box_idx;
            } else {
                uint64_t exact_boxes_2d = 0ULL;
                if (grid_2d_plain) {
                    const uint64_t nx = (b_sz[0] <= 1u) ? g_sz[0] : ((g_sz[0] - 1u) / b_sz[0] + 1u);
                    const uint64_t ny = (b_sz[1] <= 1u) ? g_sz[1] : ((g_sz[1] - 1u) / b_sz[1] + 1u);
                    exact_boxes_2d = nx * ny;
                }
                if (grid_2d_plain && exact_boxes_2d <= static_cast<uint64_t>(n_tpc) * kFastMboxCap) {
                    use_fast_mbox = true;
                    std::memset(fast_mbox_cnt, 0, n_tpc);
                    uint32_t t_cur = box_assign.start_engine;
                    const uint32_t bc0 = tp.base_cord[0];
                    const uint32_t bc1 = tp.base_cord[1];
                    const uint32_t bc2 = tp.base_cord[2];
                    const uint32_t bc3 = tp.base_cord[3];
                    const uint32_t bc4 = tp.base_cord[4];
                    for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1]) {
                        const uint32_t s1 = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
                        for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
                            TpcBox& bx = fast_mboxes[t_cur][fast_mbox_cnt[t_cur]++];
                            bx.coords[0] = bc0 + c0; bx.coords[1] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
                            bx.coords[2] = bc1 + c1; bx.coords[3] = s1;
                            bx.coords[4] = bc2;      bx.coords[5] = 1u;
                            bx.coords[6] = bc3;      bx.coords[7] = 1u;
                            bx.coords[8] = bc4;      bx.coords[9] = 1u;
                            if (++t_cur == n_tpc) t_cur = 0u;
                        }
                    }
                    active_tpcs = n_tpc; // total_boxes > n_tpc guarantees all n_tpc engines have >= 1 box
                    if (need_check_wait) {
                        for (uint32_t t = 0u; t < n_tpc; ++t) {
                            if (has_pending_wait_mask(tpc_waited[t], wait_target_sob, wait_mask)) {
                                any_eng_will_wait = true;
                                break;
                            }
                        }
                    }
                } else {
                    for (uint32_t t = 0u; t < n_tpc; ++t) per_tpc_boxes[t].clear();
                    uint32_t t_cur = box_assign.start_engine;
                    if (grid_2d_plain) {
                        const uint32_t bc0 = tp.base_cord[0];
                        const uint32_t bc1 = tp.base_cord[1];
                        const uint32_t bc2 = tp.base_cord[2];
                        const uint32_t bc3 = tp.base_cord[3];
                        const uint32_t bc4 = tp.base_cord[4];
                        for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1]) {
                            const uint32_t s1 = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
                            for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
                                TpcBox bx;
                                bx.coords[0] = bc0 + c0; bx.coords[1] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
                                bx.coords[2] = bc1 + c1; bx.coords[3] = s1;
                                bx.coords[4] = bc2;      bx.coords[5] = 1u;
                                bx.coords[6] = bc3;      bx.coords[7] = 1u;
                                bx.coords[8] = bc4;      bx.coords[9] = 1u;
                                per_tpc_boxes[t_cur].push_back(bx);
                                if (++t_cur == n_tpc) t_cur = 0u;
                            }
                        }
                    } else {
                        uint32_t box_idx = 0u;
                        const bool rb_act = op.row_balance.active() && g_sz[2] == 1u && g_sz[3] == 1u && g_sz[4] == 1u;
                        const uint32_t n_boxes_d0 = (g_sz[0] - 1u) / b_sz[0] + 1u;
                        for (uint32_t c4 = 0u; c4 < g_sz[4]; c4 += b_sz[4])
                        for (uint32_t c3 = 0u; c3 < g_sz[3]; c3 += b_sz[3])
                        for (uint32_t c2 = 0u; c2 < g_sz[2]; c2 += b_sz[2])
                        for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1])
                        for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
                            TpcBox bx;
                            bx.coords[0] = tp.base_cord[0] + c0; bx.coords[1] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
                            bx.coords[2] = tp.base_cord[1] + c1; bx.coords[3] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
                            bx.coords[4] = tp.base_cord[2] + c2; bx.coords[5] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
                            bx.coords[6] = tp.base_cord[3] + c3; bx.coords[7] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
                            bx.coords[8] = tp.base_cord[4] + c4; bx.coords[9] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
                            if (rb_act) {
                                if (op.row_balance.mode == 2u && g_sz[1] == 1u) {
                                    uint32_t offset = 0u, elems = 0u;
                                    if (op.row_balance.slice_dim0(g_sz[0], n_boxes_d0, n_tpc,
                                                                  box_assign.start_engine, box_idx, offset, elems)) {
                                        bx.coords[0] = tp.base_cord[0] + offset;
                                        bx.coords[1] = elems;
                                    }
                                } else {
                                    uint32_t offset = 0u, rows = 0u;
                                    if (op.row_balance.slice(n_boxes_d0, g_sz[1], b_sz[1],
                                                             n_tpc, box_assign.start_engine, box_idx, offset, rows)) {
                                        bx.coords[2] = tp.base_cord[1] + offset;
                                        bx.coords[3] = rows;
                                    }
                                }
                            }
                            per_tpc_boxes[t_cur].push_back(bx);
                            if (++t_cur == n_tpc) t_cur = 0u;
                            ++box_idx;
                        }
                    }
                    active_tpcs = n_tpc;
                    if (need_check_wait) {
                        for (uint32_t t = 0u; t < n_tpc; ++t) {
                            if (has_pending_wait_mask(tpc_waited[t], wait_target_sob, wait_mask)) {
                                any_eng_will_wait = true;
                                break;
                            }
                        }
                    }
                }
            }
            auto tpc_box_count = [&](uint32_t t) noexcept -> size_t {
                if (single_box_fast) return ((fast_box_mask & (1u << t)) != 0u) ? 1u : 0u;
                return use_fast_mbox ? static_cast<size_t>(fast_mbox_cnt[t]) : per_tpc_boxes[t].size();
            };
            auto tpc_box_ptr = [&](uint32_t t) noexcept -> const TpcBox* {
                if (single_box_fast) return &fast_boxes[t];
                return use_fast_mbox ? fast_mboxes[t] : per_tpc_boxes[t].data();
            };

            const bool dyn_tpc_trig = (op.flags & kChainOpDynHbmTpcTrigger) != 0u;
            if (dyn_tpc_trig && !single_box_fast) {
                if (err_msg) {
                    *err_msg = "kChainOpDynHbmTpcTrigger requires single box per active TPC (total_boxes <= n_tpc) at op " +
                               std::to_string(oi);
                }
                return false;
            }
            const bool op_use_tpc_auto_signal = opts.use_tpc_auto_signal && !dyn_tpc_trig;
            const bool any_prior_sob = any_prior_sob_flag;
            const bool do_signal = (op.signal_after ||
                                    (opts.in_chain_sob_reset && any_eng_will_wait) ||
                                    (opts.in_chain_sob_reset && oi == last_tpc_idx && any_prior_sob)) &&
                                   (active_tpcs > 0u);
            uint32_t sig_slot = cur_tpc_slot;
            if (explicit_sobs) {
                sig_slot = static_cast<uint32_t>(op.signal_sob_slot);
                if (do_signal && static_cast<uint32_t>(sob_counts[sig_slot]) + active_tpcs > kG2MaxSobValue) {
                    if (err_msg) {
                        *err_msg = "prepare_chain explicit TPC SOB slot " + std::to_string(sig_slot) +
                                   " overflowed 15-bit hardware counter at op " + std::to_string(oi);
                    }
                    return false;
                }
            } else if (do_signal && static_cast<uint32_t>(sob_counts[cur_tpc_slot]) + active_tpcs > kG2MaxSobValue) {
                if (cur_tpc_slot + 1u >= ChainSyncConfig::kNumTpcSobs) {
                    if (err_msg) *err_msg = "prepare_chain exceeded 16-SOB TPC hardware barrier capacity";
                    return false;
                }
                ++cur_tpc_slot;
                ++tpc_sob_rollovers;
                sig_slot = cur_tpc_slot;
            }
            const uint16_t sig_sob = sob_id_for_slot(sig_slot);
            BlockTpcNonTensorDesc nt{};
            const uint32_t* nt_words = nullptr;
            if (!use_fast_broadcast) {
                nt = make_tpc_non_tensor_desc_inline(
                    tp.kernel_text_hbm_va,
                    tp.srfs.empty() ? nullptr : tp.srfs.data(),
                    static_cast<uint32_t>(tp.srfs.size()),
                    tp.small_vlm,
                    tp.wr_rate_limit_rst_token,
                    tp.rd_rate_limit_rst_token);
                nt_words = reinterpret_cast<const uint32_t*>(&nt);
            }

            const size_t box_coord_bytes = opts.enable_qman_compaction ? 56u : 80u;
            auto write_tpc_box_coords_at = [&](uint8_t* p, const TpcBox& bx) noexcept -> uint8_t* {
                if (opts.enable_qman_compaction) {
                    p = write_qman_wreg32_at(p, 0xBAECu, bx.coords[0], false);
                    p = write_qman_wreg_bulk_at(p, 0xBAF0u, bx.coords + 1, 4u, false);
                    p = write_qman_wreg32_at(p, 0xBB10u, bx.coords[9], false);
                    return p;
                }
                for (int d = 0; d < 5; ++d) {
                    p = write_qman_wreg32_at(p, static_cast<uint16_t>(0xBAECu + d * 8u),      bx.coords[2 * d],     false);
                    p = write_qman_wreg32_at(p, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), bx.coords[2 * d + 1], false);
                }
                return p;
            };
            auto emit_tpc_box_coords = [&](auto& s, const TpcBox& bx) {
                write_tpc_box_coords_at(alloc_tail(s, box_coord_bytes), bx);
            };

            bool op_had_wait = false;
            if (opts.enable_qman_delta_compaction) {
                // Wave 24 T1-04: Per-TPC delta-register elision + O(N) shadow-class & hash broadcast dedup.
                auto& common_pkts = scratch.common_pkts;
                std::array<size_t, 24>  tpc_shared_idx;
                std::array<uint8_t, 24> tpc_common_src;
                tpc_shared_idx.fill(SIZE_MAX);
                tpc_common_src.fill(0xFFu);

                struct SigClass {
                    uint32_t old_sig;
                    bool     single_box_auto;
                    uint32_t new_sig;
                    uint8_t  rep_t;
                };
                SigClass sig_classes[24];
                uint32_t num_sig_classes = 0u;
                static_assert(sizeof(BlockTpcTensor) == 80u, "BlockTpcTensor must be 20 DW");
                constexpr uint32_t kSyncShadowIdx = (kRegTpcSyncObjMessage - kTpcShadowBaseReg) / 4u;
                constexpr uint32_t kNt12ShadowIdx = (kRegTpcNonTensorBase + 12u * 4u - kTpcShadowBaseReg) / 4u;
                const uint32_t n_tensors = static_cast<uint32_t>(tp.tensors.size());

                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    const size_t n_boxes = tpc_box_count(t);
                    if (n_boxes == 0u) continue;
                    const bool single_box_auto = do_signal && op_use_tpc_auto_signal && (n_boxes == 1u);
                    const uint32_t old_sig = tpc_common_sig[t];

                    uint32_t found = num_sig_classes;
                    for (uint32_t ci = 0u; ci < num_sig_classes; ++ci) {
                        if (sig_classes[ci].old_sig == old_sig &&
                            sig_classes[ci].single_box_auto == single_box_auto) {
                            found = ci;
                            break;
                        }
                    }
                    if (found < num_sig_classes) {
                        const uint8_t rep = sig_classes[found].rep_t;
                        tpc_common_src[t] = rep;
                        tpc_common_sig[t] = sig_classes[found].new_sig;
                        if (n_tensors > 0u) {
                            const uint32_t t_dw = n_tensors * 20u;
                            std::memcpy(tpc_shadow_vals[t].data(), tpc_shadow_vals[rep].data(),
                                        t_dw * sizeof(uint32_t));
                            std::memset(tpc_shadow_valid[t].data(), 1, t_dw);
                        }
                        std::memcpy(tpc_shadow_vals[t].data() + kSyncShadowIdx,
                                    tpc_shadow_vals[rep].data() + kSyncShadowIdx, 4u * sizeof(uint32_t));
                        std::memset(tpc_shadow_valid[t].data() + kSyncShadowIdx, 1, 4u);
                        std::memcpy(tpc_shadow_vals[t].data() + kNt12ShadowIdx,
                                    tpc_shadow_vals[rep].data() + kNt12ShadowIdx, 41u * sizeof(uint32_t));
                        std::memset(tpc_shadow_valid[t].data() + kNt12ShadowIdx, 1, 41u);
                    } else {
                        auto& cp = common_pkts[t];
                        cp.clear();
                        if (cp.capacity() < 256u) cp.reserve(256u);
                        for (size_t ti = 0u; ti < tp.tensors.size(); ++ti) {
                            const uint16_t tbase = static_cast<uint16_t>(kRegTpcTensor0Base + ti * sizeof(BlockTpcTensor));
                            const auto* tw = reinterpret_cast<const uint32_t*>(&tp.tensors[ti]);
                            emit_delta_reg_range(cp, tbase, tw, 20u,
                                                 tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                                 kTpcShadowBaseReg);
                        }
                        const uint32_t sync_and_kern[4] = {
                            single_box_auto ? 0x80000001u : 0x80000000u,
                            single_box_auto ? sob_lbu32(sig_sob) : sync_cfg.tpc_sink_sob_lbw,
                            nt_words[0],
                            nt_words[1],
                        };
                        emit_delta_reg_range(cp, kRegTpcSyncObjMessage, sync_and_kern, 4u,
                                             tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                             kTpcShadowBaseReg);
                        // NonTensor dw[12..52] (0xBB14..0xBBB4) skips box coords dw[2..11] (0xBAEC..0xBB10).
                        emit_delta_reg_range(cp, static_cast<uint16_t>(kRegTpcNonTensorBase + 12u * 4u),
                                             nt_words + 12, 41u,
                                             tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                             kTpcShadowBaseReg);
                        const uint32_t new_sig = next_tpc_common_sig++;
                        sig_classes[num_sig_classes++] =
                            SigClass{old_sig, single_box_auto, new_sig, static_cast<uint8_t>(t)};
                        tpc_common_src[t] = static_cast<uint8_t>(t);
                        tpc_common_sig[t] = new_sig;
                    }
                }
                // O(N) stack-hash dedup across distinct class outputs in strictly ascending min-TPC order
                // (preserves exact shared_tpc_chunks intern order for bit-identical ECB binaries).
                constexpr size_t kMaxSharedChunk = 8160u;
                uint8_t  class_canon[24];
                uint8_t  group_rep_t[24];
                uint64_t group_hash[24];
                uint32_t group_cnt[24];
                uint32_t num_groups = 0u;
                uint8_t  ht_slot[64];
                std::memset(ht_slot, 0xFF, sizeof(ht_slot));

                for (uint32_t ci = 0u; ci < num_sig_classes; ++ci) {
                    const uint8_t rep_t = sig_classes[ci].rep_t;
                    const auto& cp = common_pkts[rep_t];
                    if (cp.empty() || cp.size() > kMaxSharedChunk) {
                        class_canon[ci] = 0xFFu;
                        continue;
                    }
                    const uint64_t h = hash_qman_bytes(cp.data(), cp.size());
                    uint32_t slot = static_cast<uint32_t>(h) & 63u;
                    uint8_t found_g = 0xFFu;
                    while (ht_slot[slot] != 0xFFu) {
                        const uint8_t g = ht_slot[slot];
                        if (group_hash[g] == h) {
                            const auto& gcp = common_pkts[group_rep_t[g]];
                            if (gcp.size() == cp.size() &&
                                std::memcmp(gcp.data(), cp.data(), cp.size()) == 0) {
                                found_g = g;
                                break;
                            }
                        }
                        slot = (slot + 1u) & 63u;
                    }
                    if (found_g != 0xFFu) {
                        class_canon[ci] = found_g;
                    } else {
                        const uint8_t g = static_cast<uint8_t>(num_groups++);
                        group_rep_t[g]  = rep_t;
                        group_hash[g]   = h;
                        group_cnt[g]    = 0u;
                        ht_slot[slot]   = g;
                        class_canon[ci] = g;
                    }
                }
                if (num_groups > 0u) {
                    uint8_t rep_to_ci[24];
                    uint8_t tpc_group[24];
                    std::memset(rep_to_ci, 0xFF, sizeof(rep_to_ci));
                    std::memset(tpc_group, 0xFF, sizeof(tpc_group));
                    for (uint32_t ci = 0u; ci < num_sig_classes; ++ci) {
                        rep_to_ci[sig_classes[ci].rep_t] = static_cast<uint8_t>(ci);
                    }
                    for (uint32_t t = 0u; t < n_tpc; ++t) {
                        const uint8_t src = tpc_common_src[t];
                        if (src == 0xFFu) continue;
                        const uint8_t g = class_canon[rep_to_ci[src]];
                        if (g != 0xFFu) {
                            tpc_group[t] = g;
                            ++group_cnt[g];
                        }
                    }
                    size_t group_sidx[24];
                    for (uint32_t g = 0u; g < num_groups; ++g) {
                        group_sidx[g] = SIZE_MAX;
                        const size_t cnt = group_cnt[g];
                        if (cnt >= 2u) {
                            const auto& cp = common_pkts[group_rep_t[g]];
                            const size_t len = cp.size();
                            const size_t broadcast_cost =
                                static_cast<size_t>(align_up_u64(static_cast<uint64_t>(len), 64ULL)) + cnt * 16u;
                            const size_t private_cost = cnt * len;
                            if (broadcast_cost < private_cost) {
                                group_sidx[g] = intern_shared_tpc_chunk(cp, group_hash[g]);
                            }
                        }
                    }
                    for (uint32_t t = 0u; t < n_tpc; ++t) {
                        const uint8_t g = tpc_group[t];
                        if (g != 0xFFu && group_sidx[g] != SIZE_MAX) {
                            tpc_shared_idx[t] = group_sidx[g];
                        }
                    }
                }

                struct MbSigMap { uint32_t before; uint32_t after; };
                MbSigMap mb_sig_map[24];
                uint32_t mb_sig_cnt = 0u;

                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    const size_t n_boxes = tpc_box_count(t);
                    if (n_boxes == 0u) continue;
                    const TpcBox* const boxes = tpc_box_ptr(t);
                    const bool first_op_on_core = (tpc_last_isa[t] == 0ULL);
                    const bool cold_ic = first_op_on_core ? opts.initial_cold_icache
                                                          : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                    const bool single_box_auto = do_signal && op_use_tpc_auto_signal && (n_boxes == 1u);
                    auto& pb  = tpc_priv_bytes[t];
                    auto& pbd = tpc_priv_bounds[t];

                    auto emit_common = [&]() {
                        if (tpc_shared_idx[t] != SIZE_MAX) {
                            if (!tpc_delta_steps[t].empty() && !tpc_delta_steps[t].back().is_shared &&
                                !tpc_delta_steps[t].back().is_dyn_hbm) {
                                sync_tpc_priv_seg(t, tpc_delta_steps[t].back());
                            }
                            TpcEcbStep sh{};
                            sh.is_shared  = true;
                            sh.shared_idx = tpc_shared_idx[t];
                            tpc_delta_steps[t].push_back(sh);
                        } else {
                            const auto& cp = common_pkts[tpc_common_src[t]];
                            if (!cp.empty()) {
                                auto& seg = tpc_priv_seg(t);
                                pb.append(cp.data(), cp.size());
                                mark_bound(pb, pbd);
                                sync_tpc_priv_seg(t, seg);
                            }
                        }
                    };
                    auto emit_box_delta = [&](const TpcBox& bx) {
                        auto& seg = tpc_priv_seg(t);
                        emit_delta_reg_range(pb, 0xBAECu, bx.coords, 10u,
                                             tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                             kTpcShadowBaseReg);
                        if (pb.size() > seg.byte_beg) {
                            mark_bound(pb, pbd);
                        }
                        sync_tpc_priv_seg(t, seg);
                    };
                    auto emit_tpc_cmd_delta = [&](bool eb) {
                        uint32_t tpc_cmd_val = compute_chain_tpc_cmd_val(
                            first_op_on_core, cold_ic, op.flags, opts.enable_smart_cache_inv);
                        if (tpc_cmd_val == 0u) {
                            if (eb) {
                                auto& seg = tpc_priv_seg(t);
                                fast_append_nop(pb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                                mark_bound(pb, pbd);
                                sync_tpc_priv_seg(t, seg);
                            }
                            return;
                        }
                        auto& seg = tpc_priv_seg(t);
                        if (opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL) {
                            uint8_t* p = alloc_tail(pb, 24u);
                            p = write_qman_wreg32_at(p, kRegTpcIcacheBaseLo,
                                                     static_cast<uint32_t>(tp.kernel_text_hbm_va & 0xFFFFFFFFULL), false);
                            p = write_qman_wreg32_at(p, kRegTpcIcacheBaseHi,
                                                     static_cast<uint32_t>(tp.kernel_text_hbm_va >> 32), false);
                            tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                            write_qman_wreg32_ctrl_at(p, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true, false);
                        } else {
                            fast_append_wreg32_ctrl(pb, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true);
                        }
                        if (pb.size() > seg.byte_beg) {
                            mark_bound(pb, pbd);
                        }
                        sync_tpc_priv_seg(t, seg);
                    };

                    if (opts.enable_shadow_preload) {
                        emit_common();
                        emit_box_delta(boxes[0]);
                        {
                            auto& seg = tpc_priv_seg(t);
                            if (emit_wait_mask(pb, pbd,
                                               sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                            sync_tpc_priv_seg(t, seg);
                        }
                        emit_tpc_cmd_delta(/*eb=*/tpc_pending_eb[t]);
                        tpc_pending_eb[t] = false;
                    } else {
                        {
                            auto& seg = tpc_priv_seg(t);
                            if (emit_wait_mask(pb, pbd,
                                               sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                            sync_tpc_priv_seg(t, seg);
                        }
                        emit_common();
                        emit_box_delta(boxes[0]);
                        emit_tpc_cmd_delta(/*eb=*/true);
                        tpc_pending_eb[t] = false;
                    }

                    // Box 0 execute
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        auto& pseg = tpc_priv_seg(t);
                        queue_probe.emit(pb, oi, 0, t);
                        mark_bound(pb, pbd);
                        sync_tpc_priv_seg(t, pseg);
                    }
#endif
                    if (dyn_tpc_trig) {
                        if (!tpc_delta_steps[t].empty() && !tpc_delta_steps[t].back().is_shared &&
                            !tpc_delta_steps[t].back().is_dyn_hbm) {
                            sync_tpc_priv_seg(t, tpc_delta_steps[t].back());
                        }
                        TpcEcbStep dyn{};
                        dyn.is_dyn_hbm      = true;
                        dyn.dyn_addr_offset = op.dyn_tpc_qman_off;
                        dyn.dyn_size        = op.dyn_tpc_qman_size;
                        tpc_delta_steps[t].push_back(dyn);

                        auto& post = tpc_priv_seg(t);
                        if (do_signal) {
                            post.last_ctl_off = pb.size() + 4u;
                            fast_append_msg_long(pb, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                 /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                        } else {
                            post.last_ctl_off = pb.size() + 4u;
                            fast_append_nop(pb, /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                        }
                        tpc_pending_eb[t] = false;
                        mark_bound(pb, pbd);
                        sync_tpc_priv_seg(t, post);
                    } else {
                        auto& seg = tpc_priv_seg(t);
                        fast_append_wreg32(pb, kRegTpcExecute, 1u, false);
                        if (n_boxes == 1u && do_signal && !op_use_tpc_auto_signal) {
                            seg.last_ctl_off = pb.size() + 4u;
                            fast_append_msg_long(pb, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                 /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (opts.enable_tpc_shadow_preload_fix && opts.enable_shadow_preload && single_box_auto) {
                            tpc_pending_eb[t] = true;
                            seg.last_ctl_off  = SIZE_MAX;
                        } else {
                            seg.last_ctl_off = pb.size() + 4u;
                            fast_append_nop(pb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                        mark_bound(pb, pbd);
                        sync_tpc_priv_seg(t, seg);
                    }

                    // Additional boxes 1..K-1 (if any)
                    for (size_t bi = 1u; bi < n_boxes; ++bi) {
                        const bool is_last_box = (bi + 1u == n_boxes);
                        auto& seg = tpc_priv_seg(t);
                        if (is_last_box && do_signal && opts.use_tpc_auto_signal) {
                            const uint32_t last_sync[2] = {0x80000001u, sob_lbu32(sig_sob)};
                            emit_delta_reg_range(pb, kRegTpcSyncObjMessage, last_sync, 2u,
                                                 tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                                 kTpcShadowBaseReg);
                            const uint32_t prev_s = tpc_common_sig[t];
                            uint32_t after_s = 0u;
                            for (uint32_t mi = 0u; mi < mb_sig_cnt; ++mi) {
                                if (mb_sig_map[mi].before == prev_s) {
                                    after_s = mb_sig_map[mi].after;
                                    break;
                                }
                            }
                            if (after_s == 0u) {
                                after_s = next_tpc_common_sig++;
                                mb_sig_map[mb_sig_cnt++] = MbSigMap{prev_s, after_s};
                            }
                            tpc_common_sig[t] = after_s;
                        }
                        emit_box_delta(boxes[bi]);
                        fast_append_wreg32(pb, kRegTpcExecute, 1u, false);
                        if (is_last_box && do_signal && !opts.use_tpc_auto_signal) {
                            seg.last_ctl_off = pb.size() + 4u;
                            fast_append_msg_long(pb, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                 /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (is_last_box && opts.enable_tpc_shadow_preload_fix &&
                                   opts.enable_shadow_preload && opts.use_tpc_auto_signal) {
                            tpc_pending_eb[t] = true;
                            seg.last_ctl_off  = SIZE_MAX;
                        } else {
                            seg.last_ctl_off = pb.size() + 4u;
                            fast_append_nop(pb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                        mark_bound(pb, pbd);
                        sync_tpc_priv_seg(t, seg);
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        auto& seg = tpc_priv_seg(t);
                        seg.last_ctl_off = pb.size() + 4u;
                        queue_probe.emit(pb, oi, 1, t);
                        mark_bound(pb, pbd);
                        sync_tpc_priv_seg(t, seg);
                        traced_lane = true;
                    }
#endif
                    tpc_last_isa[t] = tp.kernel_text_hbm_va;
                }
            } else if (use_fast_broadcast) {
                // Zero-shadow, zero-hash broadcast TPC emission into 64B-padded contiguous arenas:
                // encode tensors + SyncObj + NonTensor ONCE straight into `shared_tpc_blob` (zero
                // intermediate stack `BlockTpcNonTensorDesc`), and emit compact 8B `FastTpcStep`s.
                uint32_t cnt_auto = 0u;
                uint32_t cnt_noauto = 0u;
                if (single_box_fast) {
                    if (do_signal && op_use_tpc_auto_signal) cnt_auto = active_tpcs;
                    else                                     cnt_noauto = active_tpcs;
                } else {
                    for (uint32_t t = 0u; t < n_tpc; ++t) {
                        const size_t nb = tpc_box_count(t);
                        if (nb == 0u) continue;
                        if (do_signal && op_use_tpc_auto_signal && nb == 1u) ++cnt_auto;
                        else ++cnt_noauto;
                    }
                }
                const size_t   n_tensors    = tp.tensors.size();
                const uint32_t common_len   = static_cast<uint32_t>(n_tensors * 96u + 16u + 224u);
                const uint32_t kva_lo       = static_cast<uint32_t>(tp.kernel_text_hbm_va & 0xFFFFFFFFULL);
                const uint32_t kva_hi       = static_cast<uint32_t>(tp.kernel_text_hbm_va >> 32);
                const uint32_t n_srfs       = std::min<uint32_t>(static_cast<uint32_t>(tp.srfs.size()), 32u);
                const uint32_t kcfg         = make_tpc_kernel_config_inline(
                    n_srfs, tp.small_vlm, tp.wr_rate_limit_rst_token, tp.rd_rate_limit_rst_token);
                const uint32_t* const srfs_p = (n_srfs > 0u) ? tp.srfs.data() : nullptr;
                const uint32_t sig_lbu      = sob_lbu32(sig_sob);
                const uint32_t sink_lbu     = sync_cfg.tpc_sink_sob_lbw;
                auto write_common_at = [&](uint8_t* p, bool sba) noexcept -> uint8_t* {
                    for (size_t ti = 0u; ti < n_tensors; ++ti) {
                        const uint16_t tbase = static_cast<uint16_t>(kRegTpcTensor0Base + ti * sizeof(BlockTpcTensor));
                        const auto* tw = reinterpret_cast<const uint32_t*>(&tp.tensors[ti]);
                        p = write_qman_wreg32_at(p, tbase, tw[0], false);
                        p = write_qman_wreg_bulk_at(p, static_cast<uint16_t>(tbase + 4u), tw + 1, 9u, false);
                        p = write_qman_wreg32_at(p, static_cast<uint16_t>(tbase + 76u), tw[19], false);
                    }
                    p = write_qman_wreg32_at(p, kRegTpcSyncObjMessage, sba ? 0x80000001u : 0x80000000u, false);
                    p = write_qman_wreg32_at(p, kRegTpcSyncObjAddr,    sba ? sig_lbu : sink_lbu, false);
                    p = write_qman_wreg32_at(p, kRegTpcNonTensorBase,  kva_lo, false);
                    p = write_qman_wreg_bulk_hdr_at(p, static_cast<uint16_t>(kRegTpcNonTensorBase + 4u), 26u, false);
                    // 26 QW = 52 dwords = 208 B payload starting at BlockTpcNonTensorDesc::kernel_base_address_high (byte 4).
                    static_assert(offsetof(BlockTpcNonTensorDesc, kernel_base_address_high) == 4u);
                    static_assert(offsetof(BlockTpcNonTensorDesc, kernel_config) == 48u);
                    static_assert(offsetof(BlockTpcNonTensorDesc, srf) == 60u);
                    std::memset(p, 0, 208u);
                    store_u32(p, kva_hi);
                    store_u32(p + (offsetof(BlockTpcNonTensorDesc, kernel_config) - 4u), kcfg);
                    if (srfs_p != nullptr) {
                        std::memcpy(p + (offsetof(BlockTpcNonTensorDesc, srf) - 4u), srfs_p,
                                    static_cast<size_t>(n_srfs) * 4u);
                    }
                    return p + 208u;
                };
                uint32_t shared_off_auto   = UINT32_MAX;
                uint32_t shared_off_noauto = UINT32_MAX;
                if (cnt_auto >= 2u) {
                    shared_off_auto = static_cast<uint32_t>(shared_tpc_blob.size());
                    const size_t pad = (64u - (common_len & 63u)) & 63u;
                    uint8_t* p = write_common_at(alloc_tail(shared_tpc_blob, common_len + pad), true);
                    if (pad != 0u) std::memset(p, 0, pad);
                }
                if (cnt_noauto >= 2u) {
                    shared_off_noauto = static_cast<uint32_t>(shared_tpc_blob.size());
                    const size_t pad = (64u - (common_len & 63u)) & 63u;
                    uint8_t* p = write_common_at(alloc_tail(shared_tpc_blob, common_len + pad), false);
                    if (pad != 0u) std::memset(p, 0, pad);
                }

#ifndef BANZ_DEVICE_TIMELINE
                const bool fast_1box_shadow = single_box_fast && !dyn_tpc_trig && opts.enable_shadow_preload && !group_equal_waits &&
                                              (shared_off_auto != UINT32_MAX || shared_off_noauto != UINT32_MAX);
                const bool fast_mbox_shadow = !single_box_fast && !dyn_tpc_trig && opts.enable_shadow_preload && !group_equal_waits;
                if (fast_1box_shadow) {
                    const bool single_box_auto = do_signal && op_use_tpc_auto_signal;
                    const uint32_t sh_off = single_box_auto ? shared_off_auto : shared_off_noauto;
                    const bool omit_trailing_nop = opts.enable_tpc_shadow_preload_fix && single_box_auto;
                    const bool manual_sig = do_signal && !op_use_tpc_auto_signal;
                    const uint64_t sig_sob_addr = manual_sig ? sob_addr64(sig_sob) : 0ULL;
                    const uint32_t sig_sob_inc  = manual_sig ? make_g2_sob_inc(1u) : 0u;
                    const uint32_t max_waits    = wait_mask ? static_cast<uint32_t>(__builtin_popcount(wait_mask)) : 0u;

                    uint32_t rem_t = fast_box_mask;
                    while (rem_t != 0u) {
                        const uint32_t t = static_cast<uint32_t>(__builtin_ctz(rem_t));
                        rem_t &= (rem_t - 1u);
                        const bool first_op_on_core = (tpc_last_isa[t] == 0ULL);
                        const bool cold_ic = first_op_on_core ? opts.initial_cold_icache
                                                              : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                        push_fast_shared(t, sh_off, common_len);

                        auto& pb = tpc_priv_bytes[t];
                        const size_t seg_byte_beg = pb.size_;
                        fast_priv_beg[t]  = static_cast<uint32_t>(seg_byte_beg);
                        fast_priv_open[t] = true;
                        const bool do_ic_pref = opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL;
                        const size_t max_tail = box_coord_bytes + static_cast<size_t>(max_waits) * 24u + (do_ic_pref ? 24u : 8u) + 24u;
                        pb.reserve(seg_byte_beg + max_tail + 64u);
                        uint8_t* const p_beg = pb.ptr_ + seg_byte_beg;
                        uint8_t* p = write_tpc_box_coords_at(p_beg, fast_boxes[t]);

                        if (wait_mask != 0u) {
                            uint32_t rm = wait_mask;
                            const uint64_t mon_addr = mon_arm64(sync_cfg.mon_tpc[t]);
                            auto& waited_t = tpc_waited[t];
                            while (rm != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rm));
                                rm &= (rm - 1u);
                                if (wait_target_sob[sl] > waited_t[sl]) {
                                    const uint32_t arm = make_g2_mon_arm(sob_id_for_slot(sl), wait_target_sob[sl], false);
                                    p = write_qman_msg_long_at(p, mon_addr, arm, false, true, false);
                                    p = write_qman_fence_at(p, kG2ChainQmanFenceId, 1u, 1u, false, true, false);
                                    waited_t[sl] = wait_target_sob[sl];
                                    op_had_wait = true;
                                }
                            }
                        }
                        uint32_t tpc_cmd_val = compute_chain_tpc_cmd_val(
                            first_op_on_core, cold_ic, op.flags, opts.enable_smart_cache_inv);
                        if (tpc_cmd_val == 0u) {
                            if (tpc_pending_eb[t]) {
                                p = write_qman_nop_at(p, /*eb=*/true, /*mb=*/true, false);
                            }
                        } else {
                            if (do_ic_pref) {
                                p = write_qman_wreg32_at(p, kRegTpcIcacheBaseLo, kva_lo, false);
                                p = write_qman_wreg32_at(p, kRegTpcIcacheBaseHi, kva_hi, false);
                                tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                            }
                            p = write_qman_wreg32_ctrl_at(p, kRegTpcCmd, tpc_cmd_val, /*eb=*/tpc_pending_eb[t], /*mb=*/true, false);
                        }
                        p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                        size_t last_ctl = SIZE_MAX;
                        if (manual_sig) {
                            last_ctl = seg_byte_beg + static_cast<size_t>(p - p_beg) + 4u;
                            p = write_qman_msg_long_at(p, sig_sob_addr, sig_sob_inc, true, true, false);
                            tpc_pending_eb[t] = false;
                        } else if (omit_trailing_nop) {
                            tpc_pending_eb[t] = true;
                        } else {
                            last_ctl = seg_byte_beg + static_cast<size_t>(p - p_beg) + 4u;
                            p = write_qman_nop_at(p, true, true, false);
                            tpc_pending_eb[t] = false;
                        }
                        pb.size_ = seg_byte_beg + static_cast<size_t>(p - p_beg);
                        tpc_last_ctl[t] = last_ctl;
                        tpc_last_isa[t] = tp.kernel_text_hbm_va;
                    }
                } else if (fast_mbox_shadow) {
                    const bool manual_sig = do_signal && !opts.use_tpc_auto_signal;
                    const bool auto_sig   = do_signal && opts.use_tpc_auto_signal;
                    const bool omit_last_nop = opts.enable_tpc_shadow_preload_fix && opts.use_tpc_auto_signal;
                    const uint64_t sig_sob_addr = manual_sig ? sob_addr64(sig_sob) : 0ULL;
                    const uint32_t sig_sob_inc  = manual_sig ? make_g2_sob_inc(1u) : 0u;
                    const uint32_t max_waits    = wait_mask ? static_cast<uint32_t>(__builtin_popcount(wait_mask)) : 0u;

                    for (uint32_t t = 0u; t < n_tpc; ++t) {
                        const size_t n_boxes = tpc_box_count(t);
                        if (n_boxes == 0u) continue;
                        const TpcBox* const boxes = tpc_box_ptr(t);
                        const bool first_op_on_core = (tpc_last_isa[t] == 0ULL);
                        const bool cold_ic = first_op_on_core ? opts.initial_cold_icache
                                                              : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                        const bool single_box_auto = auto_sig && (n_boxes == 1u);
                        const uint32_t sh_off = single_box_auto ? shared_off_auto : shared_off_noauto;
                        auto& pb = tpc_priv_bytes[t];

                        if (sh_off != UINT32_MAX) {
                            push_fast_shared(t, sh_off, common_len);
                        } else {
                            ensure_fast_priv_open(t, common_len);
                            write_common_at(alloc_tail(pb, common_len), single_box_auto);
                        }

                        const bool do_ic_pref = opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL;
                        const size_t box0_max = box_coord_bytes + static_cast<size_t>(max_waits) * 24u + (do_ic_pref ? 24u : 8u) + 24u;
                        const size_t rest_max = (n_boxes > 1u) ? ((n_boxes - 1u) * (box_coord_bytes + 16u) + 24u) : 0u;

                        // Emit box 0 (flat pointer, single reserve).
                        ensure_fast_priv_open(t, box0_max);
                        const bool all_fit_one_seg =
                            (pb.size_ - fast_priv_beg[t]) + box0_max + rest_max <= 8160u;
                        pb.reserve(pb.size_ + box0_max + (all_fit_one_seg ? rest_max : 0u) + 64u);
                        size_t cur_off = pb.size_;
                        uint8_t* p = write_tpc_box_coords_at(pb.ptr_ + cur_off, boxes[0]);
                        if (wait_mask != 0u) {
                            uint32_t rm = wait_mask;
                            const uint64_t mon_addr = mon_arm64(sync_cfg.mon_tpc[t]);
                            auto& waited_t = tpc_waited[t];
                            while (rm != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rm));
                                rm &= (rm - 1u);
                                if (wait_target_sob[sl] > waited_t[sl]) {
                                    const uint32_t arm = make_g2_mon_arm(sob_id_for_slot(sl), wait_target_sob[sl], false);
                                    p = write_qman_msg_long_at(p, mon_addr, arm, false, true, false);
                                    p = write_qman_fence_at(p, kG2ChainQmanFenceId, 1u, 1u, false, true, false);
                                    waited_t[sl] = wait_target_sob[sl];
                                    op_had_wait = true;
                                }
                            }
                        }
                        uint32_t tpc_cmd_val = compute_chain_tpc_cmd_val(
                            first_op_on_core, cold_ic, op.flags, opts.enable_smart_cache_inv);
                        if (tpc_cmd_val == 0u) {
                            if (tpc_pending_eb[t]) {
                                p = write_qman_nop_at(p, /*eb=*/true, /*mb=*/true, false);
                            }
                        } else {
                            if (do_ic_pref) {
                                p = write_qman_wreg32_at(p, kRegTpcIcacheBaseLo, kva_lo, false);
                                p = write_qman_wreg32_at(p, kRegTpcIcacheBaseHi, kva_hi, false);
                                tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                            }
                            p = write_qman_wreg32_ctrl_at(p, kRegTpcCmd, tpc_cmd_val, /*eb=*/tpc_pending_eb[t], /*mb=*/true, false);
                        }
                        p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                        if (n_boxes == 1u && manual_sig) {
                            tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                            p = write_qman_msg_long_at(p, sig_sob_addr, sig_sob_inc, true, true, false);
                            tpc_pending_eb[t] = false;
                        } else if (opts.enable_tpc_shadow_preload_fix && single_box_auto) {
                            tpc_pending_eb[t] = true;
                            tpc_last_ctl[t]   = SIZE_MAX;
                        } else {
                            tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                            p = write_qman_nop_at(p, true, true, false);
                            tpc_pending_eb[t] = false;
                        }
                        pb.size_ = static_cast<size_t>(p - pb.ptr_);

                        if (n_boxes > 1u) {
                            if (all_fit_one_seg) {
                                for (size_t bi = 1u; bi + 1u < n_boxes; ++bi) {
                                    p = write_tpc_box_coords_at(p, boxes[bi]);
                                    p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                                    tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                                    p = write_qman_nop_at(p, true, true, false);
                                }
                                // Final box (n_boxes - 1)
                                if (auto_sig) {
                                    p = write_qman_wreg32_at(p, kRegTpcSyncObjMessage, 0x80000001u, false);
                                    p = write_qman_wreg32_at(p, kRegTpcSyncObjAddr, sig_lbu, false);
                                }
                                p = write_tpc_box_coords_at(p, boxes[n_boxes - 1u]);
                                p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                                if (manual_sig) {
                                    tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                                    p = write_qman_msg_long_at(p, sig_sob_addr, sig_sob_inc, true, true, false);
                                    tpc_pending_eb[t] = false;
                                } else if (omit_last_nop) {
                                    tpc_pending_eb[t] = true;
                                    tpc_last_ctl[t]   = SIZE_MAX;
                                } else {
                                    tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                                    p = write_qman_nop_at(p, true, true, false);
                                    tpc_pending_eb[t] = false;
                                }
                                pb.size_ = static_cast<size_t>(p - pb.ptr_);
                            } else {
                                // Large multi-box op (>8160B): split cleanly at exact box packet boundaries.
                                for (size_t bi = 1u; bi < n_boxes; ++bi) {
                                    const bool is_last_box = (bi + 1u == n_boxes);
                                    const size_t need_b =
                                        ((is_last_box && auto_sig) ? 16u : 0u) + box_coord_bytes +
                                        ((is_last_box && manual_sig) ? 24u
                                                                     : ((is_last_box && omit_last_nop) ? 8u : 16u));
                                    ensure_fast_priv_open(t, need_b);
                                    uint8_t* bp = alloc_tail(pb, need_b);
                                    if (is_last_box && auto_sig) {
                                        bp = write_qman_wreg32_at(bp, kRegTpcSyncObjMessage, 0x80000001u, false);
                                        bp = write_qman_wreg32_at(bp, kRegTpcSyncObjAddr, sig_lbu, false);
                                    }
                                    bp = write_tpc_box_coords_at(bp, boxes[bi]);
                                    bp = write_qman_wreg32_at(bp, kRegTpcExecute, 1u, false);
                                    if (is_last_box && manual_sig) {
                                        tpc_last_ctl[t] = static_cast<size_t>(bp - pb.ptr_) + 4u;
                                        write_qman_msg_long_at(bp, sig_sob_addr, sig_sob_inc, true, true, false);
                                        tpc_pending_eb[t] = false;
                                    } else if (is_last_box && omit_last_nop) {
                                        tpc_pending_eb[t] = true;
                                        tpc_last_ctl[t]   = SIZE_MAX;
                                    } else {
                                        tpc_last_ctl[t] = static_cast<size_t>(bp - pb.ptr_) + 4u;
                                        write_qman_nop_at(bp, true, true, false);
                                        tpc_pending_eb[t] = false;
                                    }
                                }
                            }
                        }
                        tpc_last_isa[t] = tp.kernel_text_hbm_va;
                    }
                } else
#endif
                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    const size_t n_boxes = tpc_box_count(t);
                    if (n_boxes == 0u) continue;
                    const TpcBox* const boxes = tpc_box_ptr(t);
                    const bool first_op_on_core = (tpc_last_isa[t] == 0ULL);
                    const bool cold_ic = first_op_on_core ? opts.initial_cold_icache
                                                          : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                    const bool single_box_auto = do_signal && op_use_tpc_auto_signal && (n_boxes == 1u);
                    const uint32_t sh_off = single_box_auto ? shared_off_auto : shared_off_noauto;
                    auto& pb = tpc_priv_bytes[t];

                    auto emit_common_fast = [&]() {
                        if (sh_off != UINT32_MAX) {
                            push_fast_shared(t, sh_off, common_len);
                        } else {
                            ensure_fast_priv_open(t, common_len);
                            write_common_at(alloc_tail(pb, common_len), single_box_auto);
                        }
                    };
                    auto emit_wait_fast = [&]() {
                        if (wait_mask == 0u) return;
                        uint32_t rm = wait_mask;
                        const uint64_t mon_addr = mon_arm64(sync_cfg.mon_tpc[t]);
                        auto& waited_t = tpc_waited[t];
                        while (rm != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rm));
                            rm &= (rm - 1u);
                            if (wait_target_sob[sl] > waited_t[sl]) {
                                const auto arm = group_equal_waits
                                    ? consume_wait_group(sl, wait_mask, wait_target_sob, waited_t, sob_id_for_slot, merged_waits)
                                    : make_g2_mon_arm(sob_id_for_slot(sl), wait_target_sob[sl], false);
                                ++emitted_waits;
                                ensure_fast_priv_open(t, 24u);
                                uint8_t* p = alloc_tail(pb, 24u);
                                p = write_qman_msg_long_at(p, mon_addr, arm, false, true, false);
                                write_qman_fence_at(p, kG2ChainQmanFenceId, 1u, 1u, false, true, false);
                                waited_t[sl] = wait_target_sob[sl];
                                op_had_wait = true;
                            }
                        }
                    };
                    auto emit_tpc_cmd_fast = [&](bool eb) {
                        uint32_t tpc_cmd_val = compute_chain_tpc_cmd_val(
                            first_op_on_core, cold_ic, op.flags, opts.enable_smart_cache_inv);
                        if (tpc_cmd_val == 0u) {
                            if (eb) {
                                ensure_fast_priv_open(t, 8u);
                                fast_append_nop(pb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            }
                            return;
                        }
                        if (opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL) {
                            ensure_fast_priv_open(t, 24u);
                            uint8_t* p = alloc_tail(pb, 24u);
                            p = write_qman_wreg32_at(p, kRegTpcIcacheBaseLo, kva_lo, false);
                            p = write_qman_wreg32_at(p, kRegTpcIcacheBaseHi, kva_hi, false);
                            tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                            write_qman_wreg32_ctrl_at(p, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true, false);
                        } else {
                            ensure_fast_priv_open(t, 8u);
                            fast_append_wreg32_ctrl(pb, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true);
                        }
                    };

                    if (opts.enable_shadow_preload) {
                        emit_common_fast();
                        ensure_fast_priv_open(t, box_coord_bytes);
                        emit_tpc_box_coords(pb, boxes[0]);
                        emit_wait_fast();
                        emit_tpc_cmd_fast(/*eb=*/tpc_pending_eb[t]);
                        tpc_pending_eb[t] = false;
                    } else {
                        emit_wait_fast();
                        emit_common_fast();
                        ensure_fast_priv_open(t, box_coord_bytes);
                        emit_tpc_box_coords(pb, boxes[0]);
                        emit_tpc_cmd_fast(/*eb=*/true);
                        tpc_pending_eb[t] = false;
                    }

                    // Box 0 execute
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        ensure_fast_priv_open(t, 32u);
                        queue_probe.emit(pb, oi, 0, t);
                    }
#endif
                    if (dyn_tpc_trig) {
                        push_fast_dyn_hbm(t, op.dyn_tpc_qman_off, op.dyn_tpc_qman_size);
                        if (do_signal) {
                            ensure_fast_priv_open(t, 16u);
                            tpc_last_ctl[t] = pb.size() + 4u;
                            fast_append_msg_long(pb, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                 /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                        } else {
                            ensure_fast_priv_open(t, 8u);
                            tpc_last_ctl[t] = pb.size() + 4u;
                            fast_append_nop(pb, /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                        }
                        tpc_pending_eb[t] = false;
                    } else {
                        if (n_boxes == 1u && do_signal && !op_use_tpc_auto_signal) {
                            ensure_fast_priv_open(t, 24u);
                            uint8_t* p = alloc_tail(pb, 24u);
                            p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                            tpc_last_ctl[t] = pb.size() - 16u + 4u;
                            write_qman_msg_long_at(p, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                   /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (opts.enable_tpc_shadow_preload_fix && opts.enable_shadow_preload && single_box_auto) {
                            ensure_fast_priv_open(t, 8u);
                            fast_append_wreg32(pb, kRegTpcExecute, 1u, false);
                            tpc_pending_eb[t] = true;
                            tpc_last_ctl[t]   = SIZE_MAX;
                        } else {
                            ensure_fast_priv_open(t, 16u);
                            uint8_t* p = alloc_tail(pb, 16u);
                            p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                            tpc_last_ctl[t] = pb.size() - 8u + 4u;
                            write_qman_nop_at(p, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                    }

                    // Additional boxes 1..K-1 (if any)
                    for (size_t bi = 1u; bi < n_boxes; ++bi) {
                        const bool is_last_box = (bi + 1u == n_boxes);
                        const size_t need_b =
                            ((is_last_box && do_signal && opts.use_tpc_auto_signal) ? 16u : 0u) +
                            box_coord_bytes +
                            ((is_last_box && do_signal && !opts.use_tpc_auto_signal)
                                 ? 24u
                                 : ((is_last_box && opts.enable_tpc_shadow_preload_fix &&
                                     opts.enable_shadow_preload && opts.use_tpc_auto_signal)
                                        ? 8u
                                        : 16u));
                        ensure_fast_priv_open(t, need_b);
                        uint8_t* p = alloc_tail(pb, need_b);
                        if (is_last_box && do_signal && opts.use_tpc_auto_signal) {
                            p = write_qman_wreg32_at(p, kRegTpcSyncObjMessage, 0x80000001u, false);
                            p = write_qman_wreg32_at(p, kRegTpcSyncObjAddr, sig_lbu, false);
                        }
                        p = write_tpc_box_coords_at(p, boxes[bi]);
                        p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                        if (is_last_box && do_signal && !opts.use_tpc_auto_signal) {
                            tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                            write_qman_msg_long_at(p, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                   /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (is_last_box && opts.enable_tpc_shadow_preload_fix &&
                                   opts.enable_shadow_preload && opts.use_tpc_auto_signal) {
                            tpc_pending_eb[t] = true;
                            tpc_last_ctl[t]   = SIZE_MAX;
                        } else {
                            tpc_last_ctl[t] = static_cast<size_t>(p - pb.ptr_) + 4u;
                            write_qman_nop_at(p, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        ensure_fast_priv_open(t, 32u);
                        tpc_last_ctl[t] = pb.size() + 4u;
                        queue_probe.emit(pb, oi, 1, t);
                        traced_lane = true;
                    }
#endif
                    tpc_last_isa[t] = tp.kernel_text_hbm_va;
                }
            } else {
                // Plain per-engine TPC emission: pre-encode common tensor + NonTensor packets ONCE on stack,
                // then copy directly into each active TPC stream (bit-identical to legacy per-engine layout).
                const size_t n_tensors    = tp.tensors.size();
                const size_t tensor_bytes = n_tensors * 96u;
                uint8_t tensor_buf[16u * 96u];
                {
                    uint8_t* p = tensor_buf;
                    for (size_t ti = 0u; ti < n_tensors; ++ti) {
                        const uint16_t tbase = static_cast<uint16_t>(kRegTpcTensor0Base + ti * sizeof(BlockTpcTensor));
                        const auto* tw = reinterpret_cast<const uint32_t*>(&tp.tensors[ti]);
                        p = write_qman_wreg32_at(p, tbase, tw[0], false);
                        p = write_qman_wreg_bulk_at(p, static_cast<uint16_t>(tbase + 4u), tw + 1, 9u, false);
                        p = write_qman_wreg32_at(p, static_cast<uint16_t>(tbase + 76u), tw[19], false);
                    }
                }
                uint8_t nt_buf[224u];
                if (!fold_box) {
                    uint8_t* p = write_qman_wreg32_at(nt_buf, kRegTpcNonTensorBase, nt_words[0], false);
                    write_qman_wreg_bulk_at(p, static_cast<uint16_t>(kRegTpcNonTensorBase + 4u), nt_words + 1, 26u, false);
                }

                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    const size_t n_boxes = tpc_box_count(t);
                    if (n_boxes == 0u) continue;
                    const TpcBox* const boxes = tpc_box_ptr(t);
                    auto& s = tpc_streams[t];
                    auto& b = tpc_bounds[t];
                    const bool first_op_on_core = (tpc_last_isa[t] == 0ULL);
                    const bool cold_ic = first_op_on_core ? opts.initial_cold_icache
                                                          : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                    const bool single_box_auto = do_signal && op_use_tpc_auto_signal && (n_boxes == 1u);

                    auto emit_desc_and_box0 = [&]() {
                        const size_t base_off = s.size();
                        const size_t tail_bytes = fold_box ? (16u + 224u) : (16u + 224u + box_coord_bytes);
                        uint8_t* p = alloc_tail(s, tensor_bytes + tail_bytes);
                        std::memcpy(p, tensor_buf, tensor_bytes);
                        p += tensor_bytes;
                        for (size_t ti = 1u; ti <= n_tensors; ++ti) {
                            b.push_back(base_off + ti * 96u);
                        }
                        p = write_qman_wreg32_at(p, kRegTpcSyncObjMessage, single_box_auto ? 0x80000001u : 0x80000000u, false);
                        p = write_qman_wreg32_at(p, kRegTpcSyncObjAddr,    single_box_auto ? sob_lbu32(sig_sob) : sync_cfg.tpc_sink_sob_lbw, false);
                        if (fold_box) {
                            static_assert(offsetof(BlockTpcNonTensorDesc, tid_base_dim_0) == 8);
                            static_assert(offsetof(BlockTpcNonTensorDesc, tid_size_dim_4) == 44);
                            uint32_t words[53];
                            std::memcpy(words, &nt, sizeof(words));
                            std::memcpy(words + 2, boxes[0].coords, 10u * sizeof(uint32_t));
                            p = write_qman_wreg32_at(p, kRegTpcNonTensorBase, words[0], false);
                            write_qman_wreg_bulk_at(p, static_cast<uint16_t>(kRegTpcNonTensorBase + 4u), words + 1, 26u, false);
                            ++folded_boxes;
                        } else {
                            std::memcpy(p, nt_buf, sizeof(nt_buf));
                            p += sizeof(nt_buf);
                            write_tpc_box_coords_at(p, boxes[0]);
                        }
                        b.push_back(s.size());
                    };
                    auto emit_tpc_cmd = [&](bool eb) {
                        uint32_t tpc_cmd_val = compute_chain_tpc_cmd_val(
                            first_op_on_core, cold_ic, op.flags, opts.enable_smart_cache_inv);
                        if (tpc_cmd_val == 0u) {
                            if (eb) {
                                fast_append_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                                mark_bound(s, b);
                            }
                            return;
                        }
                        if (opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL) {
                            uint8_t* p = alloc_tail(s, 24u);
                            p = write_qman_wreg32_at(p, kRegTpcIcacheBaseLo,
                                                     static_cast<uint32_t>(tp.kernel_text_hbm_va & 0xFFFFFFFFULL), false);
                            p = write_qman_wreg32_at(p, kRegTpcIcacheBaseHi,
                                                     static_cast<uint32_t>(tp.kernel_text_hbm_va >> 32), false);
                            tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                            write_qman_wreg32_ctrl_at(p, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true, false);
                        } else {
                            fast_append_wreg32_ctrl(s, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true);
                        }
                        mark_bound(s, b);
                    };

                    if (opts.enable_shadow_preload) {
                        emit_desc_and_box0();
                        if (emit_wait_mask(s, b, sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                            op_had_wait = true;
                        }
                        emit_tpc_cmd(/*eb=*/tpc_pending_eb[t]);
                        tpc_pending_eb[t] = false;
                    } else {
                        if (emit_wait_mask(s, b, sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                            op_had_wait = true;
                        }
                        emit_desc_and_box0();
                        emit_tpc_cmd(/*eb=*/true);
                        tpc_pending_eb[t] = false;
                    }

                    // Box 0 execute
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        queue_probe.emit(s, oi, 0, t);
                        mark_bound(s, b);
                    }
#endif
                    if (n_boxes == 1u && do_signal && !opts.use_tpc_auto_signal) {
                        uint8_t* p = alloc_tail(s, 24u);
                        p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                        tpc_last_ctl[t] = s.size() - 16u + 4u;
                        write_qman_msg_long_at(p, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                               /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        tpc_pending_eb[t] = false;
                    } else if (opts.enable_tpc_shadow_preload_fix && opts.enable_shadow_preload && single_box_auto) {
                        fast_append_wreg32(s, kRegTpcExecute, 1u, false);
                        tpc_pending_eb[t] = true;
                        tpc_last_ctl[t]   = SIZE_MAX;
                    } else {
                        uint8_t* p = alloc_tail(s, 16u);
                        p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                        tpc_last_ctl[t] = s.size() - 8u + 4u;
                        write_qman_nop_at(p, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        tpc_pending_eb[t] = false;
                    }
                    mark_bound(s, b);

                    // Additional boxes 1..K-1 (if any)
                    for (size_t bi = 1u; bi < n_boxes; ++bi) {
                        const bool is_last_box = (bi + 1u == n_boxes);
                        if (is_last_box && do_signal && opts.use_tpc_auto_signal) {
                            uint8_t* p = alloc_tail(s, 16u);
                            p = write_qman_wreg32_at(p, kRegTpcSyncObjMessage, 0x80000001u, false);
                            write_qman_wreg32_at(p, kRegTpcSyncObjAddr, sob_lbu32(sig_sob), false);
                        }
                        emit_tpc_box_coords(s, boxes[bi]);
                        if (is_last_box && do_signal && !opts.use_tpc_auto_signal) {
                            uint8_t* p = alloc_tail(s, 24u);
                            p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                            tpc_last_ctl[t] = s.size() - 16u + 4u;
                            write_qman_msg_long_at(p, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                   /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (is_last_box && opts.enable_tpc_shadow_preload_fix &&
                                   opts.enable_shadow_preload && opts.use_tpc_auto_signal) {
                            fast_append_wreg32(s, kRegTpcExecute, 1u, false);
                            tpc_pending_eb[t] = true;
                            tpc_last_ctl[t]   = SIZE_MAX;
                        } else {
                            uint8_t* p = alloc_tail(s, 16u);
                            p = write_qman_wreg32_at(p, kRegTpcExecute, 1u, false);
                            tpc_last_ctl[t] = s.size() - 8u + 4u;
                            write_qman_nop_at(p, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                        mark_bound(s, b);
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        tpc_last_ctl[t] = s.size() + 4u;
                        queue_probe.emit(s, oi, 1, t);
                        mark_bound(s, b);
                        traced_lane = true;
                    }
#endif
                    tpc_last_isa[t] = tp.kernel_text_hbm_va;
                }
            }
            if (op_had_wait) ++total_barriers;
            if (!unretired_op9s.empty()) {
                size_t write_idx = 0u;
                for (size_t ui = 0u; ui < unretired_op9s.size(); ++ui) {
                    auto& uw = unretired_op9s[ui];
                    bool all_tpc_retired = (uw.mme_slot < kTotalSobSlots);
                    uint32_t unretired_sigs = 0u;
                    for (uint32_t t = 0u; t < n_tpc; ++t) {
                        const bool eng_retired = (uw.mme_slot < kTotalSobSlots) &&
                                                 (tpc_waited[t][uw.mme_slot] >= uw.mme_target);
                        if (!eng_retired) {
                            all_tpc_retired = false;
                            if (do_signal && uw.tpc_slot == sig_slot && tpc_box_count(t) > 0u) {
                                ++unretired_sigs;
                            }
                        }
                    }
                    if (all_tpc_retired) {
                        continue;
                    }
                    uw.max_sob_before += unretired_sigs;
                    const uint32_t overrun = uw.max_sob_before - static_cast<uint32_t>(uw.tpc_target);
                    if (overrun >= kBanzArcMaxSobHalfRingStep) {
                        if (err_msg) {
                            *err_msg = "prepare_chain TPC op " + std::to_string(oi) +
                                       " overruns unretired kWaveMmeOp9 TPC SOB slot " + std::to_string(uw.tpc_slot) +
                                       " target " + std::to_string(uw.tpc_target) +
                                       " by " + std::to_string(overrun) +
                                       " (>= 0x4000, violates 15-bit half-ring wrap check)";
                        }
                        return false;
                    }
                    if (write_idx != ui) {
                        unretired_op9s[write_idx] = uw;
                    }
                    ++write_idx;
                }
                unretired_op9s.resize(write_idx);
            }
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + active_tpcs);
                nonzero_sob_mask |= (1u << sig_slot);
                any_prior_sob_flag = true;
            }
        } else if (op.kind == ChainOpKind::kNormal) {
            // Normal MME op
            if (!op.mme_tmpl) {
                if (err_msg) *err_msg = "Null mme_tmpl in prepare_chain at op " + std::to_string(oi);
                return false;
            }
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= ChainSyncConfig::kNumMmeSobs) {
                if (err_msg) {
                    *err_msg = "Explicit MME signal_sob_slot=" + std::to_string(op.signal_sob_slot) +
                               " out of [0.." + std::to_string(ChainSyncConfig::kNumMmeSobs - 1u) +
                               "] at op " + std::to_string(oi);
                }
                return false;
            }
            if (!explicit_same_grp) {
                tpc_group_cursor = 0u;
            }
            const std::array<uint16_t, kTotalSobSlots>& mme_wait_sob =
                explicit_same_grp ? group_entry_sob : sob_counts;
            const uint32_t wait_nonzero_mask =
                explicit_same_grp ? group_entry_nonzero_mask : nonzero_sob_mask;
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask =
                (explicit_sobs
                     ? op.wait_sob_mask
                     : ((want_wait_tpc ? kAllTpcSobMask : 0u) | (want_wait_mme ? kAllMmeSobMask : 0u))) &
                wait_nonzero_mask;
            const MmeDescriptorTemplate& tmpl = *op.mme_tmpl;
            auto& per_eng = scratch.per_eng;
            const bool fast_2eng_1act =
                (n_mme == 2u && tmpl.descs.size() == 2u &&
                 tmpl.descs[0].engine_id == 0u && tmpl.descs[1].engine_id == 1u);
            const MmeEngineDesc* fast_ed[2] = {nullptr, nullptr};
            MmeEngineDesc fallback_desc; // initialized only in empty-descs fallback below
            if (fast_2eng_1act) {
                fast_ed[0] = &tmpl.descs[0];
                fast_ed[1] = &tmpl.descs[1];
            } else {
                for (uint32_t e = 0u; e < n_mme; ++e) per_eng[e].clear();
                if (!tmpl.descs.empty()) {
                    for (const auto& ed : tmpl.descs) {
                        if (ed.engine_id >= n_mme) {
                            if (err_msg) *err_msg = "Unsupported MME engine_id=" + std::to_string(ed.engine_id);
                            return false;
                        }
                        per_eng[ed.engine_id].push_back(&ed);
                    }
                    for (uint32_t e = 0u; e < n_mme; ++e) {
                        auto& pe = per_eng[e];
                        if (pe.size() > 1u) {
                            bool sorted = true;
                            for (size_t k = 1u; k < pe.size(); ++k) {
                                if (pe[k]->activation < pe[k - 1u]->activation) {
                                    sorted = false;
                                    break;
                                }
                            }
                            if (!sorted) {
                                std::sort(pe.begin(), pe.end(),
                                          [](const MmeEngineDesc* a, const MmeEngineDesc* b) {
                                              return a->activation < b->activation;
                                          });
                            }
                        }
                    }
                } else {
                    fallback_desc = MmeEngineDesc{};
                    fallback_desc.dwords = tmpl.dwords;
                    for (uint32_t e = 0u; e < n_mme; ++e) per_eng[e].push_back(&fallback_desc);
                }
            }
            auto mme_eng_count = [&](uint32_t e) noexcept -> size_t {
                return fast_2eng_1act ? 1u : per_eng[e].size();
            };
            auto mme_eng_desc = [&](uint32_t e, size_t ai) noexcept -> const MmeEngineDesc* {
                return fast_2eng_1act ? fast_ed[e] : per_eng[e][ai];
            };
            uint32_t active_mmes = 0u;
            bool any_eng_will_wait = false;
            const bool need_mme_wait_check = (!op.signal_after && opts.in_chain_sob_reset && wait_mask != 0u);
            if (fast_2eng_1act) {
                active_mmes = 2u;
                if (need_mme_wait_check) {
                    any_eng_will_wait =
                        has_pending_wait_mask(mme_waited[0], mme_wait_sob, wait_mask) ||
                        has_pending_wait_mask(mme_waited[1], mme_wait_sob, wait_mask);
                }
            } else {
                for (uint32_t e = 0u; e < n_mme; ++e) {
                    if (!per_eng[e].empty()) {
                        ++active_mmes;
                        if (need_mme_wait_check && !any_eng_will_wait &&
                            has_pending_wait_mask(mme_waited[e], mme_wait_sob, wait_mask)) {
                            any_eng_will_wait = true;
                        }
                    }
                }
            }
            const bool any_prior_sob = any_prior_sob_flag;
            const bool do_signal = (op.signal_after ||
                                    (opts.in_chain_sob_reset && any_eng_will_wait) ||
                                    (opts.in_chain_sob_reset && oi == last_mme_idx && any_prior_sob)) &&
                                   (active_mmes > 0u);
            uint32_t sig_slot = cur_mme_slot;
            if (explicit_sobs) {
                sig_slot = ChainSyncConfig::kNumTpcSobs + static_cast<uint32_t>(op.signal_sob_slot);
                if (do_signal && static_cast<uint32_t>(sob_counts[sig_slot]) + active_mmes > kG2MaxSobValue) {
                    if (err_msg) {
                        *err_msg = "prepare_chain explicit MME SOB slot " + std::to_string(op.signal_sob_slot) +
                                   " overflowed 15-bit hardware counter at op " + std::to_string(oi);
                    }
                    return false;
                }
            } else if (do_signal && static_cast<uint32_t>(sob_counts[cur_mme_slot]) + active_mmes > kG2MaxSobValue) {
                if (cur_mme_slot + 1u >= kTotalSobSlots) {
                    if (err_msg) *err_msg = "prepare_chain exceeded 8-SOB MME hardware barrier capacity";
                    return false;
                }
                ++cur_mme_slot;
                sig_slot = cur_mme_slot;
            }
            const uint16_t sig_sob = sob_id_for_slot(sig_slot);

            bool op_had_wait = false;
            const uint32_t sig_sob_lbu = do_signal ? sob_lbu32(sig_sob) : 0u;
            const uint32_t sig_sob_inc = do_signal ? make_g2_sob_inc(1u) : 0u;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                const size_t n_acts = mme_eng_count(e);
                if (n_acts == 0u) continue;
                auto& seg = qman_seg(e);
                auto& s   = mme_priv_bytes[e];
                auto& b   = mme_priv_bounds[e];
                for (size_t ai = 0u; ai < n_acts; ++ai) {
                    const MmeEngineDesc* const ed = mme_eng_desc(e, ai);
                    const bool is_last_act = (ai + 1u == n_acts);
                    const bool use_mme_auto_sig = opts.enable_mme_hw_autosignal && is_last_act && do_signal;
                    const auto patch_autosig_dwords = [&](uint32_t* dw) noexcept {
                        if (use_mme_auto_sig) {
                            if ((dw[80] & 0x3Fu) == 0u) {
                                dw[80] = 0x0001BF7Fu;
                            } else {
                                dw[80] = (dw[80] & ~(0x4000u | 0x20000u)) | 0x40u;
                            }
                            dw[81] = sig_sob_lbu;
                            dw[82] = sig_sob_inc;
                        } else {
                            dw[80] &= ~(0x40u | 0x4000u | 0x20000u);
                        }
                    };
                    auto emit_regs = [&]() -> bool {
                        if (!opts.omit_mme_qman_delay) {
                            const uint32_t qd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
                            std::memcpy(alloc_tail(s, sizeof(qd)), qd, sizeof(qd));
                        }
                        if (!opts.enable_qman_delta_compaction && opts.enable_qman_compaction) {
                            // Zero-double-copy direct patch into 1 single WREG_BULK(0xB008, 91 QW = 736 B).
                            uint8_t* p = alloc_tail(s, 736u);
                            p = write_qman_wreg_bulk_hdr_at(p, kRegMmeBaseAddrCout1Lo, 91u, false);
                            uint32_t* dst_dw = reinterpret_cast<uint32_t*>(p);
                            if (!patch_mme_desc_to_ptr(tmpl, ed->dwords,
                                                       op.mme_addr_a, op.mme_addr_b, op.mme_addr_c,
                                                       use_mme_auto_sig ? sig_sob_lbu : 0u, dst_dw,
                                                       op.mme_addr_cout1,
                                                       ed->delta_a, ed->delta_b, ed->delta_c, ed->delta_cout1)) {
                                if (err_msg) *err_msg = "MME dual-output storeEn1=1 without mme_addr_cout1 in prepare_chain";
                                return false;
                            }
                            patch_autosig_dwords(dst_dw);
                        } else {
                            std::array<uint32_t, kGaudi2MmeDescDwords> patched;
                            if (!patch_mme_desc_from_tmpl(tmpl, ed->dwords,
                                                          op.mme_addr_a, op.mme_addr_b, op.mme_addr_c,
                                                          use_mme_auto_sig ? sig_sob_lbu : 0u, patched,
                                                          op.mme_addr_cout1,
                                                          ed->delta_a, ed->delta_b, ed->delta_c, ed->delta_cout1)) {
                                if (err_msg) *err_msg = "MME dual-output storeEn1=1 without mme_addr_cout1 in prepare_chain";
                                return false;
                            }
                            patch_autosig_dwords(patched.data());
                            if (opts.enable_qman_delta_compaction) {
                                // Per-MME delta-register elision (always full 91 QW on chain entry or post-op9).
                                emit_delta_reg_range(s, kRegMmeBaseAddrCout1Lo, patched.data(), kGaudi2MmeDescDwords,
                                                     mme_shadow_vals[e].data(), mme_shadow_valid[e].data(),
                                                     kRegMmeBaseAddrCout1Lo);
                            } else {
                                uint8_t* p = alloc_tail(s, 752u);
                                p = write_qman_wreg_bulk_at(p, kRegMmeBaseAddrCout1Lo,        patched.data() + 0, 1u, false);
                                p = write_qman_wreg_bulk_at(p, kRegMmeBaseAddrCout1Lo + 0x8,  patched.data() + 2, 3u, false);
                                write_qman_wreg_bulk_at(p, kRegMmeBaseAddrCout1Lo + 0x20, patched.data() + 8, 87u, false);
                            }
                        }
                        mark_bound(s, b);
                        return true;
                    };

                    if (ai == 0u) {
                        if (opts.enable_shadow_preload) {
                            if (!emit_regs()) return false;
                            if (emit_wait_mask(s, b, sync_cfg.mon_mme[e], mme_waited[e], mme_wait_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                        } else {
                            if (emit_wait_mask(s, b, sync_cfg.mon_mme[e], mme_waited[e], mme_wait_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                            if (!emit_regs()) return false;
                        }
                    } else {
                        if (!emit_regs()) return false;
                    }
                    const auto ranges_overlap = [](const ChainOpSpec::MmeVaRange& x,
                                                   const ChainOpSpec::MmeVaRange& y) noexcept {
                        return x.lo < y.hi && y.lo < x.hi;
                    };
                    const auto mme_b2b_disjoint = [&](const ChainOpSpec* prev,
                                                      const ChainOpSpec& cur) noexcept {
                        if (!opts.enable_mme_b2b_no_eb || prev == nullptr ||
                            !prev->mme_b2b_footprint_valid || !cur.mme_b2b_footprint_valid ||
                            prev->mme_b2b_write_count == 0u || cur.mme_b2b_write_count == 0u ||
                            prev->mme_b2b_write_count > prev->mme_b2b_writes.size() ||
                            cur.mme_b2b_read_count > cur.mme_b2b_reads.size() ||
                            cur.mme_b2b_write_count > cur.mme_b2b_writes.size()) {
                            return false;
                        }
                        if (prev->mme_b2b_read_count > prev->mme_b2b_reads.size()) return false;
                        for (uint8_t pi = 0u; pi < prev->mme_b2b_write_count; ++pi) {
                            const auto& pw = prev->mme_b2b_writes[pi];
                            for (uint8_t ci = 0u; ci < cur.mme_b2b_read_count; ++ci) {
                                if (ranges_overlap(pw, cur.mme_b2b_reads[ci])) return false;
                            }
                            for (uint8_t ci = 0u; ci < cur.mme_b2b_write_count; ++ci) {
                                if (ranges_overlap(pw, cur.mme_b2b_writes[ci])) return false;
                            }
                        }
                        // WAR: the in-flight op may still stream its inputs while the next op writes.
                        for (uint8_t pi = 0u; pi < prev->mme_b2b_read_count; ++pi) {
                            const auto& pr = prev->mme_b2b_reads[pi];
                            for (uint8_t ci = 0u; ci < cur.mme_b2b_write_count; ++ci) {
                                if (ranges_overlap(pr, cur.mme_b2b_writes[ci])) return false;
                            }
                        }
                        return true;
                    };
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && !ai && queue_probe.base) {
                        queue_probe.emit(s,oi,0,e);
                        mark_bound(s,b);
                    }
#endif
                    if (mme_pending_eb[e]) {
                        // Drain prior auto-signaled MME op right at commit (after 91-QW shadow preload + MON_ARM).
                        // The EB may be dropped only if `op` is disjoint from EVERY op committed on this
                        // engine since the last EB (an earlier elision means those ops may still run).
                        auto& infl = mme_inflight[e];
                        bool omit_eb = (ai == 0u) && !infl.empty() && infl.size() <= kMaxMmeB2bInflight;
                        for (size_t pi = 0u; omit_eb && pi < infl.size(); ++pi) {
                            omit_eb = mme_b2b_disjoint(infl[pi], op);
                        }
                        emit_wreg32_ctrl(s, kRegMmeCtrlLoCmd, kMmeCommitAllMask,
                                         /*eb=*/!omit_eb, /*mb=*/true);
                        if (omit_eb) ++mme_eb_elided_cnt; else ++mme_eb_emitted_cnt;
                        if (!omit_eb) infl.clear();
                        mme_pending_eb[e] = false;
                    } else {
                        fast_append_wreg32(s, kRegMmeCtrlLoCmd, kMmeCommitAllMask, false);
                        mme_inflight[e].clear();
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && is_last_act && queue_probe.base) {
                        queue_probe.emit(s,oi,1,e);
                        mark_bound(s,b);
                        traced_lane = true;
                    }
#endif
                    const auto track_inflight = [&]() {
                        auto& infl = mme_inflight[e];
                        if (infl.empty() || infl.back() != &op) infl.push_back(&op);
                    };
                    if (use_mme_auto_sig) {
                        if (opts.enable_shadow_preload) {
                            // MME HW auto-signals `sig_sob`; omit blocking MSG_LONG(EB=1) / NOP(EB=1)
                            // so MME QMAN immediately shadow-preloads the next 91-QW descriptor!
                            mme_pending_eb[e] = true;
                            mme_pending_b2b_op[e] = &op;
                            track_inflight();
                            seg.last_ctl_off  = SIZE_MAX;
                        } else {
                            seg.last_ctl_off = s.size() + 4u;
                            fast_append_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            mme_pending_eb[e] = false;
                            mme_pending_b2b_op[e] = nullptr;
                            mme_inflight[e].clear();
                        }
                    } else if (is_last_act && do_signal) {
                        seg.last_ctl_off = s.size() + 4u;
                        fast_append_msg_long(s, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                             /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        ++mme_eb_emitted_cnt;
                        mme_pending_eb[e] = false;
                        mme_pending_b2b_op[e] = nullptr;
                        mme_inflight[e].clear();
                    } else if (opts.enable_mme_b2b_no_eb && opts.enable_shadow_preload &&
                               op.mme_b2b_footprint_valid) {
                        // Non-signaling op end: defer EB to the next commit on this engine (same
                        // contract as the auto-signal path); the next commit drops it only when the
                        // footprints are proven disjoint (RAW, WAW and WAR all checked).
                        mme_pending_eb[e] = true;
                        mme_pending_b2b_op[e] = &op;
                        track_inflight();
                        seg.last_ctl_off = SIZE_MAX;
                        ++mme_eb_deferred_cnt;
                    } else {
                        seg.last_ctl_off = s.size() + 4u;
                        fast_append_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        ++mme_eb_emitted_cnt;
                        mme_pending_eb[e] = false;
                        mme_pending_b2b_op[e] = nullptr;
                        mme_inflight[e].clear();
                    }
                    mark_bound(s, b);
                }
                sync_mme_priv_seg(e, seg);
            }
            if (op_had_wait) ++total_barriers;
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + active_mmes);
                nonzero_sob_mask |= (1u << sig_slot);
                any_prior_sob_flag = true;
                if (active_mmes == n_mme) {
                    bind_unreleased_op9s_to_mme_signal(sig_slot, sob_counts[sig_slot]);
                }
            }
        } else if (op.kind == ChainOpKind::kDynHbmQmanMme) {
            // Device-generated HBM MME QMAN stage (`EngCmdStaticDescV2` with `addr_index = 2`).
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= ChainSyncConfig::kNumMmeSobs) {
                if (err_msg) {
                    *err_msg = "Explicit kDynHbmQmanMme signal_sob_slot=" + std::to_string(op.signal_sob_slot) +
                               " out of [0.." + std::to_string(ChainSyncConfig::kNumMmeSobs - 1u) +
                               "] at op " + std::to_string(oi);
                }
                return false;
            }
            if (!explicit_same_grp) {
                tpc_group_cursor = 0u;
            }
            const std::array<uint16_t, kTotalSobSlots>& mme_wait_sob =
                explicit_same_grp ? group_entry_sob : sob_counts;
            const uint32_t wait_nonzero_mask =
                explicit_same_grp ? group_entry_nonzero_mask : nonzero_sob_mask;
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask =
                (explicit_sobs
                     ? op.wait_sob_mask
                     : ((want_wait_tpc ? kAllTpcSobMask : 0u) | (want_wait_mme ? kAllMmeSobMask : 0u))) &
                wait_nonzero_mask;

            uint32_t active_mmes = 0u;
            bool any_eng_will_wait = false;
            const bool need_mme_wait_check = (!op.signal_after && opts.in_chain_sob_reset && wait_mask != 0u);
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if ((op.mme_engine_mask & (1u << e)) == 0u) continue;
                ++active_mmes;
                if (need_mme_wait_check && !any_eng_will_wait &&
                    has_pending_wait_mask(mme_waited[e], mme_wait_sob, wait_mask)) {
                    any_eng_will_wait = true;
                }
            }
            const bool any_prior_sob = any_prior_sob_flag;
            const bool do_signal = (op.signal_after ||
                                    (opts.in_chain_sob_reset && any_eng_will_wait) ||
                                    (opts.in_chain_sob_reset && oi == last_mme_idx && any_prior_sob)) &&
                                   (active_mmes > 0u);
            uint32_t sig_slot = cur_mme_slot;
            if (explicit_sobs) {
                sig_slot = ChainSyncConfig::kNumTpcSobs + static_cast<uint32_t>(op.signal_sob_slot);
                if (do_signal && static_cast<uint32_t>(sob_counts[sig_slot]) + active_mmes > kG2MaxSobValue) {
                    if (err_msg) {
                        *err_msg = "prepare_chain explicit kDynHbmQmanMme MME SOB slot " +
                                   std::to_string(op.signal_sob_slot) + " overflowed at op " + std::to_string(oi);
                    }
                    return false;
                }
            } else if (do_signal && static_cast<uint32_t>(sob_counts[cur_mme_slot]) + active_mmes > kG2MaxSobValue) {
                if (cur_mme_slot + 1u >= kTotalSobSlots) {
                    if (err_msg) *err_msg = "prepare_chain exceeded 8-SOB MME hardware barrier capacity";
                    return false;
                }
                ++cur_mme_slot;
                sig_slot = cur_mme_slot;
            }
            const uint16_t sig_sob = sob_id_for_slot(sig_slot);

            bool op_had_wait = false;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if ((op.mme_engine_mask & (1u << e)) == 0u) continue;

                // 1. Pre-segment (`addr_index = 1` in MME Static ECB): drain pending EB & emit MON_ARM+FENCE3.
                {
                    auto& pre = qman_seg(e);
                    auto& mb  = mme_priv_bytes[e];
                    auto& mbd = mme_priv_bounds[e];
                    if (mme_pending_eb[e]) {
                        pre.last_ctl_off = mb.size() + 4u;
                        fast_append_nop(mb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        ++mme_eb_emitted_cnt;
                        mark_bound(mb, mbd);
                        mme_pending_eb[e] = false;
                        mme_pending_b2b_op[e] = nullptr;
                        mme_inflight[e].clear();
                    }
                    if (emit_wait_mask(mb, mbd, sync_cfg.mon_mme[e],
                                       mme_waited[e], mme_wait_sob, wait_mask)) {
                        op_had_wait = true;
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        queue_probe.emit(mb, oi, 0, e);
                        mark_bound(mb, mbd);
                    }
#endif
                    sync_mme_priv_seg(e, pre);
                    if (pre.byte_end == pre.byte_beg) {
                        mme_steps[e].pop_back();
                    }
                }

                // 2. Dynamic HBM QMAN stage (`EngCmdStaticDescV2` with `addr_index = 2`).
                {
                    MmeEcbStep dyn_step{};
                    dyn_step.is_dyn_hbm      = true;
                    dyn_step.dyn_addr_index  = kDynHbmQmanRecipeBaseIndex;
                    dyn_step.dyn_addr_offset = op.dyn_qman_off[e];
                    dyn_step.dyn_size        = op.dyn_qman_size[e];
                    mme_steps[e].push_back(dyn_step);
                }

                // 3. Post-segment (`addr_index = 1`): signal SOB or engine barrier NOP, then invalidate shadows.
                {
                    auto& post = qman_seg(e);
                    auto& mb   = mme_priv_bytes[e];
                    auto& mbd  = mme_priv_bounds[e];
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        queue_probe.emit(mb, oi, 1, e);
                        mark_bound(mb, mbd);
                        traced_lane = true;
                    }
#endif
                    if (do_signal) {
                        post.last_ctl_off = mb.size() + 4u;
                        fast_append_msg_long(mb, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                             /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                    } else {
                        post.last_ctl_off = mb.size() + 4u;
                        fast_append_nop(mb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                    }
                    ++mme_eb_emitted_cnt;
                    mme_pending_eb[e] = false;
                    mme_pending_b2b_op[e] = nullptr;
                    mme_inflight[e].clear();
                    mark_bound(mb, mbd);
                    sync_mme_priv_seg(e, post);
                    if (opts.enable_qman_delta_compaction) {
                        mme_shadow_valid[e].fill(0u);
                    }
                }
            }
            if (op_had_wait) ++total_barriers;
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + active_mmes);
                nonzero_sob_mask |= (1u << sig_slot);
                any_prior_sob_flag = true;
                if (active_mmes == n_mme) {
                    bind_unreleased_op9s_to_mme_signal(sig_slot, sob_counts[sig_slot]);
                }
            }
        } else {
            // Custom MME ARC op9 dynamic MoE wave (`ChainOpKind::kWaveMmeOp9`)
            const WaveMmeOp9ChainSpec& spec = *op.wave_op9;
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= ChainSyncConfig::kNumMmeSobs) {
                if (err_msg) {
                    *err_msg = "Explicit kWaveMmeOp9 signal_sob_slot=" + std::to_string(op.signal_sob_slot) +
                               " out of [0.." + std::to_string(ChainSyncConfig::kNumMmeSobs - 1u) +
                               "] at op " + std::to_string(oi);
                }
                return false;
            }
            if (spec.slot_bufs.empty() || spec.slot_bufs.size() > kBanzArcMaxSlots) {
                if (err_msg) *err_msg = "kWaveMmeOp9 slot_bufs count out of [1, 256] at op " + std::to_string(oi);
                return false;
            }
            const size_t num_slots = spec.slot_bufs.size();
            if (spec.slot_tmpls != nullptr && spec.slot_tmpls->size() != num_slots) {
                if (err_msg) {
                    *err_msg = "kWaveMmeOp9 slot_tmpls size (" + std::to_string(spec.slot_tmpls->size()) +
                               ") != slot_bufs size (" + std::to_string(num_slots) + ") at op " + std::to_string(oi);
                }
                return false;
            }
            // Resolve per-slot MME templates (Wave 23 Zero-FW Heterogeneous-M support for fw_v1.2a ABI v4).
            std::vector<const MmeDescriptorTemplate*> slot_eff_tmpls(num_slots, nullptr);
            bool is_heterogeneous = (spec.slot_tmpls != nullptr);
            for (size_t s = 0u; s < num_slots; ++s) {
                const MmeDescriptorTemplate* st = spec.slot_bufs[s].slot_tmpl;
                if (st != nullptr) {
                    is_heterogeneous = true;
                } else if (spec.slot_tmpls != nullptr) {
                    st = (*spec.slot_tmpls)[s];
                } else {
                    st = spec.mme_tmpl;
                }
                if (!st) {
                    if (err_msg) {
                        *err_msg = "Null mme_tmpl / slot_tmpl in kWaveMmeOp9 at op " + std::to_string(oi) +
                                   " slot " + std::to_string(s);
                    }
                    return false;
                }
                if (spec.slot_bufs[s].m_rows != 0u && spec.slot_bufs[s].m_rows != st->key.m) {
                    if (err_msg) {
                        *err_msg = "kWaveMmeOp9 slot " + std::to_string(s) + " m_rows (" +
                                   std::to_string(spec.slot_bufs[s].m_rows) + ") != template key.m (" +
                                   std::to_string(st->key.m) + ") at op " + std::to_string(oi);
                    }
                    return false;
                }
                slot_eff_tmpls[s] = st;
            }
            if (spec.slot_bufs[0].rmw_bf16_add) {
                if (err_msg) *err_msg = "kWaveMmeOp9 slot 0 must have rmw_bf16_add=false at op " + std::to_string(oi);
                return false;
            }
            if (spec.even_odd_2mme) {
                any_op9_even_odd = true;
                if (n_mme != 2u) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 even_odd_2mme requires 2 MME engines at op " + std::to_string(oi);
                    return false;
                }
                if (num_slots >= 2u && spec.slot_bufs[1].rmw_bf16_add) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 even_odd_2mme slot 1 must have rmw_bf16_add=false at op " + std::to_string(oi);
                    return false;
                }
            } else {
                all_op9_even_odd = false;
            }
            const uint8_t eff_abi_ver = spec.use_abi_v5 ? 5u : spec.abi_version;
            if (eff_abi_ver != 2u && eff_abi_ver != 3u && eff_abi_ver != 4u && eff_abi_ver != 5u) {
                if (err_msg) *err_msg = "kWaveMmeOp9 unsupported abi_version (must be 2, 3, 4, or 5) at op " + std::to_string(oi);
                return false;
            }
            if (eff_abi_ver == 2u && spec.wave_epoch != 0u) {
                if (err_msg) *err_msg = "kWaveMmeOp9 ABI v2 requires wave_epoch == 0 at op " + std::to_string(oi);
                return false;
            }
            if (eff_abi_ver < 5u &&
                (spec.v5_flags != 0u || spec.active_slots_hbm_va != 0ULL || spec.tier_tmpl_table_va != 0ULL)) {
                if (err_msg) {
                    *err_msg = "kWaveMmeOp9 ABI v5 fields require use_abi_v5=true or abi_version=5 at op " +
                               std::to_string(oi);
                }
                return false;
            }
            if (!spec.wave_loop_single_op9) {
                all_op9_wave_loop = false;
            }
            if (eff_abi_ver == 5u) {
                const uint32_t allowed_v5 =
                    spec.wave_loop_single_op9 ? kBanzMoeCtrlFlagsV15Mask : kBanzMoeCtrlFlagsV5Mask;
                if ((spec.v5_flags & ~allowed_v5) != 0u) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 ABI v5 unknown v5_flags bits at op " + std::to_string(oi);
                    return false;
                }
                if (spec.active_slots_hbm_va != 0ULL && (spec.active_slots_hbm_va & 7ULL) != 0ULL) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 ABI v5 active_slots_hbm_va must be 8B-aligned at op " + std::to_string(oi);
                    return false;
                }
                if (spec.tier_tmpl_table_va != 0ULL && (spec.tier_tmpl_table_va & 7ULL) != 0ULL) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 ABI v5 tier_tmpl_table_va must be 8B-aligned at op " + std::to_string(oi);
                    return false;
                }
            }
            if (spec.skip_static_desc_for_v5_dyn) {
                any_op9_skip_static_desc = true;
                if (eff_abi_ver != 5u || (spec.v5_flags & kBanzMoeCtrlFlagV5DynPatch) == 0u ||
                    spec.tier_tmpl_table_va == 0ULL) {
                    if (err_msg) {
                        *err_msg = "kWaveMmeOp9 skip_static_desc_for_v5_dyn requires ABI v5, V5_DYN_PATCH, and tier_tmpl_table_va at op " +
                                   std::to_string(oi);
                    }
                    return false;
                }
                if (!spec.act_ctrl_core_addrs.empty()) {
                    if (err_msg) {
                        *err_msg = "kWaveMmeOp9 skip_static_desc_for_v5_dyn does not allow multi-activation act_ctrl_core_addrs at op " +
                                   std::to_string(oi);
                    }
                    return false;
                }
                for (size_t s = 0u; s < num_slots; ++s) {
                    if (spec.slot_bufs[s].rmw_bf16_add) {
                        if (err_msg) {
                            *err_msg = "kWaveMmeOp9 skip_static_desc_for_v5_dyn requires rmw_bf16_add=false at op " +
                                       std::to_string(oi);
                        }
                        return false;
                    }
                }
            }
            if (spec.wave_loop_single_op9) {
                std::string loop_why;
                if (!validate_wave_loop_single_op9(spec, (eff_abi_ver == 5u) ? spec.v5_flags : 0u, &loop_why)) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 " + loop_why + " at op " + std::to_string(oi);
                    return false;
                }
            }
            const uint32_t ctrl_sz = (eff_abi_ver == 2u)
                                         ? kBanzArcCtrlBlockBytesV2
                                         : ((eff_abi_ver == 3u)
                                                ? kBanzArcCtrlBlockBytesV3
                                                : ((eff_abi_ver == 4u) ? kBanzArcCtrlBlockBytesV4
                                                                       : kBanzArcCtrlBlockBytesV5));
            auto valid_ctrl_addr = [&](uint32_t ca) noexcept -> bool {
                return (ca & 7u) == 0u &&
                       banz_core_range_ok(ca, ctrl_sz, kBanzArcCoreAddrMinGlobal, kBanzArcCoreAddrMaxGlobal);
            };
            const bool has_eng_ctrls = (spec.eng_ctrl_core_addrs[0] != 0u || spec.eng_ctrl_core_addrs[1] != 0u);
            if (has_eng_ctrls) {
                for (uint32_t e = 0u; e < n_mme; ++e) {
                    if (!valid_ctrl_addr(spec.eng_ctrl_core_addrs[e])) {
                        if (err_msg) {
                            *err_msg = "kWaveMmeOp9 invalid/unaligned eng_ctrl_core_addrs[" + std::to_string(e) +
                                       "] at op " + std::to_string(oi);
                        }
                        return false;
                    }
                }
            } else if (spec.act_ctrl_core_addrs.empty()) {
                if (!valid_ctrl_addr(spec.ctrl_core_addr)) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 invalid/unaligned ctrl_core_addr at op " + std::to_string(oi);
                    return false;
                }
            } else {
                for (uint32_t ca : spec.act_ctrl_core_addrs) {
                    if (!valid_ctrl_addr(ca)) {
                        if (err_msg) *err_msg = "kWaveMmeOp9 invalid/unaligned act_ctrl_core_addrs entry at op " + std::to_string(oi);
                        return false;
                    }
                }
            }
            for (size_t s = 0u; s < num_slots; ++s) {
                if (spec.slot_bufs[s].addr_a == 0ULL || spec.slot_bufs[s].addr_c == 0ULL) {
                    if (err_msg) *err_msg = "kWaveMmeOp9 zero addr_a/addr_c at op " + std::to_string(oi);
                    return false;
                }
            }

            if (!explicit_same_grp) {
                tpc_group_cursor = 0u;
            }
            const std::array<uint16_t, kTotalSobSlots>& mme_wait_sob =
                explicit_same_grp ? group_entry_sob : sob_counts;
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask = explicit_sobs
                                           ? op.wait_sob_mask
                                           : ((want_wait_tpc ? kAllTpcSobMask : 0u) |
                                              (want_wait_mme ? kAllMmeSobMask : 0u));

            // Extract per-engine descriptors for each slot (reusing base template when homogeneous).
            struct SlotEngDescs {
                std::vector<const MmeEngineDesc*> per_eng[2];
                MmeEngineDesc fallback_desc{};
                uint32_t active_mask = 0u;
            };
            auto extract_slot_descs = [&](const MmeDescriptorTemplate& st, SlotEngDescs& dst) -> bool {
                dst.per_eng[0].clear();
                dst.per_eng[1].clear();
                dst.active_mask = 0u;
                if (!st.descs.empty()) {
                    for (const auto& ed : st.descs) {
                        if (ed.engine_id >= n_mme) {
                            if (err_msg) *err_msg = "Unsupported MME engine_id in kWaveMmeOp9";
                            return false;
                        }
                        dst.per_eng[ed.engine_id].push_back(&ed);
                    }
                    for (uint32_t e = 0u; e < n_mme; ++e) {
                        std::sort(dst.per_eng[e].begin(), dst.per_eng[e].end(),
                                  [](const MmeEngineDesc* a, const MmeEngineDesc* b) { return a->activation < b->activation; });
                        if (!dst.per_eng[e].empty()) dst.active_mask |= (1u << e);
                    }
                } else {
                    dst.fallback_desc.dwords = st.dwords;
                    for (uint32_t e = 0u; e < n_mme; ++e) {
                        dst.per_eng[e].push_back(&dst.fallback_desc);
                        dst.active_mask |= (1u << e);
                    }
                }
                return true;
            };

            std::vector<SlotEngDescs> slot_descs(num_slots);
            if (!extract_slot_descs(*slot_eff_tmpls[0], slot_descs[0])) return false;

            const MmeDescriptorTemplate& ref_tmpl = spec.mme_tmpl ? *spec.mme_tmpl : *slot_eff_tmpls[0];
            SlotEngDescs ref_descs{};
            if (!extract_slot_descs(ref_tmpl, ref_descs)) return false;

            if (is_heterogeneous) {
                std::array<int64_t, 2> ref_eff_delta_b = {0, 0};
                for (uint32_t e = 0u; e < n_mme; ++e) {
                    if ((ref_descs.active_mask & (1u << e)) != 0u) {
                        if (ref_descs.per_eng[e].size() != 1u) {
                            if (err_msg) {
                                *err_msg = "kWaveMmeOp9 heterogeneous-M requires acts==1 per engine (base template engine " +
                                           std::to_string(e) + " has " + std::to_string(ref_descs.per_eng[e].size()) + " acts)";
                            }
                            return false;
                        }
                        ref_eff_delta_b[e] = ref_tmpl.delta_b + ref_descs.per_eng[e][0]->delta_b;
                    }
                }
                for (size_t s = 0u; s < num_slots; ++s) {
                    if (s > 0u && !extract_slot_descs(*slot_eff_tmpls[s], slot_descs[s])) return false;
                    const MmeDescriptorTemplate& st = *slot_eff_tmpls[s];
                    if (slot_descs[s].active_mask != ref_descs.active_mask) {
                        if (err_msg) {
                            *err_msg = "kWaveMmeOp9 heterogeneous-M slot " + std::to_string(s) +
                                       " active MME engine mask mismatch";
                        }
                        return false;
                    }
                    if (ref_tmpl.key.k != 0u && st.key.k != 0u &&
                        (st.key.k != ref_tmpl.key.k || st.key.n != ref_tmpl.key.n)) {
                        if (err_msg) {
                            *err_msg = "kWaveMmeOp9 heterogeneous-M slot " + std::to_string(s) +
                                       " (K,N) mismatch against wave base template";
                        }
                        return false;
                    }
                    for (uint32_t e = 0u; e < n_mme; ++e) {
                        if ((slot_descs[s].active_mask & (1u << e)) == 0u) continue;
                        if (slot_descs[s].per_eng[e].size() != 1u) {
                            if (err_msg) {
                                *err_msg = "kWaveMmeOp9 heterogeneous-M slot " + std::to_string(s) +
                                           " engine " + std::to_string(e) + " requires acts==1 (got " +
                                           std::to_string(slot_descs[s].per_eng[e].size()) + ")";
                            }
                            return false;
                        }
                        const int64_t eff_db = st.delta_b + slot_descs[s].per_eng[e][0]->delta_b;
                        if (eff_db != ref_eff_delta_b[e]) {
                            if (err_msg) {
                                *err_msg = "kWaveMmeOp9 heterogeneous-M slot " + std::to_string(s) +
                                           " engine " + std::to_string(e) + " delta_b mismatch (" +
                                           std::to_string(eff_db) + " != " + std::to_string(ref_eff_delta_b[e]) +
                                           "); fw_v1.2a requires identical delta_b[0..1] across slots";
                            }
                            return false;
                        }
                    }
                }
            }

            const auto& per_eng = slot_descs[0].per_eng;
            uint32_t active_mmes = 0u;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if (!per_eng[e].empty()) {
                    ++active_mmes;
                    if (!spec.act_ctrl_core_addrs.empty() && spec.act_ctrl_core_addrs.size() != per_eng[e].size()) {
                        if (err_msg) *err_msg = "kWaveMmeOp9 act_ctrl_core_addrs count mismatch with MME activations";
                        return false;
                    }
                    if (spec.act_ctrl_core_addrs.empty() && per_eng[e].size() > 1u) {
                        const int64_t ref_db = per_eng[e][0]->delta_b;
                        for (size_t ai = 1u; ai < per_eng[e].size(); ++ai) {
                            if (per_eng[e][ai]->delta_b != ref_db) {
                                if (err_msg) *err_msg = "kWaveMmeOp9 multi-activation distinct delta_b requires act_ctrl_core_addrs";
                                return false;
                            }
                        }
                    }
                }
            }
            if (active_mmes == 0u) {
                if (err_msg) *err_msg = "kWaveMmeOp9 has 0 active MME engines";
                return false;
            }
            if (spec.even_odd_2mme && active_mmes != 2u) {
                if (err_msg) *err_msg = "kWaveMmeOp9 even_odd_2mme requires active descriptors on both engines 0 and 1";
                return false;
            }

            // P1-1: Determine whether the MME Engine ARC needs firmware `WAIT_SOB` using `arc_waited`
            // (strictly separate from QMAN CQ-level `mme_waited`). Even if a normal MME op already
            // QMAN-fenced this TPC SOB slot, `arc_waited` stays behind so `op9` still waits in ARC.
            // P1-2: Fail closed if >1 TPC SOB slot has unwaited ARC work (multi-SOB rollover).
            uint32_t op9_tpc_slot = kTotalSobSlots;
            uint32_t pending_arc_tpc_slots = 0u;
            const uint32_t tpc_wait_mask = wait_mask & kAllTpcSobMask;
            if (tpc_wait_mask != 0u) {
                for (uint32_t idx = 0u; idx < ChainSyncConfig::kNumTpcSobs; ++idx) {
                    if ((tpc_wait_mask & (1u << idx)) == 0u) continue;
                    bool any_eng_needs_arc = false;
                    for (uint32_t e = 0u; e < n_mme; ++e) {
                        if (!per_eng[e].empty() && mme_wait_sob[idx] > arc_waited[e][idx]) {
                            any_eng_needs_arc = true;
                            break;
                        }
                    }
                    if (any_eng_needs_arc) {
                        ++pending_arc_tpc_slots;
                        op9_tpc_slot = idx;
                    }
                }
            }
            if (pending_arc_tpc_slots > 1u) {
                if (err_msg) {
                    *err_msg = "kWaveMmeOp9 at op " + std::to_string(oi) +
                               " has " + std::to_string(pending_arc_tpc_slots) +
                               " unwaited TPC SOB slots ahead of MME ARC (multi-SOB rollover); "
                               "drain/reset prior TPC SOB slot before rollover";
                }
                return false;
            }

            const bool need_op9_wait_sob = (op9_tpc_slot < ChainSyncConfig::kNumTpcSobs);
            if (need_op9_wait_sob) {
                // P1-3: Guard 15-bit half-ring wrap predicate `((hw - target) & 0x7FFF) < 0x4000`.
                for (uint32_t e = 0u; e < n_mme; ++e) {
                    if (!per_eng[e].empty() && mme_wait_sob[op9_tpc_slot] > arc_waited[e][op9_tpc_slot]) {
                        const uint32_t arc_delta =
                            static_cast<uint32_t>(mme_wait_sob[op9_tpc_slot]) -
                            static_cast<uint32_t>(arc_waited[e][op9_tpc_slot]);
                        if (arc_delta >= kBanzArcMaxSobHalfRingStep) {
                            if (err_msg) {
                                *err_msg = "kWaveMmeOp9 at op " + std::to_string(oi) +
                                           " TPC SOB wait delta " + std::to_string(arc_delta) +
                                           " >= 0x4000 (16384) violates 15-bit half-ring wrap check";
                            }
                            return false;
                        }
                    }
                }
                // P1-4: Also reject if same-group TPC ops already overran wait_target by >= 0x4000.
                const uint32_t cur_slot_cnt = static_cast<uint32_t>(sob_counts[op9_tpc_slot]);
                const uint32_t tgt_slot_cnt = static_cast<uint32_t>(mme_wait_sob[op9_tpc_slot]);
                if (cur_slot_cnt >= tgt_slot_cnt &&
                    (cur_slot_cnt - tgt_slot_cnt) >= kBanzArcMaxSobHalfRingStep) {
                    if (err_msg) {
                        *err_msg = "kWaveMmeOp9 at op " + std::to_string(oi) +
                                   " TPC SOB slot " + std::to_string(op9_tpc_slot) +
                                   " target " + std::to_string(tgt_slot_cnt) +
                                   " already overrun by " + std::to_string(cur_slot_cnt - tgt_slot_cnt) +
                                   " (>= 0x4000, violates 15-bit half-ring wrap check)";
                    }
                    return false;
                }
            }

            const uint8_t  wait_dcore   = static_cast<uint8_t>(sync_cfg.sm_index);
            const uint16_t wait_sob_id  = need_op9_wait_sob ? sob_id_for_slot(op9_tpc_slot) : 0u;
            const uint16_t wait_sob_tgt = need_op9_wait_sob
                                              ? static_cast<uint16_t>(mme_wait_sob[op9_tpc_slot] & 0x7FFFu)
                                              : 0u;
            const uint32_t max_sob_id   = (eff_abi_ver == 2u) ? kBanzArcMaxSobIdV2 : kBanzArcMaxSobIdV3;
            if (need_op9_wait_sob && (wait_sob_id > max_sob_id || wait_sob_tgt > kBanzArcMaxSobTarget)) {
                if (err_msg) {
                    *err_msg = "kWaveMmeOp9 SOB target out of ABI v" + std::to_string(eff_abi_ver) +
                               " bounds (sob_id=" + std::to_string(wait_sob_id) +
                               ", max=" + std::to_string(max_sob_id) + ")";
                }
                return false;
            }

            if (spec.patch_ctrl_sob) {
                pending_op9_sob_patches.push_back(PendingOp9SobPatch{
                    oi, spec.patch_ctrl_sob, wait_dcore, wait_sob_id, wait_sob_tgt, need_op9_wait_sob
                });
            }

            WaveOp9CompiledBinding binding{};
            binding.op_index            = oi;
            binding.ctrl_core_addr      = spec.act_ctrl_core_addrs.empty() ? spec.ctrl_core_addr
                                                                           : spec.act_ctrl_core_addrs[0];
            binding.sob_dcore           = wait_dcore;
            binding.sob_id              = wait_sob_id;
            binding.sob_target          = wait_sob_tgt;
            binding.wait_sob            = need_op9_wait_sob;
            binding.wave_epoch          = spec.wave_epoch;
            binding.abi_version         = eff_abi_ver;
            binding.num_slots           = static_cast<uint32_t>(num_slots);
            binding.v5_flags            = (eff_abi_ver == 5u) ? spec.v5_flags : 0u;
            binding.active_slots_hbm_va = spec.active_slots_hbm_va;
            binding.tier_tmpl_table_va  = spec.tier_tmpl_table_va;
            out.wave_op9_bindings.push_back(binding);

            bool any_eng_will_wait = need_op9_wait_sob;
            for (uint32_t e = 0u; e < n_mme && !any_eng_will_wait; ++e) {
                if (!per_eng[e].empty() && has_pending_wait_mask(mme_waited[e], mme_wait_sob, wait_mask)) {
                    any_eng_will_wait = true;
                }
            }
            const bool any_prior_sob = any_prior_sob_flag;
            const bool do_signal = (op.signal_after ||
                                    (opts.in_chain_sob_reset && any_eng_will_wait) ||
                                    (opts.in_chain_sob_reset && oi == last_mme_idx && any_prior_sob)) &&
                                   (active_mmes > 0u);
            uint32_t sig_slot = cur_mme_slot;
            if (explicit_sobs) {
                sig_slot = ChainSyncConfig::kNumTpcSobs + static_cast<uint32_t>(op.signal_sob_slot);
                if (do_signal && static_cast<uint32_t>(sob_counts[sig_slot]) + active_mmes > kG2MaxSobValue) {
                    if (err_msg) {
                        *err_msg = "prepare_chain explicit kWaveMmeOp9 MME SOB slot " +
                                   std::to_string(op.signal_sob_slot) + " overflowed at op " + std::to_string(oi);
                    }
                    return false;
                }
            } else if (do_signal && static_cast<uint32_t>(sob_counts[cur_mme_slot]) + active_mmes > kG2MaxSobValue) {
                if (cur_mme_slot + 1u >= kTotalSobSlots) {
                    if (err_msg) *err_msg = "prepare_chain exceeded 8-SOB MME hardware barrier capacity";
                    return false;
                }
                ++cur_mme_slot;
                sig_slot = cur_mme_slot;
            }
            const uint16_t sig_sob = sob_id_for_slot(sig_slot);

            bool op_had_wait = need_op9_wait_sob;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if (per_eng[e].empty()) continue;

                // Drain any pending auto-signaled MME op and emit QMAN queue-level MON_ARM+FENCE3
                // before op9 STATIC_DESC_V2 setup steps.
                {
                    auto& pre = qman_seg(e);
                    auto& mb  = mme_priv_bytes[e];
                    auto& mbd = mme_priv_bounds[e];
                    if (mme_pending_eb[e]) {
                        pre.last_ctl_off = mb.size() + 4u;
                        fast_append_nop(mb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        mark_bound(mb, mbd);
                        mme_pending_eb[e] = false;
                        mme_pending_b2b_op[e] = nullptr;
                        mme_inflight[e].clear();
                    }
                    const uint32_t eff_wait_mask =
                        (spec.even_odd_2mme && e >= num_slots && need_op9_wait_sob)
                            ? (wait_mask | (1u << op9_tpc_slot))
                            : wait_mask;
                    if (emit_wait_mask(mb, mbd, sync_cfg.mon_mme[e],
                                       mme_waited[e], mme_wait_sob, eff_wait_mask)) {
                        op_had_wait = true;
                    }
                    if (spec.skip_static_desc_for_v5_dyn && opts.enable_mme_hw_autosignal) {
                        // Guarantee dw[80].signalEn0=0 even if slot 0 is NULL_DESC (0x3FF) and skips tier_qman_blob.
                        fast_append_wreg32(mb, kRegMmeBaseAddrCout1Lo + 80u * 4u,
                                           0x0001BF3Fu, /*swtc=*/false);
                        mark_bound(mb, mbd);
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        queue_probe.emit(mb, oi, 0, e);
                        mark_bound(mb, mbd);
                    }
#endif
                    sync_mme_priv_seg(e, pre);
                    if (pre.byte_end == pre.byte_beg) {
                        mme_steps[e].pop_back();
                    }
                }
                if (need_op9_wait_sob && !(spec.even_odd_2mme && e >= num_slots) &&
                    mme_wait_sob[op9_tpc_slot] > arc_waited[e][op9_tpc_slot]) {
                    arc_waited[e][op9_tpc_slot] = mme_wait_sob[op9_tpc_slot];
                }

                const size_t s_start = spec.even_odd_2mme ? static_cast<size_t>(e) : 0u;
                const size_t s_step  = spec.even_odd_2mme ? 2u : 1u;
                for (size_t s = s_start; s < num_slots; s += s_step) {
                    const auto& sb = spec.slot_bufs[s];
                    const MmeDescriptorTemplate& st = *slot_eff_tmpls[s];
                    const auto& slot_list = is_heterogeneous ? slot_descs[s].per_eng[e] : per_eng[e];
                    const bool rmw_boundary = sb.rmw_bf16_add ||
                                              (s + s_step < num_slots && spec.slot_bufs[s + s_step].rmw_bf16_add);
                    for (size_t ai = 0u; ai < slot_list.size(); ++ai) {
                        if (!spec.skip_static_desc_for_v5_dyn) {
                            std::array<uint32_t, kGaudi2MmeDescDwords> patched;
                            if (!patch_mme_desc_from_tmpl(st, slot_list[ai]->dwords,
                                                          sb.addr_a, spec.fallback_b_va, sb.addr_c, /*sob_addr=*/0u,
                                                          patched, sb.addr_cout1,
                                                          slot_list[ai]->delta_a, slot_list[ai]->delta_b,
                                                          slot_list[ai]->delta_c, slot_list[ai]->delta_cout1)) {
                                if (err_msg) *err_msg = "kWaveMmeOp9 patch_into failed (dual-output without addr_cout1)";
                                return false;
                            }
                            if (sb.rmw_bf16_add) {
                                MmeDescriptorTemplate::enable_rmw_bf16_add(patched);
                            } else {
                                patched[166] = 0u;
                            }
                            patched[80] &= ~(0x40u | 0x4000u | 0x20000u);

                            // Dedicated STATIC_DESC_V2 setup step (ZERO 0xB004 writes!).
                            auto& mb  = mme_priv_bytes[e];
                            auto& mbd = mme_priv_bounds[e];
                            MmeEcbStep setup_step{};
                            setup_step.is_op9    = false;
                            setup_step.byte_beg  = mb.size();
                            setup_step.bound_beg = mbd.size();
                            if (!opts.omit_mme_qman_delay) {
                                const uint32_t qd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
                                mb.append(qd, sizeof(qd));
                            }
                            if (opts.enable_qman_compaction) {
                                if (spec.fallback_b_va == 0ULL) {
                                    // Still strictly skip 0xB020/0xB024 (patched[6..7]), collapsing Cout1+Cout0+A into 1 WREG_BULK(3 QW).
                                    fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo,
                                                          patched.data() + 0, 3u, false);
                                    fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo + 0x20u,
                                                          patched.data() + 8, 87u, false);
                                } else {
                                    fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo,
                                                          patched.data() + 0, 91u, false);
                                }
                            } else {
                                fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo,
                                                      patched.data() + 0, 1u, false);
                                if (spec.fallback_b_va == 0ULL) {
                                    // Skip 0xB020/0xB024 completely; op9 writes B_LO/B_HI directly before 0xB004.
                                    fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo + 0x8u,
                                                          patched.data() + 2, 2u, false);
                                } else {
                                    fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo + 0x8u,
                                                          patched.data() + 2, 3u, false);
                                }
                                fast_append_wreg_bulk(mb, kRegMmeBaseAddrCout1Lo + 0x20u,
                                                      patched.data() + 8, 87u, false);
                            }
                            mark_bound(mb, mbd);
                            setup_step.byte_end  = mb.size();
                            setup_step.bound_end = mbd.size();
                            mme_steps[e].push_back(setup_step);
                        } else if (slot_list.size() != 1u) {
                            if (err_msg) *err_msg = "kWaveMmeOp9 skip_static_desc_for_v5_dyn requires acts==1 per engine";
                            return false;
                        }

                        // fw_v1.5: ONE op9 per engine per wave; the ARC firmware loops over every slot.
                        if (spec.wave_loop_single_op9 && s != s_start) {
                            continue;
                        }
                        // Immediately paired 8-byte ECB_CMD_BANZ_MOE_EXEC (op9) command. A wave-loop op9
                        // stands for the whole wave, so it carries the final-slot (no INTER_EB) shape.
                        const bool is_last_slot_act = spec.wave_loop_single_op9 ||
                                                      ((s + s_step >= num_slots) && (ai + 1u == slot_list.size()));
                        const bool use_inter_eb = !is_last_slot_act && (spec.inter_eb_all_slots || rmw_boundary);
                        const bool use_wait_sob = (s == s_start && ai == 0u && need_op9_wait_sob);
                        uint32_t w0 = kEcbCmdBanzMoeExec;
                        if (use_inter_eb) w0 |= kBanzMoeW0InterEbBit;
                        if (use_wait_sob) w0 |= kBanzMoeW0WaitSobBit;
                        w0 |= (e & 0xFFu) << 8;
                        w0 |= (static_cast<uint32_t>(s) & 0xFFu) << 16;
                        w0 |= (static_cast<uint32_t>(spec.wave_epoch) & 0xFFu) << 24;

                        MmeEcbStep op9_step{};
                        op9_step.is_op9             = true;
                        op9_step.op9_word0          = w0;
                        op9_step.op9_ctrl_core_addr = (spec.eng_ctrl_core_addrs[e] != 0u)
                                                          ? spec.eng_ctrl_core_addrs[e]
                                                          : (spec.act_ctrl_core_addrs.empty()
                                                                 ? spec.ctrl_core_addr
                                                                 : spec.act_ctrl_core_addrs[ai]);
                        mme_steps[e].push_back(op9_step);
                        ++op9_cmds_per_eng[e];
                    }
                }

                // Trailing 16B QMAN_MSG_LONG(sig_mme_sob += 1, EB=1, MB=1) or 8B QMAN_NOP(EB=1, MB=1)
                // wakes downstream TPC ops cleanly inside the SAME PreparedChain!
                auto& post = qman_seg(e);
                auto& mb   = mme_priv_bytes[e];
                auto& mbd  = mme_priv_bounds[e];
#ifdef BANZ_DEVICE_TIMELINE
                if (!traced_lane && queue_probe.base) {
                    queue_probe.emit(mb, oi, 1, e);
                    mark_bound(mb, mbd);
                    traced_lane = true;
                }
#endif
                if (do_signal) {
                    post.last_ctl_off = mb.size() + 4u;
                    fast_append_msg_long(mb, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                         /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                } else {
                    post.last_ctl_off = mb.size() + 4u;
                    fast_append_nop(mb, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                }
                mme_pending_eb[e] = false;
                mme_pending_b2b_op[e] = nullptr;
                mme_inflight[e].clear();
                mark_bound(mb, mbd);
                sync_mme_priv_seg(e, post);
                // Wave 24 T1-04 fail-closed: op9 firmware mutates MME registers outside QMAN stream;
                // invalidate shadow state so the next normal MME op re-emits full 182-DW descriptor.
                if (opts.enable_qman_delta_compaction) {
                    mme_shadow_valid[e].fill(0u);
                }
            }
            if (op_had_wait) ++total_barriers;
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + active_mmes);
                nonzero_sob_mask |= (1u << sig_slot);
                any_prior_sob_flag = true;
                if (active_mmes == n_mme) {
                    bind_unreleased_op9s_to_mme_signal(sig_slot, sob_counts[sig_slot]);
                }
            }
            if (need_op9_wait_sob) {
                UnretiredOp9Wait uw{};
                uw.tpc_slot       = op9_tpc_slot;
                uw.tpc_target     = wait_sob_tgt;
                uw.max_sob_before = static_cast<uint32_t>(sob_counts[op9_tpc_slot]);
                if (do_signal && active_mmes == n_mme) {
                    uw.mme_slot   = sig_slot;
                    uw.mme_target = sob_counts[sig_slot];
                }
                unretired_op9s.push_back(uw);
            }
        }
    }

    // Collect touched SOBs and verify all touched SOBs share a single 2048-SOB `msb_sid` group
    // (so hardware MON_CONFIG never needs reconfiguration at runtime).
    auto& used_sobs = scratch.used_sobs;
    used_sobs.clear();
    if (used_sobs.capacity() < kTotalSobSlots) used_sobs.reserve(kTotalSobSlots);
    for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
        if (sob_counts[sl] > 0u) used_sobs.push_back(sob_id_for_slot(sl));
    }
    if (used_sobs.size() > 1u) {
        const uint16_t ref_msb = static_cast<uint16_t>(used_sobs[0] >> 11);
        for (size_t ui = 1u; ui < used_sobs.size(); ++ui) {
            if ((used_sobs[ui] >> 11) != ref_msb) {
                if (err_msg) {
                    *err_msg = "compile_chain_images: touched SOBs span multiple 2048-SOB msb_sid groups (" +
                               std::to_string(used_sobs[0]) + " vs " + std::to_string(used_sobs[ui]) + ")";
                }
                return false;
            }
        }
    }

    // Re-entrant in-chain tail reset: wait for ALL touched SOBs to hit their final count on engine 0,
    // then zero every touched SOB before SWTC=1 returns control to outer DISPATCH_BARRIER.
    if (opts.in_chain_sob_reset && !used_sobs.empty()) {
        if (mme_op_cnt > 0u) {
            auto& tail = qman_seg(0u);
            auto& mb   = mme_priv_bytes[0];
            auto& mbd  = mme_priv_bounds[0];
            emit_wait_slots(mb, mbd, sync_cfg.mon_mme[0], mme_waited[0], sob_counts, true, true);
            for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                const bool need_eb = (ui == 0u) && mme_pending_eb[0];
                tail.last_ctl_off = mb.size() + 4u;
                fast_append_msg_long(mb, sob_addr64(used_sobs[ui]), 0u,
                                     /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                mark_bound(mb, mbd);
            }
            sync_mme_priv_seg(0u, tail);
            mme_pending_eb[0] = false;
        } else if (tpc_op_cnt > 0u) {
            if (use_fast_broadcast) {
                auto& pb = tpc_priv_bytes[0];
                const uint32_t mask = kAllTpcSobMask & nonzero_sob_mask;
                if (mask != 0u) {
                    uint32_t rm = mask;
                    const uint64_t mon_addr = mon_arm64(sync_cfg.mon_tpc[0]);
                    auto& waited_t = tpc_waited[0];
                    while (rm != 0u) {
                        const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(rm));
                        rm &= (rm - 1u);
                        if (sob_counts[sl] > waited_t[sl]) {
                            const auto arm = group_equal_waits
                                ? consume_wait_group(sl, mask, sob_counts, waited_t, sob_id_for_slot, merged_waits)
                                : make_g2_mon_arm(sob_id_for_slot(sl), sob_counts[sl], false);
                            ++emitted_waits;
                            ensure_fast_priv_open(0u, 24u);
                            uint8_t* p = alloc_tail(pb, 24u);
                            p = write_qman_msg_long_at(p, mon_addr, arm, false, true, false);
                            write_qman_fence_at(p, kG2ChainQmanFenceId, 1u, 1u, false, true, false);
                            waited_t[sl] = sob_counts[sl];
                        }
                    }
                }
                for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                    const bool need_eb = (ui == 0u) && tpc_pending_eb[0];
                    ensure_fast_priv_open(0u, 16u);
                    tpc_last_ctl[0] = pb.size() + 4u;
                    fast_append_msg_long(pb, sob_addr64(used_sobs[ui]), 0u,
                                         /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                }
                tpc_pending_eb[0] = false;
            } else if (use_tpc_steps) {
                auto& tail = tpc_priv_seg(0u);
                auto& pb   = tpc_priv_bytes[0];
                auto& pbd  = tpc_priv_bounds[0];
                emit_wait_slots(pb, pbd, sync_cfg.mon_tpc[0], tpc_waited[0], sob_counts, true, false);
                for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                    const bool need_eb = (ui == 0u) && tpc_pending_eb[0];
                    tail.last_ctl_off = pb.size() + 4u;
                    fast_append_msg_long(pb, sob_addr64(used_sobs[ui]), 0u,
                                         /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                    mark_bound(pb, pbd);
                }
                sync_tpc_priv_seg(0u, tail);
                tpc_pending_eb[0] = false;
            } else {
                emit_wait_slots(tpc_streams[0], tpc_bounds[0], sync_cfg.mon_tpc[0], tpc_waited[0], sob_counts, true, false);
                for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                    const bool need_eb = (ui == 0u) && tpc_pending_eb[0];
                    tpc_last_ctl[0] = tpc_streams[0].size() + 4u;
                    fast_append_msg_long(tpc_streams[0], sob_addr64(used_sobs[ui]), 0u,
                                         /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                    mark_bound(tpc_streams[0], tpc_bounds[0]);
                }
                tpc_pending_eb[0] = false;
            }
        }
    }

    // Finalize SWTC=1 on exactly the last packet of every TPC engine.
    auto finalize_tpc_swtc = [&]() {
        if (use_fast_broadcast) {
            for (uint32_t e = 0u; e < n_tpc; ++e) {
                auto& pb = tpc_priv_bytes[e];
                if (fast_priv_open[e] && tpc_last_ctl[e] != SIZE_MAX) {
                    uint32_t ctl = 0u;
                    std::memcpy(&ctl, pb.data() + tpc_last_ctl[e], sizeof(ctl));
                    ctl |= (1u << 30); // QMAN swtc bit
                    if (tpc_pending_eb[e]) ctl |= (1u << 29); // QMAN eng_barrier bit
                    std::memcpy(pb.data() + tpc_last_ctl[e], &ctl, sizeof(ctl));
                    tpc_pending_eb[e] = false;
                } else {
                    ensure_fast_priv_open(e, 8u);
                    fast_append_nop(pb, /*eb=*/tpc_pending_eb[e], /*mb=*/true, /*swtc=*/true);
                    tpc_pending_eb[e] = false;
                }
                close_fast_priv(e);
            }
            return;
        }
        if (use_tpc_steps) {
            for (uint32_t e = 0u; e < n_tpc; ++e) {
                auto& pb  = tpc_priv_bytes[e];
                auto& pbd = tpc_priv_bounds[e];
                bool set_done = false;
                if (!tpc_delta_steps[e].empty() && !tpc_delta_steps[e].back().is_shared &&
                    !tpc_delta_steps[e].back().is_dyn_hbm &&
                    tpc_delta_steps[e].back().last_ctl_off != SIZE_MAX) {
                    const size_t ctl_off = tpc_delta_steps[e].back().last_ctl_off;
                    uint32_t ctl = 0u;
                    std::memcpy(&ctl, pb.data() + ctl_off, sizeof(ctl));
                    ctl |= (1u << 30); // QMAN swtc bit
                    if (tpc_pending_eb[e]) ctl |= (1u << 29); // QMAN eng_barrier bit
                    std::memcpy(pb.data() + ctl_off, &ctl, sizeof(ctl));
                    tpc_pending_eb[e] = false;
                    set_done = true;
                }
                if (!set_done) {
                    auto& tail = tpc_priv_seg(e);
                    tail.last_ctl_off = pb.size() + 4u;
                    fast_append_nop(pb, /*eb=*/tpc_pending_eb[e], /*mb=*/true, /*swtc=*/true);
                    mark_bound(pb, pbd);
                    sync_tpc_priv_seg(e, tail);
                    tpc_pending_eb[e] = false;
                }
            }
            return;
        }
        for (uint32_t e = 0u; e < n_tpc; ++e) {
            if (tpc_streams[e].empty() || tpc_last_ctl[e] == SIZE_MAX) {
                fast_append_nop(tpc_streams[e], /*eb=*/tpc_pending_eb[e], /*mb=*/true, /*swtc=*/true);
                mark_bound(tpc_streams[e], tpc_bounds[e]);
                tpc_pending_eb[e] = false;
            } else {
                uint32_t ctl = 0u;
                std::memcpy(&ctl, tpc_streams[e].data() + tpc_last_ctl[e], sizeof(ctl));
                ctl |= (1u << 30); // QMAN swtc bit
                if (tpc_pending_eb[e]) ctl |= (1u << 29); // QMAN eng_barrier bit
                std::memcpy(tpc_streams[e].data() + tpc_last_ctl[e], &ctl, sizeof(ctl));
                tpc_pending_eb[e] = false;
            }
        }
    };

    // Finalize SWTC=1 on exactly the last QMAN packet of every MME engine (never on an op9!).
    auto finalize_mme_swtc = [&]() {
        for (uint32_t e = 0u; e < n_mme; ++e) {
            auto& mb  = mme_priv_bytes[e];
            auto& mbd = mme_priv_bounds[e];
            bool set_done = false;
            if (!mme_steps[e].empty() && !mme_steps[e].back().is_op9 &&
                !mme_steps[e].back().is_dyn_hbm &&
                mme_steps[e].back().last_ctl_off != SIZE_MAX) {
                const size_t ctl_off = mme_steps[e].back().last_ctl_off;
                uint32_t ctl = 0u;
                std::memcpy(&ctl, mb.data() + ctl_off, sizeof(ctl));
                ctl |= (1u << 30);
                if (mme_pending_eb[e]) ctl |= (1u << 29);
                std::memcpy(mb.data() + ctl_off, &ctl, sizeof(ctl));
                mme_pending_eb[e] = false;
                set_done = true;
            }
            if (!set_done) {
                auto& tail = qman_seg(e);
                tail.last_ctl_off = mb.size() + 4u;
                fast_append_nop(mb, /*eb=*/mme_pending_eb[e], /*mb=*/true, /*swtc=*/true);
                mark_bound(mb, mbd);
                sync_mme_priv_seg(e, tail);
                mme_pending_eb[e] = false;
            }
        }
    };

    auto plan_tpc_group_img = [&](uint16_t& out_stat_ch,
                                  uint16_t& out_eng_off_ch,
                                  bool& out_single_stat) -> bool {
        constexpr size_t kMaxChunk = 8160u;
        const size_t ne = n_tpc;
        scratch.plan_tpc_use_steps      = use_tpc_steps;
        scratch.plan_tpc_use_fast_steps = use_fast_broadcast;
        uint64_t cur_rel = 0ULL;
        uint32_t max_ch = 1u;
        if (use_fast_broadcast) {
            cur_rel = static_cast<uint64_t>(shared_tpc_blob.size());
            if (cur_rel > 0xFFFFFFFFULL) return false;
            for (size_t e = 0u; e < ne; ++e) {
                if (cur_rel > 0xFFFFFFFFULL) return false;
                scratch.plan_tpc_eng_priv_base[e] = static_cast<uint32_t>(cur_rel);
                cur_rel += static_cast<uint64_t>(tpc_priv_bytes[e].size());
                const uint64_t ch64 = (static_cast<uint64_t>(tpc_fast_steps[e].size()) + 32ULL) / 32ULL;
                if (ch64 > 0xFFFFULL || ch64 * kEcbChunkBytes > kMaxEngEcbListBytes) return false;
                max_ch = std::max(max_ch, static_cast<uint32_t>(ch64));
            }
        } else if (use_tpc_steps) {
            auto& shared_rel_off = scratch.shared_rel_off;
            shared_rel_off.resize(shared_tpc_spans.size());
            for (size_t si = 0u; si < shared_tpc_spans.size(); ++si) {
                const uint32_t slen = shared_tpc_spans[si].length;
                if (slen == 0u || slen > kMaxChunk || cur_rel > 0xFFFFFFFFULL) {
                    return false;
                }
                shared_rel_off[si] = static_cast<uint32_t>(cur_rel);
                cur_rel = align_up_u64(cur_rel + slen, 64ULL);
            }
            auto& chunks = scratch.tpc_delta_chunks;
            for (size_t e = 0u; e < ne; ++e) {
                chunks[e].clear();
                if (!tpc_delta_steps[e].empty() && !tpc_delta_steps[e].back().is_shared &&
                    !tpc_delta_steps[e].back().is_dyn_hbm) {
                    sync_tpc_priv_seg(static_cast<uint32_t>(e), tpc_delta_steps[e].back());
                }
                const auto& bd = tpc_priv_bounds[e];
                for (size_t st_i = 0u; st_i < tpc_delta_steps[e].size(); ++st_i) {
                    const auto& step = tpc_delta_steps[e][st_i];
                    if (step.is_shared) {
                        chunks[e].push_back(DeltaChunk{
                            true, false, shared_rel_off[step.shared_idx], step.shared_idx, 0u,
                            shared_tpc_spans[step.shared_idx].length});
                    } else if (step.is_dyn_hbm) {
                        chunks[e].push_back(DeltaChunk{
                            false, true, step.dyn_addr_offset, st_i, 0u, step.dyn_size});
                    } else {
                        if (step.byte_end == step.byte_beg) continue;
                        const size_t step_len = step.byte_end - step.byte_beg;
                        if (step_len <= kMaxChunk) {
                            if (cur_rel > 0xFFFFFFFFULL) return false;
                            chunks[e].push_back(DeltaChunk{
                                false, false, static_cast<uint32_t>(cur_rel), st_i, step.byte_beg, step_len});
                            cur_rel = align_up_u64(cur_rel + step_len, 64ULL);
                        } else {
                            size_t pos = step.byte_beg;
                            for (size_t bi = step.bound_beg; bi < step.bound_end; ) {
                                size_t end_pos = pos;
                                while (bi < step.bound_end && (bd[bi] - pos) <= kMaxChunk) {
                                    end_pos = bd[bi];
                                    ++bi;
                                }
                                if (end_pos == pos || cur_rel > 0xFFFFFFFFULL) return false;
                                chunks[e].push_back(DeltaChunk{
                                    false, false, static_cast<uint32_t>(cur_rel), st_i, pos, end_pos - pos});
                                cur_rel = align_up_u64(cur_rel + (end_pos - pos), 64ULL);
                                pos = end_pos;
                            }
                            if (pos != step.byte_end) return false;
                        }
                    }
                }
            }
            for (size_t e = 0u; e < ne; ++e) {
                for (const auto& c : chunks[e]) {
                    if (c.len == 0u || c.len > kMaxEngStaticDescBytes) return false;
                }
                const uint64_t ch64 = (static_cast<uint64_t>(chunks[e].size()) + 32ULL) / 32ULL;
                if (ch64 > 0xFFFFULL || ch64 * kEcbChunkBytes > kMaxEngEcbListBytes) return false;
                max_ch = std::max(max_ch, static_cast<uint32_t>(ch64));
            }
        } else {
            auto& chunks = scratch.tpc_plain_chunks;
            for (size_t e = 0u; e < ne; ++e) {
                chunks[e].clear();
                size_t pos = 0u;
                const auto& bd = tpc_bounds[e];
                for (size_t bi = 0u; bi < bd.size(); ) {
                    size_t end_pos = pos;
                    while (bi < bd.size() && (bd[bi] - pos) <= kMaxChunk) {
                        end_pos = bd[bi];
                        ++bi;
                    }
                    if (end_pos == pos || cur_rel > 0xFFFFFFFFULL) return false;
                    chunks[e].push_back(PlainChunk{false, static_cast<uint32_t>(cur_rel), pos, end_pos - pos});
                    cur_rel = align_up_u64(cur_rel + (end_pos - pos), 64ULL);
                    pos = end_pos;
                }
                if (pos != tpc_streams[e].size()) return false;
            }
            for (size_t e = 0u; e < ne; ++e) {
                for (const auto& c : chunks[e]) {
                    if (c.len == 0u || c.len > kMaxEngStaticDescBytes) return false;
                }
                const uint64_t ch64 = (static_cast<uint64_t>(chunks[e].size()) + 32ULL) / 32ULL;
                if (ch64 > 0xFFFFULL || ch64 * kEcbChunkBytes > kMaxEngEcbListBytes) return false;
                max_ch = std::max(max_ch, static_cast<uint32_t>(ch64));
            }
        }
        if (max_ch > 0xFFFFu) return false;
        const uint32_t per_eng_bytes = max_ch * kEcbChunkBytes;
        const uint32_t payload_base  = kEcbChunkBytes + static_cast<uint32_t>(ne) * per_eng_bytes;
        const uint64_t total_bytes64 = align_up_u64(static_cast<uint64_t>(payload_base) + cur_rel,
                                                    static_cast<uint64_t>(kEcbChunkBytes));
        if (total_bytes64 > (64ULL * 1024ULL * 1024ULL)) return false;

        scratch.plan_tpc_max_ch        = max_ch;
        scratch.plan_tpc_per_eng_bytes = per_eng_bytes;
        scratch.plan_tpc_payload_base  = payload_base;
        scratch.plan_tpc_cur_rel       = static_cast<size_t>(cur_rel);
        scratch.plan_tpc_total_bytes   = static_cast<size_t>(total_bytes64);
        out_stat_ch                    = 1u;
        out_eng_off_ch                 = static_cast<uint16_t>(max_ch);
        out_single_stat                = (max_ch == 1u);
        return true;
    };

    auto plan_mme_group_img = [&](uint16_t& out_stat_ch,
                                  uint16_t& out_eng_off_ch,
                                  bool& out_single_stat) -> bool {
        constexpr size_t kMaxChunk = 8160u;
        auto& items = scratch.mme_emit_items;
        uint64_t cur_rel = 0ULL;

        for (uint32_t e = 0u; e < n_mme; ++e) {
            items[e].clear();
            if (!mme_steps[e].empty() && !mme_steps[e].back().is_op9 && !mme_steps[e].back().is_dyn_hbm) {
                sync_mme_priv_seg(e, mme_steps[e].back());
            }
            const auto& bd = mme_priv_bounds[e];
            for (size_t si = 0u; si < mme_steps[e].size(); ++si) {
                const auto& st_item = mme_steps[e][si];
                if (st_item.is_op9) {
                    MmeEmitItem ei{};
                    ei.is_op9             = true;
                    ei.op9_word0          = st_item.op9_word0;
                    ei.op9_ctrl_core_addr = st_item.op9_ctrl_core_addr;
                    items[e].push_back(ei);
                } else if (st_item.is_dyn_hbm) {
                    MmeEmitItem ei{};
                    ei.is_dyn_hbm      = true;
                    ei.addr_index      = st_item.dyn_addr_index;
                    ei.dyn_addr_offset = st_item.dyn_addr_offset;
                    ei.len             = st_item.dyn_size;
                    items[e].push_back(ei);
                } else {
                    size_t pos = st_item.byte_beg;
                    for (size_t bi = st_item.bound_beg; bi < st_item.bound_end; ) {
                        size_t end_pos = pos;
                        while (bi < st_item.bound_end && (bd[bi] - pos) <= kMaxChunk) {
                            end_pos = bd[bi];
                            ++bi;
                        }
                        if (end_pos == pos || cur_rel > 0xFFFFFFFFULL) return false;
                        MmeEmitItem ei{};
                        ei.is_op9   = false;
                        ei.rel_off  = static_cast<uint32_t>(cur_rel);
                        ei.step_idx = si;
                        ei.src_off  = pos;
                        ei.len      = end_pos - pos;
                        items[e].push_back(ei);
                        cur_rel = align_up_u64(cur_rel + ei.len, 64ULL);
                        pos = end_pos;
                    }
                    if (pos != st_item.byte_end) return false;
                }
            }
        }

        uint32_t max_ch = 1u;
        for (uint32_t e = 0u; e < n_mme; ++e) {
            for (const auto& ei : items[e]) {
                if (!ei.is_op9 && (ei.len == 0u || ei.len > kMaxEngStaticDescBytes)) return false;
            }
            const uint64_t ch64 = (static_cast<uint64_t>(items[e].size()) + 32ULL) / 32ULL;
            if (ch64 > 0xFFFFULL || ch64 * kEcbChunkBytes > kMaxEngEcbListBytes) return false;
            max_ch = std::max(max_ch, static_cast<uint32_t>(ch64));
        }
        if (max_ch > 0xFFFFu) return false;
        const uint32_t per_eng_bytes = max_ch * kEcbChunkBytes;
        const uint32_t payload_base  = kEcbChunkBytes + n_mme * per_eng_bytes;
        const uint64_t total_bytes64 = align_up_u64(static_cast<uint64_t>(payload_base) + cur_rel,
                                                    static_cast<uint64_t>(kEcbChunkBytes));
        if (total_bytes64 > (64ULL * 1024ULL * 1024ULL)) return false;

        scratch.plan_mme_max_ch        = max_ch;
        scratch.plan_mme_per_eng_bytes = per_eng_bytes;
        scratch.plan_mme_payload_base  = payload_base;
        scratch.plan_mme_cur_rel       = static_cast<size_t>(cur_rel);
        scratch.plan_mme_total_bytes   = static_cast<size_t>(total_bytes64);
        out_stat_ch                    = 1u;
        out_eng_off_ch                 = static_cast<uint16_t>(max_ch);
        out_single_stat                = (max_ch == 1u);
        return true;
    };

    scratch.plan_n_tpc             = n_tpc;
    scratch.plan_n_mme             = n_mme;
    scratch.plan_tpc_total_bytes   = 0u;
    scratch.plan_mme_total_bytes   = 0u;
    scratch.plan_op9_abi_ver       = op9_abi_ver;
    scratch.plan_op9_skip_static   = any_op9_skip_static_desc;
    scratch.plan_op9_even_odd      = any_op9_even_odd;
    scratch.plan_op9_all_even_odd  = all_op9_even_odd;
    scratch.plan_op9_all_wave_loop = all_op9_wave_loop;
    scratch.plan_op9_cmds_per_eng  = op9_cmds_per_eng;
    scratch.plan_mme_has_dyn_hbm   = (dyn_hbm_qman_cnt > 0u);
    scratch.plan_tpc_has_dyn_hbm   = (dyn_hbm_tpc_cnt > 0u || opts.tpc_rw_qman_hbm_va != 0ULL);

    out.op_count           = static_cast<uint32_t>(ops.size());
    out.tpc_op_count       = tpc_op_cnt;
    out.mme_op_count       = mme_op_cnt;
    out.wave_op9_count     = wave_op9_cnt;
    out.dyn_hbm_qman_count = dyn_hbm_qman_cnt;
    out.mme_rw_qman_hbm_va = (dyn_hbm_qman_cnt > 0u || opts.mme_rw_qman_hbm_va != 0ULL)
                                 ? opts.mme_rw_qman_hbm_va
                                 : 0ULL;
    out.dyn_hbm_tpc_count  = dyn_hbm_tpc_cnt;
    out.tpc_rw_qman_hbm_va = (dyn_hbm_tpc_cnt > 0u || opts.tpc_rw_qman_hbm_va != 0ULL)
                                 ? opts.tpc_rw_qman_hbm_va
                                 : 0ULL;
    out.barrier_count      = total_barriers;
    if (folded_boxes)
        std::fprintf(stderr, "[INLINE_BOX] ops=%u boxes=%llu saved_bytes=%llu\n", out.op_count,
                     static_cast<unsigned long long>(folded_boxes),
                     static_cast<unsigned long long>(folded_boxes * (opts.enable_qman_compaction ? 56u : 80u)));
    if (group_equal_waits && merged_waits)
        std::fprintf(stderr, "[GROUP_WAIT] ops=%u emitted=%u merged=%u\n",
                     out.op_count, emitted_waits, merged_waits);
    out.tpc_sob_rollovers  = tpc_sob_rollovers;
    out.mme_eb_emitted        = mme_eb_emitted_cnt;
    out.mme_eb_elided         = mme_eb_elided_cnt;
    out.mme_eb_deferred       = mme_eb_deferred_cnt;
    out.roce_inchain_ar_count = roce_inchain_cnt;
    out.in_chain_sob_reset    = opts.in_chain_sob_reset;
    out.used_sobs.assign(used_sobs.begin(), used_sobs.end());

    if (tpc_op_cnt > 0u) {
        finalize_tpc_swtc();
        if (!plan_tpc_group_img(out.tpc_stat_chunks, out.tpc_eng_off_chunks, out.tpc_single_static)) {
            if (err_msg) *err_msg = "Failed to build multi-chunk TPC static ECB for PreparedChain";
            return false;
        }
    }
    if (mme_op_cnt > 0u) {
        finalize_mme_swtc();
        if (!plan_mme_group_img(out.mme_stat_chunks, out.mme_eng_off_chunks, out.mme_single_static)) {
            if (err_msg) *err_msg = "Failed to build multi-chunk MME static ECB for PreparedChain";
            return false;
        }
        if (wave_op9_cnt > 0u && !any_op9_even_odd && n_mme == 2u && op9_cmds_per_eng[0] != op9_cmds_per_eng[1]) {
            if (err_msg) *err_msg = "Asymmetric op9 command count across MME engines 0 and 1";
            return false;
        }
    }
    return true;
}

void emit_compiled_tpc_image_to(uint8_t* dst, const ChainCompileScratch& scratch, bool non_temporal = false) noexcept {
    const uint32_t ne                = scratch.plan_n_tpc;
    const uint32_t max_ch            = scratch.plan_tpc_max_ch;
    const uint32_t per_eng_bytes     = scratch.plan_tpc_per_eng_bytes;
    const uint32_t payload_base      = scratch.plan_tpc_payload_base;
    const uint8_t  normal_addr_index = scratch.plan_tpc_has_dyn_hbm ? 0u : 1u;

    write_dyn_ecb_switch_cq_256(dst, non_temporal);
    if (scratch.plan_tpc_use_fast_steps) {
        // Stream static ECB headers from an L1-resident staging buffer when non_temporal is on
        // so cold 64 MiB ring writes avoid read-for-ownership (RFO) cache misses.
        alignas(64) uint8_t stat_stage[4096];
        const bool stage_hdr = non_temporal && (per_eng_bytes <= sizeof(stat_stage));
        for (uint32_t e = 0u; e < ne; ++e) {
            uint8_t* const eng_dst = dst + kEcbChunkBytes + static_cast<size_t>(e) * per_eng_bytes;
            if (stage_hdr) {
                write_tpc_static_ecb_fast(stat_stage, static_cast<uint8_t>(e), payload_base,
                                          scratch.plan_tpc_eng_priv_base[e], max_ch, scratch.tpc_fast_steps[e],
                                          normal_addr_index);
                copy_to_ecb_dst(eng_dst, stat_stage, per_eng_bytes, true);
            } else {
                write_tpc_static_ecb_fast(eng_dst, static_cast<uint8_t>(e), payload_base,
                                          scratch.plan_tpc_eng_priv_base[e], max_ch, scratch.tpc_fast_steps[e],
                                          normal_addr_index);
            }
        }
        const size_t shared_sz = scratch.shared_tpc_blob.size();
        if (shared_sz > 0u) {
            copy_to_ecb_dst(dst + payload_base, scratch.shared_tpc_blob.data(), shared_sz, non_temporal);
        }
        for (uint32_t e = 0u; e < ne; ++e) {
            const size_t psz = scratch.tpc_priv_bytes[e].size();
            if (psz > 0u) {
                copy_to_ecb_dst(dst + static_cast<size_t>(payload_base) + scratch.plan_tpc_eng_priv_base[e],
                                scratch.tpc_priv_bytes[e].data(), psz, non_temporal);
            }
        }
    } else if (scratch.plan_tpc_use_steps) {
        for (size_t si = 0u; si < scratch.shared_tpc_spans.size(); ++si) {
            const auto& sp = scratch.shared_tpc_spans[si];
            const size_t base = static_cast<size_t>(payload_base) + scratch.shared_rel_off[si];
            copy_to_ecb_dst(dst + base, scratch.shared_tpc_blob.data() + sp.offset, sp.length, non_temporal);
            zero_pad_gap(dst, base + sp.length, static_cast<size_t>(align_up_u64(base + sp.length, 64ULL)));
        }
        for (uint32_t e = 0u; e < ne; ++e) {
            const auto& ch = scratch.tpc_delta_chunks[e];
            write_tpc_static_ecb_direct(dst + kEcbChunkBytes + static_cast<size_t>(e) * per_eng_bytes,
                                        static_cast<uint8_t>(e), payload_base, max_ch, ch, normal_addr_index);
            const uint8_t* pb_ptr = scratch.tpc_priv_bytes[e].data();
            for (const auto& c : ch) {
                if (!c.is_shared && !c.is_dyn_hbm) {
                    const size_t base = static_cast<size_t>(payload_base) + c.rel_off;
                    copy_to_ecb_dst(dst + base, pb_ptr + c.src_off, c.len, non_temporal);
                    zero_pad_gap(dst, base + c.len, static_cast<size_t>(align_up_u64(base + c.len, 64ULL)));
                }
            }
        }
    } else {
        for (uint32_t e = 0u; e < ne; ++e) {
            const auto& ch = scratch.tpc_plain_chunks[e];
            write_tpc_static_ecb_direct(dst + kEcbChunkBytes + static_cast<size_t>(e) * per_eng_bytes,
                                        static_cast<uint8_t>(e), payload_base, max_ch, ch, normal_addr_index);
            const uint8_t* st_ptr = scratch.tpc_streams[e].data();
            for (const auto& c : ch) {
                const size_t base = static_cast<size_t>(payload_base) + c.rel_off;
                copy_to_ecb_dst(dst + base, st_ptr + c.src_off, c.len, non_temporal);
                zero_pad_gap(dst, base + c.len, static_cast<size_t>(align_up_u64(base + c.len, 64ULL)));
            }
        }
    }
    zero_pad_gap_nt(dst, static_cast<size_t>(payload_base) + scratch.plan_tpc_cur_rel, scratch.plan_tpc_total_bytes, non_temporal);
    finish_ecb_stream_stores(non_temporal);
}

void emit_compiled_mme_image_to(uint8_t* dst, const ChainCompileScratch& scratch, bool non_temporal = false) noexcept {
    const uint32_t ne            = scratch.plan_n_mme;
    const uint32_t max_ch        = scratch.plan_mme_max_ch;
    const uint32_t per_eng_bytes = scratch.plan_mme_per_eng_bytes;
    const uint32_t payload_base      = scratch.plan_mme_payload_base;
    const uint8_t  normal_addr_index = scratch.plan_mme_has_dyn_hbm ? 0u : 1u;

    write_dyn_ecb_switch_cq_256(dst, non_temporal);
    alignas(64) uint8_t stat_stage[4096];
    const bool stage_hdr = non_temporal && (per_eng_bytes <= sizeof(stat_stage));
    for (uint32_t e = 0u; e < ne; ++e) {
        const auto& items = scratch.mme_emit_items[e];
        uint8_t* const eng_dst = dst + kEcbChunkBytes + static_cast<size_t>(e) * per_eng_bytes;
        if (stage_hdr) {
            write_mme_static_ecb_direct(stat_stage, e, payload_base, max_ch, items, normal_addr_index);
            copy_to_ecb_dst(eng_dst, stat_stage, per_eng_bytes, true);
        } else {
            write_mme_static_ecb_direct(eng_dst, e, payload_base, max_ch, items, normal_addr_index);
        }
        const uint8_t* mb_ptr = scratch.mme_priv_bytes[e].data();
        for (const auto& ei : items) {
            if (!ei.is_op9 && !ei.is_dyn_hbm) {
                const size_t base = static_cast<size_t>(payload_base) + ei.rel_off;
                copy_to_ecb_dst(dst + base, mb_ptr + ei.src_off, ei.len, non_temporal);
                zero_pad_gap_nt(dst, base + ei.len, static_cast<size_t>(align_up_u64(base + ei.len, 64ULL)), non_temporal);
            }
        }
    }
    zero_pad_gap_nt(dst, static_cast<size_t>(payload_base) + scratch.plan_mme_cur_rel, scratch.plan_mme_total_bytes, non_temporal);
    finish_ecb_stream_stores(non_temporal);
}

bool finalize_pending_op9_sob_patches(ChainCompileScratch& scratch,
                                      CompiledChainImages& out,
                                      std::string* err_msg) {
    if (scratch.pending_op9_sob_patches.empty()) return true;
    std::vector<ChainCompileScratch::PendingOp9SobPatch> patches;
    patches.swap(scratch.pending_op9_sob_patches);
    for (const auto& p : patches) {
        if (!p.fn(p.sob_dcore, p.sob_id, p.sob_target, p.wait_sob)) {
            if (err_msg) *err_msg = "kWaveMmeOp9 patch_ctrl_sob callback failed at op " + std::to_string(p.op_index);
            reset_compiled_chain_images(out);
            return false;
        }
    }
    return true;
}

bool compile_chain_images_with_scratch(const std::vector<ChainOpSpec>& ops,
                                       const ChainSyncConfig& sync_cfg,
                                       const ChainBuildOptions& opts,
                                       CompiledChainImages& out,
                                       ChainCompileScratch& scratch,
                                       std::string* err_msg,
                                       bool fast_broadcast = false) {
    if (!compile_chain_stage1(ops, sync_cfg, opts, out, scratch, fast_broadcast, err_msg)) {
        return false;
    }
    if (out.tpc_op_count > 0u) {
        out.tpc_img.resize(scratch.plan_tpc_total_bytes);
        emit_compiled_tpc_image_to(out.tpc_img.data(), scratch);
        if (!scratch.pending_roce_ar_bindings.empty()) {
            auto translate_tpc0_src_off = [&](size_t src_off, uint32_t& out_img_off) -> bool {
                const uint32_t payload_base = scratch.plan_tpc_payload_base;
                if (scratch.plan_tpc_use_fast_steps) {
                    const uint64_t off64 = static_cast<uint64_t>(payload_base) +
                                           static_cast<uint64_t>(scratch.plan_tpc_eng_priv_base[0]) +
                                           static_cast<uint64_t>(src_off);
                    if (off64 >= out.tpc_img.size() || off64 > 0xFFFFFFFFULL) return false;
                    out_img_off = static_cast<uint32_t>(off64);
                    return true;
                }
                if (scratch.plan_tpc_use_steps) {
                    for (const auto& c : scratch.tpc_delta_chunks[0]) {
                        if (!c.is_shared && !c.is_dyn_hbm &&
                            src_off >= c.src_off && src_off < c.src_off + c.len) {
                            const uint64_t off64 = static_cast<uint64_t>(payload_base) +
                                                   static_cast<uint64_t>(c.rel_off) +
                                                   static_cast<uint64_t>(src_off - c.src_off);
                            if (off64 >= out.tpc_img.size() || off64 > 0xFFFFFFFFULL) return false;
                            out_img_off = static_cast<uint32_t>(off64);
                            return true;
                        }
                    }
                    return false;
                }
                for (const auto& c : scratch.tpc_plain_chunks[0]) {
                    if (src_off >= c.src_off && src_off < c.src_off + c.len) {
                        const uint64_t off64 = static_cast<uint64_t>(payload_base) +
                                               static_cast<uint64_t>(c.rel_off) +
                                               static_cast<uint64_t>(src_off - c.src_off);
                        if (off64 >= out.tpc_img.size() || off64 > 0xFFFFFFFFULL) return false;
                        out_img_off = static_cast<uint32_t>(off64);
                        return true;
                    }
                }
                return false;
            };
            out.roce_inchain_ar_bindings.clear();
            out.roce_inchain_ar_bindings.reserve(scratch.pending_roce_ar_bindings.size());
            for (const auto& pb : scratch.pending_roce_ar_bindings) {
                CompiledRoceInChainArBinding cb{};
                cb.ar_index          = pb.ar_index;
                cb.num_doorbells     = pb.num_doorbells;
                cb.wait_target       = pb.wait_target;
                cb.initial_rx_sob_id = pb.rx_sob_id;
                for (uint32_t di = 0u; di < pb.num_doorbells; ++di) {
                    uint32_t img_off = 0u;
                    if (!translate_tpc0_src_off(pb.dw0_src_off[di], img_off) ||
                        static_cast<size_t>(img_off) + 32u > out.tpc_img.size()) {
                        if (err_msg) *err_msg = "kRoceInChainAr dw0 offset translation failed";
                        reset_compiled_chain_images(out);
                        return false;
                    }
                    QmanPacketMsgLong p0{}, p1{};
                    std::memcpy(&p0, out.tpc_img.data() + img_off, sizeof(p0));
                    std::memcpy(&p1, out.tpc_img.data() + img_off + 16u, sizeof(p1));
                    const uint32_t expect_dw0 = pb.dw0_sentinel | (di & 0xFFu);
                    if (p0.opcode != kQmanMsgLong || p0.value != expect_dw0 || p0.addr != pb.db_fifo_lbw64[di] ||
                        p0.weakly_ordered != 0u || p0.msg_barrier != 1u ||
                        p1.opcode != kQmanMsgLong || p1.value != pb.db_dw1[di] ||
                        p1.addr != pb.db_fifo_lbw64[di] + 4ULL || p1.weakly_ordered != 0u || p1.msg_barrier != 1u) {
                        if (err_msg) *err_msg = "kRoceInChainAr doorbell MSG_LONG verification mismatch";
                        reset_compiled_chain_images(out);
                        return false;
                    }
                    cb.dw0_value_offsets[di] = img_off;
                }
                if (!translate_tpc0_src_off(pb.mon_arm_src_off, cb.mon_arm_value_offset) ||
                    static_cast<size_t>(cb.mon_arm_value_offset) + 24u > out.tpc_img.size()) {
                    if (err_msg) *err_msg = "kRoceInChainAr MON_ARM offset translation failed";
                    reset_compiled_chain_images(out);
                    return false;
                }
                QmanPacketMsgLong arm_pkt{};
                QmanPacketFence   fence_pkt{};
                std::memcpy(&arm_pkt, out.tpc_img.data() + cb.mon_arm_value_offset, sizeof(arm_pkt));
                std::memcpy(&fence_pkt, out.tpc_img.data() + cb.mon_arm_value_offset + 16u, sizeof(fence_pkt));
                const uint32_t expect_arm = make_g2_mon_arm(pb.rx_sob_id, pb.wait_target, false);
                if (arm_pkt.opcode != kQmanMsgLong || arm_pkt.addr != pb.mon_arm_addr ||
                    arm_pkt.value != expect_arm ||
                    fence_pkt.opcode != kQmanFence || fence_pkt.id != kG2ChainQmanFenceId ||
                    fence_pkt.target_val != 1u || fence_pkt.dec_val != 1u) {
                    if (err_msg) *err_msg = "kRoceInChainAr MON_ARM+FENCE3 verification mismatch";
                    reset_compiled_chain_images(out);
                    return false;
                }
                if (!translate_tpc0_src_off(pb.sob_reset_src_off, cb.sob_reset_addr_offset) ||
                    cb.sob_reset_addr_offset < 8u ||
                    static_cast<size_t>(cb.sob_reset_addr_offset) + 8u > out.tpc_img.size()) {
                    if (err_msg) *err_msg = "kRoceInChainAr SOB reset offset translation failed";
                    reset_compiled_chain_images(out);
                    return false;
                }
                QmanPacketMsgLong rst_pkt{};
                std::memcpy(&rst_pkt, out.tpc_img.data() + cb.sob_reset_addr_offset - 8u, sizeof(rst_pkt));
                if (rst_pkt.opcode != kQmanMsgLong || rst_pkt.value != 0u || rst_pkt.addr != pb.rx_sob_addr) {
                    if (err_msg) *err_msg = "kRoceInChainAr SOB reset verification mismatch";
                    reset_compiled_chain_images(out);
                    return false;
                }
                out.roce_inchain_ar_bindings.push_back(cb);
            }
        }
    }
    if (out.mme_op_count > 0u) {
        out.mme_img.resize(scratch.plan_mme_total_bytes);
        emit_compiled_mme_image_to(out.mme_img.data(), scratch);
        if (out.wave_op9_count > 0u) {
            if (!verify_chain_mme_op9_ecb_image_per_eng(
                    out.mme_img, out.mme_stat_chunks, out.mme_eng_off_chunks,
                    scratch.plan_n_mme, scratch.plan_op9_cmds_per_eng, scratch.plan_op9_abi_ver, err_msg,
                    scratch.plan_op9_skip_static, scratch.plan_op9_all_even_odd, scratch.plan_op9_all_wave_loop,
                    out.dyn_hbm_qman_count > 0u)) {
                return false;
            }
        }
    }
    return finalize_pending_op9_sob_patches(scratch, out, err_msg);
}

} // namespace

void set_next_temp_chain_pdma_wait(DirectScalCard* card, uint64_t* io_h2d_target, double timeout_ms) noexcept {
    g_pending_temp_pdma_wait.card       = card;
    g_pending_temp_pdma_wait.io_target  = io_h2d_target;
    g_pending_temp_pdma_wait.timeout_ms = timeout_ms;
}

bool validate_dyn_hbm_qman_va(uint64_t dev_va,
                              std::string* err_msg,
                              uint64_t host_ecb_va,
                              uint64_t host_ecb_bytes,
                              uint64_t host_scratch_va,
                              uint64_t host_scratch_bytes) {
    if (dev_va == 0ULL) {
        if (err_msg) *err_msg = "mme_rw_qman_hbm_va must be non-zero for kDynHbmQmanMme";
        return false;
    }
    if (dev_va >= kG2HostVaSpaceStart && dev_va < kG2HostVaSpaceEnd) {
        if (err_msg) {
            *err_msg = "mme_rw_qman_hbm_va lies in host_shared/PCIe VA range (forbidden: TPC writes to host RAM trigger VT-d DMAR faults)";
        }
        return false;
    }
    if ((host_ecb_bytes > 0ULL && dev_va >= host_ecb_va && dev_va - host_ecb_va < host_ecb_bytes) ||
        (host_scratch_bytes > 0ULL && dev_va >= host_scratch_va && dev_va - host_scratch_va < host_scratch_bytes)) {
        if (err_msg) *err_msg = "mme_rw_qman_hbm_va overlaps host_shared pool buffer (forbidden)";
        return false;
    }
    if (dev_va < kG2HbmVaSpaceStart || dev_va >= kG2HbmVaSpaceEnd) {
        if (err_msg) {
            *err_msg = "mme_rw_qman_hbm_va is outside Gaudi 2 device HBM VA range [0x1001000000000000, 0x1002000000000000)";
        }
        return false;
    }
    if ((dev_va & (kDynHbmQmanOffsetAlignBytes - 1u)) != 0ULL) {
        if (err_msg) *err_msg = "mme_rw_qman_hbm_va must be 256-byte aligned";
        return false;
    }
    return true;
}

bool validate_dyn_hbm_qman_pair(uint64_t mme_exec_dev_va,
                                uint64_t mme_rw_qman_hbm_va,
                                std::string* err_msg,
                                uint64_t host_ecb_va,
                                uint64_t host_ecb_bytes,
                                uint64_t host_scratch_va,
                                uint64_t host_scratch_bytes) {
    if (!validate_dyn_hbm_qman_va(mme_rw_qman_hbm_va, err_msg,
                                  host_ecb_va, host_ecb_bytes, host_scratch_va, host_scratch_bytes)) {
        return false;
    }
    if (!is_valid_g2_hbm_qman_va(mme_exec_dev_va)) {
        if (err_msg) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "mme_exec_dev_va=0x%016llx must be a 256B-aligned Gaudi 2 device HBM VA when "
                          "kDynHbmQmanMme is active (host RAM / HostEcbArena forbidden)",
                          static_cast<unsigned long long>(mme_exec_dev_va));
            *err_msg = buf;
        }
        return false;
    }
    const uint32_t hi0 = static_cast<uint32_t>(mme_exec_dev_va >> 32u);
    const uint32_t hi1 = static_cast<uint32_t>(mme_rw_qman_hbm_va >> 32u);
    if (hi0 != hi1) {
        if (err_msg) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "kDynHbmQmanMme CQ_PTR_HI_4 mismatch: (mme_exec_dev_va>>32)=0x%08x != "
                          "(mme_rw_qman_hbm_va>>32)=0x%08x (both must reside in hbm_shared)",
                          hi0, hi1);
            *err_msg = buf;
        }
        return false;
    }
    return true;
}

bool compile_chain_images(const std::vector<ChainOpSpec>& ops,
                          const ChainSyncConfig& sync_cfg,
                          const ChainBuildOptions& opts,
                          CompiledChainImages& out,
                          std::string* err_msg) {
    thread_local ChainCompileScratch scratch;
    return compile_chain_images_with_scratch(ops, sync_cfg, opts, out, scratch, err_msg);
}

bool build_prepared_chain_single_ccb(const PreparedChain& ch,
                                     uint8_t cg_index,
                                     uint16_t barrier_target_all,
                                     uint32_t cmd_align,
                                     CommandStreamBuilder& out_ccb,
                                     std::string* err_msg) {
    out_ccb.clear();
    if (!ch.valid()) {
        if (err_msg) *err_msg = "build_prepared_chain_single_ccb: PreparedChain is invalid";
        return false;
    }
    if (!ch.in_chain_sob_reset) {
        if (err_msg) *err_msg = "build_prepared_chain_single_ccb: requires in_chain_sob_reset=true";
        return false;
    }
    if (barrier_target_all == 0u || barrier_target_all > 0x3FFFu) {
        if (err_msg) *err_msg = "build_prepared_chain_single_ccb: barrier_target_all out of 14-bit range";
        return false;
    }
    if (ch.dyn_hbm_qman_count > 0u && !ch.has_mme()) {
        if (err_msg) *err_msg = "build_prepared_chain_single_ccb: dyn_hbm_qman_count > 0 requires valid MME image";
        return false;
    }
    if ((ch.dyn_hbm_qman_count > 0u || ch.mme_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, err_msg)) {
        return false;
    }
    if (ch.dyn_hbm_tpc_count > 0u && !ch.has_tpc()) {
        if (err_msg) *err_msg = "build_prepared_chain_single_ccb: dyn_hbm_tpc_count > 0 requires valid TPC image";
        return false;
    }
    if ((ch.dyn_hbm_tpc_count > 0u || ch.tpc_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_pair(ch.tpc_exec_dev_va, ch.tpc_rw_qman_hbm_va, err_msg)) {
        return false;
    }
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    out_ccb.set_command_alignment(cmd_align);
    out_ccb.emit_alloc_barrier_v2(cg_index, barrier_target_all, all_grps, 4u, true, true, 1u);
    if (ch.has_tpc()) {
        const uint8_t grp = kScalGroupTpc;
        if (ch.tpc_rw_qman_hbm_va != 0ULL) {
            out_ccb.emit_update_recipe_base_pair(ch.tpc_exec_dev_va, ch.tpc_rw_qman_hbm_va, &grp, 1u);
        } else {
            out_ccb.emit_update_recipe_base0(ch.tpc_exec_dev_va, &grp, 1u);
        }
        out_ccb.emit_dispatch_ecb_v3(grp, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                     ch.tpc_single_static, /*single_dynamic=*/true, ch.tpc_eng_off_chunks);
    }
    if (ch.has_mme()) {
        const uint8_t grp = kScalGroupMme;
        if (ch.mme_rw_qman_hbm_va != 0ULL) {
            out_ccb.emit_update_recipe_base_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, &grp, 1u);
        } else {
            out_ccb.emit_update_recipe_base0(ch.mme_exec_dev_va, &grp, 1u);
        }
        out_ccb.emit_dispatch_ecb_v3(grp, ch.mme_dyn_core_addr, ch.mme_stat_chunks,
                                     ch.mme_single_static, /*single_dynamic=*/true, ch.mme_eng_off_chunks);
    }
    out_ccb.emit_dispatch_barrier(all_grps, 4u);
    out_ccb.pad_to_256();
    if (out_ccb.has_error()) {
        if (err_msg) *err_msg = "build_prepared_chain_single_ccb: CommandStreamBuilder error";
        return false;
    }
    return true;
}

bool DirectScalCard::get_chain_sync_config(ChainSyncConfig& out, std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (!ensure_chain_sync_ready(err_msg)) return false;
    out                  = ChainSyncConfig{};
    out.sm_index         = chain_sync_.sm_index;
    out.sm_base_addr     = chain_sync_.sm_base_addr;
    out.num_tpc          = chain_sync_.num_tpc;
    out.num_mme          = chain_sync_.num_mme;
    out.tpc_sink_sob_lbw = tpc_sink_sob_lbw_;
    for (uint32_t k = 0u; k < ChainSyncState::kNumTpcSobs; ++k) out.tpc_sobs[k] = chain_sync_.tpc_sobs[k];
    for (uint32_t k = 0u; k < ChainSyncState::kNumMmeSobs; ++k) out.mme_sobs[k] = chain_sync_.mme_sobs[k];
    for (uint32_t i = 0u; i < chain_sync_.num_tpc && i < 24u; ++i) out.mon_tpc[i] = chain_sync_.mon_tpc[i];
    for (uint32_t j = 0u; j < chain_sync_.num_mme && j < 2u; ++j) out.mon_mme[j] = chain_sync_.mon_mme[j];
    return true;
}

bool DirectScalCard::compile_chain_images(const std::vector<ChainOpSpec>& ops,
                                          const ChainBuildOptions& opts,
                                          CompiledChainImages& out,
                                          std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (ops.empty()) {
        if (err_msg) *err_msg = "compile_chain_images requires at least one ChainOpSpec";
        return false;
    }
    if (!ensure_chain_sync_ready(err_msg)) return false;

    ChainSyncConfig sync_cfg{};
    if (!get_chain_sync_config(sync_cfg, err_msg)) return false;

#ifdef BANZ_DEVICE_TIMELINE
    DeviceTimelineArmScope timeline_scope(*this, ops, err_msg);
#endif
    if (!compile_scratch_) compile_scratch_.reset(new ChainCompileScratch());
    if (!compile_chain_images_with_scratch(ops, sync_cfg, opts, out, *compile_scratch_, err_msg)) {
        return false;
    }
#ifdef BANZ_DEVICE_TIMELINE
    timeline_scope.commit();
#endif
    return true;
}

bool DirectScalCard::prepare_chain(const std::vector<ChainOpSpec>& ops,
                                   PreparedChain& out,
                                   const ChainBuildOptions& opts,
                                   std::string* err_msg) {
    free_prepared_chain(out);
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (ops.empty()) {
        if (err_msg) *err_msg = "prepare_chain requires at least one ChainOpSpec";
        return false;
    }
    if (!compile_chain_images(ops, opts, temp_compiled_, err_msg)) {
        return false;
    }
    const CompiledChainImages& compiled = temp_compiled_;
    if ((compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_va(compiled.mme_rw_qman_hbm_va, err_msg,
                                  ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        return false;
    }
    if ((compiled.dyn_hbm_tpc_count > 0u || compiled.tpc_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_va(compiled.tpc_rw_qman_hbm_va, err_msg,
                                  ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        return false;
    }

    out.owner_scal         = scal_;
    out.owner_instance_id  = scal_instance_id_;
    out.kernel_epoch       = kernel_epoch_;
    out.op_count           = compiled.op_count;
    out.tpc_op_count       = compiled.tpc_op_count;
    out.mme_op_count       = compiled.mme_op_count;
    out.wave_op9_count     = compiled.wave_op9_count;
    out.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
    out.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
    out.dyn_hbm_tpc_count  = compiled.dyn_hbm_tpc_count;
    out.tpc_rw_qman_hbm_va = compiled.tpc_rw_qman_hbm_va;
    out.barrier_count      = compiled.barrier_count;
    out.mme_eb_emitted     = compiled.mme_eb_emitted;
    out.mme_eb_elided      = compiled.mme_eb_elided;
    out.mme_eb_deferred    = compiled.mme_eb_deferred;
    out.in_chain_sob_reset = compiled.in_chain_sob_reset;
    out.used_sobs          = compiled.used_sobs;

    if (compiled.tpc_op_count > 0u) {
        const bool need_hbm_tpc = (compiled.dyn_hbm_tpc_count > 0u || compiled.tpc_rw_qman_hbm_va != 0ULL);
        out.tpc_stat_chunks    = compiled.tpc_stat_chunks;
        out.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        out.tpc_single_static  = compiled.tpc_single_static;
        if (!stage_chain_image(compiled.tpc_img, out.tpc_scal_buf, out.tpc_slab_block, out.tpc_exec_dev_va,
                               out.tpc_dyn_core_addr, err_msg,
                               need_hbm_tpc ? 0ULL : opts.min_hbm_slab_free_bytes,
                               /*allow_host_spill=*/!need_hbm_tpc)) {
            free_prepared_chain(out);
            return false;
        }
        out.tpc_image_bytes = static_cast<uint32_t>(compiled.tpc_img.size());
        if (need_hbm_tpc &&
            !validate_dyn_hbm_qman_pair(out.tpc_exec_dev_va, out.tpc_rw_qman_hbm_va, err_msg,
                                        ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
            free_prepared_chain(out);
            return false;
        }
    }
    if (compiled.mme_op_count > 0u) {
        const bool need_hbm_mme = (compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL);
        out.mme_stat_chunks    = compiled.mme_stat_chunks;
        out.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        out.mme_single_static  = compiled.mme_single_static;
        if (!stage_chain_image(compiled.mme_img, out.mme_scal_buf, out.mme_slab_block, out.mme_exec_dev_va,
                               out.mme_dyn_core_addr, err_msg,
                               need_hbm_mme ? 0ULL : opts.min_hbm_slab_free_bytes,
                               /*allow_host_spill=*/!need_hbm_mme)) {
            free_prepared_chain(out);
            return false;
        }
        out.mme_image_bytes = static_cast<uint32_t>(compiled.mme_img.size());
        if (need_hbm_mme &&
            !validate_dyn_hbm_qman_pair(out.mme_exec_dev_va, out.mme_rw_qman_hbm_va, err_msg,
                                        ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
            free_prepared_chain(out);
            return false;
        }
    }
    return true;
}

void DirectScalCard::free_prepared_chain(PreparedChain& ch) noexcept {
    if (ch.owner_scal != nullptr && ch.owner_scal == scal_ &&
        ch.owner_instance_id != 0ULL && ch.owner_instance_id == scal_instance_id_) {
        release_chain_image(ch.tpc_scal_buf, ch.tpc_slab_block);
        release_chain_image(ch.mme_scal_buf, ch.mme_slab_block);
    }
    ch = PreparedChain{};
}

bool DirectScalCard::alloc_hbm_shared_qman(size_t bytes,
                                           void*& out_scal_buf,
                                           ChainSlabAllocator::Block& out_slab_blk,
                                           uint64_t& out_dev_va,
                                           uint32_t& out_core_addr,
                                           std::string* err_msg) {
    out_scal_buf  = nullptr;
    out_slab_blk  = {};
    out_dev_va    = 0ULL;
    out_core_addr = 0u;
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || !hbm_shared_pool_) {
        if (err_msg) *err_msg = "alloc_hbm_shared_qman requires an open DirectScalCard with hbm_shared pool";
        return false;
    }
    const uint64_t aligned_bytes = align_up_u64(
        std::max<uint64_t>(static_cast<uint64_t>(bytes), kDynHbmQmanOffsetAlignBytes),
        kDynHbmQmanOffsetAlignBytes);
    // Over-allocate by 256 B so even a 128B-aligned SCAL or chain_slab block can be bumped to 256B alignment.
    const uint64_t alloc_bytes = aligned_bytes + kDynHbmQmanOffsetAlignBytes;
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);

    void* buf = nullptr;
    if (fn_alloc_buf && fn_alloc_buf(hbm_shared_pool_, alloc_bytes, &buf) == 0 && buf) {
        ScalBufferInfoAbi info{};
        if (fn_buf_info(buf, &info) != 0 || info.device_address == 0ULL) {
            fn_free_buf(buf);
            if (err_msg) *err_msg = "alloc_hbm_shared_qman: scal_buffer_get_info failed";
            return false;
        }
        const uint64_t va  = align_up_u64(info.device_address, kDynHbmQmanOffsetAlignBytes);
        const uint64_t pad = va - info.device_address;
        if (!validate_dyn_hbm_qman_va(va, err_msg, ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
            fn_free_buf(buf);
            return false;
        }
        out_scal_buf  = buf;
        out_dev_va    = va;
        out_core_addr = info.core_address + static_cast<uint32_t>(pad);
        return true;
    }

    const ChainSlabAllocator::Block blk = chain_slab_.allocate(alloc_bytes);
    if (!blk.valid()) {
        if (err_msg) *err_msg = "alloc_hbm_shared_qman: hbm_shared_pool_ and chain_slab_ exhausted";
        return false;
    }
    const uint64_t raw_va = chain_slab_.dev_va(blk);
    const uint32_t raw_ca = chain_slab_.core_addr(blk);
    const uint64_t va     = align_up_u64(raw_va, kDynHbmQmanOffsetAlignBytes);
    const uint64_t pad    = va - raw_va;
    if (!validate_dyn_hbm_qman_va(va, err_msg, ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        (void)chain_slab_.release(blk);
        return false;
    }
    out_slab_blk  = blk;
    out_dev_va    = va;
    out_core_addr = raw_ca + static_cast<uint32_t>(pad);
    return true;
}

void DirectScalCard::free_hbm_shared_qman(void*& scal_buf, ChainSlabAllocator::Block& slab_blk) noexcept {
    if (is_open()) {
        release_chain_image(scal_buf, slab_blk);
    }
    scal_buf = nullptr;
    slab_blk = {};
}

bool DirectScalCard::stage_hbm_mme_chain_image(const std::vector<uint8_t>& mme_img,
                                               PreparedChain& out,
                                               std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (mme_img.empty()) {
        if (err_msg) *err_msg = "stage_hbm_mme_chain_image requires non-empty MME image";
        return false;
    }
    if (out.mme_scal_buf != nullptr || out.mme_slab_block.valid()) {
        release_chain_image(out.mme_scal_buf, out.mme_slab_block);
        out.mme_scal_buf   = nullptr;
        out.mme_slab_block = {};
    }
    if (!stage_chain_image(mme_img, out.mme_scal_buf, out.mme_slab_block, out.mme_exec_dev_va,
                           out.mme_dyn_core_addr, err_msg, /*min_hbm_slab_free_bytes=*/0ULL,
                           /*allow_host_spill=*/false)) {
        return false;
    }
    out.owner_scal        = scal_;
    out.owner_instance_id = scal_instance_id_;
    out.mme_image_bytes   = static_cast<uint32_t>(mme_img.size());
    if ((out.dyn_hbm_qman_count > 0u || out.mme_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_pair(out.mme_exec_dev_va, out.mme_rw_qman_hbm_va, err_msg,
                                    ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        release_chain_image(out.mme_scal_buf, out.mme_slab_block);
        out.mme_scal_buf      = nullptr;
        out.mme_slab_block    = {};
        out.mme_exec_dev_va   = 0ULL;
        out.mme_dyn_core_addr = 0u;
        out.mme_image_bytes   = 0u;
        return false;
    }
    return true;
}

bool DirectScalCard::stage_hbm_tpc_chain_image(const std::vector<uint8_t>& tpc_img,
                                               PreparedChain& out,
                                               std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (tpc_img.empty()) {
        if (err_msg) *err_msg = "stage_hbm_tpc_chain_image requires non-empty TPC image";
        return false;
    }
    if (out.tpc_scal_buf != nullptr || out.tpc_slab_block.valid()) {
        release_chain_image(out.tpc_scal_buf, out.tpc_slab_block);
        out.tpc_scal_buf   = nullptr;
        out.tpc_slab_block = {};
    }
    if (!stage_chain_image(tpc_img, out.tpc_scal_buf, out.tpc_slab_block, out.tpc_exec_dev_va,
                           out.tpc_dyn_core_addr, err_msg, /*min_hbm_slab_free_bytes=*/0ULL,
                           /*allow_host_spill=*/false)) {
        return false;
    }
    out.owner_scal        = scal_;
    out.owner_instance_id = scal_instance_id_;
    out.tpc_image_bytes   = static_cast<uint32_t>(tpc_img.size());
    if ((out.dyn_hbm_tpc_count > 0u || out.tpc_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_pair(out.tpc_exec_dev_va, out.tpc_rw_qman_hbm_va, err_msg,
                                    ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        release_chain_image(out.tpc_scal_buf, out.tpc_slab_block);
        out.tpc_scal_buf      = nullptr;
        out.tpc_slab_block    = {};
        out.tpc_exec_dev_va   = 0ULL;
        out.tpc_dyn_core_addr = 0u;
        out.tpc_image_bytes   = 0u;
        return false;
    }
    return true;
}

// A chain image goes to a chain slab first (no SCAL call), else to hbm_shared, else spills to host_shared
// (preventing mass LRU eviction thrashing when multi-bucket working sets exceed 200 MiB hbm_shared).
// When `allow_host_spill == false`, staging is strictly pinned to `hbm_shared` with 256B alignment.
bool DirectScalCard::stage_chain_image(const std::vector<uint8_t>& img, void*& out_buf,
                                       ChainSlabAllocator::Block& out_block, uint64_t& out_va, uint32_t& out_ca,
                                       std::string* err_msg, uint64_t min_hbm_slab_free_bytes,
                                       bool allow_host_spill) {
    bool slab_active = false;
    bool defer_slab_for_host = false;
    if (hbm_shared_pool_) {
        const auto st = chain_slab_.stats();
        slab_active = (st.slab_bytes > 0ULL);
        const uint64_t free_b = st.slab_bytes > st.used_bytes ? (st.slab_bytes - st.used_bytes) : 0ULL;
        if (allow_host_spill && slab_active && min_hbm_slab_free_bytes > 0ULL && host_pool_ != nullptr &&
            free_b < min_hbm_slab_free_bytes + img.size()) {
            defer_slab_for_host = true;
        } else {
            const SlabStage slab = stage_chain_image_in_slab(img, out_block, out_va, out_ca, err_msg,
                                                             /*require_256b_align=*/!allow_host_spill);
            if (slab != SlabStage::kNoRoom) return slab == SlabStage::kPlaced;
        }
    }
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    const size_t hbm_alloc_sz = allow_host_spill ? img.size() : (img.size() + kDynHbmQmanOffsetAlignBytes);
    void* buf    = nullptr;
    bool  in_hbm = false;
    if (!slab_active && !defer_slab_for_host && hbm_shared_pool_ &&
        fn_alloc_buf(hbm_shared_pool_, hbm_alloc_sz, &buf) == 0 && buf) {
        in_hbm = true;
    }
    if (!buf && allow_host_spill && host_pool_) {
        static const bool host_spill = []() noexcept {
            const char* v = std::getenv("BANZ_CHAIN_HOST_SPILL");
            return v == nullptr || v[0] != '0';
        }();
        if ((host_spill || defer_slab_for_host) && fn_alloc_buf(host_pool_, img.size(), &buf) == 0 && buf) {
            in_hbm = false;
            static std::atomic<uint64_t> spill_cnt{0ULL};
            const uint64_t sc = spill_cnt.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
            if (sc == 1ULL || ((sc & (sc - 1ULL)) == 0ULL && sc >= 256ULL)) {
                std::fprintf(stderr, "[INFO] chain_host_spill: spilled=%llu (img=%zu B)\n",
                             static_cast<unsigned long long>(sc), img.size());
            }
        }
    }
    if (!buf && defer_slab_for_host && hbm_shared_pool_) {
        const SlabStage slab = stage_chain_image_in_slab(img, out_block, out_va, out_ca, err_msg,
                                                         /*require_256b_align=*/!allow_host_spill);
        if (slab != SlabStage::kNoRoom) return slab == SlabStage::kPlaced;
    }
    if (!buf && slab_active && hbm_shared_pool_ && fn_alloc_buf(hbm_shared_pool_, hbm_alloc_sz, &buf) == 0 && buf) {
        in_hbm = true;
    }
    if (!buf) {
        void* pool = hbm_shared_pool_ ? hbm_shared_pool_ : (allow_host_spill ? host_pool_ : nullptr);
        const size_t retry_sz = (pool == hbm_shared_pool_) ? hbm_alloc_sz : img.size();
        if (pool != nullptr && trim_launch_buffers() > 0ULL && fn_alloc_buf(pool, retry_sz, &buf) == 0 && buf) {
            in_hbm = (pool == hbm_shared_pool_);
        } else {
            if (err_msg) {
                *err_msg = allow_host_spill
                               ? "scal_allocate_buffer(PreparedChain) failed"
                               : "scal_allocate_buffer(PreparedChain hbm_shared, host spill forbidden) failed";
            }
            return false;
        }
    }
    ScalBufferInfoAbi info{};
    if (fn_buf_info(buf, &info) != 0 || info.device_address == 0ULL) {
        fn_free_buf(buf);
        if (err_msg) *err_msg = "scal_buffer_get_info(PreparedChain) failed";
        return false;
    }
    const uint64_t stage_va = (in_hbm && !allow_host_spill)
                                  ? align_up_u64(info.device_address, kDynHbmQmanOffsetAlignBytes)
                                  : info.device_address;
    const uint64_t stage_pad = stage_va - info.device_address;
    if (!allow_host_spill && (!in_hbm || !is_valid_g2_hbm_qman_va(stage_va))) {
        fn_free_buf(buf);
        if (err_msg) *err_msg = "stage_chain_image: hbm_shared staging produced non-HBM or unaligned VA";
        return false;
    }
    const bool staged = in_hbm ? stage_hbm_image(stage_va, img.data(), img.size(), err_msg)
                               : copy_to_host_chain_buffer(info.host_address, img, err_msg);
    if (!staged) {
        fn_free_buf(buf);
        return false;
    }
    out_buf = buf;
    out_va  = stage_va;
    out_ca  = info.core_address + static_cast<uint32_t>(stage_pad);
    return true;
}

DirectScalCard::SlabStage DirectScalCard::stage_chain_image_in_slab(const std::vector<uint8_t>& img,
                                                                    ChainSlabAllocator::Block& out_block,
                                                                    uint64_t& out_va, uint32_t& out_ca,
                                                                    std::string* err_msg,
                                                                    bool require_256b_align) {
    const uint64_t req_bytes = require_256b_align
                                   ? (static_cast<uint64_t>(img.size()) + kDynHbmQmanOffsetAlignBytes)
                                   : static_cast<uint64_t>(img.size());
    const ChainSlabAllocator::Block block = chain_slab_.allocate(req_bytes);
    if (!block.valid()) return SlabStage::kNoRoom;
    const uint64_t raw_va = chain_slab_.dev_va(block);
    const uint64_t va     = require_256b_align ? align_up_u64(raw_va, kDynHbmQmanOffsetAlignBytes) : raw_va;
    const uint64_t pad    = va - raw_va;
    if (!stage_hbm_image(va, img.data(), img.size(), err_msg)) {
        (void)chain_slab_.release(block);
        return SlabStage::kFailed;
    }
    out_block = block;
    out_va    = va;
    out_ca    = chain_slab_.core_addr(block) + static_cast<uint32_t>(pad);
    return SlabStage::kPlaced;
}

void DirectScalCard::release_chain_image(void* buf, const ChainSlabAllocator::Block& block) noexcept {
    if (block.valid()) {
        (void)chain_slab_.release(block);
        return;
    }
    if (buf && scal_api_.scal_free_buffer) reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer)(buf);
}

bool DirectScalCard::reserve_chain_slabs(uint64_t total_bytes, uint64_t max_slab_bytes, std::string* err_msg) {
    bool     env_override = false;
    uint64_t env_mib      = 0ULL;
    if (const char* v = std::getenv("BANZ_CHAIN_SLAB_MIB"); v != nullptr && v[0] >= '0' && v[0] <= '9') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0' && parsed > 0ul) {
            env_mib      = std::min<uint64_t>(static_cast<uint64_t>(parsed), 2048ULL);
            total_bytes  = env_mib << 20u;
            env_override = true;
        }
    }
    if (total_bytes == 0ULL) return true;
    if (!scal_ || !hbm_shared_pool_ || max_slab_bytes < ChainSlabAllocator::kAlignBytes) {
        if (err_msg) *err_msg = "reserve_chain_slabs needs an open card with an hbm_shared pool and slabs of 128 bytes or more";
        return false;
    }
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    constexpr uint64_t kMinGracefulSlabBytes = 16ULL << 20u;
    uint64_t reserved = 0ULL;
    while (reserved < total_bytes) {
        uint64_t want = std::min(max_slab_bytes, total_bytes - reserved);
        void* buf = nullptr;
        if (fn_alloc_buf(hbm_shared_pool_, want, &buf) != 0 || !buf) {
            if (env_override) {
                // Gracefully step down tail slab when BANZ_CHAIN_SLAB_MIB exceeds SCAL hbm_shared capacity.
                uint64_t try_b = (want >> 1u) & ~(ChainSlabAllocator::kAlignBytes - 1ULL);
                while (try_b >= kMinGracefulSlabBytes && try_b >= ChainSlabAllocator::kAlignBytes) {
                    if (fn_alloc_buf(hbm_shared_pool_, try_b, &buf) == 0 && buf) {
                        want = try_b;
                        break;
                    }
                    try_b = (try_b >> 1u) & ~(ChainSlabAllocator::kAlignBytes - 1ULL);
                }
                if (!buf && reserved > 0ULL) {
                    break;
                }
            }
            if (!buf) {
                if (err_msg) *err_msg = "reserve_chain_slabs: hbm_shared could not give " + std::to_string(want) +
                                        " bytes after " + std::to_string(reserved) + "; lower the chain slab size";
                return false;
            }
        }
        ScalBufferInfoAbi info{};
        if (fn_buf_info(buf, &info) != 0 ||
            !chain_slab_.add_slab(ChainSlabAllocator::Slab{buf, info.device_address, info.core_address, want})) {
            fn_free_buf(buf);
            if (err_msg) *err_msg = "reserve_chain_slabs: SCAL buffer info missing or slab refused";
            return false;
        }
        reserved += want;
    }
    if (env_override) {
        std::fprintf(stderr, "[INFO] reserve_chain_slabs: BANZ_CHAIN_SLAB_MIB=%llu -> reserved %.1f MiB in hbm_shared\n",
                     static_cast<unsigned long long>(env_mib),
                     static_cast<double>(reserved) / (1024.0 * 1024.0));
    }
    return true;
}

void DirectScalCard::drop_chain_slabs() noexcept {
    const std::vector<void*> slabs = chain_slab_.take_slabs();
    if (!scal_ || !scal_api_.scal_free_buffer) return;
    auto fn_free = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    for (void* buf : slabs) fn_free(buf);
}

bool DirectScalCard::enqueue_chain_impl(CommandStreamBuilder& ccb,
                                        const PreparedChain& ch,
                                        bool allow_host_sob_reset,
                                        std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!ch.valid()) {
        if (err_msg) *err_msg = "PreparedChain is invalid";
        return false;
    }
    // Forbid unguarded scheduler LBW_WRITE SOB zeroing in async/pipelined enqueue_chain.
    if (!ch.in_chain_sob_reset && !allow_host_sob_reset) {
        if (err_msg) {
            *err_msg = "enqueue_chain requires in_chain_sob_reset=true for async/pipelined safety; "
                       "use launch_chain_sync or re-prepare with in_chain_sob_reset=true";
        }
        return false;
    }
    if (!chain_sync_.ready) {
        if (err_msg) *err_msg = "PreparedChain sync state is uninitialized";
        return false;
    }
    if (ch.owner_scal != scal_ || ch.owner_instance_id != scal_instance_id_) {
        if (err_msg) *err_msg = "Stale PreparedChain belongs to a closed or different DirectScalCard instance";
        return false;
    }
    if (ch.kernel_epoch != kernel_epoch_) {
        if (err_msg) *err_msg = "Stale PreparedChain kernel_epoch mismatch (re-prepare after hot-swap)";
        return false;
    }
    if (ch.dyn_hbm_qman_count > 0u && !ch.has_mme()) {
        if (err_msg) *err_msg = "enqueue_chain: dyn_hbm_qman_count > 0 requires valid MME image";
        return false;
    }
    if ((ch.dyn_hbm_qman_count > 0u || ch.mme_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, err_msg,
                                    ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        return false;
    }
    if (ch.dyn_hbm_tpc_count > 0u && !ch.has_tpc()) {
        if (err_msg) *err_msg = "enqueue_chain: dyn_hbm_tpc_count > 0 requires valid TPC image";
        return false;
    }
    if ((ch.dyn_hbm_tpc_count > 0u || ch.tpc_rw_qman_hbm_va != 0ULL) &&
        !validate_dyn_hbm_qman_pair(ch.tpc_exec_dev_va, ch.tpc_rw_qman_hbm_va, err_msg,
                                    ecb_dev_va_, ecb_size_, scratch_dev_va_, scratch_bytes_)) {
        return false;
    }
    if (!ch.in_chain_sob_reset) {
        const uint32_t sm_lo = static_cast<uint32_t>(chain_sync_.sm_base_addr & 0xFFFFFFFFULL);
        for (uint16_t sid : ch.used_sobs) {
            ccb.emit_lbw_write(sm_lo + 4u * sid, 0u);
        }
    }
    const uint64_t desired_tpc_base1 =
        (ch.tpc_rw_qman_hbm_va != 0ULL) ? ch.tpc_rw_qman_hbm_va : ch.tpc_exec_dev_va;
    if (ch.has_tpc()) {
        const uint8_t grp = kScalGroupTpc;
        if (last_recipe_base0_tpc_ != ch.tpc_exec_dev_va ||
            last_recipe_base1_tpc_ != desired_tpc_base1) {
            ccb.emit_update_recipe_base_pair(ch.tpc_exec_dev_va, desired_tpc_base1, &grp, 1u);
        }
        ccb.emit_dispatch_ecb_v3(grp, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                 ch.tpc_single_static, /*single_dynamic=*/true, ch.tpc_eng_off_chunks);
    }
    const uint64_t desired_mme_base1 =
        (ch.mme_rw_qman_hbm_va != 0ULL) ? ch.mme_rw_qman_hbm_va : ch.mme_exec_dev_va;
    if (ch.has_mme()) {
        const uint8_t grp = kScalGroupMme;
        if (last_recipe_base0_mme_ != ch.mme_exec_dev_va ||
            last_recipe_base1_mme_ != desired_mme_base1) {
            ccb.emit_update_recipe_base_pair(ch.mme_exec_dev_va, desired_mme_base1, &grp, 1u);
        }
        ccb.emit_dispatch_ecb_v3(grp, ch.mme_dyn_core_addr, ch.mme_stat_chunks,
                                 ch.mme_single_static, /*single_dynamic=*/true, ch.mme_eng_off_chunks);
    }
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder error enqueuing PreparedChain";
        return false;
    }
    if (ch.has_tpc()) {
        last_recipe_base0_tpc_ = ch.tpc_exec_dev_va;
        last_recipe_base1_tpc_ = desired_tpc_base1;
        last_tpc_isa_va_       = 0ULL; // Conservative: next single-op TPC launch re-invalidates I-cache
    }
    if (ch.has_mme()) {
        last_recipe_base0_mme_ = ch.mme_exec_dev_va;
        last_recipe_base1_mme_ = desired_mme_base1;
    }
    return true;
}

bool DirectScalCard::enqueue_chain(CommandStreamBuilder& ccb,
                                   const PreparedChain& ch,
                                   std::string* err_msg) {
    return enqueue_chain_impl(ccb, ch, /*allow_host_sob_reset=*/false, err_msg);
}

bool DirectScalCard::finalize_chain_sync_ccb(CommandStreamBuilder& ccb,
                                             std::string* err_msg) {
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    const uint8_t mt_grps[2]  = {kScalGroupMme, kScalGroupTpc};
    static const bool use_mt_barrier = []() noexcept {
        const char* v = std::getenv("BANZ_CHAIN_MT_BARRIER");
        return v == nullptr || v[0] != '0';
    }();
    ccb.emit_dispatch_barrier(use_mt_barrier ? mt_grps : all_grps, use_mt_barrier ? 2u : 4u);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        // clear unsubmitted chain recipe_base0 trackers on finalization error.
        reset_recipe_base_trackers();
        if (err_msg) *err_msg = "CommandStreamBuilder error finalizing PreparedChain CCB";
        return false;
    }
    return true;
}

// ALLOC_BARRIER_V2 over {MME, TPC} (or all 4 groups), the chain, then DISPATCH_BARRIER padded to 256 B.
bool DirectScalCard::build_chain_ccb(const PreparedChain& ch,
                                     bool allow_host_sob_reset,
                                     CommandStreamBuilder& ccb,
                                     std::string* err_msg) {
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    const uint8_t mt_grps[2]  = {kScalGroupMme, kScalGroupTpc};
    static const bool use_mt_barrier = []() noexcept {
        const char* v = std::getenv("BANZ_CHAIN_MT_BARRIER");
        return v == nullptr || v[0] != '0';
    }();
    ccb.set_command_alignment(compute_.cmd_align);
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(compute_.cg_index),
                              use_mt_barrier ? compute_mt_barrier_target() : compute_all_barrier_target(),
                              use_mt_barrier ? mt_grps : all_grps, use_mt_barrier ? 2u : 4u, true, true, 1u);
    reset_recipe_base_trackers();
    if (!enqueue_chain_impl(ccb, ch, allow_host_sob_reset, err_msg)) {
        reset_recipe_base_trackers();
        return false;
    }
    return finalize_chain_sync_ccb(ccb, err_msg);
}

// One CCB a chain, never several barriers packed in one: the hardware completion group then moves by one a submit,
// as `compute_.cg_target` does. No host SOB reset (enqueue_chain's fail-closed rule): chains in flight share the pool.
bool DirectScalCard::launch_chain_async(const PreparedChain& ch, std::string* err_msg) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || !has_async_chain()) {
        if (err_msg) {
            *err_msg = !is_open() ? "DirectScalCard is not open"
                                  : "launch_chain_async needs chain sync and a force-ordered compute0 completion group";
        }
        return false;
    }
    reusable_ccb_.clear();
    if (!build_chain_ccb(ch, /*allow_host_sob_reset=*/false, reusable_ccb_, err_msg)) {
        return false;
    }
    uint64_t target = 0ULL;
    if (!submit_stream_ccb(compute_, reusable_ccb_.bytes(), &target, nullptr, err_msg)) {
        reset_recipe_base_trackers();
        return false;
    }
    async_chain_target_ = target;
    return true;
}

bool DirectScalCard::launch_chains_batch_async(const PreparedChain* const* chains, size_t count,
                                               std::string* err_msg) {
    if (count == 0u) return true;
    if (count == 1u) return launch_chain_async(*chains[0], err_msg);
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open() || !has_async_chain()) {
        if (err_msg) {
            *err_msg = !is_open() ? "DirectScalCard is not open"
                                  : "launch_chains_batch_async needs chain sync and a force-ordered compute0 completion group";
        }
        return false;
    }
    const size_t max_pkt = (compute_.ccb_size > compute_.sub_align * 2u)
                               ? static_cast<size_t>(compute_.ccb_size - compute_.sub_align * 2u)
                               : static_cast<size_t>(compute_.sub_align);
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    const uint8_t mt_grps[2]  = {kScalGroupMme, kScalGroupTpc};
    static const bool use_mt_barrier = []() noexcept {
        const char* v = std::getenv("BANZ_CHAIN_MT_BARRIER");
        return v == nullptr || v[0] != '0';
    }();
    const uint8_t* const grps   = use_mt_barrier ? mt_grps : all_grps;
    const uint8_t        n_grps = use_mt_barrier ? 2u : 4u;
    const uint16_t       b_tgt  = use_mt_barrier ? compute_mt_barrier_target() : compute_all_barrier_target();
    size_t idx = 0u;
    while (idx < count) {
        CommandStreamBuilder ccb;
        ccb.set_command_alignment(compute_.cmd_align);
        uint64_t packed = 0ULL;
        reset_recipe_base_trackers();
        while (idx < count) {
            // Reserve ~512 bytes headroom per chain before pad_to_256 so we never exceed max_pkt.
            if (packed > 0ULL && ccb.bytes().size() + 512u > max_pkt) break;
            const PreparedChain& ch = *chains[idx];
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(compute_.cg_index),
                                      b_tgt, grps, n_grps, true, true, 1u);
            if (!enqueue_chain_impl(ccb, ch, /*allow_host_sob_reset=*/false, err_msg)) {
                reset_recipe_base_trackers();
                return false;
            }
            ccb.emit_dispatch_barrier(grps, n_grps);
            ++packed;
            ++idx;
        }
        ccb.pad_to_256();
        if (ccb.has_error()) {
            reset_recipe_base_trackers();
            if (err_msg) *err_msg = "CommandStreamBuilder error finalizing batched PreparedChain CCB";
            return false;
        }
        uint64_t target = 0ULL;
        if (!submit_stream_ccb(compute_, ccb.bytes(), &target, nullptr, err_msg, packed)) {
            reset_recipe_base_trackers();
            return false;
        }
        async_chain_target_ = target;
    }
    return true;
}

// A failed wait leaves the target set: the card is poisoned then, and close() clears both.
bool DirectScalCard::wait_chain(std::string* err_msg, double timeout_ms) {
    const uint64_t ring_t = temp_ecb_ring_.max_target();
    const uint64_t target = (ring_t > async_chain_target_) ? ring_t : async_chain_target_;
    if (target == 0ULL) return true;
    if (!wait_compute_cg(target, timeout_ms, err_msg)) return false;
    async_chain_target_ = 0ULL;
    temp_ecb_ring_.clear();
    return true;
}

bool DirectScalCard::launch_chain_sync(const PreparedChain& ch,
                                       LaunchTimingUs* timing,
                                       std::string* err_msg,
                                       double timeout_ms) {
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    // Drain any prior async compute0 CCB before emitting scheduler LBW_WRITE SOB zeroes.
    if (ch.valid() && !ch.in_chain_sob_reset && !compute_.inflight.empty()) {
        if (!wait_compute_cg(compute_.inflight.back().first, timeout_ms, err_msg)) {
            return false;
        }
    }
    CommandStreamBuilder ccb;
    if (!build_chain_ccb(ch, /*allow_host_sob_reset=*/true, ccb, err_msg)) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t target = 0ULL;
    double sub_us = 0.0;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &target, &sub_us, err_msg)) {
        reset_recipe_base_trackers();
        return false;
    }
    if (!wait_compute_cg(target, timeout_ms, err_msg)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    if (timing) {
        timing->stage_us  = 0.0;
        timing->submit_us = sub_us;
        timing->total_us  = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

bool DirectScalCard::launch_temp_chain_sync(const std::vector<ChainOpSpec>& ops,
                                            const ChainBuildOptions& opts,
                                            std::string* err_msg,
                                            double timeout_ms) {
    PendingTempChainPdmaWait pending_pdma = g_pending_temp_pdma_wait;
    g_pending_temp_pdma_wait = PendingTempChainPdmaWait{};
    auto flush_pending_pdma = [&]() -> bool {
        if (pending_pdma.card == this && pending_pdma.io_target != nullptr && *pending_pdma.io_target != 0ULL) {
            const uint64_t tgt = *pending_pdma.io_target;
            if (!wait_pdma_cg(kPdmaHost2Dev, tgt, pending_pdma.timeout_ms, err_msg)) return false;
            *pending_pdma.io_target = 0ULL;
        }
        return true;
    };

    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (ops.empty()) return flush_pending_pdma();
    if (!ensure_chain_sync_ready(err_msg)) return false;
    if (!ecb_host_ || ecb_size_ == 0u) {
        if (err_msg) *err_msg = "launch_temp_chain_sync: ECB staging buffer unavailable";
        return false;
    }

    ChainSyncConfig sync_cfg{};
    sync_cfg.sm_index         = chain_sync_.sm_index;
    sync_cfg.sm_base_addr     = chain_sync_.sm_base_addr;
    sync_cfg.num_tpc          = chain_sync_.num_tpc;
    sync_cfg.num_mme          = chain_sync_.num_mme;
    sync_cfg.tpc_sink_sob_lbw = tpc_sink_sob_lbw_;
    for (uint32_t k = 0u; k < ChainSyncState::kNumTpcSobs; ++k) sync_cfg.tpc_sobs[k] = chain_sync_.tpc_sobs[k];
    for (uint32_t k = 0u; k < ChainSyncState::kNumMmeSobs; ++k) sync_cfg.mme_sobs[k] = chain_sync_.mme_sobs[k];
    for (uint32_t i = 0u; i < chain_sync_.num_tpc && i < 24u; ++i) sync_cfg.mon_tpc[i] = chain_sync_.mon_tpc[i];
    for (uint32_t j = 0u; j < chain_sync_.num_mme && j < 2u; ++j) sync_cfg.mon_mme[j] = chain_sync_.mon_mme[j];

    ChainBuildOptions sopts = opts;
    const bool fast_compile = temp_ecb_fast_compile_env();
    const CompileEnvFlags env_flags{chain_group_equal_waits_, chain_fold_box_};
    if (!compile_scratch_) compile_scratch_.reset(new ChainCompileScratch());
    if (!compile_chain_stage1(ops, sync_cfg, sopts, temp_compiled_, *compile_scratch_,
                              fast_compile && !sopts.enable_qman_delta_compaction, err_msg, &env_flags)) {
        return false;
    }
    size_t tpc_sz      = temp_compiled_.tpc_op_count > 0u ? compile_scratch_->plan_tpc_total_bytes : 0u;
    size_t mme_sz      = temp_compiled_.mme_op_count > 0u ? compile_scratch_->plan_mme_total_bytes : 0u;
    size_t tpc_aligned = (tpc_sz + 255u) & ~static_cast<size_t>(255u);
    size_t total_bytes = tpc_aligned + mme_sz;
    if (total_bytes > ecb_size_ && !sopts.enable_qman_delta_compaction) {
        // Fail-closed retry with full QMAN delta compaction enabled before rejecting.
        sopts.enable_qman_delta_compaction = true;
        sopts.enable_qman_compaction       = true;
        if (!compile_chain_stage1(ops, sync_cfg, sopts, temp_compiled_, *compile_scratch_, false, err_msg, &env_flags)) {
            return false;
        }
        tpc_sz      = temp_compiled_.tpc_op_count > 0u ? compile_scratch_->plan_tpc_total_bytes : 0u;
        mme_sz      = temp_compiled_.mme_op_count > 0u ? compile_scratch_->plan_mme_total_bytes : 0u;
        tpc_aligned = (tpc_sz + 255u) & ~static_cast<size_t>(255u);
        total_bytes = tpc_aligned + mme_sz;
    }
    if (total_bytes == 0u || total_bytes > ecb_size_) {
        if (err_msg) {
            *err_msg = "launch_temp_chain_sync: compiled chain (" + std::to_string(total_bytes) +
                       " B) exceeds ECB staging buffer (" + std::to_string(ecb_size_) + " B)";
        }
        return false;
    }
    const CompiledChainImages& compiled = temp_compiled_;

    // Drain any in-flight compute0 CCBs before overwriting the shared ECB staging buffer.
    if (!compute_.inflight.empty()) {
        if (!wait_compute_cg(compute_.inflight.back().first, timeout_ms, err_msg)) return false;
    }
    temp_ecb_ring_.clear();

    if (tpc_sz > 0u) emit_compiled_tpc_image_to(ecb_host_, *compile_scratch_, /*non_temporal=*/true);
    if (mme_sz > 0u) {
        if (compiled.wave_op9_count > 0u) {
            temp_compiled_.mme_img.resize(mme_sz);
            emit_compiled_mme_image_to(temp_compiled_.mme_img.data(), *compile_scratch_, /*non_temporal=*/false);
            if (!verify_chain_mme_op9_ecb_image_per_eng(
                    temp_compiled_.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                    compile_scratch_->plan_n_mme, compile_scratch_->plan_op9_cmds_per_eng,
                    compile_scratch_->plan_op9_abi_ver, err_msg, compile_scratch_->plan_op9_skip_static,
                    compile_scratch_->plan_op9_all_even_odd, compile_scratch_->plan_op9_all_wave_loop,
                    compiled.dyn_hbm_qman_count > 0u)) {
                return false;
            }
            copy_to_ecb_dst(ecb_host_ + tpc_aligned, temp_compiled_.mme_img.data(), mme_sz, /*non_temporal=*/true);
            finish_ecb_stream_stores(/*non_temporal=*/true);
        } else {
            emit_compiled_mme_image_to(ecb_host_ + tpc_aligned, *compile_scratch_, /*non_temporal=*/true);
        }
    }
    if (!finalize_pending_op9_sob_patches(*compile_scratch_, temp_compiled_, err_msg)) {
        return false;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // Wait any caller-overlapped H2D PDMA right before HBM staging / compute0 doorbell submission.
    if (!flush_pending_pdma()) return false;

    static const bool temp_ecb_host_direct = []() noexcept {
        const char* v = std::getenv("BANZ_TEMP_ECB_HOST_DIRECT");
        return v == nullptr || v[0] != '0';
    }();
    const bool use_host_direct =
        temp_ecb_host_direct &&
        compiled.dyn_hbm_qman_count == 0u &&
        compiled.mme_rw_qman_hbm_va == 0ULL &&
        ecb_dev_va_ != 0ULL &&
        ecb_core_addr_ != 0u &&
        (static_cast<uint64_t>(ecb_core_addr_) + total_bytes) <= 0xFFFFFFFFULL;

    uint64_t base_va = ecb_dev_va_;
    uint32_t base_ca = ecb_core_addr_;
    if (!use_host_direct && ecb_hbm_dev_va_ != 0ULL && total_bytes <= ecb_hbm_size_) {
        if (!memcpy_h2d(ecb_hbm_dev_va_, ecb_dev_va_, total_bytes, nullptr, err_msg)) return false;
        base_va = ecb_hbm_dev_va_;
        base_ca = ecb_hbm_core_addr_;
    }

    PreparedChain tmp{};
    tmp.owner_scal         = scal_;
    tmp.owner_instance_id  = scal_instance_id_;
    tmp.kernel_epoch       = kernel_epoch_;
    tmp.op_count           = compiled.op_count;
    tmp.tpc_op_count       = compiled.tpc_op_count;
    tmp.mme_op_count       = compiled.mme_op_count;
    tmp.wave_op9_count     = compiled.wave_op9_count;
    tmp.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
    tmp.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
    tmp.barrier_count      = compiled.barrier_count;
    tmp.mme_eb_emitted     = compiled.mme_eb_emitted;
    tmp.mme_eb_elided      = compiled.mme_eb_elided;
    tmp.mme_eb_deferred    = compiled.mme_eb_deferred;
    tmp.in_chain_sob_reset = compiled.in_chain_sob_reset;
    tmp.used_sobs          = compiled.used_sobs;
    if (tpc_sz > 0u) {
        tmp.tpc_exec_dev_va    = base_va;
        tmp.tpc_dyn_core_addr  = base_ca;
        tmp.tpc_stat_chunks    = compiled.tpc_stat_chunks;
        tmp.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        tmp.tpc_single_static  = compiled.tpc_single_static;
        tmp.tpc_image_bytes    = static_cast<uint32_t>(tpc_sz);
    }
    if (mme_sz > 0u) {
        tmp.mme_exec_dev_va    = base_va + tpc_aligned;
        tmp.mme_dyn_core_addr  = base_ca + static_cast<uint32_t>(tpc_aligned);
        tmp.mme_stat_chunks    = compiled.mme_stat_chunks;
        tmp.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        tmp.mme_single_static  = compiled.mme_single_static;
        tmp.mme_image_bytes    = static_cast<uint32_t>(mme_sz);
    }
    // Always refresh recipe_base0 before/after transient ECB buffer reuse.
    reset_recipe_base_trackers();
    const bool ok = launch_chain_sync(tmp, nullptr, err_msg, timeout_ms);
    reset_recipe_base_trackers();
    return ok;
}

bool DirectScalCard::launch_temp_chain_async(const std::vector<ChainOpSpec>& ops,
                                             const ChainBuildOptions& opts,
                                             std::string* err_msg,
                                             double timeout_ms) {
    PendingTempChainPdmaWait pending_pdma = g_pending_temp_pdma_wait;
    g_pending_temp_pdma_wait = PendingTempChainPdmaWait{};
    auto flush_pending_pdma = [&]() -> bool {
        if (pending_pdma.card == this && pending_pdma.io_target != nullptr && *pending_pdma.io_target != 0ULL) {
            const uint64_t tgt = *pending_pdma.io_target;
            if (!wait_pdma_cg(kPdmaHost2Dev, tgt, pending_pdma.timeout_ms, err_msg)) return false;
            *pending_pdma.io_target = 0ULL;
        }
        return true;
    };

    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (ops.empty()) return flush_pending_pdma();
    if (!has_async_chain()) {
        g_pending_temp_pdma_wait = pending_pdma;
        return launch_temp_chain_sync(ops, opts, err_msg, timeout_ms);
    }
    if (!ensure_chain_sync_ready(err_msg)) return false;
    if (!ecb_host_ || ecb_size_ < 512u) {
        if (err_msg) *err_msg = "launch_temp_chain_async: ECB staging buffer unavailable";
        return false;
    }

    // Direct zero-PDMA execution from host_shared ECB ring by default (BANZ_TEMP_ECB_HOST_DIRECT=0
    // opts back into legacy H2D staging into the fixed 4 MiB ecb_hbm_buf_).
    static const bool temp_ecb_host_direct = []() noexcept {
        const char* v = std::getenv("BANZ_TEMP_ECB_HOST_DIRECT");
        return v == nullptr || v[0] != '0';
    }();
    const bool use_host_direct =
        temp_ecb_host_direct &&
        ecb_dev_va_ != 0ULL &&
        ecb_core_addr_ != 0u &&
        (static_cast<uint64_t>(ecb_core_addr_) + static_cast<uint64_t>(ecb_size_)) <= 0xFFFFFFFFULL;
    const size_t ring_bytes_raw =
        use_host_direct
            ? static_cast<size_t>(ecb_size_)
            : ((ecb_hbm_dev_va_ != 0ULL && ecb_hbm_size_ > 0u)
                   ? static_cast<size_t>(std::min(ecb_size_, ecb_hbm_size_))
                   : static_cast<size_t>(ecb_size_));
    const uint32_t ring_bytes = static_cast<uint32_t>(ring_bytes_raw & ~static_cast<size_t>(255u));
    const size_t   half_size  = static_cast<size_t>(ring_bytes / 2u) & ~static_cast<size_t>(255u);

    ChainSyncConfig sync_cfg{};
    sync_cfg.sm_index         = chain_sync_.sm_index;
    sync_cfg.sm_base_addr     = chain_sync_.sm_base_addr;
    sync_cfg.num_tpc          = chain_sync_.num_tpc;
    sync_cfg.num_mme          = chain_sync_.num_mme;
    sync_cfg.tpc_sink_sob_lbw = tpc_sink_sob_lbw_;
    for (uint32_t k = 0u; k < ChainSyncState::kNumTpcSobs; ++k) sync_cfg.tpc_sobs[k] = chain_sync_.tpc_sobs[k];
    for (uint32_t k = 0u; k < ChainSyncState::kNumMmeSobs; ++k) sync_cfg.mme_sobs[k] = chain_sync_.mme_sobs[k];
    for (uint32_t i = 0u; i < chain_sync_.num_tpc && i < 24u; ++i) sync_cfg.mon_tpc[i] = chain_sync_.mon_tpc[i];
    for (uint32_t j = 0u; j < chain_sync_.num_mme && j < 2u; ++j) sync_cfg.mon_mme[j] = chain_sync_.mon_mme[j];

    ChainBuildOptions aopts = opts;
    aopts.in_chain_sob_reset = true;
    const bool fast_compile = temp_ecb_fast_compile_env();
    const CompileEnvFlags env_flags{chain_group_equal_waits_, chain_fold_box_};
    if (!compile_scratch_) compile_scratch_.reset(new ChainCompileScratch());
    if (!compile_chain_stage1(ops, sync_cfg, aopts, temp_compiled_, *compile_scratch_,
                              fast_compile && !aopts.enable_qman_delta_compaction, err_msg, &env_flags)) {
        return false;
    }
    size_t tpc_sz      = temp_compiled_.tpc_op_count > 0u ? compile_scratch_->plan_tpc_total_bytes : 0u;
    size_t mme_sz      = temp_compiled_.mme_op_count > 0u ? compile_scratch_->plan_mme_total_bytes : 0u;
    size_t tpc_aligned = (tpc_sz + 255u) & ~static_cast<size_t>(255u);
    size_t total_bytes = tpc_aligned + mme_sz;
    if (total_bytes == 0u) return flush_pending_pdma();

    if ((half_size == 0u || total_bytes > half_size) && !aopts.enable_qman_delta_compaction) {
        // Fail-closed retry with full QMAN delta compaction so the chain stays async in the ring.
        aopts.enable_qman_delta_compaction = true;
        aopts.enable_qman_compaction       = true;
        if (!compile_chain_stage1(ops, sync_cfg, aopts, temp_compiled_, *compile_scratch_, false, err_msg, &env_flags)) {
            return false;
        }
        tpc_sz      = temp_compiled_.tpc_op_count > 0u ? compile_scratch_->plan_tpc_total_bytes : 0u;
        mme_sz      = temp_compiled_.mme_op_count > 0u ? compile_scratch_->plan_mme_total_bytes : 0u;
        tpc_aligned = (tpc_sz + 255u) & ~static_cast<size_t>(255u);
        total_bytes = tpc_aligned + mme_sz;
        if (total_bytes == 0u) return flush_pending_pdma();
    }
    const uint32_t alloc_bytes = static_cast<uint32_t>((total_bytes + 255u) & ~static_cast<size_t>(255u));
    if (half_size == 0u || alloc_bytes > half_size) {
        g_pending_temp_pdma_wait = pending_pdma;
        return launch_temp_chain_sync(ops, aopts, err_msg, timeout_ms);
    }
    const CompiledChainImages& compiled = temp_compiled_;

    // Variable 256B-aligned byte-offset ring allocation: zero fixed-slot waste (a 64 MiB ring
    // holds ~500+ 120 KiB chains or 64 1 MiB chains concurrently without wrapping or stalling!).
    // Reclaim already-completed spans non-blockingly first so `inflight` stays tiny.
    if (!temp_ecb_ring_.empty()) {
        uint64_t observed_val = 0ULL;
        if (try_poll_compute_cg(0ULL, &observed_val) && observed_val > 0ULL) {
            temp_ecb_ring_.retire_up_to(observed_val);
        }
    }
    const detail::TempEcbRing::Reservation res = temp_ecb_ring_.reserve(ring_bytes, alloc_bytes);
    const size_t slot_off = static_cast<size_t>(res.beg);
    if (res.wait_tgt != 0ULL) {
        uint64_t observed_val = 0ULL;
        if (try_poll_compute_cg(res.wait_tgt, &observed_val)) {
            temp_ecb_ring_.retire_up_to(observed_val);
        } else {
            if (!wait_compute_cg(res.wait_tgt, timeout_ms, err_msg)) return false;
            temp_ecb_ring_.retire_up_to(res.wait_tgt);
        }
    }

    // Direct Stage-2 emission straight into write-only host_shared ring span with AVX-512/AVX2
    // non-temporal streaming stores (zero RFO DRAM readback, zero L2/L3 cache pollution, sfence-fenced).
    if (tpc_sz > 0u) emit_compiled_tpc_image_to(ecb_host_ + slot_off, *compile_scratch_, /*non_temporal=*/true);
    if (mme_sz > 0u) {
        if (compiled.wave_op9_count > 0u) {
            temp_compiled_.mme_img.resize(mme_sz);
            emit_compiled_mme_image_to(temp_compiled_.mme_img.data(), *compile_scratch_, /*non_temporal=*/false);
            if (!verify_chain_mme_op9_ecb_image_per_eng(
                    temp_compiled_.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                    compile_scratch_->plan_n_mme, compile_scratch_->plan_op9_cmds_per_eng,
                    compile_scratch_->plan_op9_abi_ver, err_msg, compile_scratch_->plan_op9_skip_static,
                    compile_scratch_->plan_op9_all_even_odd, compile_scratch_->plan_op9_all_wave_loop,
                    compiled.dyn_hbm_qman_count > 0u)) {
                return false;
            }
            copy_to_ecb_dst(ecb_host_ + slot_off + tpc_aligned, temp_compiled_.mme_img.data(), mme_sz, /*non_temporal=*/true);
            finish_ecb_stream_stores(/*non_temporal=*/true);
        } else {
            emit_compiled_mme_image_to(ecb_host_ + slot_off + tpc_aligned, *compile_scratch_, /*non_temporal=*/true);
        }
    }
    if (!finalize_pending_op9_sob_patches(*compile_scratch_, temp_compiled_, err_msg)) {
        return false;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // Wait any caller-overlapped H2D PDMA right before HBM staging / compute0 doorbell submission
    // so GPU H2D DMA overlapped 100% with CPU Stage-1 + Stage-2 chain compilation!
    if (!flush_pending_pdma()) return false;

    uint64_t base_va = ecb_dev_va_ + slot_off;
    uint32_t base_ca = ecb_core_addr_ + static_cast<uint32_t>(slot_off);
    if (!use_host_direct && ecb_hbm_dev_va_ != 0ULL) {
        if (!memcpy_h2d(ecb_hbm_dev_va_ + slot_off, ecb_dev_va_ + slot_off, total_bytes, nullptr, err_msg)) {
            return false;
        }
        base_va = ecb_hbm_dev_va_ + slot_off;
        base_ca = ecb_hbm_core_addr_ + static_cast<uint32_t>(slot_off);
    }

    PreparedChain tmp{};
    tmp.owner_scal         = scal_;
    tmp.owner_instance_id  = scal_instance_id_;
    tmp.kernel_epoch       = kernel_epoch_;
    tmp.op_count           = compiled.op_count;
    tmp.tpc_op_count       = compiled.tpc_op_count;
    tmp.mme_op_count       = compiled.mme_op_count;
    tmp.wave_op9_count     = compiled.wave_op9_count;
    tmp.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
    tmp.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
    tmp.barrier_count      = compiled.barrier_count;
    tmp.mme_eb_emitted     = compiled.mme_eb_emitted;
    tmp.mme_eb_elided      = compiled.mme_eb_elided;
    tmp.mme_eb_deferred    = compiled.mme_eb_deferred;
    tmp.in_chain_sob_reset = compiled.in_chain_sob_reset;
    // Note: `in_chain_sob_reset == true`, so `enqueue_chain_impl` never reads `tmp.used_sobs` (avoids heap copy).
    if (tpc_sz > 0u) {
        tmp.tpc_exec_dev_va    = base_va;
        tmp.tpc_dyn_core_addr  = base_ca;
        tmp.tpc_stat_chunks    = compiled.tpc_stat_chunks;
        tmp.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        tmp.tpc_single_static  = compiled.tpc_single_static;
        tmp.tpc_image_bytes    = static_cast<uint32_t>(tpc_sz);
    }
    if (mme_sz > 0u) {
        tmp.mme_exec_dev_va    = base_va + tpc_aligned;
        tmp.mme_dyn_core_addr  = base_ca + static_cast<uint32_t>(tpc_aligned);
        tmp.mme_stat_chunks    = compiled.mme_stat_chunks;
        tmp.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        tmp.mme_single_static  = compiled.mme_single_static;
        tmp.mme_image_bytes    = static_cast<uint32_t>(mme_sz);
    }
    reset_recipe_base_trackers();
    const bool ok = launch_chain_async(tmp, err_msg);
    reset_recipe_base_trackers();
    if (ok) {
        temp_ecb_ring_.commit(ring_bytes, res.beg, res.end, async_chain_target_);
    }
    return ok;
}

bool build_v5_tier_qman_blob(const MmeDescriptorTemplate& tmpl,
                             uint32_t engine_id,
                             std::vector<uint8_t>& out_qman_bytes,
                             int64_t& out_eff_delta_a,
                             int64_t& out_eff_delta_c,
                             std::string* err_msg) {
    out_qman_bytes.clear();
    out_eff_delta_a = 0;
    out_eff_delta_c = 0;
    if (engine_id >= 2u) {
        if (err_msg) *err_msg = "build_v5_tier_qman_blob: unsupported engine_id";
        return false;
    }
    MmeEngineDesc fallback{};
    const MmeEngineDesc* ed = nullptr;
    if (!tmpl.descs.empty()) {
        uint32_t found = 0u;
        for (const auto& d : tmpl.descs) {
            if (d.engine_id == engine_id) {
                ed = &d;
                ++found;
            }
        }
        if (found != 1u || ed == nullptr) {
            if (err_msg) {
                *err_msg = "build_v5_tier_qman_blob: requires acts==1 for engine " +
                           std::to_string(engine_id) + " (found " + std::to_string(found) + ")";
            }
            return false;
        }
    } else {
        fallback.dwords = tmpl.dwords;
        ed = &fallback;
    }
    MmeDescriptorTemplate tmp = tmpl;
    tmp.dwords = ed->dwords;
    std::array<uint32_t, kGaudi2MmeDescDwords> patched{};
    // Use aligned dummy non-zero base addresses so patch_into validates non-null bounds;
    // only dw[8..181] (0xB028..0xB2DC) are emitted here (Cout1/Cout0/A/B are written by fw_v1.2b).
    constexpr uint64_t kDummyBase = 0x100100000000ULL;
    if (!tmp.patch_into(kDummyBase, kDummyBase, kDummyBase, /*sob_addr=*/0u, patched,
                        /*cout1=*/0ULL, ed->delta_a, ed->delta_b, ed->delta_c, ed->delta_cout1)) {
        if (err_msg) *err_msg = "build_v5_tier_qman_blob: patch_into failed";
        return false;
    }
    patched[166] = 0u; // non-RMW
    patched[80] &= ~(0x40u | 0x4000u | 0x20000u); // disable MME HW auto-signal inside op9 slot
    out_qman_bytes.reserve(704u);
    append_qman_wreg_bulk(out_qman_bytes, kRegMmeBaseAddrCout1Lo + 0x20u,
                          patched.data() + 8, 87u, /*swtc=*/false);
    if (out_qman_bytes.size() != 704u) {
        if (err_msg) *err_msg = "build_v5_tier_qman_blob: unexpected QMAN blob size";
        return false;
    }
    out_eff_delta_a = tmpl.delta_a + ed->delta_a;
    out_eff_delta_c = tmpl.delta_c + ed->delta_c;
    return true;
}

} // namespace ge
