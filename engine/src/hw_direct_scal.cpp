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
    static constexpr size_t capacity = 32768, stride = 128;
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
        for (const auto& op : ops)
            if (op.kind != ChainOpKind::kNormal) return 0;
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
            if (op.engine_group == kScalGroupMme && op.mme_tmpl) {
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
    void emit(std::vector<uint8_t>& s, size_t oi, unsigned side, unsigned lane) const {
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
    if (!card || !dir || card->poisoned()) return;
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
    // Module 6 is refused before any device open whatever the allow list or the environment says; there is no
    // override (BANZ_ALLOW_MODULE_6 is not read).
    if (module_id == kOwnerReservedModule) {
        if (reason) *reason = "Module 6 (Card 6 / live trading) is reserved for the owner: always refused, no override";
        return false;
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

    // 4 MiB host_shared ECB + descriptor staging buffer
    rc = fn_alloc_buf(host_pool_, ecb_size_, &ecb_buf_);
    if (rc != 0 || !ecb_buf_) {
        if (err_msg) *err_msg = "scal_allocate_buffer(ECB 4MiB) failed rc=" + std::to_string(rc);
        close();
        return false;
    }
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

    // 4 MiB hbm_shared ECB + WD + QMAN staging buffer (Engine ARC DMA & ECB fetch)
    if (hbm_shared_pool_) {
        rc = fn_alloc_buf(hbm_shared_pool_, ecb_size_, &ecb_hbm_buf_);
        if (rc == 0 && ecb_hbm_buf_) {
            ScalBufferInfoAbi eh_info{};
            if (fn_buf_info(ecb_hbm_buf_, &eh_info) == 0 && eh_info.device_address != 0ULL) {
                ecb_hbm_dev_va_    = eh_info.device_address;
                ecb_hbm_core_addr_ = eh_info.core_address;
            }
        }
    }

    // 16 MiB host_shared PDMA scratch buffer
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

    std::printf("[INFO] DirectScalCard mod=%u ready: sram(base=0x%llx bytes=%u) "
                "completions(tpc=%u mme=%u edma=%u rot=%u) tpc_sink_sob(idx=%u lbw=0x%08x) "
                "cg(cmp=%u tx=%u rx=%u) ecb_hbm(core=0x%x va=0x%llx) scr(va=0x%llx)\n",
                module_id_,
                static_cast<unsigned long long>(sram_base_addr_), sram_size_bytes_,
                tpc_completions_, mme_completions_, edma_completions_, rot_completions_,
                tpc_sink_sob_idx_, tpc_sink_sob_lbw_,
                compute_.cg_index, pdma_tx_.cg_index, pdma_rx_.cg_index,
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
    async_chain_target_  = 0ULL;
    for (uint32_t s = 0u; s < kTempEcbSlots; ++s) temp_ecb_targets_[s] = 0ULL;
    temp_ecb_slot_       = 0u;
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
    last_recipe_base0_mme_ = 0ULL;
    ++kernel_epoch_;
    ecb_host_ = nullptr;
    scratch_host_ = nullptr;
    ecb_dev_va_ = 0;
    ecb_core_addr_ = 0;
    ecb_hbm_dev_va_ = 0;
    ecb_hbm_core_addr_ = 0;
    scratch_dev_va_ = 0;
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
    uint64_t t = 0ULL;
    for (uint32_t s = 0u; s < kTempEcbSlots; ++s) {
        if (temp_ecb_targets_[s] > t) t = temp_ecb_targets_[s];
    }
    if (t == 0ULL) return true;
    if (!wait_compute_cg(t, timeout_ms, err_msg)) return false;
    for (uint32_t s = 0u; s < kTempEcbSlots; ++s) temp_ecb_targets_[s] = 0ULL;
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
    void* target_pool = hbm_shared_pool_ ? hbm_shared_pool_ : host_pool_;
    const bool use_hbm = (hbm_shared_pool_ != nullptr);

    void* buf = alloc_launch_buffer(target_pool, img.size());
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
    void* target_pool = hbm_shared_pool_ ? hbm_shared_pool_ : host_pool_;
    const bool use_hbm = (hbm_shared_pool_ != nullptr);

    void* buf = alloc_launch_buffer(target_pool, img.size());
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
        if (!launch_pool_.put(pl.hbm_scal_buf, pl.image_bytes)) {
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
    if (!last_base || *last_base != pl.exec_dev_va) {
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
        return false;
    }
    if (last_base) *last_base = pl.exec_dev_va;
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
        return false;
    }
    if (last_base) *last_base = pl.exec_dev_va;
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
    if (ecb_hbm_dev_va_ != 0ULL) {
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
        return false;
    }
    last_recipe_base0_tpc_ = exec_dev_va;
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
    if (ecb_hbm_dev_va_ != 0ULL) {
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
        return false;
    }
    last_recipe_base0_mme_ = exec_dev_va;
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

TpcChainBoxAssignment assign_chain_tpc_engines(const ChainOpSpec& op,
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
        const uint64_t g = std::max<uint64_t>(1ULL, static_cast<uint64_t>(op.tpc.grid_size[d]));
        const uint64_t b = std::max<uint64_t>(1ULL, static_cast<uint64_t>(op.tpc.box_size[d]));
        const uint64_t cnt = (g - 1ULL) / b + 1ULL;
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
    } else {
        uint32_t mask = 0u;
        for (uint32_t k = 0u; k < out.active_engines; ++k) {
            mask |= (1u << ((out.start_engine + k) % n_tpc));
        }
        out.engine_mask = mask;
    }
    return out;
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
                                            bool wave_loop_single_op9) {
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

bool compile_chain_images(const std::vector<ChainOpSpec>& ops,
                          const ChainSyncConfig& sync_cfg,
                          const ChainBuildOptions& opts,
                          CompiledChainImages& out,
                          std::string* err_msg) {
    out = CompiledChainImages{};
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

    // Identify last TPC and last MME (normal or kWaveMmeOp9) op indices for in_chain_sob_reset.
    size_t last_tpc_idx = ops.size();
    size_t last_mme_idx = ops.size();
    uint32_t tpc_op_cnt = 0u;
    uint32_t mme_op_cnt = 0u;
    uint32_t wave_op9_cnt = 0u;
    uint8_t  op9_abi_ver  = 0u;
    bool     any_op9_skip_static_desc = false;
    bool     any_op9_even_odd         = false;
    bool     all_op9_even_odd         = true;
    bool     all_op9_wave_loop        = true;  // fw_v1.5: every op9 wave is a single-op9 wave loop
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
        } else if (ops[oi].kind == ChainOpKind::kNormal) {
            if (ops[oi].engine_group == kScalGroupTpc) {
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

    std::vector<std::vector<uint8_t>> tpc_streams(n_tpc);
    std::vector<std::vector<size_t>>  tpc_bounds(n_tpc);
    std::vector<size_t>               tpc_last_ctl(n_tpc, SIZE_MAX);
    std::vector<uint64_t>             tpc_last_isa(n_tpc, 0ULL);
    std::vector<bool>                 tpc_pending_eb(n_tpc, false);
    std::vector<std::array<uint16_t, kTotalSobSlots>> tpc_waited(n_tpc);
    for (auto& a : tpc_waited) a.fill(0u);

    // Wave 24 T1-04: Per-engine shadow register state & broadcast shared TPC chunks
    // (allocated/active ONLY when `opts.enable_qman_delta_compaction == true`, leaving legacy path bit-identical).
    // Gaudi 2 TPC config registers [0xB5DC..0xBBB4] form one contiguous 375-DW block:
    //   tensors[0..15] (0xB5DC..0xBAD8), SyncObjMsg (0xBADC), SyncObjAddr (0xBAE0),
    //   NonTensor[0..52] (0xBAE4..0xBBB4, with box coords at dw[2..11] = 0xBAEC..0xBB10).
    constexpr uint16_t kTpcShadowBaseReg = kRegTpcTensor0Base; // 0xB5DC
    constexpr uint32_t kTpcShadowDwords  = (kRegTpcNonTensorLast - kRegTpcTensor0Base) / 4u + 1u; // 375
    struct TpcEcbStep {
        bool                 is_shared    = false;
        size_t               shared_idx   = 0u;
        std::vector<uint8_t> qman_bytes;
        std::vector<size_t>  qman_bounds;
        size_t               last_ctl_off = SIZE_MAX;
    };
    std::vector<std::array<uint32_t, kTpcShadowDwords>> tpc_shadow_vals;
    std::vector<std::array<uint8_t,  kTpcShadowDwords>> tpc_shadow_valid;
    std::vector<std::vector<TpcEcbStep>>                tpc_delta_steps;
    std::vector<std::vector<uint8_t>>                   shared_tpc_chunks;
    std::unordered_map<uint64_t, std::vector<size_t>>   shared_tpc_hash_index;
    std::vector<std::array<uint32_t, kGaudi2MmeDescDwords>> mme_shadow_vals;
    std::vector<std::array<uint8_t,  kGaudi2MmeDescDwords>> mme_shadow_valid;
    if (opts.enable_qman_delta_compaction) {
        tpc_shadow_vals.resize(n_tpc);
        tpc_shadow_valid.resize(n_tpc);
        for (auto& v : tpc_shadow_vals)  v.fill(0u);
        for (auto& v : tpc_shadow_valid) v.fill(0u);
        tpc_delta_steps.resize(n_tpc);
        mme_shadow_vals.resize(n_mme);
        mme_shadow_valid.resize(n_mme);
        for (auto& v : mme_shadow_vals)  v.fill(0u);
        for (auto& v : mme_shadow_valid) v.fill(0u);
    }
    auto tpc_priv_seg = [&](uint32_t t) -> TpcEcbStep& {
        if (tpc_delta_steps[t].empty() || tpc_delta_steps[t].back().is_shared) {
            tpc_delta_steps[t].emplace_back();
        }
        return tpc_delta_steps[t].back();
    };
    auto intern_shared_tpc_chunk = [&](const std::vector<uint8_t>& pkt) -> size_t {
        uint64_t h = 14695981039346656037ULL;
        for (uint8_t byte : pkt) {
            h ^= static_cast<uint64_t>(byte);
            h *= 1099511628211ULL;
        }
        auto& bucket = shared_tpc_hash_index[h];
        for (size_t idx : bucket) {
            if (shared_tpc_chunks[idx] == pkt) return idx;
        }
        const size_t new_idx = shared_tpc_chunks.size();
        shared_tpc_chunks.push_back(pkt);
        bucket.push_back(new_idx);
        return new_idx;
    };
    auto emit_delta_reg_range = [](std::vector<uint8_t>& out_buf,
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
                append_qman_wreg32(out_buf, start_reg, new_vals[0], false);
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
                append_qman_wreg_bulk(out_buf, static_cast<uint16_t>(start_reg + run_start * 4u),
                                      new_vals + run_start, static_cast<uint16_t>(nqw), false);
            } else {
                for (uint32_t j = run_start; j < run_end; ++j) {
                    if (is_dirty(j)) {
                        append_qman_wreg32(out_buf, static_cast<uint16_t>(start_reg + j * 4u), new_vals[j], false);
                    }
                }
            }
            i = run_end;
        }
        if (i < num_dw) {
            if (is_dirty(i)) {
                append_qman_wreg32(out_buf, static_cast<uint16_t>(start_reg + i * 4u), new_vals[i], false);
            }
        }
        for (uint32_t j = 0u; j < num_dw; ++j) {
            shadow_vals[base_idx + j]  = new_vals[j];
            shadow_valid[base_idx + j] = 1u;
        }
    };

    // MME per-engine Static ECB step list: supports arbitrary interleaving of QMAN chunks & op9 commands!
    struct MmeEcbStep {
        bool                 is_op9             = false;
        std::vector<uint8_t> qman_bytes;
        std::vector<size_t>  qman_bounds;
        size_t               last_ctl_off       = SIZE_MAX;
        uint32_t             op9_word0          = 0u;
        uint32_t             op9_ctrl_core_addr = 0u;
    };
    std::vector<std::vector<MmeEcbStep>> mme_steps(n_mme);
    std::vector<bool>                    mme_pending_eb(n_mme, false);
    std::vector<const ChainOpSpec*>       mme_pending_b2b_op(n_mme, nullptr);
    // Every MME op committed on engine e since its last engine barrier (EB elision proof set).
    constexpr size_t kMaxMmeB2bInflight = 8u;
    std::vector<std::vector<const ChainOpSpec*>> mme_inflight(n_mme);
    uint32_t mme_eb_emitted_cnt  = 0u;
    uint32_t mme_eb_elided_cnt   = 0u;
    uint32_t mme_eb_deferred_cnt = 0u;
    std::vector<std::array<uint16_t, kTotalSobSlots>> mme_waited(n_mme);
    for (auto& a : mme_waited) a.fill(0u);
    // Dedicated MME Engine ARC-level TPC SOB watermark (`op9` firmware WAIT_SOB only, ).
    // Strictly separate from `mme_waited` (QMAN CQ-level MON_ARM+FENCE3), because QMAN CQ fences
    // do not block the Engine ARC CPU from executing `op9` and reading `s_topk_ids_shared[L]`.
    std::vector<std::array<uint16_t, ChainSyncConfig::kNumTpcSobs>> arc_waited(n_mme);
    for (auto& a : arc_waited) a.fill(0u);
    // P1-4: Overrun side of 15-bit half-ring predicate `((hw - target) & 0x7FFF) < 0x4000`.
    // For each unretired `op9` WAIT_SOB on TPC SOB slot `tpc_slot`, bound the worst-case SOB
    // value reachable from TPC engines not yet causally ordered after that `op9`'s MME signal.
    struct UnretiredOp9Wait {
        uint32_t tpc_slot       = 0u;
        uint16_t tpc_target     = 0u;
        uint32_t max_sob_before = 0u;
        uint32_t mme_slot       = kTotalSobSlots;
        uint16_t mme_target     = 0u;
    };
    std::vector<UnretiredOp9Wait> unretired_op9s;
    auto bind_unreleased_op9s_to_mme_signal = [&](uint32_t mme_slot, uint16_t mme_target) {
        for (auto& uw : unretired_op9s) {
            if (uw.mme_slot == kTotalSobSlots) {
                uw.mme_slot   = mme_slot;
                uw.mme_target = mme_target;
            }
        }
    };
    struct PendingOp9SobPatch {
        size_t            op_index   = 0u;
        WaveOp9SobPatchFn fn{};
        uint8_t           sob_dcore  = 0u;
        uint16_t          sob_id     = 0u;
        uint16_t          sob_target = 0u;
        bool              wait_sob   = false;
    };
    std::vector<PendingOp9SobPatch> pending_op9_sob_patches;
    std::array<uint32_t, 2> op9_cmds_per_eng = {0u, 0u};

    auto qman_seg = [&](uint32_t e) -> MmeEcbStep& {
        if (mme_steps[e].empty() || mme_steps[e].back().is_op9) {
            mme_steps[e].emplace_back();
        }
        return mme_steps[e].back();
    };

    std::array<uint16_t, kTotalSobSlots> sob_counts{};
    uint32_t cur_tpc_slot = 0u;
    uint32_t cur_mme_slot = ChainSyncConfig::kNumTpcSobs;
    uint32_t total_barriers = 0u;
    uint32_t tpc_sob_rollovers = 0u;

    constexpr uint32_t kAllTpcSobMask = (1u << ChainSyncConfig::kNumTpcSobs) - 1u;
    constexpr uint32_t kAllMmeSobMask =
        ((1u << ChainSyncConfig::kNumMmeSobs) - 1u) << ChainSyncConfig::kNumTpcSobs;
    constexpr uint32_t kAllSobMask = kAllTpcSobMask | kAllMmeSobMask;

    auto mark_bound = [](std::vector<uint8_t>& s, std::vector<size_t>& b) {
        if (b.empty() || b.back() != s.size()) b.push_back(s.size());
    };
    auto has_pending_wait_mask = [&](const std::array<uint16_t, kTotalSobSlots>& waited,
                                     const std::array<uint16_t, kTotalSobSlots>& target_sob,
                                     uint32_t slot_mask) -> bool {
        for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
            if (((slot_mask & (1u << sl)) != 0u) && target_sob[sl] > waited[sl]) return true;
        }
        return false;
    };
    const char* grouping = std::getenv("BANZ_GROUP_EQUAL_WAITS");
    const char* inline_box = std::getenv("BANZ_INLINE_FIRST_BOX");
    const bool fold_box = inline_box && std::strcmp(inline_box, "1") == 0;
    uint64_t folded_boxes = 0;
    const bool group_equal_waits = grouping && std::strcmp(grouping, "1") == 0;
    uint32_t merged_waits = 0, emitted_waits = 0;
    auto emit_wait_mask = [&](std::vector<uint8_t>& s, std::vector<size_t>& b,
                              uint16_t mon_id,
                              std::array<uint16_t, kTotalSobSlots>& waited,
                              const std::array<uint16_t, kTotalSobSlots>& target_sob,
                              uint32_t slot_mask) -> bool {
        bool emitted_any = false;
        for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
            if (((slot_mask & (1u << sl)) != 0u) && target_sob[sl] > waited[sl]) {
                const auto arm = group_equal_waits
                    ? consume_wait_group(sl, slot_mask, target_sob, waited, sob_id_for_slot, merged_waits)
                    : make_g2_mon_arm(sob_id_for_slot(sl), target_sob[sl], false);
                ++emitted_waits;
                append_qman_msg_long(s, mon_arm64(mon_id), arm,
                                     /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                append_qman_fence(s, kG2ChainQmanFenceId, 1u, 1u,
                                  /*eb=*/false, /*mb=*/true, /*swtc=*/false);
                mark_bound(s, b);
                waited[sl] = target_sob[sl];
                emitted_any = true;
            }
        }
        return emitted_any;
    };
    auto emit_wait_slots = [&](std::vector<uint8_t>& s, std::vector<size_t>& b,
                               uint16_t mon_id,
                               std::array<uint16_t, kTotalSobSlots>& waited,
                               const std::array<uint16_t, kTotalSobSlots>& target_sob,
                               bool wait_tpc, bool wait_mme) -> bool {
        const uint32_t mask = (wait_tpc ? kAllTpcSobMask : 0u) | (wait_mme ? kAllMmeSobMask : 0u);
        return emit_wait_mask(s, b, mon_id, waited, target_sob, mask);
    };
    auto emit_wreg32_ctrl = [](std::vector<uint8_t>& s, uint16_t reg_off, uint32_t val,
                               bool eb, bool mb) {
        QmanPacketWreg32 pkt{};
        pkt.value       = val;
        pkt.reg_offset  = reg_off;
        pkt.opcode      = kQmanWreg32;
        pkt.eng_barrier = eb ? 1u : 0u;
        pkt.msg_barrier = mb ? 1u : 0u;
        const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
        s.insert(s.end(), p, p + sizeof(pkt));
    };

    // Group rotation & barrier-entry SOB epoch snapshot state (Fable Wave 2 #11/#12).
    uint32_t tpc_group_cursor = 0u;
    std::array<uint16_t, kTotalSobSlots> group_entry_sob{};

    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        const ChainOpSpec& op = ops[oi];
#ifdef BANZ_DEVICE_TIMELINE
        bool traced_lane = false;
#endif
        const bool explicit_same_grp = (op.flags & kChainOpSameGroupAsPrev) != 0u;
        if (!explicit_same_grp) {
            group_entry_sob = sob_counts;
        }

        const bool explicit_sobs = (op.flags & kChainOpExplicitSobSlots) != 0u;
        if (explicit_sobs && ((op.wait_sob_mask & ~kAllSobMask) != 0u)) {
            if (err_msg) {
                *err_msg = "Invalid wait_sob_mask (bits >= 24 set) in prepare_chain at op " + std::to_string(oi);
            }
            return false;
        }

        if (op.kind == ChainOpKind::kNormal && op.engine_group == kScalGroupTpc) {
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
            const TpcChainBoxAssignment box_assign = assign_chain_tpc_engines(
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
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask = explicit_sobs
                                           ? op.wait_sob_mask
                                           : ((want_wait_tpc ? kAllTpcSobMask : 0u) |
                                              (want_wait_mme ? kAllMmeSobMask : 0u));

            struct TpcBox { uint32_t base[5]; uint32_t size[5]; };
            std::vector<std::vector<TpcBox>> per_tpc_boxes(n_tpc);
            uint32_t g_sz[5], b_sz[5];
            for (int d = 0; d < 5; ++d) {
                g_sz[d] = std::max<uint32_t>(1u, tp.grid_size[d]);
                b_sz[d] = std::max<uint32_t>(1u, tp.box_size[d]);
            }
            uint32_t box_idx = 0u;
            for (uint32_t c4 = 0u; c4 < g_sz[4]; c4 += b_sz[4])
            for (uint32_t c3 = 0u; c3 < g_sz[3]; c3 += b_sz[3])
            for (uint32_t c2 = 0u; c2 < g_sz[2]; c2 += b_sz[2])
            for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1])
            for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
                TpcBox bx{};
                bx.base[0] = tp.base_cord[0] + c0; bx.size[0] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
                bx.base[1] = tp.base_cord[1] + c1; bx.size[1] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
                bx.base[2] = tp.base_cord[2] + c2; bx.size[2] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
                bx.base[3] = tp.base_cord[3] + c3; bx.size[3] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
                bx.base[4] = tp.base_cord[4] + c4; bx.size[4] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
                if (op.row_balance.active() && g_sz[2] == 1 && g_sz[3] == 1 && g_sz[4] == 1) {
                    if (op.row_balance.mode == 2u && g_sz[1] == 1) {
                        uint32_t offset = 0u, elems = 0u;
                        const uint32_t n_boxes = (g_sz[0] - 1u) / b_sz[0] + 1u;
                        if (op.row_balance.slice_dim0(g_sz[0], n_boxes, n_tpc,
                                                      box_assign.start_engine, box_idx, offset, elems)) {
                            bx.base[0] = tp.base_cord[0] + offset;
                            bx.size[0] = elems;
                        }
                    } else {
                        uint32_t offset = 0u, rows = 0u;
                        if (op.row_balance.slice((g_sz[0]-1u)/b_sz[0]+1u, g_sz[1], b_sz[1],
                                                 n_tpc, box_assign.start_engine, box_idx, offset, rows)) {
                            bx.base[1] = tp.base_cord[1] + offset;
                            bx.size[1] = rows;
                        }
                    }
                }
                per_tpc_boxes[(box_assign.start_engine + box_idx) % n_tpc].push_back(bx);
                ++box_idx;
            }
            uint32_t active_tpcs = 0u;
            bool any_eng_will_wait = false;
            for (uint32_t t = 0u; t < n_tpc; ++t) {
                if (!per_tpc_boxes[t].empty()) {
                    ++active_tpcs;
                    if (has_pending_wait_mask(tpc_waited[t], wait_target_sob, wait_mask)) {
                        any_eng_will_wait = true;
                    }
                }
            }

            const bool any_prior_sob = std::any_of(sob_counts.begin(), sob_counts.end(), [](uint16_t v) { return v > 0u; });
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
            const BlockTpcNonTensorDesc nt = make_tpc_non_tensor_desc(
                tp.kernel_text_hbm_va,
                tp.srfs.empty() ? nullptr : tp.srfs.data(),
                static_cast<uint32_t>(tp.srfs.size()),
                tp.small_vlm,
                tp.wr_rate_limit_rst_token,
                tp.rd_rate_limit_rst_token);
            const auto* nt_words = reinterpret_cast<const uint32_t*>(&nt);

            auto emit_tpc_box_coords = [&](std::vector<uint8_t>& s, const TpcBox& bx) {
                if (opts.enable_qman_compaction) {
                    // Collapse 10 contiguous WREG32s (0xBAEC..0xBB10, 80 B) into 3 packets (56 B):
                    // WREG32(0xBAEC) + WREG_BULK(0xBAF0, 4 QW = 8 DW) + WREG32(0xBB10).
                    append_qman_wreg32(s, 0xBAECu, bx.base[0], false);
                    const uint32_t mid[8] = {
                        bx.size[0], bx.base[1], bx.size[1], bx.base[2],
                        bx.size[2], bx.base[3], bx.size[3], bx.base[4],
                    };
                    append_qman_wreg_bulk(s, 0xBAF0u, mid, 4u, false);
                    append_qman_wreg32(s, 0xBB10u, bx.size[4], false);
                } else {
                    for (int d = 0; d < 5; ++d) {
                        append_qman_wreg32(s, static_cast<uint16_t>(0xBAECu + d * 8u),      bx.base[d], false);
                        append_qman_wreg32(s, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), bx.size[d], false);
                    }
                }
            };

            bool op_had_wait = false;
            if (opts.enable_qman_delta_compaction) {
                // Wave 24 T1-04: Per-TPC delta-register elision + shared broadcast chunk dedup.
                std::vector<std::vector<uint8_t>> common_pkts(n_tpc);
                std::vector<size_t>               tpc_shared_idx(n_tpc, SIZE_MAX);
                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    const auto& boxes = per_tpc_boxes[t];
                    if (boxes.empty()) continue;
                    const bool single_box_auto = do_signal && opts.use_tpc_auto_signal && (boxes.size() == 1u);
                    auto& cp = common_pkts[t];
                    cp.reserve(256u);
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
                }
                // Deduplicate identical common descriptor packets across active TPCs when broadcast saves bytes.
                constexpr size_t kMaxSharedChunk = 8160u;
                std::vector<bool> grouped(n_tpc, false);
                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    if (grouped[t] || common_pkts[t].empty() || common_pkts[t].size() > kMaxSharedChunk) continue;
                    std::vector<uint32_t> peers;
                    peers.push_back(t);
                    grouped[t] = true;
                    for (uint32_t u = t + 1u; u < n_tpc; ++u) {
                        if (!grouped[u] && common_pkts[u] == common_pkts[t]) {
                            peers.push_back(u);
                            grouped[u] = true;
                        }
                    }
                    const size_t len = common_pkts[t].size();
                    const size_t cnt = peers.size();
                    if (cnt >= 2u) {
                        const size_t broadcast_cost =
                            static_cast<size_t>(align_up_u64(static_cast<uint64_t>(len), 64ULL)) + cnt * 16u;
                        const size_t private_cost = cnt * len;
                        if (broadcast_cost < private_cost) {
                            const size_t sidx = intern_shared_tpc_chunk(common_pkts[t]);
                            for (uint32_t p : peers) tpc_shared_idx[p] = sidx;
                        }
                    }
                }
                for (uint32_t t = 0u; t < n_tpc; ++t) {
                    const auto& boxes = per_tpc_boxes[t];
                    if (boxes.empty()) continue;
                    const bool cold_ic = (tpc_last_isa[t] == 0ULL) ? opts.initial_cold_icache
                                                                   : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                    const bool single_box_auto = do_signal && opts.use_tpc_auto_signal && (boxes.size() == 1u);

                    auto emit_common = [&]() {
                        if (tpc_shared_idx[t] != SIZE_MAX) {
                            TpcEcbStep sh{};
                            sh.is_shared  = true;
                            sh.shared_idx = tpc_shared_idx[t];
                            tpc_delta_steps[t].push_back(std::move(sh));
                        } else if (!common_pkts[t].empty()) {
                            auto& seg = tpc_priv_seg(t);
                            seg.qman_bytes.insert(seg.qman_bytes.end(),
                                                  common_pkts[t].begin(), common_pkts[t].end());
                            mark_bound(seg.qman_bytes, seg.qman_bounds);
                        }
                    };
                    auto emit_box_delta = [&](const TpcBox& bx) {
                        auto& seg = tpc_priv_seg(t);
                        const uint32_t box_dw[10] = {
                            bx.base[0], bx.size[0], bx.base[1], bx.size[1], bx.base[2],
                            bx.size[2], bx.base[3], bx.size[3], bx.base[4], bx.size[4],
                        };
                        emit_delta_reg_range(seg.qman_bytes, 0xBAECu, box_dw, 10u,
                                             tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                             kTpcShadowBaseReg);
                        if (!seg.qman_bytes.empty()) {
                            mark_bound(seg.qman_bytes, seg.qman_bounds);
                        }
                    };
                    auto emit_tpc_cmd_delta = [&](bool eb) {
                        auto& seg = tpc_priv_seg(t);
                        uint32_t tpc_cmd_val = cold_ic ? 0x0Fu : 0x0Eu;
                        if (opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL) {
                            append_qman_wreg32(seg.qman_bytes, kRegTpcIcacheBaseLo,
                                               static_cast<uint32_t>(tp.kernel_text_hbm_va & 0xFFFFFFFFULL), false);
                            append_qman_wreg32(seg.qman_bytes, kRegTpcIcacheBaseHi,
                                               static_cast<uint32_t>(tp.kernel_text_hbm_va >> 32), false);
                            tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                        }
                        emit_wreg32_ctrl(seg.qman_bytes, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true);
                        if (!seg.qman_bytes.empty()) {
                            mark_bound(seg.qman_bytes, seg.qman_bounds);
                        }
                    };

                    if (opts.enable_shadow_preload) {
                        emit_common();
                        emit_box_delta(boxes[0]);
                        {
                            auto& seg = tpc_priv_seg(t);
                            if (emit_wait_mask(seg.qman_bytes, seg.qman_bounds,
                                               sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                        }
                        emit_tpc_cmd_delta(/*eb=*/tpc_pending_eb[t]);
                        tpc_pending_eb[t] = false;
                    } else {
                        {
                            auto& seg = tpc_priv_seg(t);
                            if (emit_wait_mask(seg.qman_bytes, seg.qman_bounds,
                                               sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                        }
                        emit_common();
                        emit_box_delta(boxes[0]);
                        emit_tpc_cmd_delta(/*eb=*/true);
                        tpc_pending_eb[t] = false;
                    }

                    // Box 0 execute
                    {
                        auto& seg = tpc_priv_seg(t);
#ifdef BANZ_DEVICE_TIMELINE
                        if (!traced_lane && queue_probe.base) {
                            queue_probe.emit(seg.qman_bytes,oi,0,t);
                            mark_bound(seg.qman_bytes,seg.qman_bounds);
                        }
#endif
                        append_qman_wreg32(seg.qman_bytes, kRegTpcExecute, 1u, false);
                        if (boxes.size() == 1u && do_signal && !opts.use_tpc_auto_signal) {
                            seg.last_ctl_off = seg.qman_bytes.size() + 4u;
                            append_qman_msg_long(seg.qman_bytes, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                 /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (opts.enable_tpc_shadow_preload_fix && opts.enable_shadow_preload && single_box_auto) {
                            tpc_pending_eb[t] = true;
                            seg.last_ctl_off  = SIZE_MAX;
                        } else {
                            seg.last_ctl_off = seg.qman_bytes.size() + 4u;
                            append_qman_nop(seg.qman_bytes, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                        mark_bound(seg.qman_bytes, seg.qman_bounds);
                    }

                    // Additional boxes 1..K-1 (if any)
                    for (size_t bi = 1u; bi < boxes.size(); ++bi) {
                        const bool is_last_box = (bi + 1u == boxes.size());
                        auto& seg = tpc_priv_seg(t);
                        if (is_last_box && do_signal && opts.use_tpc_auto_signal) {
                            const uint32_t last_sync[2] = {0x80000001u, sob_lbu32(sig_sob)};
                            emit_delta_reg_range(seg.qman_bytes, kRegTpcSyncObjMessage, last_sync, 2u,
                                                 tpc_shadow_vals[t].data(), tpc_shadow_valid[t].data(),
                                                 kTpcShadowBaseReg);
                        }
                        emit_box_delta(boxes[bi]);
                        append_qman_wreg32(seg.qman_bytes, kRegTpcExecute, 1u, false);
                        if (is_last_box && do_signal && !opts.use_tpc_auto_signal) {
                            seg.last_ctl_off = seg.qman_bytes.size() + 4u;
                            append_qman_msg_long(seg.qman_bytes, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                                 /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        } else if (is_last_box && opts.enable_tpc_shadow_preload_fix &&
                                   opts.enable_shadow_preload && opts.use_tpc_auto_signal) {
                            tpc_pending_eb[t] = true;
                            seg.last_ctl_off  = SIZE_MAX;
                        } else {
                            seg.last_ctl_off = seg.qman_bytes.size() + 4u;
                            append_qman_nop(seg.qman_bytes, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            tpc_pending_eb[t] = false;
                        }
                        mark_bound(seg.qman_bytes, seg.qman_bounds);
                    }
#ifdef BANZ_DEVICE_TIMELINE
                    if (!traced_lane && queue_probe.base) {
                        auto& seg = tpc_priv_seg(t);
                        seg.last_ctl_off = seg.qman_bytes.size()+4u;
                        queue_probe.emit(seg.qman_bytes,oi,1,t);
                        mark_bound(seg.qman_bytes,seg.qman_bounds);
                        traced_lane = true;
                    }
#endif
                    tpc_last_isa[t] = tp.kernel_text_hbm_va;
                }
            } else for (uint32_t t = 0u; t < n_tpc; ++t) {
                const auto& boxes = per_tpc_boxes[t];
                if (boxes.empty()) continue;
                auto& s = tpc_streams[t];
                auto& b = tpc_bounds[t];
                const bool cold_ic = (tpc_last_isa[t] == 0ULL) ? opts.initial_cold_icache
                                                               : (tpc_last_isa[t] != tp.kernel_text_hbm_va);
                const bool single_box_auto = do_signal && opts.use_tpc_auto_signal && (boxes.size() == 1u);

                auto emit_desc_and_box0 = [&]() {
                    for (size_t ti = 0u; ti < tp.tensors.size(); ++ti) {
                        const uint16_t tbase = static_cast<uint16_t>(kRegTpcTensor0Base + ti * sizeof(BlockTpcTensor));
                        const auto* tw = reinterpret_cast<const uint32_t*>(&tp.tensors[ti]);
                        append_qman_wreg32(s, tbase, tw[0], false);
                        append_qman_wreg_bulk(s, static_cast<uint16_t>(tbase + 4u), tw + 1, 9u, false);
                        append_qman_wreg32(s, static_cast<uint16_t>(tbase + 76u), tw[19], false);
                        mark_bound(s, b);
                    }
                    append_qman_wreg32(s, kRegTpcSyncObjMessage, single_box_auto ? 0x80000001u : 0x80000000u, false);
                    append_qman_wreg32(s, kRegTpcSyncObjAddr,    single_box_auto ? sob_lbu32(sig_sob) : sync_cfg.tpc_sink_sob_lbw, false);
                    append_qman_wreg32(s, kRegTpcNonTensorBase,  nt_words[0], false);
                    if (fold_box) {
                        // The bulk already writes the ten coordinate registers.
                        // Fill them per engine before emission. Later boxes still
                        // need their own writes between execute commands.
                        static_assert(offsetof(BlockTpcNonTensorDesc, tid_base_dim_0) == 8);
                        static_assert(offsetof(BlockTpcNonTensorDesc, tid_size_dim_4) == 44);
                        uint32_t words[53];
                        std::memcpy(words, &nt, sizeof(words));
                        for (unsigned d = 0; d < 5; ++d) {
                            words[2 + 2*d] = boxes[0].base[d];
                            words[3 + 2*d] = boxes[0].size[d];
                        }
                        append_qman_wreg_bulk(s, static_cast<uint16_t>(kRegTpcNonTensorBase + 4u), words + 1, 26u, false);
                        ++folded_boxes;
                    } else {
                        append_qman_wreg_bulk(s, static_cast<uint16_t>(kRegTpcNonTensorBase + 4u), nt_words + 1, 26u, false);
                        emit_tpc_box_coords(s, boxes[0]);
                    }
                    mark_bound(s, b);
                };
                auto emit_tpc_cmd = [&](bool eb) {
                    uint32_t tpc_cmd_val = cold_ic ? 0x0Fu : 0x0Eu;
                    if (opts.enable_tpc_icache_prefetch && cold_ic && tp.kernel_text_hbm_va != 0ULL) {
                        append_qman_wreg32(s, kRegTpcIcacheBaseLo,
                                           static_cast<uint32_t>(tp.kernel_text_hbm_va & 0xFFFFFFFFULL), false);
                        append_qman_wreg32(s, kRegTpcIcacheBaseHi,
                                           static_cast<uint32_t>(tp.kernel_text_hbm_va >> 32), false);
                        tpc_cmd_val |= kTpcCmdIcachePref64Kb;
                    }
                    emit_wreg32_ctrl(s, kRegTpcCmd, tpc_cmd_val, eb, /*mb=*/true);
                    mark_bound(s, b);
                };

                if (opts.enable_shadow_preload) {
                    emit_desc_and_box0();
                    if (emit_wait_mask(s, b, sync_cfg.mon_tpc[t], tpc_waited[t], wait_target_sob, wait_mask)) {
                        op_had_wait = true;
                    }
                    // When prior single_box_auto op omitted its trailing NOP(EB=1), latch EB=1 right here
                    // on TPC_CMD so shadow preload + MON_ARM overlapped 100% with the prior op while cache
                    // invalidation & local FIFO ordering remain strictly safe!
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
                    queue_probe.emit(s,oi,0,t);
                    mark_bound(s,b);
                }
#endif
                append_qman_wreg32(s, kRegTpcExecute, 1u, false);
                if (boxes.size() == 1u && do_signal && !opts.use_tpc_auto_signal) {
                    tpc_last_ctl[t] = s.size() + 4u;
                    append_qman_msg_long(s, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                         /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                    tpc_pending_eb[t] = false;
                } else if (opts.enable_tpc_shadow_preload_fix && opts.enable_shadow_preload && single_box_auto) {
                    // Wave 23 shadow-preload fix: omit spurious NOP(EB=1, MB=1) after kRegTpcExecute!
                    // Gaudi 2 TPC HW auto-signals `sig_sob` and latches shadow regs on kRegTpcExecute,
                    // letting QMAN immediately preload op i+1's descriptors & arm MON_ARM concurrently.
                    tpc_pending_eb[t] = true;
                    tpc_last_ctl[t]   = SIZE_MAX;
                } else {
                    tpc_last_ctl[t] = s.size() + 4u;
                    append_qman_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                    tpc_pending_eb[t] = false;
                }
                mark_bound(s, b);

                // Additional boxes 1..K-1 (if any)
                for (size_t bi = 1u; bi < boxes.size(); ++bi) {
                    const bool is_last_box = (bi + 1u == boxes.size());
                    if (is_last_box && do_signal && opts.use_tpc_auto_signal) {
                        append_qman_wreg32(s, kRegTpcSyncObjMessage, 0x80000001u, false);
                        append_qman_wreg32(s, kRegTpcSyncObjAddr,    sob_lbu32(sig_sob), false);
                    }
                    emit_tpc_box_coords(s, boxes[bi]);
                    append_qman_wreg32(s, kRegTpcExecute, 1u, false);
                    if (is_last_box && do_signal && !opts.use_tpc_auto_signal) {
                        tpc_last_ctl[t] = s.size() + 4u;
                        append_qman_msg_long(s, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                             /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        tpc_pending_eb[t] = false;
                    } else if (is_last_box && opts.enable_tpc_shadow_preload_fix &&
                               opts.enable_shadow_preload && opts.use_tpc_auto_signal) {
                        tpc_pending_eb[t] = true;
                        tpc_last_ctl[t]   = SIZE_MAX;
                    } else {
                        tpc_last_ctl[t] = s.size() + 4u;
                        append_qman_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        tpc_pending_eb[t] = false;
                    }
                    mark_bound(s, b);
                }
#ifdef BANZ_DEVICE_TIMELINE
                if (!traced_lane && queue_probe.base) {
                    tpc_last_ctl[t] = s.size()+4u;
                    queue_probe.emit(s,oi,1,t);
                    mark_bound(s,b);
                    traced_lane = true;
                }
#endif
                tpc_last_isa[t] = tp.kernel_text_hbm_va;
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
                            if (do_signal && uw.tpc_slot == sig_slot && !per_tpc_boxes[t].empty()) {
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
            const bool want_wait_tpc = (op.wait_before == ChainBarrierMode::kWaitTpc ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const bool want_wait_mme = (op.wait_before == ChainBarrierMode::kWaitMme ||
                                        op.wait_before == ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask = explicit_sobs
                                           ? op.wait_sob_mask
                                           : ((want_wait_tpc ? kAllTpcSobMask : 0u) |
                                              (want_wait_mme ? kAllMmeSobMask : 0u));
            const MmeDescriptorTemplate& tmpl = *op.mme_tmpl;
            std::vector<const MmeEngineDesc*> per_eng[2];
            MmeEngineDesc fallback_desc{};
            if (!tmpl.descs.empty()) {
                for (const auto& ed : tmpl.descs) {
                    if (ed.engine_id >= n_mme) {
                        if (err_msg) *err_msg = "Unsupported MME engine_id=" + std::to_string(ed.engine_id);
                        return false;
                    }
                    per_eng[ed.engine_id].push_back(&ed);
                }
                for (uint32_t e = 0u; e < n_mme; ++e) {
                    std::sort(per_eng[e].begin(), per_eng[e].end(),
                              [](const MmeEngineDesc* a, const MmeEngineDesc* b) { return a->activation < b->activation; });
                }
            } else {
                fallback_desc.dwords = tmpl.dwords;
                for (uint32_t e = 0u; e < n_mme; ++e) per_eng[e].push_back(&fallback_desc);
            }
            uint32_t active_mmes = 0u;
            bool any_eng_will_wait = false;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if (!per_eng[e].empty()) {
                    ++active_mmes;
                    if (has_pending_wait_mask(mme_waited[e], mme_wait_sob, wait_mask)) {
                        any_eng_will_wait = true;
                    }
                }
            }
            const bool any_prior_sob = std::any_of(sob_counts.begin(), sob_counts.end(), [](uint16_t v) { return v > 0u; });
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
            for (uint32_t e = 0u; e < n_mme; ++e) {
                const auto& list = per_eng[e];
                if (list.empty()) continue;
                auto& seg = qman_seg(e);
                auto& s = seg.qman_bytes;
                auto& b = seg.qman_bounds;
                for (size_t ai = 0u; ai < list.size(); ++ai) {
                    const bool is_last_act = (ai + 1u == list.size());
                    const bool use_mme_auto_sig = opts.enable_mme_hw_autosignal && is_last_act && do_signal;
                    MmeDescriptorTemplate tmp = tmpl;
                    tmp.dwords = list[ai]->dwords;
                    std::array<uint32_t, kGaudi2MmeDescDwords> patched{};
                    if (!tmp.patch_into(op.mme_addr_a, op.mme_addr_b, op.mme_addr_c,
                                        use_mme_auto_sig ? sob_lbu32(sig_sob) : 0u, patched,
                                        op.mme_addr_cout1,
                                        list[ai]->delta_a, list[ai]->delta_b,
                                        list[ai]->delta_c, list[ai]->delta_cout1)) {
                        if (err_msg) *err_msg = "MME dual-output storeEn1=1 without mme_addr_cout1 in prepare_chain";
                        return false;
                    }
                    if (use_mme_auto_sig) {
                        // Wave 23 native MME HW SyncObject auto-signal (dw[80..82] = 0xB148..0xB150):
                        // Enable signalEn0 (bit 6 = 0x40), keep signalEn1/slaveSignalEn cleared,
                        // stamp so0Addr (LBU32) and so0Val (+1 atomic SOB inc).
                        if ((patched[80] & 0x3Fu) == 0u) {
                            patched[80] = 0x0001BF7Fu;
                        } else {
                            patched[80] = (patched[80] & ~(0x4000u | 0x20000u)) | 0x40u;
                        }
                        patched[81] = sob_lbu32(sig_sob);
                        patched[82] = make_g2_sob_inc(1u);
                    } else {
                        patched[80] &= ~(0x40u | 0x4000u | 0x20000u);
                    }

                    auto emit_regs = [&]() {
                        if (!opts.omit_mme_qman_delay) {
                            const uint32_t qd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
                            const auto* dp = reinterpret_cast<const uint8_t*>(qd);
                            s.insert(s.end(), dp, dp + sizeof(qd));
                        }
                        if (opts.enable_qman_delta_compaction) {
                            // Wave 24 T1-04: Per-MME delta-register elision (always full 91 QW on chain entry or post-op9).
                            emit_delta_reg_range(s, kRegMmeBaseAddrCout1Lo, patched.data(), kGaudi2MmeDescDwords,
                                                 mme_shadow_vals[e].data(), mme_shadow_valid[e].data(),
                                                 kRegMmeBaseAddrCout1Lo);
                        } else if (opts.enable_qman_compaction) {
                            // Wave 23 QMAN compaction: collapse 3 contiguous WREG_BULKs (1+3+87 QW)
                            // into 1 single WREG_BULK(0xB008, 91 QW = 182 DW = 736 B)!
                            append_qman_wreg_bulk(s, kRegMmeBaseAddrCout1Lo, patched.data(), 91u, false);
                        } else {
                            append_qman_wreg_bulk(s, kRegMmeBaseAddrCout1Lo,        patched.data() + 0, 1u, false);
                            append_qman_wreg_bulk(s, kRegMmeBaseAddrCout1Lo + 0x8,  patched.data() + 2, 3u, false);
                            append_qman_wreg_bulk(s, kRegMmeBaseAddrCout1Lo + 0x20, patched.data() + 8, 87u, false);
                        }
                        mark_bound(s, b);
                    };

                    if (ai == 0u) {
                        if (opts.enable_shadow_preload) {
                            emit_regs();
                            if (emit_wait_mask(s, b, sync_cfg.mon_mme[e], mme_waited[e], mme_wait_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                        } else {
                            if (emit_wait_mask(s, b, sync_cfg.mon_mme[e], mme_waited[e], mme_wait_sob, wait_mask)) {
                                op_had_wait = true;
                            }
                            emit_regs();
                        }
                    } else {
                        emit_regs();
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
                        append_qman_wreg32(s, kRegMmeCtrlLoCmd, kMmeCommitAllMask, false);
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
                            append_qman_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                            mme_pending_eb[e] = false;
                            mme_pending_b2b_op[e] = nullptr;
                            mme_inflight[e].clear();
                        }
                    } else if (is_last_act && do_signal) {
                        seg.last_ctl_off = s.size() + 4u;
                        append_qman_msg_long(s, sob_addr64(sig_sob), make_g2_sob_inc(1u),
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
                        append_qman_nop(s, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        ++mme_eb_emitted_cnt;
                        mme_pending_eb[e] = false;
                        mme_pending_b2b_op[e] = nullptr;
                        mme_inflight[e].clear();
                    }
                    mark_bound(s, b);
                }
            }
            if (op_had_wait) ++total_barriers;
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + active_mmes);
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
            const bool any_prior_sob = std::any_of(sob_counts.begin(), sob_counts.end(), [](uint16_t v) { return v > 0u; });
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
                    if (mme_pending_eb[e]) {
                        pre.last_ctl_off = pre.qman_bytes.size() + 4u;
                        append_qman_nop(pre.qman_bytes, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                        mark_bound(pre.qman_bytes, pre.qman_bounds);
                        mme_pending_eb[e] = false;
                        mme_pending_b2b_op[e] = nullptr;
                        mme_inflight[e].clear();
                    }
                    const uint32_t eff_wait_mask =
                        (spec.even_odd_2mme && e >= num_slots && need_op9_wait_sob)
                            ? (wait_mask | (1u << op9_tpc_slot))
                            : wait_mask;
                    if (emit_wait_mask(pre.qman_bytes, pre.qman_bounds, sync_cfg.mon_mme[e],
                                       mme_waited[e], mme_wait_sob, eff_wait_mask)) {
                        op_had_wait = true;
                    }
                    if (spec.skip_static_desc_for_v5_dyn && opts.enable_mme_hw_autosignal) {
                        // Guarantee dw[80].signalEn0=0 even if slot 0 is NULL_DESC (0x3FF) and skips tier_qman_blob.
                        append_qman_wreg32(pre.qman_bytes, kRegMmeBaseAddrCout1Lo + 80u * 4u,
                                           0x0001BF3Fu, /*swtc=*/false);
                        mark_bound(pre.qman_bytes, pre.qman_bounds);
                    }
                    if (pre.qman_bytes.empty()) {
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
                            MmeDescriptorTemplate tmp = st;
                            tmp.dwords = slot_list[ai]->dwords;
                            std::array<uint32_t, kGaudi2MmeDescDwords> patched{};
                            if (!tmp.patch_into(sb.addr_a, spec.fallback_b_va, sb.addr_c, /*sob_addr=*/0u, patched,
                                                sb.addr_cout1,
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
                            MmeEcbStep setup_step{};
                            setup_step.is_op9 = false;
                            setup_step.qman_bytes.reserve(800u);
                            if (!opts.omit_mme_qman_delay) {
                                const uint32_t qd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
                                const auto* dp = reinterpret_cast<const uint8_t*>(qd);
                                setup_step.qman_bytes.insert(setup_step.qman_bytes.end(), dp, dp + sizeof(qd));
                            }
                            if (opts.enable_qman_compaction) {
                                if (spec.fallback_b_va == 0ULL) {
                                    // Still strictly skip 0xB020/0xB024 (patched[6..7]), collapsing Cout1+Cout0+A into 1 WREG_BULK(3 QW).
                                    append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo,
                                                          patched.data() + 0, 3u, false);
                                    append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo + 0x20u,
                                                          patched.data() + 8, 87u, false);
                                } else {
                                    append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo,
                                                          patched.data() + 0, 91u, false);
                                }
                            } else {
                                append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo,
                                                      patched.data() + 0, 1u, false);
                                if (spec.fallback_b_va == 0ULL) {
                                    // Skip 0xB020/0xB024 completely; op9 writes B_LO/B_HI directly before 0xB004.
                                    append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo + 0x8u,
                                                          patched.data() + 2, 2u, false);
                                } else {
                                    append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo + 0x8u,
                                                          patched.data() + 2, 3u, false);
                                }
                                append_qman_wreg_bulk(setup_step.qman_bytes, kRegMmeBaseAddrCout1Lo + 0x20u,
                                                      patched.data() + 8, 87u, false);
                            }
                            mark_bound(setup_step.qman_bytes, setup_step.qman_bounds);
                            mme_steps[e].push_back(std::move(setup_step));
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
                        mme_steps[e].push_back(std::move(op9_step));
                        ++op9_cmds_per_eng[e];
                    }
                }

                // Trailing 16B QMAN_MSG_LONG(sig_mme_sob += 1, EB=1, MB=1) or 8B QMAN_NOP(EB=1, MB=1)
                // wakes downstream TPC ops cleanly inside the SAME PreparedChain!
                auto& post = qman_seg(e);
                if (do_signal) {
                    post.last_ctl_off = post.qman_bytes.size() + 4u;
                    append_qman_msg_long(post.qman_bytes, sob_addr64(sig_sob), make_g2_sob_inc(1u),
                                         /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                } else {
                    post.last_ctl_off = post.qman_bytes.size() + 4u;
                    append_qman_nop(post.qman_bytes, /*eb=*/true, /*mb=*/true, /*swtc=*/false);
                }
                mme_pending_eb[e] = false;
                mme_pending_b2b_op[e] = nullptr;
                mme_inflight[e].clear();
                mark_bound(post.qman_bytes, post.qman_bounds);
                // Wave 24 T1-04 fail-closed: op9 firmware mutates MME registers outside QMAN stream;
                // invalidate shadow state so the next normal MME op re-emits full 182-DW descriptor.
                if (opts.enable_qman_delta_compaction) {
                    mme_shadow_valid[e].fill(0u);
                }
            }
            if (op_had_wait) ++total_barriers;
            if (do_signal) {
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + active_mmes);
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
    std::vector<uint16_t> used_sobs;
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
            emit_wait_slots(tail.qman_bytes, tail.qman_bounds, sync_cfg.mon_mme[0], mme_waited[0], sob_counts, true, true);
            for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                const bool need_eb = (ui == 0u) && mme_pending_eb[0];
                tail.last_ctl_off = tail.qman_bytes.size() + 4u;
                append_qman_msg_long(tail.qman_bytes, sob_addr64(used_sobs[ui]), 0u,
                                     /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                mark_bound(tail.qman_bytes, tail.qman_bounds);
            }
            mme_pending_eb[0] = false;
        } else if (tpc_op_cnt > 0u) {
            if (opts.enable_qman_delta_compaction) {
                auto& tail = tpc_priv_seg(0u);
                emit_wait_slots(tail.qman_bytes, tail.qman_bounds, sync_cfg.mon_tpc[0], tpc_waited[0], sob_counts, true, false);
                for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                    const bool need_eb = (ui == 0u) && tpc_pending_eb[0];
                    tail.last_ctl_off = tail.qman_bytes.size() + 4u;
                    append_qman_msg_long(tail.qman_bytes, sob_addr64(used_sobs[ui]), 0u,
                                         /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                    mark_bound(tail.qman_bytes, tail.qman_bounds);
                }
                tpc_pending_eb[0] = false;
            } else {
                emit_wait_slots(tpc_streams[0], tpc_bounds[0], sync_cfg.mon_tpc[0], tpc_waited[0], sob_counts, true, false);
                for (size_t ui = 0u; ui < used_sobs.size(); ++ui) {
                    const bool need_eb = (ui == 0u) && tpc_pending_eb[0];
                    tpc_last_ctl[0] = tpc_streams[0].size() + 4u;
                    append_qman_msg_long(tpc_streams[0], sob_addr64(used_sobs[ui]), 0u,
                                         /*eb=*/need_eb, /*mb=*/true, /*swtc=*/false);
                    mark_bound(tpc_streams[0], tpc_bounds[0]);
                }
                tpc_pending_eb[0] = false;
            }
        }
    }

    // Finalize SWTC=1 on exactly the last packet of every TPC engine.
    auto finalize_tpc_swtc = [&]() {
        if (opts.enable_qman_delta_compaction) {
            for (uint32_t e = 0u; e < n_tpc; ++e) {
                bool set_done = false;
                if (!tpc_delta_steps[e].empty() && !tpc_delta_steps[e].back().is_shared &&
                    tpc_delta_steps[e].back().last_ctl_off != SIZE_MAX) {
                    auto& back = tpc_delta_steps[e].back();
                    uint32_t ctl = 0u;
                    std::memcpy(&ctl, back.qman_bytes.data() + back.last_ctl_off, sizeof(ctl));
                    ctl |= (1u << 30); // QMAN swtc bit
                    if (tpc_pending_eb[e]) ctl |= (1u << 29); // QMAN eng_barrier bit
                    std::memcpy(back.qman_bytes.data() + back.last_ctl_off, &ctl, sizeof(ctl));
                    tpc_pending_eb[e] = false;
                    set_done = true;
                }
                if (!set_done) {
                    auto& tail = tpc_priv_seg(e);
                    tail.last_ctl_off = tail.qman_bytes.size() + 4u;
                    append_qman_nop(tail.qman_bytes, /*eb=*/tpc_pending_eb[e], /*mb=*/true, /*swtc=*/true);
                    mark_bound(tail.qman_bytes, tail.qman_bounds);
                    tpc_pending_eb[e] = false;
                }
            }
            return;
        }
        for (size_t e = 0u; e < tpc_streams.size(); ++e) {
            if (tpc_streams[e].empty() || tpc_last_ctl[e] == SIZE_MAX) {
                append_qman_nop(tpc_streams[e], /*eb=*/tpc_pending_eb[e], /*mb=*/true, /*swtc=*/true);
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
            bool set_done = false;
            if (!mme_steps[e].empty() && !mme_steps[e].back().is_op9 &&
                mme_steps[e].back().last_ctl_off != SIZE_MAX) {
                auto& back = mme_steps[e].back();
                uint32_t ctl = 0u;
                std::memcpy(&ctl, back.qman_bytes.data() + back.last_ctl_off, sizeof(ctl));
                ctl |= (1u << 30);
                if (mme_pending_eb[e]) ctl |= (1u << 29);
                std::memcpy(back.qman_bytes.data() + back.last_ctl_off, &ctl, sizeof(ctl));
                mme_pending_eb[e] = false;
                set_done = true;
            }
            if (!set_done) {
                auto& tail = qman_seg(e);
                tail.last_ctl_off = tail.qman_bytes.size() + 4u;
                append_qman_nop(tail.qman_bytes, /*eb=*/mme_pending_eb[e], /*mb=*/true, /*swtc=*/true);
                mark_bound(tail.qman_bytes, tail.qman_bounds);
                mme_pending_eb[e] = false;
            }
        }
    };

    auto build_tpc_group_img = [&](std::vector<uint8_t>& out_img,
                                   uint16_t& out_stat_ch,
                                   uint16_t& out_eng_off_ch,
                                   bool& out_single_stat) -> bool {
        constexpr size_t kMaxChunk = 8160u;
        if (opts.enable_qman_delta_compaction) {
            struct DeltaChunk {
                bool     is_shared = false;
                uint32_t rel_off   = 0u;
                size_t   step_idx  = 0u;
                size_t   src_off   = 0u;
                size_t   len       = 0u;
            };
            const size_t ne = n_tpc;
            std::vector<uint32_t> shared_rel_off(shared_tpc_chunks.size(), 0u);
            uint64_t cur_rel = 0ULL;
            for (size_t si = 0u; si < shared_tpc_chunks.size(); ++si) {
                if (shared_tpc_chunks[si].empty() || shared_tpc_chunks[si].size() > kMaxChunk ||
                    cur_rel > 0xFFFFFFFFULL) {
                    return false;
                }
                shared_rel_off[si] = static_cast<uint32_t>(cur_rel);
                cur_rel = align_up_u64(cur_rel + shared_tpc_chunks[si].size(), 64ULL);
            }
            std::vector<std::vector<DeltaChunk>> chunks(ne);
            for (size_t e = 0u; e < ne; ++e) {
                for (size_t st_i = 0u; st_i < tpc_delta_steps[e].size(); ++st_i) {
                    const auto& step = tpc_delta_steps[e][st_i];
                    if (step.is_shared) {
                        chunks[e].push_back(DeltaChunk{
                            true, shared_rel_off[step.shared_idx], step.shared_idx, 0u,
                            shared_tpc_chunks[step.shared_idx].size()});
                    } else {
                        if (step.qman_bytes.empty()) continue;
                        size_t pos = 0u;
                        const auto& bd = step.qman_bounds;
                        for (size_t bi = 0u; bi < bd.size(); ) {
                            size_t end_pos = pos;
                            while (bi < bd.size() && (bd[bi] - pos) <= kMaxChunk) {
                                end_pos = bd[bi];
                                ++bi;
                            }
                            if (end_pos == pos || cur_rel > 0xFFFFFFFFULL) return false;
                            chunks[e].push_back(DeltaChunk{
                                false, static_cast<uint32_t>(cur_rel), st_i, pos, end_pos - pos});
                            cur_rel = align_up_u64(cur_rel + (end_pos - pos), 64ULL);
                            pos = end_pos;
                        }
                        if (pos != step.qman_bytes.size()) return false;
                    }
                }
            }
            uint32_t max_ch = 1u;
            for (size_t e = 0u; e < ne; ++e) {
                EngineEcbBuilder pr;
                pr.begin(true);
                for (const auto& c : chunks[e]) {
                    pr.emit_static_desc(static_cast<uint8_t>(e), 1u, 0u, static_cast<uint16_t>(c.len), false);
                }
                pr.finish_256();
                if (pr.has_error()) return false;
                max_ch = std::max(max_ch, pr.chunk_count());
            }
            if (max_ch > 0xFFFFu) return false;
            const uint32_t per_eng_bytes = max_ch * kEcbChunkBytes;
            const uint32_t payload_base  = kEcbChunkBytes + static_cast<uint32_t>(ne) * per_eng_bytes;
            const uint64_t total_bytes64 = align_up_u64(static_cast<uint64_t>(payload_base) + cur_rel,
                                                        static_cast<uint64_t>(kEcbChunkBytes));
            if (total_bytes64 > (64ULL * 1024ULL * 1024ULL)) return false;
            out_img.assign(static_cast<size_t>(total_bytes64), 0u);

            EngineEcbBuilder dyn;
            dyn.begin(true);
            dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
            dyn.finish_256();
            if (dyn.has_error() || dyn.size() != kEcbChunkBytes) return false;
            std::memcpy(out_img.data(), dyn.bytes().data(), kEcbChunkBytes);

            for (size_t si = 0u; si < shared_tpc_chunks.size(); ++si) {
                std::memcpy(out_img.data() + payload_base + shared_rel_off[si],
                            shared_tpc_chunks[si].data(), shared_tpc_chunks[si].size());
            }
            for (size_t e = 0u; e < ne; ++e) {
                EngineEcbBuilder sb;
                sb.begin(true);
                for (const auto& c : chunks[e]) {
                    sb.emit_static_desc(static_cast<uint8_t>(e), 1u,
                                        payload_base + c.rel_off,
                                        static_cast<uint16_t>(c.len), false);
                }
                sb.pad_to_chunks(max_ch);
                if (sb.has_error() || sb.size() != per_eng_bytes) return false;
                std::memcpy(out_img.data() + kEcbChunkBytes + e * per_eng_bytes, sb.bytes().data(), per_eng_bytes);
                for (const auto& c : chunks[e]) {
                    if (!c.is_shared) {
                        std::memcpy(out_img.data() + payload_base + c.rel_off,
                                    tpc_delta_steps[e][c.step_idx].qman_bytes.data() + c.src_off, c.len);
                    }
                }
            }
            out_stat_ch     = 1u;
            out_eng_off_ch  = static_cast<uint16_t>(max_ch);
            out_single_stat = (max_ch == 1u);
            return true;
        }
        struct Chunk { uint32_t rel_off; size_t src_off; size_t len; };
        const size_t ne = tpc_streams.size();
        std::vector<std::vector<Chunk>> chunks(ne);
        uint64_t cur_rel = 0ULL;
        for (size_t e = 0u; e < ne; ++e) {
            size_t pos = 0u;
            const auto& bd = tpc_bounds[e];
            for (size_t bi = 0u; bi < bd.size(); ) {
                size_t end_pos = pos;
                while (bi < bd.size() && (bd[bi] - pos) <= kMaxChunk) {
                    end_pos = bd[bi];
                    ++bi;
                }
                if (end_pos == pos || cur_rel > 0xFFFFFFFFULL) return false;
                chunks[e].push_back(Chunk{static_cast<uint32_t>(cur_rel), pos, end_pos - pos});
                cur_rel = align_up_u64(cur_rel + (end_pos - pos), 64ULL);
                pos = end_pos;
            }
            if (pos != tpc_streams[e].size()) return false;
        }
        uint32_t max_ch = 1u;
        for (size_t e = 0u; e < ne; ++e) {
            EngineEcbBuilder pr;
            pr.begin(true);
            for (const auto& c : chunks[e]) {
                pr.emit_static_desc(static_cast<uint8_t>(e), 1u, 0u, static_cast<uint16_t>(c.len), false);
            }
            pr.finish_256();
            if (pr.has_error()) return false;
            max_ch = std::max(max_ch, pr.chunk_count());
        }
        if (max_ch > 0xFFFFu) return false;
        const uint32_t per_eng_bytes = max_ch * kEcbChunkBytes;
        const uint32_t payload_base  = kEcbChunkBytes + static_cast<uint32_t>(ne) * per_eng_bytes;
        const uint64_t total_bytes64 = align_up_u64(static_cast<uint64_t>(payload_base) + cur_rel,
                                                    static_cast<uint64_t>(kEcbChunkBytes));
        if (total_bytes64 > (64ULL * 1024ULL * 1024ULL)) return false;
        out_img.assign(static_cast<size_t>(total_bytes64), 0u);

        EngineEcbBuilder dyn;
        dyn.begin(true);
        dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
        dyn.finish_256();
        if (dyn.has_error() || dyn.size() != kEcbChunkBytes) return false;
        std::memcpy(out_img.data(), dyn.bytes().data(), kEcbChunkBytes);

        for (size_t e = 0u; e < ne; ++e) {
            EngineEcbBuilder sb;
            sb.begin(true);
            for (const auto& c : chunks[e]) {
                sb.emit_static_desc(static_cast<uint8_t>(e), 1u,
                                    payload_base + c.rel_off,
                                    static_cast<uint16_t>(c.len), false);
            }
            sb.pad_to_chunks(max_ch);
            if (sb.has_error() || sb.size() != per_eng_bytes) return false;
            std::memcpy(out_img.data() + kEcbChunkBytes + e * per_eng_bytes, sb.bytes().data(), per_eng_bytes);
            for (const auto& c : chunks[e]) {
                std::memcpy(out_img.data() + payload_base + c.rel_off, tpc_streams[e].data() + c.src_off, c.len);
            }
        }
        out_stat_ch     = 1u;
        out_eng_off_ch  = static_cast<uint16_t>(max_ch);
        out_single_stat = (max_ch == 1u);
        return true;
    };

    auto build_mme_group_img = [&](std::vector<uint8_t>& out_img,
                                   uint16_t& out_stat_ch,
                                   uint16_t& out_eng_off_ch,
                                   bool& out_single_stat) -> bool {
        constexpr size_t kMaxChunk = 8160u;
        struct EmitItem {
            bool     is_op9             = false;
            uint32_t rel_off            = 0u;
            size_t   step_idx           = 0u;
            size_t   src_off            = 0u;
            size_t   len                = 0u;
            uint32_t op9_word0          = 0u;
            uint32_t op9_ctrl_core_addr = 0u;
        };
        std::vector<std::vector<EmitItem>> items(n_mme);
        uint64_t cur_rel = 0ULL;

        for (uint32_t e = 0u; e < n_mme; ++e) {
            for (size_t si = 0u; si < mme_steps[e].size(); ++si) {
                const auto& st_item = mme_steps[e][si];
                if (st_item.is_op9) {
                    EmitItem ei{};
                    ei.is_op9             = true;
                    ei.op9_word0          = st_item.op9_word0;
                    ei.op9_ctrl_core_addr = st_item.op9_ctrl_core_addr;
                    items[e].push_back(ei);
                } else {
                    size_t pos = 0u;
                    const auto& bd = st_item.qman_bounds;
                    for (size_t bi = 0u; bi < bd.size(); ) {
                        size_t end_pos = pos;
                        while (bi < bd.size() && (bd[bi] - pos) <= kMaxChunk) {
                            end_pos = bd[bi];
                            ++bi;
                        }
                        if (end_pos == pos || cur_rel > 0xFFFFFFFFULL) return false;
                        EmitItem ei{};
                        ei.is_op9   = false;
                        ei.rel_off  = static_cast<uint32_t>(cur_rel);
                        ei.step_idx = si;
                        ei.src_off  = pos;
                        ei.len      = end_pos - pos;
                        items[e].push_back(ei);
                        cur_rel = align_up_u64(cur_rel + ei.len, 64ULL);
                        pos = end_pos;
                    }
                    if (pos != st_item.qman_bytes.size()) return false;
                }
            }
        }

        auto serialize_eng_stat = [&](uint32_t e, uint32_t payload_base, uint32_t pad_chunks,
                                      std::vector<uint8_t>& out_stat) -> bool {
            out_stat.clear();
            out_stat.reserve(512u);
            append_u32_le(out_stat, 0u); // EngCmdListSize placeholder
            for (const auto& ei : items[e]) {
                if (!ecb_ensure_chunk_fit(out_stat, 8u)) return false;
                if (ei.is_op9) {
                    append_u32_le(out_stat, ei.op9_word0);
                    append_u32_le(out_stat, ei.op9_ctrl_core_addr);
                } else {
                    if (ei.len == 0u || ei.len > kMaxEngStaticDescBytes) return false;
                    EngCmdStaticDescV2 sd{};
                    sd.cmd_type    = kEcbStaticDescV2;
                    sd.yield       = 0u;
                    sd.reserved    = 0u;
                    sd.cpu_index   = static_cast<uint8_t>(e);
                    sd.size        = static_cast<uint32_t>(ei.len) & 0x1FFFu;
                    sd.addr_index  = 1u; // Recipe base reg index 1 (matches PreparedChain & UPDATE_RECIPE_BASE_V2)
                    sd.addr_offset = payload_base + ei.rel_off;
                    const auto* sp = reinterpret_cast<const uint8_t*>(&sd);
                    out_stat.insert(out_stat.end(), sp, sp + sizeof(sd));
                }
            }
            const uint32_t needed_chunks = static_cast<uint32_t>((out_stat.size() + kEcbChunkBytes - 1u) / kEcbChunkBytes);
            ecb_pad_to_chunks(out_stat, std::max(needed_chunks, pad_chunks));
            return out_stat.size() <= kMaxEngEcbListBytes;
        };

        uint32_t max_ch = 1u;
        for (uint32_t e = 0u; e < n_mme; ++e) {
            std::vector<uint8_t> probe;
            if (!serialize_eng_stat(e, 0u, 1u, probe)) return false;
            max_ch = std::max(max_ch, static_cast<uint32_t>(probe.size() / kEcbChunkBytes));
        }
        if (max_ch > 0xFFFFu) return false;
        const uint32_t per_eng_bytes = max_ch * kEcbChunkBytes;
        const uint32_t payload_base  = kEcbChunkBytes + n_mme * per_eng_bytes;
        const uint64_t total_bytes64 = align_up_u64(static_cast<uint64_t>(payload_base) + cur_rel,
                                                    static_cast<uint64_t>(kEcbChunkBytes));
        if (total_bytes64 > (64ULL * 1024ULL * 1024ULL)) return false;
        out_img.assign(static_cast<size_t>(total_bytes64), 0u);

        EngineEcbBuilder dyn;
        dyn.begin(true);
        dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
        dyn.finish_256();
        if (dyn.has_error() || dyn.size() != kEcbChunkBytes) return false;
        std::memcpy(out_img.data(), dyn.bytes().data(), kEcbChunkBytes);

        for (uint32_t e = 0u; e < n_mme; ++e) {
            std::vector<uint8_t> sb;
            if (!serialize_eng_stat(e, payload_base, max_ch, sb) || sb.size() != per_eng_bytes) return false;
            std::memcpy(out_img.data() + kEcbChunkBytes + static_cast<size_t>(e) * per_eng_bytes,
                        sb.data(), per_eng_bytes);
            for (const auto& ei : items[e]) {
                if (!ei.is_op9) {
                    std::memcpy(out_img.data() + payload_base + ei.rel_off,
                                mme_steps[e][ei.step_idx].qman_bytes.data() + ei.src_off,
                                ei.len);
                }
            }
        }
        out_stat_ch     = 1u;
        out_eng_off_ch  = static_cast<uint16_t>(max_ch);
        out_single_stat = (max_ch == 1u);
        return true;
    };

    out.op_count           = static_cast<uint32_t>(ops.size());
    out.tpc_op_count       = tpc_op_cnt;
    out.mme_op_count       = mme_op_cnt;
    out.wave_op9_count     = wave_op9_cnt;
    out.barrier_count      = total_barriers;
    if (folded_boxes)
        std::fprintf(stderr, "[INLINE_BOX] ops=%u boxes=%llu saved_bytes=%llu\n", out.op_count,
                     static_cast<unsigned long long>(folded_boxes),
                     static_cast<unsigned long long>(folded_boxes * (opts.enable_qman_compaction ? 56u : 80u)));
    if (group_equal_waits && merged_waits)
        std::fprintf(stderr, "[GROUP_WAIT] ops=%u emitted=%u merged=%u\n",
                     out.op_count, emitted_waits, merged_waits);
    out.tpc_sob_rollovers  = tpc_sob_rollovers;
    out.mme_eb_emitted     = mme_eb_emitted_cnt;
    out.mme_eb_elided      = mme_eb_elided_cnt;
    out.mme_eb_deferred    = mme_eb_deferred_cnt;
    out.in_chain_sob_reset = opts.in_chain_sob_reset;
    out.used_sobs          = std::move(used_sobs);

    if (tpc_op_cnt > 0u) {
        finalize_tpc_swtc();
        if (!build_tpc_group_img(out.tpc_img, out.tpc_stat_chunks, out.tpc_eng_off_chunks, out.tpc_single_static)) {
            if (err_msg) *err_msg = "Failed to build multi-chunk TPC static ECB for PreparedChain";
            return false;
        }
    }
    if (mme_op_cnt > 0u) {
        finalize_mme_swtc();
        if (!build_mme_group_img(out.mme_img, out.mme_stat_chunks, out.mme_eng_off_chunks, out.mme_single_static)) {
            if (err_msg) *err_msg = "Failed to build multi-chunk MME static ECB for PreparedChain";
            return false;
        }
        if (wave_op9_cnt > 0u) {
            if (!any_op9_even_odd && n_mme == 2u && op9_cmds_per_eng[0] != op9_cmds_per_eng[1]) {
                if (err_msg) *err_msg = "Asymmetric op9 command count across MME engines 0 and 1";
                return false;
            }
            if (!verify_chain_mme_op9_ecb_image_per_eng(out.mme_img, out.mme_stat_chunks, out.mme_eng_off_chunks,
                                                        n_mme, op9_cmds_per_eng, op9_abi_ver, err_msg,
                                                        any_op9_skip_static_desc, all_op9_even_odd,
                                                        all_op9_wave_loop)) {
                return false;
            }
        }
    }
    // P2-2: Invoke ctrl-block SOB stamping callbacks only after the full chain compiles & verifies (fail-atomic).
    for (const auto& p : pending_op9_sob_patches) {
        if (!p.fn(p.sob_dcore, p.sob_id, p.sob_target, p.wait_sob)) {
            if (err_msg) *err_msg = "kWaveMmeOp9 patch_ctrl_sob callback failed at op " + std::to_string(p.op_index);
            out = CompiledChainImages{};
            return false;
        }
    }
    return true;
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
    const uint8_t all_grps[4] = {kScalGroupMme, kScalGroupTpc, kScalGroupEdma, kScalGroupRtr};
    out_ccb.set_command_alignment(cmd_align);
    out_ccb.emit_alloc_barrier_v2(cg_index, barrier_target_all, all_grps, 4u, true, true, 1u);
    if (ch.has_tpc()) {
        const uint8_t grp = kScalGroupTpc;
        out_ccb.emit_update_recipe_base0(ch.tpc_exec_dev_va, &grp, 1u);
        out_ccb.emit_dispatch_ecb_v3(grp, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                     ch.tpc_single_static, /*single_dynamic=*/true, ch.tpc_eng_off_chunks);
    }
    if (ch.has_mme()) {
        const uint8_t grp = kScalGroupMme;
        out_ccb.emit_update_recipe_base0(ch.mme_exec_dev_va, &grp, 1u);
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
    if (!ensure_chain_sync_ready(err_msg)) return false;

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

#ifdef BANZ_DEVICE_TIMELINE
    if (module_id()<8) {
        auto& timeline = timelines[module_id()];
        const auto first = timeline.samples.size();
        queue_probe.base = timeline.reserve(*this,ops,err_msg);
        if (queue_probe.base) queue_probe.samples = timeline.samples.data()+first;
    }
    struct ResetQueueProbe { ~ResetQueueProbe(){ queue_probe = {}; } } reset_queue_probe;
#endif
    CompiledChainImages compiled{};
    if (!compile_chain_images(ops, sync_cfg, opts, compiled, err_msg)) {
        return false;
    }

    out.owner_scal         = scal_;
    out.owner_instance_id  = scal_instance_id_;
    out.kernel_epoch       = kernel_epoch_;
    out.op_count           = compiled.op_count;
    out.tpc_op_count       = compiled.tpc_op_count;
    out.mme_op_count       = compiled.mme_op_count;
    out.wave_op9_count     = compiled.wave_op9_count;
    out.barrier_count      = compiled.barrier_count;
    out.mme_eb_emitted     = compiled.mme_eb_emitted;
    out.mme_eb_elided      = compiled.mme_eb_elided;
    out.mme_eb_deferred    = compiled.mme_eb_deferred;
    out.in_chain_sob_reset = compiled.in_chain_sob_reset;
    out.used_sobs          = std::move(compiled.used_sobs);

    if (compiled.tpc_op_count > 0u) {
        out.tpc_stat_chunks    = compiled.tpc_stat_chunks;
        out.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        out.tpc_single_static  = compiled.tpc_single_static;
        if (!stage_chain_image(compiled.tpc_img, out.tpc_scal_buf, out.tpc_slab_block, out.tpc_exec_dev_va,
                               out.tpc_dyn_core_addr, err_msg, opts.min_hbm_slab_free_bytes)) {
            free_prepared_chain(out);
            return false;
        }
        out.tpc_image_bytes = static_cast<uint32_t>(compiled.tpc_img.size());
    }
    if (compiled.mme_op_count > 0u) {
        out.mme_stat_chunks    = compiled.mme_stat_chunks;
        out.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        out.mme_single_static  = compiled.mme_single_static;
        if (!stage_chain_image(compiled.mme_img, out.mme_scal_buf, out.mme_slab_block, out.mme_exec_dev_va,
                               out.mme_dyn_core_addr, err_msg, opts.min_hbm_slab_free_bytes)) {
            free_prepared_chain(out);
            return false;
        }
        out.mme_image_bytes = static_cast<uint32_t>(compiled.mme_img.size());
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

// A chain image goes to a chain slab first (no SCAL call), else to hbm_shared, else spills to host_shared
// (preventing mass LRU eviction thrashing when multi-bucket working sets exceed 200 MiB hbm_shared).
bool DirectScalCard::stage_chain_image(const std::vector<uint8_t>& img, void*& out_buf,
                                       ChainSlabAllocator::Block& out_block, uint64_t& out_va, uint32_t& out_ca,
                                       std::string* err_msg, uint64_t min_hbm_slab_free_bytes) {
    bool slab_active = false;
    bool defer_slab_for_host = false;
    if (hbm_shared_pool_) {
        const auto st = chain_slab_.stats();
        slab_active = (st.slab_bytes > 0ULL);
        const uint64_t free_b = st.slab_bytes > st.used_bytes ? (st.slab_bytes - st.used_bytes) : 0ULL;
        if (slab_active && min_hbm_slab_free_bytes > 0ULL && host_pool_ != nullptr &&
            free_b < min_hbm_slab_free_bytes + img.size()) {
            defer_slab_for_host = true;
        } else {
            const SlabStage slab = stage_chain_image_in_slab(img, out_block, out_va, out_ca, err_msg);
            if (slab != SlabStage::kNoRoom) return slab == SlabStage::kPlaced;
        }
    }
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    void* buf    = nullptr;
    bool  in_hbm = false;
    if (!slab_active && !defer_slab_for_host && hbm_shared_pool_ &&
        fn_alloc_buf(hbm_shared_pool_, img.size(), &buf) == 0 && buf) {
        in_hbm = true;
    }
    if (!buf && host_pool_) {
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
        const SlabStage slab = stage_chain_image_in_slab(img, out_block, out_va, out_ca, err_msg);
        if (slab != SlabStage::kNoRoom) return slab == SlabStage::kPlaced;
    }
    if (!buf && slab_active && hbm_shared_pool_ && fn_alloc_buf(hbm_shared_pool_, img.size(), &buf) == 0 && buf) {
        in_hbm = true;
    }
    if (!buf) {
        void* pool = hbm_shared_pool_ ? hbm_shared_pool_ : host_pool_;
        if (trim_launch_buffers() > 0ULL && fn_alloc_buf(pool, img.size(), &buf) == 0 && buf) {
            in_hbm = (pool == hbm_shared_pool_);
        } else {
            if (err_msg) *err_msg = "scal_allocate_buffer(PreparedChain) failed";
            return false;
        }
    }
    ScalBufferInfoAbi info{};
    if (fn_buf_info(buf, &info) != 0 || info.device_address == 0ULL) {
        fn_free_buf(buf);
        if (err_msg) *err_msg = "scal_buffer_get_info(PreparedChain) failed";
        return false;
    }
    const bool staged = in_hbm ? stage_hbm_image(info.device_address, img.data(), img.size(), err_msg)
                               : copy_to_host_chain_buffer(info.host_address, img, err_msg);
    if (!staged) {
        fn_free_buf(buf);
        return false;
    }
    out_buf = buf;
    out_va  = info.device_address;
    out_ca  = info.core_address;
    return true;
}

DirectScalCard::SlabStage DirectScalCard::stage_chain_image_in_slab(const std::vector<uint8_t>& img,
                                                                    ChainSlabAllocator::Block& out_block,
                                                                    uint64_t& out_va, uint32_t& out_ca,
                                                                    std::string* err_msg) {
    const ChainSlabAllocator::Block block = chain_slab_.allocate(img.size());
    if (!block.valid()) return SlabStage::kNoRoom;
    const uint64_t va = chain_slab_.dev_va(block);
    if (!stage_hbm_image(va, img.data(), img.size(), err_msg)) {
        (void)chain_slab_.release(block);
        return SlabStage::kFailed;
    }
    out_block = block;
    out_va    = va;
    out_ca    = chain_slab_.core_addr(block);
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
    if (total_bytes == 0ULL) return true;
    if (!scal_ || !hbm_shared_pool_ || max_slab_bytes < ChainSlabAllocator::kAlignBytes) {
        if (err_msg) *err_msg = "reserve_chain_slabs needs an open card with an hbm_shared pool and slabs of 128 bytes or more";
        return false;
    }
    auto fn_alloc_buf = reinterpret_cast<FnScalAllocBuf>(scal_api_.scal_allocate_buffer);
    auto fn_buf_info  = reinterpret_cast<FnScalBufInfo>(scal_api_.scal_buffer_get_info);
    auto fn_free_buf  = reinterpret_cast<FnScalFreeBuf>(scal_api_.scal_free_buffer);
    for (uint64_t reserved = 0ULL; reserved < total_bytes;) {
        const uint64_t want = std::min(max_slab_bytes, total_bytes - reserved);
        void* buf = nullptr;
        if (fn_alloc_buf(hbm_shared_pool_, want, &buf) != 0 || !buf) {
            if (err_msg) *err_msg = "reserve_chain_slabs: hbm_shared could not give " + std::to_string(want) +
                                    " bytes after " + std::to_string(reserved) + "; lower the chain slab size";
            return false;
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
    if (!ch.in_chain_sob_reset) {
        const uint32_t sm_lo = static_cast<uint32_t>(chain_sync_.sm_base_addr & 0xFFFFFFFFULL);
        for (uint16_t sid : ch.used_sobs) {
            ccb.emit_lbw_write(sm_lo + 4u * sid, 0u);
        }
    }
    if (ch.has_tpc()) {
        const uint8_t grp = kScalGroupTpc;
        if (last_recipe_base0_tpc_ != ch.tpc_exec_dev_va) {
            ccb.emit_update_recipe_base0(ch.tpc_exec_dev_va, &grp, 1u);
        }
        ccb.emit_dispatch_ecb_v3(grp, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                 ch.tpc_single_static, /*single_dynamic=*/true, ch.tpc_eng_off_chunks);
    }
    if (ch.has_mme()) {
        const uint8_t grp = kScalGroupMme;
        if (last_recipe_base0_mme_ != ch.mme_exec_dev_va) {
            ccb.emit_update_recipe_base0(ch.mme_exec_dev_va, &grp, 1u);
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
        last_tpc_isa_va_       = 0ULL; // Conservative: next single-op TPC launch re-invalidates I-cache
    }
    if (ch.has_mme()) {
        last_recipe_base0_mme_ = ch.mme_exec_dev_va;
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
    CommandStreamBuilder ccb;
    if (!build_chain_ccb(ch, /*allow_host_sob_reset=*/false, ccb, err_msg)) {
        return false;
    }
    uint64_t target = 0ULL;
    if (!submit_stream_ccb(compute_, ccb.bytes(), &target, nullptr, err_msg)) {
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
    uint64_t target = async_chain_target_;
    for (uint32_t s = 0u; s < kTempEcbSlots; ++s) {
        if (temp_ecb_targets_[s] > target) target = temp_ecb_targets_[s];
    }
    if (target == 0ULL) return true;
    if (!wait_compute_cg(target, timeout_ms, err_msg)) return false;
    async_chain_target_  = 0ULL;
    for (uint32_t s = 0u; s < kTempEcbSlots; ++s) temp_ecb_targets_[s] = 0ULL;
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
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (ops.empty()) return true;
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

    CompiledChainImages compiled{};
    if (!compile_chain_images(ops, sync_cfg, opts, compiled, err_msg)) {
        return false;
    }
    const size_t tpc_sz = compiled.tpc_op_count > 0u ? compiled.tpc_img.size() : 0u;
    const size_t mme_sz = compiled.mme_op_count > 0u ? compiled.mme_img.size() : 0u;
    const size_t tpc_aligned = (tpc_sz + 255u) & ~static_cast<size_t>(255u);
    const size_t total_bytes = tpc_aligned + mme_sz;
    if (total_bytes == 0u || total_bytes > ecb_size_) {
        if (err_msg) {
            *err_msg = "launch_temp_chain_sync: compiled chain (" + std::to_string(total_bytes) +
                       " B) exceeds ECB staging buffer (" + std::to_string(ecb_size_) + " B)";
        }
        return false;
    }

    // Drain any in-flight compute0 CCBs before overwriting the shared ECB staging buffer.
    if (!compute_.inflight.empty()) {
        if (!wait_compute_cg(compute_.inflight.back().first, timeout_ms, err_msg)) return false;
    }
    for (uint32_t s = 0u; s < kTempEcbSlots; ++s) temp_ecb_targets_[s] = 0ULL;

    if (tpc_sz > 0u) std::memcpy(ecb_host_, compiled.tpc_img.data(), tpc_sz);
    if (mme_sz > 0u) std::memcpy(ecb_host_ + tpc_aligned, compiled.mme_img.data(), mme_sz);
    __atomic_thread_fence(__ATOMIC_RELEASE);

    uint64_t base_va = ecb_dev_va_;
    uint32_t base_ca = ecb_core_addr_;
    if (ecb_hbm_dev_va_ != 0ULL) {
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
    tmp.barrier_count      = compiled.barrier_count;
    tmp.mme_eb_emitted     = compiled.mme_eb_emitted;
    tmp.mme_eb_elided      = compiled.mme_eb_elided;
    tmp.mme_eb_deferred    = compiled.mme_eb_deferred;
    tmp.in_chain_sob_reset = compiled.in_chain_sob_reset;
    tmp.used_sobs          = std::move(compiled.used_sobs);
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
    if (!check_not_poisoned(err_msg)) return false;
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectScalCard is not open";
        return false;
    }
    if (ops.empty()) return true;
    if (!has_async_chain()) return launch_temp_chain_sync(ops, opts, err_msg, timeout_ms);
    if (!ensure_chain_sync_ready(err_msg)) return false;
    if (!ecb_host_ || ecb_size_ < 512u) {
        if (err_msg) *err_msg = "launch_temp_chain_async: ECB staging buffer unavailable";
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

    ChainBuildOptions aopts = opts;
    aopts.in_chain_sob_reset = true;
    CompiledChainImages compiled{};
    if (!compile_chain_images(ops, sync_cfg, aopts, compiled, err_msg)) {
        return false;
    }
    const size_t tpc_sz      = compiled.tpc_op_count > 0u ? compiled.tpc_img.size() : 0u;
    const size_t mme_sz      = compiled.mme_op_count > 0u ? compiled.mme_img.size() : 0u;
    const size_t tpc_aligned = (tpc_sz + 255u) & ~static_cast<size_t>(255u);
    const size_t total_bytes = tpc_aligned + mme_sz;
    const size_t half_size   = (static_cast<size_t>(ecb_size_) / 2u) & ~static_cast<size_t>(255u);
    const size_t slot_size   = (static_cast<size_t>(ecb_size_) / kTempEcbSlots) & ~static_cast<size_t>(255u);
    if (total_bytes == 0u) return true;
    if (total_bytes > half_size) {
        return launch_temp_chain_sync(ops, opts, err_msg, timeout_ms);
    }

    uint32_t slot_beg = 0u;
    uint32_t slot_end = 1u;
    size_t   slot_off = 0u;
    if (total_bytes <= slot_size && slot_size > 0u) {
        const uint32_t slot = static_cast<uint32_t>(temp_ecb_slot_ % kTempEcbSlots);
        temp_ecb_slot_      = static_cast<uint8_t>((slot + 1u) % kTempEcbSlots);
        slot_beg            = slot;
        slot_end            = slot + 1u;
        slot_off            = size_t(slot) * slot_size;
    } else {
        const uint32_t half = static_cast<uint32_t>(temp_ecb_slot_ >= (kTempEcbSlots / 2u) ? 1u : 0u);
        temp_ecb_slot_      = static_cast<uint8_t>(half == 0u ? (kTempEcbSlots / 2u) : 0u);
        slot_beg            = half * (kTempEcbSlots / 2u);
        slot_end            = slot_beg + (kTempEcbSlots / 2u);
        slot_off            = half == 0u ? 0u : half_size;
    }
    uint64_t wait_tgt = 0ULL;
    for (uint32_t s = slot_beg; s < slot_end; ++s) {
        if (temp_ecb_targets_[s] > wait_tgt) wait_tgt = temp_ecb_targets_[s];
    }
    if (wait_tgt != 0ULL) {
        if (!wait_compute_cg(wait_tgt, timeout_ms, err_msg)) return false;
        for (uint32_t s = slot_beg; s < slot_end; ++s) temp_ecb_targets_[s] = 0ULL;
    }

    if (tpc_sz > 0u) std::memcpy(ecb_host_ + slot_off, compiled.tpc_img.data(), tpc_sz);
    if (mme_sz > 0u) std::memcpy(ecb_host_ + slot_off + tpc_aligned, compiled.mme_img.data(), mme_sz);
    __atomic_thread_fence(__ATOMIC_RELEASE);

    uint64_t base_va = ecb_dev_va_ + slot_off;
    uint32_t base_ca = ecb_core_addr_ + static_cast<uint32_t>(slot_off);
    if (ecb_hbm_dev_va_ != 0ULL) {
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
    tmp.barrier_count      = compiled.barrier_count;
    tmp.mme_eb_emitted     = compiled.mme_eb_emitted;
    tmp.mme_eb_elided      = compiled.mme_eb_elided;
    tmp.mme_eb_deferred    = compiled.mme_eb_deferred;
    tmp.in_chain_sob_reset = compiled.in_chain_sob_reset;
    tmp.used_sobs          = std::move(compiled.used_sobs);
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
        for (uint32_t s = slot_beg; s < slot_end; ++s) temp_ecb_targets_[s] = async_chain_target_;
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
