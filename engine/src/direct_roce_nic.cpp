// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Direct Gaudi 2 Scale-Up RoCEv2 NIC & Collective Transport.

#include "banz/direct_roce_nic.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__unix__)
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace banz {

namespace {

inline constexpr uint32_t kIbvQptRc              = 2u;
inline constexpr uint32_t kIbvQpsInit            = 1u;
inline constexpr uint32_t kIbvQpsRtr             = 2u;
inline constexpr uint32_t kIbvQpsRts             = 3u;
inline constexpr uint32_t kIbvPortActive         = 4u;
inline constexpr uint32_t kIbvAccessRemoteWrite  = 2u;

inline constexpr int kIbvQpState             = 1;
inline constexpr int kIbvQpAccessFlags       = 8;
inline constexpr int kIbvQpPkeyIndex         = 16;
inline constexpr int kIbvQpPort              = 32;
inline constexpr int kIbvQpAv                = 128;
inline constexpr int kIbvQpPathMtu           = 256;
inline constexpr int kIbvQpTimeout           = 512;
inline constexpr int kIbvQpRetryCnt          = 1024;
inline constexpr int kIbvQpRnrRetry          = 2048;
inline constexpr int kIbvQpRqPsn             = 4096;
inline constexpr int kIbvQpMaxQpRdAtomic     = 8192;
inline constexpr int kIbvQpMinRnrTimer       = 32768;
inline constexpr int kIbvQpSqPsn             = 65536;
inline constexpr int kIbvQpMaxDestRdAtomic   = 131072;
inline constexpr int kIbvQpDestQpn           = 1048576;

inline constexpr uint64_t kHbldvQpCapLoopback    = 1ULL << 0;
inline constexpr uint64_t kHbldvPortCapAdvanced  = 0x1ULL;
inline constexpr uint32_t kHbldvMemHost          = 1u;
inline constexpr uint32_t kHbldvWqArrGeneric     = 0u;
inline constexpr uint32_t kHbldvWqArrMax         = 5u;
inline constexpr uint32_t kHbldvSwqeGran32B      = 0u;
inline constexpr uint32_t kHbldvUsrFifoTypeDb    = 0u;
inline constexpr uint32_t kHbldvWqWrite          = 0x1u;
inline constexpr uint32_t kHbldvCqTypeQp         = 0u;

// Exact x86_64 Linux ABI mirror structs verified against `/opt/habanalabs/rdma-core/src/build/include/`
// (`infiniband/verbs.h` and `infiniband/hbldv.h`, rdma-core 1.14.53 / Habana 1.24.2).
// Kept zero-dependency so CPU-only builds compile without Habana rdma-core headers.
struct IbvGidAbi {
    uint8_t raw[16];
};
static_assert(sizeof(IbvGidAbi) == 16, "IbvGidAbi size mismatch");

struct IbvGlobalRouteAbi {
    IbvGidAbi dgid;          // off 0
    uint32_t  flow_label;    // off 16
    uint8_t   sgid_index;    // off 20
    uint8_t   hop_limit;     // off 21
    uint8_t   traffic_class; // off 22
    uint8_t   pad;           // off 23
};
static_assert(sizeof(IbvGlobalRouteAbi) == 24, "IbvGlobalRouteAbi size mismatch");
static_assert(offsetof(IbvGlobalRouteAbi, sgid_index) == 20, "sgid_index offset mismatch");
static_assert(offsetof(IbvGlobalRouteAbi, hop_limit) == 21, "hop_limit offset mismatch");

struct IbvAhAttrAbi {
    IbvGlobalRouteAbi grh;           // off 0
    uint16_t          dlid;          // off 24
    uint8_t           sl;            // off 26
    uint8_t           src_path_bits; // off 27
    uint8_t           static_rate;   // off 28
    uint8_t           is_global;     // off 29
    uint8_t           port_num;      // off 30
    uint8_t           pad;           // off 31
};
static_assert(sizeof(IbvAhAttrAbi) == 32, "IbvAhAttrAbi size mismatch");
static_assert(offsetof(IbvAhAttrAbi, is_global) == 29, "is_global offset mismatch");
static_assert(offsetof(IbvAhAttrAbi, port_num) == 30, "port_num offset mismatch");

struct IbvPortAttrAbi {
    uint32_t state;           // off 0
    uint32_t max_mtu;         // off 4
    uint32_t active_mtu;      // off 8
    int32_t  gid_tbl_len;     // off 12
    uint32_t port_cap_flags;  // off 16
    uint32_t max_msg_sz;      // off 20
    uint32_t bad_pkey_cntr;   // off 24
    uint32_t qkey_viol_cntr;  // off 28
    uint16_t pkey_tbl_len;    // off 32
    uint16_t lid;             // off 34
    uint16_t sm_lid;          // off 36
    uint8_t  lmc;             // off 38
    uint8_t  max_vl_num;      // off 39
    uint8_t  sm_sl;           // off 40
    uint8_t  subnet_timeout;  // off 41
    uint8_t  init_type_reply; // off 42
    uint8_t  active_width;    // off 43
    uint8_t  active_speed;    // off 44
    uint8_t  phys_state;      // off 45
    uint8_t  link_layer;      // off 46
    uint8_t  flags;           // off 47
    uint16_t port_cap_flags2; // off 48
    uint8_t  pad[6];          // off 50..55
};
static_assert(sizeof(IbvPortAttrAbi) == 56, "IbvPortAttrAbi size mismatch");
static_assert(offsetof(IbvPortAttrAbi, active_mtu) == 8, "active_mtu offset mismatch");
static_assert(offsetof(IbvPortAttrAbi, gid_tbl_len) == 12, "gid_tbl_len offset mismatch");
static_assert(offsetof(IbvPortAttrAbi, phys_state) == 45, "phys_state offset mismatch");

struct IbvQpCapAbi {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
};
static_assert(sizeof(IbvQpCapAbi) == 20, "IbvQpCapAbi size mismatch");

struct IbvQpInitAttrAbi {
    void*       qp_context; // off 0
    void*       send_cq;    // off 8
    void*       recv_cq;    // off 16
    void*       srq;        // off 24
    IbvQpCapAbi cap;        // off 32..51
    uint32_t    qp_type;    // off 52
    int32_t     sq_sig_all; // off 56
    uint32_t    pad;        // off 60
};
static_assert(sizeof(IbvQpInitAttrAbi) == 64, "IbvQpInitAttrAbi size mismatch");
static_assert(offsetof(IbvQpInitAttrAbi, send_cq) == 8, "send_cq offset mismatch");
static_assert(offsetof(IbvQpInitAttrAbi, cap) == 32, "cap offset mismatch");
static_assert(offsetof(IbvQpInitAttrAbi, qp_type) == 52, "qp_type offset mismatch");

struct IbvQpAttrAbi {
    uint32_t     qp_state;            // off 0
    uint32_t     cur_qp_state;        // off 4
    uint32_t     path_mtu;            // off 8
    uint32_t     path_mig_state;      // off 12
    uint32_t     qkey;                // off 16
    uint32_t     rq_psn;              // off 20
    uint32_t     sq_psn;              // off 24
    uint32_t     dest_qp_num;         // off 28
    uint32_t     qp_access_flags;     // off 32
    IbvQpCapAbi  cap;                 // off 36..55
    IbvAhAttrAbi ah_attr;             // off 56..87
    IbvAhAttrAbi alt_ah_attr;         // off 88..119
    uint16_t     pkey_index;          // off 120
    uint16_t     alt_pkey_index;      // off 122
    uint8_t      en_sqd_async_notify; // off 124
    uint8_t      sq_draining;         // off 125
    uint8_t      max_rd_atomic;       // off 126
    uint8_t      max_dest_rd_atomic;  // off 127
    uint8_t      min_rnr_timer;       // off 128
    uint8_t      port_num;            // off 129
    uint8_t      timeout;             // off 130
    uint8_t      retry_cnt;           // off 131
    uint8_t      rnr_retry;           // off 132
    uint8_t      alt_port_num;        // off 133
    uint8_t      alt_timeout;         // off 134
    uint8_t      pad0;                // off 135
    uint32_t     rate_limit;          // off 136
    uint32_t     pad1;                // off 140
};
static_assert(sizeof(IbvQpAttrAbi) == 144, "IbvQpAttrAbi size mismatch");
static_assert(offsetof(IbvQpAttrAbi, ah_attr) == 56, "ah_attr offset mismatch");
static_assert(offsetof(IbvQpAttrAbi, pkey_index) == 120, "pkey_index offset mismatch");
static_assert(offsetof(IbvQpAttrAbi, port_num) == 129, "port_num offset mismatch");
static_assert(offsetof(IbvQpAttrAbi, rnr_retry) == 132, "rnr_retry offset mismatch");

struct HbldvUcontextAttrAbi {
    uint64_t ports_mask; // off 0
    int32_t  core_fd;    // off 8
    uint32_t pad;        // off 12
};
static_assert(sizeof(HbldvUcontextAttrAbi) == 16, "HbldvUcontextAttrAbi size mismatch");

struct HbldvDeviceAttrAbi {
    uint64_t caps;           // off 0
    uint8_t  num_ports;      // off 8
    uint8_t  pad[7];         // off 9..15
    uint64_t ext_ports_mask; // off 16
    uint64_t hw_ports_mask;  // off 24
};
static_assert(sizeof(HbldvDeviceAttrAbi) == 32, "HbldvDeviceAttrAbi size mismatch");

struct HbldvWqArrayAttrAbi {
    uint32_t max_num_of_wqs;
    uint32_t max_num_of_wqes_in_wq;
    uint32_t mem_id;
    uint32_t swq_granularity;
};
static_assert(sizeof(HbldvWqArrayAttrAbi) == 16, "HbldvWqArrayAttrAbi size mismatch");

struct HbldvPortExAttrAbi {
    HbldvWqArrayAttrAbi wq_arr_attr[kHbldvWqArrMax]; // off 0..79
    uint64_t caps;                                   // off 80
    uint32_t qp_wq_bp_offs[16];                      // off 88..151
    uint32_t atomic_fna_fifo_offs[2];                // off 152..159
    uint32_t port_num;                               // off 160
    uint8_t  atomic_fna_mask_size;                   // off 164
    uint8_t  pad[3];                                 // off 165..167
};
static_assert(sizeof(HbldvPortExAttrAbi) == 168, "HbldvPortExAttrAbi size mismatch");
static_assert(offsetof(HbldvPortExAttrAbi, caps) == 80, "caps offset mismatch");
static_assert(offsetof(HbldvPortExAttrAbi, port_num) == 160, "port_num offset mismatch");

struct HbldvQueryPortAttrAbi {
    uint32_t max_num_of_qps;
    uint32_t num_allocated_qps;
    uint32_t max_allocated_qp_num;
    uint32_t max_cq_size;
    uint32_t max_num_of_scale_out_coll_qps;
    uint32_t max_num_of_coll_qps;
    uint32_t base_scale_out_coll_qp_num;
    uint32_t base_coll_qp_num;
    uint32_t coll_qps_offset;
    uint8_t  advanced;
    uint8_t  max_num_of_cqs;
    uint8_t  max_num_of_usr_fifos;
    uint8_t  max_num_of_encaps;
    uint8_t  nic_macro_idx;
    uint8_t  nic_phys_port_idx;
    uint8_t  pad[2];
};
static_assert(sizeof(HbldvQueryPortAttrAbi) == 44, "HbldvQueryPortAttrAbi size mismatch");

struct HbldvQpAttrAbi {
    uint64_t caps;             // off 0
    uint32_t local_key;        // off 8
    uint32_t remote_key;       // off 12
    uint32_t congestion_wnd;   // off 16
    uint32_t qp_num_hint;      // off 20
    uint32_t dest_wq_size;     // off 24
    uint32_t wq_type;          // off 28
    uint32_t wq_granularity;   // off 32
    uint8_t  priority;         // off 36
    uint8_t  coll_lag_idx;     // off 37
    uint8_t  coll_last_in_lag; // off 38
    uint8_t  encap_num;        // off 39
    uint8_t  coll_lag_size;    // off 40
    uint8_t  pad[7];           // off 41..47
    void*    qp_to_migrate;    // off 48
};
static_assert(sizeof(HbldvQpAttrAbi) == 56, "HbldvQpAttrAbi size mismatch");
static_assert(offsetof(HbldvQpAttrAbi, wq_type) == 28, "wq_type offset mismatch");
static_assert(offsetof(HbldvQpAttrAbi, qp_to_migrate) == 48, "qp_to_migrate offset mismatch");

struct HbldvQueryQpAttrAbi {
    uint32_t qp_num;
    uint32_t pad;
    void*    swq_cpu_addr;
    void*    rwq_cpu_addr;
};
static_assert(sizeof(HbldvQueryQpAttrAbi) == 24, "HbldvQueryQpAttrAbi size mismatch");

struct HbldvUsrFifoAttrAbi {
    uint32_t port_num;
    uint32_t base_sob_addr;
    uint32_t num_sobs;
    uint32_t usr_fifo_num_hint;
    uint32_t usr_fifo_type;
    uint8_t  dir_dup_mask;
    uint8_t  pad[3];
};
static_assert(sizeof(HbldvUsrFifoAttrAbi) == 24, "HbldvUsrFifoAttrAbi size mismatch");

struct HbldvUsrFifoAbi {
    void*    ci_cpu_addr;
    void*    regs_cpu_addr;
    uint32_t regs_offset;
    uint32_t usr_fifo_num;
    uint32_t size;
    uint32_t bp_thresh;
};
static_assert(sizeof(HbldvUsrFifoAbi) == 32, "HbldvUsrFifoAbi size mismatch");

struct HbldvCqAttrAbi {
    uint8_t  port_num;
    uint8_t  pad[3];
    uint32_t cq_type;
};
static_assert(sizeof(HbldvCqAttrAbi) == 8, "HbldvCqAttrAbi size mismatch");

struct HbldvQueryCqAttrAbi {
    void*    ibvcq;
    void*    mem_cpu_addr;
    void*    pi_cpu_addr;
    void*    regs_cpu_addr;
    uint32_t cq_size;
    uint32_t cq_num;
    uint32_t regs_offset;
    uint32_t cq_type;
};
static_assert(sizeof(HbldvQueryCqAttrAbi) == 48, "HbldvQueryCqAttrAbi size mismatch");

// SCAL ABI structs matching Intel scal.h (1.24.2).
struct ScalBufferInfoAbi {
    void*    pool;
    uint32_t core_address;
    void*    host_address;
    uint64_t device_address;
};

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
static_assert(sizeof(ScalCgInfoV3Abi) == 0xA8, "ScalCgInfoV3Abi size mismatch");

struct ScalClusterInfoAbi {
    const char* name;
    void*       engines[69];
    unsigned    numEngines;
    unsigned    numCompletions;
};

struct ScalMonitorPoolInfoAbi {
    void*       scal;
    unsigned    smIndex;
    uint64_t    smBaseAddr;
    const char* name;
    unsigned    size;
    unsigned    baseIdx;
    unsigned    dcoreIndex;
};

// Function pointer typedefs.
using FnIbvGetDevList   = void** (*)(int*);
using FnIbvFreeDevList  = void (*)(void**);
using FnIbvGetDevName   = const char* (*)(void*);
using FnIbvCloseDev     = int (*)(void*);
using FnIbvAllocPd      = void* (*)(void*);
using FnIbvDeallocPd    = int (*)(void*);
using FnIbvDestroyCq    = int (*)(void*);
using FnIbvCreateQp     = void* (*)(void*, IbvQpInitAttrAbi*);
using FnIbvQueryQp      = int (*)(void*, IbvQpAttrAbi*, int, IbvQpInitAttrAbi*);
using FnIbvDestroyQp    = int (*)(void*);
using FnIbvQueryPort    = int (*)(void*, uint8_t, IbvPortAttrAbi*);
using FnIbvQueryGid     = int (*)(void*, uint8_t, int, IbvGidAbi*);
using FnIbvRegDmabufMr  = void* (*)(void*, uint64_t, size_t, uint64_t, int, int);

using FnHbldvIsSupp     = bool (*)(void*);
using FnHbldvOpenDev    = void* (*)(void*, HbldvUcontextAttrAbi*);
using FnHbldvQueryDev   = int (*)(void*, HbldvDeviceAttrAbi*);
using FnHbldvSetPortEx  = int (*)(void*, HbldvPortExAttrAbi*);
using FnHbldvQueryPort  = int (*)(void*, uint32_t, HbldvQueryPortAttrAbi*);
using FnHbldvCreateCq   = void* (*)(void*, int, void*, int, HbldvCqAttrAbi*);
using FnHbldvQueryCq    = int (*)(void*, HbldvQueryCqAttrAbi*);
using FnHbldvCreateFifo = HbldvUsrFifoAbi* (*)(void*, HbldvUsrFifoAttrAbi*);
using FnHbldvDestroyFifo= int (*)(HbldvUsrFifoAbi*);
using FnHbldvModifyQp   = int (*)(void*, IbvQpAttrAbi*, int, HbldvQpAttrAbi*);
using FnHbldvQueryQp    = int (*)(void*, HbldvQueryQpAttrAbi*);

using FnScalNicsFifoV2  = int (*)(void*, const void*, void**, uint32_t*);
using FnScalGetByName   = int (*)(void*, const char*, void**);
using FnScalClusterInfo = int (*)(void*, ScalClusterInfoAbi*);
using FnScalMonInfo     = int (*)(void*, ScalMonitorPoolInfoAbi*);
using FnScalAllocBuf    = int (*)(void*, uint64_t, void**);
using FnScalFreeBuf     = int (*)(void*);
using FnScalBufInfo     = int (*)(void*, ScalBufferInfoAbi*);
using FnScalSetCcb      = int (*)(void*, void*);
using FnScalStreamInfo  = int (*)(void*, ScalStreamInfoAbi*);
using FnScalStreamSub   = int (*)(void*, unsigned, unsigned);
using FnScalCgInfoV3    = int (*)(void*, ScalCgInfoV3Abi*);
using FnScalCgWait      = int (*)(void*, uint64_t, uint64_t);

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

inline std::string read_trimmed_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::string line;
    std::getline(ifs, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

inline uint64_t parse_hex_u64(const std::string& s) noexcept {
    if (s.empty()) return 0ULL;
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &endp, 16);
    return (endp != s.c_str()) ? static_cast<uint64_t>(v) : 0ULL;
}

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

#if defined(__unix__) && defined(__NR_mbind)
void try_mbind_node(void* addr, size_t len, int numa_node) noexcept {
    if (!addr || len == 0u || numa_node < 0 || numa_node >= 64) return;
    unsigned long nodemask = 1UL << static_cast<unsigned>(numa_node);
    constexpr int kMpolBind = 2;
    constexpr unsigned kMpolMfMove = 1u << 1;
    (void)::syscall(__NR_mbind, addr, len, kMpolBind, &nodemask, 64UL, kMpolMfMove);
}
#endif

// Standard HLS-2 8-card OAM full-mesh scale-up connectivity table:
// `kHls2Map[local_mod][local_nic] = {remote_mod, remote_nic, sub_nic_idx}`.
// `0xFF` denotes scale-out port (NICs 8, 22, 23).
// Derived from Intel Apache-2.0 HCL HLS-2 physical backplane wiring specification.
struct Hls2Pair {
    uint8_t rmod;
    uint8_t rnic;
    uint8_t sub;
};

constexpr Hls2Pair kSo{0xFFu, 0xFFu, 0xFFu};

constexpr Hls2Pair kHls2Map[8][kG2MaxNics] = {
    // Module 0
    {{3,0,0},{3,1,1},{7,2,0},{3,3,2},{7,4,1},{7,5,2},{4,6,0},{4,7,1},kSo,{4,9,2},
     {2,16,0},{2,17,1},{2,18,2},{1,13,0},{1,14,1},{1,15,2},{6,16,0},{6,17,1},{6,18,2},
     {5,19,0},{5,20,1},{5,21,2},kSo,kSo},
    // Module 1
    {{2,0,0},{2,1,1},{6,2,0},{2,3,2},{6,4,1},{6,5,2},{5,6,0},{5,7,1},kSo,{5,9,2},
     {7,10,0},{7,11,1},{7,12,2},{0,13,0},{0,14,1},{0,15,2},{3,16,0},{3,17,1},{3,18,2},
     {4,19,0},{4,20,1},{4,21,2},kSo,kSo},
    // Module 2
    {{1,0,0},{1,1,1},{5,2,0},{1,3,2},{5,4,1},{5,5,2},{6,6,0},{6,7,1},kSo,{6,9,2},
     {3,10,0},{3,11,1},{3,12,2},{4,13,0},{4,14,1},{4,15,2},{0,10,0},{0,11,1},{0,12,2},
     {7,19,0},{7,20,1},{7,21,2},kSo,kSo},
    // Module 3
    {{0,0,0},{0,1,1},{4,2,0},{0,3,2},{4,4,1},{4,5,2},{7,6,0},{7,7,1},kSo,{7,9,2},
     {2,10,0},{2,11,1},{2,12,2},{5,13,0},{5,14,1},{5,15,2},{1,16,0},{1,17,1},{1,18,2},
     {6,19,0},{6,20,1},{6,21,2},kSo,kSo},
    // Module 4 (Node A)
    {{7,0,0},{7,1,1},{3,2,0},{7,3,2},{3,4,1},{3,5,2},{0,6,0},{0,7,1},kSo,{0,9,2},
     {5,10,0},{5,11,1},{5,12,2},{2,13,0},{2,14,1},{2,15,2},{6,10,0},{6,11,1},{6,12,2},
     {1,19,0},{1,20,1},{1,21,2},kSo,kSo},
    // Module 5 (Node A)
    {{6,0,0},{6,1,1},{2,2,0},{6,3,2},{2,4,1},{2,5,2},{1,6,0},{1,7,1},kSo,{1,9,2},
     {4,10,0},{4,11,1},{4,12,2},{3,13,0},{3,14,1},{3,15,2},{7,16,0},{7,17,1},{7,18,2},
     {0,19,0},{0,20,1},{0,21,2},kSo,kSo},
    // Module 6 (Node A)
    {{5,0,0},{5,1,1},{1,2,0},{5,3,2},{1,4,1},{1,5,2},{2,6,0},{2,7,1},kSo,{2,9,2},
     {4,16,0},{4,17,1},{4,18,2},{7,13,0},{7,14,1},{7,15,2},{0,16,0},{0,17,1},{0,18,2},
     {3,19,0},{3,20,1},{3,21,2},kSo,kSo},
    // Module 7 (Node A)
    {{4,0,0},{4,1,1},{0,2,0},{4,3,2},{0,4,1},{0,5,2},{3,6,0},{3,7,1},kSo,{3,9,2},
     {1,10,0},{1,11,1},{1,12,2},{6,13,0},{6,14,1},{6,15,2},{5,16,0},{5,17,1},{5,18,2},
     {2,19,0},{2,20,1},{2,21,2},kSo,kSo},
};

} // namespace

// ============================================================================
// Helpers & Topology
// ============================================================================

const char* roce_backend_name(RoceBackendKind kind) noexcept {
    switch (kind) {
        case RoceBackendKind::BypassSingleRank:  return "bypass_tp1";
        case RoceBackendKind::DirectHblRoce:     return "direct_hbl_roce";
        case RoceBackendKind::HclLibrary:        return "libhcl";
        case RoceBackendKind::FastArShmFallback: return "fast_ar_shm_fallback";
    }
    return "unknown";
}

const char* deterministic_ar_algo_name(DeterministicArAlgorithm algo) noexcept {
    switch (algo) {
        case DeterministicArAlgorithm::Auto:                    return "auto";
        case DeterministicArAlgorithm::DirectFullMesh:          return "direct_full_mesh";
        case DeterministicArAlgorithm::FullMeshScatterGather:   return "full_mesh_scatter_gather";
        case DeterministicArAlgorithm::RecursiveDoublingStaged: return "recursive_doubling_staged";
        case DeterministicArAlgorithm::RingStagedAllGather:     return "ring_staged_allgather";
    }
    return "unknown";
}

const char* roce_reduce_kernel_name(RoceReduceKernelKind kind) noexcept {
    switch (kind) {
        case RoceReduceKernelKind::BanzRoceReduceBf16: return "banz_roce_reduce_bf16";
        case RoceReduceKernelKind::MhcCollapseBf16:    return "mhc_collapse_bf16";
        case RoceReduceKernelKind::Qwen4HcOpsMode6:    return "qwen4_hc_ops_bf16_mode6";
        case RoceReduceKernelKind::NativeRankSum4:     return "native_rank_sum4";
        case RoceReduceKernelKind::NativeRankSum8:     return "native_rank_sum8";
        case RoceReduceKernelKind::NativeRankSum4Residual: return "native_rank_sum4_residual";
        case RoceReduceKernelKind::NativeRankSum8Residual: return "native_rank_sum8_residual";
    }
    return "unknown";
}

uint8_t hls2_peer_module_for_nic(uint32_t local_module, uint32_t local_nic) noexcept {
    if (local_module >= 8u || local_nic >= kG2MaxNics) return 0xFFu;
    return kHls2Map[local_module][local_nic].rmod;
}

std::array<Hls2NicLink, kG2LinksPerPeer> hls2_scaleup_links(
    uint32_t local_module,
    uint32_t remote_module) noexcept {
    std::array<Hls2NicLink, kG2LinksPerPeer> out{};
    if (local_module >= 8u || remote_module >= 8u || local_module == remote_module) {
        return out;
    }
    for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
        const Hls2Pair& p = kHls2Map[local_module][nic];
        if (p.rmod == remote_module && p.sub < kG2LinksPerPeer) {
            out[p.sub] = Hls2NicLink{
                static_cast<uint8_t>(local_module),
                static_cast<uint8_t>(nic),
                p.rmod,
                p.rnic,
                p.sub
            };
        }
    }
    return out;
}

uint64_t hls2_safe_nic_mask_for_peers(uint32_t local_module,
                                      const std::vector<uint32_t>& peer_modules,
                                      const char* allowlist_override) noexcept {
    if (local_module >= 8u) return 0ULL;
    if (!ge::DirectScalCard::is_module_allowed(local_module, allowlist_override, nullptr)) {
        return 0ULL;
    }
    uint64_t mask = 0ULL;
    for (uint32_t peer : peer_modules) {
        if (peer == local_module || peer >= 8u) continue;
        if (!ge::DirectScalCard::is_module_allowed(peer, allowlist_override, nullptr)) {
            continue;
        }
        const auto links = hls2_scaleup_links(local_module, peer);
        for (const auto& lk : links) {
            if (lk.valid()) mask |= (1ULL << lk.local_nic);
        }
    }
    return mask;
}

// ============================================================================
// WQE Builders
// ============================================================================

void G2NicSqWqe::fill_linear_write(uint32_t wqe_idx,
                                   uint64_t local_va,
                                   uint64_t remote_va,
                                   uint32_t bytes,
                                   uint16_t reduction_cfg,
                                   G2NicCmplMode cmpl,
                                   uint32_t remote_sob_lbw,
                                   uint32_t cqe_tag,
                                   bool ack_req) noexcept {
    std::memset(this, 0, sizeof(*this));
    opcode           = static_cast<uint64_t>(G2NicWqeOpcode::kLinear);
    wqe_index        = static_cast<uint64_t>(wqe_idx & 0xFFu);
    reduction_opcode = static_cast<uint64_t>(reduction_cfg & 0x1FFFu);
    ackreq           = ack_req ? 1ULL : 0ULL;
    size             = bytes;
    local_address_lo = static_cast<uint32_t>(local_va & 0xFFFFFFFFULL);
    local_address_hi = static_cast<uint32_t>(local_va >> 32);
    remote_address_lo = static_cast<uint32_t>(remote_va & 0xFFFFFFFFULL);
    remote_address_hi = static_cast<uint32_t>(remote_va >> 32);
    completion_type  = static_cast<uint32_t>(cmpl) & 0x3u;
    if (cmpl == G2NicCmplMode::kSob) {
        remote_sync_object = remote_sob_lbw & 0x07FFFFFFu;
        // SOB_ADD = 1 in bit 31, increment = 1
        tag = (1u << 31) | 1u;
    } else if (cmpl == G2NicCmplMode::kCqUsr) {
        remote_sync_object = 0u;
        tag = cqe_tag;
    }
}

void G2NicRqWqe::fill_linear_cmpl(uint32_t wqe_idx,
                                  uint32_t bytes,
                                  G2NicCmplMode cmpl,
                                  uint32_t local_sob_lbw,
                                  uint32_t cqe_tag) noexcept {
    std::memset(this, 0, sizeof(*this));
    opcode          = static_cast<uint32_t>(G2NicWqeOpcode::kLinear);
    wqe_index       = wqe_idx & 0xFFu;
    size            = bytes;
    completion_type = static_cast<uint32_t>(cmpl) & 0x3u;
    if (cmpl == G2NicCmplMode::kSob) {
        local_sync_object     = local_sob_lbw & 0x07FFFFFFu;
        local_sync_object_val = 1u;
        sob_command           = 1u; // SOB_ADD
    } else {
        tag = cqe_tag;
    }
}

// ============================================================================
// Sysfs & Library Probes
// ============================================================================

SysfsIbDeviceInfo probe_sysfs_ib_device(uint32_t module_id,
                                        const std::string& sysfs_root) {
    SysfsIbDeviceInfo info{};
    info.module_id = module_id;
    auto topo = ge::resolve_gaudi_module_topology(module_id, sysfs_root);
    if (!topo.has_value()) return info;

    info.accel_index = topo->accel_index;
    info.numa_node   = topo->numa_node;
    info.uverbs_dev  = topo->uverbs_dev;
    info.ib_dev_name = "hbl_" + std::to_string(topo->accel_index);
    info.pci_bdf     = read_trimmed_file(
        sysfs_root + "/class/accel/accel" + std::to_string(topo->accel_index) + "/device/pci_addr");

    const std::string ib_dir = sysfs_root + "/class/infiniband/" + info.ib_dev_name;
    info.fw_ver         = read_trimmed_file(ib_dir + "/fw_ver");
    info.ports_mask     = parse_hex_u64(read_trimmed_file(ib_dir + "/ports_mask"));
    info.ext_ports_mask = parse_hex_u64(read_trimmed_file(ib_dir + "/ext_ports_mask"));

#if defined(__unix__)
    const std::string ports_dir = ib_dir + "/ports";
    DIR* d = ::opendir(ports_dir.c_str());
    if (!d) return info;
    info.found = true;
    std::vector<uint32_t> pnums;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] >= '1' && e->d_name[0] <= '9') {
            pnums.push_back(static_cast<uint32_t>(std::atoi(e->d_name)));
        }
    }
    ::closedir(d);
    std::sort(pnums.begin(), pnums.end());
    for (uint32_t pn : pnums) {
        const std::string p = ports_dir + "/" + std::to_string(pn);
        SysfsIbPortInfo pi{};
        pi.ib_port    = pn;
        pi.state      = read_trimmed_file(p + "/state");
        pi.phys_state = read_trimmed_file(p + "/phys_state");
        pi.rate       = read_trimmed_file(p + "/rate");
        pi.link_layer = read_trimmed_file(p + "/link_layer");
        pi.gid0       = read_trimmed_file(p + "/gids/0");
        pi.gid0_type  = read_trimmed_file(p + "/gid_attrs/types/0");
        pi.is_active  = (pi.state.find("ACTIVE") != std::string::npos);
        if (pi.is_active) ++info.active_port_count;
        info.ports.push_back(std::move(pi));
    }
#endif
    return info;
}

bool load_hbl_verbs_api(HblVerbsApiTable& out, std::string* err_msg) {
    unload_hbl_verbs_api(out);
#if !defined(__unix__)
    if (err_msg) *err_msg = "libhbl.so.1 dynamic loading is only supported on Linux";
    return false;
#else
    std::vector<std::string> candidates;
    if (const char* env = std::getenv("RDMA_CORE_LIB"); env && env[0] != '\0') {
        candidates.push_back(std::string(env) + "/libhbl.so.1");
        candidates.push_back(std::string(env) + "/libhbl.so");
    }
    candidates.push_back("/opt/habanalabs/rdma-core/lib/libhbl.so.1");
    candidates.push_back("/opt/habanalabs/rdma-core/src/build/lib/libhbl.so");
    candidates.push_back("libhbl.so.1");
    candidates.push_back("libhbl.so");

    std::string last_err;
    for (const auto& path : candidates) {
        ::dlerror();
        void* h = ::dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
        if (h) {
            out.handle = h;
            out.loaded_path = path;
            break;
        }
        const char* de = ::dlerror();
        if (de) last_err = de;
    }
    if (!out.handle) {
        if (err_msg) *err_msg = "Failed to dlopen libhbl.so.1: " + last_err;
        return false;
    }

    auto sym_req = [&](void*& slot, const char* name) -> bool {
        slot = ::dlsym(out.handle, name);
        if (!slot) {
            if (err_msg) *err_msg = std::string("Missing required symbol in libhbl: ") + name;
            return false;
        }
        ++out.resolved_count;
        return true;
    };

    const bool ok =
        sym_req(out.hbldv_is_supported,     "hbldv_is_supported") &&
        sym_req(out.hbldv_open_device,      "hbldv_open_device") &&
        sym_req(out.hbldv_query_device,     "hbldv_query_device") &&
        sym_req(out.hbldv_set_port_ex,      "hbldv_set_port_ex") &&
        sym_req(out.hbldv_query_port,       "hbldv_query_port") &&
        sym_req(out.hbldv_create_cq,        "hbldv_create_cq") &&
        sym_req(out.hbldv_query_cq,         "hbldv_query_cq") &&
        sym_req(out.hbldv_create_usr_fifo,  "hbldv_create_usr_fifo") &&
        sym_req(out.hbldv_destroy_usr_fifo, "hbldv_destroy_usr_fifo") &&
        sym_req(out.hbldv_modify_qp,        "hbldv_modify_qp") &&
        sym_req(out.hbldv_query_qp,         "hbldv_query_qp") &&
        sym_req(out.hbldv_reserve_coll_qps, "hbldv_reserve_coll_qps") &&
        sym_req(out.hlibv_get_device_list,  "hlibv_get_device_list") &&
        sym_req(out.hlibv_free_device_list, "hlibv_free_device_list") &&
        sym_req(out.hlibv_get_device_name,  "hlibv_get_device_name") &&
        sym_req(out.hlibv_close_device,     "hlibv_close_device") &&
        sym_req(out.hlibv_alloc_pd,         "hlibv_alloc_pd") &&
        sym_req(out.hlibv_dealloc_pd,       "hlibv_dealloc_pd") &&
        sym_req(out.hlibv_destroy_cq,       "hlibv_destroy_cq") &&
        sym_req(out.hlibv_create_qp,        "hlibv_create_qp") &&
        sym_req(out.hlibv_query_qp,         "hlibv_query_qp") &&
        sym_req(out.hlibv_destroy_qp,       "hlibv_destroy_qp") &&
        sym_req(out.hlibv_query_port,       "hlibv_query_port") &&
        sym_req(out.hlibv_query_gid,        "hlibv_query_gid");

    if (!ok) {
        unload_hbl_verbs_api(out);
        return false;
    }

    out.hlibv_reg_mr        = ::dlsym(out.handle, "hlibv_reg_mr");
    out.hlibv_reg_dmabuf_mr = ::dlsym(out.handle, "hlibv_reg_dmabuf_mr");
    return true;
#endif
}

void unload_hbl_verbs_api(HblVerbsApiTable& tbl) noexcept {
#if defined(__unix__)
    if (tbl.handle) ::dlclose(tbl.handle);
#endif
    tbl = HblVerbsApiTable{};
}

bool load_scal_nic_api(ScalNicApiTable& out, std::string* err_msg) {
    unload_scal_nic_api(out);
#if !defined(__unix__)
    if (err_msg) *err_msg = "libscal.so is only available on Linux";
    return false;
#else
    ::dlerror();
    void* h = ::dlopen("/usr/lib/habanalabs/libscal.so", RTLD_LOCAL | RTLD_LAZY);
    if (!h) h = ::dlopen("libscal.so", RTLD_LOCAL | RTLD_LAZY);
    if (!h) {
        const char* de = ::dlerror();
        if (err_msg) *err_msg = std::string("dlopen(libscal.so) failed: ") + (de ? de : "unknown");
        return false;
    }
    out.handle = h;
    out.scal_nics_db_fifos_init_and_allocV2 = ::dlsym(h, "scal_nics_db_fifos_init_and_allocV2");
    out.scal_get_nics_db_fifos_params       = ::dlsym(h, "scal_get_nics_db_fifos_params");
    out.scal_get_so_monitor_handle_by_name  = ::dlsym(h, "scal_get_so_monitor_handle_by_name");
    out.scal_monitor_pool_get_info          = ::dlsym(h, "scal_monitor_pool_get_info");
    out.scal_get_cluster_handle_by_name     = ::dlsym(h, "scal_get_cluster_handle_by_name");
    out.scal_cluster_get_info               = ::dlsym(h, "scal_cluster_get_info");
    out.scal_get_stream_handle_by_name      = ::dlsym(h, "scal_get_stream_handle_by_name");
    out.scal_stream_set_commands_buffer     = ::dlsym(h, "scal_stream_set_commands_buffer");
    out.scal_stream_get_info                = ::dlsym(h, "scal_stream_get_info");
    out.scal_stream_submit                  = ::dlsym(h, "scal_stream_submit");
    out.scal_get_completion_group_handle_by_name = ::dlsym(h, "scal_get_completion_group_handle_by_name");
    out.scal_completion_group_get_infoV3    = ::dlsym(h, "scal_completion_group_get_infoV3");
    out.scal_completion_group_wait          = ::dlsym(h, "scal_completion_group_wait");
    out.scal_get_pool_handle_by_name        = ::dlsym(h, "scal_get_pool_handle_by_name");
    out.scal_allocate_buffer                = ::dlsym(h, "scal_allocate_buffer");
    out.scal_free_buffer                    = ::dlsym(h, "scal_free_buffer");
    out.scal_buffer_get_info                = ::dlsym(h, "scal_buffer_get_info");
    out.scal_get_so_pool_handle_by_name     = ::dlsym(h, "scal_get_so_pool_handle_by_name");
    out.scal_so_pool_get_info               = ::dlsym(h, "scal_so_pool_get_info");
    return true;
#endif
}

void unload_scal_nic_api(ScalNicApiTable& tbl) noexcept {
#if defined(__unix__)
    if (tbl.handle) ::dlclose(tbl.handle);
#endif
    tbl = ScalNicApiTable{};
}

HclLibProbeResult probe_hcl_library() {
    HclLibProbeResult res{};
#if defined(__unix__)
    ::dlerror();
    std::string direct_err;
    void* h = ::dlopen("/usr/lib/habanalabs/libhcl.so", RTLD_LOCAL | RTLD_LAZY);
    if (!h) {
        const char* de = ::dlerror();
        if (de) direct_err = de;
    } else {
        res.libhcl_loaded = true;
        res.libhcl_path = "/usr/lib/habanalabs/libhcl.so";
        res.has_c_hccl_exports = (::dlsym(h, "hcclAllReduce") != nullptr);
        res.has_cpp_impl_exports =
            (::dlsym(h, "_Z18hcclAllReduce_implPKvPvm14hcclDataType_t11hcclRedOp_tS1_P20InternalStreamHandle") != nullptr) ||
            (::dlsym(h, "_Z14hcclInitDevicej") != nullptr);
        ::dlclose(h);
    }
    ge::HcclApiTable htbl{};
    std::string herr;
    res.libsynapse_hccl_resolved = ge::load_hccl_api(htbl, &herr);
    ge::unload_hccl_api(htbl);

    std::ostringstream oss;
    oss << "libhcl_standalone_dlopen=" << res.libhcl_loaded;
    if (!res.libhcl_loaded && !direct_err.empty()) {
        oss << " (reason: " << direct_err << ")";
    }
    oss << " c_hccl_exports=" << res.has_c_hccl_exports
        << " cpp_impl_exports=" << res.has_cpp_impl_exports
        << " libsynapse_hccl=" << res.libsynapse_hccl_resolved;
    if (!res.libsynapse_hccl_resolved && !herr.empty()) oss << " (" << herr << ")";
    res.detail = oss.str();
#else
    res.detail = "non-Linux build";
#endif
    return res;
}

DmabufExportProbeResult probe_hbm_dmabuf_export(ge::DirectScalCard& card,
                                                void* ibv_pd_opt,
                                                const HblVerbsApiTable* api_opt,
                                                uint64_t bytes) {
    DmabufExportProbeResult res{};
#if !defined(__unix__)
    (void)card; (void)ibv_pd_opt; (void)api_opt; (void)bytes;
    res.detail = "non-Linux build";
    return res;
#else
    if (!card.is_open()) {
        res.detail = "card not open";
        return res;
    }
    void* h = ::dlopen("/usr/lib/habanalabs/libhl-thunk.so", RTLD_LOCAL | RTLD_LAZY);
    if (!h) {
        res.detail = "dlopen(libhl-thunk.so) failed";
        return res;
    }
    using FnDevAlloc     = uint64_t (*)(int, uint64_t, uint64_t, bool, bool);
    using FnDevFree      = int (*)(int, uint64_t);
    using FnDevMap       = uint64_t (*)(int, uint64_t, uint64_t);
    using FnMemUnmap     = int (*)(int, uint64_t);
    using FnExportMapped = int (*)(int, uint64_t, uint64_t, uint64_t, uint32_t);
    auto fn_alloc  = reinterpret_cast<FnDevAlloc>(::dlsym(h, "hlthunk_device_memory_alloc"));
    auto fn_free   = reinterpret_cast<FnDevFree>(::dlsym(h, "hlthunk_device_memory_free"));
    auto fn_map    = reinterpret_cast<FnDevMap>(::dlsym(h, "hlthunk_device_memory_map"));
    auto fn_unmap  = reinterpret_cast<FnMemUnmap>(::dlsym(h, "hlthunk_memory_unmap"));
    auto fn_exp    = reinterpret_cast<FnExportMapped>(
        ::dlsym(h, "hlthunk_device_mapped_memory_export_dmabuf_fd"));
    if (!fn_exp || !fn_alloc || !fn_free || !fn_map || !fn_unmap) {
        res.detail = "hlthunk dmabuf/alloc symbols missing";
        ::dlclose(h);
        return res;
    }
    res.symbol_present = true;

    // Try direct hlthunk allocation first (2 MiB); if SCAL already claims all HBM inside
    // `global_hbm`, export from the `global_hbm` pool's driver-mapped base VA!
    const uint64_t export_sz = std::max<uint64_t>(bytes, 2ULL * 1024ULL * 1024ULL);
    uint64_t handle = fn_alloc(card.fd(), export_sz, 0ULL, false, false);
    uint64_t dev_va = 0ULL;
    bool own_alloc = false;
    if (handle != 0ULL) {
        dev_va = fn_map(card.fd(), handle, 0ULL);
        if (dev_va != 0ULL) {
            own_alloc = true;
        } else {
            fn_free(card.fd(), handle);
            handle = 0ULL;
        }
    }
    if (!own_alloc && card.scal_handle()) {
        struct ScalPoolInfoAbi {
            void*       scal;                // off 0
            const char* name;                // off 8
            uint32_t    idx;                 // off 16
            uint32_t    pad0;                // off 20
            uint64_t    device_base_address; // off 24
            void*       host_base_address;   // off 32
            uint32_t    core_base_address;   // off 40
            uint32_t    pad1;                // off 44
            uint64_t    total_size;          // off 48
            uint64_t    free_size;           // off 56
        };
        static_assert(sizeof(ScalPoolInfoAbi) == 64, "ScalPoolInfoAbi size mismatch");
        static_assert(offsetof(ScalPoolInfoAbi, device_base_address) == 24,
                      "ScalPoolInfoAbi device_base_address offset mismatch");
        void* hs = ::dlopen("/usr/lib/habanalabs/libscal.so", RTLD_LOCAL | RTLD_LAZY);
        if (hs) {
            auto fn_gp = reinterpret_cast<int (*)(void*, const char*, void**)>(
                ::dlsym(hs, "scal_get_pool_handle_by_name"));
            auto fn_pi = reinterpret_cast<int (*)(void*, ScalPoolInfoAbi*)>(
                ::dlsym(hs, "scal_pool_get_info"));
            void* pool = nullptr;
            ScalPoolInfoAbi pi{};
            if (fn_gp && fn_pi && fn_gp(card.scal_handle(), "global_hbm", &pool) == 0 &&
                pool && fn_pi(pool, &pi) == 0 && pi.device_base_address != 0ULL) {
                dev_va = pi.device_base_address;
            }
            ::dlclose(hs);
        }
    }
    if (dev_va == 0ULL) {
        res.detail = "no driver-mapped HBM base VA available";
        ::dlclose(h);
        return res;
    }

    errno = 0;
    const int dmabuf_fd = fn_exp(card.fd(), dev_va, export_sz, 0ULL,
                                 static_cast<uint32_t>(O_RDWR | O_CLOEXEC));
    res.export_rc = dmabuf_fd;
    res.export_errno = (dmabuf_fd < 0) ? -dmabuf_fd : 0;
    if (dmabuf_fd >= 0) {
        res.export_succeeded = true;
        if (ibv_pd_opt && api_opt && api_opt->hlibv_reg_dmabuf_mr) {
            res.ibv_reg_dmabuf_attempted = true;
            auto fn_reg = reinterpret_cast<FnIbvRegDmabufMr>(api_opt->hlibv_reg_dmabuf_mr);
            errno = 0;
            void* mr = fn_reg(ibv_pd_opt, 0ULL, static_cast<size_t>(export_sz),
                              dev_va, dmabuf_fd, 3 /* LOCAL_WRITE|REMOTE_WRITE */);
            res.ibv_reg_dmabuf_errno = mr ? 0 : errno;
        }
        ::close(dmabuf_fd);
    }

    if (own_alloc) {
        fn_unmap(card.fd(), dev_va);
        fn_free(card.fd(), handle);
    }
    ::dlclose(h);

    std::ostringstream oss;
    oss << "src=" << (own_alloc ? "hlthunk_alloc" : "scal_global_hbm")
        << " size=" << (export_sz >> 20) << "MiB va=0x" << std::hex << dev_va << std::dec
        << " export_fd_or_rc=" << res.export_rc;
    if (res.export_rc < 0) {
        oss << " (" << std::strerror(res.export_errno) << ")";
    }
    if (res.ibv_reg_dmabuf_attempted) {
        oss << " hlibv_reg_dmabuf_mr_errno=" << res.ibv_reg_dmabuf_errno
            << " (" << std::strerror(res.ibv_reg_dmabuf_errno) << ")";
    }
    res.detail = oss.str();
    return res;
#endif
}

// ============================================================================
// DirectRoceCard
// ============================================================================

struct DirectRoceCard::SyntheticPortStorage {
    std::mutex               cq_mu;
    std::vector<G2NicSqWqe>  swq;
    std::vector<G2NicRqWqe>  rwq;
    std::vector<std::unique_ptr<std::vector<G2NicSqWqe>>> extra_swqs;
    std::vector<std::unique_ptr<std::vector<G2NicRqWqe>>> extra_rwqs;
    std::vector<G2NicCqeRaw> cq_mem;
    uint32_t                 cq_pi = 0u;
    uint64_t                 cq_ci_reg = 0ULL;
    uint32_t                 fifo_ci = 0u;
    alignas(8) uint32_t      fifo_regs[2]{};
};

DirectRoceCard::DirectRoceCard() = default;

DirectRoceCard::~DirectRoceCard() {
    close();
}

bool DirectRoceCard::open(ge::DirectScalCard& card,
                          uint64_t allowed_hw_nic_mask,
                          std::string* err_msg) {
    close();
    if (!card.is_open()) {
        if (err_msg) *err_msg = "DirectScalCard must be opened before DirectRoceCard::open";
        return false;
    }
    const uint32_t mod = card.module_id();
    if (!ge::DirectScalCard::is_module_allowed(mod, nullptr, err_msg)) {
        return false;
    }
    auto topo = ge::resolve_gaudi_module_topology(mod);
    if (!topo.has_value()) {
        if (err_msg) *err_msg = "Failed to resolve sysfs topology for module " + std::to_string(mod);
        return false;
    }

    if (!load_hbl_verbs_api(api_, err_msg)) {
        return false;
    }

    module_id_   = mod;
    accel_index_ = topo->accel_index;
    ib_dev_name_ = "hbl_" + std::to_string(accel_index_);
    nic2port_.fill(-1);
    port2nic_.fill(-1);

    auto fn_get_list  = reinterpret_cast<FnIbvGetDevList>(api_.hlibv_get_device_list);
    auto fn_free_list = reinterpret_cast<FnIbvFreeDevList>(api_.hlibv_free_device_list);
    auto fn_get_name  = reinterpret_cast<FnIbvGetDevName>(api_.hlibv_get_device_name);
    auto fn_open      = reinterpret_cast<FnHbldvOpenDev>(api_.hbldv_open_device);
    auto fn_qdev      = reinterpret_cast<FnHbldvQueryDev>(api_.hbldv_query_device);
    auto fn_alloc_pd  = reinterpret_cast<FnIbvAllocPd>(api_.hlibv_alloc_pd);

    int num_devs = 0;
    void** list = fn_get_list(&num_devs);
    if (!list || num_devs <= 0) {
        if (list) fn_free_list(list);
        if (err_msg) *err_msg = "hlibv_get_device_list returned 0 devices (is /dev/infiniband/uverbs* mounted?)";
        close();
        return false;
    }

    void* target_dev = nullptr;
    std::string seen;
    for (int i = 0; list[i] != nullptr; ++i) {
        const char* nm = fn_get_name(list[i]);
        if (nm) {
            if (!seen.empty()) seen += ",";
            seen += nm;
            if (ib_dev_name_ == nm) {
                target_dev = list[i];
                break;
            }
        }
    }
    if (!target_dev) {
        fn_free_list(list);
        if (err_msg) *err_msg = "IB device " + ib_dev_name_ + " not found (seen: " + seen + ")";
        close();
        return false;
    }

    HbldvUcontextAttrAbi uattr{};
    uattr.ports_mask = 0ULL; // Driver opens all active device ports
    uattr.core_fd    = card.fd();
    errno = 0;
    ibctx_ = fn_open(target_dev, &uattr);
    const int open_err = errno;
    fn_free_list(list);
    if (!ibctx_) {
        if (err_msg) {
            *err_msg = "hbldv_open_device(" + ib_dev_name_ + ", fd=" + std::to_string(card.fd()) +
                       ") failed: errno=" + std::to_string(open_err) + " (" + std::strerror(open_err) + ")";
        }
        close();
        return false;
    }

    ibpd_ = fn_alloc_pd(ibctx_);
    if (!ibpd_) {
        if (err_msg) *err_msg = "hlibv_alloc_pd(" + ib_dev_name_ + ") failed";
        close();
        return false;
    }

    HbldvDeviceAttrAbi dattr{};
    const int qrc = fn_qdev(ibctx_, &dattr);
    if (qrc != 0) {
        if (err_msg) *err_msg = "hbldv_query_device failed rc=" + std::to_string(qrc);
        close();
        return false;
    }
    dev_caps_.caps           = dattr.caps;
    dev_caps_.num_ports      = dattr.num_ports;
    dev_caps_.ext_ports_mask = dattr.ext_ports_mask;
    dev_caps_.hw_ports_mask  = dattr.hw_ports_mask;

    // Build bidirectional 0-based HW NIC <-> 1-based IB port map.
    uint32_t ib_port = 1u;
    for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
        if ((dev_caps_.hw_ports_mask & (1ULL << nic)) == 0ULL) continue;
        nic2port_[nic]     = static_cast<int32_t>(ib_port);
        port2nic_[ib_port] = static_cast<int32_t>(nic);
        ++ib_port;
    }

    // Strict safety mask: NEVER allow configuring a scale-up NIC wired to a disallowed module
    // (such as live Node B modules 0, 1, 2, 3)!
    uint64_t safe_mask = 0ULL;
    for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
        if ((dev_caps_.hw_ports_mask & (1ULL << nic)) == 0ULL) continue;
        const uint8_t peer = hls2_peer_module_for_nic(module_id_, nic);
        if (peer < 8u && ge::DirectScalCard::is_module_allowed(peer, nullptr, nullptr)) {
            safe_mask |= (1ULL << nic);
        }
    }
    allowed_hw_nic_mask_ = (allowed_hw_nic_mask == 0ULL)
        ? safe_mask
        : (allowed_hw_nic_mask & safe_mask);

    // Explicitly reject any caller request that attempts to include a Node B facing NIC.
    if (allowed_hw_nic_mask != 0ULL) {
        for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
            if ((allowed_hw_nic_mask & (1ULL << nic)) == 0ULL) continue;
            const uint8_t peer = hls2_peer_module_for_nic(module_id_, nic);
            if (peer < 4u && !ge::DirectScalCard::is_module_allowed(peer, nullptr, nullptr)) {
                if (err_msg) {
                    *err_msg = "Refused to enable NIC " + std::to_string(nic) +
                               " wired to disallowed Node B module " + std::to_string(peer);
                }
                close();
                return false;
            }
        }
    }

    return true;
}

void DirectRoceCard::close() noexcept {
    if (api_.handle) {
        auto fn_destroy_qp   = reinterpret_cast<FnIbvDestroyQp>(api_.hlibv_destroy_qp);
        auto fn_destroy_cq   = reinterpret_cast<FnIbvDestroyCq>(api_.hlibv_destroy_cq);
        auto fn_destroy_fifo = reinterpret_cast<FnHbldvDestroyFifo>(api_.hbldv_destroy_usr_fifo);
        auto fn_dealloc_pd   = reinterpret_cast<FnIbvDeallocPd>(api_.hlibv_dealloc_pd);
        auto fn_close_dev    = reinterpret_cast<FnIbvCloseDev>(api_.hlibv_close_device);

        for (auto& q : qps_) {
            if (q.ibqp && fn_destroy_qp) {
                (void)fn_destroy_qp(q.ibqp);
                q.ibqp = nullptr;
            }
        }
        qps_.clear();

        for (auto& ps : ports_) {
            if (ps.usr_fifo_handle && fn_destroy_fifo) {
                (void)fn_destroy_fifo(static_cast<HbldvUsrFifoAbi*>(ps.usr_fifo_handle));
            }
            if (ps.cq_handle && fn_destroy_cq) {
                (void)fn_destroy_cq(ps.cq_handle);
            }
            ps = DirectRocePortState{};
        }

        if (ibpd_ && fn_dealloc_pd) {
            (void)fn_dealloc_pd(ibpd_);
            ibpd_ = nullptr;
        }
        if (ibctx_ && fn_close_dev) {
            (void)fn_close_dev(ibctx_);
            ibctx_ = nullptr;
        }
    }
    qps_.clear();
    for (auto& ps : ports_) ps = DirectRocePortState{};
    for (auto& sp : synth_ports_) sp.reset();
    on_synthetic_db_ = {};
    synthetic_open_ = false;
    ibpd_ = nullptr;
    ibctx_ = nullptr;
    allowed_hw_nic_mask_ = 0ULL;
    dev_caps_ = DirectRoceDeviceCaps{};
    nic2port_.fill(-1);
    port2nic_.fill(-1);
    unload_hbl_verbs_api(api_);
}

int32_t DirectRoceCard::hw_nic_to_ib_port(uint32_t hw_nic) const noexcept {
    return (hw_nic < kG2MaxNics) ? nic2port_[hw_nic] : -1;
}

int32_t DirectRoceCard::ib_port_to_hw_nic(uint32_t ib_port) const noexcept {
    return (ib_port >= 1u && ib_port <= kG2MaxNics) ? port2nic_[ib_port] : -1;
}

bool DirectRoceCard::is_port_active(uint32_t hw_nic, uint32_t* out_active_mtu) const noexcept {
    if (!is_open() || hw_nic >= kG2MaxNics || nic2port_[hw_nic] < 1) return false;
    auto fn_qport = reinterpret_cast<FnIbvQueryPort>(api_.hlibv_query_port);
    IbvPortAttrAbi pa{};
    if (fn_qport(ibctx_, static_cast<uint8_t>(nic2port_[hw_nic]), &pa) != 0) return false;
    if (out_active_mtu) *out_active_mtu = pa.active_mtu;
    return pa.state == kIbvPortActive;
}

bool DirectRoceCard::query_port_caps(uint32_t hw_nic,
                                     uint32_t* out_max_qps,
                                     uint32_t* out_max_cqs,
                                     uint32_t* out_max_usr_fifos,
                                     uint8_t* out_advanced) const noexcept {
    if (!is_open() || hw_nic >= kG2MaxNics || nic2port_[hw_nic] < 1) return false;
    auto fn_qp = reinterpret_cast<FnHbldvQueryPort>(api_.hbldv_query_port);
    HbldvQueryPortAttrAbi hpa{};
    if (fn_qp(ibctx_, static_cast<uint32_t>(nic2port_[hw_nic]), &hpa) != 0) return false;
    if (out_max_qps) *out_max_qps = hpa.max_num_of_qps;
    if (out_max_cqs) *out_max_cqs = hpa.max_num_of_cqs;
    if (out_max_usr_fifos) *out_max_usr_fifos = hpa.max_num_of_usr_fifos;
    if (out_advanced) *out_advanced = hpa.advanced;
    return true;
}

bool DirectRoceCard::setup_port(uint32_t hw_nic,
                                uint32_t max_qps,
                                uint32_t wq_depth,
                                uint32_t num_cqes,
                                std::string* err_msg) {
    if (!is_open()) {
        if (err_msg) *err_msg = "DirectRoceCard not open";
        return false;
    }
    if (hw_nic >= kG2MaxNics || nic2port_[hw_nic] < 1) {
        if (err_msg) *err_msg = "Invalid or inactive hw_nic " + std::to_string(hw_nic);
        return false;
    }
    if ((allowed_hw_nic_mask_ & (1ULL << hw_nic)) == 0ULL) {
        if (err_msg) *err_msg = "hw_nic " + std::to_string(hw_nic) + " blocked by safety allowlist";
        return false;
    }
    if (ports_[hw_nic].ready) return true;
    if (wq_depth == 0u || (wq_depth & (wq_depth - 1u)) != 0u) {
        if (err_msg) *err_msg = "wq_depth must be a power of 2";
        return false;
    }

    const uint32_t ib_port = static_cast<uint32_t>(nic2port_[hw_nic]);
    auto fn_set_port   = reinterpret_cast<FnHbldvSetPortEx>(api_.hbldv_set_port_ex);
    auto fn_create_cq  = reinterpret_cast<FnHbldvCreateCq>(api_.hbldv_create_cq);
    auto fn_query_cq   = reinterpret_cast<FnHbldvQueryCq>(api_.hbldv_query_cq);
    auto fn_create_fifo = reinterpret_cast<FnHbldvCreateFifo>(api_.hbldv_create_usr_fifo);

    HbldvPortExAttrAbi pattr{};
    pattr.port_num = ib_port;
    pattr.caps     = kHbldvPortCapAdvanced;
    pattr.wq_arr_attr[kHbldvWqArrGeneric].max_num_of_wqs        = std::max(2u, max_qps);
    pattr.wq_arr_attr[kHbldvWqArrGeneric].max_num_of_wqes_in_wq = wq_depth;
    pattr.wq_arr_attr[kHbldvWqArrGeneric].mem_id                = kHbldvMemHost;
    pattr.wq_arr_attr[kHbldvWqArrGeneric].swq_granularity       = kHbldvSwqeGran32B;

    errno = 0;
    int rc = fn_set_port(ibctx_, &pattr);
    if (rc != 0) {
        const int e = (errno != 0) ? errno : rc;
        if (err_msg) {
            *err_msg = "hbldv_set_port_ex(nic=" + std::to_string(hw_nic) +
                       ", ib_port=" + std::to_string(ib_port) + ") failed rc=" +
                       std::to_string(rc) + " (" + std::strerror(e) + ")";
        }
        return false;
    }

    HbldvCqAttrAbi cq_attr{};
    cq_attr.port_num = static_cast<uint8_t>(ib_port);
    cq_attr.cq_type  = kHbldvCqTypeQp;
    errno = 0;
    void* cq = fn_create_cq(ibctx_, static_cast<int>(num_cqes), nullptr, 0, &cq_attr);
    if (!cq) {
        const int e = errno;
        if (err_msg) {
            *err_msg = "hbldv_create_cq(nic=" + std::to_string(hw_nic) +
                       ") failed errno=" + std::to_string(e) + " (" + std::strerror(e) + ")";
        }
        return false;
    }

    HbldvQueryCqAttrAbi qcq{};
    rc = fn_query_cq(cq, &qcq);
    if (rc != 0) {
        reinterpret_cast<FnIbvDestroyCq>(api_.hlibv_destroy_cq)(cq);
        if (err_msg) *err_msg = "hbldv_query_cq failed rc=" + std::to_string(rc);
        return false;
    }

    HbldvUsrFifoAttrAbi fattr{};
    fattr.port_num      = ib_port;
    fattr.usr_fifo_type = kHbldvUsrFifoTypeDb;
    errno = 0;
    HbldvUsrFifoAbi* fifo = fn_create_fifo(ibctx_, &fattr);
    if (!fifo) {
        const int e = errno;
        reinterpret_cast<FnIbvDestroyCq>(api_.hlibv_destroy_cq)(cq);
        if (err_msg) {
            *err_msg = "hbldv_create_usr_fifo(nic=" + std::to_string(hw_nic) +
                       ") failed errno=" + std::to_string(e) + " (" + std::strerror(e) + ")";
        }
        return false;
    }

    DirectRocePortState& ps = ports_[hw_nic];
    ps.ready            = true;
    ps.hw_nic           = hw_nic;
    ps.ib_port          = ib_port;
    ps.max_qps          = std::max(2u, max_qps);
    ps.wq_depth         = wq_depth;
    ps.cq_handle        = cq;
    ps.cq_mem_cpu       = qcq.mem_cpu_addr;
    ps.cq_pi_cpu        = qcq.pi_cpu_addr;
    ps.cq_regs_cpu      = qcq.regs_cpu_addr;
    ps.cq_regs_offset   = qcq.regs_offset;
    ps.cq_size          = qcq.cq_size;
    ps.cq_num           = qcq.cq_num;
    ps.cq_ci            = 0u;
    ps.usr_fifo_handle  = fifo;
    ps.fifo_ci_cpu      = fifo->ci_cpu_addr;
    ps.fifo_regs_cpu    = fifo->regs_cpu_addr;
    ps.fifo_regs_offset = fifo->regs_offset;
    ps.fifo_num         = fifo->usr_fifo_num;
    ps.fifo_size        = fifo->size;
    ps.fifo_bp_thresh   = fifo->bp_thresh;
    ps.fifo_pi          = 0u;
    return true;
}

int DirectRoceCard::create_write_qp(uint32_t hw_nic,
                                    DirectRoceQpInfo* out_info,
                                    bool enable_loopback_cap,
                                    std::string* err_msg) {
    if (!is_open() || hw_nic >= kG2MaxNics || !ports_[hw_nic].ready) {
        if (err_msg) *err_msg = "Port not initialized for hw_nic " + std::to_string(hw_nic);
        return -1;
    }
    const DirectRocePortState& ps = ports_[hw_nic];
    auto fn_create_qp  = reinterpret_cast<FnIbvCreateQp>(api_.hlibv_create_qp);
    auto fn_destroy_qp = reinterpret_cast<FnIbvDestroyQp>(api_.hlibv_destroy_qp);
    auto fn_mod_qp     = reinterpret_cast<FnHbldvModifyQp>(api_.hbldv_modify_qp);
    auto fn_qqp        = reinterpret_cast<FnHbldvQueryQp>(api_.hbldv_query_qp);
    auto fn_qgid       = reinterpret_cast<FnIbvQueryGid>(api_.hlibv_query_gid);

    IbvQpInitAttrAbi init_attr{};
    init_attr.send_cq          = ps.cq_handle;
    init_attr.recv_cq          = ps.cq_handle;
    init_attr.cap.max_send_wr  = ps.wq_depth;
    init_attr.cap.max_recv_wr  = 1u;
    init_attr.cap.max_send_sge = 1u;
    init_attr.cap.max_recv_sge = 1u;
    init_attr.qp_type          = kIbvQptRc;

    errno = 0;
    void* ibqp = fn_create_qp(ibpd_, &init_attr);
    if (!ibqp) {
        const int e = errno;
        if (err_msg) {
            *err_msg = "hlibv_create_qp(nic=" + std::to_string(hw_nic) +
                       ") failed errno=" + std::to_string(e) + " (" + std::strerror(e) + ")";
        }
        return -1;
    }

    IbvQpAttrAbi qa{};
    qa.qp_state        = kIbvQpsInit;
    qa.port_num        = static_cast<uint8_t>(ps.ib_port);
    qa.pkey_index      = 0u;
    qa.qp_access_flags = kIbvAccessRemoteWrite;

    HbldvQpAttrAbi hqa{};
    hqa.wq_type        = kHbldvWqWrite;
    hqa.wq_granularity = kHbldvSwqeGran32B;
    if (enable_loopback_cap) hqa.caps |= kHbldvQpCapLoopback;

    const int mask = kIbvQpState | kIbvQpPkeyIndex | kIbvQpPort | kIbvQpAccessFlags;
    errno = 0;
    int rc = fn_mod_qp(ibqp, &qa, mask, &hqa);
    if (rc != 0) {
        const int e = (errno != 0) ? errno : rc;
        fn_destroy_qp(ibqp);
        if (err_msg) {
            *err_msg = "hbldv_modify_qp(INIT, nic=" + std::to_string(hw_nic) +
                       ") failed rc=" + std::to_string(rc) + " (" + std::strerror(e) + ")";
        }
        return -1;
    }

    HbldvQueryQpAttrAbi dqa{};
    rc = fn_qqp(ibqp, &dqa);
    if (rc != 0) {
        fn_destroy_qp(ibqp);
        if (err_msg) *err_msg = "hbldv_query_qp failed rc=" + std::to_string(rc);
        return -1;
    }

    IbvGidAbi gid0{};
    (void)fn_qgid(ibctx_, static_cast<uint8_t>(ps.ib_port), 0, &gid0);

    DirectRoceQpState st{};
    st.ibqp             = ibqp;
    st.swq_cpu          = dqa.swq_cpu_addr;
    st.rwq_cpu          = dqa.rwq_cpu_addr;
    st.hw_nic           = hw_nic;
    st.ib_port          = ps.ib_port;
    st.qp_num           = dqa.qp_num;
    st.wq_depth         = ps.wq_depth;
    st.loopback_enabled = enable_loopback_cap;
    std::memcpy(st.local_gid0, gid0.raw, 16u);

    const int idx = static_cast<int>(qps_.size());
    qps_.push_back(st);

    if (out_info) {
        out_info->module_id = module_id_;
        out_info->hw_nic    = hw_nic;
        out_info->ib_port   = ps.ib_port;
        out_info->qp_num    = dqa.qp_num;
        out_info->wq_depth  = ps.wq_depth;
        std::memcpy(out_info->gid0, gid0.raw, 16u);
    }
    return idx;
}

bool DirectRoceCard::connect_qp(int qp_idx,
                                uint32_t remote_qpn,
                                const uint8_t remote_gid[16],
                                uint32_t path_mtu,
                                bool enable_loopback_cap,
                                int* out_errno,
                                std::string* err_msg) {
    if (out_errno) *out_errno = 0;
    if (!is_open() || qp_idx < 0 || static_cast<size_t>(qp_idx) >= qps_.size()) {
        if (err_msg) *err_msg = "Invalid qp_idx";
        return false;
    }
    DirectRoceQpState& st = qps_[static_cast<size_t>(qp_idx)];
    auto fn_mod_qp = reinterpret_cast<FnHbldvModifyQp>(api_.hbldv_modify_qp);

    // 1. Transition INIT -> RTR.
    IbvQpAttrAbi rtr{};
    rtr.qp_state              = kIbvQpsRtr;
    rtr.path_mtu              = path_mtu;
    rtr.dest_qp_num           = remote_qpn;
    rtr.rq_psn                = 0u;
    rtr.max_dest_rd_atomic    = 1u;
    rtr.min_rnr_timer         = 0u;
    rtr.ah_attr.port_num      = static_cast<uint8_t>(st.ib_port);
    rtr.ah_attr.is_global     = 1u;
    rtr.ah_attr.grh.hop_limit = 0xFFu;
    rtr.ah_attr.grh.sgid_index = 0u;
    if (remote_gid) {
        std::memcpy(rtr.ah_attr.grh.dgid.raw, remote_gid, 16u);
    } else {
        std::memcpy(rtr.ah_attr.grh.dgid.raw, st.local_gid0, 16u);
    }

    HbldvQpAttrAbi hrtr{};
    hrtr.wq_granularity = kHbldvSwqeGran32B;
    hrtr.priority       = 1u;
    if (enable_loopback_cap) hrtr.caps |= kHbldvQpCapLoopback;

    const int rtr_mask = kIbvQpState | kIbvQpAv | kIbvQpPathMtu | kIbvQpDestQpn |
                         kIbvQpRqPsn | kIbvQpMaxDestRdAtomic | kIbvQpMinRnrTimer;
    errno = 0;
    int rc = fn_mod_qp(st.ibqp, &rtr, rtr_mask, &hrtr);
    if (rc != 0) {
        const int e = (errno != 0) ? errno : rc;
        if (out_errno) *out_errno = e;
        if (err_msg) {
            *err_msg = "hbldv_modify_qp(RTR, nic=" + std::to_string(st.hw_nic) +
                       ", qpn=" + std::to_string(st.qp_num) + ") failed rc=" +
                       std::to_string(rc) + " errno=" + std::to_string(e) +
                       " (" + std::strerror(e) + ")";
        }
        return false;
    }

    // 2. Transition RTR -> RTS.
    IbvQpAttrAbi rts{};
    rts.qp_state      = kIbvQpsRts;
    rts.dest_qp_num   = remote_qpn;
    rts.timeout       = 13u;
    rts.retry_cnt     = 7u;
    rts.rnr_retry     = 7u;
    rts.sq_psn        = 0u;
    rts.max_rd_atomic = 1u;

    // Note (Gaudi 2 SW-61290): leave `dest_wq_size = 0` for non-RDV HBLDV_WQ_WRITE QPs;
    // setting non-zero enforces `remote >= 4 * local` for RDV rollback safety.
    // Note (gaudi2_cn.c normalize_priority): requester priority MUST be in [1..3] (0 is driver-reserved).
    HbldvQpAttrAbi hrts{};
    hrts.dest_wq_size   = 0u;
    hrts.priority       = 1u;
    hrts.congestion_wnd = 0u;
    if (enable_loopback_cap) hrts.caps |= kHbldvQpCapLoopback;

    const int rts_mask = kIbvQpState | kIbvQpTimeout | kIbvQpRetryCnt |
                         kIbvQpRnrRetry | kIbvQpSqPsn | kIbvQpMaxQpRdAtomic;
    errno = 0;
    rc = fn_mod_qp(st.ibqp, &rts, rts_mask, &hrts);
    if (rc != 0) {
        const int e = (errno != 0) ? errno : rc;
        if (out_errno) *out_errno = e;
        if (err_msg) {
            *err_msg = "hbldv_modify_qp(RTS, nic=" + std::to_string(st.hw_nic) +
                       ", qpn=" + std::to_string(st.qp_num) + ") failed rc=" +
                       std::to_string(rc) + " errno=" + std::to_string(e) +
                       " (" + std::strerror(e) + ")";
        }
        return false;
    }

    // Kernel maps host-backed SWQ and RWQ rings during RTS (HBL_CNI_OP_SET_REQ_CONN_CTX),
    // so re-query `hbldv_query_qp` now to populate live mmap'd `swq_cpu` and `rwq_cpu`!
    auto fn_qqp = reinterpret_cast<FnHbldvQueryQp>(api_.hbldv_query_qp);
    HbldvQueryQpAttrAbi dqa{};
    if (fn_qqp(st.ibqp, &dqa) == 0) {
        if (dqa.qp_num != 0u) st.qp_num = dqa.qp_num;
        st.swq_cpu = dqa.swq_cpu_addr;
        st.rwq_cpu = dqa.rwq_cpu_addr;
    }

    st.remote_qpn       = remote_qpn;
    st.connected        = true;
    st.loopback_enabled = enable_loopback_cap;
    return true;
}

bool DirectRoceCard::post_rdma_write(int qp_idx,
                                     uint64_t local_hbm_va,
                                     uint64_t remote_hbm_va,
                                     uint32_t bytes,
                                     uint16_t reduction_cfg,
                                     G2NicCmplMode cmpl,
                                     uint32_t local_sob_lbw,
                                     uint32_t remote_sob_lbw,
                                     uint32_t cqe_tag,
                                     bool ack_req,
                                     std::string* err_msg) {
    if (!is_open() || qp_idx < 0 || static_cast<size_t>(qp_idx) >= qps_.size()) {
        if (err_msg) *err_msg = "Invalid qp_idx";
        return false;
    }
    DirectRoceQpState& st = qps_[static_cast<size_t>(qp_idx)];
    if (!st.connected || !st.swq_cpu) {
        if (err_msg) *err_msg = "QP not connected or swq_cpu_addr null";
        return false;
    }
    if (st.wq_depth == 0u || (st.wq_depth & (st.wq_depth - 1u)) != 0u) {
        if (err_msg) *err_msg = "QP wq_depth is not a power of 2";
        return false;
    }
    // Single-threaded port access invariant: callers serialize post/ring per port.
    const uint32_t slot = st.pi & (st.wq_depth - 1u);
    auto* swqe = reinterpret_cast<G2NicSqWqe*>(st.swq_cpu) + slot;
    swqe->fill_linear_write(slot, local_hbm_va, remote_hbm_va, bytes,
                            reduction_cfg, cmpl, remote_sob_lbw, cqe_tag, ack_req);
    if (st.rwq_cpu) {
        auto* rwqe = reinterpret_cast<G2NicRqWqe*>(st.rwq_cpu) + slot;
        rwqe->fill_linear_cmpl(slot, bytes, cmpl, local_sob_lbw, cqe_tag);
    }
    st.pi = (st.pi + 1u) & (st.wq_depth - 1u);
    return true;
}

bool DirectRoceCard::ring_doorbell(int qp_idx,
                                   double timeout_ms,
                                   std::string* err_msg) {
    return ring_doorbell_batch(&qp_idx, 1u, timeout_ms, err_msg);
}

bool DirectRoceCard::ring_doorbell_batch(const int* qp_indices,
                                         size_t count,
                                         double timeout_ms,
                                         std::string* err_msg) {
    if (count == 0u) return true;
    if (!qp_indices || !is_open()) {
        if (err_msg) *err_msg = "Invalid qp_indices or card not open";
        return false;
    }

    // Validate all QP/port metadata before emitting the shared store fence.
    for (size_t i = 0u; i < count; ++i) {
        const int qp_idx = qp_indices[i];
        if (qp_idx < 0 || static_cast<size_t>(qp_idx) >= qps_.size()) {
            if (err_msg) *err_msg = "Invalid qp_idx";
            return false;
        }
        const DirectRoceQpState& st = qps_[static_cast<size_t>(qp_idx)];
        const DirectRocePortState& ps = ports_[st.hw_nic];
        if (!ps.ready || !ps.fifo_regs_cpu) {
            if (err_msg) *err_msg = "Port user DB FIFO not initialized";
            return false;
        }
        const uint32_t max_entries = (ps.fifo_size >= 16u) ? (ps.fifo_size / 8u) : 1u;
        if ((max_entries & (max_entries - 1u)) != 0u) {
            if (err_msg) *err_msg = "NIC user DB FIFO max_entries is not a power of 2";
            return false;
        }
    }

    // ONE shared store fence covering all prior host-mapped SWQ/RWQ writes across the batch.
    std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif

    // Lazy clock init: zero vDSO `clock_gettime` calls on the common non-full fast path.
    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    const bool immediate_expire = !(timeout_ms > 0.0);
    const double clamped_ms = std::isfinite(timeout_ms) ? std::min(timeout_ms, 1.0e9) : 1.0e9;
    bool wrote_any_mmio = false;
    auto flush_wc_doorbells = [&]() noexcept {
        if (!wrote_any_mmio) return;
        // Flush write-combining BAR fill buffers after the doorbell burst so the last
        // doorbell cannot linger and cause latency spikes or timeouts (verified).
        std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        wrote_any_mmio = false;
    };

    for (size_t i = 0u; i < count; ++i) {
        const DirectRoceQpState& st = qps_[static_cast<size_t>(qp_indices[i])];
        DirectRocePortState& ps = ports_[st.hw_nic];
        const uint32_t max_entries = (ps.fifo_size >= 16u) ? (ps.fifo_size / 8u) : 1u;

        // Respect Gaudi 2 DB FIFO capacity with +1 extra guard for HW CI lag bug.
        if (ps.fifo_ci_cpu && max_entries > (kG2DbFifoExtraGuard + 1u)) {
            const auto* ci_ptr = reinterpret_cast<const volatile uint32_t*>(ps.fifo_ci_cpu);
            uint32_t spins = 0u;
            for (;;) {
                // Note: HW DB FIFO `ci_cpu_addr` counts consumed 8-byte entries (not bytes).
                const uint32_t ci_entries = *ci_ptr;
                const uint32_t used = (max_entries + ps.fifo_pi - ci_entries) & (max_entries - 1u);
                if ((max_entries - used) > (1u + kG2DbFifoExtraGuard)) break;
                // Push any earlier doorbell in this batch out of the WC fill buffer BEFORE
                // spinning so the NIC observes it and can advance `ci_entries` (verified).
                flush_wc_doorbells();
                if (immediate_expire) {
                    if (err_msg) *err_msg = "Timed out waiting for NIC user DB FIFO credit";
                    return false;
                }
                if (!has_deadline) {
                    deadline = std::chrono::steady_clock::now() +
                               std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double, std::milli>(clamped_ms));
                    has_deadline = true;
                } else if ((++spins & 0x3Fu) == 0u &&
                           std::chrono::steady_clock::now() >= deadline) {
                    if (err_msg) *err_msg = "Timed out waiting for NIC user DB FIFO credit";
                    return false;
                }
                cpu_pause();
            }
        }

        G2NicUserDb db{};
        db.wqe_pi = st.pi & 0x3FFFFFu;
        db.qpn    = st.qp_num & 0xFFFFFFu;
        db.port   = static_cast<uint8_t>(st.hw_nic);

        uint8_t* db_ptr = static_cast<uint8_t*>(ps.fifo_regs_cpu) + ps.fifo_regs_offset;
        if ((reinterpret_cast<uintptr_t>(db_ptr) & 7u) == 0u) {
            // Single atomic 64-bit volatile store prevents WC splitting/reordering (verified).
            static_assert(std::endian::native == std::endian::little,
                          "DirectRoceNic 64-bit doorbell pack assumes little-endian");
            uint64_t db64 = 0ULL;
            std::memcpy(&db64, &db, sizeof(db64));
            *reinterpret_cast<volatile uint64_t*>(db_ptr) = db64;
        } else {
            uint32_t dwords[2]{};
            std::memcpy(dwords, &db, sizeof(db));
            auto* mmio = reinterpret_cast<volatile uint32_t*>(db_ptr);
            mmio[0] = dwords[0];
            mmio[1] = dwords[1];
        }
        wrote_any_mmio = true;
        ps.fifo_pi = (ps.fifo_pi + 1u) & (max_entries - 1u);
        if (synthetic_open_) {
            if (ps.fifo_ci_cpu) {
                *reinterpret_cast<volatile uint32_t*>(ps.fifo_ci_cpu) = ps.fifo_pi;
            }
            if (on_synthetic_db_ && st.swq_cpu && st.wq_depth > 0u) {
                const uint32_t last_slot = (st.pi + st.wq_depth - 1u) & (st.wq_depth - 1u);
                const G2NicSqWqe wqe_copy = reinterpret_cast<const G2NicSqWqe*>(st.swq_cpu)[last_slot];
                on_synthetic_db_(module_id_, st.hw_nic, st, wqe_copy);
            }
        }
    }
    flush_wc_doorbells();
    return true;
}

bool DirectRoceCard::poll_cq_spin(uint32_t hw_nic,
                                  uint32_t expected_cqes,
                                  double timeout_ms,
                                  uint32_t* out_req_cqes,
                                  uint32_t* out_res_cqes,
                                  std::string* err_msg) {
    if (out_req_cqes) *out_req_cqes = 0u;
    if (out_res_cqes) *out_res_cqes = 0u;
    if (expected_cqes == 0u) return true;
    if (!is_open() || hw_nic >= kG2MaxNics || !ports_[hw_nic].ready) {
        if (err_msg) *err_msg = "Port CQ not initialized";
        return false;
    }
    DirectRocePortState& ps = ports_[hw_nic];
    if (!ps.cq_mem_cpu || !ps.cq_pi_cpu || !ps.cq_regs_cpu || ps.cq_size == 0u) {
        if (err_msg) *err_msg = "Port CQ memory pointers unavailable";
        return false;
    }

    const auto* pi_ptr = reinterpret_cast<const volatile uint32_t*>(ps.cq_pi_cpu);
    auto* cqe_ring = reinterpret_cast<G2NicCqeRaw*>(ps.cq_mem_cpu);
    auto* ci_reg = reinterpret_cast<volatile uint64_t*>(
        static_cast<uint8_t*>(ps.cq_regs_cpu) + ps.cq_regs_offset);

    // `hbldv_query_cq` reports `cq_size` in bytes (each Gaudi 2 CQE is 16 B).
    const uint32_t cq_entries = (ps.cq_size >= sizeof(G2NicCqeRaw))
                                    ? (ps.cq_size / static_cast<uint32_t>(sizeof(G2NicCqeRaw)))
                                    : 1u;
    if (cq_entries == 0u || (cq_entries & (cq_entries - 1u)) != 0u) {
        if (err_msg) *err_msg = "CQ entry count is not a power of 2";
        return false;
    }
    const uint32_t ring_mask = cq_entries - 1u;
    const uint32_t flush_thresh = std::max(1u, cq_entries >> 1u);
    uint32_t flushed_ci = ps.cq_ci;
    auto flush_ci = [&]() noexcept {
        if (ps.cq_ci != flushed_ci) {
            // Release fence orders host `clear_valid()` stores before absolute CI MMIO write
            // (`(uint64_t(hw_ci) << 32) | cq_num`, MIT hlthunk_tests_gaudi2.c:2112).
            std::atomic_thread_fence(std::memory_order_release);
            *ci_reg = (static_cast<uint64_t>(ps.cq_ci) << 32) | static_cast<uint64_t>(ps.cq_num);
            flushed_ci = ps.cq_ci;
        }
    };

    uint32_t got = 0u;
    uint32_t req_cnt = 0u;
    uint32_t res_cnt = 0u;
    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    const bool immediate_expire = !(timeout_ms > 0.0);
    const double clamped_ms = std::isfinite(timeout_ms) ? std::min(timeout_ms, 1.0e9) : 1.0e9;
    uint32_t spins = 0u;

    auto timed_out = [&]() noexcept -> bool {
        if (immediate_expire) return true;
        if (!has_deadline) {
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double, std::milli>(clamped_ms));
            has_deadline = true;
            return false;
        }
        return ((++spins & 0x3Fu) == 0u) && (std::chrono::steady_clock::now() >= deadline);
    };

    while (got < expected_cqes) {
        const uint32_t hw_pi = *pi_ptr;
        if (hw_pi == ps.cq_ci) {
            if (timed_out()) {
                flush_ci();
                if (out_req_cqes) *out_req_cqes = req_cnt;
                if (out_res_cqes) *out_res_cqes = res_cnt;
                if (err_msg) {
                    *err_msg = "CQ poll timeout on nic=" + std::to_string(hw_nic) +
                               " got=" + std::to_string(got) + "/" + std::to_string(expected_cqes) +
                               " hw_pi=" + std::to_string(hw_pi) + " ci=" + std::to_string(ps.cq_ci);
                }
                return false;
            }
            cpu_pause();
            continue;
        }
        G2NicCqeRaw* cqe = &cqe_ring[ps.cq_ci & ring_mask];
        if (!cqe->is_valid()) {
            if (timed_out()) {
                flush_ci();
                if (out_req_cqes) *out_req_cqes = req_cnt;
                if (out_res_cqes) *out_res_cqes = res_cnt;
                if (err_msg) {
                    *err_msg = "CQ valid-bit timeout on nic=" + std::to_string(hw_nic) +
                               " got=" + std::to_string(got) + "/" + std::to_string(expected_cqes) +
                               " hw_pi=" + std::to_string(hw_pi) + " ci=" + std::to_string(ps.cq_ci);
                }
                return false;
            }
            cpu_pause();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (cqe->is_req()) ++req_cnt;
        else ++res_cnt;
        cqe->clear_valid();
        ++ps.cq_ci;
        ++got;
        if (static_cast<uint32_t>(ps.cq_ci - flushed_ci) >= flush_thresh) {
            flush_ci();
        }
    }

    flush_ci();
    if (out_req_cqes) *out_req_cqes = req_cnt;
    if (out_res_cqes) *out_res_cqes = res_cnt;
    return true;
}

bool DirectRoceCard::poll_cq_batch_spin(const uint32_t* hw_nics,
                                        const uint32_t* expected_cqes,
                                        size_t count,
                                        double timeout_ms,
                                        std::string* err_msg) {
    if (count == 0u) return true;
    if (count == 1u) {
        if (!hw_nics || !expected_cqes) {
            if (err_msg) *err_msg = "Null poll_cq_batch_spin arguments";
            return false;
        }
        return poll_cq_spin(hw_nics[0], expected_cqes[0], timeout_ms, nullptr, nullptr, err_msg);
    }
    if (!hw_nics || !expected_cqes || count > kG2MaxNics || !is_open()) {
        if (err_msg) *err_msg = "Invalid poll_cq_batch_spin arguments or card not open";
        return false;
    }

    struct PortPollCtx {
        DirectRocePortState*     ps           = nullptr;
        const volatile uint32_t* pi_ptr       = nullptr;
        G2NicCqeRaw*             cqe_ring     = nullptr;
        volatile uint64_t*       ci_reg       = nullptr;
        uint32_t                 hw_nic       = 0u;
        uint32_t                 ring_mask    = 0u;
        uint32_t                 flush_thresh = 1u;
        uint32_t                 flushed_ci   = 0u;
        uint32_t                 expected     = 0u;
        uint32_t                 got          = 0u;
        bool                     done         = false;
    };
    PortPollCtx ctx[kG2MaxNics]{};
    uint32_t seen_mask = 0u;
    size_t remaining = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint32_t exp = expected_cqes[i];
        const uint32_t nic = hw_nics[i];
        if (exp == 0u) {
            ctx[i].done = true;
            continue;
        }
        if (nic >= kG2MaxNics || !ports_[nic].ready) {
            if (err_msg) *err_msg = "Port CQ not initialized";
            return false;
        }
        if ((seen_mask & (1u << nic)) != 0u) {
            if (err_msg) *err_msg = "Duplicate hw_nic in poll_cq_batch_spin";
            return false;
        }
        seen_mask |= (1u << nic);
        DirectRocePortState& ps = ports_[nic];
        if (!ps.cq_mem_cpu || !ps.cq_pi_cpu || !ps.cq_regs_cpu || ps.cq_size == 0u) {
            if (err_msg) *err_msg = "Port CQ memory pointers unavailable";
            return false;
        }
        const uint32_t cq_entries = (ps.cq_size >= sizeof(G2NicCqeRaw))
                                        ? (ps.cq_size / static_cast<uint32_t>(sizeof(G2NicCqeRaw)))
                                        : 1u;
        if (cq_entries == 0u || (cq_entries & (cq_entries - 1u)) != 0u) {
            if (err_msg) *err_msg = "CQ entry count is not a power of 2";
            return false;
        }
        ctx[i].ps           = &ps;
        ctx[i].pi_ptr       = reinterpret_cast<const volatile uint32_t*>(ps.cq_pi_cpu);
        ctx[i].cqe_ring     = reinterpret_cast<G2NicCqeRaw*>(ps.cq_mem_cpu);
        ctx[i].ci_reg       = reinterpret_cast<volatile uint64_t*>(
            static_cast<uint8_t*>(ps.cq_regs_cpu) + ps.cq_regs_offset);
        ctx[i].hw_nic       = nic;
        ctx[i].ring_mask    = cq_entries - 1u;
        ctx[i].flush_thresh = std::max(1u, cq_entries >> 1u);
        ctx[i].flushed_ci   = ps.cq_ci;
        ctx[i].expected     = exp;
        ctx[i].got          = 0u;
        ctx[i].done         = false;
        ++remaining;
    }

    auto flush_one = [](PortPollCtx& c) noexcept {
        if (c.ps && c.ps->cq_ci != c.flushed_ci) {
            std::atomic_thread_fence(std::memory_order_release);
            *c.ci_reg = (static_cast<uint64_t>(c.ps->cq_ci) << 32) |
                        static_cast<uint64_t>(c.ps->cq_num);
            c.flushed_ci = c.ps->cq_ci;
        }
    };
    auto flush_all = [&]() noexcept {
        for (size_t i = 0u; i < count; ++i) flush_one(ctx[i]);
    };

    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    const bool immediate_expire = !(timeout_ms > 0.0);
    const double clamped_ms = std::isfinite(timeout_ms) ? std::min(timeout_ms, 1.0e9) : 1.0e9;
    uint32_t spins = 0u;

    while (remaining > 0u) {
        bool progress = false;
        for (size_t i = 0u; i < count; ++i) {
            PortPollCtx& c = ctx[i];
            if (c.done) continue;
            while (c.got < c.expected && *c.pi_ptr != c.ps->cq_ci) {
                G2NicCqeRaw* cqe = &c.cqe_ring[c.ps->cq_ci & c.ring_mask];
                if (!cqe->is_valid()) break;
                std::atomic_thread_fence(std::memory_order_acquire);
                cqe->clear_valid();
                ++c.ps->cq_ci;
                ++c.got;
                progress = true;
                if (static_cast<uint32_t>(c.ps->cq_ci - c.flushed_ci) >= c.flush_thresh) {
                    flush_one(c);
                }
            }
            if (c.got == c.expected) {
                flush_one(c);
                c.done = true;
                --remaining;
            }
        }
        if (progress || remaining == 0u) continue;
        bool expired = false;
        if (immediate_expire) {
            expired = true;
        } else if (!has_deadline) {
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double, std::milli>(clamped_ms));
            has_deadline = true;
        } else if ((++spins & 0x3Fu) == 0u && std::chrono::steady_clock::now() >= deadline) {
            expired = true;
        }
        if (expired) {
            flush_all();
            if (err_msg) {
                for (size_t i = 0u; i < count; ++i) {
                    if (!ctx[i].done) {
                        *err_msg = "CQ batch poll timeout on nic=" + std::to_string(ctx[i].hw_nic) +
                                   " got=" + std::to_string(ctx[i].got) + "/" +
                                   std::to_string(ctx[i].expected) +
                                   " hw_pi=" + std::to_string(*ctx[i].pi_ptr) +
                                   " ci=" + std::to_string(ctx[i].ps->cq_ci);
                        break;
                    }
                }
            }
            return false;
        }
        cpu_pause();
    }
    return true;
}

bool DirectRoceCard::poll_cq_spin_checked(uint32_t hw_nic,
                                          const G2NicCqeCheckSpec& spec,
                                          double timeout_ms,
                                          uint32_t* out_req_cqes,
                                          uint32_t* out_res_cqes,
                                          std::string* err_msg) {
    if (out_req_cqes) *out_req_cqes = 0u;
    if (out_res_cqes) *out_res_cqes = 0u;
    const uint64_t expected_total64 =
        static_cast<uint64_t>(spec.expected_req_cqes) + static_cast<uint64_t>(spec.expected_res_cqes);
    if (expected_total64 == 0ULL) return true;
    if (expected_total64 > std::numeric_limits<uint32_t>::max()) {
        if (err_msg) *err_msg = "Expected CQE count overflow";
        return false;
    }
    const uint32_t expected_total = static_cast<uint32_t>(expected_total64);
    if (!is_open() || hw_nic >= kG2MaxNics || !ports_[hw_nic].ready) {
        if (err_msg) *err_msg = "Port CQ not initialized";
        return false;
    }
    DirectRocePortState& ps = ports_[hw_nic];
    if (!ps.cq_mem_cpu || !ps.cq_pi_cpu || !ps.cq_regs_cpu || ps.cq_size == 0u) {
        if (err_msg) *err_msg = "Port CQ memory pointers unavailable";
        return false;
    }

    const auto* pi_ptr = reinterpret_cast<const volatile uint32_t*>(ps.cq_pi_cpu);
    auto* cqe_ring = reinterpret_cast<G2NicCqeRaw*>(ps.cq_mem_cpu);
    auto* ci_reg = reinterpret_cast<volatile uint64_t*>(
        static_cast<uint8_t*>(ps.cq_regs_cpu) + ps.cq_regs_offset);

    const uint32_t cq_entries = (ps.cq_size >= sizeof(G2NicCqeRaw))
                                    ? (ps.cq_size / static_cast<uint32_t>(sizeof(G2NicCqeRaw)))
                                    : 1u;
    if (cq_entries == 0u || (cq_entries & (cq_entries - 1u)) != 0u) {
        if (err_msg) *err_msg = "CQ entry count is not a power of 2";
        return false;
    }
    const uint32_t ring_mask = cq_entries - 1u;
    const uint32_t flush_thresh = std::max(1u, cq_entries >> 1u);
    uint32_t flushed_ci = ps.cq_ci;
    auto flush_ci = [&]() noexcept {
        if (ps.cq_ci != flushed_ci) {
            std::atomic_thread_fence(std::memory_order_release);
            *ci_reg = (static_cast<uint64_t>(ps.cq_ci) << 32) | static_cast<uint64_t>(ps.cq_num);
            flushed_ci = ps.cq_ci;
        }
    };

    uint32_t got = 0u;
    uint32_t req_cnt = 0u;
    uint32_t res_cnt = 0u;
    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    const bool immediate_expire = !(timeout_ms > 0.0);
    const double clamped_ms = std::isfinite(timeout_ms) ? std::min(timeout_ms, 1.0e9) : 1.0e9;
    uint32_t spins = 0u;

    auto timed_out = [&]() noexcept -> bool {
        if (immediate_expire) return true;
        if (!has_deadline) {
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double, std::milli>(clamped_ms));
            has_deadline = true;
            return false;
        }
        return ((++spins & 0x3Fu) == 0u) && (std::chrono::steady_clock::now() >= deadline);
    };

    while (got < expected_total) {
        const uint32_t hw_pi = *pi_ptr;
        if (hw_pi == ps.cq_ci) {
            if (timed_out()) {
                flush_ci();
                if (out_req_cqes) *out_req_cqes = req_cnt;
                if (out_res_cqes) *out_res_cqes = res_cnt;
                if (err_msg) {
                    *err_msg = "Checked CQ poll timeout on nic=" + std::to_string(hw_nic) +
                               " got=" + std::to_string(got) + "/" + std::to_string(expected_total) +
                               " (req=" + std::to_string(req_cnt) + "/" + std::to_string(spec.expected_req_cqes) +
                               " res=" + std::to_string(res_cnt) + "/" + std::to_string(spec.expected_res_cqes) + ")";
                }
                return false;
            }
            cpu_pause();
            continue;
        }
        G2NicCqeRaw* cqe = &cqe_ring[ps.cq_ci & ring_mask];
        if (!cqe->is_valid()) {
            if (timed_out()) {
                flush_ci();
                if (out_req_cqes) *out_req_cqes = req_cnt;
                if (out_res_cqes) *out_res_cqes = res_cnt;
                if (err_msg) {
                    *err_msg = "Checked CQ valid-bit timeout on nic=" + std::to_string(hw_nic) +
                               " got=" + std::to_string(got) + "/" + std::to_string(expected_total);
                }
                return false;
            }
            cpu_pause();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const G2NicCqeRaw snap = *cqe;
        cqe->clear_valid();
        ++ps.cq_ci;
        ++got;
        if (static_cast<uint32_t>(ps.cq_ci - flushed_ci) >= flush_thresh) {
            flush_ci();
        }

        if (spec.check_qpn && snap.qpn() != spec.expected_qpn) {
            flush_ci();
            if (out_req_cqes) *out_req_cqes = req_cnt;
            if (out_res_cqes) *out_res_cqes = res_cnt;
            if (err_msg) {
                *err_msg = "CQE QPN mismatch on nic=" + std::to_string(hw_nic) +
                           " got=" + std::to_string(snap.qpn()) +
                           " expect=" + std::to_string(spec.expected_qpn);
            }
            return false;
        }

        // Per Intel MIT hlthunk_tests_gaudi2.c:2098-2104, Gaudi 2 fills data[1]=wqe_index on
        // requester CQEs (`is_req()==true`) and data[2]=tag on responder CQEs (`is_req()==false`).
        if (snap.is_req()) {
            ++req_cnt;
            if (req_cnt > spec.expected_req_cqes) {
                flush_ci();
                if (out_req_cqes) *out_req_cqes = req_cnt;
                if (out_res_cqes) *out_res_cqes = res_cnt;
                if (err_msg) {
                    *err_msg = "CQE req/res split mismatch on nic=" + std::to_string(hw_nic) +
                               ": unexpected requester CQE (req=" + std::to_string(req_cnt) +
                               " > expect_req=" + std::to_string(spec.expected_req_cqes) + ")";
                }
                return false;
            }
        } else {
            ++res_cnt;
            if (res_cnt > spec.expected_res_cqes) {
                flush_ci();
                if (out_req_cqes) *out_req_cqes = req_cnt;
                if (out_res_cqes) *out_res_cqes = res_cnt;
                if (err_msg) {
                    *err_msg = "CQE req/res split mismatch on nic=" + std::to_string(hw_nic) +
                               ": unexpected responder CQE (res=" + std::to_string(res_cnt) +
                               " > expect_res=" + std::to_string(spec.expected_res_cqes) + ")";
                }
                return false;
            }
            if (spec.check_res_tag) {
                const uint32_t got_masked = snap.tag() & spec.res_tag_mask;
                const uint32_t exp_masked = spec.expected_res_tag & spec.res_tag_mask;
                if (got_masked != exp_masked) {
                    flush_ci();
                    if (out_req_cqes) *out_req_cqes = req_cnt;
                    if (out_res_cqes) *out_res_cqes = res_cnt;
                    if (err_msg) {
                        std::ostringstream oss;
                        oss << "Responder CQE tag/phase mismatch on nic=" << hw_nic
                            << " got=0x" << std::hex << snap.tag()
                            << " (phase=0x" << ((snap.tag() >> 8) & 0xFFu) << ")"
                            << " expect=0x" << spec.expected_res_tag
                            << " (phase=0x" << ((spec.expected_res_tag >> 8) & 0xFFu) << ")"
                            << " mask=0x" << spec.res_tag_mask;
                        *err_msg = oss.str();
                    }
                    return false;
                }
            }
        }
    }

    flush_ci();
    if (out_req_cqes) *out_req_cqes = req_cnt;
    if (out_res_cqes) *out_res_cqes = res_cnt;
    if (req_cnt != spec.expected_req_cqes || res_cnt != spec.expected_res_cqes) {
        if (err_msg) {
            *err_msg = "CQE req/res count mismatch on nic=" + std::to_string(hw_nic) +
                       " got=(req=" + std::to_string(req_cnt) + ",res=" + std::to_string(res_cnt) +
                       ") expect=(req=" + std::to_string(spec.expected_req_cqes) +
                       ",res=" + std::to_string(spec.expected_res_cqes) + ")";
        }
        return false;
    }
    return true;
}

bool DirectRoceCard::poll_cq_batch_spin_checked(const uint32_t* hw_nics,
                                                const G2NicCqeCheckSpec* specs,
                                                size_t count,
                                                double timeout_ms,
                                                std::string* err_msg) {
    if (count == 0u) return true;
    if (count == 1u) {
        if (!hw_nics || !specs) {
            if (err_msg) *err_msg = "Null poll_cq_batch_spin_checked arguments";
            return false;
        }
        return poll_cq_spin_checked(hw_nics[0], specs[0], timeout_ms, nullptr, nullptr, err_msg);
    }
    if (!hw_nics || !specs || count > kG2MaxNics || !is_open()) {
        if (err_msg) *err_msg = "Invalid poll_cq_batch_spin_checked arguments or card not open";
        return false;
    }

    struct PortCheckedCtx {
        DirectRocePortState*     ps           = nullptr;
        const volatile uint32_t* pi_ptr       = nullptr;
        G2NicCqeRaw*             cqe_ring     = nullptr;
        volatile uint64_t*       ci_reg       = nullptr;
        G2NicCqeCheckSpec        spec{};
        uint32_t                 hw_nic       = 0u;
        uint32_t                 ring_mask    = 0u;
        uint32_t                 flush_thresh = 1u;
        uint32_t                 flushed_ci   = 0u;
        uint32_t                 exp_total    = 0u;
        uint32_t                 got          = 0u;
        uint32_t                 req_cnt      = 0u;
        uint32_t                 res_cnt      = 0u;
        bool                     done         = false;
    };
    PortCheckedCtx ctx[kG2MaxNics]{};
    uint32_t seen_mask = 0u;
    size_t remaining = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint64_t tot64 = static_cast<uint64_t>(specs[i].expected_req_cqes) +
                               static_cast<uint64_t>(specs[i].expected_res_cqes);
        if (tot64 == 0ULL) {
            ctx[i].done = true;
            continue;
        }
        if (tot64 > std::numeric_limits<uint32_t>::max()) {
            if (err_msg) *err_msg = "Expected CQE count overflow";
            return false;
        }
        const uint32_t nic = hw_nics[i];
        if (nic >= kG2MaxNics || !ports_[nic].ready) {
            if (err_msg) *err_msg = "Port CQ not initialized";
            return false;
        }
        if ((seen_mask & (1u << nic)) != 0u) {
            if (err_msg) *err_msg = "Duplicate hw_nic in poll_cq_batch_spin_checked";
            return false;
        }
        seen_mask |= (1u << nic);
        DirectRocePortState& ps = ports_[nic];
        if (!ps.cq_mem_cpu || !ps.cq_pi_cpu || !ps.cq_regs_cpu || ps.cq_size == 0u) {
            if (err_msg) *err_msg = "Port CQ memory pointers unavailable";
            return false;
        }
        const uint32_t cq_entries = (ps.cq_size >= sizeof(G2NicCqeRaw))
                                        ? (ps.cq_size / static_cast<uint32_t>(sizeof(G2NicCqeRaw)))
                                        : 1u;
        if (cq_entries == 0u || (cq_entries & (cq_entries - 1u)) != 0u) {
            if (err_msg) *err_msg = "CQ entry count is not a power of 2";
            return false;
        }
        ctx[i].ps           = &ps;
        ctx[i].pi_ptr       = reinterpret_cast<const volatile uint32_t*>(ps.cq_pi_cpu);
        ctx[i].cqe_ring     = reinterpret_cast<G2NicCqeRaw*>(ps.cq_mem_cpu);
        ctx[i].ci_reg       = reinterpret_cast<volatile uint64_t*>(
            static_cast<uint8_t*>(ps.cq_regs_cpu) + ps.cq_regs_offset);
        ctx[i].spec         = specs[i];
        ctx[i].hw_nic       = nic;
        ctx[i].ring_mask    = cq_entries - 1u;
        ctx[i].flush_thresh = std::max(1u, cq_entries >> 1u);
        ctx[i].flushed_ci   = ps.cq_ci;
        ctx[i].exp_total    = static_cast<uint32_t>(tot64);
        ctx[i].done         = false;
        ++remaining;
    }

    auto flush_one = [](PortCheckedCtx& c) noexcept {
        if (c.ps && c.ps->cq_ci != c.flushed_ci) {
            std::atomic_thread_fence(std::memory_order_release);
            *c.ci_reg = (static_cast<uint64_t>(c.ps->cq_ci) << 32) |
                        static_cast<uint64_t>(c.ps->cq_num);
            c.flushed_ci = c.ps->cq_ci;
        }
    };
    auto flush_all = [&]() noexcept {
        for (size_t i = 0u; i < count; ++i) flush_one(ctx[i]);
    };

    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    const bool immediate_expire = !(timeout_ms > 0.0);
    const double clamped_ms = std::isfinite(timeout_ms) ? std::min(timeout_ms, 1.0e9) : 1.0e9;
    uint32_t spins = 0u;

    while (remaining > 0u) {
        bool progress = false;
        for (size_t i = 0u; i < count; ++i) {
            PortCheckedCtx& c = ctx[i];
            if (c.done) continue;
            while (c.got < c.exp_total && *c.pi_ptr != c.ps->cq_ci) {
                G2NicCqeRaw* cqe = &c.cqe_ring[c.ps->cq_ci & c.ring_mask];
                if (!cqe->is_valid()) break;
                std::atomic_thread_fence(std::memory_order_acquire);
                const G2NicCqeRaw snap = *cqe;
                cqe->clear_valid();
                ++c.ps->cq_ci;
                ++c.got;
                progress = true;
                if (static_cast<uint32_t>(c.ps->cq_ci - c.flushed_ci) >= c.flush_thresh) {
                    flush_one(c);
                }
                if (c.spec.check_qpn && snap.qpn() != c.spec.expected_qpn) {
                    flush_all();
                    if (err_msg) {
                        *err_msg = "CQE QPN mismatch on nic=" + std::to_string(c.hw_nic) +
                                   " got=" + std::to_string(snap.qpn()) +
                                   " expect=" + std::to_string(c.spec.expected_qpn);
                    }
                    return false;
                }
                if (snap.is_req()) {
                    ++c.req_cnt;
                    if (c.req_cnt > c.spec.expected_req_cqes) {
                        flush_all();
                        if (err_msg) {
                            *err_msg = "CQE req/res split mismatch on nic=" + std::to_string(c.hw_nic) +
                                       ": unexpected requester CQE (req=" + std::to_string(c.req_cnt) +
                                       " > expect_req=" + std::to_string(c.spec.expected_req_cqes) + ")";
                        }
                        return false;
                    }
                } else {
                    ++c.res_cnt;
                    if (c.res_cnt > c.spec.expected_res_cqes) {
                        flush_all();
                        if (err_msg) {
                            *err_msg = "CQE req/res split mismatch on nic=" + std::to_string(c.hw_nic) +
                                       ": unexpected responder CQE (res=" + std::to_string(c.res_cnt) +
                                       " > expect_res=" + std::to_string(c.spec.expected_res_cqes) + ")";
                        }
                        return false;
                    }
                    if (c.spec.check_res_tag) {
                        const uint32_t gm = snap.tag() & c.spec.res_tag_mask;
                        const uint32_t em = c.spec.expected_res_tag & c.spec.res_tag_mask;
                        if (gm != em) {
                            flush_all();
                            if (err_msg) {
                                std::ostringstream oss;
                                oss << "Responder CQE tag/phase mismatch on nic=" << c.hw_nic
                                    << " got=0x" << std::hex << snap.tag()
                                    << " (phase=0x" << ((snap.tag() >> 8) & 0xFFu) << ")"
                                    << " expect=0x" << c.spec.expected_res_tag
                                    << " (phase=0x" << ((c.spec.expected_res_tag >> 8) & 0xFFu) << ")"
                                    << " mask=0x" << c.spec.res_tag_mask;
                                *err_msg = oss.str();
                            }
                            return false;
                        }
                    }
                }
            }
            if (c.got == c.exp_total) {
                flush_one(c);
                // Because `req_cnt <= expected_req`, `res_cnt <= expected_res`, and
                // `req_cnt + res_cnt == expected_req + expected_res`, both counts match exactly.
                c.done = true;
                --remaining;
            }
        }
        if (progress || remaining == 0u) continue;
        bool expired = false;
        if (immediate_expire) {
            expired = true;
        } else if (!has_deadline) {
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double, std::milli>(clamped_ms));
            has_deadline = true;
        } else if ((++spins & 0x3Fu) == 0u && std::chrono::steady_clock::now() >= deadline) {
            expired = true;
        }
        if (expired) {
            flush_all();
            if (err_msg) {
                for (size_t i = 0u; i < count; ++i) {
                    if (!ctx[i].done) {
                        const PortCheckedCtx& c = ctx[i];
                        *err_msg = "Checked CQ poll timeout on nic=" + std::to_string(c.hw_nic) +
                                   " got=" + std::to_string(c.got) + "/" + std::to_string(c.exp_total) +
                                   " (req=" + std::to_string(c.req_cnt) + "/" +
                                   std::to_string(c.spec.expected_req_cqes) +
                                   " res=" + std::to_string(c.res_cnt) + "/" +
                                   std::to_string(c.spec.expected_res_cqes) + ")";
                        break;
                    }
                }
            }
            return false;
        }
        cpu_pause();
    }
    return true;
}

uint32_t DirectRoceCard::drain_cq_nonblocking(uint32_t hw_nic) noexcept {
    if (!is_open() || hw_nic >= kG2MaxNics || !ports_[hw_nic].ready) return 0u;
    DirectRocePortState& ps = ports_[hw_nic];
    if (!ps.cq_mem_cpu || !ps.cq_pi_cpu || !ps.cq_regs_cpu || ps.cq_size < sizeof(G2NicCqeRaw)) {
        return 0u;
    }
    const uint32_t cq_entries = ps.cq_size / static_cast<uint32_t>(sizeof(G2NicCqeRaw));
    if (cq_entries == 0u || (cq_entries & (cq_entries - 1u)) != 0u) return 0u;
    const uint32_t ring_mask = cq_entries - 1u;
    const auto* pi_ptr = reinterpret_cast<const volatile uint32_t*>(ps.cq_pi_cpu);
    auto* cqe_ring = reinterpret_cast<G2NicCqeRaw*>(ps.cq_mem_cpu);
    auto* ci_reg = reinterpret_cast<volatile uint64_t*>(
        static_cast<uint8_t*>(ps.cq_regs_cpu) + ps.cq_regs_offset);

    const uint32_t flush_thresh = std::max(1u, cq_entries >> 1u);
    uint32_t flushed_ci = ps.cq_ci;
    uint32_t drained = 0u;
    while (*pi_ptr != ps.cq_ci && drained < cq_entries) {
        G2NicCqeRaw* cqe = &cqe_ring[ps.cq_ci & ring_mask];
        if (!cqe->is_valid()) break;
        std::atomic_thread_fence(std::memory_order_acquire);
        cqe->clear_valid();
        ++ps.cq_ci;
        ++drained;
        if (static_cast<uint32_t>(ps.cq_ci - flushed_ci) >= flush_thresh) {
            std::atomic_thread_fence(std::memory_order_release);
            *ci_reg = (static_cast<uint64_t>(ps.cq_ci) << 32) | static_cast<uint64_t>(ps.cq_num);
            flushed_ci = ps.cq_ci;
        }
    }
    if (ps.cq_ci != flushed_ci) {
        std::atomic_thread_fence(std::memory_order_release);
        *ci_reg = (static_cast<uint64_t>(ps.cq_ci) << 32) | static_cast<uint64_t>(ps.cq_num);
    }
    return drained;
}

bool DirectRoceCard::init_synthetic_port_qp_for_test(uint32_t module_id,
                                                     uint32_t hw_nic,
                                                     uint32_t wq_depth,
                                                     uint32_t cq_entries,
                                                     uint32_t qp_num,
                                                     uint32_t remote_qpn,
                                                     SyntheticDoorbellFn on_db,
                                                     int* out_qp_idx,
                                                     std::string* err_msg) {
    if (hw_nic >= kG2MaxNics || wq_depth == 0u || (wq_depth & (wq_depth - 1u)) != 0u ||
        cq_entries == 0u || (cq_entries & (cq_entries - 1u)) != 0u) {
        if (err_msg) *err_msg = "Invalid synthetic port/QP parameters";
        return false;
    }
    if (ibctx_ != nullptr) {
        if (err_msg) *err_msg = "Cannot attach synthetic port to live DirectRoceCard";
        return false;
    }
    if (!synthetic_open_) {
        module_id_ = module_id;
        ib_dev_name_ = "synthetic_hbl_" + std::to_string(module_id);
        nic2port_.fill(-1);
        port2nic_.fill(-1);
        synthetic_open_ = true;
    }
    if (on_db) on_synthetic_db_ = std::move(on_db);

    auto sp = std::make_unique<SyntheticPortStorage>();
    sp->swq.resize(wq_depth);
    sp->rwq.resize(wq_depth);
    sp->cq_mem.resize(cq_entries);
    std::memset(sp->swq.data(), 0, sp->swq.size() * sizeof(G2NicSqWqe));
    std::memset(sp->rwq.data(), 0, sp->rwq.size() * sizeof(G2NicRqWqe));
    std::memset(sp->cq_mem.data(), 0, sp->cq_mem.size() * sizeof(G2NicCqeRaw));

    DirectRocePortState& ps = ports_[hw_nic];
    ps = DirectRocePortState{};
    ps.ready            = true;
    ps.hw_nic           = hw_nic;
    ps.ib_port          = hw_nic + 1u;
    ps.max_qps          = 4u;
    ps.wq_depth         = wq_depth;
    ps.cq_mem_cpu       = sp->cq_mem.data();
    ps.cq_pi_cpu        = &sp->cq_pi;
    ps.cq_regs_cpu      = &sp->cq_ci_reg;
    ps.cq_regs_offset   = 0u;
    ps.cq_size          = cq_entries * static_cast<uint32_t>(sizeof(G2NicCqeRaw));
    ps.cq_num           = hw_nic;
    ps.cq_ci            = 0u;
    ps.fifo_ci_cpu      = &sp->fifo_ci;
    if (synth_ports_[hw_nic] && ports_[hw_nic].ready) {
        // Port already initialized: attach an additional isolated QP ring (e.g., dedicated kSob QP pair).
        SyntheticPortStorage& existing = *synth_ports_[hw_nic];
        auto eswq = std::make_unique<std::vector<G2NicSqWqe>>(wq_depth);
        auto erwq = std::make_unique<std::vector<G2NicRqWqe>>(wq_depth);
        DirectRoceQpState qs{};
        qs.swq_cpu    = eswq->data();
        qs.rwq_cpu    = erwq->data();
        qs.hw_nic     = hw_nic;
        qs.ib_port    = ports_[hw_nic].ib_port;
        qs.qp_num     = qp_num;
        qs.remote_qpn = remote_qpn;
        qs.wq_depth   = wq_depth;
        qs.connected  = true;
        existing.extra_swqs.push_back(std::move(eswq));
        existing.extra_rwqs.push_back(std::move(erwq));
        const int qidx = static_cast<int>(qps_.size());
        qps_.push_back(qs);
        if (out_qp_idx) *out_qp_idx = qidx;
        return true;
    }

    ps.fifo_regs_cpu    = sp->fifo_regs;
    ps.fifo_regs_offset = 0u;
    ps.fifo_num         = hw_nic;
    ps.fifo_size        = 512u; // 64 x 8B DB entries (matches live Gaudi 2)
    ps.fifo_pi          = 0u;

    DirectRoceQpState qs{};
    qs.swq_cpu    = sp->swq.data();
    qs.rwq_cpu    = sp->rwq.data();
    qs.hw_nic     = hw_nic;
    qs.ib_port    = ps.ib_port;
    qs.qp_num     = qp_num;
    qs.remote_qpn = remote_qpn;
    qs.wq_depth   = wq_depth;
    qs.connected  = true;

    synth_ports_[hw_nic] = std::move(sp);
    nic2port_[hw_nic] = static_cast<int32_t>(hw_nic + 1u);
    port2nic_[hw_nic + 1u] = static_cast<int32_t>(hw_nic);
    allowed_hw_nic_mask_ |= (1ULL << hw_nic);

    const int qidx = static_cast<int>(qps_.size());
    qps_.push_back(qs);
    if (out_qp_idx) *out_qp_idx = qidx;
    return true;
}

bool DirectRoceCard::push_synthetic_cqe_for_test(uint32_t hw_nic, const G2NicCqeRaw& cqe) noexcept {
    if (!synthetic_open_ || hw_nic >= kG2MaxNics || !synth_ports_[hw_nic]) return false;
    SyntheticPortStorage& sp = *synth_ports_[hw_nic];
    std::lock_guard<std::mutex> lk(sp.cq_mu);
    const uint32_t n = static_cast<uint32_t>(sp.cq_mem.size());
    if (n == 0u) return false;
    G2NicCqeRaw entry = cqe;
    entry.data[0] |= (1u << 31); // valid bit
    const uint32_t slot = sp.cq_pi & (n - 1u);
    sp.cq_mem[slot].data[1] = entry.data[1];
    sp.cq_mem[slot].data[2] = entry.data[2];
    sp.cq_mem[slot].data[3] = entry.data[3];
    std::atomic_thread_fence(std::memory_order_release);
    reinterpret_cast<volatile uint32_t*>(&sp.cq_mem[slot].data[0])[0] = entry.data[0];
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint32_t*>(&sp.cq_pi) = sp.cq_pi + 1u;
    return true;
}

const DirectRocePortState* DirectRoceCard::port_state(uint32_t hw_nic) const noexcept {
    if (hw_nic >= kG2MaxNics || !ports_[hw_nic].ready) return nullptr;
    return &ports_[hw_nic];
}

const DirectRoceQpState* DirectRoceCard::qp_state(int qp_idx) const noexcept {
    if (qp_idx < 0 || static_cast<size_t>(qp_idx) >= qps_.size()) return nullptr;
    return &qps_[static_cast<size_t>(qp_idx)];
}

bool DirectRoceCard::query_scal_db_fifo_count(ge::DirectScalCard& card,
                                              uint32_t& out_count,
                                              std::string* err_msg) {
    out_count = 0u;
    if (!card.is_open() || !card.scal_handle()) {
        if (err_msg) *err_msg = "DirectScalCard not open";
        return false;
    }
    ScalNicApiTable st{};
    if (!load_scal_nic_api(st, err_msg)) return false;
    if (!st.scal_get_nics_db_fifos_params) {
        unload_scal_nic_api(st);
        if (err_msg) *err_msg = "scal_get_nics_db_fifos_params not resolved";
        return false;
    }
    using FnScalGetFifoParams = int (*)(void*, void*, unsigned*);
    auto fn = reinterpret_cast<FnScalGetFifoParams>(st.scal_get_nics_db_fifos_params);
    unsigned cnt = 0u;
    const int rc = fn(card.scal_handle(), nullptr, &cnt);
    unload_scal_nic_api(st);
    if (rc != 0) {
        if (err_msg) *err_msg = "scal_get_nics_db_fifos_params(query) rc=" + std::to_string(rc);
        return false;
    }
    out_count = cnt;
    return true;
}

// ============================================================================
// NetworkEdmaRunner (`network_edma_0` Single-Card HBM Copy & BF16 Reduction)
// ============================================================================

NetworkEdmaRunner::~NetworkEdmaRunner() {
    close();
}

bool NetworkEdmaRunner::init(ge::DirectScalCard& card,
                             NetworkEdmaProbeResult* out_probe,
                             std::string* err_msg) {
    close();
    NetworkEdmaProbeResult pr{};
    if (!card.is_open() || !card.scal_handle()) {
        if (err_msg) *err_msg = "DirectScalCard not open";
        if (out_probe) *out_probe = pr;
        return false;
    }
    if (!load_scal_nic_api(api_, err_msg)) {
        if (out_probe) *out_probe = pr;
        return false;
    }
    scal_ = card.scal_handle();

    auto fn_cluster = reinterpret_cast<FnScalGetByName>(api_.scal_get_cluster_handle_by_name);
    auto fn_cinfo   = reinterpret_cast<FnScalClusterInfo>(api_.scal_cluster_get_info);
    auto probe_cluster = [&](const char* name, bool& found, uint32_t& neng, uint32_t& ncmp) {
        if (!fn_cluster || !fn_cinfo) return;
        void* ch = nullptr;
        if (fn_cluster(scal_, name, &ch) == 0 && ch) {
            ScalClusterInfoAbi ci{};
            if (fn_cinfo(ch, &ci) == 0) {
                found = true;
                neng  = ci.numEngines;
                ncmp  = ci.numCompletions;
            }
        }
    };
    uint32_t dummy_cmp = 0u;
    probe_cluster("network_edma_0", pr.cluster_edma0_found, pr.cluster_edma0_engines, pr.cluster_edma0_completions);
    probe_cluster("network_edma_1", pr.cluster_edma1_found, pr.cluster_edma1_engines, dummy_cmp);
    probe_cluster("network_scaleup_init", pr.cluster_scaleup_send_found, pr.cluster_scaleup_send_engines, dummy_cmp);
    if (!pr.cluster_scaleup_send_found) {
        probe_cluster("nic_scaleup", pr.cluster_scaleup_send_found, pr.cluster_scaleup_send_engines, dummy_cmp);
    }
    probe_cluster("network_scaleup_recv", pr.cluster_scaleup_recv_found, pr.cluster_scaleup_recv_engines, dummy_cmp);
    if (!pr.cluster_scaleup_recv_found) {
        probe_cluster("nic_scaleup_recv", pr.cluster_scaleup_recv_found, pr.cluster_scaleup_recv_engines, dummy_cmp);
    }

    if (api_.scal_get_so_monitor_handle_by_name && api_.scal_monitor_pool_get_info) {
        auto fn_gm = reinterpret_cast<FnScalGetByName>(api_.scal_get_so_monitor_handle_by_name);
        auto fn_mi = reinterpret_cast<FnScalMonInfo>(api_.scal_monitor_pool_get_info);
        const char* mon_names[] = {
            "network_gp_monitors_0", "compute_back2back_monitors", "compute_gp_monitors"
        };
        for (const char* mn : mon_names) {
            void* mh = nullptr;
            if (fn_gm(scal_, mn, &mh) == 0 && mh) {
                ScalMonitorPoolInfoAbi mi{};
                if (fn_mi(mh, &mi) == 0) {
                    pr.monitor_pool_found = true;
                    pr.monitor_pool_base  = mi.baseIdx;
                    pr.monitor_pool_size  = mi.size;
                    break;
                }
            }
        }
    }

    if (api_.scal_get_nics_db_fifos_params) {
        using FnScalGetFifoParams = int (*)(void*, void*, unsigned*);
        unsigned cnt = 0u;
        if (reinterpret_cast<FnScalGetFifoParams>(api_.scal_get_nics_db_fifos_params)(
                scal_, nullptr, &cnt) == 0) {
            pr.scal_db_fifo_count = cnt;
        }
    }

    auto fn_pool   = reinterpret_cast<FnScalGetByName>(api_.scal_get_pool_handle_by_name);
    auto fn_strm   = reinterpret_cast<FnScalGetByName>(api_.scal_get_stream_handle_by_name);
    auto fn_cg     = reinterpret_cast<FnScalGetByName>(api_.scal_get_completion_group_handle_by_name);
    auto fn_alloc  = reinterpret_cast<FnScalAllocBuf>(api_.scal_allocate_buffer);
    auto fn_binfo  = reinterpret_cast<FnScalBufInfo>(api_.scal_buffer_get_info);
    auto fn_setccb = reinterpret_cast<FnScalSetCcb>(api_.scal_stream_set_commands_buffer);
    auto fn_sinfo  = reinterpret_cast<FnScalStreamInfo>(api_.scal_stream_get_info);
    auto fn_cginfo = reinterpret_cast<FnScalCgInfoV3>(api_.scal_completion_group_get_infoV3);

    if (!fn_pool || !fn_strm || !fn_cg || !fn_alloc || !fn_binfo || !fn_setccb || !fn_sinfo || !fn_cginfo) {
        pr.detail = "Missing required libscal stream/CG symbols";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }

    if (fn_pool(scal_, "host_shared", &host_pool_) != 0 || !host_pool_) {
        pr.detail = "host_shared pool lookup failed";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }

    const char* stream_candidates[] = {
        "network_garbage_collector_and_reduction0",
        "network_garbage_collector_and_reduction2",
        "network_garbage_collector_and_reduction_0",
        "network_edma_0",
    };
    for (const char* sn : stream_candidates) {
        void* sh = nullptr;
        if (fn_strm(scal_, sn, &sh) == 0 && sh) {
            stream_ = sh;
            pr.opened_stream_name = sn;
            break;
        }
    }

    const char* cg_candidates[] = {
        "network_completion_queue_external_00",
        "network_completion_queue_external_0",
        "network_completion_queue_internal_00",
        "network_completion_queue_internal_0",
    };
    for (const char* cn : cg_candidates) {
        void* cgh = nullptr;
        if (fn_cg(scal_, cn, &cgh) == 0 && cgh) {
            cg_ = cgh;
            pr.opened_cg_name = cn;
            break;
        }
    }

    if (!stream_ || !cg_) {
        pr.detail = "Network EDMA stream/CG not found (stream=" + pr.opened_stream_name +
                    " cg=" + pr.opened_cg_name + ")";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }

    if (fn_alloc(host_pool_, ccb_size_, &ccb_buf_) != 0 || !ccb_buf_) {
        pr.detail = "scal_allocate_buffer for network_edma CCB failed";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }
    ScalBufferInfoAbi bi{};
    if (fn_binfo(ccb_buf_, &bi) != 0 || !bi.host_address) {
        pr.detail = "scal_buffer_get_info for network_edma CCB failed";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }
    ccb_host_ = static_cast<uint8_t*>(bi.host_address);
    std::memset(ccb_host_, 0, ccb_size_);

    if (fn_setccb(stream_, ccb_buf_) != 0) {
        pr.detail = "scal_stream_set_commands_buffer failed for " + pr.opened_stream_name;
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }

    ScalStreamInfoAbi si{};
    if (fn_sinfo(stream_, &si) != 0) {
        pr.detail = "scal_stream_get_info failed";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }
    sub_align_ = (si.submission_alignment != 0u) ? si.submission_alignment : 256u;
    cmd_align_ = (si.command_alignment != 0u) ? si.command_alignment : 256u;
    ccb_pi_    = si.current_pi;

    ScalCgInfoV3Abi cgi{};
    if (fn_cginfo(cg_, &cgi) != 0) {
        pr.detail = "scal_completion_group_get_infoV3 failed";
        if (err_msg) *err_msg = pr.detail;
        if (out_probe) *out_probe = pr;
        close();
        return false;
    }
    cg_index_    = cgi.index_in_scheduler;
    cg_sos_base_ = cgi.sos_base;
    cg_sos_num_  = cgi.sos_num;
    cg_sm_base_  = cgi.sm_base_addr;
    cg_target_   = cgi.current_value;
    edma_completions_ = (pr.cluster_edma0_completions > 0u) ? pr.cluster_edma0_completions : 1u;

    // Resolve the correct slave CG index matching this stream's scheduler handle!
    if (si.scheduler_handle && si.scheduler_handle != cgi.scheduler_handle) {
        for (unsigned k = 0u; k < std::min(cgi.num_slave_schedulers, 5u); ++k) {
            if (cgi.slave_schedulers[k] == si.scheduler_handle) {
                cg_index_ = cgi.index_in_slave_schedulers[k];
                break;
            }
        }
    }

    pr.stream_opened = true;
    std::ostringstream oss;
    oss << "stream=" << pr.opened_stream_name << " cg=" << pr.opened_cg_name
        << " cg_idx=" << cg_index_ << " sos_base=" << cg_sos_base_
        << " sos_num=" << cg_sos_num_ << " edma0_eng=" << pr.cluster_edma0_engines
        << " edma0_cmp=" << pr.cluster_edma0_completions
        << " sub_align=" << sub_align_ << " db_fifos=" << pr.scal_db_fifo_count;
    pr.detail = oss.str();
    if (out_probe) *out_probe = pr;
    return true;
}

void NetworkEdmaRunner::close() noexcept {
    if (ccb_buf_ && api_.scal_free_buffer) {
        (void)reinterpret_cast<FnScalFreeBuf>(api_.scal_free_buffer)(ccb_buf_);
    }
    ccb_buf_  = nullptr;
    ccb_host_ = nullptr;
    stream_   = nullptr;
    cg_       = nullptr;
    host_pool_ = nullptr;
    scal_     = nullptr;
    unload_scal_nic_api(api_);
}

bool NetworkEdmaRunner::copy_or_add_sync(uint64_t dst_hbm_va,
                                         uint64_t src_hbm_va,
                                         uint32_t bytes,
                                         bool bf16_add,
                                         double* out_elapsed_us,
                                         double timeout_ms,
                                         std::string* err_msg) {
    if (!ready() || bytes == 0u) {
        if (err_msg) *err_msg = "NetworkEdmaRunner not ready or zero bytes";
        return false;
    }

    const uint64_t next_target = cg_target_ + 1ULL;
    const uint32_t sob_slot = (cg_sos_num_ > 0u)
        ? (cg_sos_base_ + static_cast<uint32_t>(cg_target_ % cg_sos_num_))
        : cg_sos_base_;
    const uint32_t sob_lbw = static_cast<uint32_t>(
        (cg_sm_base_ + 4ULL * static_cast<uint64_t>(sob_slot)) & 0xFFFFFFFFULL);

    // Gaudi 2 network completion groups fire when SOB reaches COMP_SYNC_GROUP_CMAX_TARGET (0x4000).
    // Pre-add `(0x4000 - edma_completions_)` via 1 embedded LBW write inside AllocNicBarrier
    // (`num_lbw_write=1`, `required_sobs=1`, `cmd_size_dwords=3`), then the 3 `network_edma_0`
    // engines each signal `+1` upon DMA completion to trip the CG monitor!
    constexpr uint32_t kG2CgCmaxTarget = 0x4000u;
    const uint32_t pre_inc_val = (kG2CgCmaxTarget > edma_completions_)
        ? (kG2CgCmaxTarget - edma_completions_)
        : 0u;
    const uint32_t lbw_pair[2] = {sob_lbw, 0x80000000u | (pre_inc_val & 0x7FFFu)};

    std::vector<uint8_t> pkt;
    pkt.reserve(64u);

    G2SchedCmdAllocNicBarrier ab{};
    ab.opcode           = kG2GcRedOpAllocNicBarrier;
    ab.comp_group_index = cg_index_ & 0xFu;
    ab.fence_count      = 0u;
    ab.required_sobs    = 1u;
    ab.cmd_size_dwords  = 3u; // 1 DW header + 2 DW LBW write (addr, data)
    ab.num_lbw_write    = 1u;
    const auto* ab_p = reinterpret_cast<const uint8_t*>(&ab);
    pkt.insert(pkt.end(), ab_p, ab_p + sizeof(ab));
    const auto* lbw_p = reinterpret_cast<const uint8_t*>(lbw_pair);
    pkt.insert(pkt.end(), lbw_p, lbw_p + sizeof(lbw_pair));

    G2SchedCmdNicEdmaOpsHdr eh{};
    eh.opcode            = kG2GcRedOpNicEdmaOps;
    eh.engine_group_type = kG2ScalEdmaNetGcGroup0;
    eh.cmd_size          = static_cast<uint16_t>(sizeof(G2SchedCmdNicEdmaOpsHdr) +
                                                 sizeof(G2ArcCmdNicEdmaLinOpsV3));
    const auto* eh_p = reinterpret_cast<const uint8_t*>(&eh);
    pkt.insert(pkt.end(), eh_p, eh_p + sizeof(eh));

    G2ArcCmdNicEdmaLinOpsV3 lin{};
    lin.opcode          = kG2NicEdmaCmdLinOpsV3;
    lin.sob_address     = sob_lbw & 0x07FFFFFFu;
    lin.input_datasize  = 1u; // 16-bit (BF16)
    lin.output_datasize = 1u; // 16-bit (BF16)
    lin.dtype           = 3u; // BF16
    lin.context_id      = 0u;
    lin.transfer_size   = bytes;
    lin.dst_addr_lo     = static_cast<uint32_t>(dst_hbm_va & 0xFFFFFFFFULL);
    lin.dst_addr_hi     = static_cast<uint32_t>(dst_hbm_va >> 32);
    lin.src_addr_lo     = static_cast<uint32_t>(src_hbm_va & 0xFFFFFFFFULL);
    lin.src_addr_hi     = static_cast<uint32_t>((src_hbm_va >> 32) & 0xFFFFFFULL);
    lin.reduction_ind   = bf16_add ? 1u : 0u;
    lin.reduction_op    = 0u; // ADD
    const auto* lin_p = reinterpret_cast<const uint8_t*>(&lin);
    pkt.insert(pkt.end(), lin_p, lin_p + sizeof(lin));

    const size_t aligned = align_up_sz(pkt.size(), sub_align_);
    const size_t pad_bytes = aligned - pkt.size();
    if (pad_bytes >= 4u) {
        const uint32_t pad_dw = static_cast<uint32_t>((pad_bytes - 4u) / 4u);
        const uint32_t nop_hdr = (kG2GcRedOpNop & 0x1Fu) | (pad_dw << 5);
        const auto* np = reinterpret_cast<const uint8_t*>(&nop_hdr);
        pkt.insert(pkt.end(), np, np + 4u);
        pkt.resize(aligned, 0u);
    }

    // Write into cyclic CCB handling wrap-around cleanly.
    const uint32_t off = ccb_pi_ % ccb_size_;
    const uint32_t tail = ccb_size_ - off;
    if (pkt.size() <= tail) {
        std::memcpy(ccb_host_ + off, pkt.data(), pkt.size());
    } else {
        std::memcpy(ccb_host_ + off, pkt.data(), tail);
        std::memcpy(ccb_host_, pkt.data() + tail, pkt.size() - tail);
    }
    const uint32_t new_pi = ccb_pi_ + static_cast<uint32_t>(pkt.size());
    std::atomic_thread_fence(std::memory_order_release);

    auto fn_sub  = reinterpret_cast<FnScalStreamSub>(api_.scal_stream_submit);
    auto fn_wait = reinterpret_cast<FnScalCgWait>(api_.scal_completion_group_wait);

    const auto t0 = std::chrono::steady_clock::now();
    const int src = fn_sub(stream_, new_pi, sub_align_);
    if (src != 0) {
        if (err_msg) *err_msg = "scal_stream_submit(network_edma) failed rc=" + std::to_string(src);
        return false;
    }
    ccb_pi_ = new_pi;

    const uint64_t timeout_us = static_cast<uint64_t>(std::max(1.0, timeout_ms * 1000.0));
    const int wrc = fn_wait(cg_, next_target, timeout_us);
    const auto t1 = std::chrono::steady_clock::now();
    if (wrc != 0) {
        if (err_msg) {
            *err_msg = "scal_completion_group_wait(network_edma) failed rc=" +
                       std::to_string(wrc) + " target=" + std::to_string(next_target);
        }
        return false;
    }
    cg_target_ = next_target;
    if (out_elapsed_us) {
        *out_elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

// ============================================================================
// NUMA + MADV_HUGEPAGE (THP) Host Buffer
// ============================================================================

size_t query_smaps_anon_huge_kb(const void* addr, size_t len) noexcept {
#if !defined(__unix__)
    (void)addr; (void)len;
    return 0u;
#else
    if (!addr || len == 0u) return 0u;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t hi = lo + len;
    std::ifstream ifs("/proc/self/smaps");
    if (!ifs.is_open()) return 0u;

    std::string line;
    bool in_vma = false;
    size_t total_kb = 0u;
    while (std::getline(ifs, line)) {
        unsigned long long v_lo = 0, v_hi = 0;
        char perms[8] = {};
        if (!line.empty() && ((line[0] >= '0' && line[0] <= '9') || (line[0] >= 'a' && line[0] <= 'f')) &&
            std::sscanf(line.c_str(), "%llx-%llx %4s", &v_lo, &v_hi, perms) == 3) {
            in_vma = (static_cast<uintptr_t>(v_hi) > lo && static_cast<uintptr_t>(v_lo) < hi);
        } else if (in_vma && line.rfind("AnonHugePages:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str() + 14, "%llu", &kb) == 1) {
                total_kb += static_cast<size_t>(kb);
            }
        }
    }
    return total_kb;
#endif
}

bool alloc_thp_host_buffer(size_t bytes,
                           int numa_node,
                           bool enable_madv_hugepage,
                           ThpHostBuffer& out,
                           std::string* err_msg) {
    free_thp_host_buffer(out);
    if (bytes == 0u) {
        if (err_msg) *err_msg = "alloc_thp_host_buffer called with 0 bytes";
        return false;
    }
    out.requested_bytes = bytes;
    out.numa_node = numa_node;
    out.madv_hugepage_requested = enable_madv_hugepage;

#if defined(__unix__)
    constexpr size_t k2M = 2u * 1024u * 1024u;
    if (enable_madv_hugepage) {
        // Reserve extra 2 MiB so the returned pointer is strictly 2 MiB aligned for THP promotion!
        const size_t body = align_up_sz(bytes, k2M);
        const size_t reserve = body + k2M;
        void* raw = ::mmap(nullptr, reserve, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            if (err_msg) *err_msg = std::string("mmap failed: ") + std::strerror(errno);
            return false;
        }
        const uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_u = (raw_u + k2M - 1u) & ~(k2M - 1u);
        const size_t head = aligned_u - raw_u;
        const size_t tail = (raw_u + reserve) - (aligned_u + body);
        if (head > 0u) ::munmap(raw, head);
        if (tail > 0u) ::munmap(reinterpret_cast<void*>(aligned_u + body), tail);

        out.ptr = reinterpret_cast<void*>(aligned_u);
        out.mapped_bytes = body;
#if defined(MADV_HUGEPAGE)
        out.madv_hugepage_ok = (::madvise(out.ptr, out.mapped_bytes, MADV_HUGEPAGE) == 0);
#endif
    } else {
        const size_t mapped = align_up_sz(bytes, 4096u);
        void* raw = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            if (err_msg) *err_msg = std::string("mmap failed: ") + std::strerror(errno);
            return false;
        }
        out.ptr = raw;
        out.mapped_bytes = mapped;
#if defined(MADV_NOHUGEPAGE)
        (void)::madvise(out.ptr, out.mapped_bytes, MADV_NOHUGEPAGE);
#endif
    }

#if defined(__NR_mbind)
    try_mbind_node(out.ptr, out.mapped_bytes, numa_node);
#endif
    // Fault pages AFTER madvise(MADV_HUGEPAGE) + mbind so khugepaged/sync fault allocates 2 MiB THPs.
    std::memset(out.ptr, 0, out.mapped_bytes);
    out.mlock_ok = (::mlock(out.ptr, out.mapped_bytes) == 0);
    out.smaps_anon_huge_kb = query_smaps_anon_huge_kb(out.ptr, out.mapped_bytes);
    return true;
#else
    out.mapped_bytes = align_up_sz(bytes, 4096u);
    out.ptr = ::_aligned_malloc(out.mapped_bytes, 4096u);
    if (!out.ptr) {
        if (err_msg) *err_msg = "_aligned_malloc failed";
        return false;
    }
    std::memset(out.ptr, 0, out.mapped_bytes);
    return true;
#endif
}

void free_thp_host_buffer(ThpHostBuffer& buf) noexcept {
    if (buf.ptr) {
#if defined(__unix__)
        if (buf.mlock_ok) (void)::munlock(buf.ptr, buf.mapped_bytes);
        ::munmap(buf.ptr, buf.mapped_bytes);
#else
        ::_aligned_free(buf.ptr);
#endif
    }
    buf = ThpHostBuffer{};
}

// ============================================================================
// AtomicSpinBarrier & FastArShmArena
// ============================================================================

void AtomicSpinBarrier::arrive_and_wait() noexcept {
    if (total_ <= 1u) return;
    uint64_t cur = state_.load(std::memory_order_acquire);
    uint64_t my_gen = 0ULL;
    for (;;) {
        if ((cur & kAbortedBit) != 0ULL) return;
        my_gen = cur >> kGenShift;
        const uint32_t next_arrived = static_cast<uint32_t>(cur & kArrivedMask) + 1u;
        if (next_arrived == total_) {
            const uint64_t next_gen = (my_gen + 1ULL) & 0xFFFFFFFFULL;
            if (state_.compare_exchange_weak(cur, next_gen << kGenShift,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                return;
            }
        } else {
            const uint64_t desired = (my_gen << kGenShift) | static_cast<uint64_t>(next_arrived);
            if (state_.compare_exchange_weak(cur, desired,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                break;
            }
        }
    }
    for (;;) {
        cur = state_.load(std::memory_order_acquire);
        if ((cur >> kGenShift) != my_gen || (cur & kAbortedBit) != 0ULL) {
            return;
        }
        cpu_pause();
    }
}

bool AtomicSpinBarrier::arrive_and_wait_for(double timeout_ms) noexcept {
    if (total_ <= 1u) return true;
    uint64_t cur = state_.load(std::memory_order_acquire);
    uint64_t my_gen = 0ULL;
    for (;;) {
        if ((cur & kAbortedBit) != 0ULL) {
            // A peer already aborted this generation; stay unanimously false until reset().
            return false;
        }
        my_gen = cur >> kGenShift;
        const uint32_t next_arrived = static_cast<uint32_t>(cur & kArrivedMask) + 1u;
        if (next_arrived == total_) {
            // Last rank completes barrier in ONE atomic CAS: resets arrived=0, advances gen.
            const uint64_t next_gen = (my_gen + 1ULL) & 0xFFFFFFFFULL;
            if (state_.compare_exchange_weak(cur, next_gen << kGenShift,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                return true;
            }
        } else {
            const uint64_t desired = (my_gen << kGenShift) | static_cast<uint64_t>(next_arrived);
            if (state_.compare_exchange_weak(cur, desired,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                break;
            }
        }
    }

    auto try_abort_or_finish = [&](uint64_t& s) noexcept -> bool {
        for (;;) {
            if ((s >> kGenShift) != my_gen) {
                // Last rank already won the completion CAS -> ALL ranks unanimously return true.
                return true;
            }
            const uint32_t arr = static_cast<uint32_t>(s & kArrivedMask);
            const uint32_t dec = (arr > 0u) ? (arr - 1u) : 0u;
            const uint64_t desired = (my_gen << kGenShift) | kAbortedBit | static_cast<uint64_t>(dec);
            if (state_.compare_exchange_weak(s, desired,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                return false;
            }
        }
    };

    const bool immediate_expire = !(timeout_ms > 0.0);
    const double clamped_ms = std::isfinite(timeout_ms)
        ? std::min(timeout_ms, 1.0e9)
        : 1.0e9;
    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    uint32_t spins = 0u;
    for (;;) {
        cur = state_.load(std::memory_order_acquire);
        if ((cur >> kGenShift) != my_gen) {
            return true;
        }
        if ((cur & kAbortedBit) != 0ULL) {
            return try_abort_or_finish(cur);
        }
        if (immediate_expire) {
            return try_abort_or_finish(cur);
        }
        if ((++spins & 0xFFu) == 0u) {
            const auto now = std::chrono::steady_clock::now();
            if (!has_deadline) {
                deadline = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                     std::chrono::duration<double, std::milli>(clamped_ms));
                has_deadline = true;
            } else if (now >= deadline) {
                return try_abort_or_finish(cur);
            }
        }
        cpu_pause();
    }
}

FastArShmArena::~FastArShmArena() {
    destroy();
}

bool FastArShmArena::init(uint32_t world_size,
                          size_t slot_bytes_per_rank,
                          int numa_node,
                          bool enable_madv_hugepage,
                          std::string* err_msg) {
    destroy();
    if (world_size == 0u || world_size > ge::kMaxWorldSize || slot_bytes_per_rank == 0u) {
        if (err_msg) *err_msg = "Invalid FastArShmArena world_size or slot_bytes";
        return false;
    }
    world_size_   = world_size;
    slot_bytes_   = slot_bytes_per_rank;
    stride_bytes_ = align_up_sz(slot_bytes_per_rank, 4096u);
    // Allocate W input slots + 1 reduced output slot + W*W mailboxes share input slots cleanly.
    const size_t total = stride_bytes_ * static_cast<size_t>(world_size_ + 1u);
    if (!alloc_thp_host_buffer(total, numa_node, enable_madv_hugepage, buf_, err_msg)) {
        world_size_ = 0u;
        return false;
    }
    barrier_.reset(world_size_);
    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
        base_dev_va_[i] = 0ULL;
        for (uint32_t j = 0u; j < ge::kMaxWorldSize; ++j) {
            a2a_len_[i][j].store(0u, std::memory_order_relaxed);
        }
    }
    return true;
}

void FastArShmArena::destroy() noexcept {
    free_thp_host_buffer(buf_);
    world_size_ = 0u;
    slot_bytes_ = 0u;
    stride_bytes_ = 0u;
    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) base_dev_va_[i] = 0ULL;
}

bool FastArShmArena::map_card(uint32_t rank, ge::DirectScalCard& card, std::string* err_msg) {
    if (!ready() || rank >= world_size_) {
        if (err_msg) *err_msg = "FastArShmArena::map_card invalid state/rank";
        return false;
    }
    const uint64_t va = card.map_host(buf_.ptr, buf_.mapped_bytes, err_msg);
    if (va == 0ULL) return false;
    base_dev_va_[rank] = va;
    return true;
}

void FastArShmArena::unmap_card(uint32_t rank, ge::DirectScalCard& card) noexcept {
    if (rank < ge::kMaxWorldSize && base_dev_va_[rank] != 0ULL) {
        card.unmap_host(base_dev_va_[rank]);
        base_dev_va_[rank] = 0ULL;
    }
}

uint8_t* FastArShmArena::rank_in_ptr(uint32_t rank) noexcept {
    if (!buf_.ptr || rank >= world_size_) return nullptr;
    return static_cast<uint8_t*>(buf_.ptr) + static_cast<size_t>(rank) * stride_bytes_;
}

const uint8_t* FastArShmArena::rank_in_ptr(uint32_t rank) const noexcept {
    if (!buf_.ptr || rank >= world_size_) return nullptr;
    return static_cast<const uint8_t*>(buf_.ptr) + static_cast<size_t>(rank) * stride_bytes_;
}

uint8_t* FastArShmArena::out_ptr() noexcept {
    if (!buf_.ptr) return nullptr;
    return static_cast<uint8_t*>(buf_.ptr) + static_cast<size_t>(world_size_) * stride_bytes_;
}

const uint8_t* FastArShmArena::out_ptr() const noexcept {
    if (!buf_.ptr) return nullptr;
    return static_cast<const uint8_t*>(buf_.ptr) + static_cast<size_t>(world_size_) * stride_bytes_;
}

uint64_t FastArShmArena::rank_in_dev_va(uint32_t mapped_rank, uint32_t slot_rank) const noexcept {
    if (mapped_rank >= world_size_ || slot_rank >= world_size_ || base_dev_va_[mapped_rank] == 0ULL) {
        return 0ULL;
    }
    return base_dev_va_[mapped_rank] + static_cast<uint64_t>(slot_rank) * stride_bytes_;
}

uint64_t FastArShmArena::out_dev_va(uint32_t mapped_rank) const noexcept {
    if (mapped_rank >= world_size_ || base_dev_va_[mapped_rank] == 0ULL) return 0ULL;
    return base_dev_va_[mapped_rank] + static_cast<uint64_t>(world_size_) * stride_bytes_;
}

bool FastArShmArena::allreduce_host_bf16_rank(uint32_t rank, size_t numel) noexcept {
    if (!ready() || rank >= world_size_) return false;
    if (numel == 0u) return true;
    if (numel * sizeof(uint16_t) > slot_bytes_) return false;

    const size_t chunk = ((numel + world_size_ - 1u) / world_size_ + 31u) & ~size_t(31u);
    const size_t beg = std::min(numel, static_cast<size_t>(rank) * chunk);
    const size_t end = (rank + 1u == world_size_) ? numel : std::min(numel, beg + chunk);
    const size_t cnt = (end > beg) ? (end - beg) : 0u;

    if (cnt > 0u) {
        const uint16_t* sub[ge::kMaxWorldSize]{};
        for (uint32_t r = 0u; r < world_size_; ++r) {
            sub[r] = reinterpret_cast<const uint16_t*>(rank_in_ptr(r)) + beg;
        }
        auto* dst = reinterpret_cast<uint16_t*>(out_ptr()) + beg;
        ge::FastArShmReducer::sum_bf16_n(sub, world_size_, cnt, dst);
    }
    return true;
}

bool FastArShmArena::allreduce_device_bf16_rank(uint32_t rank,
                                                ge::DirectScalCard& card,
                                                uint64_t dev_act_va,
                                                size_t numel,
                                                std::string* err_msg) {
    if (!ready() || rank >= world_size_ || base_dev_va_[rank] == 0ULL) {
        if (err_msg) *err_msg = "FastArShmArena not mapped for rank " + std::to_string(rank);
        return false;
    }
    const size_t bytes = numel * sizeof(uint16_t);
    if (bytes == 0u) return true;
    if (bytes > slot_bytes_) {
        if (err_msg) *err_msg = "FastArShmArena payload exceeds slot_bytes";
        return false;
    }
    if (!card.memcpy_d2h(rank_in_dev_va(rank, rank), dev_act_va, bytes, nullptr, err_msg)) {
        return false;
    }
    barrier_.arrive_and_wait();
    allreduce_host_bf16_rank(rank, numel);
    barrier_.arrive_and_wait();
    return card.memcpy_h2d(dev_act_va, out_dev_va(rank), bytes, nullptr, err_msg);
}

bool FastArShmArena::alltoall_host_rank(uint32_t rank,
                                        const uint8_t* const* send_ptrs,
                                        const size_t* send_bytes,
                                        uint8_t* const* recv_ptrs,
                                        const size_t* recv_cap,
                                        size_t* recv_bytes_out,
                                        std::string* err_msg) {
    if (!ready() || rank >= world_size_ || !send_bytes || !recv_bytes_out) {
        if (err_msg) *err_msg = "FastArShmArena::alltoall_host_rank invalid arguments";
        return false;
    }
    // Partition each sender's `rank_in_ptr(rank)` linearly as packed segments for dst [0..W-1].
    size_t total_send = 0u;
    for (uint32_t dst = 0u; dst < world_size_; ++dst) {
        total_send += send_bytes[dst];
    }
    if (total_send > slot_bytes_) {
        if (err_msg) {
            *err_msg = "FastArShmArena All-to-All total_send=" + std::to_string(total_send) +
                       " exceeds slot_bytes=" + std::to_string(slot_bytes_);
        }
        return false;
    }

    uint8_t* my_slot = rank_in_ptr(rank);
    size_t cursor = 0u;
    for (uint32_t dst = 0u; dst < world_size_; ++dst) {
        const size_t nb = send_bytes[dst];
        if (nb > 0u) {
            if (!send_ptrs || !send_ptrs[dst]) {
                if (err_msg) *err_msg = "Null send_ptrs[dst] with non-zero byte count";
                return false;
            }
            std::memcpy(my_slot + cursor, send_ptrs[dst], nb);
            cursor += nb;
        }
        a2a_len_[rank][dst].store(nb, std::memory_order_release);
    }

    barrier_.arrive_and_wait();

    bool ok = true;
    for (uint32_t src = 0u; src < world_size_; ++src) {
        size_t off = 0u;
        for (uint32_t d = 0u; d < rank; ++d) {
            off += a2a_len_[src][d].load(std::memory_order_acquire);
        }
        const size_t nb = a2a_len_[src][rank].load(std::memory_order_acquire);
        recv_bytes_out[src] = nb;
        if (nb > 0u) {
            if (!recv_ptrs || !recv_ptrs[src] || !recv_cap || nb > recv_cap[src]) {
                if (err_msg && ok) {
                    *err_msg = "FastArShmArena All-to-All recv buffer overflow from src=" +
                               std::to_string(src) + " need=" + std::to_string(nb);
                }
                ok = false;
            } else {
                std::memcpy(recv_ptrs[src], rank_in_ptr(src) + off, nb);
            }
        }
    }

    barrier_.arrive_and_wait();
    return ok;
}

// ============================================================================
// P6-17 Deterministic Fixed-Order Direct RoCEv2 Staging & Reduction Helpers
// ============================================================================

namespace {

inline bool is_power_of_two_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline ge::BlockTpcTensor make_tpc_tensor_3d_strided_local(uint64_t dev_va,
                                                           ge::TpcTensorDataType dt,
                                                           uint32_t dim0_size,
                                                           uint32_t dim1_size,
                                                           uint32_t dim2_size,
                                                           uint32_t dim1_stride,
                                                           uint32_t dim2_stride,
                                                           bool bypass_l0_cache) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    const uint32_t last_dim = (dim2_size > 1u) ? 2u : ((dim1_size > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu)
                    | (0x1Fu << 8)
                    | (last_dim << 16)
                    | (bypass_l0_cache ? (1u << 25) : 0u);
    t.dim_0_size   = dim0_size;
    t.dim_0_stride = 1u;
    t.dim_1_size   = dim1_size;
    t.dim_1_stride = dim1_stride;
    t.dim_2_size   = dim2_size;
    t.dim_2_stride = dim2_stride;
    t.dim_3_size   = 1u;
    t.dim_3_stride = 0u;
    t.dim_4_size   = 1u;
    t.dim_4_stride = 0u;
    return t;
}

inline bool validate_rank_permutation(const uint32_t* perm, uint32_t world_size) noexcept {
    if (!perm || world_size == 0u || world_size > ge::kMaxWorldSize) return false;
    uint32_t seen_mask = 0u;
    for (uint32_t i = 0u; i < world_size; ++i) {
        const uint32_t r = perm[i];
        if (r >= world_size) return false;
        const uint32_t bit = 1u << r;
        if ((seen_mask & bit) != 0u) return false;
        seen_mask |= bit;
    }
    return seen_mask == ((1u << world_size) - 1u);
}

inline void append_striped_ops(std::vector<DeterministicRdmaWriteOp>& dst,
                               uint32_t phase,
                               uint32_t src_rank,
                               uint32_t dst_rank,
                               uint32_t src_slot_idx,
                               bool src_from_dst,
                               uint64_t src_base_off,
                               uint32_t dst_slot_idx,
                               bool dst_to_dst,
                               uint64_t dst_base_off,
                               uint32_t bytes,
                               uint32_t links_per_peer) {
    if (bytes == 0u) return;
    const RdmaStripedPlan plan = compute_rdma_striped_plan(bytes, links_per_peer);
    for (uint32_t l = 0u; l < plan.used_links; ++l) {
        DeterministicRdmaWriteOp op{};
        op.phase           = phase;
        op.src_rank        = src_rank;
        op.dst_rank        = dst_rank;
        op.link_idx        = l;
        op.src_slot_idx    = src_slot_idx;
        op.src_from_dst    = src_from_dst;
        op.src_byte_offset = src_base_off + plan.stripes[l].offset_bytes;
        op.dst_slot_idx    = dst_slot_idx;
        op.dst_to_dst      = dst_to_dst;
        op.dst_byte_offset = dst_base_off + plan.stripes[l].offset_bytes;
        op.bytes           = plan.stripes[l].length_bytes;
        op.reduction_cfg   = 0u; // Strictly plain RDMA WRITE (zero unordered HW atomic ADD)
        dst.push_back(op);
    }
}

inline size_t max_chunk_elems_for_algo(DeterministicArAlgorithm algo,
                                       uint32_t world_size,
                                       size_t rx_slot_bytes) noexcept {
    // Cap per-WQE byte count safely under uint32_t max (2 GiB).
    constexpr size_t kMaxSingleSlotBytes = 0x80000000ULL;
    const size_t safe_slot_bytes = std::min(rx_slot_bytes, kMaxSingleSlotBytes);
    const size_t slot_elems = safe_slot_bytes / sizeof(uint16_t);
    if (slot_elems == 0u || world_size == 0u) return 0u;
    if (algo == DeterministicArAlgorithm::FullMeshScatterGather) {
        // Align per-rank slot capacity down to kG2DetShardAlignElems when >= 128 elems
        // so compute_deterministic_ar_shards guarantees max_shard_elems <= slot_elems.
        const size_t per_rank = (slot_elems >= kG2DetShardAlignElems)
            ? (slot_elems & ~(kG2DetShardAlignElems - 1u))
            : slot_elems;
        if (per_rank > (std::numeric_limits<size_t>::max() / world_size)) {
            return std::numeric_limits<size_t>::max();
        }
        return per_rank * static_cast<size_t>(world_size);
    }
    return slot_elems;
}

} // namespace

RdmaStripedPlan compute_rdma_striped_plan(uint32_t bytes, uint32_t max_links) noexcept {
    RdmaStripedPlan plan{};
    if (bytes == 0u || max_links == 0u) return plan;
    const uint32_t L = std::min(max_links, kG2LinksPerPeer);
    const uint64_t raw_chunk = (static_cast<uint64_t>(bytes) + L - 1ULL) / L;
    const uint64_t aligned_chunk = (raw_chunk + kG2RdmaStripeAlignBytes - 1ULL) &
                                   ~static_cast<uint64_t>(kG2RdmaStripeAlignBytes - 1ULL);
    const uint32_t chunk = (aligned_chunk >= static_cast<uint64_t>(bytes))
        ? bytes
        : static_cast<uint32_t>(aligned_chunk);
    for (uint32_t l = 0u; l < L; ++l) {
        const uint64_t off = static_cast<uint64_t>(l) * chunk;
        if (off >= static_cast<uint64_t>(bytes)) break;
        const uint32_t off32 = static_cast<uint32_t>(off);
        plan.stripes[l].offset_bytes = off32;
        plan.stripes[l].length_bytes = std::min(chunk, bytes - off32);
        ++plan.used_links;
    }
    return plan;
}

size_t compute_deterministic_ar_shards(
    uint32_t world_size,
    size_t numel,
    std::array<DeterministicArShard, ge::kMaxWorldSize>& out_shards,
    size_t align_elems) noexcept {
    for (uint32_t r = 0u; r < ge::kMaxWorldSize; ++r) {
        out_shards[r] = DeterministicArShard{r, 0u, 0u};
    }
    if (world_size == 0u || world_size > ge::kMaxWorldSize || numel == 0u) return 0u;

    const size_t align = (align_elems == 0u) ? 1u : align_elems;
    const bool use_aligned = (numel / align) >= static_cast<size_t>(world_size);

    size_t cursor = 0u;
    size_t max_cnt = 0u;
    if (use_aligned) {
        const size_t total_blocks = numel / align;
        const size_t tail_elems   = numel % align;
        const size_t base_blocks  = total_blocks / world_size;
        const size_t rem_blocks   = total_blocks % world_size;
        for (uint32_t r = 0u; r < world_size; ++r) {
            size_t cnt = (base_blocks + ((r < rem_blocks) ? 1u : 0u)) * align;
            if (r + 1u == world_size) cnt += tail_elems;
            out_shards[r] = DeterministicArShard{r, cursor, cnt};
            cursor += cnt;
            max_cnt = std::max(max_cnt, cnt);
        }
    } else {
        const size_t base = numel / world_size;
        const size_t rem  = numel % world_size;
        for (uint32_t r = 0u; r < world_size; ++r) {
            const size_t cnt = base + ((r < rem) ? 1u : 0u);
            out_shards[r] = DeterministicArShard{r, cursor, cnt};
            cursor += cnt;
            max_cnt = std::max(max_cnt, cnt);
        }
    }
    return max_cnt;
}

bool select_auto_allreduce_rs_ag(size_t payload_bytes,
                                 uint32_t world_size,
                                 size_t rs_ag_min_bytes_override) noexcept {
    if (world_size < 3u || world_size > ge::kMaxWorldSize || payload_bytes == 0u) {
        return false;
    }
    const size_t shard_align = static_cast<size_t>(world_size) * sizeof(uint16_t);
    if ((payload_bytes % shard_align) != 0u) {
        return false;
    }

    const size_t threshold = (rs_ag_min_bytes_override == 0u)
                                 ? kG2DefaultScatterGatherMinBytes
                                 : rs_ag_min_bytes_override;
    if (threshold < kG2MinScatterGatherBytes) {
        return false;
    }
    return payload_bytes >= threshold;
}

namespace {

bool resolve_auto_rs_ag_threshold(size_t configured, size_t& out) noexcept {
    out = configured;
    if (configured == kG2DefaultScatterGatherMinBytes) {
        const char* raw = std::getenv("BANZ_ROCE_RS_AG_MIN_BYTES");
        if (raw != nullptr && raw[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(raw, &end, 10);
            if (errno != 0 || end == raw || end == nullptr || *end != '\0' ||
                parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
                return false;
            }
            out = static_cast<size_t>(parsed);
        }
    }
    return out >= kG2MinScatterGatherBytes;
}

} // namespace

DeterministicArAlgorithm resolve_deterministic_ar_algo(
    DeterministicArAlgorithm requested,
    uint32_t world_size,
    size_t bytes,
    size_t scatter_gather_min_bytes,
    size_t rx_slot_bytes_cap) noexcept {
    if (requested != DeterministicArAlgorithm::Auto) return requested;
    if (world_size <= 2u) {
        // For TP2, RS+AG moves identical wire bytes (S) as DirectFullMesh with 2x hops.
        return DeterministicArAlgorithm::DirectFullMesh;
    }
    size_t effective_threshold = 0u;
    if (!resolve_auto_rs_ag_threshold(scatter_gather_min_bytes, effective_threshold)) {
        return DeterministicArAlgorithm::DirectFullMesh;
    }
    if (select_auto_allreduce_rs_ag(bytes, world_size, effective_threshold)) {
        return DeterministicArAlgorithm::FullMeshScatterGather;
    }
    if (rx_slot_bytes_cap > 0u && bytes > rx_slot_bytes_cap &&
        select_auto_allreduce_rs_ag(bytes, world_size, kG2MinScatterGatherBytes)) {
        // Avoid multi-chunking when a single unchunked RS+AG pass fits inside W * rx_slot_bytes.
        return DeterministicArAlgorithm::FullMeshScatterGather;
    }
    return DeterministicArAlgorithm::DirectFullMesh;
}

void deterministic_reduce_bf16_canonical(const uint16_t* const* slot_ptrs,
                                         uint32_t world_size,
                                         size_t numel,
                                         uint16_t* out,
                                         const uint16_t* residual_opt) noexcept {
    if (!slot_ptrs || !out || world_size == 0u || world_size > ge::kMaxWorldSize || numel == 0u) {
        return;
    }
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (!slot_ptrs[r]) return;
    }
    if (!residual_opt) {
        ge::FastArShmReducer::sum_bf16_n(slot_ptrs, world_size, numel, out);
        return;
    }

    size_t i = 0u;
#if defined(__AVX512F__)
    const __m512i c_7fff    = _mm512_set1_epi32(0x7FFF);
    const __m512i c_one     = _mm512_set1_epi32(1);
    const __m512i c_abs     = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i c_inf     = _mm512_set1_epi32(0x7F800000);
    const __m512i c_qnan_bf = _mm512_set1_epi32(0x0040);
    for (; i + 16u <= numel; i += 16u) {
        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(slot_ptrs[0] + i));
        __m512 acc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw0), 16));
        for (uint32_t r = 1u; r < world_size; ++r) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(slot_ptrs[r] + i));
            const __m512 val = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
            acc = _mm512_add_ps(acc, val);
        }
        const __m256i raw_res = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(residual_opt + i));
        const __m512 val_res = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw_res), 16));
        acc = _mm512_add_ps(acc, val_res);

        const __m512i bits = _mm512_castps_si512(acc);
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), c_one);
        const __m512i rounded = _mm512_srli_epi32(
            _mm512_add_epi32(bits, _mm512_add_epi32(c_7fff, lsb)), 16);
        const __mmask16 is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(bits, c_abs), c_inf);
        const __m512i nan_bf = _mm512_or_si512(_mm512_srli_epi32(bits, 16), c_qnan_bf);
        const __m512i res = _mm512_mask_blend_epi32(is_nan, rounded, nan_bf);
        const __m256i packed = _mm512_cvtepi32_epi16(res);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
    }
#endif
    for (; i < numel; ++i) {
        float acc = ge::FastArShmReducer::bf16_to_f32(slot_ptrs[0][i]);
        for (uint32_t r = 1u; r < world_size; ++r) {
            acc += ge::FastArShmReducer::bf16_to_f32(slot_ptrs[r][i]);
        }
        acc += ge::FastArShmReducer::bf16_to_f32(residual_opt[i]);
        out[i] = ge::FastArShmReducer::f32_to_bf16_rne(acc);
    }
}

bool build_roce_reduce_tpc_params(RoceReduceKernelKind kernel_kind,
                                  uint64_t kernel_text_hbm_va,
                                  uint64_t kernel_code_hash,
                                  const DeterministicReduceDesc& desc,
                                  ge::TpcLaunchParams& out_params,
                                  uint64_t ones_fp32_hbm_va,
                                  uint32_t num_tpcs,
                                  std::string* err_msg) {
    out_params = ge::TpcLaunchParams{};
    if (kernel_text_hbm_va == 0ULL) {
        if (err_msg) *err_msg = "kernel_text_hbm_va must be non-zero";
        return false;
    }
    if (desc.world_size < 2u || desc.world_size > ge::kMaxWorldSize ||
        desc.local_rank >= desc.world_size) {
        if (err_msg) *err_msg = "Invalid DeterministicReduceDesc world_size/local_rank";
        return false;
    }
    // Clamp numel and tiles*128 to signed INT32_MAX to prevent int5 TPC coordinate overflow (verified).
    constexpr size_t kMaxTpcCoord = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (desc.numel == 0u || desc.numel > kMaxTpcCoord) {
        if (err_msg) *err_msg = "DeterministicReduceDesc numel must be in [1, INT32_MAX]";
        return false;
    }
    const uint64_t tiles64 = (static_cast<uint64_t>(desc.numel) + 127ULL) / 128ULL;
    if (tiles64 * 128ULL > static_cast<uint64_t>(kMaxTpcCoord)) {
        if (err_msg) *err_msg = "DeterministicReduceDesc ceil(numel/128)*128 exceeds INT32_MAX";
        return false;
    }
    if (desc.dst_hbm_va == 0ULL) {
        if (err_msg) *err_msg = "DeterministicReduceDesc dst_hbm_va must be non-zero";
        return false;
    }
    if (desc.fuse_residual_add && desc.residual_hbm_va == 0ULL) {
        if (err_msg) *err_msg = "fuse_residual_add set with zero residual_hbm_va";
        return false;
    }
    const uint32_t n32 = static_cast<uint32_t>(desc.numel);
    const uint32_t tiles = static_cast<uint32_t>(tiles64);
    const uint32_t tpcs = std::clamp(num_tpcs, 1u, kG2DefaultTpcCores);
    const uint32_t box0 = std::max<uint32_t>(1u, (tiles + tpcs - 1u) / tpcs);

    out_params.kernel_text_hbm_va = kernel_text_hbm_va;
    out_params.code_hash          = kernel_code_hash;
    out_params.small_vlm          = false; // All 3 kernels are pure-VPU (0 SFU LUTs, meta4 == 0x00)
    out_params.grid_size[0]       = tiles;
    out_params.grid_size[1]       = 1u;
    out_params.box_size[0]        = box0;
    out_params.box_size[1]        = 1u;

    const bool residual = kernel_kind == RoceReduceKernelKind::NativeRankSum4Residual ||
                          kernel_kind == RoceReduceKernelKind::NativeRankSum8Residual;
    if (residual || kernel_kind == RoceReduceKernelKind::NativeRankSum4 ||
        kernel_kind == RoceReduceKernelKind::NativeRankSum8) {
        const unsigned ranks = (kernel_kind == RoceReduceKernelKind::NativeRankSum4 ||
                                kernel_kind == RoceReduceKernelKind::NativeRankSum4Residual) ? 4u : 8u;
        if (desc.world_size != ranks || n32 % 128u || desc.fuse_residual_add != residual) {
            if (err_msg) *err_msg = "Native rank sum requires matching ranks, full vectors and matching residual mode";
            return false;
        }
        // One vector per invocation. The native program has no inner tile loop.
        out_params.box_size[0] = 1u;
        for (unsigned r = 0; r < ranks + unsigned(residual); ++r) {
            const auto va = r == ranks ? desc.residual_hbm_va : desc.slot_hbm_vas[r];
            if (!va || (va != desc.dst_hbm_va &&
                std::max(va, desc.dst_hbm_va) - std::min(va, desc.dst_hbm_va) < 2ULL * n32)) {
                if (err_msg) *err_msg = "Native rank sum missing input or partial output overlap";
                return false;
            }
            out_params.tensors.push_back(ge::make_tpc_tensor_2d(va, ge::kTpcDtBf16, n32, 1u, true));
        }
        out_params.tensors.push_back(ge::make_tpc_tensor_2d(desc.dst_hbm_va, ge::kTpcDtBf16, n32, 1u, false));
        return true;
    }
    if (kernel_kind == RoceReduceKernelKind::BanzRoceReduceBf16) {
        for (uint32_t r = 0u; r < desc.world_size; ++r) {
            if (desc.slot_hbm_vas[r] == 0ULL) {
                if (err_msg) *err_msg = "Null slot_hbm_vas[" + std::to_string(r) + "]";
                return false;
            }
        }
        // Minimal 10-tensor, 3-SRF ABI (`main(t0..t7, out, residual, world_size, numel, flags)`).
        // Unused slot descriptors t[W..7] point safely to slot_hbm_vas[0] with dim0=1 (never null).
        out_params.tensors.reserve(10u);
        for (uint32_t r = 0u; r < ge::kMaxWorldSize; ++r) {
            const bool active = (r < desc.world_size);
            out_params.tensors.push_back(ge::make_tpc_tensor_2d(
                active ? desc.slot_hbm_vas[r] : desc.slot_hbm_vas[0],
                ge::kTpcDtBf16,
                active ? n32 : 1u,
                1u,
                /*bypass_l0_cache=*/active));
        }
        // Never set l0cd on output store tensor descriptor.
        out_params.tensors.push_back(ge::make_tpc_tensor_2d(
            desc.dst_hbm_va, ge::kTpcDtBf16, n32, 1u, /*bypass_l0_cache=*/false));
        out_params.tensors.push_back(ge::make_tpc_tensor_2d(
            desc.fuse_residual_add ? desc.residual_hbm_va : desc.dst_hbm_va,
            ge::kTpcDtBf16,
            desc.fuse_residual_add ? n32 : 1u,
            1u,
            /*bypass_l0_cache=*/desc.fuse_residual_add));

        const uint32_t flags = desc.fuse_residual_add ? 1u : 0u;
        out_params.srfs = {desc.world_size, n32, flags};
        return true;
    }

    // Contiguous-slot existing kernel paths (`mhc_collapse_bf16.o` and `qwen4_hc_ops_bf16.o` mode 6).
    if (!desc.self_copied_to_slot) {
        if (err_msg) {
            *err_msg = std::string(roce_reduce_kernel_name(kernel_kind)) +
                       " requires self_copied_to_slot == true (contiguous rx_scratch layout)";
        }
        return false;
    }
    if (desc.fuse_residual_add) {
        if (err_msg) {
            *err_msg = std::string(roce_reduce_kernel_name(kernel_kind)) +
                       " does not support fused residual add; use BanzRoceReduceBf16";
        }
        return false;
    }
    if (desc.rx_scratch_base_va == 0ULL || ones_fp32_hbm_va == 0ULL) {
        if (err_msg) *err_msg = "rx_scratch_base_va and ones_fp32_hbm_va must be non-zero";
        return false;
    }
    if ((desc.rx_slot_stride_bytes % sizeof(uint16_t)) != 0u) {
        if (err_msg) *err_msg = "rx_slot_stride_bytes must be 2-byte aligned";
        return false;
    }
    const size_t slot_stride_elems = desc.rx_slot_stride_bytes / sizeof(uint16_t);
    if (slot_stride_elems < desc.numel || slot_stride_elems > kMaxTpcCoord) {
        if (err_msg) *err_msg = "rx_slot_stride_bytes out of valid [numel, INT32_MAX] range";
        return false;
    }
    const uint32_t stride32 = static_cast<uint32_t>(slot_stride_elems);

    if (kernel_kind == RoceReduceKernelKind::MhcCollapseBf16) {
        if (desc.world_size != 4u) {
            if (err_msg) *err_msg = "mhc_collapse_bf16 requires world_size == 4";
            return false;
        }
        if ((desc.numel % 128u) != 0u) {
            if (err_msg) *err_msg = "mhc_collapse_bf16 requires numel % 128 == 0";
            return false;
        }
        // x: BF16 {H=numel, 4, T=1} with dim_1_stride = slot_stride_elems
        // pre_t: FP32 {T=1, 4} holding {1.0f, 1.0f, 1.0f, 1.0f} (16 bytes, L0 cached)
        // y: BF16 {H=numel, T=1}
        out_params.tensors = {
            make_tpc_tensor_3d_strided_local(
                desc.rx_scratch_base_va, ge::kTpcDtBf16, n32, 4u, 1u, stride32, 0u, true),
            ge::make_tpc_tensor_2d(ones_fp32_hbm_va, ge::kTpcDtFp32, 1u, 4u, false),
            ge::make_tpc_tensor_2d(desc.dst_hbm_va, ge::kTpcDtBf16, n32, 1u, false),
        };
        out_params.srfs.clear();
        return true;
    }

    if (kernel_kind == RoceReduceKernelKind::Qwen4HcOpsMode6) {
        // qwen4_hc_ops_bf16.c mode 6 (moe_weighted_sum_bf16):
        //   a: BF16 [D=numel, K=W, T=1] with dim_1_stride = slot_stride_elems
        //   b: FP32 [K=W, T=1] holding W copies of 1.0f (L0 cached)
        //   c: dummy BF16 [1, 1]
        //   out: BF16 [D=numel, T=1]
        //   SRFs: mode=6, param0=W, scale=1.0f (0x3F800000)
        out_params.tensors = {
            make_tpc_tensor_3d_strided_local(
                desc.rx_scratch_base_va, ge::kTpcDtBf16, n32, desc.world_size, 1u, stride32, 0u, true),
            ge::make_tpc_tensor_2d(ones_fp32_hbm_va, ge::kTpcDtFp32, desc.world_size, 1u, false),
            ge::make_tpc_tensor_2d(desc.dst_hbm_va, ge::kTpcDtBf16, 1u, 1u, false),
            ge::make_tpc_tensor_2d(desc.dst_hbm_va, ge::kTpcDtBf16, n32, 1u, false),
        };
        out_params.srfs = {6u, desc.world_size, 0x3F800000u};
        return true;
    }

    if (err_msg) *err_msg = "Unknown RoceReduceKernelKind";
    return false;
}

bool build_deterministic_ar_schedule(DeterministicArAlgorithm algo,
                                     uint32_t world_size,
                                     uint32_t links_per_peer,
                                     size_t numel,
                                     DeterministicArSchedule& out,
                                     size_t scatter_gather_min_bytes,
                                     bool stage_local_self_slot,
                                     std::string* err_msg) {
    out = DeterministicArSchedule{};
    if (world_size < 2u || world_size > ge::kMaxWorldSize) {
        if (err_msg) *err_msg = "world_size must be in [2, 8]";
        return false;
    }
    if (links_per_peer == 0u || links_per_peer > kG2LinksPerPeer) {
        if (err_msg) *err_msg = "links_per_peer must be in [1, 3]";
        return false;
    }
    if (numel > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        if (err_msg) *err_msg = "numel byte-size overflow";
        return false;
    }
    const size_t total_bytes = numel * sizeof(uint16_t);
    const DeterministicArAlgorithm resolved = resolve_deterministic_ar_algo(
        algo, world_size, total_bytes, scatter_gather_min_bytes, 0u);

    out.algo           = resolved;
    out.world_size     = world_size;
    out.links_per_peer = links_per_peer;
    out.numel          = numel;

    if (resolved == DeterministicArAlgorithm::RecursiveDoublingStaged &&
        !is_power_of_two_u32(world_size)) {
        if (err_msg) *err_msg = "RecursiveDoublingStaged requires power-of-2 world_size (2, 4, or 8)";
        return false;
    }
    if (numel == 0u) return true;

    if (resolved == DeterministicArAlgorithm::FullMeshScatterGather) {
        const size_t max_shard_elems = compute_deterministic_ar_shards(
            world_size, numel, out.shards, kG2DetShardAlignElems);
        const size_t max_shard_bytes = max_shard_elems * sizeof(uint16_t);
        if (max_shard_bytes > std::numeric_limits<uint32_t>::max()) {
            if (err_msg) *err_msg = "Unchunked shard bytes exceed uint32_t WQE size limit";
            return false;
        }
        out.num_pre_reduce_phases  = 1u;
        out.num_post_reduce_phases = 1u;
        out.required_rx_slot_bytes = max_shard_bytes;

        for (uint32_t r = 0u; r < world_size; ++r) {
            for (uint32_t p = 0u; p < world_size; ++p) {
                if (r == p) continue;
                const uint32_t rs_bytes = static_cast<uint32_t>(out.shards[p].byte_count());
                append_striped_ops(out.pre_reduce_ops, 0u, r, p,
                                   kG2InvalidDetSlot, false, out.shards[p].byte_offset(),
                                   r, false, 0ULL, rs_bytes, links_per_peer);
                const uint32_t ag_bytes = static_cast<uint32_t>(out.shards[r].byte_count());
                append_striped_ops(out.post_reduce_ops, 0u, r, p,
                                   kG2InvalidDetSlot, true, out.shards[r].byte_offset(),
                                   kG2InvalidDetSlot, true, out.shards[r].byte_offset(),
                                   ag_bytes, links_per_peer);
            }
        }
        return true;
    }

    if (total_bytes > std::numeric_limits<uint32_t>::max()) {
        if (err_msg) *err_msg = "Unchunked payload bytes exceed uint32_t WQE size limit";
        return false;
    }
    const uint32_t bytes32 = static_cast<uint32_t>(total_bytes);
    out.required_rx_slot_bytes = total_bytes;
    out.num_post_reduce_phases = 0u;
    for (uint32_t r = 0u; r < world_size; ++r) {
        out.shards[r] = DeterministicArShard{r, 0u, numel};
    }

    if (resolved == DeterministicArAlgorithm::DirectFullMesh) {
        out.num_pre_reduce_phases = 1u;
        // Runtime `det_chunk_direct_mesh` always RDMA-WRITEs directly from `src_va`
        // (overlapping any optional local `self_copy` behind wire TX), so `src_slot`
        // is unconditionally `kG2InvalidDetSlot` (verified).
        for (uint32_t r = 0u; r < world_size; ++r) {
            for (uint32_t p = 0u; p < world_size; ++p) {
                if (r == p) continue;
                append_striped_ops(out.pre_reduce_ops, 0u, r, p,
                                   kG2InvalidDetSlot, false, 0ULL,
                                   r, false, 0ULL, bytes32, links_per_peer);
            }
        }
        return true;
    }

    if (resolved == DeterministicArAlgorithm::RecursiveDoublingStaged) {
        uint32_t step = 0u;
        for (uint32_t stride = 1u; stride < world_size; stride <<= 1u, ++step) {
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t peer = r ^ stride;
                const uint32_t base = r & ~(stride - 1u);
                for (uint32_t j = 0u; j < stride; ++j) {
                    const uint32_t orig = base + j;
                    const uint32_t src_slot =
                        (orig == r && !stage_local_self_slot) ? kG2InvalidDetSlot : orig;
                    append_striped_ops(out.pre_reduce_ops, step, r, peer,
                                       src_slot, false, 0ULL,
                                       orig, false, 0ULL, bytes32, links_per_peer);
                }
            }
        }
        out.num_pre_reduce_phases = step;
        return true;
    }

    if (resolved == DeterministicArAlgorithm::RingStagedAllGather) {
        out.num_pre_reduce_phases = world_size - 1u;
        for (uint32_t s = 0u; s + 1u < world_size; ++s) {
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t next = (r + 1u) % world_size;
                const uint32_t orig = (r + world_size - s) % world_size;
                const uint32_t src_slot =
                    (s == 0u && !stage_local_self_slot) ? kG2InvalidDetSlot : orig;
                append_striped_ops(out.pre_reduce_ops, s, r, next,
                                   src_slot, false, 0ULL,
                                   orig, false, 0ULL, bytes32, links_per_peer);
            }
        }
        return true;
    }

    if (err_msg) *err_msg = "Unsupported DeterministicArAlgorithm";
    return false;
}

bool simulate_deterministic_ar_host_bf16(DeterministicArAlgorithm algo,
                                         uint32_t world_size,
                                         uint32_t links_per_peer,
                                         const uint16_t* const* rank_inputs,
                                         uint16_t* const* rank_outputs,
                                         size_t numel,
                                         const uint32_t* arrival_order_opt,
                                         size_t arrival_order_len,
                                         bool reverse_link_arrival,
                                         bool verify_no_write_collisions,
                                         size_t scatter_gather_min_bytes,
                                         size_t rx_slot_bytes_cap,
                                         const uint16_t* const* residual_opt,
                                         std::string* err_msg,
                                         bool stage_local_self_slot) {
    if (world_size == 0u || world_size > ge::kMaxWorldSize || !rank_inputs || !rank_outputs) {
        if (err_msg) *err_msg = "Invalid world_size or null rank_inputs/rank_outputs";
        return false;
    }
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (numel > 0u && (!rank_inputs[r] || !rank_outputs[r])) {
            if (err_msg) *err_msg = "Null input or output buffer at rank " + std::to_string(r);
            return false;
        }
    }
    if (numel == 0u) return true;
    if (world_size == 1u) {
        const uint16_t* res0 = residual_opt ? residual_opt[0] : nullptr;
        if (res0) {
            deterministic_reduce_bf16_canonical(rank_inputs, 1u, numel, rank_outputs[0], res0);
        } else if (rank_outputs[0] != rank_inputs[0]) {
            std::memcpy(rank_outputs[0], rank_inputs[0], numel * sizeof(uint16_t));
        }
        return true;
    }
    if (numel > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        if (err_msg) *err_msg = "numel byte-size overflow";
        return false;
    }

    // Build per-destination arrival priority table `prio[dst][src] in [0..W-1]`.
    uint32_t prio[ge::kMaxWorldSize][ge::kMaxWorldSize]{};
    for (uint32_t d = 0u; d < world_size; ++d) {
        for (uint32_t s = 0u; s < world_size; ++s) prio[d][s] = s;
    }
    if (arrival_order_opt && arrival_order_len > 0u) {
        if (arrival_order_len == world_size) {
            if (!validate_rank_permutation(arrival_order_opt, world_size)) {
                if (err_msg) *err_msg = "arrival_order_opt is not a valid permutation of [0..W-1]";
                return false;
            }
            for (uint32_t d = 0u; d < world_size; ++d) {
                for (uint32_t pos = 0u; pos < world_size; ++pos) {
                    prio[d][arrival_order_opt[pos]] = pos;
                }
            }
        } else if (arrival_order_len == static_cast<size_t>(world_size) * world_size) {
            for (uint32_t d = 0u; d < world_size; ++d) {
                const uint32_t* row = arrival_order_opt + static_cast<size_t>(d) * world_size;
                if (!validate_rank_permutation(row, world_size)) {
                    if (err_msg) *err_msg = "Per-rank arrival_order_opt row " + std::to_string(d) + " invalid";
                    return false;
                }
                for (uint32_t pos = 0u; pos < world_size; ++pos) {
                    prio[d][row[pos]] = pos;
                }
            }
        } else {
            if (err_msg) *err_msg = "arrival_order_len must be 0, world_size, or world_size^2";
            return false;
        }
    }

    const size_t total_bytes = numel * sizeof(uint16_t);
    const DeterministicArAlgorithm resolved = resolve_deterministic_ar_algo(
        algo, world_size, total_bytes, scatter_gather_min_bytes, rx_slot_bytes_cap);
    if (resolved == DeterministicArAlgorithm::RecursiveDoublingStaged &&
        !is_power_of_two_u32(world_size)) {
        if (err_msg) *err_msg = "RecursiveDoublingStaged requires power-of-2 world_size";
        return false;
    }

    size_t max_chunk = numel;
    if (rx_slot_bytes_cap > 0u) {
        max_chunk = max_chunk_elems_for_algo(resolved, world_size, rx_slot_bytes_cap);
        if (max_chunk == 0u) {
            if (err_msg) *err_msg = "rx_slot_bytes_cap too small for even 1 BF16 element";
            return false;
        }
    }

    for (size_t off = 0u; off < numel; off += max_chunk) {
        const size_t cnt = std::min(max_chunk, numel - off);
        DeterministicArSchedule sched{};
        if (!build_deterministic_ar_schedule(resolved, world_size, links_per_peer, cnt, sched,
                                             scatter_gather_min_bytes, stage_local_self_slot, err_msg)) {
            return false;
        }
        const size_t slot_b = sched.required_rx_slot_bytes;
        const size_t chunk_b = cnt * sizeof(uint16_t);

        // Pre-allocate staging slots filled with poison pattern 0xCD to catch any unread gaps.
        std::vector<std::vector<uint8_t>> rx_mem(
            static_cast<size_t>(world_size) * world_size,
            std::vector<uint8_t>(slot_b, 0xCDu));
        std::vector<std::vector<uint8_t>> rx_written;
        std::vector<std::vector<uint8_t>> dst_written;
        if (verify_no_write_collisions) {
            rx_written.assign(static_cast<size_t>(world_size) * world_size,
                              std::vector<uint8_t>(slot_b, 0u));
            dst_written.assign(world_size, std::vector<uint8_t>(chunk_b, 0u));
        }
        if (stage_local_self_slot) {
            for (uint32_t r = 0u; r < world_size; ++r) {
                const auto& sh = sched.shards[r];
                const size_t sb = sh.byte_count();
                if (sb == 0u) continue;
                const size_t didx = static_cast<size_t>(r) * world_size + r;
                std::memcpy(rx_mem[didx].data(), rank_inputs[r] + off + sh.elem_offset, sb);
                if (verify_no_write_collisions) {
                    std::fill(rx_written[didx].begin(), rx_written[didx].begin() + sb, uint8_t{1u});
                }
            }
        }

        auto exec_phase_ops = [&](const std::vector<DeterministicRdmaWriteOp>& ops,
                                  uint32_t num_phases) -> bool {
            for (uint32_t ph = 0u; ph < num_phases; ++ph) {
                std::vector<size_t> order;
                for (size_t k = 0u; k < ops.size(); ++k) {
                    if (ops[k].phase == ph) order.push_back(k);
                }
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    const auto& oa = ops[a];
                    const auto& ob = ops[b];
                    if (oa.dst_rank != ob.dst_rank) return oa.dst_rank < ob.dst_rank;
                    const uint32_t pa = prio[oa.dst_rank][oa.src_rank];
                    const uint32_t pb = prio[ob.dst_rank][ob.src_rank];
                    if (pa != pb) return pa < pb;
                    const uint32_t la = reverse_link_arrival ? (kG2LinksPerPeer - 1u - oa.link_idx) : oa.link_idx;
                    const uint32_t lb = reverse_link_arrival ? (kG2LinksPerPeer - 1u - ob.link_idx) : ob.link_idx;
                    if (la != lb) return la < lb;
                    return a < b;
                });

                // Snapshot phase-written flags so causal reads verify strict completion in phase < ph
                // (or pre-phase-0 local self-copy when `stage_local_self_slot == true`).
                std::vector<std::vector<uint8_t>> prev_rx_written;
                if (verify_no_write_collisions) {
                    prev_rx_written = rx_written;
                }

                for (size_t idx : order) {
                    const auto& op = ops[idx];
                    if (op.reduction_cfg != 0u) {
                        if (err_msg) *err_msg = "Deterministic schedule emitted non-zero reduction_cfg";
                        return false;
                    }
                    const uint8_t* src_ptr = nullptr;
                    if (op.src_from_dst) {
                        if (op.src_byte_offset + op.bytes > chunk_b) {
                            if (err_msg) *err_msg = "RDMA AG src out of bounds";
                            return false;
                        }
                        src_ptr = reinterpret_cast<const uint8_t*>(rank_outputs[op.src_rank] + off) +
                                  op.src_byte_offset;
                    } else if (op.src_slot_idx == kG2InvalidDetSlot) {
                        if (op.src_byte_offset + op.bytes > chunk_b) {
                            if (err_msg) *err_msg = "RDMA src_buf out of bounds";
                            return false;
                        }
                        src_ptr = reinterpret_cast<const uint8_t*>(rank_inputs[op.src_rank] + off) +
                                  op.src_byte_offset;
                    } else {
                        const size_t sidx = static_cast<size_t>(op.src_rank) * world_size + op.src_slot_idx;
                        if (op.src_slot_idx >= world_size || op.src_byte_offset + op.bytes > slot_b) {
                            if (err_msg) *err_msg = "RDMA relay src_slot out of bounds";
                            return false;
                        }
                        if (verify_no_write_collisions) {
                            if (ph == 0u && !(stage_local_self_slot && op.src_slot_idx == op.src_rank)) {
                                if (err_msg) *err_msg = "Phase 0 attempted to read unpopulated rx_slot";
                                return false;
                            }
                            const auto& pw = prev_rx_written[sidx];
                            for (size_t b = 0u; b < op.bytes; ++b) {
                                if (pw[op.src_byte_offset + b] != 1u) {
                                    if (err_msg) *err_msg = "Causal violation: relay read before prior phase write";
                                    return false;
                                }
                            }
                        }
                        src_ptr = rx_mem[sidx].data() + op.src_byte_offset;
                    }

                    uint8_t* dst_ptr = nullptr;
                    if (op.dst_to_dst) {
                        if (op.dst_byte_offset + op.bytes > chunk_b) {
                            if (err_msg) *err_msg = "RDMA dst_buf out of bounds";
                            return false;
                        }
                        if (verify_no_write_collisions) {
                            auto& dw = dst_written[op.dst_rank];
                            for (size_t b = 0u; b < op.bytes; ++b) {
                                if (dw[op.dst_byte_offset + b] != 0u) {
                                    if (err_msg) *err_msg = "Write-write collision on dst_buf";
                                    return false;
                                }
                                dw[op.dst_byte_offset + b] = 1u;
                            }
                        }
                        dst_ptr = reinterpret_cast<uint8_t*>(rank_outputs[op.dst_rank] + off) +
                                  op.dst_byte_offset;
                    } else {
                        const size_t didx = static_cast<size_t>(op.dst_rank) * world_size + op.dst_slot_idx;
                        if (op.dst_slot_idx >= world_size || op.dst_byte_offset + op.bytes > slot_b) {
                            if (err_msg) *err_msg = "RDMA dst_slot out of bounds";
                            return false;
                        }
                        if (verify_no_write_collisions) {
                            auto& rw = rx_written[didx];
                            for (size_t b = 0u; b < op.bytes; ++b) {
                                if (rw[op.dst_byte_offset + b] != 0u) {
                                    if (err_msg) *err_msg = "Write-write collision on rx_slot";
                                    return false;
                                }
                                rw[op.dst_byte_offset + b] = 1u;
                            }
                        }
                        dst_ptr = rx_mem[didx].data() + op.dst_byte_offset;
                    }
                    std::memcpy(dst_ptr, src_ptr, op.bytes);
                }
            }
            return true;
        };

        if (!exec_phase_ops(sched.pre_reduce_ops, sched.num_pre_reduce_phases)) return false;

        // Local canonical fixed-order [0..W-1] FP32 RNE -> BF16 reduction on each rank.
        for (uint32_t r = 0u; r < world_size; ++r) {
            const DeterministicArShard& sh = sched.shards[r];
            if (sh.elem_count == 0u) continue;
            const uint16_t* slot_ptrs[ge::kMaxWorldSize]{};
            for (uint32_t s = 0u; s < world_size; ++s) {
                if (s == r && !stage_local_self_slot) {
                    slot_ptrs[s] = rank_inputs[r] + off + sh.elem_offset;
                } else {
                    const size_t didx = static_cast<size_t>(r) * world_size + s;
                    if (verify_no_write_collisions) {
                        const size_t need_b = sh.byte_count();
                        for (size_t b = 0u; b < need_b; ++b) {
                            if (rx_written[didx][b] != 1u) {
                                if (err_msg) *err_msg = "Missing peer byte prior to canonical reduce";
                                return false;
                            }
                        }
                    }
                    slot_ptrs[s] = reinterpret_cast<const uint16_t*>(rx_mem[didx].data());
                }
            }
            const uint16_t* res_ptr = (residual_opt && residual_opt[r])
                ? (residual_opt[r] + off + sh.elem_offset)
                : nullptr;
            uint16_t* out_ptr = rank_outputs[r] + off + sh.elem_offset;
            deterministic_reduce_bf16_canonical(slot_ptrs, world_size, sh.elem_count, out_ptr, res_ptr);
            if (verify_no_write_collisions) {
                const size_t boff = sh.byte_offset();
                const size_t bcnt = sh.byte_count();
                for (size_t b = 0u; b < bcnt; ++b) {
                    dst_written[r][boff + b] = 1u;
                }
            }
        }

        if (!exec_phase_ops(sched.post_reduce_ops, sched.num_post_reduce_phases)) return false;

        if (verify_no_write_collisions) {
            for (uint32_t r = 0u; r < world_size; ++r) {
                for (size_t b = 0u; b < chunk_b; ++b) {
                    if (dst_written[r][b] != 1u) {
                        if (err_msg) *err_msg = "Incomplete output coverage on rank " + std::to_string(r);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// ============================================================================
// RoceOrShmCollective (Unified Direct RoCEv2 + Fail-Closed FastArShm Fallback)
// ============================================================================

RoceOrShmCollective::~RoceOrShmCollective() {
    shutdown();
}

bool RoceOrShmCollective::try_init_direct_roce(const RoceCollectiveConfig& cfg,
                                               const std::vector<ge::DirectScalCard*>& cards,
                                               std::string* reason) {
    const uint32_t W = static_cast<uint32_t>(cards.size());
    const uint32_t L = std::clamp(cfg.links_per_peer, 1u, kG2LinksPerPeer);

    // Allocate & open one DirectRoceCard per rank using ONLY NICs wired within `module_ids_`.
    roce_cards_.assign(W, nullptr);
    rx_scratch_.resize(W);
    rx_slot_bytes_ = align_up_sz(std::max<size_t>(cfg.roce_scratch_bytes, 65536u), 4096u);

    for (uint32_t r = 0u; r < W; ++r) {
        const uint64_t safe_mask = hls2_safe_nic_mask_for_peers(module_ids_[r], module_ids_);
        if (safe_mask == 0ULL) {
            if (reason) *reason = "No allowed HLS-2 scale-up links among requested modules";
            return false;
        }
        auto* rc = new DirectRoceCard();
        std::string err;
        if (!rc->open(*cards[r], safe_mask, &err)) {
            delete rc;
            if (reason) *reason = "rank " + std::to_string(r) + ": " + err;
            return false;
        }
        roce_cards_[r] = rc;

        rx_scratch_[r] = cards[r]->alloc_hbm(rx_slot_bytes_ * static_cast<uint64_t>(W), &err);
        if (!rx_scratch_[r].valid()) {
            if (reason) *reason = "rank " + std::to_string(r) + " rx_scratch alloc: " + err;
            return false;
        }
    }

    // Create & transition all pairwise scale-up QPs (INIT -> RTR -> RTS).
    DirectRoceQpInfo infos[ge::kMaxWorldSize][ge::kMaxWorldSize][kG2LinksPerPeer]{};
    for (uint32_t i = 0u; i < W; ++i) {
        for (uint32_t j = 0u; j < W; ++j) {
            if (i == j) continue;
            const auto links = hls2_scaleup_links(module_ids_[i], module_ids_[j]);
            for (uint32_t l = 0u; l < L; ++l) {
                if (!links[l].valid()) {
                    if (reason) *reason = "Missing HLS-2 link between modules";
                    return false;
                }
                const uint32_t nic = links[l].local_nic;
                if (!roce_cards_[i]->is_port_active(nic)) {
                    if (reason) {
                        *reason = "mod " + std::to_string(module_ids_[i]) +
                                  " nic " + std::to_string(nic) + " link not ACTIVE";
                    }
                    return false;
                }
                std::string err;
                if (!roce_cards_[i]->setup_port(nic, 4u, kG2DefaultWqDepth, kG2DefaultCqDepth, &err)) {
                    if (reason) *reason = "mod " + std::to_string(module_ids_[i]) + ": " + err;
                    return false;
                }
                const int qidx = roce_cards_[i]->create_write_qp(nic, &infos[i][j][l], false, &err);
                if (qidx < 0) {
                    if (reason) *reason = "mod " + std::to_string(module_ids_[i]) + ": " + err;
                    return false;
                }
                peer_qps_[i][j][l]  = qidx;
                peer_nics_[i][j][l] = nic;
            }
        }
    }

    for (uint32_t i = 0u; i < W; ++i) {
        for (uint32_t j = 0u; j < W; ++j) {
            if (i == j) continue;
            for (uint32_t l = 0u; l < L; ++l) {
                std::string err;
                int c_err = 0;
                if (!roce_cards_[i]->connect_qp(peer_qps_[i][j][l],
                                                infos[j][i][l].qp_num,
                                                infos[j][i][l].gid0,
                                                cfg.path_mtu,
                                                false,
                                                &c_err,
                                                &err)) {
                    if (reason) *reason = "connect " + std::to_string(i) + "->" + std::to_string(j) + ": " + err;
                    return false;
                }
            }
        }
    }

    // Legacy unordered mode uses NIC HW in-flight BF16 reduction (`GAUDI2_NIC_REDUCTION_BF16`),
    // while Pass-6 P6-17 deterministic mode uses plain RDMA WRITE (`reduction_cfg == 0`) into
    // per-sender `rx_scratch_` slots followed by canonical local TPC FP32 RNE reduction.
    // `network_edma_0` (`dynamic_edma_wd_ctxt`) is permanently excluded (zero EDMA packets, N1).
    edma_runners_.clear();

    // Initialize dedicated kSob QP table to -1, then fail-soft provision a second isolated QP pair
    // exclusively for zero-host kSob in-chain QMAN MSG_LONG doorbells when requested via config or env.
    // Because these QPs are never touched by host kCqUsr calls (prefill/EP4/fallback), live kCqUsr
    // rings can never desync!
    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
        for (uint32_t j = 0u; j < ge::kMaxWorldSize; ++j) {
            for (uint32_t l = 0u; l < kG2LinksPerPeer; ++l) {
                ksob_peer_qps_[i][j][l] = -1;
            }
        }
    }
    ksob_qps_ready_ = false;
    bool want_ksob_qps = cfg.provision_ksob_qps;
    if (!want_ksob_qps) {
        const char* env_ksob = std::getenv("BANZ_ROCE_INCHAIN_KSOB");
        if (env_ksob && (env_ksob[0] == '1' || env_ksob[0] == 't' || env_ksob[0] == 'T' ||
                         env_ksob[0] == 'y' || env_ksob[0] == 'Y')) {
            want_ksob_qps = true;
        }
    }
    if (want_ksob_qps) {
        DirectRoceQpInfo ksob_infos[ge::kMaxWorldSize][ge::kMaxWorldSize][kG2LinksPerPeer]{};
        bool ksob_ok = true;
        for (uint32_t i = 0u; i < W && ksob_ok; ++i) {
            for (uint32_t j = 0u; j < W && ksob_ok; ++j) {
                if (i == j) continue;
                for (uint32_t l = 0u; l < L && ksob_ok; ++l) {
                    const uint32_t nic = peer_nics_[i][j][l];
                    std::string kerr;
                    const int kqidx = roce_cards_[i]->create_write_qp(nic, &ksob_infos[i][j][l], false, &kerr);
                    if (kqidx < 0) {
                        ksob_ok = false;
                        break;
                    }
                    ksob_peer_qps_[i][j][l] = kqidx;
                }
            }
        }
        for (uint32_t i = 0u; i < W && ksob_ok; ++i) {
            for (uint32_t j = 0u; j < W && ksob_ok; ++j) {
                if (i == j) continue;
                for (uint32_t l = 0u; l < L && ksob_ok; ++l) {
                    std::string kerr;
                    int kc_err = 0;
                    if (!roce_cards_[i]->connect_qp(ksob_peer_qps_[i][j][l],
                                                    ksob_infos[j][i][l].qp_num,
                                                    ksob_infos[j][i][l].gid0,
                                                    cfg.path_mtu,
                                                    false,
                                                    &kc_err,
                                                    &kerr)) {
                        ksob_ok = false;
                        break;
                    }
                }
            }
        }
        if (ksob_ok) {
            ksob_qps_ready_ = true;
        } else {
            for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
                for (uint32_t j = 0u; j < ge::kMaxWorldSize; ++j) {
                    for (uint32_t l = 0u; l < kG2LinksPerPeer; ++l) {
                        ksob_peer_qps_[i][j][l] = -1;
                    }
                }
            }
        }
    }

    active_links_per_peer_ = L;
    return true;
}

bool RoceOrShmCollective::init(const RoceCollectiveConfig& cfg,
                               const std::vector<ge::DirectScalCard*>& cards,
                               std::string* err_msg) {
    shutdown();
    const uint32_t W = static_cast<uint32_t>(cards.size());
    if (W == 0u || W > ge::kMaxWorldSize) {
        if (err_msg) *err_msg = "RoceOrShmCollective requires 1..8 cards";
        return false;
    }
    world_size_ = W;
    cards_ = cards;
    module_ids_.resize(W);
    for (uint32_t r = 0u; r < W; ++r) {
        if (!cards[r] || !cards[r]->is_open()) {
            if (err_msg) *err_msg = "Card pointer null or closed at rank " + std::to_string(r);
            shutdown();
            return false;
        }
        module_ids_[r] = cards[r]->module_id();
    }
    roce_bar_.reset(W);
    deterministic_fixed_order_ = cfg.deterministic_fixed_order;
    deterministic_algo_        = cfg.deterministic_algo;
    scatter_gather_min_bytes_  = cfg.scatter_gather_min_bytes;
    stage_local_self_slot_     = cfg.stage_local_self_slot;
    det_poisoned_.store(false, std::memory_order_release);
    for (uint32_t p = 0u; p < 2u; ++p) {
        for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
            det_slots_[p][i].numel.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].dst_va.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].flags_word.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].sg_thresh.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].dst_table_hash.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].ok.store(1u, std::memory_order_relaxed);
        }
    }

    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
        for (uint32_t j = 0u; j < ge::kMaxWorldSize; ++j) {
            for (uint32_t l = 0u; l < kG2LinksPerPeer; ++l) {
                peer_qps_[i][j][l] = -1;
                peer_nics_[i][j][l] = kG2InvalidNic;
            }
        }
    }

    // Always initialize FastArShmArena so fail-closed fallback (and side-by-side bench) is ready.
    if (!shm_.init(W, cfg.shm_slot_bytes, cfg.numa_node, cfg.enable_madv_hugepage, err_msg)) {
        shutdown();
        return false;
    }
    for (uint32_t r = 0u; r < W; ++r) {
        if (!shm_.map_card(r, *cards[r], err_msg)) {
            shutdown();
            return false;
        }
    }

    if (W == 1u) {
        backend_ = RoceBackendKind::BypassSingleRank;
        fallback_reason_ = "world_size == 1 (single-card bypass)";
        return true;
    }

    if (cfg.prefer_direct_roce) {
        std::string reason;
        if (try_init_direct_roce(cfg, cards, &reason)) {
            backend_ = RoceBackendKind::DirectHblRoce;
            fallback_reason_.clear();
            return true;
        }
        // Fail closed: clean up any partial RoCE handles before falling back to FastArShm.
        for (size_t r = 0u; r < roce_cards_.size(); ++r) {
            if (roce_cards_[r]) {
                roce_cards_[r]->close();
                delete roce_cards_[r];
                roce_cards_[r] = nullptr;
            }
        }
        roce_cards_.clear();
        for (size_t r = 0u; r < rx_scratch_.size(); ++r) {
            if (rx_scratch_[r].valid() && r < cards_.size() && cards_[r]) {
                cards_[r]->free_hbm(rx_scratch_[r]);
            }
        }
        rx_scratch_.clear();
        active_links_per_peer_ = 0u;
        fallback_reason_ = reason;
    } else {
        fallback_reason_ = "prefer_direct_roce == false";
    }

    backend_ = RoceBackendKind::FastArShmFallback;
    return true;
}

void RoceOrShmCollective::shutdown() noexcept {
    for (size_t r = 0u; r < edma_runners_.size(); ++r) {
        if (edma_runners_[r]) {
            edma_runners_[r]->close();
            delete edma_runners_[r];
            edma_runners_[r] = nullptr;
        }
    }
    edma_runners_.clear();
    for (size_t r = 0u; r < roce_cards_.size(); ++r) {
        if (roce_cards_[r]) {
            roce_cards_[r]->close();
            delete roce_cards_[r];
            roce_cards_[r] = nullptr;
        }
    }
    roce_cards_.clear();
    if (!synthetic_mode_) {
        for (size_t r = 0u; r < rx_scratch_.size(); ++r) {
            if (rx_scratch_[r].valid() && r < cards_.size() && cards_[r]) {
                cards_[r]->free_hbm(rx_scratch_[r]);
            }
        }
    }
    rx_scratch_.clear();
    synth_rx_mem_.clear();
    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
        synth_sram_lo_[i] = 0ULL;
        synth_sram_sz_[i] = 0ULL;
    }
    synthetic_mode_ = false;
    for (size_t r = 0u; r < cards_.size(); ++r) {
        if (cards_[r]) shm_.unmap_card(static_cast<uint32_t>(r), *cards_[r]);
    }
    shm_.destroy();
    cards_.clear();
    module_ids_.clear();
    world_size_ = 0u;
    active_links_per_peer_ = 0u;
    ksob_qps_ready_ = false;
    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
        for (uint32_t j = 0u; j < ge::kMaxWorldSize; ++j) {
            for (uint32_t l = 0u; l < kG2LinksPerPeer; ++l) {
                peer_qps_[i][j][l] = -1;
                ksob_peer_qps_[i][j][l] = -1;
            }
        }
    }
    backend_ = RoceBackendKind::BypassSingleRank;
    rx_slot_bytes_ = 0u;
    deterministic_fixed_order_ = false;
    deterministic_algo_ = DeterministicArAlgorithm::Auto;
    scatter_gather_min_bytes_ = kG2DefaultScatterGatherMinBytes;
    stage_local_self_slot_ = false;
    det_hooks_synchronous_ = false;
    det_reduce_fn_ = {};
    det_reduce_fp32_fn_ = {};
    det_self_copy_fn_ = {};
    det_wait_fn_ = {};
    det_fp32_wait_fn_ = {};
    det_fp32_hooks_synchronous_ = false;
    det_poisoned_.store(false, std::memory_order_release);
    for (uint32_t p = 0u; p < 2u; ++p) {
        for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
            det_slots_[p][i].numel.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].dst_va.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].flags_word.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].sg_thresh.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].dst_table_hash.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].ok.store(1u, std::memory_order_relaxed);
        }
    }
}

namespace {

inline std::chrono::steady_clock::time_point make_phase_deadline(double timeout_ms) noexcept {
    const double clamped = std::clamp(timeout_ms, 0.0, 1.0e9);
    const auto dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double, std::milli>(clamped));
    return std::chrono::steady_clock::now() + dur;
}

inline double remaining_phase_ms(std::chrono::steady_clock::time_point deadline) noexcept {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0.0;
    return std::chrono::duration<double, std::milli>(deadline - now).count();
}

inline uint64_t make_chunk_phase_fp(DeterministicArAlgorithm algo,
                                    uint8_t tag,
                                    size_t global_elem_off,
                                    size_t chunk_elems) noexcept {
    uint64_t h = (static_cast<uint64_t>(algo) << 56) | (static_cast<uint64_t>(tag) << 48);
    h ^= static_cast<uint64_t>(global_elem_off) * 0x9E3779B97F4A7C15ULL;
    h ^= (static_cast<uint64_t>(chunk_elems) + 1ULL) * 0xBF58476D1CE4E5B9ULL;
    return h;
}

inline uint64_t fnv1a_u64_table(const uint64_t* vals, uint32_t count) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < count; ++i) {
        uint64_t v = vals[i];
        for (int b = 0; b < 8; ++b) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
    return (h == 0ULL) ? 1ULL : h; // 0 reserved for "no explicit table supplied"
}

inline constexpr uint64_t kDetFlagHasResidual   = 1ULL << 8;
inline constexpr uint64_t kDetFlagDstInSram     = 1ULL << 9;
inline constexpr uint64_t kDetFlagHasReduceFn   = 1ULL << 10;
inline constexpr uint64_t kDetFlagDstEqSrc      = 1ULL << 11;
inline constexpr uint64_t kDetFlagStageSelfSlot = 1ULL << 12;
inline constexpr uint64_t kDetFlagHasSyncOrWait = 1ULL << 13;
inline constexpr uint64_t kDetFlagLocalValid    = 1ULL << 14;
inline constexpr uint64_t kDetFlagAutoMode      = 1ULL << 15;
inline constexpr uint64_t kDetFlagOverflow      = 1ULL << 16;
inline constexpr uint64_t kDetFlagFp32          = 1ULL << 17;
inline constexpr uint64_t kDetFlagConsensusMask =
    ~(kDetFlagDstInSram | kDetFlagDstEqSrc | kDetFlagLocalValid);

} // namespace

void RoceOrShmCollective::set_deterministic_fixed_order(
    bool enabled,
    DeterministicArAlgorithm algo,
    size_t scatter_gather_min_bytes,
    bool stage_local_self_slot) noexcept {
    deterministic_fixed_order_ = enabled;
    deterministic_algo_        = algo;
    scatter_gather_min_bytes_  = scatter_gather_min_bytes;
    stage_local_self_slot_     = stage_local_self_slot;
}

void RoceOrShmCollective::set_deterministic_reduce_hook(
    DeterministicDeviceReduceFn reduce_fn,
    DeterministicDeviceCopyFn self_copy_fn,
    DeterministicDeviceWaitFn wait_fn,
    bool hooks_are_synchronous) {
    det_reduce_fn_         = std::move(reduce_fn);
    det_self_copy_fn_      = std::move(self_copy_fn);
    det_wait_fn_           = std::move(wait_fn);
    det_hooks_synchronous_ = hooks_are_synchronous;
}

void RoceOrShmCollective::set_deterministic_reduce_fp32_hook(
    DeterministicDeviceReduceFn reduce_fn,
    DeterministicDeviceWaitFn wait_fn,
    bool hooks_are_synchronous) {
    det_reduce_fp32_fn_ = std::move(reduce_fn);
    det_fp32_wait_fn_ = std::move(wait_fn);
    det_fp32_hooks_synchronous_ = hooks_are_synchronous;
}

uint32_t RoceOrShmCollective::drain_rank_cqs_nonblocking(uint32_t rank) noexcept {
    if (rank >= world_size_ || rank >= roce_cards_.size() || !roce_cards_[rank]) return 0u;
    uint32_t drained = 0u;
    for (uint32_t p = 0u; p < world_size_; ++p) {
        if (p == rank) continue;
        for (uint32_t l = 0u; l < active_links_per_peer_; ++l) {
            const uint32_t nic = peer_nics_[rank][p][l];
            if (nic < kG2MaxNics) {
                drained += roce_cards_[rank]->drain_cq_nonblocking(nic);
            }
        }
    }
    return drained;
}

uint32_t RoceOrShmCollective::drain_cqs_and_reset_poison(double quiet_ms) noexcept {
    uint32_t total_drained = 0u;
    const auto drain_once = [&]() {
        for (uint32_t r = 0u; r < world_size_; ++r) {
            total_drained += drain_rank_cqs_nonblocking(r);
        }
    };
    drain_once();
    if (quiet_ms > 0.0) {
        const auto deadline = make_phase_deadline(quiet_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            cpu_pause();
            drain_once();
        }
    }
    roce_bar_.reset((world_size_ == 0u) ? 1u : world_size_);
    for (uint32_t p = 0u; p < 2u; ++p) {
        for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
            det_slots_[p][i].numel.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].dst_va.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].flags_word.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].sg_thresh.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].dst_table_hash.store(0ULL, std::memory_order_relaxed);
            det_slots_[p][i].ok.store(1u, std::memory_order_relaxed);
        }
    }
    det_poisoned_.store(false, std::memory_order_release);
    return total_drained;
}

bool RoceOrShmCollective::init_synthetic_mesh_for_cpu_test(
    const RoceCollectiveConfig& cfg,
    uint32_t world_size,
    SyntheticWireDispatchFn wire_fn,
    const uint64_t* synth_sram_lo_opt,
    const uint64_t* synth_sram_sz_opt,
    std::string* err_msg) {
    shutdown();
    if (world_size < 2u || world_size > ge::kMaxWorldSize) {
        if (err_msg) *err_msg = "Synthetic mesh requires world_size in [2, 8]";
        return false;
    }
    if (!wire_fn) {
        if (err_msg) *err_msg = "Synthetic mesh requires non-null wire_fn";
        return false;
    }
    const uint32_t L = std::clamp(cfg.links_per_peer, 1u, kG2LinksPerPeer);
    world_size_ = world_size;
    active_links_per_peer_ = L;
    synthetic_mode_ = true;
    deterministic_fixed_order_ = cfg.deterministic_fixed_order;
    deterministic_algo_ = cfg.deterministic_algo;
    scatter_gather_min_bytes_ = cfg.scatter_gather_min_bytes;
    stage_local_self_slot_ = cfg.stage_local_self_slot;
    roce_bar_.reset(world_size);

    for (uint32_t i = 0u; i < ge::kMaxWorldSize; ++i) {
        for (uint32_t j = 0u; j < ge::kMaxWorldSize; ++j) {
            for (uint32_t l = 0u; l < kG2LinksPerPeer; ++l) {
                peer_qps_[i][j][l] = -1;
                peer_nics_[i][j][l] = kG2InvalidNic;
            }
        }
    }

    module_ids_.resize(world_size);
    for (uint32_t r = 0u; r < world_size; ++r) {
        module_ids_[r] = (world_size <= 4u) ? (4u + r) : r;
        synth_sram_lo_[r] = synth_sram_lo_opt ? synth_sram_lo_opt[r] : 0ULL;
        synth_sram_sz_[r] = synth_sram_sz_opt ? synth_sram_sz_opt[r] : 0ULL;
    }

    rx_slot_bytes_ = align_up_sz(std::max<size_t>(cfg.roce_scratch_bytes, 64u), 64u);
    rx_scratch_.resize(world_size);
    synth_rx_mem_.resize(world_size);
    roce_cards_.assign(world_size, nullptr);

    auto shared_wire = std::make_shared<SyntheticWireDispatchFn>(std::move(wire_fn));

    for (uint32_t r = 0u; r < world_size; ++r) {
        synth_rx_mem_[r].assign(rx_slot_bytes_ * static_cast<size_t>(world_size), 0xCDu);
        rx_scratch_[r].dev_va = reinterpret_cast<uint64_t>(synth_rx_mem_[r].data());
        rx_scratch_[r].bytes  = static_cast<uint64_t>(synth_rx_mem_[r].size());
        roce_cards_[r] = new DirectRoceCard();
    }

    for (uint32_t i = 0u; i < world_size; ++i) {
        auto nic_to_dst = std::make_shared<std::array<std::pair<uint32_t, uint32_t>, kG2MaxNics>>();
        nic_to_dst->fill({kG2InvalidDetSlot, 0u});
        for (uint32_t j = 0u; j < world_size; ++j) {
            if (i == j) continue;
            const auto links = hls2_scaleup_links(module_ids_[i], module_ids_[j]);
            for (uint32_t l = 0u; l < L; ++l) {
                if (!links[l].valid()) {
                    if (err_msg) *err_msg = "Missing synthetic HLS-2 link";
                    shutdown();
                    return false;
                }
                peer_nics_[i][j][l] = links[l].local_nic;
                (*nic_to_dst)[links[l].local_nic] = {j, l};
            }
        }
        auto db_cb = [this, i, shared_wire, nic_to_dst](uint32_t /*mod*/,
                                                        uint32_t hw_nic,
                                                        const DirectRoceQpState& qp,
                                                        const G2NicSqWqe& wqe) {
            const auto [dst, lidx] = (*nic_to_dst)[hw_nic];
            if (dst >= world_size_) return;
            const uint32_t dst_nic = peer_nics_[dst][i][lidx];
            (*shared_wire)(i, dst, lidx, hw_nic, dst_nic, qp.qp_num, qp.remote_qpn, wqe);
        };
        for (uint32_t j = 0u; j < world_size; ++j) {
            if (i == j) continue;
            const auto links = hls2_scaleup_links(module_ids_[i], module_ids_[j]);
            for (uint32_t l = 0u; l < L; ++l) {
                const uint32_t src_nic = links[l].local_nic;
                const uint32_t dst_nic = links[l].remote_nic;
                const uint32_t src_qpn = 100u + i * kG2MaxNics + src_nic;
                const uint32_t dst_qpn = 100u + j * kG2MaxNics + dst_nic;
                int qidx = -1;
                if (!roce_cards_[i]->init_synthetic_port_qp_for_test(
                        module_ids_[i], src_nic, kG2DefaultWqDepth, kG2DefaultCqDepth,
                        src_qpn, dst_qpn, (l == 0u) ? db_cb : DirectRoceCard::SyntheticDoorbellFn{},
                        &qidx, err_msg)) {
                    shutdown();
                    return false;
                }
                peer_qps_[i][j][l] = qidx;
                if (cfg.provision_ksob_qps) {
                    const uint32_t ksob_src_qpn = 2000u + i * kG2MaxNics + src_nic;
                    const uint32_t ksob_dst_qpn = 2000u + j * kG2MaxNics + dst_nic;
                    int kqidx = -1;
                    if (!roce_cards_[i]->init_synthetic_port_qp_for_test(
                            module_ids_[i], src_nic, kG2DefaultWqDepth, kG2DefaultCqDepth,
                            ksob_src_qpn, ksob_dst_qpn, DirectRoceCard::SyntheticDoorbellFn{},
                            &kqidx, err_msg)) {
                        shutdown();
                        return false;
                    }
                    ksob_peer_qps_[i][j][l] = kqidx;
                }
            }
        }
    }
    ksob_qps_ready_ = cfg.provision_ksob_qps;

    backend_ = RoceBackendKind::DirectHblRoce;
    fallback_reason_.clear();
    return true;
}

uint32_t RoceOrShmCollective::peer_hw_nic(uint32_t src_rank,
                                          uint32_t dst_rank,
                                          uint32_t link_idx) const noexcept {
    if (src_rank >= world_size_ || dst_rank >= world_size_ || link_idx >= kG2LinksPerPeer) {
        return kG2InvalidNic;
    }
    return peer_nics_[src_rank][dst_rank][link_idx];
}

uint32_t RoceOrShmCollective::peer_local_qpn(uint32_t src_rank,
                                             uint32_t dst_rank,
                                             uint32_t link_idx) const noexcept {
    if (src_rank >= roce_cards_.size() || !roce_cards_[src_rank] ||
        dst_rank >= world_size_ || link_idx >= kG2LinksPerPeer) {
        return 0u;
    }
    const DirectRoceQpState* qs = roce_cards_[src_rank]->qp_state(peer_qps_[src_rank][dst_rank][link_idx]);
    return qs ? qs->qp_num : 0u;
}

int RoceOrShmCollective::peer_ksob_qp_idx(uint32_t src_rank,
                                          uint32_t dst_rank,
                                          uint32_t link_idx) const noexcept {
    if (!ksob_qps_ready_ || src_rank >= world_size_ || dst_rank >= world_size_ ||
        link_idx >= kG2LinksPerPeer) {
        return -1;
    }
    return ksob_peer_qps_[src_rank][dst_rank][link_idx];
}

uint32_t RoceOrShmCollective::peer_ksob_local_qpn(uint32_t src_rank,
                                                  uint32_t dst_rank,
                                                  uint32_t link_idx) const noexcept {
    const DirectRoceQpState* qs = peer_ksob_qp_state(src_rank, dst_rank, link_idx);
    return qs ? qs->qp_num : 0u;
}

const DirectRoceQpState* RoceOrShmCollective::peer_ksob_qp_state(uint32_t src_rank,
                                                                 uint32_t dst_rank,
                                                                 uint32_t link_idx) const noexcept {
    const int kqidx = peer_ksob_qp_idx(src_rank, dst_rank, link_idx);
    if (kqidx < 0 || src_rank >= roce_cards_.size() || !roce_cards_[src_rank]) {
        return nullptr;
    }
    return roce_cards_[src_rank]->qp_state(kqidx);
}

DeterministicArAlgorithm RoceOrShmCollective::select_deterministic_algo(
    size_t bytes) const noexcept {
    return resolve_deterministic_ar_algo(
        deterministic_algo_, world_size_, bytes, scatter_gather_min_bytes_, rx_slot_bytes_);
}

bool RoceOrShmCollective::is_va_in_card_sram(uint32_t rank,
                                             uint64_t va,
                                             size_t bytes) const noexcept {
    if (rank >= world_size_ || bytes == 0u) return false;
    uint64_t sram_lo = 0ULL;
    uint64_t sram_sz = 0ULL;
    if (synthetic_mode_) {
        sram_lo = synth_sram_lo_[rank];
        sram_sz = synth_sram_sz_[rank];
    } else if (rank < cards_.size() && cards_[rank]) {
        sram_lo = cards_[rank]->sram_base_addr();
        sram_sz = cards_[rank]->sram_size_bytes();
    }
    if (sram_lo == 0ULL || sram_sz == 0ULL) return false;
    const uint64_t sram_hi = (sram_lo <= std::numeric_limits<uint64_t>::max() - sram_sz)
        ? (sram_lo + sram_sz)
        : std::numeric_limits<uint64_t>::max();
    const uint64_t b64 = static_cast<uint64_t>(bytes);
    const uint64_t va_hi = (va <= std::numeric_limits<uint64_t>::max() - b64)
        ? (va + b64)
        : std::numeric_limits<uint64_t>::max();
    return (va < sram_hi) && (va_hi > sram_lo);
}

bool RoceOrShmCollective::post_and_ring_striped(uint32_t src_rank,
                                                uint32_t dst_rank,
                                                uint64_t src_hbm_va,
                                                uint64_t dst_hbm_va,
                                                const RdmaStripedPlan& plan,
                                                uint8_t seq7,
                                                uint8_t phase_byte,
                                                SteadyTimePoint phase_deadline,
                                                std::string* err_msg) {
    DirectRoceCard* sc = roce_cards_[src_rank];
    int qidxs[kG2LinksPerPeer]{};
    for (uint32_t l = 0u; l < plan.used_links; ++l) {
        const int qidx = peer_qps_[src_rank][dst_rank][l];
        const uint32_t off = plan.stripes[l].offset_bytes;
        const uint32_t len = plan.stripes[l].length_bytes;
        const uint32_t tag = g2_encode_det_cqe_tag(
            seq7, static_cast<uint8_t>(src_rank), phase_byte, static_cast<uint8_t>(l));
        // Strictly plain RDMA WRITE (`reduction_cfg = 0u`): zero unordered HW BF16 ADD!
        // Doorbell rung strictly via host BAR MMIO `USER_FIFO` (never QMAN MSG_LONG).
        if (!sc->post_rdma_write(qidx,
                                 src_hbm_va + off,
                                 dst_hbm_va + off,
                                 len,
                                 /*reduction_cfg=*/0u,
                                 G2NicCmplMode::kCqUsr,
                                 0u, 0u,
                                 tag,
                                 true,
                                 err_msg)) {
            return false;
        }
        qidxs[l] = qidx;
    }
    return sc->ring_doorbell_batch(qidxs, plan.used_links, remaining_phase_ms(phase_deadline), err_msg);
}

bool RoceOrShmCollective::poll_link_checked(uint32_t rank,
                                            uint32_t peer,
                                            uint32_t link_idx,
                                            uint32_t expected_req,
                                            uint32_t expected_res,
                                            uint8_t seq7,
                                            uint8_t phase_byte,
                                            SteadyTimePoint phase_deadline,
                                            std::string* err_msg) {
    if (expected_req == 0u && expected_res == 0u) return true;
    DirectRoceCard* my_rc = roce_cards_[rank];
    const uint32_t nic = peer_nics_[rank][peer][link_idx];
    const DirectRoceQpState* qs = my_rc->qp_state(peer_qps_[rank][peer][link_idx]);
    // Fail closed if local QP metadata is missing or qp_num == 0 (verified).
    if (!qs || qs->qp_num == 0u) {
        if (err_msg) {
            *err_msg = "Invalid/zero local qp_num on nic=" + std::to_string(nic) +
                       " peer=" + std::to_string(peer) + " link=" + std::to_string(link_idx);
        }
        return false;
    }
    G2NicCqeCheckSpec spec{};
    spec.expected_req_cqes = expected_req;
    spec.expected_res_cqes = expected_res;
    spec.check_qpn         = true;
    spec.expected_qpn      = qs->qp_num;
    spec.check_res_tag     = (expected_res > 0u);
    spec.expected_res_tag  = g2_encode_det_cqe_tag(
        seq7, static_cast<uint8_t>(peer), phase_byte, static_cast<uint8_t>(link_idx));
    spec.res_tag_mask      = 0x7FFFFFFFu;

    uint32_t got_req = 0u;
    uint32_t got_res = 0u;
    const bool ok = my_rc->poll_cq_spin_checked(
        nic, spec, remaining_phase_ms(phase_deadline), &got_req, &got_res, err_msg);
    if (!ok || got_req != expected_req || got_res != expected_res) {
        if (ok && err_msg) {
            *err_msg = "CQE req/res split mismatch on nic=" + std::to_string(nic);
        }
        return false;
    }
    return true;
}

bool RoceOrShmCollective::invoke_copy_safe(uint32_t rank,
                                           uint64_t dst_va,
                                           uint64_t src_va,
                                           uint32_t bytes,
                                           std::string* err_msg) noexcept {
    try {
        return det_self_copy_fn_(rank, dst_va, src_va, bytes, err_msg);
    } catch (const std::exception& e) {
        if (err_msg) *err_msg = std::string("DeterministicDeviceCopyFn threw: ") + e.what();
        return false;
    } catch (...) {
        if (err_msg) *err_msg = "DeterministicDeviceCopyFn threw unknown exception";
        return false;
    }
}

bool RoceOrShmCollective::invoke_reduce_safe(const DeterministicDeviceReduceFn& fn,
                                             const DeterministicReduceDesc& desc,
                                             std::string* err_msg) noexcept {
    try {
        return fn(desc, err_msg);
    } catch (const std::exception& e) {
        if (err_msg) *err_msg = std::string("DeterministicDeviceReduceFn threw: ") + e.what();
        return false;
    } catch (...) {
        if (err_msg) *err_msg = "DeterministicDeviceReduceFn threw unknown exception";
        return false;
    }
}

bool RoceOrShmCollective::invoke_wait_safe(const DeterministicDeviceWaitFn* wait_fn,
                                           uint32_t rank,
                                           SteadyTimePoint phase_deadline,
                                           std::string* err_msg) noexcept {
    return invoke_wait_safe_with_contract(
        wait_fn, rank, phase_deadline, det_hooks_synchronous_, err_msg);
}

bool RoceOrShmCollective::invoke_wait_safe_with_contract(
    const DeterministicDeviceWaitFn* wait_fn,
    uint32_t rank,
    SteadyTimePoint phase_deadline,
    bool hooks_synchronous,
    std::string* err_msg) noexcept {
    if (!wait_fn || !(*wait_fn)) {
        return hooks_synchronous;
    }
    try {
        return (*wait_fn)(rank, remaining_phase_ms(phase_deadline), err_msg);
    } catch (const std::exception& e) {
        if (err_msg) *err_msg = std::string("DeterministicDeviceWaitFn threw: ") + e.what();
        return false;
    } catch (...) {
        if (err_msg) *err_msg = "DeterministicDeviceWaitFn threw unknown exception";
        return false;
    }
}

bool RoceOrShmCollective::det_barrier_all_ok(uint32_t rank,
                                             bool local_ok,
                                             uint64_t phase_fingerprint,
                                             SteadyTimePoint deadline,
                                             bool latch_poison_on_fail,
                                             std::string* err_msg) noexcept {
    // Index cache-line isolated `det_slots_` by `roce_bar_.generation() & 1ULL`: every rank
    // entering this barrier observes the exact same generation `g`, and no rank can enter
    // `g + 2` until every rank completes `g + 1` (after reading `g`).
    const uint32_t slot = static_cast<uint32_t>(roce_bar_.generation() & 1ULL);
    det_slots_[slot][rank].flags_word.store(phase_fingerprint, std::memory_order_release);
    det_slots_[slot][rank].ok.store(local_ok ? 1u : 0u, std::memory_order_release);
    if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(deadline))) {
        // Barrier abort bit is atomically latched in `roce_bar_`; all ranks return false unanimously.
        det_poisoned_.store(true, std::memory_order_release);
        if (err_msg && err_msg->empty()) {
            *err_msg = "Timed out at deterministic cross-rank barrier (collective poisoned)";
        }
        return false;
    }
    bool all_ok = true;
    const uint64_t ref_fp = det_slots_[slot][0].flags_word.load(std::memory_order_acquire);
    for (uint32_t r = 0u; r < world_size_; ++r) {
        if (det_slots_[slot][r].ok.load(std::memory_order_acquire) == 0u) {
            all_ok = false;
        }
        if (det_slots_[slot][r].flags_word.load(std::memory_order_acquire) != ref_fp) {
            all_ok = false;
            if (err_msg && err_msg->empty()) {
                *err_msg = "Cross-rank phase fingerprint mismatch at deterministic barrier";
            }
        }
    }
    if (!all_ok && latch_poison_on_fail) {
        det_poisoned_.store(true, std::memory_order_release);
    }
    return all_ok;
}

bool RoceOrShmCollective::det_chunk_direct_mesh(uint32_t rank,
                                                uint64_t src_va,
                                                uint64_t dst_va,
                                                uint64_t residual_va,
                                                size_t global_elem_off,
                                                size_t chunk_elems,
                                                const DeterministicDeviceReduceFn& reduce_fn,
                                                const DeterministicDeviceWaitFn* wait_fn,
                                                double timeout_ms,
                                                std::string* err_msg) {
    return det_chunk_direct_mesh_elems(rank, src_va, dst_va, residual_va,
                                       global_elem_off, chunk_elems, sizeof(uint16_t),
                                       stage_local_self_slot_,
                                       det_hooks_synchronous_,
                                       reduce_fn, wait_fn, timeout_ms, err_msg);
}

bool RoceOrShmCollective::det_chunk_direct_mesh_elems(
    uint32_t rank,
    uint64_t src_va,
    uint64_t dst_va,
    uint64_t residual_va,
    size_t global_elem_off,
    size_t chunk_elems,
    size_t elem_bytes,
    bool stage_self_slot,
    bool hooks_synchronous,
    const DeterministicDeviceReduceFn& reduce_fn,
    const DeterministicDeviceWaitFn* wait_fn,
    double timeout_ms,
    std::string* err_msg) {
    DeterministicElemSpan span{};
    if (!checked_deterministic_elem_span(global_elem_off, chunk_elems, elem_bytes, &span) ||
        span.byte_count == 0u) {
        if (err_msg) *err_msg = "Invalid deterministic element span";
        return false;
    }
    const uint32_t chunk_bytes = span.byte_count;
    static const uint32_t single_link_bytes = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_ROCE_SINGLE_LINK_BYTES");
        if (v == nullptr || v[0] == '\0') return 262144u;
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        return (end != v && *end == '\0' && n <= 0xFFFFFFFFull) ? static_cast<uint32_t>(n) : 262144u;
    }();
    const uint32_t eff_links = (single_link_bytes > 0u && chunk_bytes < single_link_bytes)
        ? std::min(active_links_per_peer_, 1u)
        : active_links_per_peer_;
    const RdmaStripedPlan plan = compute_rdma_striped_plan(chunk_bytes, eff_links);

    // Entry consensus barrier (for chunk 0) or prior chunk's exit barrier (for chunk k >= 1)
    // already synchronized all ranks at an identical `roce_bar_.generation()` and unanimously
    // verified `src_va != 0`, `dst_va != 0`, `!src_in_sram`, matching `numel`/`algo`/hooks.
    // Reusing that barrier avoids 90 redundant 4-thread spin barriers per token.
    const uint8_t seq7 = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    DirectRoceCard* my_rc = roce_cards_[rank];

    bool ok = (src_va != 0ULL && dst_va != 0ULL && !is_va_in_card_sram(rank, src_va, chunk_bytes));
    if (!ok && err_msg && err_msg->empty()) {
        *err_msg = "Deterministic DirectFullMesh requires valid HBM src_va and non-zero dst_va";
    }

    // Stage 1: Post ALL `(W-1) * L` plain RDMA WRITE WQEs (`reduction_cfg == 0`), then execute
    // ONE shared `_mm_sfence()` + back-to-back UMR doorbell burst across all active peer links.
    int batch_qps[kG2MaxNics]{};
    uint32_t poll_nics[kG2MaxNics]{};
    G2NicCqeCheckSpec poll_specs[kG2MaxNics]{};
    size_t n_links = 0u;
    for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
        if (peer == rank) continue;
        const uint64_t peer_rx = roce_peer_rx_va(peer, rank);
        for (uint32_t l = 0u; l < plan.used_links; ++l) {
            const int qidx = peer_qps_[rank][peer][l];
            const uint32_t nic = peer_nics_[rank][peer][l];
            const DirectRoceQpState* qs = my_rc->qp_state(qidx);
            if (!qs || qs->qp_num == 0u) {
                if (err_msg) {
                    *err_msg = "Invalid/zero local qp_num on nic=" + std::to_string(nic) +
                               " peer=" + std::to_string(peer) + " link=" + std::to_string(l);
                }
                ok = false;
                break;
            }
            const uint32_t off = plan.stripes[l].offset_bytes;
            const uint32_t len = plan.stripes[l].length_bytes;
            const uint32_t tx_tag = g2_encode_det_cqe_tag(
                seq7, static_cast<uint8_t>(rank), kG2DetPhaseDirectMesh, static_cast<uint8_t>(l));
            if (!my_rc->post_rdma_write(qidx, src_va + off, peer_rx + off, len,
                                        /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                        0u, 0u, tx_tag, true, err_msg)) {
                ok = false;
                break;
            }
            batch_qps[n_links] = qidx;
            poll_nics[n_links] = nic;
            G2NicCqeCheckSpec& sp = poll_specs[n_links];
            sp.expected_req_cqes = 1u;
            sp.expected_res_cqes = 1u;
            sp.check_qpn         = true;
            sp.expected_qpn      = qs->qp_num;
            sp.check_res_tag     = true;
            sp.expected_res_tag  = g2_encode_det_cqe_tag(
                seq7, static_cast<uint8_t>(peer), kG2DetPhaseDirectMesh, static_cast<uint8_t>(l));
            sp.res_tag_mask      = 0x7FFFFFFFu;
            ++n_links;
        }
    }

    const auto xfer_deadline = make_phase_deadline(timeout_ms);
    if (ok && n_links > 0u) {
        ok = my_rc->ring_doorbell_batch(batch_qps, n_links, timeout_ms, err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }

    // Optional self-copy overlapped while peer RDMA frames traverse the wire; waited below before reduce.
    bool launched_self_copy = false;
    if (ok && stage_self_slot) {
        ok = invoke_copy_safe(rank, roce_peer_rx_va(rank, rank), src_va, chunk_bytes, err_msg);
        launched_self_copy = ok;
    }

    // Stage 2: Single-deadline round-robin non-HoL checked CQ poll across all `(W-1) * L` links.
    if (ok && n_links > 0u) {
        ok = my_rc->poll_cq_batch_spin_checked(
            poll_nics, poll_specs, n_links, remaining_phase_ms(xfer_deadline), err_msg);
        if (!ok) {
            // Drain any remaining already-landed CQEs on this rank; exit barrier latches poison (verified).
            (void)drain_rank_cqs_nonblocking(rank);
        }
    }

    // Wait for overlapped async self-copy completion before local TPC reduce (and also drain an
    // already-launched local self-copy on CQE poll failure so avoidable writes quiesce; review N-b).
    const bool need_red_deadline = launched_self_copy || (wait_fn != nullptr && static_cast<bool>(*wait_fn));
    const SteadyTimePoint red_deadline = need_red_deadline ? make_phase_deadline(timeout_ms) : SteadyTimePoint{};
    if (launched_self_copy) {
        std::string copy_wait_err;
        if (!invoke_wait_safe_with_contract(
                wait_fn, rank, red_deadline, hooks_synchronous,
                ok ? err_msg : &copy_wait_err)) {
            ok = false;
        }
    }

    // Stage 3: Local canonical fixed-order [0..W-1] FP32 RNE -> BF16 reduction + completion wait.
    if (ok) {
        DeterministicReduceDesc desc{};
        desc.world_size           = world_size_;
        desc.local_rank           = rank;
        desc.numel                = chunk_elems;
        desc.global_elem_offset   = global_elem_off;
        desc.dst_hbm_va           = dst_va;
        desc.rx_scratch_base_va   = rx_scratch_[rank].dev_va;
        desc.rx_slot_stride_bytes = rx_slot_bytes_;
        desc.self_copied_to_slot  = stage_self_slot;
        desc.fuse_residual_add    = (residual_va != 0ULL);
        desc.residual_hbm_va      = residual_va;
        desc.algorithm            = DeterministicArAlgorithm::DirectFullMesh;
        desc.elem_bytes           = elem_bytes;
        for (uint32_t s = 0u; s < world_size_; ++s) {
            desc.slot_hbm_vas[s] = (s == rank && !stage_self_slot)
                ? src_va
                : roce_peer_rx_va(rank, s);
        }
        ok = invoke_reduce_safe(reduce_fn, desc, err_msg);
        if (ok) {
            ok = hooks_synchronous
                ? invoke_wait_safe_with_contract(wait_fn, rank, red_deadline, hooks_synchronous, err_msg)
                : invoke_wait_safe(wait_fn, rank, red_deadline, err_msg);
        }
    }

    // Stage 4: Exit barrier protects `rx_scratch_` against reuse; any failure latches `det_poisoned_`.
    const uint64_t fp_exit = make_chunk_phase_fp(
        DeterministicArAlgorithm::DirectFullMesh, 0x02u, global_elem_off, chunk_elems);
    if (!det_barrier_all_ok(rank, ok, fp_exit, make_phase_deadline(timeout_ms), true, err_msg)) {
        if (ok && err_msg && err_msg->empty()) {
            *err_msg = "Peer rank failed during DirectFullMesh deterministic AllReduce";
        }
        return false;
    }
    return true;
}

bool RoceOrShmCollective::det_chunk_scatter_gather(uint32_t rank,
                                                   uint64_t src_va,
                                                   uint64_t dst_va,
                                                   uint64_t residual_va,
                                                   const uint64_t* all_dst_vas_opt,
                                                   size_t global_elem_off,
                                                   size_t chunk_elems,
                                                   const DeterministicDeviceReduceFn& reduce_fn,
                                                   const DeterministicDeviceWaitFn* wait_fn,
                                                   double timeout_ms,
                                                   std::string* err_msg) {
    return det_chunk_scatter_gather_elems(
        rank, src_va, dst_va, residual_va, all_dst_vas_opt, global_elem_off, chunk_elems,
        sizeof(uint16_t), stage_local_self_slot_, false, reduce_fn, wait_fn, timeout_ms, err_msg);
}

bool RoceOrShmCollective::det_chunk_scatter_gather_elems(uint32_t rank,
                                                         uint64_t src_va,
                                                         uint64_t dst_va,
                                                         uint64_t residual_va,
                                                         const uint64_t* all_dst_vas_opt,
                                                         size_t global_elem_off,
                                                         size_t chunk_elems,
                                                         size_t elem_bytes,
                                                         bool stage_self_slot,
                                                         bool hooks_synchronous,
                                                         const DeterministicDeviceReduceFn& reduce_fn,
                                                         const DeterministicDeviceWaitFn* wait_fn,
                                                         double timeout_ms,
                                                         std::string* err_msg) {
    std::array<DeterministicArShard, ge::kMaxWorldSize> shards{};
    const size_t max_shard_elems = compute_deterministic_ar_shards(
        world_size_, chunk_elems, shards, kG2DetShardAlignElems);
    const size_t chunk_bytes = chunk_elems * elem_bytes;
    const size_t max_shard_bytes = max_shard_elems * elem_bytes;
    const uint32_t L = active_links_per_peer_;
    DirectRoceCard* my_rc = roce_cards_[rank];

    // Entry consensus barrier already exchanged and verified `all_dst_vas_opt` (or `pub_dsts`),
    // `src_va != 0`, `dst_va != 0`, `!src_in_sram`, and `!any_dst_in_sram`. Prior chunk's exit
    // barrier synchronized all ranks for `global_elem_off > 0`.
    const uint64_t my_dst_va = all_dst_vas_opt ? all_dst_vas_opt[rank] : dst_va;
    bool ok = (all_dst_vas_opt != nullptr && src_va != 0ULL && my_dst_va != 0ULL &&
               max_shard_bytes <= rx_slot_bytes_ &&
               max_shard_bytes <= std::numeric_limits<uint32_t>::max() &&
               !is_va_in_card_sram(rank, src_va, chunk_bytes) &&
               !is_va_in_card_sram(rank, my_dst_va, chunk_bytes));
    if (!ok && err_msg && err_msg->empty()) {
        *err_msg = "FullMeshScatterGather requires HBM src_va/dst_va and max_shard_bytes <= rx_slot_bytes";
    }
    uint64_t peer_dst[ge::kMaxWorldSize]{};
    if (ok) {
        for (uint32_t p = 0u; p < world_size_; ++p) {
            peer_dst[p] = all_dst_vas_opt[p];
            if (peer_dst[p] == 0ULL) {
                ok = false;
                if (err_msg && err_msg->empty()) {
                    *err_msg = "FullMeshScatterGather peer dst_va null across ranks";
                }
                break;
            }
        }
    }

    // Phase 1: 1-hop direct Reduce-Scatter plain RDMA WRITE of disjoint `shards[peer]`.
    static const uint32_t single_link_bytes = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_ROCE_SINGLE_LINK_BYTES");
        if (v == nullptr || v[0] == '\0') return 262144u;
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        return (end != v && *end == '\0' && n <= 0xFFFFFFFFull) ? static_cast<uint32_t>(n) : 262144u;
    }();
    const auto eff_links_for = [&](uint32_t b) noexcept -> uint32_t {
        return (single_link_bytes > 0u && b < single_link_bytes) ? std::min(L, 1u) : L;
    };
    const uint8_t seq7_rs = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    const uint32_t my_shard_bytes = static_cast<uint32_t>(shards[rank].byte_count(elem_bytes));
    const RdmaStripedPlan my_shard_plan = compute_rdma_striped_plan(my_shard_bytes, eff_links_for(my_shard_bytes));

    int rs_qps[kG2MaxNics]{};
    size_t n_rs_tx = 0u;
    uint32_t rs_nics[kG2MaxNics]{};
    G2NicCqeCheckSpec rs_specs[kG2MaxNics]{};
    size_t n_rs_poll = 0u;

    for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
        if (peer == rank) continue;
        const uint32_t tx_bytes = static_cast<uint32_t>(shards[peer].byte_count(elem_bytes));
        const RdmaStripedPlan tx_plan = compute_rdma_striped_plan(tx_bytes, eff_links_for(tx_bytes));
        const uint64_t peer_rx = roce_peer_rx_va(peer, rank);
        const uint64_t tx_base = src_va + shards[peer].byte_offset(elem_bytes);
        for (uint32_t l = 0u; l < tx_plan.used_links; ++l) {
            const int qidx = peer_qps_[rank][peer][l];
            const uint32_t tag = g2_encode_det_cqe_tag(
                seq7_rs, static_cast<uint8_t>(rank), kG2DetPhaseScatter, static_cast<uint8_t>(l));
            if (!my_rc->post_rdma_write(qidx,
                                        tx_base + tx_plan.stripes[l].offset_bytes,
                                        peer_rx + tx_plan.stripes[l].offset_bytes,
                                        tx_plan.stripes[l].length_bytes,
                                        /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                        0u, 0u, tag, true, err_msg)) {
                ok = false;
                break;
            }
            rs_qps[n_rs_tx++] = qidx;
        }
        const uint32_t max_l = std::max(tx_plan.used_links, my_shard_plan.used_links);
        for (uint32_t l = 0u; l < max_l && ok; ++l) {
            const uint32_t exp_req = (l < tx_plan.used_links) ? 1u : 0u;
            const uint32_t exp_res = (l < my_shard_plan.used_links) ? 1u : 0u;
            if (exp_req == 0u && exp_res == 0u) continue;
            const uint32_t nic = peer_nics_[rank][peer][l];
            const DirectRoceQpState* qs = my_rc->qp_state(peer_qps_[rank][peer][l]);
            if (!qs || qs->qp_num == 0u) {
                if (err_msg) {
                    *err_msg = "Invalid/zero local qp_num on nic=" + std::to_string(nic) +
                               " peer=" + std::to_string(peer) + " link=" + std::to_string(l);
                }
                ok = false;
                break;
            }
            rs_nics[n_rs_poll] = nic;
            G2NicCqeCheckSpec& sp = rs_specs[n_rs_poll];
            sp.expected_req_cqes = exp_req;
            sp.expected_res_cqes = exp_res;
            sp.check_qpn         = true;
            sp.expected_qpn      = qs->qp_num;
            sp.check_res_tag     = (exp_res > 0u);
            sp.expected_res_tag  = g2_encode_det_cqe_tag(
                seq7_rs, static_cast<uint8_t>(peer), kG2DetPhaseScatter, static_cast<uint8_t>(l));
            sp.res_tag_mask      = 0x7FFFFFFFu;
            ++n_rs_poll;
        }
    }

    const auto rs_deadline = make_phase_deadline(timeout_ms);
    if (ok && n_rs_tx > 0u) {
        ok = my_rc->ring_doorbell_batch(rs_qps, n_rs_tx, timeout_ms, err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }

    bool launched_self_copy = false;
    if (ok && stage_self_slot && my_shard_bytes > 0u) {
        ok = invoke_copy_safe(rank,
                              roce_peer_rx_va(rank, rank),
                              src_va + shards[rank].byte_offset(elem_bytes),
                              my_shard_bytes,
                              err_msg);
        launched_self_copy = ok;
    }

    if (ok && n_rs_poll > 0u) {
        ok = my_rc->poll_cq_batch_spin_checked(
            rs_nics, rs_specs, n_rs_poll, remaining_phase_ms(rs_deadline), err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }

    // Drain an already-launched local self-copy even if CQE poll failed.
    const bool need_red_deadline = launched_self_copy || (wait_fn != nullptr && static_cast<bool>(*wait_fn));
    const SteadyTimePoint red_deadline = need_red_deadline ? make_phase_deadline(timeout_ms) : SteadyTimePoint{};
    if (launched_self_copy) {
        std::string copy_wait_err;
        if (!invoke_wait_safe(wait_fn, rank, red_deadline, ok ? err_msg : &copy_wait_err)) {
            ok = false;
        }
    }

    // Phase 2: Local canonical fixed-order [0..W-1] FP32 RNE reduction of `shards[rank]` ONLY,
    // followed immediately by device completion wait BEFORE Barrier 2 / Phase 3 AllGather!
    if (ok && shards[rank].elem_count > 0u) {
        DeterministicReduceDesc desc{};
        desc.world_size           = world_size_;
        desc.local_rank           = rank;
        desc.numel                = shards[rank].elem_count;
        desc.global_elem_offset   = global_elem_off + shards[rank].elem_offset;
        desc.dst_hbm_va           = my_dst_va + shards[rank].byte_offset(elem_bytes);
        desc.rx_scratch_base_va   = rx_scratch_[rank].dev_va;
        desc.rx_slot_stride_bytes = rx_slot_bytes_;
        desc.self_copied_to_slot  = stage_self_slot;
        desc.fuse_residual_add    = (residual_va != 0ULL);
        desc.residual_hbm_va      = (residual_va != 0ULL)
            ? (residual_va + shards[rank].byte_offset(elem_bytes))
            : 0ULL;
        desc.elem_bytes           = elem_bytes;
        desc.algorithm            = DeterministicArAlgorithm::FullMeshScatterGather;
        for (uint32_t s = 0u; s < world_size_; ++s) {
            desc.slot_hbm_vas[s] = (s == rank && !stage_self_slot)
                ? (src_va + shards[rank].byte_offset(elem_bytes))
                : roce_peer_rx_va(rank, s);
        }
        ok = invoke_reduce_safe(reduce_fn, desc, err_msg);
        if (ok) {
            ok = hooks_synchronous
                ? invoke_wait_safe_with_contract(wait_fn, rank, red_deadline, hooks_synchronous, err_msg)
                : invoke_wait_safe(wait_fn, rank, red_deadline, err_msg);
        }
    }

    // Barrier 2: ensures every peer finished Phase 1 reads of `src_va` (safe for in-place
    // `dst_va == src_va`!) AND finished Phase 2 TPC reduce before Phase 3 AllGather reads `dst`.
    const uint64_t fp_mid = make_chunk_phase_fp(
        DeterministicArAlgorithm::FullMeshScatterGather, 0x02u, global_elem_off, chunk_elems);
    if (!det_barrier_all_ok(rank, ok, fp_mid, make_phase_deadline(timeout_ms), true, err_msg)) {
        if (ok && err_msg && err_msg->empty()) {
            *err_msg = "Peer rank failed during FullMeshScatterGather reduce-scatter phase";
        }
        return false;
    }

    // Phase 3: 1-hop direct AllGather plain RDMA WRITE of reduced `shards[rank]` to every peer's dst.
    const uint8_t seq7_ag = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    int ag_qps[kG2MaxNics]{};
    size_t n_ag_tx = 0u;
    uint32_t ag_nics[kG2MaxNics]{};
    G2NicCqeCheckSpec ag_specs[kG2MaxNics]{};
    size_t n_ag_poll = 0u;

    const uint64_t my_off = shards[rank].byte_offset(elem_bytes);
    for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
        if (peer == rank) continue;
        if (my_shard_bytes > 0u) {
            for (uint32_t l = 0u; l < my_shard_plan.used_links; ++l) {
                const int qidx = peer_qps_[rank][peer][l];
                const uint32_t tag = g2_encode_det_cqe_tag(
                    seq7_ag, static_cast<uint8_t>(rank), kG2DetPhaseAllGather, static_cast<uint8_t>(l));
                if (!my_rc->post_rdma_write(qidx,
                                            my_dst_va + my_off + my_shard_plan.stripes[l].offset_bytes,
                                            peer_dst[peer] + my_off + my_shard_plan.stripes[l].offset_bytes,
                                            my_shard_plan.stripes[l].length_bytes,
                                            /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                            0u, 0u, tag, true, err_msg)) {
                    ok = false;
                    break;
                }
                ag_qps[n_ag_tx++] = qidx;
            }
        }
        const uint32_t tx_links = my_shard_plan.used_links;
        const uint32_t rx_bytes = static_cast<uint32_t>(shards[peer].byte_count(elem_bytes));
        const uint32_t rx_links = compute_rdma_striped_plan(rx_bytes, eff_links_for(rx_bytes)).used_links;
        const uint32_t max_l = std::max(tx_links, rx_links);
        for (uint32_t l = 0u; l < max_l && ok; ++l) {
            const uint32_t exp_req = (l < tx_links) ? 1u : 0u;
            const uint32_t exp_res = (l < rx_links) ? 1u : 0u;
            if (exp_req == 0u && exp_res == 0u) continue;
            const uint32_t nic = peer_nics_[rank][peer][l];
            const DirectRoceQpState* qs = my_rc->qp_state(peer_qps_[rank][peer][l]);
            if (!qs || qs->qp_num == 0u) {
                if (err_msg) {
                    *err_msg = "Invalid/zero local qp_num on nic=" + std::to_string(nic) +
                               " peer=" + std::to_string(peer) + " link=" + std::to_string(l);
                }
                ok = false;
                break;
            }
            ag_nics[n_ag_poll] = nic;
            G2NicCqeCheckSpec& sp = ag_specs[n_ag_poll];
            sp.expected_req_cqes = exp_req;
            sp.expected_res_cqes = exp_res;
            sp.check_qpn         = true;
            sp.expected_qpn      = qs->qp_num;
            sp.check_res_tag     = (exp_res > 0u);
            sp.expected_res_tag  = g2_encode_det_cqe_tag(
                seq7_ag, static_cast<uint8_t>(peer), kG2DetPhaseAllGather, static_cast<uint8_t>(l));
            sp.res_tag_mask      = 0x7FFFFFFFu;
            ++n_ag_poll;
        }
    }

    const auto ag_deadline = make_phase_deadline(timeout_ms);
    if (ok && n_ag_tx > 0u) {
        ok = my_rc->ring_doorbell_batch(ag_qps, n_ag_tx, timeout_ms, err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }
    if (ok && n_ag_poll > 0u) {
        ok = my_rc->poll_cq_batch_spin_checked(
            ag_nics, ag_specs, n_ag_poll, remaining_phase_ms(ag_deadline), err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }

    const uint64_t fp_exit = make_chunk_phase_fp(
        DeterministicArAlgorithm::FullMeshScatterGather, 0x03u, global_elem_off, chunk_elems);
    if (!det_barrier_all_ok(rank, ok, fp_exit, make_phase_deadline(timeout_ms), true, err_msg)) {
        if (ok && err_msg && err_msg->empty()) {
            *err_msg = "Peer rank failed during FullMeshScatterGather allgather phase";
        }
        return false;
    }
    return true;
}

bool RoceOrShmCollective::det_chunk_recursive_doubling(uint32_t rank,
                                                       uint64_t src_va,
                                                       uint64_t dst_va,
                                                       uint64_t residual_va,
                                                       size_t global_elem_off,
                                                       size_t chunk_elems,
                                                       const DeterministicDeviceReduceFn& reduce_fn,
                                                       const DeterministicDeviceWaitFn* wait_fn,
                                                       double timeout_ms,
                                                       std::string* err_msg) {
    const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_elems * sizeof(uint16_t));
    const RdmaStripedPlan plan = compute_rdma_striped_plan(chunk_bytes, active_links_per_peer_);

    // Entry consensus / previous chunk exit barrier already synchronized all ranks and checked args.
    const uint8_t seq7 = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    bool ok = (src_va != 0ULL && dst_va != 0ULL &&
               is_power_of_two_u32(world_size_) &&
               !is_va_in_card_sram(rank, src_va, chunk_bytes));
    if (!ok && err_msg && err_msg->empty()) {
        *err_msg = "RecursiveDoublingStaged requires power-of-2 world_size and valid HBM src_va";
    }
    if (ok && stage_local_self_slot_) {
        const auto cp_deadline = make_phase_deadline(timeout_ms);
        ok = invoke_copy_safe(rank, roce_peer_rx_va(rank, rank), src_va, chunk_bytes, err_msg);
        // MUST wait for self-copy completion BEFORE step 0 RDMA reads `rx_slot[rank]` (verified)!
        if (ok) {
            ok = invoke_wait_safe(wait_fn, rank, cp_deadline, err_msg);
        }
    }

    uint32_t step = 0u;
    for (uint32_t stride = 1u; stride < world_size_ && ok; stride <<= 1u, ++step) {
        const auto step_deadline = make_phase_deadline(timeout_ms);
        const uint8_t phase_byte = static_cast<uint8_t>(kG2DetPhaseRecDoubleBase + step);
        const uint32_t peer = rank ^ stride;
        const uint32_t base = rank & ~(stride - 1u);
        for (uint32_t j = 0u; j < stride && ok; ++j) {
            const uint32_t orig = base + j;
            const uint64_t tx_src = (orig == rank && !stage_local_self_slot_)
                ? src_va
                : roce_peer_rx_va(rank, orig);
            ok = post_and_ring_striped(rank, peer, tx_src, roce_peer_rx_va(peer, orig),
                                       plan, seq7, phase_byte, step_deadline, err_msg);
            if (!ok) (void)drain_rank_cqs_nonblocking(rank);
        }
        for (uint32_t l = 0u; l < plan.used_links && ok; ++l) {
            if (!poll_link_checked(rank, peer, l, stride, stride, seq7,
                                   phase_byte, step_deadline, err_msg)) {
                (void)drain_rank_cqs_nonblocking(rank);
                ok = false;
                break;
            }
        }
    }

    if (ok) {
        const auto red_deadline = make_phase_deadline(timeout_ms);
        DeterministicReduceDesc desc{};
        desc.world_size           = world_size_;
        desc.local_rank           = rank;
        desc.numel                = chunk_elems;
        desc.global_elem_offset   = global_elem_off;
        desc.dst_hbm_va           = dst_va;
        desc.rx_scratch_base_va   = rx_scratch_[rank].dev_va;
        desc.rx_slot_stride_bytes = rx_slot_bytes_;
        desc.self_copied_to_slot  = stage_local_self_slot_;
        desc.fuse_residual_add    = (residual_va != 0ULL);
        desc.residual_hbm_va      = residual_va;
        desc.algorithm            = DeterministicArAlgorithm::RecursiveDoublingStaged;
        for (uint32_t s = 0u; s < world_size_; ++s) {
            desc.slot_hbm_vas[s] = (s == rank && !stage_local_self_slot_)
                ? src_va
                : roce_peer_rx_va(rank, s);
        }
        ok = invoke_reduce_safe(reduce_fn, desc, err_msg);
        if (ok) {
            ok = invoke_wait_safe(wait_fn, rank, red_deadline, err_msg);
        }
    }

    const uint64_t fp_exit = make_chunk_phase_fp(
        DeterministicArAlgorithm::RecursiveDoublingStaged, 0x02u, global_elem_off, chunk_elems);
    if (!det_barrier_all_ok(rank, ok, fp_exit, make_phase_deadline(timeout_ms), true, err_msg)) {
        if (ok && err_msg && err_msg->empty()) {
            *err_msg = "Peer rank failed during RecursiveDoublingStaged deterministic AllReduce";
        }
        return false;
    }
    return true;
}

bool RoceOrShmCollective::det_chunk_ring_allgather(uint32_t rank,
                                                   uint64_t src_va,
                                                   uint64_t dst_va,
                                                   uint64_t residual_va,
                                                   size_t global_elem_off,
                                                   size_t chunk_elems,
                                                   const DeterministicDeviceReduceFn& reduce_fn,
                                                   const DeterministicDeviceWaitFn* wait_fn,
                                                   double timeout_ms,
                                                   std::string* err_msg) {
    const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_elems * sizeof(uint16_t));
    const RdmaStripedPlan plan = compute_rdma_striped_plan(chunk_bytes, active_links_per_peer_);
    const uint32_t next = (rank + 1u) % world_size_;
    const uint32_t prev = (rank + world_size_ - 1u) % world_size_;

    // Entry consensus / previous chunk exit barrier already synchronized all ranks and checked args.
    const uint8_t seq7 = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    bool ok = (src_va != 0ULL && dst_va != 0ULL && !is_va_in_card_sram(rank, src_va, chunk_bytes));
    if (!ok && err_msg && err_msg->empty()) {
        *err_msg = "RingStagedAllGather requires valid HBM src_va and non-zero dst_va";
    }
    if (ok && stage_local_self_slot_) {
        const auto cp_deadline = make_phase_deadline(timeout_ms);
        ok = invoke_copy_safe(rank, roce_peer_rx_va(rank, rank), src_va, chunk_bytes, err_msg);
        // MUST wait for self-copy completion BEFORE step 0 RDMA reads `rx_slot[rank]` (verified)!
        if (ok) {
            ok = invoke_wait_safe(wait_fn, rank, cp_deadline, err_msg);
        }
    }

    for (uint32_t s = 0u; s + 1u < world_size_ && ok; ++s) {
        const auto step_deadline = make_phase_deadline(timeout_ms);
        const uint8_t phase_byte = static_cast<uint8_t>(kG2DetPhaseRingBase + s);
        const uint32_t orig = (rank + world_size_ - s) % world_size_;
        const uint64_t tx_src = (s == 0u && !stage_local_self_slot_)
            ? src_va
            : roce_peer_rx_va(rank, orig);
        ok = post_and_ring_striped(rank, next, tx_src, roce_peer_rx_va(next, orig),
                                   plan, seq7, phase_byte, step_deadline, err_msg);
        if (!ok) {
            (void)drain_rank_cqs_nonblocking(rank);
            break;
        }
        if (world_size_ == 2u) {
            // For W==2, next == prev shares one bidirectional link group (1 req + 1 res CQE).
            for (uint32_t l = 0u; l < plan.used_links; ++l) {
                if (!poll_link_checked(rank, next, l, 1u, 1u, seq7,
                                       phase_byte, step_deadline, err_msg)) {
                    (void)drain_rank_cqs_nonblocking(rank);
                    ok = false;
                    break;
                }
            }
        } else {
            for (uint32_t l = 0u; l < plan.used_links; ++l) {
                if (!poll_link_checked(rank, next, l, 1u, 0u, seq7,
                                       phase_byte, step_deadline, err_msg) ||
                    !poll_link_checked(rank, prev, l, 0u, 1u, seq7,
                                       phase_byte, step_deadline, err_msg)) {
                    (void)drain_rank_cqs_nonblocking(rank);
                    ok = false;
                    break;
                }
            }
        }
    }

    if (ok) {
        const auto red_deadline = make_phase_deadline(timeout_ms);
        DeterministicReduceDesc desc{};
        desc.world_size           = world_size_;
        desc.local_rank           = rank;
        desc.numel                = chunk_elems;
        desc.global_elem_offset   = global_elem_off;
        desc.dst_hbm_va           = dst_va;
        desc.rx_scratch_base_va   = rx_scratch_[rank].dev_va;
        desc.rx_slot_stride_bytes = rx_slot_bytes_;
        desc.self_copied_to_slot  = stage_local_self_slot_;
        desc.fuse_residual_add    = (residual_va != 0ULL);
        desc.residual_hbm_va      = residual_va;
        desc.algorithm            = DeterministicArAlgorithm::RingStagedAllGather;
        for (uint32_t s = 0u; s < world_size_; ++s) {
            desc.slot_hbm_vas[s] = (s == rank && !stage_local_self_slot_)
                ? src_va
                : roce_peer_rx_va(rank, s);
        }
        ok = invoke_reduce_safe(reduce_fn, desc, err_msg);
        if (ok) {
            ok = invoke_wait_safe(wait_fn, rank, red_deadline, err_msg);
        }
    }

    const uint64_t fp_exit = make_chunk_phase_fp(
        DeterministicArAlgorithm::RingStagedAllGather, 0x02u, global_elem_off, chunk_elems);
    if (!det_barrier_all_ok(rank, ok, fp_exit, make_phase_deadline(timeout_ms), true, err_msg)) {
        if (ok && err_msg && err_msg->empty()) {
            *err_msg = "Peer rank failed during RingStagedAllGather deterministic AllReduce";
        }
        return false;
    }
    return true;
}

bool RoceOrShmCollective::allreduce_device_bf16_deterministic_rank(
    uint32_t rank,
    uint64_t src_hbm_va,
    uint64_t dst_hbm_va,
    size_t numel,
    double timeout_ms,
    std::string* err_msg,
    const DeterministicDeviceReduceFn* reduce_fn_override,
    const uint64_t* all_dst_hbm_vas_opt,
    uint64_t residual_hbm_va,
    DeterministicArAlgorithm algo_override,
    const DeterministicDeviceWaitFn* wait_fn_override,
    bool caller_ok) {
    if (rank >= world_size_ || world_size_ == 0u) {
        if (err_msg) *err_msg = "rank out of range";
        return false;
    }
    if (!(timeout_ms > 0.0) || !std::isfinite(timeout_ms)) {
        if (err_msg) *err_msg = "timeout_ms must be finite and > 0";
        return false;
    }
    if (world_size_ == 1u) {
        if (!caller_ok) {
            if (err_msg) *err_msg = "Caller preflight check failed (caller_ok=false)";
            return false;
        }
        if (numel == 0u) return true;
        if (numel > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
            if (err_msg) *err_msg = "numel byte-size overflow";
            return false;
        }
        if (residual_hbm_va != 0ULL) {
            if (err_msg) *err_msg = "TP1 bypass with residual_hbm_va not supported here";
            return false;
        }
        const size_t total_bytes = numel * sizeof(uint16_t);
        if (dst_hbm_va != src_hbm_va) {
            const DeterministicDeviceWaitFn* wptr =
                (wait_fn_override && *wait_fn_override)
                    ? wait_fn_override
                    : (det_wait_fn_ ? &det_wait_fn_ : nullptr);
            if (!det_self_copy_fn_ || total_bytes > std::numeric_limits<uint32_t>::max() ||
                (!det_hooks_synchronous_ && !wptr)) {
                if (err_msg) {
                    *err_msg = "TP1 out-of-place requires DeterministicDeviceCopyFn + wait/sync contract";
                }
                return false;
            }
            const auto dl = make_phase_deadline(timeout_ms);
            if (!invoke_copy_safe(rank, dst_hbm_va, src_hbm_va,
                                  static_cast<uint32_t>(total_bytes), err_msg)) {
                return false;
            }
            return invoke_wait_safe(wptr, rank, dl, err_msg);
        }
        return true;
    }

    // Fast fail-closed if prior deterministic call poisoned the CQ/barrier state (verified).
    if (det_poisoned_.load(std::memory_order_acquire)) {
        if (err_msg) {
            *err_msg = "Deterministic RoCE collective poisoned by prior failure/timeout; "
                       "re-init or call drain_cqs_and_reset_poison() when quiesced";
        }
        return false;
    }

    if (backend_ != RoceBackendKind::DirectHblRoce || active_links_per_peer_ == 0u) {
        if (numel == 0u) return true;
        if (!synthetic_mode_ && dst_hbm_va == src_hbm_va && residual_hbm_va == 0ULL) {
            return shm_.allreduce_device_bf16_rank(rank, *cards_[rank], src_hbm_va, numel, err_msg);
        }
        if (err_msg) {
            *err_msg = "DirectHblRoce inactive and out-of-place/residual requested; fail closed";
        }
        return false;
    }

    // Unified cross-rank fingerprint consensus barrier BEFORE any rank-local early return or
    // algorithm selection (closes review P1-1, P1-3, P2-1).
    const bool overflow = (numel > (std::numeric_limits<size_t>::max() / sizeof(uint16_t)));
    const size_t total_bytes = overflow ? 0u : (numel * sizeof(uint16_t));
    const uint64_t eff_dst_va = all_dst_hbm_vas_opt ? all_dst_hbm_vas_opt[rank] : dst_hbm_va;
    const DeterministicDeviceReduceFn* fn_ptr =
        (reduce_fn_override && *reduce_fn_override) ? reduce_fn_override : &det_reduce_fn_;
    const DeterministicDeviceWaitFn* wait_ptr =
        (wait_fn_override && *wait_fn_override)
            ? wait_fn_override
            : (det_wait_fn_ ? &det_wait_fn_ : nullptr);

    const bool has_reduce_fn = (fn_ptr != nullptr && static_cast<bool>(*fn_ptr));
    const bool has_sync_or_wait = det_hooks_synchronous_ || (wait_ptr != nullptr);
    const bool has_self_copy = !stage_local_self_slot_ || static_cast<bool>(det_self_copy_fn_);
    const bool src_in_sram = (!overflow && numel > 0u)
        ? is_va_in_card_sram(rank, src_hbm_va, total_bytes)
        : false;
    const bool dst_in_sram = (!overflow && numel > 0u)
        ? is_va_in_card_sram(rank, eff_dst_va, total_bytes)
        : false;
    const bool has_residual = (residual_hbm_va != 0ULL);
    const bool dst_eq_src = (eff_dst_va == src_hbm_va);
    const DeterministicArAlgorithm req_algo = (algo_override != DeterministicArAlgorithm::Auto)
        ? algo_override
        : deterministic_algo_;
    const bool auto_mode = (algo_override == DeterministicArAlgorithm::Auto &&
                            deterministic_algo_ == DeterministicArAlgorithm::Auto);

    const bool local_valid = !overflow &&
                             (rx_slot_bytes_ >= sizeof(uint16_t)) &&
                             (numel == 0u || (has_reduce_fn && has_sync_or_wait && has_self_copy &&
                                              src_hbm_va != 0ULL && eff_dst_va != 0ULL && !src_in_sram));

    if (!local_valid && err_msg && err_msg->empty()) {
        if (overflow) *err_msg = "numel byte-size overflow";
        else if (rx_slot_bytes_ < sizeof(uint16_t)) *err_msg = "rx_scratch slot capacity is zero";
        else if (!has_reduce_fn) *err_msg = "deterministic_fixed_order enabled without DeterministicDeviceReduceFn";
        else if (!has_sync_or_wait) *err_msg = "Deterministic hook completion unsafe: provide DeterministicDeviceWaitFn or set hooks_are_synchronous=true";
        else if (!has_self_copy) *err_msg = "stage_local_self_slot requires registered DeterministicDeviceCopyFn";
        else if (src_in_sram) *err_msg = "RDMA src_hbm_va lies inside local SRAM; must stage to HBM";
        else *err_msg = "src_hbm_va and dst_hbm_va must be non-zero";
    }

    uint64_t fw = static_cast<uint64_t>(req_algo) & 0xFu;
    if (has_residual)          fw |= kDetFlagHasResidual;
    if (dst_in_sram)           fw |= kDetFlagDstInSram;
    if (has_reduce_fn)         fw |= kDetFlagHasReduceFn;
    if (dst_eq_src)            fw |= kDetFlagDstEqSrc;
    if (stage_local_self_slot_) fw |= kDetFlagStageSelfSlot;
    if (has_sync_or_wait)      fw |= kDetFlagHasSyncOrWait;
    if (local_valid)           fw |= kDetFlagLocalValid;
    if (auto_mode)             fw |= kDetFlagAutoMode;
    if (overflow)              fw |= kDetFlagOverflow;

    const uint64_t local_dt_hash = (all_dst_hbm_vas_opt && numel > 0u)
        ? fnv1a_u64_table(all_dst_hbm_vas_opt, world_size_)
        : 0ULL;

    const auto entry_deadline = make_phase_deadline(timeout_ms);
    const uint32_t cslot = static_cast<uint32_t>(roce_bar_.generation() & 1ULL);
    det_slots_[cslot][rank].numel.store(static_cast<uint64_t>(numel), std::memory_order_release);
    det_slots_[cslot][rank].dst_va.store(eff_dst_va, std::memory_order_release);
    det_slots_[cslot][rank].flags_word.store(fw, std::memory_order_release);
    det_slots_[cslot][rank].sg_thresh.store(static_cast<uint64_t>(scatter_gather_min_bytes_), std::memory_order_release);
    det_slots_[cslot][rank].dst_table_hash.store(local_dt_hash, std::memory_order_release);
    const bool entry_ok = local_valid && caller_ok;
    if (!caller_ok && local_valid && err_msg && err_msg->empty()) {
        *err_msg = "Caller preflight check failed (caller_ok=false)";
    }
    det_slots_[cslot][rank].ok.store(entry_ok ? 1u : 0u, std::memory_order_release);

    if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(entry_deadline))) {
        det_poisoned_.store(true, std::memory_order_release);
        if (err_msg) *err_msg = "Timed out at deterministic entry consensus barrier (collective poisoned)";
        return false;
    }

    // Pure function of shared post-barrier `det_slots_[cslot][0..W-1]` ONLY so every rank is
    // mathematically guaranteed to reach the exact same accept/reject/algorithm decision!
    const uint64_t ref_numel = det_slots_[cslot][0].numel.load(std::memory_order_acquire);
    const uint64_t ref_fw    = det_slots_[cslot][0].flags_word.load(std::memory_order_acquire);
    const uint64_t ref_sg    = det_slots_[cslot][0].sg_thresh.load(std::memory_order_acquire);
    uint64_t pub_dsts[ge::kMaxWorldSize]{};
    for (uint32_t r = 0u; r < world_size_; ++r) {
        pub_dsts[r] = det_slots_[cslot][r].dst_va.load(std::memory_order_acquire);
    }
    const uint64_t pub_dt_hash = (ref_numel > 0ULL) ? fnv1a_u64_table(pub_dsts, world_size_) : 0ULL;

    bool all_valid = true;
    bool all_match = true;
    bool any_dst_in_sram = false;
    for (uint32_t r = 0u; r < world_size_; ++r) {
        const uint64_t rn  = det_slots_[cslot][r].numel.load(std::memory_order_acquire);
        const uint64_t rfw = det_slots_[cslot][r].flags_word.load(std::memory_order_acquire);
        const uint64_t rsg = det_slots_[cslot][r].sg_thresh.load(std::memory_order_acquire);
        const uint64_t rdt = det_slots_[cslot][r].dst_table_hash.load(std::memory_order_acquire);
        if (det_slots_[cslot][r].ok.load(std::memory_order_acquire) == 0u) all_valid = false;
        if (rn != ref_numel || rsg != ref_sg ||
            (rfw & kDetFlagConsensusMask) != (ref_fw & kDetFlagConsensusMask)) {
            all_match = false;
        }
        if ((rfw & kDetFlagDstInSram) != 0ULL) any_dst_in_sram = true;
        if (rdt != 0ULL && rdt != pub_dt_hash) {
            all_match = false;
        }
    }

    if (!all_match) {
        if (err_msg && err_msg->empty()) {
            *err_msg = "Cross-rank deterministic fingerprint mismatch (numel/algo/residual/hook/dst_va)";
        }
        return false;
    }
    if (!all_valid) {
        if (err_msg && err_msg->empty()) {
            *err_msg = "Peer rank failed deterministic entry validation";
        }
        return false;
    }
    if (numel == 0u) return true;

    // Unanimous algorithm selection across all ranks (every rank reads identical consensus vector).
    DeterministicArAlgorithm algo = resolve_deterministic_ar_algo(
        req_algo, world_size_, total_bytes, static_cast<size_t>(ref_sg), rx_slot_bytes_);

    if (algo == DeterministicArAlgorithm::FullMeshScatterGather && any_dst_in_sram) {
        if (auto_mode) {
            // If ANY rank targets local SRAM in Auto mode, ALL ranks unanimously downgrade to
            // DirectFullMesh so NICs write strictly to HBM `rx_scratch_` and each rank's local
            // TPC writes directly to its own `dst` (SRAM or HBM) with zero mismatched barriers.
            algo = DeterministicArAlgorithm::DirectFullMesh;
        } else {
            if (err_msg) {
                *err_msg = "Explicit FullMeshScatterGather requires HBM dst_va on all ranks (SRAM detected)";
            }
            return false;
        }
    }

    if (algo == DeterministicArAlgorithm::RecursiveDoublingStaged &&
        !is_power_of_two_u32(world_size_)) {
        if (err_msg) {
            *err_msg = "RecursiveDoublingStaged requires power-of-2 world_size (2, 4, or 8)";
        }
        return false;
    }

    const size_t max_chunk = max_chunk_elems_for_algo(algo, world_size_, rx_slot_bytes_);
    if (max_chunk == 0u) {
        if (err_msg) *err_msg = "rx_slot_bytes too small for deterministic chunking";
        return false;
    }

    uint64_t shifted_dsts[ge::kMaxWorldSize]{};
    for (size_t off = 0u; off < numel; off += max_chunk) {
        const size_t cnt = std::min(max_chunk, numel - off);
        const uint64_t boff = static_cast<uint64_t>(off) * sizeof(uint16_t);
        const uint64_t c_src = src_hbm_va + boff;
        const uint64_t c_dst = dst_hbm_va + boff;
        const uint64_t c_res = (residual_hbm_va != 0ULL) ? (residual_hbm_va + boff) : 0ULL;
        // Always derive `shifted_dsts` from the consensus-published `pub_dsts` vector so every
        // rank uses an identically verified per-rank destination VA table without an extra barrier.
        for (uint32_t r = 0u; r < world_size_; ++r) {
            shifted_dsts[r] = pub_dsts[r] + boff;
        }
        const uint64_t* c_all_dsts = shifted_dsts;
        bool ok = false;
        switch (algo) {
            case DeterministicArAlgorithm::DirectFullMesh:
                ok = det_chunk_direct_mesh(rank, c_src, c_all_dsts[rank],
                                           c_res, off, cnt, *fn_ptr, wait_ptr, timeout_ms, err_msg);
                break;
            case DeterministicArAlgorithm::FullMeshScatterGather:
                ok = det_chunk_scatter_gather(rank, c_src, c_dst, c_res, c_all_dsts,
                                              off, cnt, *fn_ptr, wait_ptr, timeout_ms, err_msg);
                break;
            case DeterministicArAlgorithm::RecursiveDoublingStaged:
                ok = det_chunk_recursive_doubling(rank, c_src, c_all_dsts[rank],
                                                  c_res, off, cnt, *fn_ptr, wait_ptr, timeout_ms, err_msg);
                break;
            case DeterministicArAlgorithm::RingStagedAllGather:
                ok = det_chunk_ring_allgather(rank, c_src, c_all_dsts[rank],
                                              c_res, off, cnt, *fn_ptr, wait_ptr, timeout_ms, err_msg);
                break;
            case DeterministicArAlgorithm::Auto:
                if (err_msg) *err_msg = "Internal error: unresolved Auto algorithm";
                det_poisoned_.store(true, std::memory_order_release);
                return false;
        }
        if (!ok) {
            det_poisoned_.store(true, std::memory_order_release);
            return false;
        }
    }
    return true;
}

bool RoceOrShmCollective::allreduce_device_fp32_deterministic_rank(
    uint32_t rank,
    uint64_t src_hbm_va,
    uint64_t dst_hbm_va,
    size_t count,
    double timeout_ms,
    std::string* err_msg,
    bool caller_ok) {
    if (world_size_ == 0u || rank >= world_size_) {
        if (err_msg) *err_msg = "FP32 rank out of range or world_size is zero";
        return false;
    }
    if (!(timeout_ms > 0.0) || !std::isfinite(timeout_ms)) {
        if (err_msg) *err_msg = "FP32 timeout_ms must be finite and > 0";
        return false;
    }

    constexpr size_t elem_bytes = sizeof(float);
    const bool overflow = count > (std::numeric_limits<size_t>::max() / elem_bytes);
    const size_t total_bytes = overflow ? 0u : count * elem_bytes;
    const auto range_ok = [total_bytes](uint64_t va) {
        return va != 0ULL && (va % alignof(float)) == 0ULL && total_bytes > 0u &&
               va <= std::numeric_limits<uint64_t>::max() - (total_bytes - 1u);
    };
    const DeterministicDeviceWaitFn* wait_ptr =
        det_fp32_wait_fn_ ? &det_fp32_wait_fn_ : nullptr;
    const bool hook_ok = static_cast<bool>(det_reduce_fp32_fn_);
    const bool completion_ok = det_fp32_hooks_synchronous_ || wait_ptr != nullptr;

    if (world_size_ == 1u) {
        if (!caller_ok || count == 0u || overflow || !range_ok(src_hbm_va) ||
            !range_ok(dst_hbm_va) || !hook_ok || !completion_ok) {
            if (err_msg) *err_msg = "Invalid TP1 deterministic FP32 request";
            return false;
        }
        DeterministicReduceDesc desc{};
        desc.world_size = 1u;
        desc.local_rank = rank;
        desc.numel = count;
        desc.slot_hbm_vas[0] = src_hbm_va;
        desc.dst_hbm_va = dst_hbm_va;
        desc.elem_bytes = elem_bytes;
        if (!invoke_reduce_safe(det_reduce_fp32_fn_, desc, err_msg)) return false;
        return invoke_wait_safe_with_contract(
            wait_ptr, rank, make_phase_deadline(timeout_ms),
            det_fp32_hooks_synchronous_, err_msg);
    }
    if (det_poisoned_.load(std::memory_order_acquire)) {
        if (err_msg) *err_msg = "Deterministic FP32 collective is poisoned";
        return false;
    }
    if (backend_ != RoceBackendKind::DirectHblRoce || active_links_per_peer_ == 0u) {
        if (err_msg) *err_msg = "Deterministic FP32 requires DirectHblRoce";
        return false;
    }

    const bool slot_ok = rx_slot_bytes_ >= elem_bytes &&
                         (rx_slot_bytes_ % elem_bytes) == 0u &&
                         rank < rx_scratch_.size() && rx_scratch_[rank].valid() &&
                         (rx_scratch_[rank].dev_va % alignof(float)) == 0ULL;
    const bool src_ok = !overflow && range_ok(src_hbm_va) &&
                        !is_va_in_card_sram(rank, src_hbm_va, total_bytes);
    const bool local_valid = count > 0u && slot_ok && src_ok && range_ok(dst_hbm_va) &&
                             hook_ok && completion_ok;
    if (!local_valid && err_msg && err_msg->empty()) {
        if (count == 0u) *err_msg = "FP32 count must be > 0";
        else if (overflow) *err_msg = "FP32 count byte-size overflow";
        else if (!slot_ok) *err_msg = "FP32 receive slot is missing or not 4-byte aligned";
        else if (!src_ok) *err_msg = "FP32 source address is invalid, unaligned, or in SRAM";
        else if (!range_ok(dst_hbm_va)) *err_msg = "FP32 destination address is invalid or unaligned";
        else if (!hook_ok) *err_msg = "Deterministic FP32 reduce hook is not registered";
        else *err_msg = "Deterministic FP32 hook requires wait or synchronous completion";
    }

    static const bool fp32_rs_ag_on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_FP32_RS_AG");
        return v == nullptr || v[0] != '0';
    }();
    const bool use_rs_ag = fp32_rs_ag_on && world_size_ > 1u &&
                           total_bytes >= 262144u &&
                           count >= static_cast<size_t>(world_size_) * kG2DetShardAlignElems &&
                           !is_va_in_card_sram(rank, dst_hbm_va, total_bytes);
    const DeterministicArAlgorithm fp32_algo = use_rs_ag
        ? DeterministicArAlgorithm::FullMeshScatterGather
        : DeterministicArAlgorithm::DirectFullMesh;

    uint64_t flags = static_cast<uint64_t>(fp32_algo);
    flags |= kDetFlagFp32;
    if (hook_ok) flags |= kDetFlagHasReduceFn;
    if (completion_ok) flags |= kDetFlagHasSyncOrWait;
    if (local_valid) flags |= kDetFlagLocalValid;
    if (overflow) flags |= kDetFlagOverflow;
    if (dst_hbm_va == src_hbm_va) flags |= kDetFlagDstEqSrc;

    const auto entry_deadline = make_phase_deadline(timeout_ms);
    const uint32_t cslot = static_cast<uint32_t>(roce_bar_.generation() & 1ULL);
    det_slots_[cslot][rank].numel.store(static_cast<uint64_t>(count), std::memory_order_release);
    det_slots_[cslot][rank].dst_va.store(dst_hbm_va, std::memory_order_release);
    det_slots_[cslot][rank].flags_word.store(flags, std::memory_order_release);
    det_slots_[cslot][rank].sg_thresh.store(elem_bytes, std::memory_order_release);
    det_slots_[cslot][rank].dst_table_hash.store(0ULL, std::memory_order_release);
    det_slots_[cslot][rank].ok.store((local_valid && caller_ok) ? 1u : 0u,
                                     std::memory_order_release);
    if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(entry_deadline))) {
        det_poisoned_.store(true, std::memory_order_release);
        if (err_msg) *err_msg = "Timed out at FP32 entry consensus barrier";
        return false;
    }

    const uint64_t ref_count = det_slots_[cslot][0].numel.load(std::memory_order_acquire);
    const uint64_t ref_flags = det_slots_[cslot][0].flags_word.load(std::memory_order_acquire);
    uint64_t pub_dsts[ge::kMaxWorldSize]{};
    bool all_valid = true;
    bool all_match = true;
    for (uint32_t r = 0u; r < world_size_; ++r) {
        const uint64_t rn = det_slots_[cslot][r].numel.load(std::memory_order_acquire);
        const uint64_t rf = det_slots_[cslot][r].flags_word.load(std::memory_order_acquire);
        pub_dsts[r] = det_slots_[cslot][r].dst_va.load(std::memory_order_acquire);
        all_valid &= det_slots_[cslot][r].ok.load(std::memory_order_acquire) != 0u;
        all_match &= rn == ref_count &&
                     (rf & kDetFlagConsensusMask) == (ref_flags & kDetFlagConsensusMask);
    }
    if (!all_match || !all_valid) {
        if (err_msg && err_msg->empty()) {
            *err_msg = all_match ? "Peer rank failed FP32 entry validation"
                                 : "Cross-rank FP32 fingerprint mismatch";
        }
        return false;
    }

    const size_t base_chunk = deterministic_chunk_capacity(rx_slot_bytes_, elem_bytes);
    size_t max_chunk = base_chunk;
    if (fp32_algo == DeterministicArAlgorithm::FullMeshScatterGather) {
        const size_t aligned_slot = (base_chunk / kG2DetShardAlignElems) * kG2DetShardAlignElems;
        max_chunk = (aligned_slot > 0u) ? (aligned_slot * static_cast<size_t>(world_size_)) : base_chunk;
    }
    uint64_t shifted_dsts[ge::kMaxWorldSize]{};
    for (size_t off = 0u; off < count; off += max_chunk) {
        const size_t chunk = std::min(max_chunk, count - off);
        DeterministicElemSpan span{};
        if (!checked_deterministic_elem_span(off, chunk, elem_bytes, &span)) {
            if (err_msg) *err_msg = "FP32 chunk byte span overflow";
            return false;
        }
        bool ok = false;
        if (fp32_algo == DeterministicArAlgorithm::FullMeshScatterGather &&
            chunk >= static_cast<size_t>(world_size_) * kG2DetShardAlignElems) {
            for (uint32_t r = 0u; r < world_size_; ++r) {
                shifted_dsts[r] = pub_dsts[r] + span.byte_offset;
            }
            ok = det_chunk_scatter_gather_elems(
                rank, src_hbm_va + span.byte_offset, dst_hbm_va + span.byte_offset,
                0ULL, shifted_dsts, off, chunk, elem_bytes, false, det_fp32_hooks_synchronous_,
                det_reduce_fp32_fn_, wait_ptr,
                timeout_ms, err_msg);
        } else {
            ok = det_chunk_direct_mesh_elems(
                rank, src_hbm_va + span.byte_offset, dst_hbm_va + span.byte_offset,
                0ULL, off, chunk, elem_bytes, false, det_fp32_hooks_synchronous_,
                det_reduce_fp32_fn_, wait_ptr,
                timeout_ms, err_msg);
        }
        if (!ok) {
            det_poisoned_.store(true, std::memory_order_release);
            return false;
        }
    }
    return true;
}

bool RoceOrShmCollective::kick_allreduce_device_fp32_deterministic_rank(
    uint32_t rank,
    uint64_t src_hbm_va,
    uint64_t dst_hbm_va,
    size_t count,
    double timeout_ms,
    AsyncFp32ArHandle* out_handle,
    std::string* err_msg,
    bool caller_ok) {
    return kick_allreduce_device_det_rank_impl(
        rank, src_hbm_va, dst_hbm_va, count, timeout_ms, false, out_handle, err_msg, caller_ok);
}

bool RoceOrShmCollective::kick_allreduce_device_bf16_deterministic_rank(
    uint32_t rank,
    uint64_t src_hbm_va,
    uint64_t dst_hbm_va,
    size_t count,
    double timeout_ms,
    AsyncFp32ArHandle* out_handle,
    std::string* err_msg,
    bool caller_ok) {
    return kick_allreduce_device_det_rank_impl(
        rank, src_hbm_va, dst_hbm_va, count, timeout_ms, true, out_handle, err_msg, caller_ok);
}

bool RoceOrShmCollective::kick_allreduce_device_det_rank_impl(
    uint32_t rank,
    uint64_t src_hbm_va,
    uint64_t dst_hbm_va,
    size_t count,
    double timeout_ms,
    bool is_bf16,
    AsyncFp32ArHandle* out_handle,
    std::string* err_msg,
    bool caller_ok) {
    if (out_handle == nullptr) {
        if (err_msg) *err_msg = "kick_allreduce_device_det_rank_impl: null handle";
        return false;
    }
    *out_handle = AsyncFp32ArHandle{};
    out_handle->is_bf16 = is_bf16;

    if (rank >= world_size_) {
        if (err_msg) *err_msg = "Rank out of range for async deterministic AllReduce";
        return false;
    }
    if (!std::isfinite(timeout_ms) || timeout_ms <= 0.0) {
        if (err_msg) *err_msg = "Async deterministic AllReduce requires finite timeout_ms > 0";
        return false;
    }
    const size_t elem_bytes = is_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t elem_align = is_bf16 ? alignof(uint16_t) : alignof(float);
    const bool overflow = count > (std::numeric_limits<size_t>::max() / elem_bytes);
    const size_t total_bytes = overflow ? 0u : (count * elem_bytes);
    const auto range_ok = [&](uint64_t va) noexcept -> bool {
        return va != 0ULL && (va % elem_align) == 0ULL &&
               total_bytes <= (std::numeric_limits<uint64_t>::max() - va);
    };
    const DeterministicDeviceWaitFn* wait_ptr =
        is_bf16 ? (det_wait_fn_ ? &det_wait_fn_ : nullptr)
                : (det_fp32_wait_fn_ ? &det_fp32_wait_fn_ : nullptr);
    const bool hook_ok = is_bf16 ? static_cast<bool>(det_reduce_fn_) : static_cast<bool>(det_reduce_fp32_fn_);
    const bool hooks_sync = is_bf16 ? det_hooks_synchronous_ : det_fp32_hooks_synchronous_;
    const bool completion_ok = hooks_sync || wait_ptr != nullptr;

    if (world_size_ == 1u) {
        if (!caller_ok || count == 0u || overflow || !range_ok(src_hbm_va) ||
            !range_ok(dst_hbm_va) || !hook_ok || !completion_ok) {
            if (err_msg) *err_msg = "Invalid TP1 async deterministic AllReduce request";
            return false;
        }
        out_handle->active = true;
        out_handle->world_single = true;
        out_handle->rank = rank;
        out_handle->src_va = src_hbm_va;
        out_handle->dst_va = dst_hbm_va;
        out_handle->count = count;
        out_handle->timeout_ms = timeout_ms;
        return true;
    }
    if (det_poisoned_.load(std::memory_order_acquire)) {
        if (err_msg) *err_msg = "Deterministic collective is poisoned";
        return false;
    }
    if (backend_ != RoceBackendKind::DirectHblRoce || active_links_per_peer_ == 0u) {
        if (err_msg) *err_msg = "Deterministic async AllReduce requires DirectHblRoce";
        return false;
    }

    const bool slot_ok = rx_slot_bytes_ >= elem_bytes &&
                         (rx_slot_bytes_ % elem_bytes) == 0u &&
                         rank < rx_scratch_.size() && rx_scratch_[rank].valid() &&
                         (rx_scratch_[rank].dev_va % elem_align) == 0ULL;
    const bool src_ok = !overflow && range_ok(src_hbm_va) &&
                        !is_va_in_card_sram(rank, src_hbm_va, total_bytes);
    const bool local_valid = count > 0u && slot_ok && src_ok && range_ok(dst_hbm_va) &&
                             hook_ok && completion_ok;
    if (!local_valid && err_msg && err_msg->empty()) {
        *err_msg = "Invalid local state for async deterministic AllReduce";
    }

    static const bool fp32_rs_ag_on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_FP32_RS_AG");
        return v == nullptr || v[0] != '0';
    }();
    DeterministicArAlgorithm det_algo = DeterministicArAlgorithm::DirectFullMesh;
    if (is_bf16) {
        det_algo = resolve_deterministic_ar_algo(
            deterministic_algo_, world_size_, total_bytes, scatter_gather_min_bytes_, rx_slot_bytes_);
        if (det_algo == DeterministicArAlgorithm::FullMeshScatterGather &&
            (count < static_cast<size_t>(world_size_) * kG2DetShardAlignElems ||
             is_va_in_card_sram(rank, dst_hbm_va, total_bytes))) {
            det_algo = DeterministicArAlgorithm::DirectFullMesh;
        }
    } else {
        const bool use_rs_ag_algo = fp32_rs_ag_on && world_size_ > 1u &&
                                    total_bytes >= 262144u &&
                                    count >= static_cast<size_t>(world_size_) * kG2DetShardAlignElems &&
                                    !is_va_in_card_sram(rank, dst_hbm_va, total_bytes);
        det_algo = use_rs_ag_algo
            ? DeterministicArAlgorithm::FullMeshScatterGather
            : DeterministicArAlgorithm::DirectFullMesh;
    }

    uint64_t flags = static_cast<uint64_t>(det_algo);
    if (!is_bf16) flags |= kDetFlagFp32;
    if (hook_ok) flags |= kDetFlagHasReduceFn;
    if (completion_ok) flags |= kDetFlagHasSyncOrWait;
    if (local_valid) flags |= kDetFlagLocalValid;
    if (overflow) flags |= kDetFlagOverflow;
    if (dst_hbm_va == src_hbm_va) flags |= kDetFlagDstEqSrc;

    const auto entry_deadline = make_phase_deadline(timeout_ms);
    const uint32_t cslot = static_cast<uint32_t>(roce_bar_.generation() & 1ULL);
    det_slots_[cslot][rank].numel.store(static_cast<uint64_t>(count), std::memory_order_release);
    det_slots_[cslot][rank].dst_va.store(dst_hbm_va, std::memory_order_release);
    det_slots_[cslot][rank].flags_word.store(flags, std::memory_order_release);
    det_slots_[cslot][rank].sg_thresh.store(elem_bytes, std::memory_order_release);
    det_slots_[cslot][rank].dst_table_hash.store(0ULL, std::memory_order_release);
    det_slots_[cslot][rank].ok.store((local_valid && caller_ok) ? 1u : 0u,
                                     std::memory_order_release);
    if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(entry_deadline))) {
        det_poisoned_.store(true, std::memory_order_release);
        if (err_msg) *err_msg = "Timed out at async FP32 entry consensus barrier";
        return false;
    }

    const uint64_t ref_count = det_slots_[cslot][0].numel.load(std::memory_order_acquire);
    const uint64_t ref_flags = det_slots_[cslot][0].flags_word.load(std::memory_order_acquire);
    uint64_t pub_dsts[ge::kMaxWorldSize]{};
    bool all_valid = true;
    bool all_match = true;
    for (uint32_t r = 0u; r < world_size_; ++r) {
        const uint64_t rn = det_slots_[cslot][r].numel.load(std::memory_order_acquire);
        const uint64_t rf = det_slots_[cslot][r].flags_word.load(std::memory_order_acquire);
        pub_dsts[r] = det_slots_[cslot][r].dst_va.load(std::memory_order_acquire);
        all_valid &= det_slots_[cslot][r].ok.load(std::memory_order_acquire) != 0u;
        all_match &= rn == ref_count &&
                     (rf & kDetFlagConsensusMask) == (ref_flags & kDetFlagConsensusMask);
    }
    if (!all_match || !all_valid) {
        if (err_msg && err_msg->empty()) {
            *err_msg = all_match ? "Peer rank failed async FP32 entry validation"
                                 : "Cross-rank async FP32 fingerprint mismatch";
        }
        return false;
    }

    const size_t base_chunk = deterministic_chunk_capacity(rx_slot_bytes_, elem_bytes);
    size_t max_chunk = base_chunk;
    if (det_algo == DeterministicArAlgorithm::FullMeshScatterGather) {
        const size_t aligned_slot = (base_chunk / kG2DetShardAlignElems) * kG2DetShardAlignElems;
        max_chunk = (aligned_slot > 0u) ? (aligned_slot * static_cast<size_t>(world_size_)) : base_chunk;
    }
    const size_t chunk0 = std::min(max_chunk, count);
    const bool chunk0_rs_ag = (det_algo == DeterministicArAlgorithm::FullMeshScatterGather &&
                               chunk0 >= static_cast<size_t>(world_size_) * kG2DetShardAlignElems);

    static const uint32_t single_link_bytes = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_ROCE_SINGLE_LINK_BYTES");
        if (v == nullptr || v[0] == '\0') return 262144u;
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        return (end != v && *end == '\0' && n <= 0xFFFFFFFFull) ? static_cast<uint32_t>(n) : 262144u;
    }();
    const uint32_t L = active_links_per_peer_;
    const auto eff_links_for = [&](uint32_t b) noexcept -> uint32_t {
        return (single_link_bytes > 0u && b < single_link_bytes) ? std::min(L, 1u) : L;
    };

    AsyncFp32ArHandle& h = *out_handle;
    h.active = true;
    h.world_single = false;
    h.use_rs_ag = chunk0_rs_ag;
    h.rank = rank;
    h.seq7 = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    h.src_va = src_hbm_va;
    h.dst_va = dst_hbm_va;
    h.count = count;
    h.max_chunk = max_chunk;
    h.chunk0 = chunk0;
    h.timeout_ms = timeout_ms;
    for (uint32_t r = 0u; r < world_size_; ++r) h.pub_dsts[r] = pub_dsts[r];

    DirectRoceCard* my_rc = roce_cards_[rank];
    int batch_qps[kG2MaxNics]{};
    size_t n_tx = 0u;
    bool ok = true;
    std::string local_err;

    if (chunk0_rs_ag) {
        const size_t max_shard_elems = compute_deterministic_ar_shards(
            world_size_, chunk0, h.shards, kG2DetShardAlignElems);
        const size_t chunk_bytes = chunk0 * elem_bytes;
        const size_t max_shard_bytes = max_shard_elems * elem_bytes;
        ok = (max_shard_bytes <= rx_slot_bytes_ &&
              max_shard_bytes <= std::numeric_limits<uint32_t>::max() &&
              !is_va_in_card_sram(rank, src_hbm_va, chunk_bytes) &&
              !is_va_in_card_sram(rank, dst_hbm_va, chunk_bytes));
        for (uint32_t p = 0u; p < world_size_ && ok; ++p) {
            if (h.pub_dsts[p] == 0ULL) ok = false;
        }
        const uint32_t my_shard_bytes = static_cast<uint32_t>(h.shards[rank].byte_count(elem_bytes));
        h.my_shard_plan = compute_rdma_striped_plan(my_shard_bytes, eff_links_for(my_shard_bytes));
        for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
            if (peer == rank) continue;
            const uint32_t tx_bytes = static_cast<uint32_t>(h.shards[peer].byte_count(elem_bytes));
            const RdmaStripedPlan tx_plan = compute_rdma_striped_plan(tx_bytes, eff_links_for(tx_bytes));
            const uint64_t peer_rx = roce_peer_rx_va(peer, rank);
            const uint64_t tx_base = src_hbm_va + h.shards[peer].byte_offset(elem_bytes);
            for (uint32_t l = 0u; l < tx_plan.used_links; ++l) {
                const int qidx = peer_qps_[rank][peer][l];
                const uint32_t tag = g2_encode_det_cqe_tag(
                    h.seq7, static_cast<uint8_t>(rank), kG2DetPhaseScatter, static_cast<uint8_t>(l));
                if (!my_rc->post_rdma_write(qidx,
                                            tx_base + tx_plan.stripes[l].offset_bytes,
                                            peer_rx + tx_plan.stripes[l].offset_bytes,
                                            tx_plan.stripes[l].length_bytes,
                                            /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                            0u, 0u, tag, true, &local_err)) {
                    ok = false;
                    break;
                }
                batch_qps[n_tx++] = qidx;
            }
            const uint32_t max_l = std::max(tx_plan.used_links, h.my_shard_plan.used_links);
            for (uint32_t l = 0u; l < max_l && ok; ++l) {
                const uint32_t exp_req = (l < tx_plan.used_links) ? 1u : 0u;
                const uint32_t exp_res = (l < h.my_shard_plan.used_links) ? 1u : 0u;
                if (exp_req == 0u && exp_res == 0u) continue;
                const uint32_t nic = peer_nics_[rank][peer][l];
                const DirectRoceQpState* qs = my_rc->qp_state(peer_qps_[rank][peer][l]);
                if (!qs || qs->qp_num == 0u) {
                    local_err = "Invalid/zero local qp_num on async RS nic=" + std::to_string(nic);
                    ok = false;
                    break;
                }
                h.poll_nics[h.n_poll] = nic;
                G2NicCqeCheckSpec& sp = h.poll_specs[h.n_poll];
                sp.expected_req_cqes = exp_req;
                sp.expected_res_cqes = exp_res;
                sp.check_qpn         = true;
                sp.expected_qpn      = qs->qp_num;
                sp.check_res_tag     = (exp_res > 0u);
                sp.expected_res_tag  = g2_encode_det_cqe_tag(
                    h.seq7, static_cast<uint8_t>(peer), kG2DetPhaseScatter, static_cast<uint8_t>(l));
                sp.res_tag_mask      = 0x7FFFFFFFu;
                ++h.n_poll;
            }
        }
    } else {
        DeterministicElemSpan span{};
        if (!checked_deterministic_elem_span(0u, chunk0, elem_bytes, &span) || span.byte_count == 0u) {
            local_err = "Invalid async DirectFullMesh element span";
            ok = false;
        } else {
            const uint32_t chunk_bytes = span.byte_count;
            const RdmaStripedPlan plan = compute_rdma_striped_plan(chunk_bytes, eff_links_for(chunk_bytes));
            for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
                if (peer == rank) continue;
                const uint64_t peer_rx = roce_peer_rx_va(peer, rank);
                for (uint32_t l = 0u; l < plan.used_links; ++l) {
                    const int qidx = peer_qps_[rank][peer][l];
                    const uint32_t nic = peer_nics_[rank][peer][l];
                    const DirectRoceQpState* qs = my_rc->qp_state(qidx);
                    if (!qs || qs->qp_num == 0u) {
                        local_err = "Invalid/zero local qp_num on async mesh nic=" + std::to_string(nic);
                        ok = false;
                        break;
                    }
                    const uint32_t off = plan.stripes[l].offset_bytes;
                    const uint32_t len = plan.stripes[l].length_bytes;
                    const uint32_t tx_tag = g2_encode_det_cqe_tag(
                        h.seq7, static_cast<uint8_t>(rank), kG2DetPhaseDirectMesh, static_cast<uint8_t>(l));
                    if (!my_rc->post_rdma_write(qidx, src_hbm_va + off, peer_rx + off, len,
                                                /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                                0u, 0u, tx_tag, true, &local_err)) {
                        ok = false;
                        break;
                    }
                    batch_qps[n_tx++] = qidx;
                    h.poll_nics[h.n_poll] = nic;
                    G2NicCqeCheckSpec& sp = h.poll_specs[h.n_poll];
                    sp.expected_req_cqes = 1u;
                    sp.expected_res_cqes = 1u;
                    sp.check_qpn         = true;
                    sp.expected_qpn      = qs->qp_num;
                    sp.check_res_tag     = true;
                    sp.expected_res_tag  = g2_encode_det_cqe_tag(
                        h.seq7, static_cast<uint8_t>(peer), kG2DetPhaseDirectMesh, static_cast<uint8_t>(l));
                    sp.res_tag_mask      = 0x7FFFFFFFu;
                    ++h.n_poll;
                }
            }
        }
    }

    h.xfer_deadline = make_phase_deadline(timeout_ms);
    if (ok && n_tx > 0u) {
        ok = my_rc->ring_doorbell_batch(batch_qps, n_tx, timeout_ms, &local_err);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }
    // Keep handle active even if local post/doorbell failed so `finish` still enters the
    // cross-rank barrier with `ok = false` instead of stranding peers.
    h.kick_ok = ok;
    h.kick_err = std::move(local_err);
    return true;
}

bool RoceOrShmCollective::finish_allreduce_device_fp32_deterministic_rank(
    AsyncFp32ArHandle& h,
    std::string* err_msg) {
    return finish_allreduce_device_det_rank_impl(h, err_msg);
}

bool RoceOrShmCollective::finish_allreduce_device_bf16_deterministic_rank(
    AsyncFp32ArHandle& h,
    std::string* err_msg) {
    return finish_allreduce_device_det_rank_impl(h, err_msg);
}

bool RoceOrShmCollective::finish_allreduce_device_det_rank_impl(
    AsyncFp32ArHandle& h,
    std::string* err_msg) {
    if (!h.active) {
        if (err_msg) *err_msg = "finish_allreduce_device_det_rank_impl: inactive handle";
        return false;
    }
    h.active = false;
    const bool is_bf16 = h.is_bf16;
    const size_t elem_bytes = is_bf16 ? sizeof(uint16_t) : sizeof(float);
    const auto& reduce_fn = is_bf16 ? det_reduce_fn_ : det_reduce_fp32_fn_;
    const bool hooks_sync = is_bf16 ? det_hooks_synchronous_ : det_fp32_hooks_synchronous_;
    const DeterministicDeviceWaitFn* wait_ptr =
        is_bf16 ? (det_wait_fn_ ? &det_wait_fn_ : nullptr)
                : (det_fp32_wait_fn_ ? &det_fp32_wait_fn_ : nullptr);

    if (h.world_single) {
        DeterministicReduceDesc desc{};
        desc.world_size = 1u;
        desc.local_rank = h.rank;
        desc.numel = h.count;
        desc.slot_hbm_vas[0] = h.src_va;
        desc.dst_hbm_va = h.dst_va;
        desc.elem_bytes = elem_bytes;
        if (!invoke_reduce_safe(reduce_fn, desc, err_msg)) return false;
        return invoke_wait_safe_with_contract(
            wait_ptr, h.rank, make_phase_deadline(h.timeout_ms),
            hooks_sync, err_msg);
    }

    DirectRoceCard* my_rc = roce_cards_[h.rank];
    bool ok = h.kick_ok;
    if (!ok && err_msg && err_msg->empty() && !h.kick_err.empty()) {
        *err_msg = h.kick_err;
    }

    if (ok && h.n_poll > 0u) {
        ok = my_rc->poll_cq_batch_spin_checked(
            h.poll_nics, h.poll_specs, h.n_poll, remaining_phase_ms(h.xfer_deadline), err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(h.rank);
    }

    const bool need_red_deadline = (wait_ptr != nullptr && static_cast<bool>(*wait_ptr));
    const SteadyTimePoint red_deadline = need_red_deadline ? make_phase_deadline(h.timeout_ms) : SteadyTimePoint{};

    if (h.use_rs_ag) {
        // Phase 2: Local ordered FP32 reduction of `shards[rank]` only.
        if (ok && h.shards[h.rank].elem_count > 0u) {
            DeterministicReduceDesc desc{};
            desc.world_size           = world_size_;
            desc.local_rank           = h.rank;
            desc.numel                = h.shards[h.rank].elem_count;
            desc.global_elem_offset   = h.shards[h.rank].elem_offset;
            desc.dst_hbm_va           = h.dst_va + h.shards[h.rank].byte_offset(elem_bytes);
            desc.rx_scratch_base_va   = rx_scratch_[h.rank].dev_va;
            desc.rx_slot_stride_bytes = rx_slot_bytes_;
            desc.self_copied_to_slot  = false;
            desc.fuse_residual_add    = false;
            desc.residual_hbm_va      = 0ULL;
            desc.elem_bytes           = elem_bytes;
            desc.algorithm            = DeterministicArAlgorithm::FullMeshScatterGather;
            for (uint32_t s = 0u; s < world_size_; ++s) {
                desc.slot_hbm_vas[s] = (s == h.rank)
                    ? (h.src_va + h.shards[h.rank].byte_offset(elem_bytes))
                    : roce_peer_rx_va(h.rank, s);
            }
            ok = invoke_reduce_safe(reduce_fn, desc, err_msg);
            if (ok) {
                ok = hooks_sync
                    ? invoke_wait_safe_with_contract(wait_ptr, h.rank, red_deadline, true, err_msg)
                    : invoke_wait_safe(wait_ptr, h.rank, red_deadline, err_msg);
            }
        }

        const uint64_t fp_mid = make_chunk_phase_fp(
            DeterministicArAlgorithm::FullMeshScatterGather, 0x02u, 0u, h.chunk0);
        if (!det_barrier_all_ok(h.rank, ok, fp_mid, make_phase_deadline(h.timeout_ms), true, err_msg)) {
            if (ok && err_msg && err_msg->empty()) {
                *err_msg = "Peer rank failed during async FullMeshScatterGather reduce-scatter phase";
            }
            return false;
        }

        static const uint32_t single_link_bytes = []() noexcept -> uint32_t {
            const char* v = std::getenv("BANZ_DSV41_ROCE_SINGLE_LINK_BYTES");
            if (v == nullptr || v[0] == '\0') return 262144u;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 10);
            return (end != v && *end == '\0' && n <= 0xFFFFFFFFull) ? static_cast<uint32_t>(n) : 262144u;
        }();
        const uint32_t L = active_links_per_peer_;
        const auto eff_links_for = [&](uint32_t b) noexcept -> uint32_t {
            return (single_link_bytes > 0u && b < single_link_bytes) ? std::min(L, 1u) : L;
        };

        // Phase 3: 1-hop direct AllGather plain RDMA WRITE of reduced `shards[rank]`.
        const uint8_t seq7_ag = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
        int ag_qps[kG2MaxNics]{};
        size_t n_ag_tx = 0u;
        uint32_t ag_nics[kG2MaxNics]{};
        G2NicCqeCheckSpec ag_specs[kG2MaxNics]{};
        size_t n_ag_poll = 0u;

        const uint32_t my_shard_bytes = static_cast<uint32_t>(h.shards[h.rank].byte_count(elem_bytes));
        const uint64_t my_off = h.shards[h.rank].byte_offset(elem_bytes);
        for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
            if (peer == h.rank) continue;
            if (my_shard_bytes > 0u) {
                for (uint32_t l = 0u; l < h.my_shard_plan.used_links; ++l) {
                    const int qidx = peer_qps_[h.rank][peer][l];
                    const uint32_t tag = g2_encode_det_cqe_tag(
                        seq7_ag, static_cast<uint8_t>(h.rank), kG2DetPhaseAllGather, static_cast<uint8_t>(l));
                    if (!my_rc->post_rdma_write(qidx,
                                                h.dst_va + my_off + h.my_shard_plan.stripes[l].offset_bytes,
                                                h.pub_dsts[peer] + my_off + h.my_shard_plan.stripes[l].offset_bytes,
                                                h.my_shard_plan.stripes[l].length_bytes,
                                                /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                                0u, 0u, tag, true, err_msg)) {
                        ok = false;
                        break;
                    }
                    ag_qps[n_ag_tx++] = qidx;
                }
            }
            const uint32_t tx_links = h.my_shard_plan.used_links;
            const uint32_t rx_bytes = static_cast<uint32_t>(h.shards[peer].byte_count(elem_bytes));
            const uint32_t rx_links = compute_rdma_striped_plan(rx_bytes, eff_links_for(rx_bytes)).used_links;
            const uint32_t max_l = std::max(tx_links, rx_links);
            for (uint32_t l = 0u; l < max_l && ok; ++l) {
                const uint32_t exp_req = (l < tx_links) ? 1u : 0u;
                const uint32_t exp_res = (l < rx_links) ? 1u : 0u;
                if (exp_req == 0u && exp_res == 0u) continue;
                const uint32_t nic = peer_nics_[h.rank][peer][l];
                const DirectRoceQpState* qs = my_rc->qp_state(peer_qps_[h.rank][peer][l]);
                if (!qs || qs->qp_num == 0u) {
                    if (err_msg) *err_msg = "Invalid/zero local qp_num on async AG nic=" + std::to_string(nic);
                    ok = false;
                    break;
                }
                ag_nics[n_ag_poll] = nic;
                G2NicCqeCheckSpec& sp = ag_specs[n_ag_poll];
                sp.expected_req_cqes = exp_req;
                sp.expected_res_cqes = exp_res;
                sp.check_qpn         = true;
                sp.expected_qpn      = qs->qp_num;
                sp.check_res_tag     = (exp_res > 0u);
                sp.expected_res_tag  = g2_encode_det_cqe_tag(
                    seq7_ag, static_cast<uint8_t>(peer), kG2DetPhaseAllGather, static_cast<uint8_t>(l));
                sp.res_tag_mask      = 0x7FFFFFFFu;
                ++n_ag_poll;
            }
        }
        const auto ag_deadline = make_phase_deadline(h.timeout_ms);
        if (ok && n_ag_tx > 0u) {
            ok = my_rc->ring_doorbell_batch(ag_qps, n_ag_tx, h.timeout_ms, err_msg);
            if (!ok) (void)drain_rank_cqs_nonblocking(h.rank);
        }
        if (ok && n_ag_poll > 0u) {
            ok = my_rc->poll_cq_batch_spin_checked(
                ag_nics, ag_specs, n_ag_poll, remaining_phase_ms(ag_deadline), err_msg);
            if (!ok) (void)drain_rank_cqs_nonblocking(h.rank);
        }

        const uint64_t fp_exit = make_chunk_phase_fp(
            DeterministicArAlgorithm::FullMeshScatterGather, 0x03u, 0u, h.chunk0);
        if (!det_barrier_all_ok(h.rank, ok, fp_exit, make_phase_deadline(h.timeout_ms), true, err_msg)) {
            if (ok && err_msg && err_msg->empty()) {
                *err_msg = "Peer rank failed during async FullMeshScatterGather allgather phase";
            }
            return false;
        }
    } else {
        if (ok) {
            DeterministicReduceDesc desc{};
            desc.world_size           = world_size_;
            desc.local_rank           = h.rank;
            desc.numel                = h.chunk0;
            desc.global_elem_offset   = 0u;
            desc.dst_hbm_va           = h.dst_va;
            desc.rx_scratch_base_va   = rx_scratch_[h.rank].dev_va;
            desc.rx_slot_stride_bytes = rx_slot_bytes_;
            desc.self_copied_to_slot  = false;
            desc.fuse_residual_add    = false;
            desc.residual_hbm_va      = 0ULL;
            desc.algorithm            = DeterministicArAlgorithm::DirectFullMesh;
            desc.elem_bytes           = elem_bytes;
            for (uint32_t s = 0u; s < world_size_; ++s) {
                desc.slot_hbm_vas[s] = (s == h.rank) ? h.src_va : roce_peer_rx_va(h.rank, s);
            }
            ok = invoke_reduce_safe(reduce_fn, desc, err_msg);
            if (ok) {
                ok = hooks_sync
                    ? invoke_wait_safe_with_contract(wait_ptr, h.rank, red_deadline, true, err_msg)
                    : invoke_wait_safe(wait_ptr, h.rank, red_deadline, err_msg);
            }
        }
        const uint64_t fp_exit = make_chunk_phase_fp(
            DeterministicArAlgorithm::DirectFullMesh, 0x02u, 0u, h.chunk0);
        if (!det_barrier_all_ok(h.rank, ok, fp_exit, make_phase_deadline(h.timeout_ms), true, err_msg)) {
            if (ok && err_msg && err_msg->empty()) {
                *err_msg = "Peer rank failed during async DirectFullMesh deterministic AllReduce";
            }
            return false;
        }
    }

    // Drain any remaining chunks synchronously when count > max_chunk.
    uint64_t shifted_dsts[ge::kMaxWorldSize]{};
    for (size_t off = h.chunk0; off < h.count; off += h.max_chunk) {
        const size_t chunk = std::min(h.max_chunk, h.count - off);
        DeterministicElemSpan span{};
        if (!checked_deterministic_elem_span(off, chunk, elem_bytes, &span)) {
            if (err_msg) *err_msg = "Async FP32 tail chunk byte span overflow";
            det_poisoned_.store(true, std::memory_order_release);
            return false;
        }
        bool tail_ok = false;
        if (h.use_rs_ag && chunk >= static_cast<size_t>(world_size_) * kG2DetShardAlignElems) {
            for (uint32_t r = 0u; r < world_size_; ++r) {
                shifted_dsts[r] = h.pub_dsts[r] + span.byte_offset;
            }
            tail_ok = det_chunk_scatter_gather_elems(
                h.rank, h.src_va + span.byte_offset, h.dst_va + span.byte_offset,
                0ULL, shifted_dsts, off, chunk, elem_bytes, false, hooks_sync,
                reduce_fn, wait_ptr, h.timeout_ms, err_msg);
        } else {
            tail_ok = det_chunk_direct_mesh_elems(
                h.rank, h.src_va + span.byte_offset, h.dst_va + span.byte_offset,
                0ULL, off, chunk, elem_bytes, false, hooks_sync,
                reduce_fn, wait_ptr, h.timeout_ms, err_msg);
        }
        if (!tail_ok) {
            det_poisoned_.store(true, std::memory_order_release);
            return false;
        }
    }
    return true;
}

void RoceOrShmCollective::abort_inflight_fp32_deterministic_rank(AsyncFp32ArHandle& h) noexcept {
    if (!h.active) return;
    h.active = false;
    if (!h.world_single && h.rank < world_size_) {
        (void)drain_rank_cqs_nonblocking(h.rank);
        det_poisoned_.store(true, std::memory_order_release);
    }
}

void RoceOrShmCollective::abort_inflight_bf16_deterministic_rank(AsyncFp32ArHandle& h) noexcept {
    abort_inflight_fp32_deterministic_rank(h);
}

DirectRoceCard* RoceOrShmCollective::roce_card(uint32_t rank) noexcept {
    return (rank < roce_cards_.size()) ? roce_cards_[rank] : nullptr;
}

uint64_t RoceOrShmCollective::roce_peer_rx_va(uint32_t dst_rank, uint32_t src_rank) const noexcept {
    if (dst_rank >= rx_scratch_.size() || src_rank >= world_size_ || !rx_scratch_[dst_rank].valid()) {
        return 0ULL;
    }
    return rx_scratch_[dst_rank].dev_va + static_cast<uint64_t>(src_rank) * rx_slot_bytes_;
}

bool RoceOrShmCollective::rdma_write_striped(uint32_t src_rank,
                                             uint32_t dst_rank,
                                             uint64_t src_hbm_va,
                                             uint64_t dst_hbm_va,
                                             uint32_t bytes,
                                             uint16_t reduction_cfg,
                                             double timeout_ms,
                                             std::string* err_msg) {
    if (backend_ != RoceBackendKind::DirectHblRoce || src_rank >= world_size_ ||
        dst_rank >= world_size_ || src_rank == dst_rank || active_links_per_peer_ == 0u) {
        if (err_msg) *err_msg = "rdma_write_striped requires active DirectHblRoce backend";
        return false;
    }
    if (bytes == 0u) return true;

    DirectRoceCard* sc = roce_cards_[src_rank];
    DirectRoceCard* dc = roce_cards_[dst_rank];
    const RdmaStripedPlan plan = compute_rdma_striped_plan(bytes, active_links_per_peer_);
    int qidxs[kG2LinksPerPeer]{};
    uint32_t src_nics[kG2LinksPerPeer]{};
    uint32_t dst_nics[kG2LinksPerPeer]{};
    uint32_t exp_one[kG2LinksPerPeer]{};
    for (uint32_t l = 0u; l < plan.used_links; ++l) {
        const uint32_t off = plan.stripes[l].offset_bytes;
        const uint32_t len = plan.stripes[l].length_bytes;
        const int qidx = peer_qps_[src_rank][dst_rank][l];
        if (!sc->post_rdma_write(qidx,
                                 src_hbm_va + off,
                                 dst_hbm_va + off,
                                 len,
                                 reduction_cfg,
                                 G2NicCmplMode::kCqUsr,
                                 0u, 0u,
                                 (src_rank << 16) | l,
                                 true,
                                 err_msg)) {
            return false;
        }
        qidxs[l] = qidx;
        src_nics[l] = peer_nics_[src_rank][dst_rank][l];
        dst_nics[l] = peer_nics_[dst_rank][src_rank][l];
        exp_one[l] = 1u;
    }
    if (!sc->ring_doorbell_batch(qidxs, plan.used_links, timeout_ms, err_msg)) return false;

    // Harvest 1 requester CQE on src and 1 responder CQE on dst per active link (round-robin).
    if (!sc->poll_cq_batch_spin(src_nics, exp_one, plan.used_links, timeout_ms, err_msg)) return false;
    if (!dc->poll_cq_batch_spin(dst_nics, exp_one, plan.used_links, timeout_ms, err_msg)) return false;
    return true;
}

bool RoceOrShmCollective::allreduce_device_bf16_rank(uint32_t rank,
                                                     uint64_t dev_act_va,
                                                     size_t numel,
                                                     bool use_hw_bf16_add,
                                                     double timeout_ms,
                                                     std::string* err_msg,
                                                     const uint64_t* all_dst_hbm_vas_opt,
                                                     bool caller_ok) {
    if (rank >= world_size_) {
        if (err_msg) *err_msg = "rank out of range";
        return false;
    }
    if (world_size_ == 1u) {
        if (!caller_ok) {
            if (err_msg) *err_msg = "Caller preflight check failed (caller_ok=false)";
            return false;
        }
        return true;
    }

    if (backend_ != RoceBackendKind::DirectHblRoce) {
        if (numel == 0u) return true;
        if (numel > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
            if (err_msg) *err_msg = "numel byte-size overflow";
            return false;
        }
        return shm_.allreduce_device_bf16_rank(rank, *cards_[rank], dev_act_va, numel, err_msg);
    }

    // Pass-6 P6-17 opt-in deterministic fixed-order RDMA path (never silently degrades to
    // unordered HW BF16 ADD!). Routes through unified consensus so ranks never split between
    // FastArShm and returning false (verified).
    if (deterministic_fixed_order_) {
        if (!(timeout_ms > 0.0) || !std::isfinite(timeout_ms)) {
            if (err_msg) *err_msg = "timeout_ms must be finite and > 0";
            return false;
        }
        const uint64_t dst_va = all_dst_hbm_vas_opt ? all_dst_hbm_vas_opt[rank] : dev_act_va;
        if (det_poisoned_.load(std::memory_order_acquire)) {
            if (!all_dst_hbm_vas_opt && !synthetic_mode_ && numel > 0u) {
                return shm_.allreduce_device_bf16_rank(rank, *cards_[rank], dev_act_va, numel, err_msg);
            }
            if (err_msg) {
                *err_msg = "Deterministic RoCE collective poisoned (fail-closed to caller FastArShm)";
            }
            return false;
        }
        if (!det_reduce_fn_) {
            const uint32_t cslot = static_cast<uint32_t>(roce_bar_.generation() & 1ULL);
            const bool dst_eq_src = (dst_va == dev_act_va);
            det_slots_[cslot][rank].numel.store(static_cast<uint64_t>(numel), std::memory_order_release);
            det_slots_[cslot][rank].ok.store((dst_eq_src && caller_ok) ? 1u : 0u, std::memory_order_release);
            if (!roce_bar_.arrive_and_wait_for(std::max(0.0, timeout_ms))) {
                det_poisoned_.store(true, std::memory_order_release);
                if (err_msg) *err_msg = "Timed out at deterministic no-hook fallback barrier";
                return false;
            }
            const uint64_t ref_n = det_slots_[cslot][0].numel.load(std::memory_order_acquire);
            bool all_inplace = true;
            bool all_same_n  = true;
            for (uint32_t r = 0u; r < world_size_; ++r) {
                if (det_slots_[cslot][r].ok.load(std::memory_order_acquire) == 0u) all_inplace = false;
                if (det_slots_[cslot][r].numel.load(std::memory_order_acquire) != ref_n) all_same_n = false;
            }
            if (!all_same_n) {
                if (err_msg) *err_msg = "Cross-rank numel mismatch in deterministic no-hook fallback";
                return false;
            }
            if (!all_inplace && !caller_ok) {
                if (err_msg) *err_msg = "Caller preflight check failed (caller_ok=false)";
                return false;
            }
            if (numel == 0u) return all_inplace;
            if (all_inplace && !synthetic_mode_) {
                return shm_.allreduce_device_bf16_rank(rank, *cards_[rank], dev_act_va, numel, err_msg);
            }
            if (err_msg) {
                *err_msg = "deterministic_fixed_order enabled without registered "
                           "DeterministicDeviceReduceFn (fail-closed to caller FastArShm)";
            }
            return false;
        }
        return allreduce_device_bf16_deterministic_rank(
            rank, dev_act_va, dst_va, numel, timeout_ms, err_msg, nullptr, all_dst_hbm_vas_opt,
            0ULL, DeterministicArAlgorithm::Auto, nullptr, caller_ok);
    }

    if (numel == 0u) return true;
    if (numel > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        if (err_msg) *err_msg = "numel byte-size overflow";
        return false;
    }

    const size_t total_bytes = numel * sizeof(uint16_t);
    if (total_bytes > rx_slot_bytes_ || total_bytes > std::numeric_limits<uint32_t>::max()) {
        if (all_dst_hbm_vas_opt && all_dst_hbm_vas_opt[rank] != dev_act_va) {
            if (err_msg) *err_msg = "Payload exceeds rx_slot_bytes for unordered RoCE HW BF16 ADD";
            return false;
        }
        return shm_.allreduce_device_bf16_rank(rank, *cards_[rank], dev_act_va, numel, err_msg);
    }
    const uint32_t bytes = static_cast<uint32_t>(total_bytes);

    const bool direct_hw_add = use_hw_bf16_add && (all_dst_hbm_vas_opt != nullptr);
    if (!direct_hw_add) {
        // Without caller-supplied per-rank destination VAs for NIC in-flight BF16 ADD,
        // fail closed cleanly to `FastArShm` rather than issuing excluded `network_edma_0`
        // scheduler ARC packets.
        return shm_.allreduce_device_bf16_rank(rank, *cards_[rank], dev_act_va, numel, err_msg);
    }

    DirectRoceCard* my_rc = roce_cards_[rank];
    const RdmaStripedPlan plan = compute_rdma_striped_plan(bytes, active_links_per_peer_);
    const uint16_t red_cfg = g2_encode_nic_reduction(G2NicReductionDt::kBf16, G2NicReductionOp::kAdd);
    auto fail_hw_add = [&](const char* fallback_msg) -> bool {
        // Drain ready CQEs on this rank, latch poison, and abort `roce_bar_` immediately so
        // peer TP4 ranks waiting on Stage 1 or Stage 4 never hang (verified).
        (void)drain_rank_cqs_nonblocking(rank);
        det_poisoned_.store(true, std::memory_order_release);
        roce_bar_.abort();
        if (err_msg && err_msg->empty()) *err_msg = fallback_msg;
        return false;
    };

    if (!(timeout_ms > 0.0) || !std::isfinite(timeout_ms)) {
        return fail_hw_add("timeout_ms must be finite and > 0 for RoCE HW BF16 ADD");
    }

    // Stage 1: Wait until all ranks' input and output tensors are ready in HBM (bounded + abortable).
    if (!roce_bar_.arrive_and_wait_for(timeout_ms)) {
        return fail_hw_add("Timed out or aborted at RoCE HW BF16 ADD entry barrier");
    }

    // Stage 2: Post all `(W-1) * L` WQEs with HW BF16 ADD, ONE `_mm_sfence()`, burst doorbells.
    int batch_qps[kG2MaxNics]{};
    uint32_t poll_nics[kG2MaxNics]{};
    uint32_t poll_exp[kG2MaxNics]{};
    size_t n_links = 0u;
    for (uint32_t peer = 0u; peer < world_size_; ++peer) {
        if (peer == rank) continue;
        const uint64_t dst_va = all_dst_hbm_vas_opt[peer];
        for (uint32_t l = 0u; l < plan.used_links; ++l) {
            const uint32_t off = plan.stripes[l].offset_bytes;
            const uint32_t len = plan.stripes[l].length_bytes;
            const int qidx = peer_qps_[rank][peer][l];
            if (!my_rc->post_rdma_write(qidx,
                                        dev_act_va + off,
                                        dst_va + off,
                                        len,
                                        red_cfg,
                                        G2NicCmplMode::kCqUsr,
                                        0u, 0u,
                                        (rank << 16) | l,
                                        true,
                                        err_msg)) {
                return fail_hw_add("RoCE HW BF16 ADD post_rdma_write failed");
            }
            batch_qps[n_links] = qidx;
            poll_nics[n_links] = peer_nics_[rank][peer][l];
            poll_exp[n_links]  = 2u;
            ++n_links;
        }
    }
    if (n_links > 0u) {
        if (!my_rc->ring_doorbell_batch(batch_qps, n_links, timeout_ms, err_msg)) {
            return fail_hw_add("RoCE HW BF16 ADD ring_doorbell_batch failed");
        }
        // Stage 3: Round-robin harvest of 1 req + 1 res CQE per active link (1 batched CI MMIO/link).
        if (!my_rc->poll_cq_batch_spin(poll_nics, poll_exp, n_links, timeout_ms, err_msg)) {
            return fail_hw_add("RoCE HW BF16 ADD poll_cq_batch_spin failed");
        }
    }

    // Stage 4: Bounded + abortable exit barrier matching Stage 1 (zero peer hang on failure).
    if (!roce_bar_.arrive_and_wait_for(timeout_ms)) {
        return fail_hw_add("Timed out or aborted at RoCE HW BF16 ADD exit barrier");
    }
    return true;
}

bool RoceOrShmCollective::alltoall_roce_rank(uint32_t rank,
                                             const uint64_t* send_hbm_vas,
                                             const uint32_t* send_bytes,
                                             const uint64_t* peer_dst_vas_opt,
                                             uint32_t*       recv_bytes_out,
                                             uint64_t*       recv_hbm_vas_out,
                                             double          timeout_ms,
                                             std::string*    err_msg) {
    if (rank >= world_size_ || world_size_ == 0u ||
        !send_hbm_vas || !send_bytes || !recv_bytes_out || !recv_hbm_vas_out ||
        !(timeout_ms > 0.0) || !std::isfinite(timeout_ms)) {
        if (err_msg) *err_msg = "alltoall_roce_rank: invalid arguments";
        return false;
    }
    if (world_size_ == 1u) {
        recv_bytes_out[0]   = send_bytes[0];
        recv_hbm_vas_out[0] = send_hbm_vas[0];
        return true;
    }
    if (det_poisoned_.load(std::memory_order_acquire)) {
        if (err_msg) *err_msg = "alltoall_roce_rank: collective is poisoned";
        return false;
    }
    if (!synthetic_mode_ && backend_ != RoceBackendKind::DirectHblRoce) {
        if (err_msg) *err_msg = "alltoall_roce_rank requires DirectHblRoce or SyntheticRoceMesh backend";
        return false;
    }

    const auto deadline = make_phase_deadline(timeout_ms);
    bool local_ok = (active_links_per_peer_ > 0u) &&
                    (synthetic_mode_ || (rank < roce_cards_.size() && roce_cards_[rank] != nullptr));
    for (uint32_t p = 0u; p < world_size_; ++p) {
        const uint32_t sb = send_bytes[p];
        if (sb > rx_slot_bytes_) {
            local_ok = false;
            if (err_msg && err_msg->empty()) {
                *err_msg = "alltoall_roce_rank: send_bytes[" + std::to_string(p) + "]=" +
                           std::to_string(sb) + " exceeds rx_slot_bytes=" + std::to_string(rx_slot_bytes_);
            }
        }
        if (sb > 0u && (send_hbm_vas[p] == 0ULL || is_va_in_card_sram(rank, send_hbm_vas[p], sb))) {
            local_ok = false;
            if (err_msg && err_msg->empty()) {
                *err_msg = "alltoall_roce_rank: invalid or SRAM send_hbm_vas[" + std::to_string(p) + "]";
            }
        }
        ep_a2a_len_[rank][p].store(sb, std::memory_order_release);
    }
    ep_a2a_ok_[rank].store(local_ok ? 1u : 0u, std::memory_order_release);

    if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(deadline))) {
        roce_bar_.abort();
        if (err_msg && err_msg->empty()) *err_msg = "alltoall_roce_rank: entry barrier timeout";
        return false;
    }

    bool all_ok = true;
    uint32_t rx_bytes[ge::kMaxWorldSize]{};
    for (uint32_t s = 0u; s < world_size_; ++s) {
        if (ep_a2a_ok_[s].load(std::memory_order_acquire) == 0u) all_ok = false;
        rx_bytes[s]         = ep_a2a_len_[s][rank].load(std::memory_order_acquire);
        recv_bytes_out[s]   = rx_bytes[s];
        recv_hbm_vas_out[s] = (s == rank) ? send_hbm_vas[rank] : roce_peer_rx_va(rank, s);
    }
    if (!all_ok) {
        if (err_msg && err_msg->empty()) *err_msg = "alltoall_roce_rank: peer rejected entry validation";
        return false;
    }

    // Synthetic CPU-only mesh path (W=2, 4, 8 unit tests without live NICs).
    if (synthetic_mode_) {
        for (uint32_t peer = 0u; peer < world_size_; ++peer) {
            if (peer == rank) continue;
            const uint32_t tx_b = send_bytes[peer];
            if (tx_b == 0u) continue;
            const uint64_t dst_va = peer_dst_vas_opt ? peer_dst_vas_opt[peer]
                                                     : roce_peer_rx_va(peer, rank);
            if (dst_va == 0ULL) {
                all_ok = false;
                break;
            }
            std::memcpy(reinterpret_cast<uint8_t*>(dst_va),
                        reinterpret_cast<const uint8_t*>(send_hbm_vas[peer]),
                        static_cast<size_t>(tx_b));
        }
        ep_a2a_ok_[rank].store(all_ok ? 1u : 0u, std::memory_order_release);
        if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(deadline))) {
            roce_bar_.abort();
            return false;
        }
        for (uint32_t s = 0u; s < world_size_; ++s) {
            if (ep_a2a_ok_[s].load(std::memory_order_acquire) == 0u) all_ok = false;
        }
        return all_ok;
    }

    // Live Direct RoCEv2 device-to-device HBM->NIC->HBM variable-size All-to-All.
    const uint8_t seq7 = static_cast<uint8_t>(roce_bar_.generation() & 0x7Fu);
    DirectRoceCard* my_rc = roce_cards_[rank];
    int batch_qps[kG2MaxNics]{};
    uint32_t poll_nics[kG2MaxNics]{};
    G2NicCqeCheckSpec poll_specs[kG2MaxNics]{};
    size_t n_tx = 0u;
    size_t n_poll = 0u;
    bool ok = true;

    for (uint32_t peer = 0u; peer < world_size_ && ok; ++peer) {
        if (peer == rank) continue;
        const uint32_t tx_b = send_bytes[peer];
        const uint32_t rx_b = rx_bytes[peer];
        if (tx_b == 0u && rx_b == 0u) continue;
        const RdmaStripedPlan tx_plan = (tx_b > 0u)
                                            ? compute_rdma_striped_plan(tx_b, active_links_per_peer_)
                                            : RdmaStripedPlan{};
        const RdmaStripedPlan rx_plan = (rx_b > 0u)
                                            ? compute_rdma_striped_plan(rx_b, active_links_per_peer_)
                                            : RdmaStripedPlan{};
        const uint32_t max_l = std::max(tx_plan.used_links, rx_plan.used_links);
        const uint64_t peer_dst = (peer_dst_vas_opt && peer_dst_vas_opt[peer] != 0ULL)
                                      ? peer_dst_vas_opt[peer]
                                      : roce_peer_rx_va(peer, rank);
        for (uint32_t l = 0u; l < max_l; ++l) {
            const int qidx = peer_qps_[rank][peer][l];
            const uint32_t nic = peer_nics_[rank][peer][l];
            const DirectRoceQpState* qs = my_rc->qp_state(qidx);
            if (!qs || qs->qp_num == 0u) {
                if (err_msg) *err_msg = "alltoall_roce_rank: invalid peer QP on nic=" + std::to_string(nic);
                ok = false;
                break;
            }
            const bool do_tx = (l < tx_plan.used_links);
            const bool do_rx = (l < rx_plan.used_links);
            if (do_tx) {
                const uint32_t off = tx_plan.stripes[l].offset_bytes;
                const uint32_t len = tx_plan.stripes[l].length_bytes;
                const uint32_t tx_tag = g2_encode_det_cqe_tag(
                    seq7, static_cast<uint8_t>(rank), kG2DetPhaseEpAllToAll, static_cast<uint8_t>(l));
                if (!my_rc->post_rdma_write(qidx, send_hbm_vas[peer] + off, peer_dst + off, len,
                                            /*reduction_cfg=*/0u, G2NicCmplMode::kCqUsr,
                                            0u, 0u, tx_tag, true, err_msg)) {
                    ok = false;
                    break;
                }
                batch_qps[n_tx++] = qidx;
            }
            poll_nics[n_poll] = nic;
            G2NicCqeCheckSpec& sp = poll_specs[n_poll];
            sp.expected_req_cqes = do_tx ? 1u : 0u;
            sp.expected_res_cqes = do_rx ? 1u : 0u;
            sp.check_qpn         = true;
            sp.expected_qpn      = qs->qp_num;
            sp.check_res_tag     = do_rx;
            sp.expected_res_tag  = do_rx ? g2_encode_det_cqe_tag(
                seq7, static_cast<uint8_t>(peer), kG2DetPhaseEpAllToAll, static_cast<uint8_t>(l)) : 0u;
            sp.res_tag_mask      = 0x7FFFFFFFu;
            ++n_poll;
        }
    }

    if (ok && n_tx > 0u) {
        ok = my_rc->ring_doorbell_batch(batch_qps, n_tx, remaining_phase_ms(deadline), err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }
    if (ok && n_poll > 0u) {
        ok = my_rc->poll_cq_batch_spin_checked(poll_nics, poll_specs, n_poll, remaining_phase_ms(deadline), err_msg);
        if (!ok) (void)drain_rank_cqs_nonblocking(rank);
    }

    ep_a2a_ok_[rank].store(ok ? 1u : 0u, std::memory_order_release);
    if (!roce_bar_.arrive_and_wait_for(remaining_phase_ms(deadline))) {
        det_poisoned_.store(true, std::memory_order_release);
        roce_bar_.abort();
        if (err_msg && err_msg->empty()) *err_msg = "alltoall_roce_rank: exit barrier timeout";
        return false;
    }
    for (uint32_t s = 0u; s < world_size_; ++s) {
        if (ep_a2a_ok_[s].load(std::memory_order_acquire) == 0u) ok = false;
    }
    if (!ok) {
        det_poisoned_.store(true, std::memory_order_release);
    }
    return ok;
}

} // namespace banz
