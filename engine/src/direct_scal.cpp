// SPDX-License-Identifier: Apache-2.0
#include "banz/direct_scal.hpp"
#include "banz/fast_ar_shm.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ge {

namespace {

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

inline uint64_t splitmix64_hash(uint64_t x) noexcept {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline bool non_empty_cstr(const char* s) noexcept {
    return s != nullptr && s[0] != '\0';
}

bool validate_manifest_json_file(const std::filesystem::path& manifest_path, std::string& err) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(manifest_path, ec)) {
        err = "manifest.json not found at " + manifest_path.string();
        return false;
    }
    std::ifstream ifs(manifest_path, std::ios::binary);
    if (!ifs) {
        err = "failed to open " + manifest_path.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();
    const size_t first = text.find_first_not_of(" \t\r\n");
    const size_t last  = text.find_last_not_of(" \t\r\n");
    if (first == std::string::npos || text[first] != '{' || text[last] != '}') {
        err = "manifest.json is not a valid JSON object: " + manifest_path.string();
        return false;
    }
    if (text.find("\"ranks\"") == std::string::npos && text.find("\"bnzw\"") == std::string::npos) {
        err = "manifest.json missing expected bnzw/ranks metadata: " + manifest_path.string();
        return false;
    }
    return true;
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a <= 1ull) ? v : ((v + a - 1ull) & ~(a - 1ull));
}

} // namespace

// Fail-closed module selection honoring `BANZ_ALLOWED_MODULES` (default "4,5,6,7" = Node A ONLY).
bool resolve_module_id_for_rank(uint32_t rank, uint32_t& out_module_id, std::string& err) {
    const char* raw_env = std::getenv("BANZ_ALLOWED_MODULES");
    const char* spec = raw_env ? raw_env : DirectScalCard::kDefaultAllowedModules;
    if (spec[0] == '\0') {
        err = "BANZ_ALLOWED_MODULES is empty (fail-closed Node B guard)";
        return false;
    }
    std::vector<uint32_t> allowed;
    const std::string s(spec);
    size_t pos = 0u;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ',' || s[pos] == ' ' || s[pos] == '\t' ||
                                  s[pos] == '\r' || s[pos] == '\n')) {
            ++pos;
        }
        if (pos >= s.size()) break;
        size_t end = s.find(',', pos);
        if (end == std::string::npos) end = s.size();
        std::string tok = s.substr(pos, end - pos);
        pos = end + 1u;
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t' ||
                                tok.back() == '\r' || tok.back() == '\n')) {
            tok.pop_back();
        }
        if (tok.empty()) continue;
        bool all_digits = true;
        for (char c : tok) {
            if (c < '0' || c > '9') {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) continue;
        errno = 0;
        char* p_end = nullptr;
        const unsigned long val = std::strtoul(tok.c_str(), &p_end, 10);
        if (errno == 0 && p_end == tok.c_str() + tok.size() && val <= 63UL) {
            allowed.push_back(static_cast<uint32_t>(val));
        }
    }
    if (allowed.empty()) {
        err = "No valid module IDs parsed from BANZ_ALLOWED_MODULES=\"" + s + "\" (fail-closed)";
        return false;
    }
    if (rank >= allowed.size()) {
        err = "Rank " + std::to_string(rank) + " exceeds allowed module count " +
              std::to_string(allowed.size()) + " in BANZ_ALLOWED_MODULES=\"" + s + "\"";
        return false;
    }
    out_module_id = allowed[rank];
    return true;
}

namespace {

std::string locate_tpc_elf_dir(const std::filesystem::path& bnzw_dir,
                               const std::filesystem::path& spec_path,
                               std::vector<std::string>& searched) {
    std::error_code ec;
    auto try_dir = [&](const std::filesystem::path& p) -> std::string {
        if (p.empty()) return {};
        searched.push_back(p.string());
        if (std::filesystem::is_directory(p, ec)) {
            return p.string();
        }
        return {};
    };
    if (const char* env_dir = std::getenv("BANZ_TPC_ELF_DIR"); non_empty_cstr(env_dir)) {
        return try_dir(std::filesystem::path(env_dir));
    }
    if (auto d = try_dir(bnzw_dir / "tpc_elfs"); !d.empty()) return d;
    if (bnzw_dir.has_parent_path()) {
        if (auto d = try_dir(bnzw_dir.parent_path() / "tpc_elfs"); !d.empty()) return d;
    }
    if (!spec_path.empty() && spec_path.has_parent_path()) {
        const auto sp_dir = spec_path.parent_path();
        if (auto d = try_dir(sp_dir / "tpc_elfs"); !d.empty()) return d;
        if (sp_dir.has_parent_path()) {
            if (auto d = try_dir(sp_dir.parent_path() / "tpc_elfs"); !d.empty()) return d;
            if (auto d = try_dir(sp_dir.parent_path() / "kernels" / "build"); !d.empty()) return d;
        }
    }
    return {};
}

} // namespace

bool upload_tpc_registry_to_hbm(DirectScalCard& card,
                                TpcKernelRegistry& reg,
                                HbmAlloc& out_arena,
                                std::string* err_msg) {
    out_arena = HbmAlloc{};
    if (!card.is_open() || card.poisoned()) {
        if (err_msg) *err_msg = "DirectScalCard is not open or is poisoned";
        return false;
    }
    if (!card.scratch_host_ptr() || card.scratch_dev_va() == 0ull || card.scratch_bytes() == 0ull) {
        if (err_msg) *err_msg = "DirectScalCard scratch staging buffer is unavailable";
        return false;
    }

    struct PendingKernel {
        TpcKernelImage image;
        uint64_t       rel_off = 0ull;
    };
    std::vector<PendingKernel> pending;
    uint64_t total_bytes = 0ull;
    const auto enqueue_slot = [&](const char* kname) {
        const TpcKernelSlot* slot = reg.find(kname);
        if (slot != nullptr && slot->loaded && !slot->image.text_bytes.empty()) {
            PendingKernel pk{};
            pk.image   = slot->image;
            pk.rel_off = total_bytes;
            total_bytes = align_up_u64(total_bytes + pk.image.text_bytes.size(), 256ull);
            pending.push_back(std::move(pk));
        }
    };
    for (const char* kname : kCanonicalTpcKernels) {
        enqueue_slot(kname);
    }
    enqueue_slot(kAttnDecodeSinkBf16MtpKernel);
    if (pending.empty() || total_bytes == 0ull) {
        return true;
    }

    HbmAlloc arena = card.alloc_hbm(total_bytes, err_msg);
    if (!arena.valid()) {
        return false;
    }

    const uint64_t max_chunk = card.scratch_bytes();
    for (const auto& pk : pending) {
        const uint8_t* src = pk.image.text_bytes.data();
        const uint64_t len = pk.image.text_bytes.size();
        uint64_t off = 0ull;
        while (off < len) {
            const uint64_t chunk = std::min<uint64_t>(max_chunk, len - off);
            std::memcpy(card.scratch_host_ptr(), src + off, static_cast<size_t>(chunk));
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!card.memcpy_h2d(arena.dev_va + pk.rel_off + off,
                                 card.scratch_dev_va(),
                                 chunk,
                                 nullptr,
                                 err_msg)) {
                card.free_hbm(arena);
                return false;
            }
            off += chunk;
        }
        if (!reg.register_image(pk.image, arena.dev_va + pk.rel_off, err_msg, nullptr)) {
            card.free_hbm(arena);
            return false;
        }
    }

    // Bump `kernel_epoch` & force TPC I-cache invalidation across all 24 TPCs after upload.
    card.invalidate_tpc_icache();
    out_arena = arena;
    return true;
}

namespace {

std::string join_errors(const std::vector<std::string>& errs, size_t max_show = 4u) {
    std::ostringstream oss;
    const size_t n = std::min<size_t>(errs.size(), max_show);
    for (size_t i = 0; i < n; ++i) {
        if (i > 0u) oss << "; ";
        oss << errs[i];
    }
    if (errs.size() > max_show) {
        oss << " (+" << (errs.size() - max_show) << " more)";
    }
    return oss.str();
}

} // namespace

DirectScalRuntime::DirectScalRuntime(const GeEngineConfig& cfg)
    : cfg_(cfg),
      sram_base_addr_(cfg.dry_run_cpu_only ? kSyntheticCpuSramBaseAddr : 0ull),
      sram_size_bytes_(cfg.dry_run_cpu_only ? kSramTotalBytes : 0ull),
      sram_(sram_base_addr_,
            cfg.dry_run_cpu_only ? kSramTotalBytes : kSramReservedBottom,
            kSramReservedBottom),
      kv_pool_(cfg.kv_hbm_blocks, cfg.kv_host_blocks, cfg.world_size, cfg.tp8_lane_or_kv != 0u) {}

DirectScalRuntime::~DirectScalRuntime() {
    shutdown();
}

void DirectScalRuntime::shutdown() noexcept {
    bg_stop_.store(true, std::memory_order_release);
    if (bg_work_thread_.joinable()) {
        bg_work_thread_.join();
    }
    // Destroy StepExecutor BEFORE closing DirectScalCard so cached PreparedLaunches free cleanly.
    step_exec_.reset();
    live_bufs_ = banz::LiveStepBuffers{};
    live_weights_.release();
    if (live_card_) {
        live_card_->free_hbm(live_tpc_text_arena_);
        live_card_->set_abort(nullptr, 0ull);
        live_card_->close();
        live_card_.reset();
    } else {
        live_tpc_text_arena_ = HbmAlloc{};
    }
    if (abort_coord_) {
        abort_coord_->close();
        abort_coord_.reset();
    }
    abort_epoch_  = 0ull;
    model_loaded_ = false;
    loader_.close();
    if (!cfg_.dry_run_cpu_only) {
        sram_base_addr_  = 0ull;
        sram_size_bytes_ = 0ull;
    }
}

GeStatus DirectScalRuntime::fail(GeStatus st, const std::string& msg) {
    last_error_ = msg;
    return st;
}

void DirectScalRuntime::set_sram_base_addr(uint64_t base_addr) {
    const uint64_t sz = (sram_size_bytes_ > kSramReservedBottom) ? sram_size_bytes_ : kSramTotalBytes;
    set_sram_window(base_addr, sz);
}

void DirectScalRuntime::set_sram_window(uint64_t base_addr, uint64_t size_bytes) {
    sram_base_addr_  = base_addr;
    sram_size_bytes_ = size_bytes;
    const uint64_t effective = (size_bytes > kSramReservedBottom) ? size_bytes : kSramReservedBottom;
    sram_ = SramArena(sram_base_addr_, effective, kSramReservedBottom);
}

GeStatus DirectScalRuntime::init() {
    clear_error();
    if (!is_valid_world_size(cfg_.world_size) || cfg_.rank >= cfg_.world_size) {
        return fail(GE_ERR_INVALID_ARG,
                    "invalid topology: world_size=" + std::to_string(cfg_.world_size) +
                        " rank=" + std::to_string(cfg_.rank));
    }
    if (cfg_.kv_block_tokens == 0u || (cfg_.kv_block_tokens % kCanonicalKvBlockTokens) != 0u) {
        return fail(GE_ERR_INVALID_ARG,
                    "kv_block_tokens must be a positive multiple of 128 (got " +
                        std::to_string(cfg_.kv_block_tokens) + ")");
    }
    if (cfg_.world_size >= 8u && cfg_.tp8_lane_or_kv == 0u) {
        // Hard fail-closed guard: TP8 MUST enable lane_or KV ownership to prevent 47% silent zeroing.
        return fail(GE_ERR_INVALID_ARG,
                    "TP8 requires tp8_lane_or_kv=1 (lane_or KV ownership contract)");
    }

    if (cfg_.dry_run_cpu_only) {
        return GE_OK;
    }

#if defined(__unix__)
    shutdown();

    uint32_t module_id = 0u;
    std::string merr;
    if (!resolve_module_id_for_rank(cfg_.rank, module_id, merr)) {
        return fail(GE_ERR_NO_DEVICE, "init: " + merr);
    }

    auto card = std::make_unique<DirectScalCard>();
    std::string oerr;
    if (!card->open(module_id, &oerr)) {
        return fail(GE_ERR_NO_DEVICE, "init: " + oerr);
    }

    // Opus A P0-2: query live SRAM base AND usable size from the opened DirectScalCard.
    const std::optional<SramWindow> win = query_sram_window(*card);
    if (!win.has_value() || !win->valid() || win->bytes <= kSramReservedBottom) {
        card->close();
        return fail(GE_ERR_SCAL,
                    "init: query_sram_window returned invalid live SRAM base/size for module " +
                        std::to_string(module_id));
    }

    // Opus A P0-4: wire cross-rank AbortCoordinator + background `scal_bg_workV2` poller (5 ms).
    auto ac = std::make_unique<AbortCoordinator>();
    const char* shm_env = std::getenv("BANZ_ABORT_SHM_NAME");
    if (cfg_.world_size > 1u && non_empty_cstr(shm_env)) {
        std::string aerr;
        if (!ac->init_shm(shm_env, /*create_and_reset=*/(cfg_.rank == 0u), cfg_.rank, &aerr)) {
            card->close();
            return fail(GE_ERR_SCAL, "init: AbortCoordinator::init_shm failed: " + aerr);
        }
    } else if (!ac->init_in_process(cfg_.rank)) {
        card->close();
        return fail(GE_ERR_INTERNAL, "init: AbortCoordinator::init_in_process failed");
    }

    const uint64_t epoch = ac->current_epoch();
    card->set_abort(ac.get(), epoch);

    live_card_   = std::move(card);
    abort_coord_ = std::move(ac);
    abort_epoch_ = epoch;
    set_sram_window(win->base, win->bytes);

    bg_stop_.store(false, std::memory_order_release);
    DirectScalCard* const card_ptr = live_card_.get();
    AbortCoordinator* const ac_ptr = abort_coord_.get();
    bg_work_thread_ = std::thread([this, card_ptr, ac_ptr, epoch]() {
        const ScalBgWorkV2Fn fn_bg = card_ptr->scal_bg_work_v2_fn();
        void* const scal_h = card_ptr->scal_handle();
        while (!bg_stop_.load(std::memory_order_acquire)) {
            if (ac_ptr != nullptr && scal_h != nullptr && fn_bg != nullptr) {
                (void)ac_ptr->poll_scal_bg_work(scal_h, fn_bg, nullptr);
            }
            if (ac_ptr != nullptr && ac_ptr->is_aborted(epoch)) {
                card_ptr->mark_poisoned();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    return GE_OK;
#else
    return fail(GE_ERR_NO_DEVICE, "live Direct-SCAL execution is only supported on Linux Gaudi hosts");
#endif
}

GeStatus DirectScalRuntime::load_model(const char* bnzw_dir,
                                       const char* mme_cache_path,
                                       const char* spec_json_path) {
    clear_error();
    const bool has_bnzw = non_empty_cstr(bnzw_dir);
    const bool has_mme  = non_empty_cstr(mme_cache_path);
    const bool has_spec = non_empty_cstr(spec_json_path);

    if (!has_bnzw && !has_spec) {
        return fail(GE_ERR_INVALID_ARG,
                    "load_model requires at least bnzw_dir or spec_json_path");
    }

    if (!cfg_.dry_run_cpu_only && (!has_bnzw || !has_spec)) {
        return fail(GE_ERR_INVALID_ARG,
                    "live load_model requires both bnzw_dir and spec_json_path");
    }

    // Stage into locals so failed reloads leave prior state untouched.
    BnzwLoader staged_loader;
    if (has_bnzw) {
        const std::filesystem::path dir_p(bnzw_dir);
        std::string merr;
        if (!validate_manifest_json_file(dir_p / "manifest.json", merr)) {
            return fail(GE_ERR_INVALID_ARG, "load_model: " + merr);
        }
        const std::filesystem::path rank_p = dir_p / ("rank" + std::to_string(cfg_.rank) + ".bnzw");
        std::string lerr;
        if (!staged_loader.open(rank_p.string(), true, &lerr)) {
            return fail(GE_ERR_STATE, "load_model: " + lerr);
        }
        if (staged_loader.header().world_size != cfg_.world_size ||
            staged_loader.header().rank != cfg_.rank) {
            return fail(GE_ERR_INVALID_ARG,
                        "load_model: shard rank/world_size mismatch (file=" +
                            std::to_string(staged_loader.header().rank) + "/" +
                            std::to_string(staged_loader.header().world_size) +
                            ", engine=" + std::to_string(cfg_.rank) + "/" +
                            std::to_string(cfg_.world_size) + ")");
        }
    }

    MmeDescriptorCache staged_mme;
    if (has_mme) {
        if (!staged_mme.load_binary(mme_cache_path)) {
            return fail(GE_ERR_STATE,
                        std::string("load_model: failed to load MME cache: ") + mme_cache_path);
        }
    }

    LayerGraph staged_graph;
    if (has_spec) {
        ModelGraphSpec spec{};
        std::string serr;
        if (!ModelGraphSpec::load_file(spec_json_path, spec, &serr)) {
            return fail(GE_ERR_INVALID_ARG, "load_model: " + serr);
        }

        CompileOptions copts{};
        if (cfg_.dry_run_cpu_only) {
            copts = CompileOptions::for_cpu_dry_run(cfg_.world_size, cfg_.rank);
            if (sram_base_addr_ != 0ull) copts.sram_base_addr = sram_base_addr_;
            if (sram_size_bytes_ != 0ull) copts.sram_size_bytes = sram_size_bytes_;
        } else {
            if (!live_card_ || !live_card_->is_open()) {
                return fail(GE_ERR_NO_DEVICE,
                            "load_model: live DirectScalCard is not open (call init() first)");
            }
            if (live_card_->poisoned() || (abort_coord_ && abort_coord_->is_aborted(abort_epoch_))) {
                live_card_->mark_poisoned();
                return fail(GE_ERR_SCAL, "load_model: live DirectScalCard is poisoned/aborted");
            }
            if (sram_base_addr_ == 0ull || sram_size_bytes_ <= kSramReservedBottom) {
                return fail(GE_ERR_NO_DEVICE,
                            "load_model: live DirectScalCard SRAM window not queried (base/size invalid)");
            }
            copts.world_size      = cfg_.world_size;
            copts.rank            = cfg_.rank;
            copts.sram_base_addr  = sram_base_addr_;
            copts.sram_size_bytes = sram_size_bytes_;
        }
        copts.max_draft_k = cfg_.max_draft_k;

        CompileVerificationReport vrep{};
        if (!LayerGraph::compile(spec, copts, staged_graph, &vrep) || !vrep.ok) {
            std::ostringstream oss;
            oss << "load_model: LayerGraph::compile failed:";
            for (const auto& e : vrep.errors) oss << " [" << e << "]";
            return fail(GE_ERR_STATE, oss.str());
        }

        if (staged_loader.is_open()) {
            // Fast host-side tensor coverage check before allocating HBM in live mode.
            constexpr uint64_t kDryRunMockHbmBase = 0x0000002000000000ULL;
            const BnzwWeightMap views = staged_loader.build_weight_views(kDryRunMockHbmBase);
            std::vector<std::string> missing;
            if (!staged_graph.bind_weights(views, &missing)) {
                std::ostringstream oss;
                oss << "load_model: " << missing.size() << " required weight tensor(s) missing in "
                    << bnzw_dir << " (first: ";
                const size_t show = std::min<size_t>(missing.size(), 3u);
                for (size_t i = 0; i < show; ++i) {
                    if (i > 0) oss << ", ";
                    oss << missing[i];
                }
                oss << ")";
                return fail(GE_ERR_STATE, oss.str());
            }
        }
    }

    TpcKernelRegistry staged_tpc_reg;
    BnzwHbmResident staged_resident;
    HbmAlloc staged_tpc_arena{};
    banz::LiveStepBuffers staged_bufs{};

    if (!cfg_.dry_run_cpu_only) {
        if (!live_card_ || !live_card_->is_open() || live_card_->poisoned()) {
            return fail(GE_ERR_NO_DEVICE, "load_model: live DirectScalCard unavailable or poisoned");
        }

        // 1) Load TPC `.o` ELFs from BANZ_TPC_ELF_DIR or sibling `tpc_elfs` directory & upload to HBM.
        std::vector<std::string> searched_dirs;
        const std::string elf_dir = locate_tpc_elf_dir(
            std::filesystem::path(bnzw_dir),
            has_spec ? std::filesystem::path(spec_json_path) : std::filesystem::path{},
            searched_dirs);
        if (elf_dir.empty()) {
            return fail(GE_ERR_STATE,
                        "load_model: TPC ELF directory not found (set BANZ_TPC_ELF_DIR or place tpc_elfs/ "
                        "next to weights; searched: " + join_errors(searched_dirs, 6u) + ")");
        }
        size_t reloaded = 0u;
        std::string terr;
        if (!staged_tpc_reg.reload_from_dir(elf_dir, {}, 0x1000ull, &reloaded, &terr, nullptr)) {
            const auto& ref_kernels = staged_graph.verification().referenced_kernels;
            if (ref_kernels.empty() ||
                !staged_tpc_reg.reload_from_dir(elf_dir, ref_kernels, 0x1000ull, &reloaded, &terr, nullptr)) {
                return fail(GE_ERR_STATE, "load_model: failed to load TPC ELFs from " + elf_dir + ": " + terr);
            }
        }
        std::string uerr;
        if (!upload_tpc_registry_to_hbm(*live_card_, staged_tpc_reg, staged_tpc_arena, &uerr)) {
            return fail(GE_ERR_SCAL, "load_model: failed to upload TPC ELFs to HBM: " + uerr);
        }

        // 2) Stream `.bnzw` weights into ONE contiguous HBM arena via tuned 4 MiB PDMA window.
        std::string herr;
        if (!staged_loader.load_to_hbm(*live_card_,
                                       staged_resident,
                                       kBnzwDefaultStageMiB,
                                       kBnzwDefaultPreadJobs,
                                       /*verbose=*/true,
                                       &herr)) {
            live_card_->free_hbm(staged_tpc_arena);
            return fail(GE_ERR_SCAL, "load_model: BnzwLoader::load_to_hbm failed: " + herr);
        }

        // 3) Bind compiled LayerGraph ops to the REAL resident HBM arena VAs!
        std::vector<std::string> missing;
        if (!staged_graph.bind_weights(staged_resident.weights, &missing)) {
            staged_resident.release();
            live_card_->free_hbm(staged_tpc_arena);
            return fail(GE_ERR_STATE,
                        "load_model: bind_weights failed on live HBM arena (" +
                            std::to_string(missing.size()) + " missing)");
        }

        // Populate weight VAs; preserve any caller-bound runtime activation/KV VAs from `live_bufs_`.
        staged_bufs = live_bufs_;
        staged_bufs.op_weight_vas.clear();
        for (const auto& b : staged_graph.weight_bindings().bindings) {
            if (!b.view.valid()) continue;
            const std::string key = (b.layer_id >= 0)
                                        ? ("L" + std::to_string(b.layer_id) + "." + b.op_name)
                                        : b.op_name;
            if (b.slot_role == "weight" || staged_bufs.op_weight_vas.find(key) == staged_bufs.op_weight_vas.end()) {
                staged_bufs.op_weight_vas[key] = b.view.addr;
            }
        }
    }

    // Re-open loader into member (BnzwLoader is non-movable due to fd ownership).
    loader_.close();
    if (has_bnzw) {
        const std::filesystem::path rank_p =
            std::filesystem::path(bnzw_dir) / ("rank" + std::to_string(cfg_.rank) + ".bnzw");
        staged_loader.close();
        std::string lerr;
        if (!loader_.open(rank_p.string(), true, &lerr)) {
            staged_resident.release();
            if (live_card_) live_card_->free_hbm(staged_tpc_arena);
            return fail(GE_ERR_STATE, "load_model: " + lerr);
        }
    }

    // Release previous StepExecutor (frees cached PreparedLaunches) before replacing HBM arenas.
    step_exec_.reset();
    live_weights_.release();
    if (live_card_) {
        live_card_->free_hbm(live_tpc_text_arena_);
    }

    mme_cache_           = std::move(staged_mme);
    graph_               = std::move(staged_graph);
    tpc_reg_             = std::move(staged_tpc_reg);
    live_weights_        = std::move(staged_resident);
    live_tpc_text_arena_ = staged_tpc_arena;
    live_bufs_           = std::move(staged_bufs);
    live_bufs_.weights   = live_weights_.hbm_arena.valid() ? &live_weights_.weights : nullptr;

    if (graph_.compiled()) {
        banz::StepExecConfig exec_cfg{};
        exec_cfg.world_size            = cfg_.world_size;
        exec_cfg.rank                  = cfg_.rank;
        exec_cfg.enable_sram_ping_pong = kEdmaPingPongSiliconValidated;
        exec_cfg.use_prepared_launches = true;
        step_exec_ = std::make_unique<banz::StepExecutor>(
            graph_,
            mme_cache_,
            tpc_reg_,
            sram_,
            exec_cfg,
            cfg_.dry_run_cpu_only ? nullptr : live_card_.get(),
            cfg_.dry_run_cpu_only ? nullptr : abort_coord_.get());
        step_exec_->set_kv_pool(&kv_pool_);
    }

    model_loaded_ = true;
    return GE_OK;
}

uint32_t DirectScalRuntime::select_draft_k(uint32_t active_decode_seqs) const noexcept {
    if (cfg_.drafter_kind == GE_DRAFTER_NONE) return 0u;
    const bool is_block_or_tree = (cfg_.drafter_kind == GE_DRAFTER_DSPINE ||
                                   cfg_.drafter_kind == GE_DRAFTER_DFLASH2 ||
                                   cfg_.drafter_kind == GE_DRAFTER_DSPARK ||
                                   cfg_.drafter_kind == GE_DRAFTER_DFLY2);
    return adaptive_draft_k(cfg_.world_size, active_decode_seqs, cfg_.max_draft_k, is_block_or_tree);
}

GeStatus DirectScalRuntime::validate_batch(const GeStepBatch& batch, uint32_t& out_total_rows) {
    if (batch.flight_slot >= kAsyncFlightDepth) {
        return fail(GE_ERR_INVALID_ARG,
                    "flight_slot out of range: " + std::to_string(batch.flight_slot));
    }
    if (batch.num_prefill_prompts > 8u) {
        return fail(GE_ERR_INVALID_ARG,
                    "num_prefill_prompts exceeds limit 8: " + std::to_string(batch.num_prefill_prompts));
    }
    if (batch.num_decode_seqs > cfg_.max_batch_seqs) {
        return fail(GE_ERR_INVALID_ARG,
                    "num_decode_seqs (" + std::to_string(batch.num_decode_seqs) +
                        ") exceeds max_batch_seqs (" + std::to_string(cfg_.max_batch_seqs) + ")");
    }
    if (batch.draft_k > cfg_.max_draft_k) {
        return fail(GE_ERR_INVALID_ARG,
                    "draft_k (" + std::to_string(batch.draft_k) +
                        ") exceeds max_draft_k (" + std::to_string(cfg_.max_draft_k) + ")");
    }

    // P1-12: Perform all row-count arithmetic in uint64_t to prevent uint32_t wraparound.
    uint64_t decode_rows = 0ull;
    if (batch.per_seq_draft_k) {
        for (uint32_t i = 0u; i < batch.num_decode_seqs; ++i) {
            if (batch.per_seq_draft_k[i] > cfg_.max_draft_k) {
                return fail(GE_ERR_INVALID_ARG,
                            "per_seq_draft_k[" + std::to_string(i) + "] exceeds max_draft_k");
            }
            decode_rows += 1ull + static_cast<uint64_t>(batch.per_seq_draft_k[i]);
            if (decode_rows > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                return fail(GE_ERR_INVALID_ARG, "decode_rows overflow");
            }
        }
    } else {
        decode_rows = static_cast<uint64_t>(batch.num_decode_seqs) *
                      (1ull + static_cast<uint64_t>(batch.draft_k));
    }
    const uint64_t total_rows_u64 = decode_rows + static_cast<uint64_t>(batch.total_prefill_tokens);
    if (total_rows_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return fail(GE_ERR_INVALID_ARG, "total_rows overflow uint32_t");
    }

    // Validate CoW recurrent/conv state slot bounds: each sequence must address inside [0, 1 + max_draft_k).
    const uint64_t slots_per_seq = 1ull + static_cast<uint64_t>(cfg_.max_draft_k);
    if (batch.active_state_slots) {
        for (uint32_t i = 0u; i < batch.num_decode_seqs; ++i) {
            if (static_cast<uint64_t>(batch.active_state_slots[i]) >= slots_per_seq) {
                return fail(GE_ERR_STATE,
                            "active_state_slots[" + std::to_string(i) + "] out of [0, 1+max_draft_k)");
            }
        }
    }

    out_total_rows = static_cast<uint32_t>(total_rows_u64);
    return GE_OK;
}

GeStatus DirectScalRuntime::submit_step(const GeStepBatch& batch, GeStepResult& out_res) {
    clear_error();
    const auto t0 = std::chrono::steady_clock::now();

    uint32_t total_rows = 0u;
    const GeStatus vst = validate_batch(batch, total_rows);
    if (vst != GE_OK) return vst;

    if (!cfg_.dry_run_cpu_only) {
        // V1 GeStepBatch carries no token I/O buffers; live hardware execution requires ABI v2.
        return fail(GE_ERR_STATE,
                    model_loaded_
                        ? "live submit_step (ABI v1) carries no token I/O; use ge_engine_submit_step_v2"
                        : "live submit_step rejected: model not loaded (call ge_engine_load_model + submit_step_v2)");
    }

    AsyncFlightSlot& slot = flights_[batch.flight_slot];
    slot.recipe_base_index0 = kRecipeBaseIndex0; // Always 0 (clean-device PMMU safety)
    slot.submitted_step_id = batch.step_id;
    slot.target_fence = next_fence_++;
    slot.patched_descriptors = total_rows;

    // Width-gated collective & MoE routing decisions
    const uint32_t hidden_ref = graph_.compiled() ? graph_.spec().hidden_size : 4096u;
    out_res.step_id = batch.step_id;
    out_res.total_rows_executed = total_rows;
    out_res.used_fast_ar_shm = FastArShmReducer::eligible(cfg_.world_size, total_rows, hidden_ref) ? 1u : 0u;
    out_res.used_rmw_sram_moe = use_sram_mme_moe(total_rows) ? 1u : 0u;

    slot.host_completed_fence.store(slot.target_fence, std::memory_order_release);

    const auto t1 = std::chrono::steady_clock::now();
    out_res.host_prep_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return GE_OK;
}

GeStatus DirectScalRuntime::submit_step_v2(const GeStepBatch& batch,
                                           const GeTokenIo& io,
                                           GeStepResult& out_res) {
    clear_error();
    const auto t0 = std::chrono::steady_clock::now();

    uint32_t batch_rows = 0u;
    const GeStatus vst = validate_batch(batch, batch_rows);
    if (vst != GE_OK) return vst;

    if (io.num_seqs > cfg_.max_batch_seqs) {
        return fail(GE_ERR_INVALID_ARG,
                    "GeTokenIo::num_seqs (" + std::to_string(io.num_seqs) +
                        ") exceeds max_batch_seqs (" + std::to_string(cfg_.max_batch_seqs) + ")");
    }
    // Track C R3: verify GeTokenIo sequence/token counts agree with GeStepBatch!
    const uint64_t expected_seqs =
        static_cast<uint64_t>(batch.num_decode_seqs) +
        static_cast<uint64_t>(batch.num_prefill_prompts);
    if (static_cast<uint64_t>(io.num_seqs) != expected_seqs) {
        return fail(GE_ERR_INVALID_ARG,
                    "GeTokenIo::num_seqs (" + std::to_string(io.num_seqs) +
                        ") != batch num_decode_seqs + num_prefill_prompts (" +
                        std::to_string(expected_seqs) + ")");
    }
    const uint64_t min_expected_tokens =
        static_cast<uint64_t>(batch.num_decode_seqs) +
        static_cast<uint64_t>(batch.total_prefill_tokens);
    if (static_cast<uint64_t>(io.num_tokens) < min_expected_tokens ||
        static_cast<uint64_t>(io.num_tokens) > static_cast<uint64_t>(batch_rows)) {
        return fail(GE_ERR_INVALID_ARG,
                    "GeTokenIo::num_tokens (" + std::to_string(io.num_tokens) +
                        ") outside GeStepBatch row range [" +
                        std::to_string(min_expected_tokens) + ", " +
                        std::to_string(batch_rows) + "]");
    }
    if (io.num_seqs > 0u && io.max_draft_k > cfg_.max_draft_k) {
        return fail(GE_ERR_INVALID_ARG,
                    "GeTokenIo::max_draft_k (" + std::to_string(io.max_draft_k) +
                        ") exceeds engine max_draft_k (" + std::to_string(cfg_.max_draft_k) + ")");
    }
    if (io.num_tokens > 0u) {
        if (!io.input_ids || !io.positions) {
            return fail(GE_ERR_INVALID_ARG,
                        "GeTokenIo: input_ids and positions must be non-null when num_tokens > 0");
        }
    }
    if (io.num_seqs > 0u) {
        if (!io.query_start_loc || !io.context_lens || !io.out_token_ids || !io.out_accepted) {
            return fail(GE_ERR_INVALID_ARG,
                        "GeTokenIo: query_start_loc, context_lens, out_token_ids, and out_accepted "
                        "must be non-null when num_seqs > 0");
        }
        const uint64_t stride_u64 = 1ull + static_cast<uint64_t>(io.max_draft_k);
        if (static_cast<uint64_t>(io.num_seqs) >
            (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / stride_u64)) {
            return fail(GE_ERR_INVALID_ARG, "GeTokenIo: out_token_ids span overflow");
        }
        if (io.max_blocks_per_seq > 0u) {
            if (!io.kv_block_table) {
                return fail(GE_ERR_INVALID_ARG,
                            "GeTokenIo: kv_block_table must be non-null when max_blocks_per_seq > 0");
            }
            if (static_cast<uint64_t>(io.num_seqs) >
                (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) /
                 static_cast<uint64_t>(io.max_blocks_per_seq))) {
                return fail(GE_ERR_INVALID_ARG, "GeTokenIo: kv_block_table span overflow");
            }
        }
        if (io.query_start_loc[0] != 0u) {
            return fail(GE_ERR_INVALID_ARG, "GeTokenIo: query_start_loc[0] must be 0");
        }
        for (uint32_t s = 0u; s < io.num_seqs; ++s) {
            if (io.query_start_loc[s + 1u] < io.query_start_loc[s]) {
                return fail(GE_ERR_INVALID_ARG,
                            "GeTokenIo: query_start_loc is not monotone non-decreasing at seq " +
                                std::to_string(s));
            }
            if (io.temperature) {
                const float temp = io.temperature[s];
                if (std::isnan(temp) || std::isinf(temp) || temp < 0.0f) {
                    return fail(GE_ERR_INVALID_ARG,
                                "GeTokenIo: invalid temperature for seq " + std::to_string(s));
                }
            }
        }
        if (io.query_start_loc[io.num_seqs] != io.num_tokens) {
            return fail(GE_ERR_INVALID_ARG,
                        "GeTokenIo: query_start_loc[num_seqs] (" +
                            std::to_string(io.query_start_loc[io.num_seqs]) +
                            ") != num_tokens (" + std::to_string(io.num_tokens) + ")");
        }
    }

    if (!cfg_.dry_run_cpu_only) {
        if (!model_loaded_ || !step_exec_) {
            return fail(GE_ERR_STATE,
                        "live submit_step_v2 rejected: model not loaded (call ge_engine_load_model first)");
        }
        if (!live_card_ || !live_card_->is_open()) {
            return fail(GE_ERR_NO_DEVICE,
                        "live submit_step_v2 rejected: DirectScalCard is not open");
        }
        if (abort_coord_ && abort_coord_->is_aborted(abort_epoch_)) {
            live_card_->mark_poisoned();
            return fail(GE_ERR_SCAL,
                        "live submit_step_v2 rejected: AbortCoordinator epoch tripped (card poisoned)");
        }
        if (live_card_->poisoned()) {
            return fail(GE_ERR_SCAL,
                        "live submit_step_v2 rejected: DirectScalCard is poisoned (requires reset/reopen)");
        }

        uint32_t max_ctx_len = 0u;
        for (uint32_t s = 0u; s < io.num_seqs; ++s) {
            if (io.context_lens[s] > max_ctx_len) {
                max_ctx_len = io.context_lens[s];
            }
        }

        banz::StepRequest sreq{};
        sreq.step_id              = batch.step_id;
        sreq.decode_rows          = (batch_rows >= batch.total_prefill_tokens)
                                        ? (batch_rows - batch.total_prefill_tokens)
                                        : 0u;
        sreq.prefill_chunk_tokens = batch.total_prefill_tokens;
        sreq.active_context_len   = (max_ctx_len > 0u) ? max_ctx_len : 1u;
        sreq.max_concurrent_seqs  = (io.num_seqs > 0u) ? io.num_seqs : 1u;
        sreq.num_draft_k          = batch.draft_k;
        sreq.expected_abort_epoch = abort_epoch_;

        const banz::StepExecTrace plan = step_exec_->compile_step_plan(sreq);
        if (!plan.ok) {
            return fail(GE_ERR_STATE,
                        "live submit_step_v2 compile_step_plan failed: " + join_errors(plan.errors));
        }

        banz::LiveStepBuffers bufs = live_bufs_;
        bufs.weights = live_weights_.hbm_arena.valid() ? &live_weights_.weights : nullptr;

        std::vector<std::string> ready_errs;
        const bool ready = step_exec_->validate_live_readiness(plan, bufs, ready_errs);
        if (bufs.kv_pool_base_va == 0ull && !graph_.spec().layer_schedule.attention_layers.empty()) {
            ready_errs.push_back("Missing bound KV pool HBM VA (kv_pool_base_va == 0)");
        }
        if (!ready || !ready_errs.empty()) {
            return fail(GE_ERR_STATE,
                        "live submit_step_v2 readiness failed (bind runtime activation/KV device buffers): " +
                            join_errors(ready_errs));
        }

        const banz::StepExecTrace tr = step_exec_->execute_live_step(sreq, bufs);
        if (tr.aborted) {
            live_card_->mark_poisoned();
            return fail(GE_ERR_SCAL,
                        "live submit_step_v2 aborted: " + join_errors(tr.errors));
        }
        if (!tr.ok) {
            return fail(GE_ERR_SCAL,
                        "live submit_step_v2 execute_live_step failed: " + join_errors(tr.errors));
        }

        AsyncFlightSlot& slot = flights_[batch.flight_slot];
        slot.recipe_base_index0  = kRecipeBaseIndex0;
        slot.submitted_step_id   = batch.step_id;
        slot.target_fence        = next_fence_++;
        slot.patched_descriptors = static_cast<uint32_t>(tr.ops.size());
        slot.host_completed_fence.store(slot.target_fence, std::memory_order_release);

        out_res.step_id             = batch.step_id;
        out_res.total_rows_executed = tr.total_rows;
        out_res.used_fast_ar_shm    = (tr.count_ops(banz::StepOpKind::ALLREDUCE_SHM) > 0u) ? 1u : 0u;
        out_res.used_rmw_sram_moe   = (tr.count_rmw_fused() > 0u || use_sram_mme_moe(tr.total_rows)) ? 1u : 0u;
        const auto t1 = std::chrono::steady_clock::now();
        out_res.host_prep_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return GE_OK;
    }

    const uint32_t total_rows = (batch_rows > 0u) ? batch_rows : io.num_tokens;
    const uint32_t vocab_size =
        (graph_.compiled() && graph_.spec().vocab_size > 1u) ? graph_.spec().vocab_size : 32000u;

    // Deterministic, valid CPU dry-run token generation (no EOS aliasing, bounded inside [0, vocab_size)).
    const uint64_t stride = 1ull + static_cast<uint64_t>(io.max_draft_k);
    for (uint32_t s = 0u; s < io.num_seqs; ++s) {
        const uint32_t q_beg = io.query_start_loc[s];
        const uint32_t q_end = io.query_start_loc[s + 1u];
        const uint64_t last_tok =
            (q_end > q_beg) ? static_cast<uint64_t>(static_cast<uint32_t>(io.input_ids[q_end - 1u])) : 0ull;
        const uint64_t seed = io.seeds ? io.seeds[s] : 0ull;
        const uint64_t mix = splitmix64_hash(
            batch.step_id ^ (static_cast<uint64_t>(s) << 32u) ^ (last_tok * 0xD6E8FEB86659FD93ULL) ^ seed ^
            static_cast<uint64_t>(io.context_lens[s]));
        const int32_t tok0 = static_cast<int32_t>(1ull + (mix % static_cast<uint64_t>(vocab_size - 1u)));
        io.out_token_ids[static_cast<size_t>(s) * stride] = tok0;
        for (uint32_t k = 1u; k <= io.max_draft_k; ++k) {
            io.out_token_ids[static_cast<size_t>(s) * stride + k] = 0;
        }
        io.out_accepted[s] = 1u; // Honest single-token acceptance in dry-run mode (1..1+K)
    }

    AsyncFlightSlot& slot = flights_[batch.flight_slot];
    slot.recipe_base_index0 = kRecipeBaseIndex0;
    slot.submitted_step_id = batch.step_id;
    slot.target_fence = next_fence_++;
    slot.patched_descriptors = total_rows;

    const uint32_t hidden_ref = graph_.compiled() ? graph_.spec().hidden_size : 4096u;
    out_res.step_id = batch.step_id;
    out_res.total_rows_executed = total_rows;
    out_res.used_fast_ar_shm = FastArShmReducer::eligible(cfg_.world_size, total_rows, hidden_ref) ? 1u : 0u;
    out_res.used_rmw_sram_moe = use_sram_mme_moe(total_rows) ? 1u : 0u;

    slot.host_completed_fence.store(slot.target_fence, std::memory_order_release);

    const auto t1 = std::chrono::steady_clock::now();
    out_res.host_prep_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return GE_OK;
}

GeStatus DirectScalRuntime::wait_flight(uint32_t flight_slot) {
    clear_error();
    if (flight_slot >= kAsyncFlightDepth) {
        return fail(GE_ERR_INVALID_ARG,
                    "wait_flight: flight_slot out of range: " + std::to_string(flight_slot));
    }
    if (!cfg_.dry_run_cpu_only) {
        if (!live_card_ || !live_card_->is_open()) {
            return fail(GE_ERR_NO_DEVICE, "wait_flight: live DirectScalCard is not open");
        }
        if (abort_coord_ && abort_coord_->is_aborted(abort_epoch_)) {
            live_card_->mark_poisoned();
            return fail(GE_ERR_SCAL, "wait_flight: AbortCoordinator epoch tripped (card poisoned)");
        }
        if (live_card_->poisoned()) {
            return fail(GE_ERR_SCAL, "wait_flight: live DirectScalCard is poisoned");
        }
    }
    AsyncFlightSlot& slot = flights_[flight_slot];
    const uint64_t target = slot.target_fence;
    if (slot.host_completed_fence.load(std::memory_order_acquire) >= target) {
        return GE_OK;
    }

    // P1-12: Bounded spin deadline + cross-rank abort check returning GE_ERR_SCAL instead of hanging.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_timeout_ms_);
    uint32_t spins = 0u;
    while (slot.host_completed_fence.load(std::memory_order_acquire) < target) {
        cpu_pause();
        if ((++spins & 0xFFu) == 0u) {
            if (abort_coord_ && abort_coord_->is_aborted(abort_epoch_)) {
                if (live_card_) live_card_->mark_poisoned();
                return fail(GE_ERR_SCAL, "wait_flight aborted by cross-rank AbortCoordinator");
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return fail(GE_ERR_SCAL,
                            "wait_flight timed out after " + std::to_string(wait_timeout_ms_) +
                                " ms on slot " + std::to_string(flight_slot));
            }
        }
    }
    return GE_OK;
}

} // namespace ge
