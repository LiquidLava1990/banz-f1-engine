// SPDX-License-Identifier: Apache-2.0
#include "banz/c_abi.h"
#include "banz/direct_scal.hpp"

#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

struct GeEngine {
    mutable std::mutex                     mu;
    std::unique_ptr<ge::DirectScalRuntime> rt;
    GeDrafterKind                          drafter_kind = GE_DRAFTER_NONE;
};

namespace {

thread_local std::string g_last_error;

inline void clear_tl_error() noexcept {
    g_last_error.clear();
}

inline void set_tl_error(const char* msg) noexcept {
    try {
        g_last_error = (msg != nullptr) ? msg : "";
    } catch (...) {
        g_last_error.clear();
    }
}

// Explicit GeDrafterKind validation (closes internal W7 P1-2: GE_DRAFTER_PROMPT_LOOKUP = 6 is a
// zero-weight host-side Rust control-plane drafter in server/src/prompt_lookup.rs; unknown
// values > 6 fail closed with GE_ERR_INVALID_ARG instead of falling through silently).
GeStatus validate_drafter_kind(uint32_t raw_kind, GeDrafterKind& out_kind) {
    switch (raw_kind) {
        case GE_DRAFTER_NONE:
            out_kind = GE_DRAFTER_NONE;
            return GE_OK;
        case GE_DRAFTER_MTP:
            out_kind = GE_DRAFTER_MTP;
            return GE_OK;
        case GE_DRAFTER_DSPINE:
            out_kind = GE_DRAFTER_DSPINE;
            return GE_OK;
        case GE_DRAFTER_DFLASH2:
            out_kind = GE_DRAFTER_DFLASH2;
            return GE_OK;
        case GE_DRAFTER_DSPARK:
            out_kind = GE_DRAFTER_DSPARK;
            return GE_OK;
        case GE_DRAFTER_DFLY2:
            out_kind = GE_DRAFTER_DFLY2;
            return GE_OK;
        case GE_DRAFTER_PROMPT_LOOKUP:
            // Host-side zero-weight N-gram suffix drafter (PromptLookupDrafter in Rust).
            // No device drafter weights are required; DirectScalRuntime reserves 1 + max_draft_k
            // CoW state slots and verifies host-proposed tokens passed in GeTokenIo::input_ids.
            out_kind = GE_DRAFTER_PROMPT_LOOKUP;
            return GE_OK;
        default: {
            const std::string msg = "ge_engine_create: invalid drafter_kind " +
                                    std::to_string(raw_kind) +
                                    " (expected 0..6, see GeDrafterKind)";
            set_tl_error(msg.c_str());
            return GE_ERR_INVALID_ARG;
        }
    }
}

inline void sync_rt_error(const ge::DirectScalRuntime* rt, GeStatus st) noexcept {
    if (st == GE_OK) {
        clear_tl_error();
        return;
    }
    if (rt && !rt->last_error().empty()) {
        set_tl_error(rt->last_error().c_str());
    }
}

template <typename Fn>
GeStatus invoke_guarded(Fn&& fn) noexcept {
    clear_tl_error();
    try {
        return fn();
    } catch (const std::bad_alloc& e) {
        set_tl_error(e.what() ? e.what() : "out of memory");
        return GE_ERR_OOM;
    } catch (const std::invalid_argument& e) {
        set_tl_error(e.what() ? e.what() : "invalid argument");
        return GE_ERR_INVALID_ARG;
    } catch (const std::exception& e) {
        set_tl_error(e.what() ? e.what() : "internal C++ exception");
        return GE_ERR_INTERNAL;
    } catch (...) {
        set_tl_error("unknown internal exception");
        return GE_ERR_INTERNAL;
    }
}

} // namespace

extern "C" {

uint32_t ge_abi_version(void) {
    return GE_ABI_VERSION;
}

const char* ge_last_error(const GeEngine* engine) {
    if (!g_last_error.empty()) {
        return g_last_error.c_str();
    }
    if (engine) {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (engine->rt && !engine->rt->last_error().empty()) {
            set_tl_error(engine->rt->last_error().c_str());
            return g_last_error.c_str();
        }
    }
    return "";
}

GeStatus ge_engine_create(const GeEngineConfig* cfg, GeEngine** out_engine) {
    return invoke_guarded([&]() -> GeStatus {
        if (!cfg || !out_engine) {
            set_tl_error("ge_engine_create: null cfg or out_engine");
            return GE_ERR_INVALID_ARG;
        }
        *out_engine = nullptr;
        GeDrafterKind drafter_kind = GE_DRAFTER_NONE;
        const GeStatus dst = validate_drafter_kind(cfg->drafter_kind, drafter_kind);
        if (dst != GE_OK) {
            return dst;
        }
        auto eng = std::make_unique<GeEngine>();
        eng->drafter_kind = drafter_kind;
        eng->rt = std::make_unique<ge::DirectScalRuntime>(*cfg);
        const GeStatus st = eng->rt->init();
        if (st != GE_OK) {
            sync_rt_error(eng->rt.get(), st);
            return st;
        }
        *out_engine = eng.release();
        return GE_OK;
    });
}

void ge_engine_destroy(GeEngine* engine) {
    try {
        delete engine;
    } catch (...) {
    }
}

uint32_t ge_select_draft_k(const GeEngine* engine, uint32_t active_decode_seqs) {
    if (!engine || !engine->rt) return 0u;
    try {
        if (engine->drafter_kind == GE_DRAFTER_PROMPT_LOOKUP) {
            // Host-side Rust PromptLookupDrafter proposes exact suffix continuations bounded by
            // the engine's adaptive verify row budget (DirectScalRuntime::select_draft_k).
            return engine->rt->select_draft_k(active_decode_seqs);
        }
        return engine->rt->select_draft_k(active_decode_seqs);
    } catch (...) {
        return 0u;
    }
}

GeStatus ge_engine_load_model(GeEngine* engine,
                              const char* bnzw_dir,
                              const char* mme_cache_path,
                              const char* spec_json_path) {
    return invoke_guarded([&]() -> GeStatus {
        if (!engine) {
            set_tl_error("ge_engine_load_model: null engine handle");
            return GE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(engine->mu);
        if (!engine->rt) {
            set_tl_error("ge_engine_load_model: null engine handle");
            return GE_ERR_INVALID_ARG;
        }
        const GeStatus st = engine->rt->load_model(bnzw_dir, mme_cache_path, spec_json_path);
        sync_rt_error(engine->rt.get(), st);
        return st;
    });
}

GeStatus ge_engine_submit_step(GeEngine* engine, const GeStepBatch* batch, GeStepResult* out_res) {
    return invoke_guarded([&]() -> GeStatus {
        if (!engine || !batch || !out_res) {
            set_tl_error("ge_engine_submit_step: null argument");
            return GE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(engine->mu);
        if (!engine->rt) {
            set_tl_error("ge_engine_submit_step: null argument");
            return GE_ERR_INVALID_ARG;
        }
        const GeStatus st = engine->rt->submit_step(*batch, *out_res);
        sync_rt_error(engine->rt.get(), st);
        return st;
    });
}

GeStatus ge_engine_submit_step_v2(GeEngine* engine,
                                  const GeStepBatch* batch,
                                  const GeTokenIo* io,
                                  GeStepResult* out_result) {
    return invoke_guarded([&]() -> GeStatus {
        if (!engine || !batch || !io || !out_result) {
            set_tl_error("ge_engine_submit_step_v2: null argument");
            return GE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(engine->mu);
        if (!engine->rt) {
            set_tl_error("ge_engine_submit_step_v2: null argument");
            return GE_ERR_INVALID_ARG;
        }
        const GeStatus st = engine->rt->submit_step_v2(*batch, *io, *out_result);
        sync_rt_error(engine->rt.get(), st);
        return st;
    });
}

GeStatus ge_engine_wait_flight(GeEngine* engine, uint32_t flight_slot) {
    return invoke_guarded([&]() -> GeStatus {
        if (!engine) {
            set_tl_error("ge_engine_wait_flight: null engine handle");
            return GE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(engine->mu);
        if (!engine->rt) {
            set_tl_error("ge_engine_wait_flight: null engine handle");
            return GE_ERR_INVALID_ARG;
        }
        const GeStatus st = engine->rt->wait_flight(flight_slot);
        sync_rt_error(engine->rt.get(), st);
        return st;
    });
}

const char* ge_engine_version(void) {
    return "Banz F1 Engine 0.2.0 (ABI v2, Direct-SCAL clean-room, TP1/TP2/TP4/TP8, FastArShm R<=128, INT4-KV, Depth-2 Async + MTP/DSpine)";
}

} // extern "C"
