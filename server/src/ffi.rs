//! Thin FFI bridge from Rust `banz-f1-server` to C++20 `libbanz_f1.so` (`engine/include/banz/c_abi.h`).
//! Zero PyTorch, zero Python, zero Synapse on the serving hot path.
//!
//! ABI v2 hardening (`P0-1`, `P1-9`, `P1-10`, `P1-11`):
//! - Raw `#[repr(transparent)] struct GeStatusRaw(pub u32)` returned across the C boundary
//!   (no UB from returning a fieldless Rust enum over FFI).
//! - Compile-time `size_of` asserts locking `GeEngineConfig` (52), `GeStepBatch` (72),
//!   `GeStepResult` (32), and `GeTokenIo` (88) byte-for-byte with `c_abi.h`.
//! - Dynamic resolution of optional ABI v2 symbols (`ge_abi_version`, `ge_engine_load_model`,
//!   `ge_engine_submit_step_v2`, `ge_last_error`) so the server links cleanly against both
//!   V1 and V2 `libbanz_f1.so` builds while verifying `ge_abi_version() == GE_ABI_VERSION`
//!   whenever V2 is exported and failing closed on V2 calls / live mode if missing.

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::ptr;
use std::sync::OnceLock;

/// Expected C ABI version matching `GE_ABI_VERSION` in `engine/include/banz/c_abi.h`.
pub const GE_ABI_VERSION: u32 = 2;

/// Default `GeEngineConfig::max_batch_seqs` on TP1..TP4 when not explicitly configured.
pub const GE_DEFAULT_MAX_BATCH_SEQS: u32 = 32;

/// Maximum `GeEngineConfig::max_batch_seqs` supported by Rust FFI & runner configs (`R4-01`).
pub const GE_MAX_BATCH_SEQS: u32 = 64;

#[repr(C)]
pub struct GeEngine {
    _opaque: [u8; 0],
}

/// Raw status code returned by C ABI functions (`#[repr(transparent)]` over `u32`).
///
/// Prevents undefined behavior if C returns an unknown/future status code (`P1-9`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeStatusRaw(pub u32);

impl GeStatusRaw {
    #[inline]
    pub const fn code(self) -> u32 {
        self.0
    }

    /// Converts the raw C `uint32_t` code into a safe Rust [`GeStatus`].
    #[inline]
    pub const fn into_status(self) -> GeStatus {
        match self.0 {
            0 => GeStatus::Ok,
            1 => GeStatus::ErrInvalidArg,
            2 => GeStatus::ErrNoDevice,
            3 => GeStatus::ErrOom,
            4 => GeStatus::ErrScal,
            5 => GeStatus::ErrState,
            6 => GeStatus::Internal,
            other => GeStatus::Unknown(other),
        }
    }

    /// Maps `0` (`GE_OK`) to `Ok(())` and any non-zero value to `Err(GeStatus)`.
    #[inline]
    pub const fn to_status(self) -> Result<(), GeStatus> {
        match self.into_status() {
            GeStatus::Ok => Ok(()),
            err => Err(err),
        }
    }
}

/// Safe Rust representation of C ABI status codes (`0..=6` plus `Unknown(u32)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeStatus {
    Ok,
    ErrInvalidArg,
    ErrNoDevice,
    ErrOom,
    ErrScal,
    ErrState,
    Internal,
    Unknown(u32),
}

impl GeStatus {
    #[inline]
    pub const fn code(self) -> u32 {
        match self {
            Self::Ok => 0,
            Self::ErrInvalidArg => 1,
            Self::ErrNoDevice => 2,
            Self::ErrOom => 3,
            Self::ErrScal => 4,
            Self::ErrState => 5,
            Self::Internal => 6,
            Self::Unknown(c) => c,
        }
    }
}

impl From<GeStatusRaw> for GeStatus {
    #[inline]
    fn from(raw: GeStatusRaw) -> Self {
        raw.into_status()
    }
}

impl fmt::Display for GeStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => write!(f, "GE_OK (0)"),
            Self::ErrInvalidArg => write!(f, "GE_ERR_INVALID_ARG (1)"),
            Self::ErrNoDevice => write!(f, "GE_ERR_NO_DEVICE (2)"),
            Self::ErrOom => write!(f, "GE_ERR_OOM (3)"),
            Self::ErrScal => write!(f, "GE_ERR_SCAL (4)"),
            Self::ErrState => write!(f, "GE_ERR_STATE (5)"),
            Self::Internal => write!(f, "GE_ERR_INTERNAL (6)"),
            Self::Unknown(code) => write!(f, "GE_ERR_UNKNOWN ({code})"),
        }
    }
}

impl std::error::Error for GeStatus {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GeEngineConfig {
    pub world_size: u32,
    pub rank: u32,
    pub max_batch_seqs: u32,
    pub max_draft_k: u32,
    pub kv_block_tokens: u32,
    pub kv_hbm_blocks: u32,
    pub kv_host_blocks: u32,
    pub kv_dim_per_token: u32,
    pub kv_group_size: u32,
    pub kv_quant_mode: u32,
    pub drafter_kind: u32,
    pub enable_async_depth2: u8,
    pub enable_direct_wave_spec_overlap: u8,
    pub enable_cp_prefill: u8,
    pub tp8_lane_or_kv: u8,
    pub dry_run_cpu_only: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GeStepBatch {
    pub step_id: u64,
    pub flight_slot: u32,
    pub num_decode_seqs: u32,
    pub num_prefill_prompts: u32,
    pub total_prefill_tokens: u32,
    pub draft_k: u32,
    pub seq_ids: *const u32,
    pub active_state_slots: *const u32,
    pub per_seq_draft_k: *const u32,
    pub tree_mask_bits: *const u64,
    pub shared_indexer_topk_va: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct GeStepResult {
    pub step_id: u64,
    pub total_rows_executed: u32,
    pub used_fast_ar_shm: u32,
    pub used_rmw_sram_moe: u32,
    pub host_prep_us: f64,
}

/// C ABI v2 token I/O payload passed to `ge_engine_submit_step_v2` (exact 88-byte LP64 layout).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GeTokenIo {
    pub input_ids: *const i32,
    pub positions: *const i32,
    pub query_start_loc: *const u32,
    pub kv_block_table: *const u32,
    pub context_lens: *const u32,
    pub temperature: *const f32,
    pub seeds: *const u64,
    pub out_token_ids: *mut i32,
    pub out_accepted: *mut u32,
    pub num_tokens: u32,
    pub num_seqs: u32,
    pub max_blocks_per_seq: u32,
    pub max_draft_k: u32,
}

impl Default for GeTokenIo {
    fn default() -> Self {
        Self {
            input_ids: ptr::null(),
            positions: ptr::null(),
            query_start_loc: ptr::null(),
            kv_block_table: ptr::null(),
            context_lens: ptr::null(),
            temperature: ptr::null(),
            seeds: ptr::null(),
            out_token_ids: ptr::null_mut(),
            out_accepted: ptr::null_mut(),
            num_tokens: 0,
            num_seqs: 0,
            max_blocks_per_seq: 0,
            max_draft_k: 0,
        }
    }
}

// Compile-time C ABI v2 layout handshake (`P1-10`).
const _: () = assert!(core::mem::size_of::<GeStatusRaw>() == 4);
const _: () = assert!(core::mem::size_of::<GeEngineConfig>() == 52);
const _: () = assert!(core::mem::size_of::<GeStepBatch>() == 72);
const _: () = assert!(core::mem::size_of::<GeStepResult>() == 32);
const _: () = assert!(core::mem::size_of::<GeTokenIo>() == 88);

#[link(name = "banz_f1")]
unsafe extern "C" {
    pub fn ge_engine_create(
        cfg: *const GeEngineConfig,
        out_engine: *mut *mut GeEngine,
    ) -> GeStatusRaw;
    pub fn ge_engine_destroy(engine: *mut GeEngine);
    pub fn ge_select_draft_k(engine: *const GeEngine, active_decode_seqs: u32) -> u32;
    pub fn ge_engine_submit_step(
        engine: *mut GeEngine,
        batch: *const GeStepBatch,
        out_res: *mut GeStepResult,
    ) -> GeStatusRaw;
    pub fn ge_engine_wait_flight(engine: *mut GeEngine, flight_slot: u32) -> GeStatusRaw;
    pub fn ge_engine_version() -> *const c_char;
}

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type LoadModelFn = unsafe extern "C" fn(
    *mut GeEngine,
    *const c_char,
    *const c_char,
    *const c_char,
) -> GeStatusRaw;
type SubmitStepV2Fn = unsafe extern "C" fn(
    *mut GeEngine,
    *const GeStepBatch,
    *const GeTokenIo,
    *mut GeStepResult,
) -> GeStatusRaw;
type LastErrorFn = unsafe extern "C" fn(*const GeEngine) -> *const c_char;

struct V2Symbols {
    abi_version: Option<AbiVersionFn>,
    load_model: Option<LoadModelFn>,
    submit_step_v2: Option<SubmitStepV2Fn>,
    last_error: Option<LastErrorFn>,
}

// Function pointers resolved from loaded shared libraries are immutable and thread-safe.
unsafe impl Send for V2Symbols {}
unsafe impl Sync for V2Symbols {}

#[cfg(unix)]
unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
unsafe fn resolve_symbol<T: Copy>(name: &CStr) -> Option<T> {
    // On Linux glibc `RTLD_DEFAULT` is NULL; `libbanz_f1.so` is already DT_NEEDED in the global table.
    let raw = unsafe { dlsym(ptr::null_mut(), name.as_ptr()) };
    if raw.is_null() {
        None
    } else {
        Some(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&raw) })
    }
}

#[cfg(not(unix))]
unsafe fn resolve_symbol<T: Copy>(_name: &CStr) -> Option<T> {
    None
}

fn v2_symbols() -> &'static V2Symbols {
    static SYMS: OnceLock<V2Symbols> = OnceLock::new();
    SYMS.get_or_init(|| {
        // Touch a V1 symbol first to guarantee `libbanz_f1.so` stays linked and mapped.
        let _ = unsafe { ge_engine_version() };
        unsafe {
            V2Symbols {
                abi_version: resolve_symbol(c"ge_abi_version"),
                load_model: resolve_symbol(c"ge_engine_load_model"),
                submit_step_v2: resolve_symbol(c"ge_engine_submit_step_v2"),
                last_error: resolve_symbol(c"ge_last_error"),
            }
        }
    })
}

/// Returns the runtime `ge_abi_version()` reported by `libbanz_f1.so`, or `None` if a V1 library is loaded.
pub fn abi_version() -> Option<u32> {
    v2_symbols().abi_version.map(|f| unsafe { f() })
}

/// Returns `true` if `libbanz_f1.so` exports the complete C ABI v2 token/weight surface.
pub fn has_v2_abi() -> bool {
    let s = v2_symbols();
    s.abi_version.is_some() && s.load_model.is_some() && s.submit_step_v2.is_some()
}

pub fn engine_version() -> String {
    unsafe {
        let p = ge_engine_version();
        if p.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub struct BanzEngineHandle {
    raw: *mut GeEngine,
}

unsafe impl Send for BanzEngineHandle {}

impl BanzEngineHandle {
    /// Creates an engine handle after verifying the C ABI v2 version handshake (`P1-10`).
    ///
    /// - If `libbanz_f1.so` exports `ge_abi_version()`, it MUST equal [`GE_ABI_VERSION`] (`2`).
    /// - If a V1 `libbanz_f1.so` is loaded (missing `ge_abi_version`), live mode
    ///   (`dry_run_cpu_only == 0`) fails closed with [`GeStatus::ErrState`], while CPU-only
    ///   dry-run mode remains available for V1 unit tests until `libbanz_f1.so` is rebuilt.
    pub fn create(cfg: &GeEngineConfig) -> Result<Self, GeStatus> {
        match abi_version() {
            Some(ver) if ver != GE_ABI_VERSION => return Err(GeStatus::ErrState),
            None if cfg.dry_run_cpu_only == 0 => return Err(GeStatus::ErrState),
            _ => {}
        }
        let mut raw: *mut GeEngine = ptr::null_mut();
        let st = unsafe { ge_engine_create(cfg, &mut raw) };
        st.to_status()?;
        if raw.is_null() {
            Err(GeStatus::Internal)
        } else {
            Ok(Self { raw })
        }
    }

    /// Returns the thread-local error detail from `ge_last_error()`, if exported and non-empty.
    pub fn last_error(&self) -> Option<String> {
        let f = v2_symbols().last_error?;
        let p = unsafe { f(self.raw) };
        if p.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        if s.is_empty() { None } else { Some(s) }
    }

    /// Loads packed `.bnzw` weights, optional baked MME descriptor cache, and optional spec JSON
    /// via C ABI v2 `ge_engine_load_model`. Fails closed with [`GeStatus::ErrState`] on V1 libraries.
    pub fn load_model(
        &mut self,
        bnzw_dir: &str,
        mme_cache_path: Option<&str>,
        spec_json_path: Option<&str>,
    ) -> Result<(), GeStatus> {
        let Some(f) = v2_symbols().load_model else {
            return Err(GeStatus::ErrState);
        };
        let c_dir = CString::new(bnzw_dir).map_err(|_| GeStatus::ErrInvalidArg)?;
        let c_mme = match mme_cache_path {
            Some(p) => Some(CString::new(p).map_err(|_| GeStatus::ErrInvalidArg)?),
            None => None,
        };
        let c_spec = match spec_json_path {
            Some(p) => Some(CString::new(p).map_err(|_| GeStatus::ErrInvalidArg)?),
            None => None,
        };
        let st = unsafe {
            f(
                self.raw,
                c_dir.as_ptr(),
                c_mme.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                c_spec.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            )
        };
        st.to_status()
    }

    pub fn select_draft_k(&self, active_decode_seqs: u32) -> u32 {
        unsafe { ge_select_draft_k(self.raw, active_decode_seqs) }
    }

    /// Submits a V1 metadata-only step (`ge_engine_submit_step`).
    pub fn submit_step(&mut self, batch: &GeStepBatch) -> Result<GeStepResult, GeStatus> {
        let mut res = GeStepResult::default();
        let st = unsafe { ge_engine_submit_step(self.raw, batch, &mut res) };
        st.to_status()?;
        Ok(res)
    }

    /// Submits a C ABI v2 token/KV/sampling step (`ge_engine_submit_step_v2`).
    /// Fails closed with [`GeStatus::ErrState`] if `libbanz_f1.so` lacks V2 symbols.
    pub fn submit_step_v2(
        &mut self,
        batch: &GeStepBatch,
        io: &GeTokenIo,
    ) -> Result<GeStepResult, GeStatus> {
        let Some(f) = v2_symbols().submit_step_v2 else {
            return Err(GeStatus::ErrState);
        };
        let mut res = GeStepResult::default();
        let st = unsafe { f(self.raw, batch, io, &mut res) };
        st.to_status()?;
        Ok(res)
    }

    pub fn wait_flight(&mut self, flight_slot: u32) -> Result<(), GeStatus> {
        let st = unsafe { ge_engine_wait_flight(self.raw, flight_slot) };
        st.to_status()
    }
}

impl Drop for BanzEngineHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ge_engine_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{offset_of, size_of};

    use super::*;

    #[test]
    fn ge_status_raw_converts_all_codes_without_ub() {
        assert_eq!(GeStatusRaw(0).to_status(), Ok(()));
        assert_eq!(GeStatusRaw(1).to_status(), Err(GeStatus::ErrInvalidArg));
        assert_eq!(GeStatusRaw(2).to_status(), Err(GeStatus::ErrNoDevice));
        assert_eq!(GeStatusRaw(3).to_status(), Err(GeStatus::ErrOom));
        assert_eq!(GeStatusRaw(4).to_status(), Err(GeStatus::ErrScal));
        assert_eq!(GeStatusRaw(5).to_status(), Err(GeStatus::ErrState));
        assert_eq!(GeStatusRaw(6).to_status(), Err(GeStatus::Internal));
        assert_eq!(GeStatusRaw(7).to_status(), Err(GeStatus::Unknown(7)));
        assert_eq!(
            GeStatusRaw(u32::MAX).to_status(),
            Err(GeStatus::Unknown(u32::MAX))
        );
        assert_eq!(GeStatus::Internal.code(), 6);
        assert_eq!(GeStatus::Unknown(42).code(), 42);
    }

    #[test]
    fn c_abi_v2_struct_sizes_and_offsets_match_header_contract() {
        assert_eq!(GE_ABI_VERSION, 2);
        assert_eq!(size_of::<GeEngineConfig>(), 52);
        assert_eq!(size_of::<GeStepBatch>(), 72);
        assert_eq!(size_of::<GeStepResult>(), 32);
        assert_eq!(size_of::<GeTokenIo>(), 88);

        assert_eq!(offset_of!(GeTokenIo, input_ids), 0);
        assert_eq!(offset_of!(GeTokenIo, positions), 8);
        assert_eq!(offset_of!(GeTokenIo, query_start_loc), 16);
        assert_eq!(offset_of!(GeTokenIo, kv_block_table), 24);
        assert_eq!(offset_of!(GeTokenIo, context_lens), 32);
        assert_eq!(offset_of!(GeTokenIo, temperature), 40);
        assert_eq!(offset_of!(GeTokenIo, seeds), 48);
        assert_eq!(offset_of!(GeTokenIo, out_token_ids), 56);
        assert_eq!(offset_of!(GeTokenIo, out_accepted), 64);
        assert_eq!(offset_of!(GeTokenIo, num_tokens), 72);
        assert_eq!(offset_of!(GeTokenIo, num_seqs), 76);
        assert_eq!(offset_of!(GeTokenIo, max_blocks_per_seq), 80);
        assert_eq!(offset_of!(GeTokenIo, max_draft_k), 84);
    }

    #[test]
    fn rust_ffi_drives_cpp20_banz_f1_direct_scal_core() {
        assert!(engine_version().contains("Banz F1 Engine"));
        let cfg = GeEngineConfig {
            world_size: 4,
            rank: 0,
            max_batch_seqs: 32,
            max_draft_k: 15,
            kv_block_tokens: 128,
            kv_hbm_blocks: 64,
            kv_host_blocks: 128,
            kv_dim_per_token: 576,
            kv_group_size: 32,
            kv_quant_mode: 1, // TurboQuant FWHT
            drafter_kind: 4,  // DSpark
            enable_async_depth2: 1,
            enable_direct_wave_spec_overlap: 1,
            enable_cp_prefill: 1,
            tp8_lane_or_kv: 1,
            dry_run_cpu_only: 1,
        };
        let mut eng = BanzEngineHandle::create(&cfg).expect("create TP4 Banz F1 engine");
        assert_eq!(eng.select_draft_k(8), 7);
        let per_k = [7u32, 3, 7, 1, 3, 7, 1, 3]; // DSpark variable K_i across 8 lanes!
        let slots = [0u32; 8];
        let batch = GeStepBatch {
            step_id: 1,
            flight_slot: 0,
            num_decode_seqs: 8,
            num_prefill_prompts: 0,
            total_prefill_tokens: 0,
            draft_k: 7,
            seq_ids: ptr::null(),
            active_state_slots: slots.as_ptr(),
            per_seq_draft_k: per_k.as_ptr(),
            tree_mask_bits: ptr::null(),
            shared_indexer_topk_va: 0,
        };
        let res = eng.submit_step(&batch).expect("submit DSpark step");
        assert_eq!(res.total_rows_executed, 40); // sum(1 + per_k) = 8 + 32 = 40 rows!
        assert_eq!(res.used_fast_ar_shm, 1);
        assert_eq!(res.used_rmw_sram_moe, 1);
        eng.wait_flight(0).expect("wait flight 0");

        // Verify V2 path either reports ABI v2 or fails closed with ErrState on V1 .so.
        if let Some(ver) = abi_version() {
            assert_eq!(ver, GE_ABI_VERSION);
        } else {
            let io = GeTokenIo::default();
            assert_eq!(eng.submit_step_v2(&batch, &io).unwrap_err(), GeStatus::ErrState);
            assert_eq!(
                eng.load_model("/nonexistent", None, None).unwrap_err(),
                GeStatus::ErrState
            );
        }
    }

    #[test]
    fn r4_01_ffi_engine_accepts_tp1_b32_b64_and_tp4_c16_c24_configs() {
        assert_eq!(GE_DEFAULT_MAX_BATCH_SEQS, 32);
        assert_eq!(GE_MAX_BATCH_SEQS, 64);

        for (world_size, max_batch_seqs) in [(1u32, 32u32), (1, 64), (4, 16), (4, 24)] {
            let cfg = GeEngineConfig {
                world_size,
                rank: 0,
                max_batch_seqs,
                max_draft_k: 8,
                kv_block_tokens: 128,
                kv_hbm_blocks: 64,
                kv_host_blocks: 128,
                kv_dim_per_token: 576,
                kv_group_size: 32,
                kv_quant_mode: 1,
                drafter_kind: 4,
                enable_async_depth2: 1,
                enable_direct_wave_spec_overlap: 1,
                enable_cp_prefill: 1,
                tp8_lane_or_kv: 0,
                dry_run_cpu_only: 1,
            };
            let _eng = BanzEngineHandle::create(&cfg).unwrap_or_else(|st| {
                panic!(
                    "create TP{world_size} max_batch_seqs={max_batch_seqs} failed: {st}"
                )
            });
        }
    }
}
