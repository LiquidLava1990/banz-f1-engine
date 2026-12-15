cmake_minimum_required(VERSION 3.22)
project(banz_f1 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH "$ORIGIN")

option(BANZ_BUILD_TESTS "Build Banz F1 Phase 0/0C unit and contract tests" ON)

add_library(banz_f1 SHARED
    engine/src/sram_arena.cpp
    engine/src/fast_ar_shm.cpp
    engine/src/kv_int4.cpp
    engine/src/scal_packets.cpp
    engine/src/mme_cache.cpp
    engine/src/native_mme_desc.cpp
    engine/src/tpc_elf.cpp
    engine/src/scal_loader.cpp
    engine/src/device_plumbing.cpp
    engine/src/direct_scal.cpp
    engine/src/hw_direct_scal.cpp
    engine/src/silicon_turbo.cpp
    engine/src/bnzw_loader.cpp
    engine/src/abort_coordinator.cpp
    engine/src/layer_graph.cpp
    engine/src/async_mtp.cpp
    engine/src/kv_ring_window.cpp
    engine/src/hybrid_allreduce.cpp
    engine/src/direct_roce_nic.cpp
    engine/src/roce_inchain_doorbell.cpp
    engine/src/runtime_patch.cpp
    engine/src/step_executor.cpp
    engine/src/chained_step_ecb.cpp
    engine/src/polar_qjl_kv.cpp
    engine/src/speed_levers.cpp
    engine/src/c_abi.cpp
)

# Guard against orphaned C++20 engine sources (Audit Track C P1-30).
add_library(banz_hbm_stream_scheduler STATIC engine/src/hbm_stream_scheduler.cpp)
get_target_property(_BANZ_SCHED_SRCS banz_hbm_stream_scheduler SOURCES)
file(GLOB _BANZ_ENGINE_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cpp")
get_target_property(_BANZ_LISTED_SRCS banz_f1 SOURCES)
list(APPEND _BANZ_LISTED_SRCS ${_BANZ_SCHED_SRCS})
foreach(_src IN LISTS _BANZ_ENGINE_SRCS)
    file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${_src}")
    list(FIND _BANZ_LISTED_SRCS "${_rel}" _idx)
    if(_idx EQUAL -1)
        message(FATAL_ERROR "Orphaned engine source not listed in CMakeLists.txt: ${_rel}")
    endif()
endforeach()

target_include_directories(banz_f1
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
)

target_compile_options(banz_f1 PRIVATE -Wall -Wextra -Wpedantic -O3)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(banz_f1 PRIVATE -march=native)
endif()
if(UNIX)
    target_link_libraries(banz_f1 PRIVATE dl pthread rt)
endif()

add_executable(banz_gate_bench tools/banz_gate_bench.cpp)
target_link_libraries(banz_gate_bench PRIVATE banz_f1)
target_compile_options(banz_gate_bench PRIVATE -Wall -Wextra -Wpedantic -O3)

add_executable(banz_dump_mme tools/banz_dump_mme.cpp)
add_executable(banz_compile_mme tools/banz_dump_mme.cpp)
target_compile_definitions(banz_compile_mme PRIVATE BANZ_NATIVE_OFFLINE=1)
target_compile_options(banz_compile_mme PRIVATE -Wall -Wextra -Wpedantic -O2)
target_link_libraries(banz_compile_mme PRIVATE banz_f1)
target_link_libraries(banz_dump_mme PRIVATE banz_f1)
target_compile_options(banz_dump_mme PRIVATE -Wall -Wextra -Wpedantic -O2)
if(EXISTS "/usr/include/habanalabs/synapse_api.h" AND EXISTS "/usr/lib/habanalabs/libSynapse.so")
    target_compile_definitions(banz_dump_mme PRIVATE BANZ_HAS_SYNAPSE_OFFLINE=1)
    target_include_directories(banz_dump_mme SYSTEM PRIVATE /usr/include/habanalabs)
    target_link_libraries(banz_dump_mme PRIVATE /usr/lib/habanalabs/libSynapse.so)
endif()

add_executable(banz_repack_c2_bnzw tools/banz_repack_c2_bnzw.cpp)
target_include_directories(banz_repack_c2_bnzw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(banz_repack_c2_bnzw PRIVATE banz_f1)
target_compile_options(banz_repack_c2_bnzw PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

add_executable(banz_repack_allfp8_dense tools/banz_repack_allfp8_dense.cpp)
target_include_directories(banz_repack_allfp8_dense PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(banz_repack_allfp8_dense PRIVATE banz_f1)
target_compile_options(banz_repack_allfp8_dense PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

add_executable(banz_repack_ep4_bnzw tools/banz_repack_ep4_bnzw.cpp)
target_include_directories(banz_repack_ep4_bnzw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(banz_repack_ep4_bnzw PRIVATE banz_f1)
target_compile_options(banz_repack_ep4_bnzw PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

target_include_directories(banz_hbm_stream_scheduler PUBLIC engine/include tools)
target_compile_options(banz_hbm_stream_scheduler PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
add_executable(banz_e2e_compiler_report tools/banz_e2e_compiler_report.cpp)
target_link_libraries(banz_e2e_compiler_report PRIVATE banz_hbm_stream_scheduler)

option(BANZ_BUILD_DECODE_ELFS "Build isolated Gaudi 2 decode kernel overrides" OFF)
option(BANZ_BUILD_QWEN_DECODE "Build the isolated Qwen4 decode runner and kernel overrides" OFF)
option(BANZ_BUILD_WAVE_FP32 "Build isolated Qwen4 split-K prefill with FP32 partials" OFF)
if(BANZ_BUILD_WAVE_FP32)
    set(BANZ_BUILD_QWEN_DECODE ON)
endif()
option(BANZ_BUILD_EXPERT_ORDER "Build an isolated route-preserving FP8 expert schedule" OFF)
option(BANZ_BUILD_KDA_DECODE "Build isolated recurrent decode overrides" OFF)
option(BANZ_BUILD_C2_DECODE "Build isolated kernels for verified K-broadcast C2 packs" OFF)
if(BANZ_BUILD_QWEN_DECODE OR BANZ_BUILD_EXPERT_ORDER OR BANZ_BUILD_KDA_DECODE OR BANZ_BUILD_C2_DECODE)
    set(BANZ_BUILD_DECODE_ELFS ON)
endif()
if(BANZ_BUILD_DECODE_ELFS)
    find_program(BANZ_TPC_CLANG tpc-clang HINTS /opt/habanalabs/bin REQUIRED)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    file(GLOB decode_headers CONFIGURE_DEPENDS kernels/common/*.h)
    function(banz_decode_variant name source)
        set(src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/${source}.c)
        add_custom_command(OUTPUT ${decode_dir}/${name}.o
            COMMAND ${CMAKE_COMMAND} -E make_directory ${decode_dir}
            COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                    ${ARGN} -c ${src} -o ${decode_dir}/${name}.o
            DEPENDS ${src} ${decode_headers} ${extra_decode_deps} VERBATIM)
    endfunction()
    function(banz_decode_object name)
        banz_decode_variant(${name} ${name} ${ARGN})
    endfunction()
    banz_decode_object(banz_native_scatter -Wno-unused-function)
    add_custom_target(banz_native_down_scatter DEPENDS ${decode_dir}/banz_native_scatter.o)
    # Diagnostic original-layout MoE chain. Keep the four kernel ABIs together.
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_mix_elfs)
    banz_decode_object(banz_expert_pack)
    banz_decode_object(banz_expert_mix_select -DBANZ_MIX_BF16)
    banz_decode_variant(banz_expert_mix_select_paired banz_expert_mix_select
                        -DBANZ_MIX_BF16 -DBANZ_MIX_PAIRED_BOUNDS)
    add_custom_target(banz_c2_paired_bounds DEPENDS
        ${decode_dir}/banz_expert_mix_select_paired.o)
    banz_decode_object(banz_expert_column_repair -DBANZ_MIX_REPAIR -DBANZ_REPAIR_KXN)
    banz_decode_object(banz_expert_mix_merge -DBANZ_MIX_BF16)
    banz_decode_variant(banz_expert_column_repair_nxk banz_expert_column_repair -DBANZ_MIX_REPAIR)
    add_custom_target(banz_c2_mix DEPENDS
        ${decode_dir}/banz_expert_column_repair_nxk.o
        ${decode_dir}/banz_expert_pack.o ${decode_dir}/banz_expert_mix_select.o
        ${decode_dir}/banz_expert_column_repair.o ${decode_dir}/banz_expert_mix_merge.o)
    # C2 gate/up takes one 8-float scale row per 384-float expert stride.
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gate_elfs)
    banz_decode_object(banz_expert_gate_gather)
    # Separate four-tensor ABI for a single token with eight unique routes.
    banz_decode_object(banz_expert_gate_gather_one)
    add_custom_target(banz_c2_gate_gather_one DEPENDS
        ${decode_dir}/banz_expert_gate_gather_one.o)
    # Seven tensors. Requires matching validated gate and down command buffers.
    banz_decode_object(banz_expert_pair_one)
    add_custom_target(banz_c2_pair_one DEPENDS ${decode_dir}/banz_expert_pair_one.o)
    foreach(stage IN ITEMS select mask_repair epilogue)
        banz_decode_object(banz_expert_gate_${stage} -DBANZ_GATE_SCALE_PITCH=48 -Wno-unused-function)
    endforeach()
    banz_decode_variant(banz_expert_gate_grouped banz_expert_gate_epilogue
        -DBANZ_GATE_SCALE_PITCH=48 -DBANZ_GATE_GROUPED -Wno-unused-function)
    banz_decode_variant(banz_expert_gate_repair_nxk banz_expert_gate_mask_repair
        -DBANZ_GATE_SCALE_PITCH=48 -DBANZ_GATE_NXK -Wno-unused-function)
    add_custom_target(banz_c2_gate DEPENDS
        ${decode_dir}/banz_expert_gate_repair_nxk.o
        ${decode_dir}/banz_expert_gate_grouped.o
        ${decode_dir}/banz_expert_gate_gather.o ${decode_dir}/banz_expert_gate_select.o
        ${decode_dir}/banz_expert_gate_mask_repair.o ${decode_dir}/banz_expert_gate_epilogue.o)
    set(schedule_flags -DBANZ_GATE_SCALE_PITCH=48 -DBANZ_GATE_SCHEDULED -Wno-unused-function)
    banz_decode_variant(banz_gate_task_select banz_expert_gate_select ${schedule_flags})
    banz_decode_variant(banz_gate_task_repair banz_expert_gate_mask_repair ${schedule_flags})
    banz_decode_variant(banz_gate_task_repair_nxk banz_expert_gate_mask_repair
        ${schedule_flags} -DBANZ_GATE_NXK)
    banz_decode_variant(banz_gate_task_grouped banz_expert_gate_epilogue
        ${schedule_flags} -DBANZ_GATE_GROUPED)
    add_custom_target(banz_c2_gate_scheduled DEPENDS
        ${decode_dir}/banz_expert_gate_gather.o ${decode_dir}/banz_gate_task_select.o
        ${decode_dir}/banz_gate_task_repair.o ${decode_dir}/banz_gate_task_repair_nxk.o
        ${decode_dir}/banz_gate_task_grouped.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/mhc_stream_elfs)
    banz_decode_object(banz_glm53_mhc_sink_norm_f8 -DBANZ_MHC_UNROLL_STREAMS=1)
    add_custom_target(banz_mhc_streams DEPENDS ${decode_dir}/banz_glm53_mhc_sink_norm_f8.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/mhc_ordered_elfs)
    banz_decode_object(banz_glm53_mhc_24tpc_bf16 -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DBANZ_MHC_ORDERED_POST=1)
    add_custom_target(banz_mhc_ordered DEPENDS ${decode_dir}/banz_glm53_mhc_24tpc_bf16.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/device_gu_elfs)
    banz_decode_variant(banz_moe_device_gu banz_moe_mme_ops_bf16
        -DBANZ_MOE_FP32_GATE_UP=1 -DBANZ_MOE_REPAIR_MASK=1)
    add_custom_target(banz_device_gu_elf DEPENDS ${decode_dir}/banz_moe_device_gu.o)
    add_executable(banz_qwen4_device_gu EXCLUDE_FROM_ALL tools/banz_qwen4_runner.cpp)
    target_include_directories(banz_qwen4_device_gu PRIVATE engine/include tools)
    target_compile_definitions(banz_qwen4_device_gu PRIVATE BANZ_GDN_BATCH_RANGE=1
        BANZ_WAVE_FP32_PARTIALS=1 BANZ_DEVICE_GU=1)
    target_compile_options(banz_qwen4_device_gu PRIVATE -O2 -march=native)
    target_link_libraries(banz_qwen4_device_gu PRIVATE banz_f1 pthread dl rt)
    add_dependencies(banz_qwen4_device_gu banz_device_gu_elf)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/native_gu_elfs)
    banz_decode_variant(banz_moe_native_gu banz_moe_mme_ops_bf16
        -DBANZ_MOE_FP32_GATE_UP=1 -DBANZ_NATIVE_PANEL_GU=1)
    add_custom_target(banz_native_gu_elf DEPENDS ${decode_dir}/banz_moe_native_gu.o)
    add_executable(banz_qwen4_native_gu EXCLUDE_FROM_ALL tools/banz_qwen4_runner.cpp)
    target_include_directories(banz_qwen4_native_gu PRIVATE engine/include tools)
    target_compile_definitions(banz_qwen4_native_gu PRIVATE BANZ_GDN_BATCH_RANGE=1
        BANZ_WAVE_FP32_PARTIALS=1 BANZ_DEVICE_GU=1 BANZ_NATIVE_PANEL_GU=1)
    target_compile_options(banz_qwen4_native_gu PRIVATE -O2 -march=native)
    target_link_libraries(banz_qwen4_native_gu PRIVATE banz_f1 pthread dl rt)
    add_dependencies(banz_qwen4_native_gu banz_native_gu_elf)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/selection_elfs)
    banz_decode_object(moe_router_topk_bf16 -DBANZ_ROUTER_REGISTER_PICK=1)
    banz_decode_variant(banz_greedy_token_bf16 batched_sampler_penalty_bf16 -DBANZ_GREEDY_TOKEN_ONLY=1)
    add_custom_target(banz_decode_selection DEPENDS ${decode_dir}/moe_router_topk_bf16.o
                      ${decode_dir}/banz_greedy_token_bf16.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    if(BANZ_BUILD_C2_DECODE)
        set(c2_flags -DBANZ_C2_BROADCAST_SCALES=1 -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_F8MAC_DIRECT_ROUTE=1)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/paired_down_elfs)
        banz_decode_variant(banz_paired_down banz_prmoe_f8mac_fast
                            -DBANZ_F8MAC_PAIR_N=1 -Wno-unused-function)
        add_custom_target(banz_paired_down DEPENDS ${decode_dir}/banz_paired_down.o)
        # Same optional slot, exclusively for packs verified to have K-invariant scales.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_paired_down_elfs)
        banz_decode_variant(banz_paired_down banz_prmoe_f8mac_fast
                            -DBANZ_F8MAC_PAIR_N=1 -DBANZ_C2_BROADCAST_SCALES=1 -Wno-unused-function)
        add_custom_target(banz_c2_paired_down DEPENDS ${decode_dir}/banz_paired_down.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast ${c2_flags})
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1 -DBANZ_C2_BROADCAST_SCALES=1)
        add_custom_target(banz_c2_decode DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o
                          ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gu2_elfs)
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1
                           -DBANZ_C2_BROADCAST_SCALES=1 -DBANZ_GU_TWO_STEPS=1)
        add_custom_target(banz_c2_gu2 DEPENDS ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        # Optional overlay for independent routes with verified K-broadcast scales.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gu_direct_elfs)
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1
                           -DBANZ_C2_BROADCAST_SCALES=1 -DBANZ_GU_TWO_STEPS=1
                           -DBANZ_GU_INDEPENDENT_ROUTES=1)
        add_custom_target(banz_c2_gu_direct DEPENDS ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/gu_split_elfs)
        banz_decode_variant(banz_gu_split_n banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_GU_SPLIT_N=1 -DBANZ_GU_TWO_STEPS=1)
        add_custom_target(banz_gu_split DEPENDS ${decode_dir}/banz_gu_split_n.o)
        # Separate overlay for verified K-broadcast expert scales only.
        # Keep the two tile launches but use the shorter inner MAC loop.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gu_split_elfs)
        banz_decode_variant(banz_gu_split_n banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_GU_SPLIT_N=1 -DBANZ_C2_BROADCAST_SCALES=1)
        add_custom_target(banz_c2_gu_split DEPENDS ${decode_dir}/banz_gu_split_n.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/packed_gu_elfs)
        banz_decode_variant(banz_packed_gu banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_PACKED_GU_BF16=1 -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_GU_DIRECT_ROUTE=1)
        add_custom_target(banz_packed_gu DEPENDS ${decode_dir}/banz_packed_gu.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/packed_gu_shared_elfs)
        banz_decode_variant(banz_packed_gu banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_PACKED_GU_BF16=1 -DBANZ_PACKED_GU_SHARED_X=1
                            -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_GU_DIRECT_ROUTE=1)
        add_custom_target(banz_packed_gu_shared DEPENDS ${decode_dir}/banz_packed_gu.o)
        foreach(threshold IN ITEMS 64 128)
            set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_order${threshold}_elfs)
            banz_decode_object(banz_prmoe_f8mac_fast ${c2_flags} -DBANZ_F8MAC_EXPERT_ORDER=1
                               -DBANZ_F8MAC_ORDER_MIN=${threshold})
            add_custom_target(banz_c2_order${threshold} DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        endforeach()
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_route_outer_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast ${c2_flags} -DBANZ_F8MAC_EXPERT_ORDER=1
                           -DBANZ_F8MAC_ORDER_MIN=128 -DBANZ_F8MAC_ROUTE_OUTER=1)
        add_custom_target(banz_c2_route_outer DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    if(BANZ_BUILD_KDA_DECODE)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_elfs)
        banz_decode_object(banz_glm53_kda_mega_bf16)
        banz_decode_object(banz_decode_slim_kda_bf16 -DBANZ_KDA_UNROLL_PASSES=1)
        add_custom_target(banz_kda_decode DEPENDS
            ${decode_dir}/banz_glm53_kda_mega_bf16.o ${decode_dir}/banz_decode_slim_kda_bf16.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_balanced_elfs)
        banz_decode_object(banz_glm53_kda_mega_bf16 -DBANZ_KDA_BALANCED_DECODE=1)
        add_custom_target(banz_kda_balanced DEPENDS ${decode_dir}/banz_glm53_kda_mega_bf16.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_one_elfs)
        banz_decode_variant(banz_kda_one banz_glm53_kda_mega_bf16
            -DBANZ_KDA_SINGLE_STEP -DBANZ_KDA_BALANCED_DECODE)
        add_custom_target(banz_kda_single_step DEPENDS ${decode_dir}/banz_kda_one.o)
        # Separate overlay for single-step models with a negative KDA lower bound.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_safe_elfs)
        banz_decode_variant(banz_kda_one banz_glm53_kda_mega_bf16
            -DBANZ_KDA_SINGLE_STEP -DBANZ_KDA_BALANCED_DECODE -DBANZ_KDA_SAFE_DECODE)
        add_custom_target(banz_kda_safe_step DEPENDS ${decode_dir}/banz_kda_one.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    if(BANZ_BUILD_EXPERT_ORDER)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/expert_order_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast -DBANZ_F8MAC_TWO_GROUPS=1
                           -DBANZ_F8MAC_DIRECT_ROUTE=1 -DBANZ_F8MAC_EXPERT_ORDER=1)
        add_custom_target(banz_expert_order DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/expert_order64_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast -DBANZ_F8MAC_TWO_GROUPS=1
                           -DBANZ_F8MAC_DIRECT_ROUTE=1 -DBANZ_F8MAC_EXPERT_ORDER=1
                           -DBANZ_F8MAC_ORDER_MIN=64)
        add_custom_target(banz_expert_order64 DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    banz_decode_object(banz_prmoe_f8mac_fast -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_F8MAC_DIRECT_ROUTE=1)
    if(BANZ_BUILD_QWEN_DECODE)
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1)
        set(gu_override ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        set(gdn_range -DBANZ_GDN_BATCH_RANGE=1)
    endif()
    set(extra_decode_deps ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_qwen4_gdn_update.inc)
    if(BANZ_BUILD_QWEN_DECODE)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/hc_decode_elfs)
        banz_decode_variant(banz_hc_act qwen4_hc_ops_bf16 -DBANZ_HC_MODE=0)
        banz_decode_variant(banz_hc_mean qwen4_hc_ops_bf16 -DBANZ_HC_MODE=1)
        banz_decode_variant(banz_hc_epi qwen4_hc_pre_fused_bf16 -DBANZ_HC_EPILOGUE_ONLY=1)
        add_custom_target(banz_hc_decode DEPENDS ${decode_dir}/banz_hc_act.o
                          ${decode_dir}/banz_hc_mean.o ${decode_dir}/banz_hc_epi.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/gdn_decode_elfs)
        banz_decode_variant(banz_gdn_decode banz_qwen4_gdn_mega_24tpc_bf16
                            -DBANZ_GDN_SINGLE_STEP=1 -DBANZ_GDN_BATCH_RANGE=1
                            -DBANZ_GDN_DECODE_ONLY=1)
        add_custom_target(banz_gdn_decode DEPENDS ${decode_dir}/banz_gdn_decode.o)
        # Separate state ABI. Never substitute this object in the normal overlay.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/gdn_tile4_elfs)
        banz_decode_variant(banz_gdn_tile4 banz_qwen4_gdn_mega_24tpc_bf16
                            -DBANZ_GDN_SINGLE_STEP=1 -DBANZ_GDN_BATCH_RANGE=1
                            -DBANZ_GDN_DECODE_ONLY=1 -DBANZ_GDN_TILE4=1)
        add_custom_target(banz_gdn_tile4 DEPENDS ${decode_dir}/banz_gdn_tile4.o)
        add_executable(banz_qwen4_tile4 EXCLUDE_FROM_ALL tools/banz_qwen4_runner.cpp)
        target_include_directories(banz_qwen4_tile4 PRIVATE engine/include tools)
        target_compile_definitions(banz_qwen4_tile4 PRIVATE BANZ_GDN_BATCH_RANGE=1 BANZ_GDN_TILE4_BENCH=1)
        target_compile_options(banz_qwen4_tile4 PRIVATE -O2 -march=native)
        target_link_libraries(banz_qwen4_tile4 PRIVATE banz_f1 pthread dl rt)
        add_dependencies(banz_qwen4_tile4 banz_gdn_tile4)
        option(BANZ_FOLD_KV_SLOTS "Fold batched INT4 KV prefixes in the tile4 test runner" OFF)
        if(BANZ_FOLD_KV_SLOTS)
            target_compile_definitions(banz_qwen4_tile4 PRIVATE BANZ_FOLD_KV_SLOTS=1)
        endif()
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    banz_decode_object(banz_qwen4_gdn_mega_24tpc_bf16 -DBANZ_GDN_SINGLE_STEP=1 ${gdn_range})
    add_custom_target(banz_decode_fast_elfs DEPENDS
        ${decode_dir}/banz_prmoe_f8mac_fast.o ${decode_dir}/banz_qwen4_gdn_mega_24tpc_bf16.o ${gu_override})
    if(BANZ_BUILD_QWEN_DECODE)
        add_executable(banz_qwen4_decode tools/banz_qwen4_runner.cpp)
        target_compile_definitions(banz_qwen4_decode PRIVATE BANZ_GDN_BATCH_RANGE=1)
        target_include_directories(banz_qwen4_decode PRIVATE engine/include tools)
        target_compile_options(banz_qwen4_decode PRIVATE -O2 -march=native -Wall -Wextra -Werror
            $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
        target_link_libraries(banz_qwen4_decode PRIVATE banz_f1 pthread dl rt)
        add_dependencies(banz_qwen4_decode banz_decode_fast_elfs)
        if(BANZ_BUILD_C2_DECODE)
            # Isolated overlay for verified K-broadcast Qwen C2 packs. Select
            # the two-step GU explicitly so a directory copy cannot replace
            # it with the generic kernel of the same name.
            set(qwen_c2_dir ${CMAKE_CURRENT_BINARY_DIR}/qwen_c2_elfs)
            set(qwen_c2_inputs
                c2_elfs/banz_prmoe_f8mac_fast.o
                c2_gu2_elfs/banz_prmoe_f8mac_gu_swiglu_fp8.o
                decode_elfs/banz_qwen4_gdn_mega_24tpc_bf16.o
                gdn_decode_elfs/banz_gdn_decode.o
                gu_split_elfs/banz_gu_split_n.o
                selection_elfs/banz_greedy_token_bf16.o
                selection_elfs/moe_router_topk_bf16.o)
            add_custom_target(banz_qwen_c2_overlay
                COMMAND ${CMAKE_COMMAND} -E make_directory ${qwen_c2_dir}
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${qwen_c2_inputs} ${qwen_c2_dir}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                VERBATIM)
            add_dependencies(banz_qwen_c2_overlay banz_c2_decode banz_c2_gu2
                banz_decode_fast_elfs banz_gdn_decode banz_gu_split banz_decode_selection)
        endif()
        if(BANZ_BUILD_WAVE_FP32)
            set(wave_src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_moe_mme_ops_bf16.c)
            set(wave_obj ${decode_dir}/banz_moe_mme_ops_wide.o)
            add_custom_command(OUTPUT ${wave_obj}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${decode_dir}
                COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                    -DBANZ_WAVE_FP32_PARTIALS=1 -c ${wave_src} -o ${wave_obj}
                DEPENDS ${wave_src} ${decode_headers} VERBATIM)
            add_executable(banz_qwen4_wave_fp32 tools/banz_qwen4_runner.cpp)
            target_include_directories(banz_qwen4_wave_fp32 PRIVATE engine/include tools)
            add_custom_target(banz_wave_fp32_elf DEPENDS ${wave_obj})
            add_dependencies(banz_qwen4_wave_fp32 banz_decode_fast_elfs banz_wave_fp32_elf)
            target_compile_definitions(banz_qwen4_wave_fp32 PRIVATE BANZ_GDN_BATCH_RANGE=1 BANZ_WAVE_FP32_PARTIALS=1)
            target_compile_options(banz_qwen4_wave_fp32 PRIVATE -O2 -march=native -Wall -Wextra -Werror
                $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
            target_link_libraries(banz_qwen4_wave_fp32 PRIVATE banz_f1 pthread dl rt)
        endif()
    endif()
endif()

option(BANZ_BUILD_COMPACT_RUNNERS "Build isolated v5 compact expert runners and matching packer" OFF)
if(BANZ_BUILD_COMPACT_RUNNERS)
    find_program(BANZ_TPC_CLANG tpc-clang HINTS /opt/habanalabs/bin REQUIRED)
    set(pack_src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_moe_dedup_pack_f8_bf16.c)
    set(pack_obj ${CMAKE_CURRENT_BINARY_DIR}/compact_elfs/banz_moe_dedup_pack_compact_v5.o)
    file(GLOB pack_headers CONFIGURE_DEPENDS kernels/common/*.h)
    add_custom_command(OUTPUT ${pack_obj}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/compact_elfs
        COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -c ${pack_src} -o ${pack_obj}
        DEPENDS ${pack_src} ${pack_headers} VERBATIM)
    add_custom_target(banz_compact_packer DEPENDS ${pack_obj})
    add_custom_target(banz_compact_runners)
    foreach(model IN ITEMS qwen4 glm53)
        set(runner banz_${model}_compact_runner)
        add_executable(${runner} tools/banz_${model}_runner.cpp)
        target_compile_definitions(${runner} PRIVATE BANZ_COMPACT_V5=1)
        target_include_directories(${runner} PRIVATE engine/include tools)
        target_compile_options(${runner} PRIVATE -O2 -march=native -Wall -Wextra -Werror
            $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
        target_link_libraries(${runner} PRIVATE banz_f1 pthread dl rt)
        add_dependencies(${runner} banz_compact_packer)
        add_dependencies(banz_compact_runners ${runner})
    endforeach()
endif()

option(BANZ_BUILD_COMPACT_BENCH "Build CPU single-layer OpenBLAS benchmark" OFF)
if(BANZ_BUILD_COMPACT_BENCH)
    find_library(BANZ_OPENBLAS openblas REQUIRED)
    add_executable(banz_compact_expert_bench tools/banz_compact_expert_bench.cpp)
    target_link_libraries(banz_compact_expert_bench PRIVATE ${BANZ_OPENBLAS})
    target_include_directories(banz_compact_expert_bench PRIVATE engine/include)
    target_compile_options(banz_compact_expert_bench PRIVATE -O2 -Wall -Wextra -Werror)
endif()
if(BANZ_BUILD_TESTS)
    enable_testing()
    foreach(component IN ITEMS hbm_stream_scheduler layer_fusion_planner layer_graph_trace prepared_trace compact_experts hbm_window)
        set(test_target test_banz_${component})
        add_executable(${test_target} tests/${test_target}.cpp)
        target_link_libraries(${test_target} PRIVATE banz_hbm_stream_scheduler)
        target_compile_options(${test_target} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${test_target} COMMAND ${test_target})
    endforeach()
    add_executable(test_banz_phase0
        engine/tests/test_phase0_contracts.cpp
    )
    target_link_libraries(test_banz_phase0 PRIVATE banz_f1)
    target_compile_options(test_banz_phase0 PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_phase0_contracts COMMAND test_banz_phase0)

    add_executable(test_banz_async_mtp
        engine/tests/test_async_mtp.cpp
    )
    target_link_libraries(test_banz_async_mtp PRIVATE banz_f1)
    target_compile_options(test_banz_async_mtp PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_async_mtp COMMAND test_banz_async_mtp)

    add_executable(test_banz_step_executor
        engine/tests/test_step_executor.cpp
    )
    target_compile_definitions(test_banz_step_executor PRIVATE BANZ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_banz_step_executor PRIVATE banz_f1)
    target_compile_options(test_banz_step_executor PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_step_executor COMMAND test_banz_step_executor)

    add_executable(test_banz_chained_step_ecb
        engine/tests/test_chained_step_ecb.cpp
    )
    target_link_libraries(test_banz_chained_step_ecb PRIVATE banz_f1)
    target_compile_options(test_banz_chained_step_ecb PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_chained_step_ecb COMMAND test_banz_chained_step_ecb)

    add_executable(test_banz_polar_qjl_kv
        engine/tests/test_polar_qjl_kv.cpp
    )
    target_link_libraries(test_banz_polar_qjl_kv PRIVATE banz_f1)
    target_compile_options(test_banz_polar_qjl_kv PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_polar_qjl_kv COMMAND test_banz_polar_qjl_kv)

    add_executable(test_banz_speed_levers
        engine/tests/test_speed_levers.cpp
    )
    target_link_libraries(test_banz_speed_levers PRIVATE banz_f1)
    target_compile_options(test_banz_speed_levers PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_speed_levers COMMAND test_banz_speed_levers)

    add_executable(test_banz_sync_recipe_base
        engine/tests/test_sync_recipe_base.cpp
    )
    target_link_libraries(test_banz_sync_recipe_base PRIVATE banz_f1)
    target_compile_options(test_banz_sync_recipe_base PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_sync_recipe_base COMMAND test_banz_sync_recipe_base)

    add_executable(test_banz_pchain_fable_w12
        engine/tests/test_pchain_fable_w12.cpp
    )
    target_include_directories(test_banz_pchain_fable_w12 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_pchain_fable_w12 PRIVATE banz_f1)
    target_compile_options(test_banz_pchain_fable_w12 PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_pchain_fable_w12 COMMAND test_banz_pchain_fable_w12)

    add_executable(test_banz_flash_resident_template
        engine/tests/test_flash_resident_template.cpp
    )
    target_include_directories(test_banz_flash_resident_template PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_flash_resident_template PRIVATE banz_f1)
    target_compile_options(test_banz_flash_resident_template PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_flash_resident_template COMMAND test_banz_flash_resident_template)

    add_executable(test_banz_flash_template_inline_box
        engine/tests/test_flash_template_inline_box.cpp
    )
    target_include_directories(test_banz_flash_template_inline_box PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_flash_template_inline_box PRIVATE banz_f1)
    target_compile_options(test_banz_flash_template_inline_box PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_flash_template_inline_box COMMAND test_banz_flash_template_inline_box)

    add_executable(test_banz_shared_m64_dispatch
        engine/tests/test_shared_m64_dispatch.cpp
    )
    target_include_directories(test_banz_shared_m64_dispatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_definitions(test_banz_shared_m64_dispatch PRIVATE BANZ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_banz_shared_m64_dispatch PRIVATE banz_f1)
    target_compile_options(test_banz_shared_m64_dispatch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_shared_m64_dispatch COMMAND test_banz_shared_m64_dispatch)

    add_executable(test_banz_qman_roce_doorbell_probes
        engine/tests/test_qman_roce_doorbell_probes.cpp
    )
    target_include_directories(test_banz_qman_roce_doorbell_probes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_qman_roce_doorbell_probes PRIVATE banz_f1)
    target_compile_options(test_banz_qman_roce_doorbell_probes PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_qman_roce_doorbell_probes COMMAND test_banz_qman_roce_doorbell_probes)

    add_executable(test_banz_native_tpc tests/test_native_tpc.cpp)
    target_link_libraries(test_banz_native_tpc PRIVATE banz_f1)
    target_include_directories(test_banz_native_tpc PRIVATE engine/include)
    target_compile_options(test_banz_native_tpc PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_native_tpc COMMAND test_banz_native_tpc)
    # Intentionally manual, requires an isolated Gaudi 2 test device.
    add_executable(banz_native_tpc_silicon EXCLUDE_FROM_ALL tests/native_tpc_silicon.cpp)
    target_link_libraries(banz_native_tpc_silicon PRIVATE banz_f1)
    add_executable(banz_linear_control EXCLUDE_FROM_ALL tests/linear_control.cpp)
    target_link_libraries(banz_linear_control PRIVATE banz_f1)
    add_executable(banz_moe_engine_comparison EXCLUDE_FROM_ALL tests/moe_engine_comparison.cpp)
    target_link_libraries(banz_moe_engine_comparison PRIVATE banz_f1)

    add_executable(test_banz_native_mme_desc
        tests/test_banz_native_mme_desc.cpp
    )
    target_link_libraries(test_banz_native_mme_desc PRIVATE banz_f1)
    target_compile_options(test_banz_native_mme_desc PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_native_mme_desc COMMAND test_banz_native_mme_desc)
    add_test(NAME banz_compile_mme_roundtrip COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:banz_compile_mme>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compile_mme.cmake)

    add_executable(test_banz_edma_sram_prefetch
        engine/tests/test_edma_sram_prefetch.cpp
    )
    target_link_libraries(test_banz_edma_sram_prefetch PRIVATE banz_f1)
    target_compile_options(test_banz_edma_sram_prefetch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_edma_sram_prefetch COMMAND test_banz_edma_sram_prefetch)

    add_executable(test_banz_roce_inchain_doorbell
        tests/test_banz_roce_inchain_doorbell.cpp
    )
    target_link_libraries(test_banz_roce_inchain_doorbell PRIVATE banz_f1)
    target_compile_options(test_banz_roce_inchain_doorbell PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_roce_inchain_doorbell COMMAND test_banz_roce_inchain_doorbell)

    add_executable(test_banz_repack_c2_bnzw
        tests/test_banz_repack_c2_bnzw.cpp
    )
    target_include_directories(test_banz_repack_c2_bnzw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_repack_c2_bnzw PRIVATE banz_f1)
    target_compile_options(test_banz_repack_c2_bnzw PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_repack_c2_bnzw COMMAND test_banz_repack_c2_bnzw "${CMAKE_CURRENT_BINARY_DIR}/c2_repack_test_tmp")

    add_executable(test_banz_wy_c16_exact
        tests/test_banz_wy_c16_exact.cpp
    )
    target_include_directories(test_banz_wy_c16_exact PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_definitions(test_banz_wy_c16_exact PRIVATE BANZ_WY_TEST_HOST_HEADER=1)
    target_link_libraries(test_banz_wy_c16_exact PRIVATE banz_f1)
    target_compile_options(test_banz_wy_c16_exact PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_wy_c16_exact COMMAND test_banz_wy_c16_exact)

    add_executable(test_grouped_wait tests/test_grouped_wait.cpp)
    target_include_directories(test_grouped_wait PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME grouped_wait COMMAND test_grouped_wait)

    add_executable(test_banz_pchain_v2_dag
        tests/test_banz_pchain_v2_dag.cpp
    )
    target_include_directories(test_banz_pchain_v2_dag PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_pchain_v2_dag PRIVATE banz_f1)
    target_compile_options(test_banz_pchain_v2_dag PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_pchain_v2_dag COMMAND test_banz_pchain_v2_dag)

    add_executable(test_banz_w23_kernels_cpu
        tests/test_banz_w23_kernels_cpu.cpp
    )
    target_compile_options(test_banz_w23_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_w23_kernels_cpu COMMAND test_banz_w23_kernels_cpu)

    add_executable(test_banz_w23_r2_kernels_cpu
        tests/test_banz_w23_r2_kernels_cpu.cpp
    )
    target_compile_options(test_banz_w23_r2_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_w23_r2_kernels_cpu COMMAND test_banz_w23_r2_kernels_cpu)

    add_executable(test_banz_w24_mega_kernels_cpu
        tests/test_banz_w24_mega_kernels_cpu.cpp
    )
    target_compile_options(test_banz_w24_mega_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_w24_mega_kernels_cpu COMMAND test_banz_w24_mega_kernels_cpu)

    add_executable(test_banz_runtime_patch
        tests/test_banz_runtime_patch.cpp
    )
    target_link_libraries(test_banz_runtime_patch PRIVATE banz_f1)
    target_compile_options(test_banz_runtime_patch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_runtime_patch COMMAND test_banz_runtime_patch "${CMAKE_CURRENT_BINARY_DIR}/runtime_patch_test_tmp")

    add_executable(test_banz_repack_allfp8_dense
        tests/test_banz_repack_allfp8_dense.cpp
    )
    target_include_directories(test_banz_repack_allfp8_dense PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_repack_allfp8_dense PRIVATE banz_f1)
    target_compile_options(test_banz_repack_allfp8_dense PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_repack_allfp8_dense COMMAND test_banz_repack_allfp8_dense "${CMAKE_CURRENT_BINARY_DIR}/dense_fp8_repack_test_tmp")

    add_executable(test_banz_fw_v14_even_odd
        tests/test_banz_fw_v14_even_odd.cpp
    )
    target_link_libraries(test_banz_fw_v14_even_odd PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v14_even_odd PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v14_even_odd COMMAND test_banz_fw_v14_even_odd)

    add_executable(test_banz_fw_v15_waveloop
        tests/test_banz_fw_v15_waveloop.cpp
    )
    target_link_libraries(test_banz_fw_v15_waveloop PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v15_waveloop PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v15_waveloop COMMAND test_banz_fw_v15_waveloop)

    add_executable(test_banz_ep4_repack_and_ksob
        tests/test_banz_ep4_repack_and_ksob.cpp
    )
    target_include_directories(test_banz_ep4_repack_and_ksob PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_ep4_repack_and_ksob PRIVATE banz_f1)
    target_compile_options(test_banz_ep4_repack_and_ksob PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_ep4_repack_and_ksob COMMAND test_banz_ep4_repack_and_ksob)

    add_executable(test_banz_fw_v16_slim
        tests/test_banz_fw_v16_slim.cpp
    )
    target_link_libraries(test_banz_fw_v16_slim PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v16_slim PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v16_slim COMMAND test_banz_fw_v16_slim)

    add_executable(test_banz_v16_engine_and_roce
        tests/test_banz_v16_engine_and_roce.cpp
    )
    target_link_libraries(test_banz_v16_engine_and_roce PRIVATE banz_f1)
    target_compile_options(test_banz_v16_engine_and_roce PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_v16_engine_and_roce COMMAND test_banz_v16_engine_and_roce)

    add_executable(test_banz_v16_layer_ccb
        tests/test_banz_v16_layer_ccb.cpp
    )
    target_include_directories(test_banz_v16_layer_ccb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_v16_layer_ccb PRIVATE banz_f1)
    target_compile_options(test_banz_v16_layer_ccb PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_v16_layer_ccb COMMAND test_banz_v16_layer_ccb)

    add_executable(test_banz_fw_v17_turbo
        tests/test_banz_fw_v17_turbo.cpp
    )
    target_link_libraries(test_banz_fw_v17_turbo PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v17_turbo PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v17_turbo COMMAND test_banz_fw_v17_turbo)

    add_executable(test_banz_v17_dsa_and_halfwave
        tests/test_banz_v17_dsa_and_halfwave.cpp
    )
    target_include_directories(test_banz_v17_dsa_and_halfwave PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_v17_dsa_and_halfwave PRIVATE banz_f1)
    target_compile_options(test_banz_v17_dsa_and_halfwave PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_v17_dsa_and_halfwave COMMAND test_banz_v17_dsa_and_halfwave)

    add_executable(test_banz_v19_dsa_dev_chain
        tests/test_banz_v19_dsa_dev_chain.cpp
    )
    target_include_directories(test_banz_v19_dsa_dev_chain PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tools
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(test_banz_v19_dsa_dev_chain PRIVATE banz_f1)
    target_compile_options(test_banz_v19_dsa_dev_chain PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_v19_dsa_dev_chain COMMAND test_banz_v19_dsa_dev_chain)
endif()
