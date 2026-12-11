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
    engine/src/step_executor.cpp
    engine/src/chained_step_ecb.cpp
    engine/src/polar_qjl_kv.cpp
    engine/src/speed_levers.cpp
    engine/src/c_abi.cpp
)

# Guard against orphaned C++20 engine sources.
file(GLOB _BANZ_ENGINE_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cpp")
get_target_property(_BANZ_LISTED_SRCS banz_f1 SOURCES)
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
target_link_libraries(banz_dump_mme PRIVATE banz_f1)
target_compile_options(banz_dump_mme PRIVATE -Wall -Wextra -Wpedantic -O2)
if(EXISTS "/usr/include/habanalabs/synapse_api.h" AND EXISTS "/usr/lib/habanalabs/libSynapse.so")
    target_compile_definitions(banz_dump_mme PRIVATE BANZ_HAS_SYNAPSE_OFFLINE=1)
    target_include_directories(banz_dump_mme SYSTEM PRIVATE /usr/include/habanalabs)
    target_link_libraries(banz_dump_mme PRIVATE /usr/lib/habanalabs/libSynapse.so)
endif()

if(BANZ_BUILD_TESTS)
    enable_testing()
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

    add_executable(test_banz_pchain_barriers
        engine/tests/test_pchain_barriers.cpp
    )
    target_include_directories(test_banz_pchain_barriers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_pchain_barriers PRIVATE banz_f1)
    target_compile_options(test_banz_pchain_barriers PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_pchain_barriers COMMAND test_banz_pchain_barriers)

    add_executable(test_banz_flash_resident_template
        engine/tests/test_flash_resident_template.cpp
    )
    target_include_directories(test_banz_flash_resident_template PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_flash_resident_template PRIVATE banz_f1)
    target_compile_options(test_banz_flash_resident_template PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_flash_resident_template COMMAND test_banz_flash_resident_template)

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

    add_executable(test_banz_native_mme_desc
        tests/test_banz_native_mme_desc.cpp
    )
    target_link_libraries(test_banz_native_mme_desc PRIVATE banz_f1)
    target_compile_options(test_banz_native_mme_desc PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_native_mme_desc COMMAND test_banz_native_mme_desc)

    add_executable(test_banz_edma_sram_prefetch
        engine/tests/test_edma_sram_prefetch.cpp
    )
    target_link_libraries(test_banz_edma_sram_prefetch PRIVATE banz_f1)
    target_compile_options(test_banz_edma_sram_prefetch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_edma_sram_prefetch COMMAND test_banz_edma_sram_prefetch)
endif()
