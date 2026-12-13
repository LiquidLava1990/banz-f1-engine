# CPU only. Keep generated fixtures inside the test build directory.
string(RANDOM LENGTH 12 suffix)
set(out "${CMAKE_CURRENT_BINARY_DIR}/mme-${suffix}")
file(MAKE_DIRECTORY "${out}")
file(WRITE "${out}/plan.json" [=[
[{"m":64,"k":128,"n":128},{"m":64,"k":128,"n":128,"batch":2}]
]=])
file(WRITE "${out}/bad.json" [=[ [{"m":64,"k":128,"n":128,"batch":0}] ]=])
function(check_compile expected pattern)
    execute_process(COMMAND "${COMPILER}" ${ARGN} WORKING_DIRECTORY "${out}"
        RESULT_VARIABLE status OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT "${status}" STREQUAL "${expected}" OR NOT "${stdout}${stderr}" MATCHES "${pattern}")
        message(FATAL_ERROR "Unexpected compiler result ${status} for ${ARGN}: ${stdout}${stderr}")
    endif()
endfunction()
check_compile(0 "shapes=2 native=2 retained=0" --shapes-json plan.json --out original.bzf1)
check_compile(0 "batch=2" --reference original.bzf1 --list)
check_compile(2 "unused output" --out original.bzf1)
check_compile(0 "roundtrip=exact reference=exact" --reference original.bzf1 --out rebuilt.bzf1)
check_compile(1 "invalid batch" --shapes-json bad.json --out invalid.bzf1)
file(WRITE "${out}/overflow.json" [=[
[{"m":4194304,"k":4194304,"n":4194304,"batch":1048576}]
]=])
check_compile(1 "coordinate range" --shapes-json overflow.json --out invalid.bzf1)
foreach(field IN ITEMS "native_geometry" "compact_tail")
    file(WRITE "${out}/layout.json" "[{\"m\":64,\"k\":128,\"n\":128,\"${field}\":8}]")
    check_compile(1 "Invalid native geometry" --shapes-json layout.json --out invalid.bzf1)
endforeach()
file(WRITE "${out}/conflict.json" [=[
[{"m":64,"k":128,"n":128},{"m":64,"k":128,"n":128,"compact_tail":true}]
]=])
check_compile(1 "Conflicting native layouts" --shapes-json conflict.json --out invalid.bzf1)
function(check_plan name count golden)
    set(plan "${CMAKE_CURRENT_LIST_DIR}/../models/native_mme/${name}.json")
    check_compile(0 "shapes=${count} native=${count} retained=0 roundtrip=exact reference=none"
        --shapes-json "${plan}" --out "${name}.bzf1")
    check_compile(0 "shapes=${count} native=${count} retained=0 roundtrip=exact reference=exact"
        --reference "${name}.bzf1" --out "${name}-rebuilt.bzf1")
    # R31 hardware fixtures, serialized in sorted key order. Cover all descriptor
    # words and patch offsets, even when both compiler paths change together.
    foreach(suffix IN ITEMS "" "-rebuilt")
        file(SHA256 "${out}/${name}${suffix}.bzf1" digest)
        if(NOT digest STREQUAL golden)
            message(FATAL_ERROR "Descriptor mismatch for ${name}${suffix}: ${digest}")
        endif()
    endforeach()
endfunction()
check_plan(qwen4_tp1 119 103649244d1ea8bbc3cab34c09242bba1f2c5020202d88387dcddc777de5cf8b)
check_plan(qwen4_flash 2 8ad6b73ae903013d4809bfadbbf57979c83d98d83260e5842714741a0d73b160)
check_plan(glm53_tp4 147 040d7138f745085a6fbd00877df70a38180752bbfc9d881df68f531bb23a7196)
check_compile(2 "standalone shape plan" --coalesce-wide --reference original.bzf1 --out invalid.bzf1)
check_compile(0 "native=119 retained=0" --coalesce-wide --shapes-json
    "${CMAKE_CURRENT_LIST_DIR}/../models/native_mme/qwen4_tp1.json" --out wide.bzf1)
file(SHA256 "${out}/wide.bzf1" wide_digest)
if(NOT wide_digest STREQUAL "007b5c4054375c6ea0c0cdae2711272fe6001af4cb08ca098880972dfe8a8ea4")
    message(FATAL_ERROR "Wide decode differs from the tested cache")
endif()
check_compile(2 "nonempty reference" --reference bad.json --out invalid.bzf1)
if(EXISTS "${out}/invalid.bzf1")
    message(FATAL_ERROR "Invalid input produced a cache")
endif()
file(REMOVE_RECURSE "${out}")
