#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ge {

// Extracted Gaudi 2 TPC kernel binary ready for HBM upload & Gaudi2TpcDesc execution.
// Padded to 256-byte instruction cache alignment as required by Gaudi 2 TPC hardware.
struct TpcKernelImage {
    std::string          name;
    std::vector<uint8_t> text_bytes;              // Raw `.text` machine code, 256-byte padded
    uint32_t             raw_size = 0;
    uint16_t             elf_machine = 0;
    bool                 has_metadata = false;    // True when `.tpc_metadata` / `.TPC_METADATA` was parsed
    uint32_t             metadata_version = 0;    // `.tpc_metadata` bytes [0..3] (little-endian)
    uint8_t              special_function_used = 0; // `.tpc_metadata` byte [4] (SFU/LUT flag)
    bool                 small_vlm = false;       // True iff `special_function_used != 0` (16 KiB vs 80 KiB VLM)
    uint32_t             rodata_size = 0;         // Total bytes of non-empty `.rodata` sections found
    bool                 has_unsupported_rodata = false; // Flagged & warned if `.rodata` is non-empty
};

// Pure C++20 ELF32/ELF64 `.text` + `.tpc_metadata` extractor for `tpc-clang -march=gaudi2` `.o` files.
// Zero libelf dependency; validates ELF magic, class, exact bounded section names, and bounds.
// Set `reject_rodata = true` to fail closed if the object contains non-empty `.rodata`.
std::optional<TpcKernelImage> load_tpc_elf_text(const std::string& obj_path,
                                                const std::string& kernel_name = "",
                                                bool reject_rodata = false);

} // namespace ge
