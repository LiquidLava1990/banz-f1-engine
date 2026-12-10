#include "banz/tpc_elf.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace ge {

namespace {

#pragma pack(push, 1)
struct Elf32Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint32_t e_entry;
    uint32_t e_phoff;
    uint32_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf32Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint32_t sh_flags;
    uint32_t sh_addr;
    uint32_t sh_offset;
    uint32_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint32_t sh_addralign;
    uint32_t sh_entsize;
};

struct Elf64Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf64Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};
#pragma pack(pop)

inline constexpr size_t kTpcIcacheAlign = 256u;

// Exact bounded section-name equality check against ELF `shstrtab` (never matches prefixes
// such as `.text.foo`, and guarantees the NUL terminator lies within `max_len`).
bool section_name_equals(const char* name_ptr, size_t max_len, const char* target) noexcept {
    const size_t target_len = std::strlen(target);
    if (target_len >= max_len) return false;
    return std::memcmp(name_ptr, target, target_len) == 0 && name_ptr[target_len] == '\0';
}

bool section_name_is_rodata(const char* name_ptr, size_t max_len) noexcept {
    if (section_name_equals(name_ptr, max_len, ".rodata")) return true;
    constexpr const char kPrefix[] = ".rodata.";
    constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
    if (max_len <= kPrefixLen) return false;
    if (std::memcmp(name_ptr, kPrefix, kPrefixLen) != 0) return false;
    return std::memchr(name_ptr + kPrefixLen, '\0', max_len - kPrefixLen) != nullptr;
}

template <typename Ehdr, typename Shdr>
std::optional<TpcKernelImage> extract_text(const std::vector<uint8_t>& raw,
                                           const std::string& obj_path,
                                           const std::string& kernel_name,
                                           bool reject_rodata) {
    if (raw.size() < sizeof(Ehdr)) return std::nullopt;
    Ehdr eh{};
    std::memcpy(&eh, raw.data(), sizeof(eh));
    if (eh.e_shoff == 0u || eh.e_shnum == 0u || eh.e_shstrndx >= eh.e_shnum) return std::nullopt;
    if (eh.e_shentsize < sizeof(Shdr)) return std::nullopt;
    const uint64_t raw_size = static_cast<uint64_t>(raw.size());
    const uint64_t sh_table_bytes =
        static_cast<uint64_t>(eh.e_shnum) * static_cast<uint64_t>(eh.e_shentsize);
    if (static_cast<uint64_t>(eh.e_shoff) > raw_size ||
        sh_table_bytes > raw_size - static_cast<uint64_t>(eh.e_shoff)) {
        return std::nullopt;
    }

    auto read_shdr = [&](uint16_t idx) -> Shdr {
        Shdr sh{};
        std::memcpy(&sh, raw.data() + static_cast<uint64_t>(eh.e_shoff) + static_cast<uint64_t>(idx) * eh.e_shentsize, sizeof(sh));
        return sh;
    };

    const Shdr strtab = read_shdr(eh.e_shstrndx);
    if (static_cast<uint64_t>(strtab.sh_offset) > raw_size ||
        static_cast<uint64_t>(strtab.sh_size) > raw_size - static_cast<uint64_t>(strtab.sh_offset)) {
        return std::nullopt;
    }

    TpcKernelImage img;
    img.name = kernel_name.empty() ? obj_path : kernel_name;
    img.elf_machine = eh.e_machine;
    bool found_text = false;
    uint64_t rodata_total = 0ULL;

    for (uint16_t i = 0; i < eh.e_shnum; ++i) {
        const Shdr sh = read_shdr(i);
        if (sh.sh_name >= strtab.sh_size) continue;
        const char* name_ptr = reinterpret_cast<const char*>(raw.data() + strtab.sh_offset + sh.sh_name);
        const size_t max_len = static_cast<size_t>(strtab.sh_size - sh.sh_name);

        if (section_name_equals(name_ptr, max_len, ".text") && sh.sh_size > 0u) {
            if (static_cast<uint64_t>(sh.sh_offset) > raw_size ||
                static_cast<uint64_t>(sh.sh_size) > raw_size - static_cast<uint64_t>(sh.sh_offset)) {
                return std::nullopt;
            }
            if (static_cast<uint64_t>(sh.sh_size) > static_cast<uint64_t>(UINT32_MAX) - (kTpcIcacheAlign - 1u)) {
                return std::nullopt;
            }
            img.raw_size = static_cast<uint32_t>(sh.sh_size);
            const size_t padded = ((static_cast<size_t>(sh.sh_size) + kTpcIcacheAlign - 1u) / kTpcIcacheAlign) * kTpcIcacheAlign;
            img.text_bytes.assign(padded, 0u);
            std::memcpy(img.text_bytes.data(), raw.data() + sh.sh_offset, static_cast<size_t>(sh.sh_size));
            found_text = true;
        } else if (section_name_equals(name_ptr, max_len, ".tpc_metadata") ||
                   section_name_equals(name_ptr, max_len, ".TPC_METADATA")) {
            if (static_cast<uint64_t>(sh.sh_offset) > raw_size ||
                static_cast<uint64_t>(sh.sh_size) > raw_size - static_cast<uint64_t>(sh.sh_offset)) {
                return std::nullopt;
            }
            // Gaudi 2 tpc-clang `.tpc_metadata` binary header:
            //   bytes [0..3] : uint32_t version (little-endian, e.g. 0x14)
            //   byte  [4]    : uint8_t  specialFunctionUsed (1 => requires small_vlm=1, 16 KiB VLM)
            if (sh.sh_size >= 5u) {
                const uint8_t* meta = raw.data() + sh.sh_offset;
                uint32_t ver = 0u;
                std::memcpy(&ver, meta, sizeof(ver));
                img.has_metadata = true;
                img.metadata_version = ver;
                img.special_function_used = meta[4];
                img.small_vlm = (meta[4] != 0u);
            }
        } else if (section_name_is_rodata(name_ptr, max_len) && sh.sh_size > 0u) {
            rodata_total += static_cast<uint64_t>(sh.sh_size);
        }
    }

    if (!found_text) return std::nullopt;

    if (rodata_total > 0ULL) {
        img.has_unsupported_rodata = true;
        img.rodata_size = (rodata_total > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
                              ? std::numeric_limits<uint32_t>::max()
                              : static_cast<uint32_t>(rodata_total);
        std::fprintf(stderr,
                     "[WARN] load_tpc_elf_text(%s): non-empty .rodata (%u bytes) is not loaded into HBM by raw .text loader\n",
                     obj_path.c_str(), img.rodata_size);
        if (reject_rodata) {
            return std::nullopt;
        }
    }
    return img;
}

} // namespace

std::optional<TpcKernelImage> load_tpc_elf_text(const std::string& obj_path,
                                                const std::string& kernel_name,
                                                bool reject_rodata) {
    std::ifstream ifs(obj_path, std::ios::binary | std::ios::ate);
    if (!ifs) return std::nullopt;
    const auto fsize = ifs.tellg();
    if (fsize < 16) return std::nullopt;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), fsize)) return std::nullopt;

    if (raw[0] != 0x7Fu || raw[1] != 'E' || raw[2] != 'L' || raw[3] != 'F') {
        return std::nullopt;
    }
    if (raw[4] == 1u) {
        return extract_text<Elf32Ehdr, Elf32Shdr>(raw, obj_path, kernel_name, reject_rodata);
    }
    if (raw[4] == 2u) {
        return extract_text<Elf64Ehdr, Elf64Shdr>(raw, obj_path, kernel_name, reject_rodata);
    }
    return std::nullopt;
}

} // namespace ge
