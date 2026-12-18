// PE32 i386 images written by tests: an EXE or DLL with the sections,
// exports, imports and TLS directory a test asks for, laid out as a linker
// would (headers in the first 0x200 bytes, FileAlignment 0x200,
// SectionAlignment 0x1000), for PeImage::Load and the runtime's module
// loading to read like any file.
//
//   pe_test::Image dll(0x10000000, true);
//   dll.AddSection(".text", 0x1000, 0x200, pe_test::kCode, 0xCC);
//   dll.AddSection(".rdata", 0x2000, 0x400, pe_test::kReadOnlyData);
//   dll.SetExports(0x2000, "a.dll", {{"Hook", 0x1010}});
//   dll.Write("a.dll");
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace pe_test {

// Section characteristics.
inline constexpr uint32_t kCode = 0x60000020;          // code, execute, read
inline constexpr uint32_t kReadOnlyData = 0x40000040;  // initialised data, read
inline constexpr uint32_t kData = 0xC0000040;          // initialised data, read, write

class Image {
 public:
  Image(uint32_t base, bool dll) : base_(base), dll_(dll) {}

  // A section at `rva` with `raw_size` bytes in the file (a multiple of
  // 0x200), all `fill`, and a VirtualSize of one page.
  void AddSection(const char* name, uint32_t rva, uint32_t raw_size, uint32_t characteristics,
                  uint8_t fill = 0) {
    sections_.push_back({name, rva, characteristics, std::vector<uint8_t>(raw_size, fill)});
  }

  void SetEntry(uint32_t rva) { entry_rva_ = rva; }
  void SetStackReserve(uint32_t bytes) { stack_reserve_ = bytes; }

  // Bytes at an RVA inside a section's raw data.
  void Put32(uint32_t rva, uint32_t v) { std::memcpy(At(rva, 4), &v, 4); }
  void Put16(uint32_t rva, uint16_t v) { std::memcpy(At(rva, 2), &v, 2); }
  void PutStr(uint32_t rva, const std::string& s) {
    std::memcpy(At(rva, s.size() + 1), s.c_str(), s.size() + 1);
  }

  // The export directory at `rva` (in a section), its tables after it:
  // ordinals from 1, in the order given.
  void SetExports(uint32_t rva, const std::string& dll_name,
                  const std::vector<std::pair<std::string, uint32_t>>& exports) {
    const uint32_t n = uint32_t(exports.size());
    const uint32_t funcs = rva + 40, names = funcs + 4 * n, ords = names + 4 * n;
    uint32_t str = ords + 2 * n;
    str = (str + 3) & ~3u;
    PutStr(str, dll_name);
    Put32(rva + 12, str);
    str += uint32_t(dll_name.size() + 1);
    Put32(rva + 16, 1);  // ordinal base
    Put32(rva + 20, n);
    Put32(rva + 24, n);
    Put32(rva + 28, funcs);
    Put32(rva + 32, names);
    Put32(rva + 36, ords);
    for (uint32_t i = 0; i < n; i++) {
      Put32(funcs + 4 * i, exports[i].second);
      Put32(names + 4 * i, str);
      Put16(ords + 2 * i, uint16_t(i));
      PutStr(str, exports[i].first);
      str += uint32_t(exports[i].first.size() + 1);
    }
    SetDirectory(0, rva, str - rva);
  }

  // The import descriptors at `rva` (in a section), each DLL's lookup and
  // address tables and hint/name entries after them, imports by name.
  void SetImports(uint32_t rva,
                  const std::vector<std::pair<std::string, std::vector<std::string>>>& imports) {
    const uint32_t descs_size = 20 * uint32_t(imports.size() + 1);
    uint32_t cur = rva + descs_size;
    for (size_t k = 0; k < imports.size(); k++) {
      const auto& [dll, syms] = imports[k];
      const uint32_t ilt = cur, iat = cur + 4 * uint32_t(syms.size() + 1);
      cur = iat + 4 * uint32_t(syms.size() + 1);
      for (size_t i = 0; i < syms.size(); i++) {
        Put32(ilt + 4 * uint32_t(i), cur);
        Put32(iat + 4 * uint32_t(i), cur);
        PutStr(cur + 2, syms[i]);
        cur += uint32_t(2 + syms[i].size() + 1 + 1) & ~1u;
      }
      PutStr(cur, dll);
      const uint32_t desc = rva + 20 * uint32_t(k);
      Put32(desc, ilt);
      Put32(desc + 12, cur);
      Put32(desc + 16, iat);
      cur += uint32_t(dll.size() + 1 + 3) & ~3u;
    }
    SetDirectory(1, rva, descs_size);
  }

  // IMAGE_TLS_DIRECTORY32 at `rva` (in a section): the template is
  // [raw_start, raw_end), its index is written to `index`, `callbacks` is
  // the null-terminated callback list (RVAs; written as VAs).
  void SetTls(uint32_t rva, uint32_t raw_start, uint32_t raw_end, uint32_t index,
              uint32_t callbacks, uint32_t zero_fill) {
    Put32(rva, base_ + raw_start);
    Put32(rva + 4, base_ + raw_end);
    Put32(rva + 8, base_ + index);
    Put32(rva + 12, base_ + callbacks);
    Put32(rva + 16, zero_fill);
    SetDirectory(9, rva, 24);
  }

  std::vector<uint8_t> Bytes() const {
    uint32_t file_size = 0x200, image_size = 0x1000;
    for (const Section& s : sections_) {
      file_size += uint32_t(s.raw.size());
      image_size = std::max(image_size, s.rva + 0x1000);
    }
    std::vector<uint8_t> d(file_size, 0);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(&d[off], &v, 4); };
    auto put16 = [&](size_t off, uint16_t v) { std::memcpy(&d[off], &v, 2); };
    put16(0, 0x5A4D);  // MZ
    put32(0x3C, 0x40);
    const size_t pe = 0x40, oh = pe + 24;
    put32(pe, 0x00004550);
    put16(pe + 4, 0x14C);  // Machine: i386
    put16(pe + 6, uint16_t(sections_.size()));
    put16(pe + 20, 0xE0);                    // SizeOfOptionalHeader
    put16(pe + 22, dll_ ? 0x2102 : 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE (| DLL)
    put16(oh, 0x10B);                        // PE32
    put32(oh + 16, entry_rva_);
    put32(oh + 28, base_);
    put32(oh + 32, 0x1000);  // SectionAlignment
    put32(oh + 36, 0x200);   // FileAlignment
    put32(oh + 56, image_size);
    put32(oh + 60, 0x200);  // SizeOfHeaders
    put32(oh + 72, stack_reserve_);
    put32(oh + 92, 16);  // NumberOfRvaAndSizes
    for (int i = 0; i < 16; i++) {
      put32(oh + 96 + 8 * size_t(i), dirs_[i].first);
      put32(oh + 100 + 8 * size_t(i), dirs_[i].second);
    }
    size_t raw = 0x200;
    for (size_t i = 0; i < sections_.size(); i++) {
      const Section& s = sections_[i];
      const size_t sh = oh + 0xE0 + 40 * i;
      std::memcpy(&d[sh], s.name, std::min<size_t>(std::strlen(s.name), 8));
      put32(sh + 8, 0x1000);  // VirtualSize
      put32(sh + 12, s.rva);
      put32(sh + 16, uint32_t(s.raw.size()));
      put32(sh + 20, uint32_t(raw));
      put32(sh + 36, s.characteristics);
      std::memcpy(&d[raw], s.raw.data(), s.raw.size());
      raw += s.raw.size();
    }
    return d;
  }

  bool Write(const std::filesystem::path& path) const {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    const std::vector<uint8_t> d = Bytes();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(d.data()), std::streamsize(d.size()));
    return bool(f);
  }

 private:
  struct Section {
    const char* name;
    uint32_t rva, characteristics;
    std::vector<uint8_t> raw;
  };

  uint8_t* At(uint32_t rva, size_t n) {
    for (Section& s : sections_)
      if (rva >= s.rva && rva - s.rva + n <= s.raw.size()) return &s.raw[rva - s.rva];
    std::fprintf(stderr, "pe_image_builder: RVA %08X (+%zu) is in no section's raw data\n",
                 rva, n);
    std::abort();
  }
  void SetDirectory(int i, uint32_t rva, uint32_t size) { dirs_[i] = {rva, size}; }

  uint32_t base_;
  bool dll_;
  uint32_t entry_rva_ = 0, stack_reserve_ = 0x100000;
  std::vector<Section> sections_;
  std::pair<uint32_t, uint32_t> dirs_[16] = {};
};

}  // namespace pe_test
