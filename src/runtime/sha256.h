#pragma once
// SHA-256 (FIPS 180-4), to check that a file is the one a build was made
// from (GameConfig::LiftedDll::sha256).

#include <cstddef>
#include <cstdint>
#include <string>

namespace recomp {

class Sha256 {
 public:
  Sha256();
  void Update(const void* data, size_t size);
  // The digest as 64 lower-case hex digits. Ends the computation.
  std::string HexDigest();

 private:
  void Block(const uint8_t* p);
  uint32_t h_[8];
  uint8_t buf_[64];
  size_t buffered_ = 0;
  uint64_t total_ = 0;
};

// The SHA-256 of a whole host file as 64 lower-case hex digits; empty if
// it cannot be read.
std::string Sha256OfFile(const std::string& path);

}  // namespace recomp
