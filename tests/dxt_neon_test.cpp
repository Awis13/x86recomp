// The NEON palette expansion of the software DXT decoder (gfx/format.cpp,
// RECOMP_NEON_DXT=1) against the scalar one: every selector byte in every
// row of a block, for random endpoints in both colour modes (DXT1's
// 3-colour mode with transparent black included); then whole textures of
// DXT1-5 through DecodeDxt, partial blocks, padded pitch and unaligned
// buffers, nothing written outside. ARM64 only (skipped elsewhere).
//
//   dxt_neon_test [--bench]   (--bench: ns per block, scalar and NEON)

#include "runtime/gfx/format.cpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace recomp::gfx;

#if defined(RECOMP_NEON_DXT_PATH)
static int Bench() {
  std::mt19937 rng(7);
  for (auto f : {Format::DXT1, Format::DXT5}) {
    const int w = 1024, h = 1024;
    const uint32_t pitch = RowPitch(f, w);
    std::vector<uint8_t> src(size_t(pitch) * RowCount(f, h));
    for (auto& x : src) x = uint8_t(rng());
    std::vector<uint32_t> out(size_t(w) * h);
    for (bool neon : {false, true}) {
      double best = 1e30;
      for (int rep = 0; rep < 20; rep++) {
        const auto t0 = std::chrono::steady_clock::now();
        if (neon)
          DecodeBlocks<true>(src.data(), pitch, f, w, h, out.data());
        else
          DecodeBlocks<false>(src.data(), pitch, f, w, h, out.data());
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, ns / (w / 4 * h / 4));
      }
      std::printf("%s %s: %.2f ns per block\n", f == Format::DXT1 ? "DXT1" : "DXT5", neon ? "neon" : "scalar", best);
    }
  }
  return 0;
}
#endif

int main(int argc, char** argv) {
#if !defined(RECOMP_NEON_DXT_PATH)
  (void)argc, (void)argv;
  std::printf("dxt_neon: skipped (no ARM64 NEON)\n");
  return 0;
#else
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return Bench();
  int bad = 0;
  std::mt19937 rng(15);
  // Every selector byte in each row (rows differ, so a row mix-up shows).
  long blocks = 0;
  for (bool dxt1 : {true, false}) {
    for (int k = 0; k < 2048; k++) {
      uint16_t c0 = uint16_t(rng()), c1 = uint16_t(rng());
      if (k % 4 == 1) std::swap(c0, c1);         // either order: both modes
      if (k % 16 == 2) c1 = c0;                    // equal endpoints
      if (k == 3) c0 = 0, c1 = 0xFFFF;
      for (int v = 0; v < 256; v++, blocks++) {
        const uint8_t b[8] = {uint8_t(c0), uint8_t(c0 >> 8), uint8_t(c1), uint8_t(c1 >> 8),
                              uint8_t(v), uint8_t(v + 1), uint8_t(v + 85), uint8_t(v + 170)};
        uint32_t a[16], n[16];
        ColorBlock<false>(b, a, dxt1);
        ColorBlock<true>(b, n, dxt1);
        if (std::memcmp(a, n, sizeof a) != 0 && bad++ < 5)
          std::printf("FAIL block %04x %04x selectors %02x dxt1 %d\n", c0, c1, v, int(dxt1));
      }
    }
  }
  // Whole textures through DecodeDxt, as the backends call it.
  if (setenv("RECOMP_NEON_DXT", "1", 1) != 0) return 1;
  long textures = 0;
  for (auto f : {Format::DXT1, Format::DXT2, Format::DXT3, Format::DXT4, Format::DXT5}) {
    for (int i = 0; i < 2000; i++, textures++) {
      const int w = 1 + int(rng() % 65), h = 1 + int(rng() % 65);
      const uint32_t pitch = RowPitch(f, w) + rng() % 17;
      std::vector<uint8_t> src(1 + size_t(pitch) * ((h + 3) / 4));
      for (auto& x : src) x = uint8_t(rng());
      std::vector<uint32_t> a(size_t(w) * h + 2, 42), b = a;
      DecodeBlocks<false>(src.data() + 1, pitch, f, w, h, a.data() + 1);
      DecodeDxt(src.data() + 1, pitch, f, w, h, b.data() + 1);
      if ((a != b || b.front() != 42 || b.back() != 42) && bad++ < 5)
        std::printf("FAIL texture format %d %dx%d pitch %u\n", int(f), w, h, pitch);
    }
  }
  std::printf("dxt_neon: %ld blocks, %ld textures, %s\n", blocks, textures, bad ? "FAILED" : "same as scalar");
  return bad ? 1 : 0;
#endif
}
