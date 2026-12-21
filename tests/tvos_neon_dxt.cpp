// Standalone Apple silicon parity test (from repository root):
// clang++ -O2 -std=c++20 -Isrc tests/tvos_neon_dxt.cpp -o /tmp/dxt && /tmp/dxt
// Compile the tvOS decoder into this test only, without the full renderer.
#define RECOMP_TV_NEON_DXT_TEST 1
#include <cstdio>
#include "runtime/gfx/format.cpp"
#include <random>
#include <vector>
using namespace recomp::gfx;
int main() {
  if (setenv("RECOMP_TV_NEON_DXT", "1", 1) != 0) return 1;
  std::mt19937 rng(15);
  for (auto f : {Format::DXT1, Format::DXT2, Format::DXT3, Format::DXT4, Format::DXT5}) {
    for (int i = 0; i < 2000; ++i) {
      int w = 1 + rng()%65, h = 1 + rng()%65;
      uint32_t pitch = RowPitch(f, w) + rng()%17;
      std::vector<uint8_t> src(1 + pitch * ((h+3)/4));
      for (auto& x : src) x = rng();
      if (i % 4 == 0) {
        const int c = f == Format::DXT1 ? 1 : 9;
        src[c] = src[c+1] = src[c+2] = src[c+3] = 0;
      }
      std::vector<uint32_t> a(w*h+2, 42), b = a;
      DecodeBlocks<false>(src.data()+1, pitch, f, w, h, a.data()+1);
      DecodeBlocks<true>(src.data()+1, pitch, f, w, h, b.data()+1);
      if (a != b || b.front()!=42 || b.back()!=42) return 1;
      std::fill(b.begin(), b.end(), 42);
      DecodeDxt(src.data()+1, pitch, f, w, h, b.data()+1);
      if (a != b || b.front()!=42 || b.back()!=42) return 1;
    }
    printf("DXT %d: 2000 matched\n", int(f));
  }
}
