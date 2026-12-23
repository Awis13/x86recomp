// FPATAN in fixed point against the binary128 path it stands in for: every result, flag and register bit for bit over
// random operands under every rounding mode, the error its proof allows measured against the binary128 value, and what a
// call takes each way.
//
//   fast_atan_test [CASES] [SEED]
#include "runtime/x87.cpp"  // for what is private in there

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <time.h>

namespace recomp::x87 {
namespace {

std::mt19937_64 g_rng;
uint64_t Rand() { return g_rng(); }

uint64_t Significand() {
  const uint64_t s = Rand() | kJ;
  switch (Rand() % 8) {
    case 0: case 1: return s & ~((1ull << 40) - 1);  // a float's
    case 2: return s & ~((1ull << 11) - 1);          // a double's
    case 3: return kJ;
    case 4: return ~0ull - Rand() % 4;
    default: return s;
  }
}

// y and x: mostly within a few powers of two, x often exactly 1 (what a program that divided first passes), their ratio
// often next to a multiple of 1/128 or half way between two; now and then outside of what the fast path takes.
void Operands(F80* y, F80* x) {
  *x = {Rand() % 3 ? Significand() : kJ, uint16_t(0x3FFF + (Rand() % 3 ? 0 : int(Rand() % 12) - 6))};
  const int range = Rand() % 6 ? 9 : 24;
  *y = {Significand(), uint16_t(x->se + int(Rand() % uint64_t(2 * range + 1)) - range)};
  if (Rand() % 5 == 0) {
    const uint64_t k = 1 + Rand() % 256;  // k / 256
    const U128 p = U128(x->sig) * k;
    const int lz = Clz128(uint64_t(p >> 64), uint64_t(p));
    *y = {uint64_t((p << lz) >> 64) + Rand() % 5 - 2, uint16_t(x->se + 63 - lz - 7)};
    y->sig |= kJ;
  }
  if (Rand() % 40 == 0) *y = *x;
  if (Rand() & 1) std::swap(*y, *x);
  if (Rand() & 1) y->se |= 0x8000;
  if (Rand() % 3 == 0) x->se |= 0x8000;
}

State Start(uint16_t cw, F80 y, F80 x) {
  State s;
  std::memset(static_cast<void*>(&s), 0, sizeof s);  // Init leaves the empty registers as they are
  Init(s);
  SetControlWord(s, cw);
  LoadF80(s, y);
  LoadF80(s, x);
  return s;
}

bool Same(const State& a, const State& b) {
  for (int i = 0; i < 8; i++)
    if (a.r[i].sig != b.r[i].sig || a.r[i].se != b.r[i].se) return false;
  return StatusWord(a) == StatusWord(b) && TagWord(a) == TagWord(b);
}

double Seconds() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9; }

}  // namespace

int Main(int argc, char** argv) {
  const long cases = argc > 1 ? std::atol(argv[1]) : 2000000;
  g_rng.seed(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  long bad = 0, taken = 0, able = 0;
  double worst = 0;
  for (long n = 0; n < cases; n++) {
    F80 y, x;
    Operands(&y, &x);
    const uint16_t cw = uint16_t(0x007F | (Rand() % 4) << 10 | (Rand() % 3 ? 0 : 0x300));
    const State start = Start(cw, y, x);
    State slow = start, fast = start;
    g_softfloat_only = true;
    Patan(slow);
    g_softfloat_only = false;
    g_fast_atan = 1;
    Patan(fast);
    if (!Same(slow, fast)) {
      if (bad++ < 10)
        std::printf("DIFFERENT cw %04X y %04X:%016llX x %04X:%016llX: %04X:%016llX, fast %04X:%016llX\n", cw, y.se,
                    (unsigned long long)y.sig, x.se, (unsigned long long)x.sig, Get(slow, 0).se,
                    (unsigned long long)Get(slow, 0).sig, Get(fast, 0).se, (unsigned long long)Get(fast, 0).sig);
      continue;
    }
    // The value itself: the proof's bound, 2^-76 of it.
    Norm nx = Normalize(x), ny = Normalize(y);
    const bool swap = ny.exp > nx.exp || (ny.exp == nx.exp && ny.sig > nx.sig), sx = SignOf(x);
    const Norm u = swap ? ny : nx, v = swap ? nx : ny;
    const int s = u.exp - v.exp;
    if (s > 20) continue;
    able++;
    Rounded r;
    taken += FastAtan(v.sig, u.sig, s, swap, sx, false, 0, &r);
    if (n % 8) continue;
    int exp;
    const U128 a = AtanFixed(v.sig, u.sig, s, swap, sx, &exp);
    SfBegin(softfloat_round_near_even, 80);
    Q head, tail;
    AtanParts(QDiv(QFromSig(v.sig, -s), QFromSig(u.sig, 0)), &head, &tail);
    Q q = QAdd(head, tail);
    const Q pi2 = QScale(QPi66(0), -1);
    if (swap) q = sx ? QAdd(pi2, q) : QSub(pi2, q);
    else if (sx) q = QSub(QPi66(0), q);
    const U128 b = FixFromQ(QScale(q, -exp));
    const double off = double(a > b ? a - b : b - a) / double(b);
    if (off > worst) worst = off;
  }
  std::printf("%ld cases, %ld different; the fast path took %.2f %% of those in its range; largest error 2^%.1f of the value\n", cases, bad,
              100.0 * double(taken) / double(std::max(1L, able)), worst > 0 ? std::log2(worst) : -999.0);
  if (bad || worst >= 0x1p-76 || double(taken) < 0.997 * double(able)) return 1;
  // What a call takes: x = 1, y a float below it.
  double ns[2];
  for (int fast = 0; fast < 2; fast++) {
    g_fast_atan = int8_t(fast);
    State some[64];
    for (State& s : some) s = Start(0x007F, {Significand() & ~((1ull << 40) - 1), uint16_t(0x3FFE - Rand() % 4)}, kOne);
    double best = 1e9;
    for (int round = 0; round < 20; round++) {
      const double t = Seconds();
      uint64_t keep = 0;
      for (int i = 0; i < 6400; i++) {
        State s = some[i % 64];
        Patan(s);
        keep += Get(s, 0).sig;
      }
      best = std::min(best, (Seconds() - t) / 6400 * 1e9);
      if (keep == 1) std::printf("\n");
    }
    ns[fast] = best;
  }
  std::printf("a call: %.0f ns in binary128, %.0f ns in fixed point\n", ns[0], ns[1]);
  return 0;
}

}  // namespace recomp::x87

int main(int argc, char** argv) { return recomp::x87::Main(argc, argv); }
