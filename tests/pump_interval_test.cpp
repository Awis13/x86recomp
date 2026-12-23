// <ID>_PEEK_PUMP_MIN_MS with a fake clock.
#include "runtime/hle/pump_interval.h"

#include <cstdio>
#include <initializer_list>
#undef NDEBUG
#include <cassert>

using namespace recomp::pump;

int main() {
  for (const char* off : {"", "0", "0.5", "17", "-8", "8x", "nan", "on"}) assert(ParseMinNs(off) == 0);
  assert(ParseMinNs(nullptr) == 0 && ParseMinNs("8") == 8000000 && ParseMinNs("1.5") == 1500000);

  Interval p(8000000);
  assert(p.Due(0));  // the first call always runs it
  p.Ran(100);
  assert(!p.Due(100) && !p.Due(8000099) && p.Due(8000100));

  // 300 calls 0.1 ms apart (30 ms): 4 runs. One call a 33 ms frame: every one.
  Interval burst(8000000);
  int runs = 0;
  for (uint64_t i = 0; i < 300; i++)
    if (const uint64_t t = 1000000000 + i * 100000; burst.Due(t)) burst.Ran(t), runs++;
  assert(runs == 4);
  Interval frames(8000000);
  runs = 0;
  for (uint64_t i = 0; i < 300; i++)
    if (const uint64_t t = i * 33333333; frames.Due(t)) frames.Ran(t + 100000), runs++;
  assert(runs == 300);
  std::puts("pump interval ok");
}
