// xlive_net_test: system link's parts without sockets (hle/xlive_net.h):
// stand-in addresses and their cap, the player's name, the direct hosts'
// list, who the responder answers, and the rate limit.

#include <cstdio>
#include <string>
#include <vector>

#include "runtime/hle/xlive_net.h"

namespace {

using namespace recomp::xlive_net;

int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    failures++;
  }
}

void StandInTable() {
  StandIns t;
  const uint32_t a = t.For(0x0A000002, 1000), b = t.For(0x0A000003, 1000), a2 = t.For(0x0A000002, 1000);
  Check(a == kStandInNet + 1 && b == kStandInNet + 2 && a2 == a, "a stand-in per (address, port), the same on reuse");
  Check(t.For(0x0A000002, 1001) == kStandInNet + 3, "another port is another peer");
  Peer p{};
  Check(t.Real(b, &p) && p.ina == 0x0A000003 && p.port == 1000, "the peer behind a stand-in");
  Check(!t.Real(kStandInNet + 4, &p) && !t.Real(kStandInNet, &p) && !t.Real(0x0A000002, &p),
        "no peer behind an unused stand-in, the net's own address, or a real address");
  for (uint32_t i = 0; t.size() < kMaxPeers; i++) t.For(0xC0A80000 + i, 7);
  Check(t.size() == kMaxPeers, "the table fills to its cap");
  Check(t.For(0x01020304, 9) == 0 && t.size() == kMaxPeers, "a new peer past the cap gets none");
  Check(t.For(0x0A000003, 1000) == b, "known peers keep theirs when the table is full");
  Check(t.Real(kStandInNet + uint32_t(kMaxPeers), &p), "the last stand-in still maps back");
}

void Names() {
  Check(PlayerName("Niko", "mac.local", "Player") == "Niko", "the given name first");
  Check(PlayerName("", "studio-mac_2.local", "Player") == "studio mac 2", "the host name to its dot, - and _ as spaces");
  Check(PlayerName(nullptr, "a-very-long-host-name-here", "Player") == "a very long hos", "15 characters at most");
  Check(PlayerName("abcdefghijklmn  xyz", nullptr, "Player") == "abcdefghijklmn", "no trailing spaces after the cut");
  Check(PlayerName("   ", "", "Player") == "Player" && PlayerName(nullptr, nullptr, "Player") == "Player",
        "the fallback when nothing is left");
}

void Hosts() {
  const std::vector<std::string> h = HostNames(" a.example, 10.0.0.2;;b\tc\n");
  Check(h == std::vector<std::string>{"a.example", "10.0.0.2", "b", "c"}, "names split on , ; and white space");
  Check(HostNames("").empty() && HostNames(nullptr).empty() && HostNames(" ,; ").empty(), "no names in empty text");
}

void Answering() {
  const std::vector<Net> lan = {{0xC0A80105, 0xFFFFFF00}};  // 192.168.1.5/24
  const std::vector<Net> vpn = {{0xC0A80105, 0xFFFFFF00}, {0x64650203, 0xFFFFFFFF}};  // + 100.101.2.3/32
  StandIns peers;
  Check(Answerable(0xC0A80109, lan, {}, peers), "a sender on the LAN");
  Check(!Answerable(0xC0A80209, lan, {}, peers), "not one on another network");
  Check(!Answerable(0x08080808, lan, {}, peers), "not one on the internet");
  Check(Answerable(0x08080808, lan, {0x08080808}, peers), "a direct host");
  peers.For(0x08080404, 1000);
  Check(Answerable(0x08080404, lan, {}, peers), "a peer already in the session");
  Check(Answerable(0x64400001, vpn, {}, peers) && Answerable(0x647FFFFE, vpn, {}, peers),
        "a VPN sender when this machine is on the VPN too");
  Check(!Answerable(0x64400001, lan, {}, peers), "not a VPN sender when this machine is not on it");
  Check(!Answerable(0x64800001, vpn, {}, peers), "not an address just past the VPN's range");
}

void Limit() {
  RateLimit r;
  int allowed = 0;
  for (int i = 0; i < 50; i++) allowed += r.Allow(0x0A000001, 1000 + i);
  Check(allowed == RateLimit::kPerSecond, "ten answers a second to one sender");
  Check(r.Allow(0x0A000002, 1100), "another sender has its own count");
  Check(r.Allow(0x0A000001, 2000), "the next second, again");
  Check(r.Allow(0x0A000001, 500), "a clock that went back starts over");
  for (uint32_t i = 0; i < 2 * RateLimit::kSenders; i++) r.Allow(0x0B000000 + i, 3000);
  Check(r.Allow(0x0C000000, 3000), "a full table forgets, it does not refuse newcomers");
}

}  // namespace

int main() {
  StandInTable();
  Names();
  Hosts();
  Answering();
  Limit();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
