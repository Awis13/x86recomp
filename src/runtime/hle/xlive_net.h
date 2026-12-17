#pragma once
// The parts of system link (xlive.cpp, "System link") that need no socket,
// so tests can check them: the stand-in addresses of peers, the player's
// name, the list of direct hosts, which senders the responder answers and
// how often.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace recomp::xlive_net {

// Stand-in addresses 10.250.0.1 and up (host order) for (address, port)
// peers, network order. At most kMaxPeers: a game session has a few
// players, and anyone can send packets to the game's port.
constexpr uint32_t kStandInNet = 0x0AFA0000;
constexpr size_t kMaxPeers = 64;

struct Peer {
  uint32_t ina;
  uint16_t port;
};

class StandIns {
 public:
  // The stand-in (host order) of a peer, made on first sight; 0 when the
  // table is full and the peer is new.
  uint32_t For(uint32_t ina, uint16_t port) {
    for (size_t i = 0; i < peers_.size(); i++)
      if (peers_[i].ina == ina && peers_[i].port == port) return kStandInNet + uint32_t(i + 1);
    if (peers_.size() >= kMaxPeers) return 0;
    peers_.push_back({ina, port});
    return kStandInNet + uint32_t(peers_.size());
  }
  // The peer behind a stand-in (host order); false for any other address.
  bool Real(uint32_t stand_in, Peer* out) const {
    if ((stand_in & 0xFFFF0000u) != kStandInNet) return false;
    const uint32_t i = (stand_in & 0xFFFF) - 1;
    if (i >= peers_.size()) return false;
    *out = peers_[i];
    return true;
  }
  bool Known(uint32_t ina) const {
    for (const Peer& p : peers_)
      if (p.ina == ina) return true;
    return false;
  }
  size_t size() const { return peers_.size(); }

 private:
  std::vector<Peer> peers_;
};

// The name others see: the given one, else the host name up to its first
// dot with '-' and '_' as spaces; at most 15 characters, no trailing
// spaces, `fallback` when nothing is left.
inline std::string PlayerName(const char* given, const char* host_name, const char* fallback) {
  std::string s;
  if (given && *given) {
    s = given;
  } else if (host_name) {
    s = host_name;
    if (auto dot = s.find('.'); dot != std::string::npos) s.resize(dot);
    for (char& ch : s)
      if (ch == '-' || ch == '_') ch = ' ';
  }
  if (s.size() > 15) s.resize(15);  // XUSER_NAME_SIZE - 1
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s.empty() ? std::string(fallback) : s;
}

// The names in a NET_HOSTS value: separated by commas, semicolons or white
// space, empty ones left out.
inline std::vector<std::string> HostNames(const char* text) {
  std::vector<std::string> out;
  if (!text) return out;
  std::string cur;
  for (const char* p = text;; p++) {
    const char ch = *p;
    if (ch == 0 || ch == ',' || ch == ';' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
      if (ch == 0) break;
    } else {
      cur += ch;
    }
  }
  return out;
}

// A network this machine is on: address and mask, host order.
struct Net {
  uint32_t addr, mask;
};

// Whether the responder answers a sender (host order): one on a network
// this machine is on, a direct host, or a peer already in the session. A
// VPN interface often has a one-address mask, so a sender in 100.64.0.0/10
// counts as on the network when this machine has an address there too.
inline bool Answerable(uint32_t from, const std::vector<Net>& nets, const std::vector<uint32_t>& hosts,
                       const StandIns& peers) {
  constexpr uint32_t kCgnat = 0x64400000u, kCgnatMask = 0xFFC00000u;
  for (const Net& n : nets) {
    if (n.mask && (from & n.mask) == (n.addr & n.mask)) return true;
    if ((n.addr & kCgnatMask) == kCgnat && (from & kCgnatMask) == kCgnat) return true;
  }
  for (uint32_t h : hosts)
    if (h == from) return true;
  return peers.Known(from);
}

// At most kPerSecond answers to one sender in a second; the table forgets
// everyone once it holds kSenders.
class RateLimit {
 public:
  static constexpr int kPerSecond = 10;
  static constexpr size_t kSenders = 256;
  bool Allow(uint32_t from, int64_t now_ms) {
    if (seen_.size() >= kSenders && !seen_.count(from)) seen_.clear();
    Slot& s = seen_[from];
    if (now_ms - s.start >= 1000 || now_ms < s.start) s = {now_ms, 0};
    return ++s.count <= kPerSecond;
  }

 private:
  struct Slot {
    int64_t start = 0;
    int count = 0;
  };
  std::map<uint32_t, Slot> seen_;
};

}  // namespace recomp::xlive_net
