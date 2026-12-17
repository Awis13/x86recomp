# xlive.dll: system link (LAN play)

What runtime/hle/xlive.cpp answers so that GFWL titles can host and join
system-link sessions, on one network and beyond it. There are no LIVE
services: no matchmaking server, no XNet security, no voice.

## What a title does

Observed in a title that hosts and joins system-link sessions:

1. `XNetStartup`, `XNetSetSystemLinkPort(port)`, then a plain UDP socket
   bound to that port with `SO_BROADCAST`: the search socket.
2. A VDP socket: `XCreateSocket(AF_INET, SOCK_DGRAM, 254)`, bound to a
   fixed port (1000 in the titles seen). All game traffic goes over it.
3. Host: `XSessionCreate` with `XSESSION_CREATE_HOST` (flags 0x21 with
   peer networking), `XSessionJoinLocal`, `XSessionModify`, then
   `XNetQosListen` with `SET_DATA` (the session's details, 0xB8 bytes
   seen) and `ENABLE`. It answers search broadcasts itself, both to the
   broadcast address and to the sender, with a block that holds its
   `XSESSION_INFO` (session id, host XNADDR, key).
4. Client: broadcasts a search to 255.255.255.255 on the system-link
   port, reads the hosts' answers, then `XNetQosLookup` of each host's
   XNADDR (the list shows the data the host published), and on joining
   `XSessionCreate` without `HOST` (flags 0x20), `XNetXnAddrToInAddr` of
   the host's XNADDR and VDP traffic to the address it gave.
5. Once a match starts the title creates the voice engine
   (`XHV2CreateEngine`) and calls its IXHV2Engine methods every frame.

## What the HLE answers

All of this is off unless `<ID>_NET_LAN=1` (a port sets it from its
launcher). Without it the answers are an offline PC's, as before: the
XNADDR is 127.0.0.1, the profile is "Player" with xliveless's XUID,
`XNetQosLookup` fails, and this file opens no socket of its own.

- **XNADDR** (`XNetGetTitleXnAddr`, the host address in `XSessionCreate`):
  `ina` the LAN address, `inaOnline` the address beyond this network (see
  below), `wPortOnline` the VDP socket's real UDP port, `abEnet` six bytes
  of the online XUID (a locally administered MAC): the peer's id.
- **Stand-in addresses** (`XNetXnAddrToInAddr`): each peer (real address
  and port) gets 10.250.x.y, as XNet's secure addresses would. VDP
  `sendto` to a stand-in goes to the peer's real address and port; VDP
  `recvfrom` from a peer reports its stand-in and the VDP port the title
  bound. `getsockname` reports the bound port too. At most 64 peers get
  one; packets from others past that come from 0.0.0.0. With
  `<ID>_NET_PORT_OFFSET` the real port moves (two copies on one machine).
- **QoS** (`XNetQosListen`, `XNetQosLookup`): over UDP on the VDP port +
  20000. `XNQ?` asks for the published data, `XNQ!` + data answers. The
  responder listens from `XNetQosListen` with `ENABLE` or `XSessionCreate`
  to `XNetQosListen` with `DISABLE` or `XSessionDelete`, and answers only
  senders on this machine's networks (a VPN's 100.64.0.0/10 counts when
  this machine has an address there), `<ID>_NET_HOSTS` and peers already
  seen, ten answers a second each at most. An answer counts only from the
  address and port asked. The lookup asks every host at once and
  completes with `COMPLETE | TARGET_CONTACTED |
  DATA_RECEIVED`, 3 probes, the measured RTT and 100 Mbit/s each way.
  A title that gets no answer reads the XNQOS block as empty; a failed
  `XNetQosLookup` made one crash, so the HLE always fills it.
- **XUIDs**: the online XUID (`XUserGetSigninInfo` with
  `XUSER_GET_SIGNIN_INFO_ONLINE_XUID_ONLY`) is per machine (a hash of the
  player name, `<ID>_NET_ID`, the address and port), so peers never
  share one. The offline XUID stays xliveless's: save folders are named
  after it.
- **Name**: `<ID>_NET_NAME`, else the host name (15 characters at most).
- **Voice**: IXHV2Engine methods #0 to #19 with the xhv2.h argument
  counts: no headset, no talkers, no chat data (`E_PENDING`).

## Beyond one network

Over a VPN (Tailscale, ZeroTier, WireGuard) a LAN address means nothing
to a player elsewhere, and the broadcast does not reach them.

- `<ID>_NET_HOSTS` (addresses or names, separated by commas or spaces):
  each search broadcast is also sent to each of them. The host answers
  the sender itself, so its sessions are listed.
- `inaOnline` is the address that reaches the first of those hosts, else
  the address of a VPN interface (100.64.0.0/10 first), else the LAN
  address; `<ID>_NET_IP` and `<ID>_NET_IP2` set the two by hand.
- Before the first VDP packet to a peer whose XNADDR has two different
  addresses, both are probed on the peer's QoS port: `XNP?` asks, `XNP!`
  + the six-byte id answers. The first address whose answer carries the
  peer's id is used (the LAN one when both answer); with no answer, the
  LAN address, retried after a minute. A host learns its clients from
  the packets they send.

`<ID>_NET_NO_BROADCAST=1` sends the search to the `NET_HOSTS` only: two
copies on one machine with made-up LAN addresses (`NET_IP`) and a
`NET_PORT_OFFSET` then test the path beyond one network.

Every machine in a session needs this HLE: the QoS and probe protocol is
its own.
