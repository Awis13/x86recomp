// kernel32: the private profile functions (GetPrivateProfileString,
// GetPrivateProfileInt, GetPrivateProfileSection, WritePrivateProfileString),
// which read and write initialization (.ini) files; the format is
// profile.h.
//
// A file name without a directory or drive ("mod.ini") is in the Windows directory,
// C:\WINDOWS, as on Windows; one with a directory, relative or not, is a
// path (".\mod.ini" is in the current directory). A null file name is
// win.ini. Reads take the per-user overlay copy of a file if there is
// one, else the installed file (HostPath); writes go to the overlay, or for
// paths outside the install to the per-user tree, so the install is never
// written and a later read sees what was written. A file the game reads in
// place of another (GameConfig::read_redirect) is the one written too, so
// a read after a write sees it there as well. A write fails if the file's
// directory does not exist (ERROR_PATH_NOT_FOUND), except for the Windows
// directory, which always does. There is no cache: every call reads the
// file, so edits made outside the game are seen at once.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "runtime/hle/hle.h"
#include "runtime/hle/kernel32_state.h"
#include "runtime/hle/profile.h"
#include "runtime/hle/win32.h"

namespace recomp::hle {
namespace {

using namespace win32;

constexpr const char* kWindowsDir = "C:\\WINDOWS";

// Every profile call takes it: a write's read-modify-write is not
// interleaved with another's.
std::mutex g_profile_mu;

std::string ProfilePath(const std::optional<std::string>& name) {
  const std::string n = name ? *name : "win.ini";
  if (n.find_first_of("\\/:") == std::string::npos)
    return std::string(kWindowsDir) + "\\" + n;
  return n;
}

bool ReadHost(const std::string& host, std::string* bytes) {
  int fd = open(host.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return false;
  }
  bytes->clear();
  char buf[65536];
  ssize_t n;
  while ((n = read(fd, buf, sizeof buf)) > 0) bytes->append(buf, size_t(n));
  close(fd);
  return n == 0;
}

// The file as the guest sees it; empty if it does not exist.
std::optional<profile::File> Load(const std::string& guest_path) {
  std::string bytes;
  if (!ReadHost(HostPath(guest_path), &bytes)) return std::nullopt;
  return profile::Parse(bytes);
}

// A string argument: ANSI ones as UTF-16, the profile code's form.
std::optional<std::u16string> Str(gaddr p, bool wide) {
  if (!p) return std::nullopt;
  return wide ? GWStr(p) : Widen(GStr(p));
}
std::optional<std::string> PathArg(gaddr p, bool wide) {
  if (!p) return std::nullopt;
  return wide ? NarrowPath(GWStr(p)) : GStr(p);
}
const std::u16string* Ptr(const std::optional<std::u16string>& s) { return s ? &*s : nullptr; }

void Put(gaddr buf, const profile::Out& o, bool wide) {
  for (size_t i = 0; i < o.chars.size(); i++) {
    if (wide) {
      Wr16(buf + 2 * gaddr(i), o.chars[i]);
    } else {
      bool ok;
      Wr8(buf + gaddr(i), UnicodeToCp1252(o.chars[i], &ok));
    }
  }
}

// GetPrivateProfileString(app, key, default, buffer, size, file).
uint32_t GetString(Ctx& c, bool wide) {
  const gaddr buf = Arg(c, 3);
  const uint32_t size = uint32_t(Arg(c, 4));
  if (!buf || !size) return 0;
  const auto app = Str(Arg(c, 0), wide), key = Str(Arg(c, 1), wide), def = Str(Arg(c, 2), wide);
  std::lock_guard<std::mutex> l(g_profile_mu);
  const auto file = Load(ProfilePath(PathArg(Arg(c, 5), wide)));
  bool found;
  const profile::Out o = profile::GetString(file ? &*file : nullptr, Ptr(app), Ptr(key),
                                            Ptr(def), size, &found);
  Put(buf, o, wide);
  if (!found) SetLastError(kErrorFileNotFound);
  return o.ret;
}

// GetPrivateProfileInt(app, key, default, file).
uint32_t GetInt(Ctx& c, bool wide) {
  const auto app = Str(Arg(c, 0), wide), key = Str(Arg(c, 1), wide);
  std::lock_guard<std::mutex> l(g_profile_mu);
  const auto file = Load(ProfilePath(PathArg(Arg(c, 3), wide)));
  return profile::GetInt(file ? &*file : nullptr, Ptr(app), Ptr(key), int32_t(Arg(c, 2)));
}

// GetPrivateProfileSection(app, buffer, size, file).
uint32_t GetSection(Ctx& c, bool wide) {
  const gaddr buf = Arg(c, 1);
  const uint32_t size = uint32_t(Arg(c, 2));
  const auto app = Str(Arg(c, 0), wide);
  if (!buf || !size || !app) return 0;
  std::lock_guard<std::mutex> l(g_profile_mu);
  const auto file = Load(ProfilePath(PathArg(Arg(c, 3), wide)));
  const profile::Out o = profile::GetSection(file ? &*file : nullptr, *app, size);
  Put(buf, o, wide);
  if (!file) SetLastError(kErrorFileNotFound);
  return o.ret;
}

bool IsDir(const std::string& host) {
  struct stat st;
  return stat(host.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// WritePrivateProfileString(app, key, string, file).
uint32_t WriteString(Ctx& c, bool wide) {
  const auto app = Str(Arg(c, 0), wide), key = Str(Arg(c, 1), wide), value = Str(Arg(c, 2), wide);
  if (!app) {
    // All null: flush the cache (there is none); documented to return 0.
    if (!key && !value) return 0;
    SetLastError(kErrorInvalidParameter);
    return 0;
  }
  const std::string path = ProfilePath(PathArg(Arg(c, 3), wide));
  // The file reads of `path` go to (read_redirect), which Load reads too.
  const std::string target = ReadGuestPath(path);
  const std::string guest_dir = target.substr(0, target.find_last_of('\\'));
  std::lock_guard<std::mutex> l(g_profile_mu);
  const std::string out = HostPath(target, PathAccess::kWrite);
  const std::string out_dir = out.substr(0, out.find_last_of('/'));
  if (Lower(guest_dir) == Lower(kWindowsDir)) {
    MakeDirs(out_dir);
  } else if (!IsDir(out_dir)) {
    bool seen = false;
    for (const std::string& d : HostDirs(guest_dir)) seen = seen || IsDir(d);
    if (!seen) {
      SetLastError(kErrorPathNotFound);
      return 0;
    }
    MakeDirs(out_dir);
  }
  profile::File f = Load(path).value_or(profile::File{});
  profile::Write(f, *app, Ptr(key), Ptr(value));
  const std::string bytes = profile::Serialise(f);
  // Replaced in one step: a reader never sees half a file, and the new
  // file is on disk before it replaces the old one (fsync), so a crash or
  // power loss leaves one or the other, never an empty file.
  const std::string tmp = out + ".tmp-" + std::to_string(getpid());
  int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    SetLastError(kErrorAccessDenied);
    return 0;
  }
  bool ok = write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()) && fsync(fd) == 0;
  ok = close(fd) == 0 && ok;
  if (!ok || rename(tmp.c_str(), out.c_str()) != 0) {
    unlink(tmp.c_str());
    SetLastError(kErrorAccessDenied);
    return 0;
  }
  return 1;
}

HLE("kernel32.dll", GetPrivateProfileStringA, 6) { return GetString(c, false); }
HLE("kernel32.dll", GetPrivateProfileStringW, 6) { return GetString(c, true); }
HLE("kernel32.dll", GetPrivateProfileIntA, 4) { return GetInt(c, false); }
HLE("kernel32.dll", GetPrivateProfileIntW, 4) { return GetInt(c, true); }
HLE("kernel32.dll", GetPrivateProfileSectionA, 4) { return GetSection(c, false); }
HLE("kernel32.dll", GetPrivateProfileSectionW, 4) { return GetSection(c, true); }
HLE("kernel32.dll", WritePrivateProfileStringA, 4) { return WriteString(c, false); }
HLE("kernel32.dll", WritePrivateProfileStringW, 4) { return WriteString(c, true); }

}  // namespace
}  // namespace recomp::hle
