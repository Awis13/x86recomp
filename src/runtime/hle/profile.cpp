// Initialization files: parsing, lookups and edits (see profile.h).
#include "runtime/hle/profile.h"

#include <algorithm>

#include "runtime/hle/win32.h"

namespace recomp::hle::profile {

namespace {

// White space around lines, names and values (0x1A: the MS-DOS end of file
// mark some editors leave).
bool Space(char16_t ch) {
  return ch == u' ' || ch == u'\t' || ch == u'\n' || ch == u'\v' || ch == u'\f' ||
         ch == u'\r' || ch == 0x1A;
}

std::u16string Trim(const std::u16string& s) {
  size_t b = 0, e = s.size();
  while (b < e && Space(s[b])) b++;
  while (e > b && Space(s[e - 1])) e--;
  return s.substr(b, e - b);
}

bool SameName(const std::u16string& a, const std::u16string& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++)
    if (win32::MapCase(a[i], win32::kLcmapUppercase) !=
        win32::MapCase(b[i], win32::kLcmapUppercase))
      return false;
  return true;
}

Line Classify(std::u16string raw) {
  Line l;
  l.raw = std::move(raw);
  const std::u16string t = Trim(l.raw);
  if (t.empty()) return l;
  if (t[0] == u';') {
    l.kind = Line::Kind::kComment;
    return l;
  }
  if (t[0] == u'[') {
    const size_t close = t.rfind(u']');
    if (close != std::u16string::npos) {
      l.kind = Line::Kind::kSection;
      l.name = t.substr(1, close - 1);
      return l;
    }
  }
  l.kind = Line::Kind::kKey;
  const size_t eq = t.find(u'=');
  if (eq == std::u16string::npos) {
    l.name = t;
  } else {
    l.name = Trim(t.substr(0, eq));
    l.value = Trim(t.substr(eq + 1));
    l.has_value = true;
  }
  return l;
}

// Index of the first section header named `app`, or lines.size().
size_t FindSection(const File& f, const std::u16string& app) {
  for (size_t i = 0; i < f.lines.size(); i++)
    if (f.lines[i].kind == Line::Kind::kSection && SameName(f.lines[i].name, app)) return i;
  return f.lines.size();
}

// One past the last line of the section whose header is at `header`.
size_t SectionEnd(const File& f, size_t header) {
  size_t i = header + 1;
  while (i < f.lines.size() && f.lines[i].kind != Line::Kind::kSection) i++;
  return i;
}

// The first key line named `key` in the section at `header`, or the
// section's end.
size_t FindKey(const File& f, size_t header, const std::u16string& key) {
  const size_t end = SectionEnd(f, header);
  for (size_t i = header + 1; i < end; i++)
    if (f.lines[i].kind == Line::Kind::kKey && SameName(f.lines[i].name, key)) return i;
  return end;
}

std::u16string Unquote(const std::u16string& v) {
  if (v.size() >= 2 && (v[0] == u'"' || v[0] == u'\'') && v.back() == v[0])
    return v.substr(1, v.size() - 2);
  return v;
}

// A default string loses its trailing blanks (never its first character).
std::u16string DefaultOf(const std::u16string* def) {
  if (!def) return {};
  std::u16string d = *def;
  while (d.size() > 1 && d.back() == u' ') d.pop_back();
  return d;
}

}  // namespace

File Parse(const std::string& bytes) {
  File f;
  std::u16string text;
  const auto* b = reinterpret_cast<const uint8_t*>(bytes.data());
  if (bytes.size() >= 2 && b[0] == 0xFF && b[1] == 0xFE) {
    f.encoding = Encoding::kUtf16;
    for (size_t i = 2; i + 1 < bytes.size(); i += 2)
      text.push_back(char16_t(b[i] | (b[i + 1] << 8)));
  } else if (bytes.size() >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF) {
    f.encoding = Encoding::kUtf8;
    bool bad;
    text = win32::Utf8ToUtf16(b + 3, bytes.size() - 3, &bad);
  } else {
    text = win32::Widen(bytes);
  }
  std::u16string cur;
  for (size_t i = 0; i < text.size(); i++) {
    const char16_t ch = text[i];
    if (ch == u'\r' || ch == u'\n') {
      if (ch == u'\r' && i + 1 < text.size() && text[i + 1] == u'\n') i++;
      f.lines.push_back(Classify(std::move(cur)));
      cur.clear();
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty()) f.lines.push_back(Classify(std::move(cur)));
  return f;
}

std::string Serialise(const File& f) {
  std::u16string text;
  for (const Line& l : f.lines) text += l.raw + u"\r\n";
  switch (f.encoding) {
    case Encoding::kUtf16: {
      std::string out = "\xFF\xFE";
      for (char16_t ch : text) {
        out.push_back(char(ch & 0xFF));
        out.push_back(char(ch >> 8));
      }
      return out;
    }
    case Encoding::kUtf8: {
      bool bad;
      return "\xEF\xBB\xBF" + win32::Utf16ToUtf8(text.data(), text.size(), &bad);
    }
    case Encoding::kAnsi: break;
  }
  return win32::Narrow(text);
}

Out Single(const std::u16string& s, uint32_t size) {
  Out o;
  if (!size) return o;
  const size_t n = std::min<size_t>(s.size(), size - 1);
  o.chars = s.substr(0, n);
  o.chars.push_back(0);
  o.ret = uint32_t(n);
  return o;
}

Out List(const std::vector<std::u16string>& items, uint32_t size) {
  Out o;
  if (!size) return o;
  if (size == 1) {
    o.chars.push_back(0);
    return o;
  }
  size_t room = size - 1;  // characters left before the final NUL
  for (const std::u16string& s : items) {
    const size_t need = s.size() + 1;
    if (need >= room) {
      o.chars += s.substr(0, room - 1);
      o.chars.push_back(0);
      o.chars.push_back(0);
      o.ret = size - 2;
      return o;
    }
    o.chars += s;
    o.chars.push_back(0);
    room -= need;
  }
  o.ret = uint32_t(o.chars.size());
  o.chars.push_back(0);
  return o;
}

Out GetString(const File* file, const std::u16string* app, const std::u16string* key,
              const std::u16string* def, uint32_t size, bool* found) {
  *found = false;
  const std::u16string d = DefaultOf(def);
  if (!file) return Single(d, size);
  if (!app) {
    std::vector<std::u16string> names;
    for (const Line& l : file->lines)
      if (l.kind == Line::Kind::kSection && !l.name.empty()) names.push_back(l.name);
    *found = true;
    return List(names, size);
  }
  const size_t sec = FindSection(*file, Trim(*app));
  if (sec == file->lines.size()) return Single(d, size);
  if (!key) {
    std::vector<std::u16string> names;
    for (size_t i = sec + 1; i < SectionEnd(*file, sec); i++)
      if (file->lines[i].kind == Line::Kind::kKey && !file->lines[i].name.empty())
        names.push_back(file->lines[i].name);
    if (names.empty()) return Single(d, size);
    *found = true;
    return List(names, size);
  }
  const size_t k = FindKey(*file, sec, Trim(*key));
  if (k == SectionEnd(*file, sec) || !file->lines[k].has_value) return Single(d, size);
  *found = true;
  return Single(Unquote(file->lines[k].value), size);
}

uint32_t GetInt(const File* file, const std::u16string* app, const std::u16string* key,
                int32_t def) {
  // Windows reads the value into a 30-character buffer first.
  const std::u16string empty;
  bool found;
  const Out o = GetString(file, app, key, &empty, 30, &found);
  if (o.ret == 0) return uint32_t(def);
  const std::u16string s = o.chars.substr(0, o.chars.find(char16_t(0)));
  size_t i = 0;
  while (i < s.size() && s[i] <= u' ') i++;
  bool minus = false;
  if (i < s.size() && (s[i] == u'+' || s[i] == u'-')) minus = s[i++] == u'-';
  uint32_t base = 10;
  if (i + 1 < s.size() && s[i] == u'0') {
    if (s[i + 1] == u'b') base = 2, i += 2;
    else if (s[i + 1] == u'o') base = 8, i += 2;
    else if (s[i + 1] == u'x') base = 16, i += 2;
  }
  uint32_t total = 0;
  for (; i < s.size(); i++) {
    const char16_t ch = s[i];
    uint32_t digit;
    if (ch >= u'0' && ch <= u'9') digit = ch - u'0';
    else if (ch >= u'A' && ch <= u'Z') digit = ch - u'A' + 10;
    else if (ch >= u'a' && ch <= u'z') digit = ch - u'a' + 10;
    else break;
    if (digit >= base) break;
    total = total * base + digit;
  }
  return minus ? 0u - total : total;
}

Out GetSection(const File* file, const std::u16string& app, uint32_t size) {
  std::vector<std::u16string> items;
  if (file) {
    const size_t sec = FindSection(*file, Trim(app));
    if (sec != file->lines.size())
      for (size_t i = sec + 1; i < SectionEnd(*file, sec); i++) {
        const Line& l = file->lines[i];
        if (l.kind != Line::Kind::kKey || l.name.empty()) continue;
        items.push_back(l.has_value ? l.name + u"=" + l.value : l.name);
      }
  }
  return List(items, size);
}

void Write(File& f, const std::u16string& app, const std::u16string* key,
           const std::u16string* value) {
  const std::u16string a = Trim(app);
  if (!key) {
    for (size_t sec; (sec = FindSection(f, a)) != f.lines.size();)
      f.lines.erase(f.lines.begin() + ptrdiff_t(sec),
                    f.lines.begin() + ptrdiff_t(SectionEnd(f, sec)));
    return;
  }
  const std::u16string k = Trim(*key);
  const size_t sec = FindSection(f, a);
  if (sec == f.lines.size()) {
    if (!value) return;
    if (!f.lines.empty() && f.lines.back().kind != Line::Kind::kBlank)
      f.lines.push_back(Classify(u""));
    f.lines.push_back(Classify(u"[" + a + u"]"));
    f.lines.push_back(Classify(k + u"=" + *value));
    return;
  }
  const size_t end = SectionEnd(f, sec);
  const size_t at = FindKey(f, sec, k);
  if (at != end) {
    if (!value) f.lines.erase(f.lines.begin() + ptrdiff_t(at));
    else f.lines[at] = Classify(f.lines[at].name + u"=" + *value);
    return;
  }
  if (!value) return;
  size_t last = sec;  // after the section's last line that is not blank
  for (size_t i = sec + 1; i < end; i++)
    if (f.lines[i].kind != Line::Kind::kBlank) last = i;
  f.lines.insert(f.lines.begin() + ptrdiff_t(last + 1), Classify(k + u"=" + *value));
}

}  // namespace recomp::hle::profile
