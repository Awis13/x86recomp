// Initialization files as the Win32 profile functions see them
// (runtime/hle/profile.h): parsing, lookups, enumerations, the buffer
// conventions (truncation, double-NUL lists), GetPrivateProfileInt's
// number parsing, edits and the file encodings. Portable.
#include <cstdio>
#include <string>
#include <vector>

#include "runtime/hle/profile.h"

using namespace recomp::hle::profile;

namespace {

int g_failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

std::u16string U(const char* s) {
  std::u16string w;
  for (; *s; s++) w.push_back(char16_t(uint8_t(*s)));
  return w;
}
// A list's characters with NULs written as '|', for comparisons.
std::string Show(const Out& o) {
  std::string s;
  for (char16_t ch : o.chars) s.push_back(ch ? char(ch) : '|');
  return s;
}

Out Get(const File& f, const char* app, const char* key, const char* def, uint32_t size,
        bool* found = nullptr) {
  const std::u16string a = app ? U(app) : u"", k = key ? U(key) : u"", d = def ? U(def) : u"";
  bool fnd;
  Out o = GetString(&f, app ? &a : nullptr, key ? &k : nullptr, def ? &d : nullptr, size, &fnd);
  if (found) *found = fnd;
  return o;
}
std::string Value(const File& f, const char* app, const char* key, const char* def = "<def>") {
  return Show(Get(f, app, key, def, 256));
}
uint32_t Int(const File& f, const char* app, const char* key, int32_t def) {
  const std::u16string a = U(app), k = U(key);
  return GetInt(&f, &a, &k, def);
}

const char kSample[] =
    "; leading comment\r\n"
    "[Keys]\r\n"
    "Toggle = 0x75\r\n"
    "  Speed=  12  \n"
    "Name=\"quoted value\"\r"
    "Single='x'\r\n"
    "Half=\"open\r\n"
    "Empty=\r\n"
    "Bare\r\n"
    "=nokey\r\n"
    "; Toggle=1\r\n"
    "toggle=duplicate\r\n"
    "Inline=1 ; not a comment\r\n"
    "\r\n"
    "[ Spaced ]\r\n"
    "a=1\r\n"
    "[keys]\r\n"
    "Late=second section of the same name\r\n"
    "[Other]\r\n"
    "b=2";

void TestLookups() {
  const File f = Parse(kSample);
  Check(Value(f, "Keys", "Toggle") == "0x75|", "key=value with spaces around '='");
  Check(Value(f, "KEYS", "toggle") == "0x75|", "lookups are not case-insensitive");
  Check(Value(f, "  Keys ", " Toggle\t") == "0x75|", "lookup names are not trimmed");
  Check(Value(f, "Keys", "Speed") == "12|", "a value is not trimmed (or LF lines broke)");
  Check(Value(f, "Keys", "Name") == "quoted value|", "double quotes were not removed");
  Check(Value(f, "Keys", "Single") == "x|", "single quotes were not removed (or CR lines broke)");
  Check(Value(f, "Keys", "Half") == "\"open|", "an unmatched quote was removed");
  bool found = true;
  Check(Value(f, "Keys", "Empty") == "|", "an empty value is not the empty string");
  Get(f, "Keys", "Empty", "d", 16, &found);
  Check(found, "an empty value was reported as missing");
  Get(f, "Keys", "Bare", "dflt", 16, &found);
  Check(Show(Get(f, "Keys", "Bare", "dflt", 16)) == "dflt|" && !found,
        "a key without '=' did not give the default");
  Check(Value(f, "Keys", "Inline") == "1 ; not a comment|", "a ';' after a value cut it");
  Check(Value(f, "Keys", "Late") == "<def>|",
        "a key of a later section of the same name was found");
  Check(Value(f, "Spaced", "a") == "<def>|" && Value(f, " Spaced ", "a") == "<def>|",
        "a section name with inner spaces matched a trimmed name");
  Check(Value(f, "Other", "b") == "2|", "a last line without a line end was lost");
  Get(f, "Nope", "x", "d", 16, &found);
  Check(!found, "a missing section was reported found");
  Check(Value(f, "Keys", "Missing", "fallback  ") == "fallback|",
        "trailing blanks of the default were kept");
  Check(Value(f, "Keys", "Missing", " ") == " |", "a default of one blank lost its blank");
  const Out nodef = Get(f, "Keys", "Missing", nullptr, 16);
  Check(Show(nodef) == "|" && nodef.ret == 0, "a null default is not the empty string");
  bool f2;
  const std::u16string a = u"Keys", k = u"Toggle", d = u"def";
  const Out missing = GetString(nullptr, &a, &k, &d, 16, &f2);
  Check(Show(missing) == "def|" && missing.ret == 3 && !f2,
        "a missing file did not give the default");
}

void TestBuffers() {
  Check(Single(u"hello", 0).chars.empty() && Single(u"hello", 0).ret == 0,
        "size 0 wrote something");
  Check(Show(Single(u"hello", 1)) == "|" && Single(u"hello", 1).ret == 0, "size 1");
  Check(Show(Single(u"hello", 3)) == "he|" && Single(u"hello", 3).ret == 2,
        "a truncated string is not size-1 characters and a NUL");
  Check(Show(Single(u"hello", 6)) == "hello|" && Single(u"hello", 6).ret == 5, "an exact fit");

  const std::vector<std::u16string> two = {u"ab", u"cd"};
  Check(Show(List(two, 8)) == "ab|cd||" && List(two, 8).ret == 6, "a list that fits");
  Check(Show(List(two, 7)) == "ab|cd||" && List(two, 7).ret == 5,
        "a list filling the buffer is not reported as truncated (size-2)");
  Check(Show(List(two, 6)) == "ab|c||" && List(two, 6).ret == 4,
        "the last string is not truncated and followed by two NULs");
  Check(Show(List(two, 3)) == "a||" && List(two, 3).ret == 1, "a list in 3 characters");
  Check(Show(List(two, 2)) == "||" && List(two, 2).ret == 0, "a list in 2 characters");
  Check(Show(List({}, 4)) == "|" && List({}, 4).ret == 0, "an empty list");
  for (uint32_t size = 0; size < 12; size++)
    Check(List(two, size).chars.size() <= size, "a list wrote past the buffer");
}

void TestEnumerations() {
  const File f = Parse(kSample);
  const Out sections = Get(f, nullptr, nullptr, "d", 256);
  Check(Show(sections) == "Keys| Spaced |keys|Other||", "section names");
  Check(sections.ret == 25,
        "the section list's return value is not its length without the final NUL");
  const Out keys = Get(f, "keys", nullptr, "d", 256);
  Check(Show(keys) == "Toggle|Speed|Name|Single|Half|Empty|Bare|toggle|Inline||",
        "key names (comments and nameless keys left out)");
  Check(Show(Get(f, "Nope", nullptr, "dflt", 256)) == "dflt|",
        "keys of a missing section did not give the default");
  const Out small = Get(f, nullptr, nullptr, "d", 9);
  Check(Show(small) == "Keys| S||" && small.ret == 7, "a truncated section list");
  const std::u16string k = u"Keys";
  const Out sec = GetSection(&f, k, 256);
  Check(Show(sec) ==
            "Toggle=0x75|Speed=12|Name=\"quoted value\"|Single='x'|Half=\"open|Empty=|Bare|"
            "toggle=duplicate|Inline=1 ; not a comment||",
        "GetPrivateProfileSection (comments left out, values as written)");
  Check(Show(GetSection(nullptr, k, 16)) == "|" && GetSection(nullptr, k, 16).ret == 0,
        "the section of a missing file");
  Check(GetSection(&f, k, 10).ret == 8, "a truncated section is not size-2");
}

void TestInts() {
  const File f = Parse(
      "[n]\r\na=42\r\nb= -7\r\nc=0x1F\r\nd=0b101\r\ne=0o17\r\nf=12abc\r\ng=abc\r\nh=\r\n"
      "i=4294967297\r\nj=+5\r\nk=0X10\r\nl=09\r\nm=\"8\"\r\nn=0xZ\r\n");
  Check(Int(f, "n", "a", 99) == 42, "decimal");
  Check(Int(f, "n", "b", 99) == uint32_t(-7), "a negative value is not returned as is");
  Check(Int(f, "n", "c", 99) == 31, "0x prefix");
  Check(Int(f, "n", "d", 99) == 5, "0b prefix");
  Check(Int(f, "n", "e", 99) == 15, "0o prefix");
  Check(Int(f, "n", "f", 99) == 12, "trailing text");
  Check(Int(f, "n", "g", 99) == 0, "a value without digits is not 0");
  Check(Int(f, "n", "h", 99) == 99, "an empty value did not give the default");
  Check(Int(f, "n", "i", 99) == 1, "overflow does not wrap");
  Check(Int(f, "n", "j", 99) == 5, "plus sign");
  Check(Int(f, "n", "k", 99) == 0, "0X (upper case) is not a prefix");
  Check(Int(f, "n", "l", 99) == 9, "a leading 0 is not octal");
  Check(Int(f, "n", "m", 99) == 8, "quotes are not removed before parsing");
  Check(Int(f, "n", "n", 99) == 0, "0x without hex digits");
  Check(Int(f, "n", "missing", -3) == uint32_t(-3), "a missing key did not give the default");
  const std::u16string a = u"n", k = u"a";
  Check(GetInt(nullptr, &a, &k, 7) == 7, "a missing file did not give the default");
}

std::string Text(const File& f) { return Serialise(f); }

void TestWrites() {
  File f = Parse(
      "; settings\r\n[Keys]\r\nToggle=1\r\n; note\r\nSpeed=2\r\n\r\n[Other]\nx=1\n");
  const std::u16string keys = u"keys", toggle = u"TOGGLE", v = u"0x75";
  Write(f, keys, &toggle, &v);
  Check(Text(f) ==
            "; settings\r\n[Keys]\r\nToggle=0x75\r\n; note\r\nSpeed=2\r\n\r\n[Other]\r\nx=1\r\n",
        "setting a key did not keep its name, the comments and the other lines");
  const std::u16string newkey = u" Fast ", one = u"1";
  Write(f, keys, &newkey, &one);
  Check(Text(f) ==
            "; settings\r\n[Keys]\r\nToggle=0x75\r\n; note\r\nSpeed=2\r\nFast=1\r\n\r\n"
            "[Other]\r\nx=1\r\n",
        "a new key is not at the end of its section, before the blank line");
  const std::u16string sec = u"New", key = u"k", val = u"v w";
  Write(f, sec, &key, &val);
  const std::string tail = "x=1\r\n\r\n[New]\r\nk=v w\r\n";
  Check(Text(f).size() > tail.size() && Text(f).substr(Text(f).size() - tail.size()) == tail,
        "a new section is not appended after a blank line");
  Check(Value(f, "new", "K") == "v w|", "a written value does not read back");
  const std::u16string speed = u"speed";
  Write(f, keys, &speed, nullptr);
  Check(Value(f, "Keys", "Speed") == "<def>|" && Value(f, "Keys", "Fast") == "1|",
        "deleting a key");
  const std::u16string nokey = u"none";
  const std::string before = Text(f);
  Write(f, keys, &nokey, nullptr);
  Write(f, u"NoSection", &nokey, nullptr);
  Check(Text(f) == before, "deleting a missing key or a key of a missing section changed the file");
  File dup = Parse("[A]\r\nx=1\r\n[B]\r\ny=2\r\n[a]\r\nz=3\r\n");
  Write(dup, u"A", nullptr, nullptr);
  Check(Text(dup) == "[B]\r\ny=2\r\n",
        "deleting a section did not delete every section of the name");
  File empty;
  Write(empty, u"S", &key, &val);
  Check(Text(empty) == "[S]\r\nk=v w\r\n", "writing to a new file");
}

void TestEncodings() {
  // UTF-16LE with a byte order mark: read and written back as such.
  std::string utf16 = "\xFF\xFE";
  for (char ch : std::string("[S]\r\nk=\x01\r\n")) {
    utf16.push_back(ch);
    utf16.push_back(0);
  }
  utf16[utf16.size() - 6] = '\xAC';  // k=U+20AC
  utf16[utf16.size() - 5] = '\x20';
  File f = Parse(utf16);
  Check(f.encoding == Encoding::kUtf16, "a UTF-16 file was not recognised");
  const Out o = Get(f, "S", "k", "d", 16);
  Check(o.chars.size() == 2 && o.chars[0] == 0x20AC, "a UTF-16 value");
  const std::u16string s = u"S", k = u"k", v = u"\u0416";
  Write(f, s, &k, &v);
  const std::string out = Serialise(f);
  Check(out.size() == 2 + 2 * 10 && out.substr(0, 2) == "\xFF\xFE" && out[16] == '\x16' &&
            out[17] == '\x04',
        "a UTF-16 file was not written back as UTF-16");
  File u8 = Parse("\xEF\xBB\xBF[S]\r\nk=\xE2\x82\xAC\r\n");
  Check(u8.encoding == Encoding::kUtf8, "a UTF-8 file with a byte order mark was not recognised");
  const Out o8 = Get(u8, "S", "k", "d", 16);
  Check(o8.chars.size() == 2 && o8.chars[0] == 0x20AC, "a UTF-8 value");
  Check(Serialise(u8) == "\xEF\xBB\xBF[S]\r\nk=\xE2\x82\xAC\r\n", "a UTF-8 file round trip");
  File ansi = Parse("[S]\r\nk=\x80\r\n");
  const Out oa = Get(ansi, "S", "k", "d", 16);
  Check(ansi.encoding == Encoding::kAnsi && oa.chars[0] == 0x20AC,
        "an ANSI file is not Windows-1252");
  Check(Serialise(ansi) == "[S]\r\nk=\x80\r\n", "an ANSI file round trip");
}

}  // namespace

int main() {
  TestLookups();
  TestBuffers();
  TestEnumerations();
  TestInts();
  TestWrites();
  TestEncodings();
  if (!g_failures) std::puts("profile_test: ok");
  return g_failures ? 1 : 0;
}
