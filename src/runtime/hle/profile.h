#pragma once
// Initialization (.ini) files as the Win32 profile functions see them
// (GetPrivateProfileString, GetPrivateProfileInt, GetPrivateProfileSection,
// WritePrivateProfileString): parsing, lookups, the strings put in the
// caller's buffer, and edits that keep the rest of the file. Text only;
// finding and writing the file is kernel32_profile.cpp.
//
// The file format, as Windows reads it:
// - lines end with CR LF, LF or CR; each is trimmed of white space;
// - "[name]" starts a section (the name runs to the last ']'); a line
//   starting with ';' is a comment;
// - in a section, "key=value" (key and value trimmed; the first '='
//   splits) or a bare "key", which has no value;
// - section and key names compare case-insensitively; the first section
//   of a name and the first key of a name in it win.
// A value in matching single or double quotes is returned without them.

#include <cstdint>
#include <string>
#include <vector>

namespace recomp::hle::profile {

// How the file is stored. A file with a UTF-16LE byte order mark is a
// Unicode file, one with a UTF-8 one UTF-8; anything else is ANSI
// (Windows-1252). Writes keep a file's encoding; a new file is ANSI.
enum class Encoding { kAnsi, kUtf16, kUtf8 };

struct Line {
  enum class Kind { kBlank, kComment, kSection, kKey };
  Kind kind = Kind::kBlank;
  std::u16string raw;    // the line as in the file, without its end
  std::u16string name;   // section or key name
  std::u16string value;  // kKey with has_value
  bool has_value = false;
};

struct File {
  std::vector<Line> lines;
  Encoding encoding = Encoding::kAnsi;
};

File Parse(const std::string& bytes);
// The file's bytes: lines joined with CR LF, in its encoding (with the
// byte order mark it was read with).
std::string Serialise(const File& f);

// The characters (UTF-16 code units, NULs included) put in a buffer and
// the function's return value. An ANSI caller gets the same characters
// narrowed to Windows-1252, one byte each.
struct Out {
  std::u16string chars;
  uint32_t ret = 0;
};

// GetPrivateProfileString(app, key, def, buffer, size): app or key null
// enumerates section or key names; def null is "". `file` null: the file
// does not exist. *found tells whether the file had what was asked (the
// caller sets ERROR_FILE_NOT_FOUND otherwise).
Out GetString(const File* file, const std::u16string* app, const std::u16string* key,
              const std::u16string* def, uint32_t size, bool* found);
// GetPrivateProfileInt: the value parsed as RtlUnicodeStringToInteger
// does with base 0 (white space, a sign, a 0x/0o/0b prefix), or def if
// the key is missing or its value empty. With a null app or key it parses
// what GetPrivateProfileString returns for them: the first name listed.
uint32_t GetInt(const File* file, const std::u16string* app, const std::u16string* key,
                int32_t def);
// GetPrivateProfileSection: "key=value" (or "key") per key of the
// section, comments left out, as a double-NUL list.
Out GetSection(const File* file, const std::u16string& app, uint32_t size);

// WritePrivateProfileString edits: key null deletes every section named
// app; value null deletes the key; otherwise the key is set, added at the
// end of the section, or a new section is added at the end of the file.
void Write(File& f, const std::u16string& app, const std::u16string* key,
           const std::u16string* value);

// The buffer conventions, exposed for tests.
// One string: truncated to size-1 characters, NUL-terminated; returns its
// length.
Out Single(const std::u16string& s, uint32_t size);
// A double-NUL list: if it does not fit, the last string that does not is
// truncated and followed by two NULs, and the return value is size-2.
Out List(const std::vector<std::u16string>& items, uint32_t size);

}  // namespace recomp::hle::profile
