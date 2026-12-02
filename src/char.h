#pragma once

#include <compare>
#include <ostream>

#include "absl/log/absl_check.h"

#include "src/bit_stream.h"

class Char {
  static constexpr uint32_t kMaxAscii = 0x7F;

  static constexpr bool IsLength2(uint8_t prefix) {
    ABSL_DCHECK_GT(prefix, kMaxAscii);
    return (prefix & 0xE0) == 0xC0;
  }
  static constexpr bool IsLength3(uint8_t prefix) {
    return (prefix & 0xF0) == 0xE0;
  }
  static constexpr bool IsLength4(uint8_t prefix) {
    return (prefix & 0xF8) == 0xF0;
  }

  static constexpr uint32_t PrefixLength(uint8_t prefix) {
    return (prefix <= kMaxAscii) ? 1
           : IsLength2(prefix)   ? 2
           : IsLength3(prefix)   ? 3
                                 : 4;
  }

 public:
  static Char null() {
    return Char(0);
  }

  static constexpr Char ascii(char c) {
    ABSL_DCHECK_LE(c, kMaxAscii);
    return Char(c);
  }

  [[nodiscard]] static Char Parse(BitStream::const_iterator& it) {
    uint32_t encoding = it.Read8();
    uint32_t len = PrefixLength(encoding);
    for (uint32_t i = 1; i < len; ++i) {
      encoding |= static_cast<uint32_t>(it.Read8()) << (8 * i);
    }
    return Char(encoding);
  }

  static Char ParseCharacter(absl::string_view char_str) {
    auto result = ParseString(char_str);
    ABSL_DCHECK_EQ(result.size(), 1);
    return result[0];
  }

  static std::vector<Char> ParseString(absl::string_view input);

  size_t size() const {
    return PrefixLength(encoding_);
  }

  friend bool operator==(const Char&, const Char&) = default;
  friend bool operator!=(const Char&, const Char&) = default;
  friend std::strong_ordering operator<=>(const Char&, const Char&) = default;

  template <typename H>
  friend H AbslHashValue(H h, const Char& c) {
    return H::combine(std::move(h), c.encoding_);
  }

 private:
  friend std::ostream& operator<<(std::ostream& out, const Char& c) {
    const char* begin = reinterpret_cast<const char*>(&c.encoding_);
    return out << std::string_view(begin, begin + c.size());
  }

  friend BitOStream& operator<<(BitOStream& out, const Char& c) {
    uint32_t len = c.size();
    for (uint32_t i = 0; i < len; ++i) {
      out.Put(static_cast<uint8_t>(c.encoding_ >> (8 * i)));
    }
    return out;
  }

  explicit constexpr Char(uint32_t encoding) : encoding_(encoding) {}

  uint32_t encoding_;
};
