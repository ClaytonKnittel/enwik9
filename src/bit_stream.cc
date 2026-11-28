
#include "src/bit_stream.h"

#include <cstdint>
#include <iostream>

std::ostream& BitStream::WriteToOstream(std::ostream& out) const {
  // First write the length
  for (size_t i = 0; i < 8; ++i) {
    auto byte = static_cast<uint8_t>(pos_ >> (8 * i));
    if (!out.put(byte)) return out;
  }

  // Then write the whole stream byte-by-byte
  return out.write(reinterpret_cast<const char*>(buffer_.data()),
                   (pos_ + 7) / 8);
}

BitStream& operator<<(BitStream& stream, std::string_view text) {
  for (char c : text) {
    stream.Put(static_cast<uint8_t>(c));
  }
  return stream;
}
