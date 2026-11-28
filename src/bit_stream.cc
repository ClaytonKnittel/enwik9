
#include "src/bit_stream.h"

#include <cstdint>

BitStream& operator<<(BitStream& stream, std::string_view text) {
  for (char c : text) {
    stream.Put(static_cast<uint8_t>(c));
  }
  return stream;
}