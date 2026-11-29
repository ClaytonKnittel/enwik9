
#include "src/bit_stream.h"

#include <cstdint>
#include <iostream>

#include "absl/log/absl_check.h"

#include "src/align.h"

std::ostream& BitStream::WriteToOstream(std::ostream& out) const {
  // First write the length
  for (size_t i = 0; i < 8; ++i) {
    auto byte = static_cast<uint8_t>(pos_ >> (8 * i));
    if (!out.put(byte)) return out;
  }

  // Then write the whole stream byte-by-byte
  return out.write(reinterpret_cast<const char*>(buffer_.data()),
                   Align(8).CeilDiv(pos_));
}

BitStream BitStream::BuildFromIstream(std::istream& in) {
  // First, read the length
  uint64_t len = 0;
  for (size_t i = 0; i < 8; ++i) {
    char c;
    ABSL_CHECK(in.get(c));
    auto byte = static_cast<uint8_t>(c);
    len |= static_cast<uint64_t>(byte) << (8 * i);
  }

  std::vector<uint64_t> buffer(Align(64).CeilDiv(len) + 1, 0);
  ABSL_CHECK(
      in.read(reinterpret_cast<char*>(buffer.data()), Align(8).CeilDiv(len)));
  return BitStream(std::move(buffer), len);
}

BitStream::BitStream(std::vector<uint64_t> buffer, size_t pos)
    : buffer_(std::move(buffer)), pos_(pos) {
  ABSL_DCHECK_EQ(buffer.size(), (pos / 64) + kSlopU64Count);
}

BitStream& operator<<(BitStream& stream, std::string_view text) {
  for (char c : text) {
    stream.Put(static_cast<uint8_t>(c));
  }
  return stream;
}
