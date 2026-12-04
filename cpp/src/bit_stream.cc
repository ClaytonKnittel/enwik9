
#include "src/bit_stream.h"

#include <cstdint>
#include <iostream>

#include "absl/log/absl_check.h"

#include "src/align.h"

std::ostream& BitStream::WriteToOstream(std::ostream& out) const {
  // First write the length
  for (size_t i = 0; i < 8; ++i) {
    auto byte = static_cast<uint8_t>(len_ >> (8 * i));
    if (!out.put(byte)) return out;
  }

  // Then write the whole stream byte-by-byte
  return out.write(reinterpret_cast<const char*>(buffer_.data()),
                   Align(8).CeilDiv(len_));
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

  std::vector<uint32_t> buffer(Align(32).CeilDiv(len) + kSlopU32Count, 0);
  ABSL_CHECK(
      in.read(reinterpret_cast<char*>(buffer.data()), Align(8).CeilDiv(len)));
  return BitStream(std::move(buffer), len);
}

BitStream BitOStream::Finalize() && {
  return BitStream(std::move(buffer_), std::exchange(pos_, 0));
}

BitStream::BitStream(std::vector<uint32_t> buffer, size_t len)
    : buffer_(std::move(buffer)), len_(len) {
  ABSL_DCHECK_EQ(buffer_.size(), Align(32).CeilDiv(len) + kSlopU32Count)
      << buffer_.size() << " vs. " << len;
}

BitOStream& operator<<(BitOStream& stream, std::string_view text) {
  for (char c : text) {
    stream.Put(static_cast<uint8_t>(c));
  }
  return stream;
}
