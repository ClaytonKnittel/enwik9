#pragma once

#include <compare>
#include <iostream>
#include <iterator>
#include <limits>
#include <string_view>
#include <vector>

#include "absl/log/absl_check.h"

class BitStreamBase {
 protected:
  static constexpr size_t kBitWidth = std::numeric_limits<uint32_t>::digits;
  static constexpr size_t kSlopU32Count = 2;
};

class BitStream : BitStreamBase {
  class BitIterator;

 public:
  using value_type = bool;
  using const_iterator = BitIterator;

  // From a sequence of 0s and 1s, e.g. "01101"
  static BitStream FromBits(std::string_view bits);

  BitIterator begin() const;
  BitIterator end() const;

  [[nodiscard]] std::ostream& WriteToOstream(std::ostream& out) const;

  [[nodiscard]] static BitStream BuildFromIstream(std::istream& in);

 private:
  friend class BitOStream;

  BitStream(std::vector<uint32_t> buffer, size_t len);

  std::vector<uint32_t> buffer_;
  size_t len_;
};

class BitStream::BitIterator {
 public:
  using value_type = bool;
  using iterator_concept = std::forward_iterator_tag;

  BitIterator(const uint32_t* buffer, size_t pos)
      : buffer_(buffer), cached_bits_(CachedBitsAtPos(buffer, pos)), pos_(pos) {
    ConsistencyCheck();
  }

  BitIterator& operator++() {
    cached_bits_ >>= 1;
    pos_++;
    if (pos_ % kBitWidth == 0) {
      uint32_t next_half = buffer_[pos_ / kBitWidth + 1];
      cached_bits_ |= static_cast<uint64_t>(next_half) << kBitWidth;
    }
    ConsistencyCheck();
    return *this;
  }
  BitIterator operator++(int) {
    auto copy = *this;
    ++*this;
    return copy;
  }

  bool operator*() const {
    ConsistencyCheck();
    ABSL_DCHECK_EQ(cached_bits_ & 0x1,
                   (buffer_[pos_ / 32] >> (pos_ % 32)) & 0x1);
    return (cached_bits_ & 0x1) != 0;
  }

  std::optional<uint8_t> Peek8(const BitIterator& end) const {
    return PeekImpl<uint8_t>(end);
  }

  uint8_t Read8() {
    return ReadImpl<uint8_t>();
  }
  uint32_t Read32() {
    return ReadImpl<uint32_t>();
  }

  void Advance(size_t bits) {
    ABSL_DCHECK_LE(bits, kBitWidth);
    cached_bits_ >>= bits;
    size_t next_pos = pos_ + bits;
    if ((next_pos ^ pos_) >= kBitWidth) {
      uint32_t next_half = buffer_[next_pos / kBitWidth + 1];
      cached_bits_ |= static_cast<uint64_t>(next_half)
                      << (kBitWidth - next_pos % kBitWidth);
    }

    pos_ = next_pos;
    ConsistencyCheck();
  }

  friend bool operator==(const BitIterator& l, const BitIterator& r) {
    return l.pos_ == r.pos_;
  }
  friend bool operator!=(const BitIterator& l, const BitIterator& r) {
    return !(l == r);
  }

  friend std::strong_ordering operator<=>(const BitIterator& l,
                                          const BitIterator& r) {
    return l.pos_ <=> r.pos_;
  }

 private:
  template <typename T>
  T ReadImpl() {
    static constexpr uint32_t kWidth = std::numeric_limits<T>::digits;
    static_assert(kWidth <= kBitWidth);
    T out = static_cast<T>(cached_bits_);

    Advance(kWidth);
    return out;
  }

  template <typename T>
  std::optional<T> PeekImpl(const BitIterator& end) const {
    if (end.pos_ - pos_ < std::numeric_limits<T>::digits) {
      return std::nullopt;
    }
    // Read from a copy of the iterator.
    return BitIterator(*this).ReadImpl<T>();
  }

  static uint64_t CachedBitsAtPos(const uint32_t* buffer, size_t pos) {
    size_t i = pos / kBitWidth;
    uint32_t mod = pos % kBitWidth;

    uint32_t lo = buffer[i];
    uint32_t hi = buffer[i + 1];
    uint64_t bits =
        static_cast<uint64_t>(lo) + (static_cast<uint64_t>(hi) << 32);
    bits >>= mod;
    return bits;
  }

  void ConsistencyCheck() const {
    ABSL_DCHECK_EQ(cached_bits_, CachedBitsAtPos(buffer_, pos_));
  }

  static constexpr uint32_t kBitWidth =
      std::numeric_limits<uint64_t>::digits / 2;

  const uint32_t* buffer_;
  uint64_t cached_bits_;
  size_t pos_;
};

inline BitStream::BitIterator BitStream::begin() const {
  return BitIterator(buffer_.data(), 0);
}
inline BitStream::BitIterator BitStream::end() const {
  return BitIterator(buffer_.data(), len_);
}

class BitOStream : BitStreamBase {
 public:
  BitOStream() : buffer_(kSlopU32Count) {}

  void Put(bool bit) {
    buffer_[pos_ / kBitWidth] |= uint32_t{bit} << (pos_ % kBitWidth);
    if (pos_ % kBitWidth == 0) {
      buffer_.push_back(0);
    }
    pos_++;
  }

  void Put(uint8_t byte) {
    for (uint32_t i = 0; i < 8; ++i) {
      Put(static_cast<bool>((byte >> i) & 0x1));
    }
  }

  void Put(uint32_t word) {
    for (uint32_t i = 0; i < 32; ++i) {
      Put(static_cast<bool>((word >> i) & 0x1));
    }
  }

  BitStream Finalize() &&;

 private:
  friend BitOStream& operator<<(BitOStream&, std::string_view);

  std::vector<uint32_t> buffer_;
  size_t pos_ = 0;
};

inline BitStream BitStream::FromBits(std::string_view bits) {
  BitOStream stream;
  for (char c : bits) {
    switch (c) {
      case '0':
        stream.Put(false);
        break;
      case '1':
        stream.Put(true);
        break;
      default:
        ABSL_CHECK(false) << "Unrecognized character '" << c
                          << "' in bit stream";
    }
  }
  return std::move(stream).Finalize();
}
