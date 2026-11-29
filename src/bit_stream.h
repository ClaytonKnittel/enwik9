#pragma once

#include <compare>
#include <iostream>
#include <iterator>
#include <limits>
#include <vector>

#include "absl/log/absl_check.h"

class BitStreamBase {
 protected:
  static constexpr size_t kBitWidth = std::numeric_limits<uint64_t>::digits;
  static constexpr size_t kSlopU64Count = 1;
};

class BitStream : BitStreamBase {
  class BitIterator {
   public:
    using value_type = bool;
    using iterator_concept = std::forward_iterator_tag;

    BitIterator(const uint64_t* buffer, size_t pos)
        : buffer_(buffer),
          cached_bits_(CachedBitsAtPos(buffer, pos)),
          pos_(pos) {
      ConsistencyCheck();
    }

    BitIterator& operator++() {
      cached_bits_ >>= 1;
      pos_++;
      if (pos_ % kHalfCachedBits == 0) {
        const auto* buf = reinterpret_cast<const char*>(buffer_);
        uint32_t next_half;
        std::memcpy(&next_half,
                    &buf[(pos_ / kHalfCachedBits + 1) * sizeof(next_half)],
                    sizeof(next_half));
        cached_bits_ |= static_cast<uint64_t>(next_half) << kHalfCachedBits;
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
                     (buffer_[pos_ / 64] >> (pos_ % 64)) & 0x1);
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
      ABSL_DCHECK_LE(bits, kHalfCachedBits);
      cached_bits_ >>= bits;
      size_t next_pos = pos_ + bits;
      if ((next_pos ^ pos_) >= kHalfCachedBits) {
        const auto* buf = reinterpret_cast<const char*>(buffer_);
        uint32_t next_half;
        std::memcpy(&next_half,
                    &buf[(next_pos / kHalfCachedBits + 1) * sizeof(next_half)],
                    sizeof(next_half));
        cached_bits_ |= static_cast<uint64_t>(next_half)
                        << (kHalfCachedBits - next_pos % kHalfCachedBits);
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
      static_assert(kWidth <= kHalfCachedBits);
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

    static uint64_t CachedBitsAtPos(const uint64_t* buffer, size_t pos) {
      const auto* buf = reinterpret_cast<const char*>(buffer);
      size_t i = pos / kHalfCachedBits;
      uint32_t mod = pos % kHalfCachedBits;

      uint32_t lo;
      uint32_t hi;
      std::memcpy(&lo, &buf[i * sizeof(lo)], sizeof(lo));
      std::memcpy(&hi, &buf[(i + 1) * sizeof(hi)], sizeof(hi));
      uint64_t bits =
          static_cast<uint64_t>(lo) + (static_cast<uint64_t>(hi) << 32);
      bits >>= mod;
      return bits;
    }

    void ConsistencyCheck() const {
      ABSL_DCHECK_EQ(cached_bits_, CachedBitsAtPos(buffer_, pos_));
    }

    static constexpr uint32_t kHalfCachedBits =
        std::numeric_limits<uint64_t>::digits / 2;

    const uint64_t* buffer_;
    uint64_t cached_bits_;
    size_t pos_;
  };

 public:
  using value_type = bool;
  using const_iterator = BitIterator;

  BitIterator begin() const {
    return BitIterator(buffer_.data(), 0);
  }
  BitIterator end() const {
    return BitIterator(buffer_.data(), len_);
  }

  [[nodiscard]] std::ostream& WriteToOstream(std::ostream& out) const;

  [[nodiscard]] static BitStream BuildFromIstream(std::istream& in);

 private:
  friend class BitOStream;

  BitStream(std::vector<uint64_t> buffer, size_t len);

  std::vector<uint64_t> buffer_;
  size_t len_;
};

class BitOStream : BitStreamBase {
 public:
  BitOStream() : buffer_(kSlopU64Count) {}

  void Put(bool bit) {
    buffer_[pos_ / kBitWidth] |= uint64_t{bit} << (pos_ % kBitWidth);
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

  BitStream Finalize() && {
    return BitStream(std::move(buffer_), std::exchange(pos_, 0));
  }

 private:
  friend BitOStream& operator<<(BitOStream&, std::string_view);

  std::vector<uint64_t> buffer_;
  size_t pos_ = 0;
};
