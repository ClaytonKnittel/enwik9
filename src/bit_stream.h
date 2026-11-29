#pragma once

#include <compare>
#include <iostream>
#include <iterator>
#include <limits>
#include <vector>

class BitStream {
  static constexpr size_t kBitWidth = std::numeric_limits<uint64_t>::digits;

  class BitIterator {
   public:
    using value_type = bool;
    using iterator_concept = std::forward_iterator_tag;

    BitIterator(const uint64_t* buffer, size_t pos)
        : buffer_(buffer), pos_(pos) {}

    BitIterator& operator++() {
      pos_++;
      return *this;
    }
    BitIterator operator++(int) {
      auto copy = *this;
      ++*this;
      return copy;
    }

    bool operator*() const {
      size_t i = pos_ / kBitWidth;
      size_t b = pos_ % kBitWidth;
      return ((buffer_[i] >> b) & 0x1) != 0;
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
      pos_ += bits;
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
      T out = 0;
      for (uint32_t i = 0; i < std::numeric_limits<T>::digits; ++i) {
        out |= T{*(*this)++} << i;
      }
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

    const uint64_t* buffer_;
    size_t pos_;
  };

 public:
  using value_type = bool;
  using const_iterator = BitIterator;

  BitStream() = default;

  void Put(bool bit) {
    if (pos_ % kBitWidth == 0) {
      buffer_.push_back(static_cast<uint64_t>(bit));
    } else {
      buffer_.back() |= uint64_t{bit} << (pos_ % kBitWidth);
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

  BitIterator begin() const {
    return BitIterator(buffer_.data(), 0);
  }
  BitIterator end() const {
    return BitIterator(buffer_.data(), pos_);
  }

  [[nodiscard]] std::ostream& WriteToOstream(std::ostream& out) const;

  [[nodiscard]] static BitStream BuildFromIstream(std::istream& in);

 private:
  BitStream(std::vector<uint64_t> buffer, size_t pos);

  friend BitStream& operator<<(BitStream&, std::string_view);

  std::vector<uint64_t> buffer_;
  size_t pos_ = 0;
};
