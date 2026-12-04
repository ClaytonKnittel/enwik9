#pragma once

#include <compare>
#include <cstddef>
#include <iterator>
#include <limits>
#include <ostream>
#include <string_view>
#include <vector>

#include "absl/log/absl_check.h"

class Token {
  class TokenRangeGen;

 public:
  static constexpr Token Ascii(char c) {
    ABSL_DCHECK_GE(c, 0);
    return Token(static_cast<uint8_t>(c));
  }

  // A token signifying the end of input.
  static constexpr Token end() {
    return Token('\0');
  }

  static constexpr TokenRangeGen Range();

  static std::vector<Token> Tokenize(std::string_view input);

  friend std::strong_ordering operator<=>(const Token&, const Token&) = default;

  friend std::ostream& operator<<(std::ostream& out, const Token& t) {
    return out << static_cast<char>(t.encoding_);
  }

 private:
  static constexpr size_t kNumTokens =
      static_cast<size_t>(std::numeric_limits<uint8_t>::max()) + 1;

  template <typename T>
  friend class TokenMap;

  constexpr Token() : Token(end()) {}
  constexpr explicit Token(uint8_t encoding) : encoding_(encoding) {}

  size_t Ordinal() const {
    return encoding_;
  }

  static constexpr Token FromOrdinal(size_t ord) {
    ABSL_DCHECK_LE(ord, std::numeric_limits<uint8_t>::max());
    return Token(ord);
  }

  uint8_t encoding_;
};

class Token::TokenRangeGen {
  class Iterator;

 public:
  Iterator begin() const;
  Iterator end() const;
};

inline constexpr Token::TokenRangeGen Token::Range() {
  return {};
}

class Token::TokenRangeGen::Iterator {
 public:
  using value_type = Token;
  using difference_type = ptrdiff_t;
  using iterator_concept = std::random_access_iterator_tag;

  explicit Iterator(size_t i) : i_(i) {}

  Token operator*() const {
    return Token(static_cast<uint8_t>(i_));
  }

  Iterator& operator++() {
    ++i_;
    return *this;
  }
  Iterator operator++(int) {
    Iterator tmp = *this;
    ++*this;
    return tmp;
  }

  Iterator& operator--() {
    --i_;
    return *this;
  }
  Iterator operator--(int) {
    Iterator tmp = *this;
    --*this;
    return tmp;
  }

  friend Iterator operator+(const Iterator& lhs, difference_type n) {
    return Iterator(lhs.i_ + n);
  }
  friend Iterator operator+(difference_type n, const Iterator& rhs) {
    return rhs + n;
  }
  Iterator& operator+=(difference_type n) {
    i_ += n;
    return *this;
  }

  friend Iterator operator-(const Iterator& lhs, difference_type n) {
    return Iterator(lhs.i_ - n);
  }
  friend Iterator operator-(difference_type n, const Iterator& rhs) {
    return rhs - n;
  }
  Iterator& operator-=(difference_type n) {
    i_ -= n;
    return *this;
  }

  friend std::strong_ordering operator<=>(const Iterator&,
                                          const Iterator&) = default;

 private:
  size_t i_;
};

inline Token::TokenRangeGen::Iterator Token::TokenRangeGen::begin() const {
  return Iterator{0};
}

inline Token::TokenRangeGen::Iterator Token::TokenRangeGen::end() const {
  return Iterator{Token::kNumTokens};
};

template <typename T>
class TokenMap {
  using MapT = std::array<T, Token::kNumTokens>;

  template <typename U>
  class Iterator;

 public:
  using value_type = std::pair<Token, T>;
  using const_iterator = Iterator<const T>;
  using iterator = Iterator<T>;

  T& operator[](Token t) {
    return map_[t.Ordinal()];
  }
  const T& operator[](Token t) const {
    return map_[t.Ordinal()];
  }

  const_iterator begin() const {
    return const_iterator(map_.data(), 0);
  }
  const_iterator end() const {
    return const_iterator(map_.data(), map_.size());
  }

  iterator begin() {
    return iterator(map_.data(), 0);
  }
  iterator end() {
    return iterator(map_.data(), map_.size());
  }

 private:
  MapT map_;
};

template <typename T>
template <typename U>
class TokenMap<T>::Iterator {
  struct ArrowProxy {
    const std::pair<Token, U&>* operator->() const {
      return &value;
    }
    std::pair<Token, U&> value;
  };

 public:
  using value_type = std::pair<Token, U&>;
  using iterator_concept = std::random_access_iterator_tag;
  using difference_type = ptrdiff_t;

  Iterator(U* array, size_t i) : array_(array), i_(i) {}

  Iterator& operator++() {
    ++i_;
    return *this;
  }
  Iterator operator++(int) {
    Iterator tmp = *this;
    ++(*this);
    return tmp;
  }

  Iterator& operator--() {
    --i_;
    return *this;
  }
  Iterator operator--(int) {
    Iterator tmp = *this;
    --(*this);
    return tmp;
  }

  friend Iterator operator+(const Iterator& it, difference_type n) {
    return Iterator(it.array_, it.i_ + n);
  }
  friend Iterator operator+(difference_type n, const Iterator& it) {
    return it + n;
  }
  Iterator& operator+=(difference_type n) {
    i_ += n;
    return *this;
  }

  friend Iterator operator-(const Iterator& it, difference_type n) {
    return Iterator(it.array_, it.i_ - n);
  }
  Iterator& operator-=(difference_type n) {
    i_ -= n;
    return *this;
  }

  friend difference_type operator-(const Iterator& lhs, const Iterator& rhs) {
    return lhs.i_ - rhs.i_;
  }

  value_type operator*() const {
    return {Token::FromOrdinal(i_), array_[i_]};
  }

  ArrowProxy operator->() const {
    return {**this};
  }

  value_type operator[](difference_type i) const {
    return *(*this + i);
  }

  friend bool operator==(const Iterator& lhs, const Iterator& rhs) {
    return lhs.i_ == rhs.i_;
  }
  friend bool operator!=(const Iterator& lhs, const Iterator& rhs) {
    return !(lhs == rhs);
  }
  friend std::strong_ordering operator<=>(const Iterator& lhs,
                                          const Iterator& rhs) {
    return lhs.i_ <=> rhs.i_;
  }

 private:
  U* array_;
  size_t i_;
};
