#pragma once

#include <iterator>

#include "absl/algorithm/container.h"
#include "absl/types/span.h"

#include "src/fixed32.h"
#include "src/token.h"

class Distribution {
  class Iterator;

 public:
  struct Sample {
    Token token;
    Fixed32 c;
    Fixed32 p;
  };

  using const_iterator = Iterator;
  using value_type = Sample;

  explicit Distribution(
      absl::Span<const std::pair<Token, Fixed32>> probabilities) {
    ABSL_DCHECK_EQ(absl::c_accumulate(probabilities, Fixed32::zero(),
                                      [](Fixed32 total, const auto& sample) {
                                        return total + sample.second;
                                      }),
                   Fixed32::one());

    for (auto [t, p] : probabilities) {
      ABSL_DCHECK_NE(p, Fixed32::zero());
      ABSL_DCHECK_EQ(samples_[t], Fixed32::zero());
      samples_[t] = p;
    }
  }

  Iterator begin() const;
  Iterator end() const;

  Sample prediction(Token) const;

 private:
  TokenMap<Fixed32> samples_;
};

class Distribution::Iterator {
  using InternalIt = TokenMap<Fixed32>::const_iterator;

  struct ArrowProxy {
    const Sample* operator->() const {
      return &sample;
    }
    Sample sample;
  };

 public:
  using value_type = Sample;
  using iterator_concept = std::forward_iterator_tag;

  struct BeginTag {};
  Iterator(BeginTag, InternalIt it) : it_(it), c_(0) {}

  struct EndTag {};
  Iterator(EndTag, InternalIt it) : it_(it), c_(1) {}

  Iterator& operator++() {
    c_ += it_->second;
    ++it_;
    return *this;
  }
  Iterator operator++(int) {
    Iterator tmp = *this;
    ++(*this);
    return tmp;
  }

  Sample operator*() const {
    return {
        .token = it_->first,
        .c = c_,
        .p = it_->second,
    };
  }

  ArrowProxy operator->() const {
    return {**this};
  }

  friend bool operator==(const Iterator& lhs, const Iterator& rhs) {
    return lhs.it_ == rhs.it_;
  }
  friend bool operator!=(const Iterator& lhs, const Iterator& rhs) {
    return !(lhs == rhs);
  }

 private:
  InternalIt it_;
  // Cumulative total of probabilities seen so far.
  Fixed32 c_;
};

inline Distribution::Iterator Distribution::begin() const {
  return Iterator(Iterator::BeginTag{}, samples_.begin());
}

inline Distribution::Iterator Distribution::end() const {
  return Iterator(Iterator::EndTag{}, samples_.end());
}

inline Distribution::Sample Distribution::prediction(Token t) const {
  auto it = absl::c_find_if(*this, [t](Sample s) {
    return s.token == t;
  });
  ABSL_DCHECK(it != end());
  ABSL_DCHECK_GT(it->p, Fixed32::zero());
  return *it;
}
