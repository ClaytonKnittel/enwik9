#pragma once

#include <iterator>

#include "absl/algorithm/container.h"
#include "absl/container/btree_set.h"
#include "absl/types/span.h"

#include "src/char.h"
#include "src/fixed32.h"

class Distribution {
  class Iterator;

 public:
  struct Sample {
    Char ch;
    Fixed32 c;
    Fixed32 p;
  };

  using const_iterator = Iterator;
  using value_type = Sample;

  explicit Distribution(
      absl::Span<const std::pair<Char, Fixed32>> probabilities) {
    ABSL_DCHECK_EQ(absl::c_accumulate(probabilities, Fixed32::zero(),
                                      [](Fixed32 total, const auto& sample) {
                                        return total + sample.second;
                                      }),
                   Fixed32::one());

    for (auto [c, p] : probabilities) {
      auto [it, inserted] = samples_.insert({.c = c, .p = p});
      ABSL_DCHECK(inserted);
    }
  }

  Iterator begin() const;
  Iterator end() const;

  Sample prediction(Char) const;

 private:
  struct SavedSample {
    Char c;
    Fixed32 p;
  };

  absl::btree_set<SavedSample> samples_;
};

class Distribution::Iterator {
  using InternalIt = absl::btree_set<SavedSample>::const_iterator;

 public:
  using value_type = Sample;
  using iterator_concept = std::forward_iterator_tag;

  struct BeginTag {};
  Iterator(BeginTag, InternalIt it) : it_(it), c_(0) {}

  struct EndTag {};
  Iterator(EndTag, InternalIt it) : it_(it), c_(1) {}

  Iterator& operator++() {
    c_ += it_->p;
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
        .ch = it_->c,
        .c = c_,
        .p = it_->p,
    };
  }

  friend bool operator==(const Iterator& lhs, const Iterator& rhs) {
    ABSL_DCHECK_EQ(lhs.c_ == rhs.c_, lhs.it_ == rhs.it_);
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

inline Distribution::Sample Distribution::prediction(Char c) const {
  auto it = absl::c_find_if(*this, [c](Sample s) {
    return s.ch == c;
  });
  ABSL_DCHECK(it != end());
  return *it;
}
