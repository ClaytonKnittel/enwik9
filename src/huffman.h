#pragma once

#include <compare>
#include <istream>
#include <iterator>
#include <memory>
#include <variant>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"

#include "src/bit_stream.h"
#include "src/char.h"
#include "src/compressor.h"

struct CharacterCode {
  uint32_t code;
  uint32_t length;

  friend BitStream& operator<<(BitStream&, const CharacterCode&);
  friend std::ostream& operator<<(std::ostream&, const CharacterCode&);
};

class HuffmanTree {
  template <typename T>
  using OrChar = std::variant<T, Char>;

  template <typename T, typename F>
  static auto MapNode(OrChar<T>&& or_char, F&& f);

  struct Node {
    OrChar<std::unique_ptr<Node>> zero;
    OrChar<std::unique_ptr<Node>> one;
  };

  using NodePtr = std::unique_ptr<Node>;

  static OrChar<const Node*> NodeChild(const Node& n, bool one);

  class Iterator {
   public:
    using iterator_concept = std::input_iterator_tag;
    using value_type = std::pair<Char, CharacterCode>;

    explicit Iterator(const Node& root) {
      PushNode(&root);
    }

    struct EndTag {};
    explicit Iterator(EndTag) {}

    value_type operator*() const;

    Iterator& operator++();

    bool operator==(const Iterator& other) {
      return mask_ == other.mask_ && stack_.size() == other.stack_.size();
    }
    bool operator!=(const Iterator& other) {
      return !(*this == other);
    }

   private:
    void PushNode(const Node* n);

    std::vector<const Node*> stack_;
    uint32_t mask_ = 0;
  };

  class DecoderState {
   public:
    DecoderState(const HuffmanTree& tree, BitStream::const_iterator begin,
                 BitStream::const_iterator end)
        : tree_(tree), it_(begin), end_(end) {}

    std::optional<Char> Next() {
      if (it_ == end_) {
        return std::nullopt;
      }

      const auto* n = &tree_.root_;
      while (true) {
        auto child = NodeChild(*n, *it_++);
        if (const auto* c = std::get_if<Char>(&child)) {
          return *c;
        }

        n = std::get<const Node*>(child);
      }
    }

   private:
    const HuffmanTree& tree_;
    BitStream::const_iterator it_;
    BitStream::const_iterator end_;
  };

 public:
  using value_type = Iterator::value_type;
  using const_iterator = Iterator;

  static HuffmanTree BuildFromCorpus(std::string_view input);
  static HuffmanTree BuildFromFrequencies(
      absl::Span<const std::pair<Char, size_t>> char_frequencies);

  size_t Depth() const {
    return DepthImpl(root_);
  }

  Iterator begin() const {
    return Iterator(root_);
  }
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  Iterator end() const {
    return Iterator(Iterator::EndTag{});
  }

  DecoderState Decode(const BitStream& stream) {
    return DecoderState(*this, stream.begin(), stream.end());
  }

  std::string DecodeToString(const BitStream& stream);

  friend std::ostream& operator<<(std::ostream& out, const HuffmanTree& tree) {
    PrintImpl(out, tree.root_, 0);
    return out;
  }

 private:
  explicit HuffmanTree(Node root) : root_(std::move(root)) {}

  static size_t NodeDepth(const OrChar<NodePtr>& n);
  static size_t DepthImpl(const Node& node);

  static void PrintImpl(std::ostream& out, const Node& node, size_t depth);

  Node root_;
};

class HuffmanCode {
 public:
  using value_type = std::pair<Char, CharacterCode>;
  using const_iterator =
      absl::flat_hash_map<Char, CharacterCode>::const_iterator;

  static HuffmanCode Build(const HuffmanTree& tree);

  CharacterCode code(Char c) const {
    return map_.at(c);
  }

  const_iterator begin() const {
    return map_.begin();
  }
  const_iterator end() const {
    return map_.end();
  }

  BitStream Encode(std::string_view input) const;

 private:
  explicit HuffmanCode(absl::flat_hash_map<Char, CharacterCode>&& map)
      : map_(std::move(map)) {}

  absl::flat_hash_map<Char, CharacterCode> map_;
};

class Huffman : public Compressor {
 protected:
  absl::StatusOr<std::unique_ptr<std::istream>> Compress(
      std::string input) override;
};
