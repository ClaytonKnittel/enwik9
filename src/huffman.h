#pragma once

#include <iterator>
#include <memory>
#include <variant>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"

#include "src/bit_stream.h"
#include "src/char.h"
#include "src/compressor.h"

struct HuffmanTestPeer;

struct CharacterCode {
  uint32_t code;
  uint32_t length;

  friend BitOStream& operator<<(BitOStream&, const CharacterCode&);
  friend std::ostream& operator<<(std::ostream&, const CharacterCode&);
};

class HuffmanTree {
  template <typename T>
  using OrChar = std::variant<T, Char>;

  template <typename T, typename F>
  static auto MapNode(const OrChar<T>& or_char, F&& f);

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
        : tree_(tree),
          it_(begin),
          end_(end),
          node_cache_(BuildNodeCache(tree)) {}

    std::optional<Char> Next();

   private:
    friend HuffmanTree;
    friend HuffmanTestPeer;

    const HuffmanTree& tree_;
    BitStream::const_iterator it_;
    BitStream::const_iterator end_;

    static constexpr size_t kNodeCacheSize =
        size_t{1} << std::numeric_limits<uint8_t>::digits;
    struct NodeCacheEntry {
      OrChar<const Node*> val;
      // If `ptr` is a character, then this is the bit width of the encoding of
      // that character. Otherwise, this must be `8`.
      size_t prefix_length;
    };
    friend std::ostream& operator<<(std::ostream&, const NodeCacheEntry&);

    using NodeCache = std::array<NodeCacheEntry, kNodeCacheSize>;
    NodeCache node_cache_;

    static void PopulateImpl(NodeCache& cache, const OrChar<NodePtr>& n,
                             uint32_t key_prefix, uint32_t depth);

    static void PopulateImpl(NodeCache& cache, const Node& n,
                             uint32_t key_prefix, uint32_t depth);

    static NodeCache BuildNodeCache(const HuffmanTree& tree);
  };

 public:
  using value_type = Iterator::value_type;
  using const_iterator = Iterator;

  static HuffmanTree BuildFromCorpus(std::string_view input);
  static HuffmanTree BuildFromFrequencies(
      absl::Span<const std::pair<Char, size_t>> char_frequencies);

  static HuffmanTree Parse(BitStream::const_iterator& it);

  size_t Depth() const;

  Iterator begin() const {
    return Iterator(root_);
  }
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  Iterator end() const {
    return Iterator(Iterator::EndTag{});
  }

  std::string DecodeToString(BitStream::const_iterator begin,
                             BitStream::const_iterator end);

  void Serialize(BitOStream&) const;

  friend std::ostream& operator<<(std::ostream& out, const HuffmanTree& tree);

 private:
  friend HuffmanTestPeer;

  friend std::ostream& operator<<(std::ostream&,
                                  const DecoderState::NodeCacheEntry&);

  explicit HuffmanTree(Node root) : root_(std::move(root)) {}

  struct Impl;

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

  void Encode(std::string_view input, BitOStream& stream) const;

 private:
  explicit HuffmanCode(absl::flat_hash_map<Char, CharacterCode>&& map)
      : map_(std::move(map)) {}

  absl::flat_hash_map<Char, CharacterCode> map_;
};

class Huffman : public Compressor {
 protected:
  absl::StatusOr<std::unique_ptr<BitOStream>> Compress(
      std::string input) override;

  absl::StatusOr<std::string> Decompress(const BitStream& input) override;
};
