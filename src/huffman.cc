#include "src/huffman.h"

#include <memory>
#include <sstream>
#include <string_view>
#include <variant>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/overload.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

#include "src/bit_stream.h"
#include "src/char.h"

namespace {

absl::flat_hash_map<Char, size_t> CharFrequency(std::string_view stream) {
  absl::flat_hash_map<Char, size_t> freq;
  for (Char c : Char::ParseString(stream)) {
    freq[c]++;
  }
  return freq;
}

}  // namespace

BitOStream& operator<<(BitOStream& out, const CharacterCode& code) {
  for (uint32_t i = 0; i < code.length; ++i) {
    out.Put(((code.code >> i) & 0x1) != 0);
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const CharacterCode& code) {
  out << "0b";
  for (size_t i = code.length - 1; i < code.length; --i) {
    out << ((code.code >> i) & 0x1);
  }
  return out;
}

template <typename T, typename F>
auto HuffmanTree::MapNode(const OrChar<T>& or_char, F&& f) {
  using U = decltype(f(std::declval<const T&>()));
  return std::visit(absl::Overload{
                        [](Char c) -> OrChar<U> {
                          return c;
                        },
                        [&f](const T& t) -> OrChar<U> {
                          return std::forward<F>(f)(t);
                        },
                    },
                    std::move(or_char));
}

template <typename T, typename F>
auto HuffmanTree::MapNode(OrChar<T>&& or_char, F&& f) {
  using U = decltype(f(std::declval<T&&>()));
  return std::visit(absl::Overload{
                        [](Char c) -> OrChar<U> {
                          return c;
                        },
                        [&f](T&& t) -> OrChar<U> {
                          return std::forward<F>(f)(std::move(t));
                        },
                    },
                    std::move(or_char));
}

HuffmanTree::OrChar<const HuffmanTree::Node*> HuffmanTree::NodeChild(
    const Node& n, bool one) {
  return std::visit(
      absl::Overload{
          [](Char c) -> OrChar<const Node*> {
            return c;
          },
          [](const std::unique_ptr<Node>& n) -> OrChar<const Node*> {
            return n.get();
          },
      },
      one ? n.one : n.zero);
}

std::pair<Char, CharacterCode> HuffmanTree::Iterator::operator*() const {
  const Node* n = stack_.back();
  size_t i = stack_.size() - 1;
  auto code = CharacterCode{.code = mask_,
                            .length = static_cast<uint32_t>(stack_.size())};
  if (((mask_ >> i) & 0x1) == 0) {
    return {std::get<Char>(n->zero), code};
  } else {
    return {std::get<Char>(n->one), code};
  }
}

HuffmanTree::Iterator& HuffmanTree::Iterator::operator++() {
  uint32_t i = stack_.size() - 1;
  while (((mask_ >> i) & 0x1) != 0) {
    mask_ &= ~(1u << i);
    stack_.pop_back();
    if (i == 0) {
      return *this;
    }
    --i;
  }

  mask_ |= 1u << i;
  const auto* r = stack_[i];
  if (const auto* n = std::get_if<NodePtr>(&r->one)) {
    PushNode(n->get());
  }
  return *this;
}

void HuffmanTree::Iterator::PushNode(const Node* n) {
  stack_.push_back(n);
  while (true) {
    if (std::holds_alternative<Char>(n->zero)) break;

    const Node* l = std::get<NodePtr>(n->zero).get();
    stack_.push_back(l);
    n = l;
  }
}

struct HuffmanTree::Impl {
  static size_t NodeDepth(const OrChar<NodePtr>& n) {
    return std::visit(absl::Overload{
                          [](Char) -> size_t {
                            return 0;
                          },
                          [](const NodePtr& n) {
                            return Depth(*n);
                          },
                      },
                      n);
  }

  static size_t Depth(const Node& node) {
    return 1 + std::max(NodeDepth(node.zero), NodeDepth(node.one));
  }

  static constexpr bool kChild = false;
  static constexpr bool kLeaf = true;

  static void SerializeArm(const OrChar<NodePtr>& arm, BitOStream& stream) {
    std::visit(absl::Overload{[&stream](Char c) {
                                stream.Put(kLeaf);
                                stream << c;
                              },
                              [&stream](const NodePtr& n) {
                                stream.Put(kChild);
                                SerializeNode(*n, stream);
                              }},
               arm);
  }

  static void SerializeNode(const Node& node, BitOStream& stream) {
    SerializeArm(node.zero, stream);
    SerializeArm(node.one, stream);
  }

  static OrChar<NodePtr> ParseArm(BitStream::const_iterator& it) {
    if (*(it++) == kLeaf) {
      return Char::Parse(it);
    } else {
      return ParseNode(it);
    }
  }

  static NodePtr ParseNode(BitStream::const_iterator& it) {
    auto zero = ParseArm(it);
    auto one = ParseArm(it);
    return std::make_unique<Node>(
        Node{.zero = std::move(zero), .one = std::move(one)});
  }

  static void Print(std::ostream& out, const Node& node, size_t depth) {
    if (depth > 7) return;

    out << std::string(depth * 2, ' ') << "0:";

    if (const Char* c = std::get_if<Char>(&node.zero)) {
      out << " " << *c << std::endl;
    } else {
      out << std::endl;
      const Node& zero = *std::get<NodePtr>(node.zero);
      Print(out, zero, depth + 1);
    }

    out << std::string(depth * 2, ' ') << "1:";
    if (const Char* c = std::get_if<Char>(&node.one)) {
      out << " " << *c << std::endl;
    } else {
      out << std::endl;
      const Node& zero = *std::get<NodePtr>(node.one);
      Print(out, zero, depth + 1);
    }
  }
};

HuffmanTree HuffmanTree::BuildFromCorpus(std::string_view input) {
  absl::flat_hash_map<Char, size_t> chars = CharFrequency(input);
  std::vector<std::pair<Char, size_t>> chars_vec(chars.begin(), chars.end());
  return HuffmanTree::BuildFromFrequencies(chars_vec);
}

HuffmanTree HuffmanTree::BuildFromFrequencies(
    absl::Span<const std::pair<Char, size_t>> char_frequencies) {
  std::vector<std::pair<OrChar<Node>, size_t>> nodes;
  nodes.reserve(char_frequencies.size());
  for (auto [c, count] : std::move(char_frequencies)) {
    nodes.emplace_back(c, count);
  }

  while (nodes.size() > 1) {
    absl::c_sort(nodes, [](const auto& l, const auto& r) {
      return l.second > r.second;
    });

    auto last = std::move(nodes.back());
    nodes.pop_back();
    auto second = std::move(nodes.back());
    nodes.pop_back();

    constexpr auto kToUniquePtr = [](Node&& n) {
      return std::make_unique<Node>(std::move(n));
    };
    auto zero = MapNode(std::move(second.first), kToUniquePtr);
    auto one = MapNode(std::move(last.first), kToUniquePtr);

    nodes.emplace_back(Node{.zero = std::move(zero), .one = std::move(one)},
                       last.second + second.second);
  }

  return std::visit(absl::Overload{
                        [](Char c) {
                          return HuffmanTree(Node{
                              .zero = c,
                              .one = c,
                          });
                        },
                        [](auto&& n) {
                          return HuffmanTree(std::forward<decltype(n)>(n));
                        },
                    },
                    std::move(nodes[0].first));
}

HuffmanTree HuffmanTree::Parse(BitStream::const_iterator& it) {
  auto root = Impl::ParseNode(it);
  return HuffmanTree(std::move(*root));
}

std::optional<Char> HuffmanTree::DecoderState::Next() {
  if (it_ == end_) {
    return std::nullopt;
  }

  const Node* n;
  if (auto prefix = it_.Peek8(end_)) {
    auto entry = node_cache_[*prefix];
    it_.Advance(entry.prefix_length);

    if (const Char* c = std::get_if<Char>(&entry.val)) {
      return *c;
    }

    n = std::get<const Node*>(entry.val);
  } else {
    n = &tree_.root_;
  }

  while (true) {
    auto child = NodeChild(*n, *it_++);
    if (const auto* c = std::get_if<Char>(&child)) {
      return *c;
    }

    n = std::get<const Node*>(child);
  }
}

std::ostream& operator<<(
    std::ostream& out, const HuffmanTree::DecoderState::NodeCacheEntry& entry) {
  if (const auto* c = std::get_if<Char>(&entry.val)) {
    return out << *c << " (len=" << entry.prefix_length << ")";
  } else {
    return out << "node";
  }
}

void HuffmanTree::DecoderState::PopulateImpl(NodeCache& cache,
                                             const OrChar<NodePtr>& n,
                                             uint32_t key_prefix,
                                             uint32_t depth) {
  if (const auto* ptr = std::get_if<NodePtr>(&n)) {
    if (depth < 8) {
      return PopulateImpl(cache, **ptr, key_prefix, depth);
    }

    cache[key_prefix] = NodeCacheEntry{
        .val = ptr->get(),
        .prefix_length = 8,
    };
    return;
  }

  auto c = std::get<Char>(n);
  size_t step = 1u << depth;
  for (; key_prefix < kNodeCacheSize; key_prefix += step) {
    cache[key_prefix] = NodeCacheEntry{
        .val = c,
        .prefix_length = depth,
    };
  }
}

void HuffmanTree::DecoderState::PopulateImpl(NodeCache& cache, const Node& n,
                                             uint32_t key_prefix,
                                             uint32_t depth) {
  PopulateImpl(cache, n.zero, key_prefix, depth + 1);
  PopulateImpl(cache, n.one, key_prefix | (1u << depth), depth + 1);
}

HuffmanTree::DecoderState::NodeCache HuffmanTree::DecoderState::BuildNodeCache(
    const HuffmanTree& tree) {
  NodeCache cache;
  PopulateImpl(cache, tree.root_, 0, 0);
  return cache;
}

std::string HuffmanTree::DecodeToString(BitStream::const_iterator begin,
                                        BitStream::const_iterator end) {
  auto state = DecoderState(*this, begin, end);
  std::ostringstream out;
  while (auto c = state.Next()) {
    out << *c;
  }
  return out.str();
}

void HuffmanTree::Serialize(BitOStream& stream) const {
  Impl::SerializeNode(root_, stream);
}

size_t HuffmanTree::Depth() const {
  return Impl::Depth(root_);
}

std::ostream& operator<<(std::ostream& out, const HuffmanTree& tree) {
  HuffmanTree::Impl::Print(out, tree.root_, 0);
  return out;
}

HuffmanCode HuffmanCode::Build(const HuffmanTree& tree) {
  absl::flat_hash_map<Char, CharacterCode> char_map;
  for (const auto [c, code] : tree) {
    auto [it, inserted] = char_map.emplace(c, code);
    ABSL_DCHECK(inserted);
  }
  return HuffmanCode(std::move(char_map));
}

void HuffmanCode::Encode(std::string_view input, BitOStream& stream) const {
  for (Char c : Char::ParseString(input)) {
    stream << code(c);
  }
}

absl::StatusOr<std::unique_ptr<BitOStream>> Huffman::Compress(
    std::string input) {
  auto tree = HuffmanTree::BuildFromCorpus(input);

  // First, serialize the huffman tree
  auto stream = std::make_unique<BitOStream>();
  tree.Serialize(*stream);

  // Then, encode the input text.
  auto code = HuffmanCode::Build(tree);
  code.Encode(input, *stream);

  return stream;
}

absl::StatusOr<std::string> Huffman::Decompress(const BitStream& input) {
  auto it = input.begin();

  // First, parse the huffman tree from the file
  auto tree = HuffmanTree::Parse(it);

  // Then decode the text
  return tree.DecodeToString(it, input.end());
}
