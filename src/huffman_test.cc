#include "src/huffman.h"

#include <variant>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "src/bit_stream.h"

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::UnorderedElementsAre;

struct HuffmanTestPeer {
  using Node = HuffmanTree::Node;
  using NodeCacheEntry = HuffmanTree::DecoderState::NodeCacheEntry;

  static auto MakeDecoder(const HuffmanTree& tree,
                          BitStream::const_iterator begin,
                          BitStream::const_iterator end) {
    return HuffmanTree::DecoderState(tree, begin, end);
  }

  static const auto& DecoderCache(const HuffmanTree::DecoderState& state) {
    return state.node_cache_;
  }
};

namespace {

MATCHER_P(EncodedLength, expected_length, "") {
  return arg.length == expected_length;
}

MATCHER_P2(HasEncodedLength, expected_char, expected_length, "") {
  return arg.first == expected_char && arg.second.length == expected_length;
}

MATCHER_P2(IsCharEntry, expected_char, depth, "") {
  return std::holds_alternative<Char>(arg.val) &&
         std::get<Char>(arg.val) == (expected_char) &&
         arg.prefix_length == depth;
}

MATCHER(IsNodeEntry, "") {
  return std::holds_alternative<const HuffmanTestPeer::Node*>(arg.val);
}

void ExpectRoundTrip(std::string_view input) {
  auto tree = HuffmanTree::BuildFromCorpus(input);
  auto code = HuffmanCode::Build(tree);

  BitOStream out;
  code.Encode(input, out);
  BitStream stream = std::move(out).Finalize();
  auto inflated = tree.DecodeToString(stream.begin(), stream.end());

  EXPECT_EQ(inflated, input);
}

void ExpectRoundTripWithHuffmanSerialization(std::string_view input) {
  BitOStream out;
  {
    auto tree = HuffmanTree::BuildFromCorpus(input);
    auto code = HuffmanCode::Build(tree);

    tree.Serialize(out);
    code.Encode(input, out);
  }

  BitStream stream = std::move(out).Finalize();
  {
    auto it = stream.begin();
    auto tree = HuffmanTree::Parse(it);
    auto inflated = tree.DecodeToString(it, stream.end());

    EXPECT_EQ(inflated, input);
  }
}

auto DecoderCacheFromInput(std::string_view input) {
  auto tree = HuffmanTree::BuildFromCorpus(input);

  BitOStream out;
  auto code = HuffmanCode::Build(tree);
  code.Encode(input, out);

  BitStream stream = std::move(out).Finalize();
  auto decoder =
      HuffmanTestPeer::MakeDecoder(tree, stream.begin(), stream.end());
  return HuffmanTestPeer::DecoderCache(decoder);
}

TEST(HuffmanTest, Simple) {
  auto tree = HuffmanTree::BuildFromFrequencies({
      {Char::ascii('a'), 10},
      {Char::ascii('b'), 5},
  });

  EXPECT_THAT(tree,
              UnorderedElementsAre(HasEncodedLength(Char::ascii('a'), 1),
                                   HasEncodedLength(Char::ascii('b'), 1)));
}

TEST(HuffmanTest, Depth2) {
  auto tree = HuffmanTree::BuildFromFrequencies({
      {Char::ascii('a'), 10},
      {Char::ascii('b'), 5},
      {Char::ascii('c'), 3},
  });

  EXPECT_THAT(tree,
              UnorderedElementsAre(HasEncodedLength(Char::ascii('a'), 1),
                                   HasEncodedLength(Char::ascii('b'), 2),
                                   HasEncodedLength(Char::ascii('c'), 2)));
}

TEST(HuffmanTest, Depth3) {
  auto tree = HuffmanTree::BuildFromFrequencies({
      {Char::ascii('a'), 10},
      {Char::ascii('b'), 5},
      {Char::ascii('c'), 3},
      {Char::ascii('d'), 1},
  });

  EXPECT_THAT(tree,
              UnorderedElementsAre(HasEncodedLength(Char::ascii('a'), 1),
                                   HasEncodedLength(Char::ascii('b'), 2),
                                   HasEncodedLength(Char::ascii('c'), 3),
                                   HasEncodedLength(Char::ascii('d'), 3)));
}

TEST(HuffmanTest, ComplexTree) {
  auto tree = HuffmanTree::BuildFromFrequencies({
      {Char::ascii('a'), 10},
      {Char::ascii('b'), 11},
      {Char::ascii('c'), 12},
      {Char::ascii('d'), 13},
      {Char::ascii('e'), 14},
      {Char::ascii('f'), 15},
      {Char::ascii('g'), 40},
  });

  EXPECT_THAT(tree,
              UnorderedElementsAre(HasEncodedLength(Char::ascii('a'), 3),
                                   HasEncodedLength(Char::ascii('b'), 3),
                                   HasEncodedLength(Char::ascii('c'), 3),
                                   HasEncodedLength(Char::ascii('d'), 3),
                                   HasEncodedLength(Char::ascii('e'), 3),
                                   HasEncodedLength(Char::ascii('f'), 3),
                                   HasEncodedLength(Char::ascii('g'), 2)));
}

TEST(HuffmanTest, Unicode) {
  auto tree = HuffmanTree::BuildFromFrequencies({
      {Char::ParseCharacter("你"), 2},
      {Char::ParseCharacter("好"), 3},
      {Char::ParseCharacter("凯"), 4},
      {Char::ParseCharacter("兰"), 6},
  });

  EXPECT_THAT(tree, UnorderedElementsAre(
                        HasEncodedLength(Char::ParseCharacter("你"), 3),
                        HasEncodedLength(Char::ParseCharacter("好"), 3),
                        HasEncodedLength(Char::ParseCharacter("凯"), 2),
                        HasEncodedLength(Char::ParseCharacter("兰"), 1)));
}

TEST(HuffmanTest, EncodeSimple) {
  auto tree = HuffmanTree::BuildFromFrequencies({
      {Char::ascii('a'), 10},
      {Char::ascii('b'), 5},
  });
  auto code = HuffmanCode::Build(tree);

  EXPECT_THAT(code.code(Char::ascii('a')), EncodedLength(1));
  EXPECT_THAT(code.code(Char::ascii('b')), EncodedLength(1));

  EXPECT_THAT(code,
              UnorderedElementsAre(HasEncodedLength(Char::ascii('a'), 1),
                                   HasEncodedLength(Char::ascii('b'), 1)));
}

TEST(HuffmanTest, EncodeCorpus) {
  std::string_view input = "aaaaabbbbbaaaaa";
  auto tree = HuffmanTree::BuildFromCorpus(input);
  auto code = HuffmanCode::Build(tree);

  BitOStream out;
  code.Encode(input, out);

  BitStream compressed = std::move(out).Finalize();
  static constexpr bool k0 = false;
  static constexpr bool k1 = true;
  EXPECT_THAT(compressed, ElementsAre(k0, k0, k0, k0, k0,  //
                                      k1, k1, k1, k1, k1,  //
                                      k0, k0, k0, k0, k0));
}

TEST(HuffmanTest, RoundTripSimple) {
  ExpectRoundTrip("abcdabcdabcabcababaa");
}

TEST(HuffmanTest, RoundTripWikiSample) {
  ExpectRoundTrip(
      "Anarchists participated alongside the [[Bolsheviks]] in both February "
      "and October revolutions, many anarchists initially supporting the "
      "Bolshevik coup. However the Bolsheviks soon turned against the "
      "anarchists and other left-wing opposition, a conflict which culminated "
      "in the 1918 [[Kronstadt rebellion]]. Anarchists in central Russia were "
      "imprisoned or driven underground, or joined the victorious Bolsheviks. "
      "In [[Ukraine]] anarchists fought in the [[Russian Civil War|civil war]] "
      "against both Whites and Bolsheviks within the Makhnovshchina peasant "
      "army led by [[Nestor Makhno]]).");
}

TEST(HuffmanTest, SerializeTree) {
  auto tree = HuffmanTree::BuildFromCorpus("aaaabbc");

  BitOStream out;
  tree.Serialize(out);

  BitStream stream = std::move(out).Finalize();
  auto it = stream.begin();
  auto parsed_tree = HuffmanTree::Parse(it);
  EXPECT_EQ(it, stream.end());

  EXPECT_THAT(parsed_tree,
              UnorderedElementsAre(HasEncodedLength(Char::ascii('a'), 1),
                                   HasEncodedLength(Char::ascii('b'), 2),
                                   HasEncodedLength(Char::ascii('c'), 2)));
}

TEST(HuffmanTest, RoundTripFullSimple) {
  ExpectRoundTripWithHuffmanSerialization("abcdabcdabcabcababaa");
}

TEST(HuffmanTest, RoundTripFullWikiSample) {
  ExpectRoundTripWithHuffmanSerialization(
      "Anarchists participated alongside the [[Bolsheviks]] in both February "
      "and October revolutions, many anarchists initially supporting the "
      "Bolshevik coup. However the Bolsheviks soon turned against the "
      "anarchists and other left-wing opposition, a conflict which culminated "
      "in the 1918 [[Kronstadt rebellion]]. Anarchists in central Russia were "
      "imprisoned or driven underground, or joined the victorious Bolsheviks. "
      "In [[Ukraine]] anarchists fought in the [[Russian Civil War|civil war]] "
      "against both Whites and Bolsheviks within the Makhnovshchina peasant "
      "army led by [[Nestor Makhno]]).");
}

TEST(HuffmanTest, DecoderCache) {
  auto cache = DecoderCacheFromInput("aaaabbc");

  // Codes are:
  // 0: 'a'
  // 10: 'b'
  // 11: 'c'
  std::vector<IsCharEntryMatcherP2<Char, int>> matchers;
  matchers.reserve(256);
  for (uint32_t i = 0; i < 256; i += 4) {
    matchers.push_back(IsCharEntry(Char::ascii('a'), 1));
    matchers.push_back(IsCharEntry(Char::ascii('b'), 2));
    matchers.push_back(IsCharEntry(Char::ascii('a'), 1));
    matchers.push_back(IsCharEntry(Char::ascii('c'), 2));
  }
  EXPECT_THAT(cache, ElementsAreArray(matchers));
}

TEST(HuffmanTest, DecoderCacheLarger) {
  auto cache = DecoderCacheFromInput("aaaaaaaabbbbbbccccd");

  // a: 8
  // b: 6
  // c: 4
  // d: 1

  // Codes are:
  // 00: 'b'
  // 010: 'c'
  // 011: 'd'
  // 1: 'a'
  std::vector<IsCharEntryMatcherP2<Char, int>> matchers;
  matchers.reserve(256);
  for (uint32_t i = 0; i < 256; i += 8) {
    matchers.push_back(IsCharEntry(Char::ascii('b'), 2));
    matchers.push_back(IsCharEntry(Char::ascii('a'), 1));
    matchers.push_back(IsCharEntry(Char::ascii('c'), 3));
    matchers.push_back(IsCharEntry(Char::ascii('a'), 1));
    matchers.push_back(IsCharEntry(Char::ascii('b'), 2));
    matchers.push_back(IsCharEntry(Char::ascii('a'), 1));
    matchers.push_back(IsCharEntry(Char::ascii('d'), 3));
    matchers.push_back(IsCharEntry(Char::ascii('a'), 1));
  }
  EXPECT_THAT(cache, ElementsAreArray(matchers));
}

}  // namespace
