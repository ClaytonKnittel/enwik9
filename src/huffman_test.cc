#include "src/huffman.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "src/bit_stream.h"

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;

namespace {

MATCHER_P(EncodedLength, expected_length, "") {
  return arg.length == expected_length;
}

MATCHER_P2(HasEncodedLength, expected_char, expected_length, "") {
  return arg.first == expected_char && arg.second.length == expected_length;
}

void ExpectRoundTrip(std::string_view input) {
  auto tree = HuffmanTree::BuildFromCorpus(input);
  auto code = HuffmanCode::Build(tree);

  BitStream stream;
  code.Encode(input, stream);
  auto inflated = tree.DecodeToString(stream.begin(), stream.end());

  EXPECT_EQ(inflated, input);
}

void ExpectRoundTripWithHuffmanSerialization(std::string_view input) {
  BitStream stream;
  {
    auto tree = HuffmanTree::BuildFromCorpus(input);
    auto code = HuffmanCode::Build(tree);

    tree.Serialize(stream);
    code.Encode(input, stream);
  }

  {
    auto it = stream.begin();
    auto tree = HuffmanTree::Parse(it);
    auto inflated = tree.DecodeToString(it, stream.end());

    EXPECT_EQ(inflated, input);
  }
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

  BitStream compressed;
  code.Encode(input, compressed);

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

  BitStream stream;
  tree.Serialize(stream);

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

}  // namespace
