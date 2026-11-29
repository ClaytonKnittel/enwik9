#include "src/bit_stream.h"

#include <bit>
#include <numbers>
#include <string>
#include <tuple>

#include "absl/strings/str_cat.h"
#include "gtest/gtest.h"

namespace {

enum class Mode {
  kBit,
  kByte,
  kU32,
};

std::string to_string(const Mode& m) {
  switch (m) {
    case Mode::kBit:
      return "Bit";
    case Mode::kByte:
      return "Byte";
    case Mode::kU32:
      return "U32";
  }
}

struct BitStreamArgs {
  using TupleT = std::tuple<uint32_t, uint32_t, uint32_t, Mode>;

  uint32_t n_bits;
  uint32_t write_offset;
  uint32_t read_offset;
  Mode mode;

  explicit BitStreamArgs(TupleT t)
      : n_bits(std::get<0>(t)),
        write_offset(std::get<1>(t)),
        read_offset(std::get<2>(t)),
        mode(std::get<3>(t)) {}
};

class BitStreamTest : public ::testing::TestWithParam<BitStreamArgs> {
  void SetUp() override {}

  static uint32_t n_bits() {
    return GetParam().n_bits;
  }

  static uint32_t write_offset() {
    return GetParam().write_offset;
  }

  static uint32_t read_offset() {
    return GetParam().read_offset;
  }

  static Mode mode() {
    return GetParam().mode;
  }

  static uint32_t width() {
    switch (mode()) {
      case Mode::kBit:
        return 1;
      case Mode::kByte:
        return 8;
      case Mode::kU32:
        return 32;
    }
  }

 public:
  static void Fill(BitOStream& stream) {
    auto pi = std::bit_cast<uint64_t>(std::numbers::pi);
    uint32_t i = 0;

    for (; i < std::min(write_offset(), n_bits()); ++i) {
      bool bit = static_cast<bool>((pi >> (i % 64)) & 0x1);
      stream.Put(bit);
    }

    for (; i + width() - 1 < n_bits(); i += width()) {
      uint32_t mask = (uint64_t{1} << width()) - 1;
      uint32_t bits = std::rotr(pi, (i % 64)) & mask;
      switch (mode()) {
        case Mode::kBit:
          stream.Put(static_cast<bool>(bits));
          break;
        case Mode::kByte:
          stream.Put(static_cast<uint8_t>(bits));
          break;
        case Mode::kU32:
          stream.Put(bits);
          break;
      }
    }

    for (; i < n_bits(); ++i) {
      bool bit = static_cast<bool>((pi >> (i % 64)) & 0x1);
      stream.Put(bit);
    }
  }

  static void ExpectReadsPi(const BitStream& stream) {
    auto it = stream.begin();

    auto pi = std::bit_cast<uint64_t>(std::numbers::pi);
    uint32_t i = 0;

    for (; i < std::min(read_offset(), n_bits()); ++i) {
      bool expected = static_cast<bool>((pi >> (i % 64)) & 0x1);
      EXPECT_EQ(*it++, expected);
    }

    for (; i + width() - 1 < n_bits(); i += width()) {
      uint32_t mask = (uint64_t{1} << width()) - 1;
      uint32_t expected_bits = std::rotr(pi, (i % 64)) & mask;
      switch (mode()) {
        case Mode::kBit:
          EXPECT_EQ(*it++, static_cast<bool>(expected_bits));
          break;
        case Mode::kByte:
          EXPECT_EQ(it.Read8(), static_cast<uint8_t>(expected_bits));
          break;
        case Mode::kU32:
          EXPECT_EQ(it.Read32(), static_cast<uint32_t>(expected_bits));
          break;
      }
    }

    for (; i < n_bits(); ++i) {
      bool expected = static_cast<bool>((pi >> (i % 64)) & 0x1);
      EXPECT_EQ(*it++, expected);
    }

    EXPECT_EQ(it, stream.end());
  }
};

INSTANTIATE_TEST_SUITE_P(
    BitStreamCombinations, BitStreamTest,
    testing::ConvertGenerator<BitStreamArgs::TupleT>(
        testing::Combine(testing::Values(0u, 1u, 7u, 8u, 31u, 32u, 33u, 64u,
                                         128u, 196u, 256u, 512u),
                         testing::Values(0u, 1u, 7u, 8u, 31u, 32u, 33u, 63u),
                         testing::Values(0u, 1u, 7u, 8u, 31u, 32u, 33u, 63u),
                         testing::Values(Mode::kBit, Mode::kByte, Mode::kU32))),
    [](const testing::TestParamInfo<BitStreamArgs>& info) {
      using std::to_string;
      return absl::StrCat(to_string(info.param.mode), "_",
                          to_string(info.param.n_bits), "_",
                          to_string(info.param.write_offset), "_",
                          to_string(info.param.read_offset));
    });

TEST_P(BitStreamTest, Simple) {
  BitOStream out;
  Fill(out);

  BitStream stream = std::move(out).Finalize();
  ExpectReadsPi(stream);
}

}  // namespace
