#include <getopt.h>
#include <iostream>
#include <memory>
#include <optional>

#include "src/arithmetic_coder.h"
#include "src/compressor.h"
#include "src/huffman.h"
#include "src/simple_predictor.h"

namespace {

[[nodiscard]] int Usage(char* argv[]) {
  std::cerr << "Usage: " << argv[0]
            << " --(de)?compress -i <input_file> [-o <output_file>] "
               "[--algorithm (arithmetic|huffman)]"
            << std::endl;
  return -1;
}

enum class Mode {
  kCompress,
  kDecompress,
};

enum class Algorithm {
  kArithmetic,
  kHuffman,
};

std::optional<Algorithm> ParseAlgorithm(std::string_view arg) {
  if (arg == "arithmetic") {
    return Algorithm::kArithmetic;
  } else if (arg == "huffman") {
    return Algorithm::kHuffman;
  }
  return std::nullopt;
}

struct Args {
  Mode mode;
  std::string_view input;
  std::optional<std::string_view> output;
  Algorithm algorithm = Algorithm::kArithmetic;
};

std::optional<Args> Parse(int argc, char* argv[]) {
  enum : int {
    kCompress = 1024,
    kDecompress = 1025,
    kInput = 'i',
    kOutput = 'o',
    kAlgorithm = 1026,
  };

  // NOLINTBEGIN(modernize-use-designated-initializers)
  constexpr option kLongOptions[] = {
      {.name = "compress", no_argument, nullptr, .val = kCompress},
      {.name = "decompress", no_argument, nullptr, .val = kDecompress},
      {.name = "input", required_argument, nullptr, .val = kInput},
      {.name = "output", required_argument, nullptr, .val = kOutput},
      {.name = "algorithm", required_argument, nullptr, .val = kAlgorithm},
      {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0}};
  // NOLINTEND(modernize-use-designated-initializers)

  Args args;

  int opt;
  int option_index = 0;
  while ((opt = getopt_long(argc, argv, "i:o:", kLongOptions, &option_index)) !=
         -1) {
    switch (opt) {
      case kCompress:
        args.mode = Mode::kCompress;
        break;
      case kDecompress:
        args.mode = Mode::kDecompress;
        break;
      case kInput:
        args.input = optarg;
        break;
      case kOutput:
        args.output = optarg;
        break;
      case kAlgorithm:
        if (auto algorithm = ParseAlgorithm(optarg)) {
          args.algorithm = *algorithm;
        } else {
          return std::nullopt;
        }
        break;
      default:
        return std::nullopt;
    }
  }

  if (args.input == "") {
    return std::nullopt;
  }

  return args;
}

}  // namespace

int main(int argc, char* argv[]) {
  auto args = Parse(argc, argv);
  if (!args.has_value()) {
    return Usage(argv);
  }

  std::unique_ptr<Compressor> compressor;
  switch (args->algorithm) {
    case Algorithm::kArithmetic:
      compressor = std::make_unique<ArithmeticCoder>(
          std::make_unique<SimplePredictor>());
      break;
    case Algorithm::kHuffman:
      compressor = std::make_unique<Huffman>();
      break;
  }

  absl::Status result;
  switch (args->mode) {
    case Mode::kCompress:
      result = compressor->CompressFile(args->input,
                                        args->output.value_or("archive9.bhm"));
      break;
    case Mode::kDecompress:
      result = compressor->DecompressFile(
          args->input, args->output.value_or("inflated.txt"));
      break;
  }

  if (!result.ok()) {
    std::cerr << result << std::endl;
    return -1;
  }

  return 0;
}
