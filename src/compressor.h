#pragma once

#include <string_view>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

#include "src/bit_stream.h"

class Compressor {
 public:
  virtual ~Compressor() = default;

  absl::Status CompressFile(std::string_view input, std::string_view output);

  absl::Status DecompressFile(std::string_view input, std::string_view output);

 protected:
  virtual absl::StatusOr<std::unique_ptr<BitOStream>> Compress(
      std::string input) = 0;

  virtual absl::StatusOr<std::string> Decompress(const BitStream&) = 0;
};
