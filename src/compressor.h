#pragma once

#include <string_view>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

#include "src/bit_stream.h"
#include "src/util.h"

class Compressor {
 public:
  virtual ~Compressor() = default;

  absl::Status CompressFile(std::string_view input, std::string_view output);

  absl::Status DecompressFile(std::string_view input, std::string_view output);

  absl::StatusOr<BitStream> Compress(std::string input) {
    ASSIGN_OR_RETURN(BitOStream stream, CompressImpl(std::move(input)));
    return std::move(stream).Finalize();
  }

  virtual absl::StatusOr<std::string> Decompress(const BitStream&) = 0;

 protected:
  virtual absl::StatusOr<BitOStream> CompressImpl(std::string input) = 0;
};
