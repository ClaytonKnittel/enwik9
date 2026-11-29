#include "src/compressor.h"

#include <filesystem>
#include <fstream>
#include <sstream>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"

#include "src/bit_stream.h"
#include "src/util.h"

namespace {

absl::StatusOr<std::string> ReadToString(std::string_view file_path) {
  std::filesystem::path path = file_path;
  std::ifstream file(path);
  if (!file) {
    return absl::NotFoundError(
        absl::StrCat("File \"", file_path, "\" not found"));
  }

  std::ostringstream str;
  str << file.rdbuf();
  return std::move(str).str();
}

absl::StatusOr<BitStream> ReadToBitStream(std::string_view file_path) {
  std::filesystem::path path = file_path;
  std::ifstream file(path);
  if (!file) {
    return absl::NotFoundError(
        absl::StrCat("File \"", file_path, "\" not found"));
  }

  return BitStream::BuildFromIstream(file);
}

absl::Status WriteToFile(absl::string_view text, std::string_view file_path) {
  std::filesystem::path path = file_path;
  std::ofstream file(path);
  if (!file) {
    return absl::AlreadyExistsError(
        absl::StrCat("Failed to open file \"", file_path, "\" for writing"));
  }

  ABSL_CHECK(file << text);
  return absl::OkStatus();
}

absl::Status WriteToFile(const BitStream& stream, std::string_view file_path) {
  std::filesystem::path path = file_path;
  std::ofstream file(path);
  if (!file) {
    return absl::AlreadyExistsError(
        absl::StrCat("Failed to open file \"", file_path, "\" for writing"));
  }

  ABSL_CHECK(stream.WriteToOstream(file));
  return absl::OkStatus();
}

}  // namespace

absl::Status Compressor::CompressFile(std::string_view input,
                                      std::string_view output) {
  ASSIGN_OR_RETURN(std::string file_contents, ReadToString(input));
  ASSIGN_OR_RETURN(std::unique_ptr<BitOStream> compressed_text,
                   Compress(std::move(file_contents)));
  BitStream stream = std::move(*compressed_text).Finalize();
  return WriteToFile(stream, output);
}

absl::Status Compressor::DecompressFile(std::string_view input,
                                        std::string_view output) {
  ASSIGN_OR_RETURN(BitStream stream, ReadToBitStream(input));
  ASSIGN_OR_RETURN(std::string inflated, Decompress(stream));
  return WriteToFile(inflated, output);
}
