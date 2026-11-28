#!/usr/bin/env sh
set -eu

BIN="./bazel-bin/src/main"
ARCHIVE="data/archive9.bhm"
OUT="data/inflated.txt"
ENWIK9="data/enwik9"

# Build the compression binary
bazel build --config=minsize //src:main

# Run compression and decompression
"$BIN" --compress "$ENWIK9" "$ARCHIVE"
"$BIN" --decompress "$ARCHIVE" "$OUT"

# Verify decompressed output matches expected output
if ! cmp -s "$OUT" "$ENWIK9"; then
  echo "Error: '$OUT' and '$ENWIK9' are not identical." >&2
  exit 1
fi

file_size_bytes() {
  if stat -c %s "$1" >/dev/null 2>&1; then
    stat -c %s "$1"
  else
    stat -f %z "$1"
  fi
}

enwik9_size=$(file_size_bytes "$ENWIK9")
exe_size=$(file_size_bytes "$BIN")
archive_size=$(file_size_bytes "$ARCHIVE")
denominator=$((2 * exe_size + archive_size))

ratio=$(awk -v num="$enwik9_size" -v den="$denominator" 'BEGIN { printf "%.4f", num / den }')

echo "Success: '$OUT_FILE' matches '$EXPECTED_FILE'."
echo "enwik9 size:       $enwik9_size bytes"
echo "executable size:   $exe_size bytes"
echo "archive size:      $archive_size bytes"
echo "Compression ratio: $ratio"