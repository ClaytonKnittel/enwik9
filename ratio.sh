#!/usr/bin/env sh
set -eu

TARGET="$(rustc --print host-tuple)"
BIN="./target/$TARGET/release/enwik9"
ARCHIVE="data/archive9.bhm"
OUT="data/inflated.txt"
ENWIK9="data/enwik9"

# Build the compression binary
cargo +nightly build --release -p enwik9 --bin enwik9 --target=$TARGET --config minsize.toml

if [ "$#" -eq 1 ] && [ "$1" = "--short" ]; then
  ENWIK9="data/enwik9-short"
elif [ "$#" -eq 1 ] && [ "$1" = "--medium" ]; then
  ENWIK9="data/enwik9-medium"
elif [ "$#" -eq 2 ] && [ "$1" = "--input" ]; then
  ENWIK9="$2"
elif [ "$#" -ne 0 ]; then
  echo "Usage: $0 [--short|--input <input.txt>]"
  exit -1
fi

time_cmd() {
  label="$1"
  shift

  start_ns=$(python3 -c 'import time; print(time.perf_counter_ns())')
  $label "$@"
  result=$?
  end_ns=$(python3 -c 'import time; print(time.perf_counter_ns())')
  elapsed=$(awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { printf "%.4f", (e - s) / 1e9 }')
  printf "%s time: %.4fs\n" "$label" "$elapsed"

  return "$result"
}

# Run compression and decompression
echo "Compressing $ENWIK9 to $ARCHIVE"
time_cmd "$BIN" --compress "$ENWIK9" "$ARCHIVE"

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

echo "enwik9 size:       $enwik9_size bytes"
echo "executable size:   $exe_size bytes"
echo "archive size:      $archive_size bytes"
echo "Compression ratio: $ratio"

echo ""
echo "Inflating $ARCHIVE to $OUT"
time_cmd "$BIN" --decompress "$ARCHIVE" "$OUT"

# Verify decompressed output matches expected output
if ! cmp -s "$OUT" "$ENWIK9"; then
  echo "Error: '$OUT' and '$ENWIK9' are not identical." >&2
  exit 1
fi

echo "Success: '$OUT' matches '$ENWIK9'."
