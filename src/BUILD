cc_binary(
    name = "main",
    srcs = ["main.cc"],
    deps = [
        ":huffman",
    ]
)

cc_library(
    name = "align",
    hdrs = ["align.h"],
    deps = [
        ":util",
        "@abseil-cpp//absl/log:absl_check",
        "@abseil-cpp//absl/numeric:bits",
    ]
)

cc_library(
    name = "bit_stream",
    hdrs = ["bit_stream.h"],
    srcs = ["bit_stream.cc"],
    deps = [
        ":align",
        "@abseil-cpp//absl/log:absl_check",
    ]
)

cc_test(
    name = "bit_stream_test",
    srcs = ["bit_stream_test.cc"],
    deps = [
        ":bit_stream",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ]
)

cc_library(
    name = "compressor",
    hdrs = ["compressor.h"],
    srcs = ["compressor.cc"],
    deps = [
        ":bit_stream",
        ":util",
        "@abseil-cpp//absl/log:absl_check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ]
)

cc_library(
    name = "fixed32",
    hdrs = ["fixed32.h"],
    deps = [
        "@abseil-cpp//absl/log:absl_check",
    ]
)

cc_test(
    name = "fixed32_test",
    srcs = ["fixed32_test.cc"],
    deps = [
        ":fixed32",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ]
)

cc_library(
    name = "huffman",
    hdrs = ["huffman.h"],
    srcs = ["huffman.cc"],
    deps = [
        ":bit_stream",
        ":char",
        ":compressor",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/functional:overload",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
    ]
)

cc_test(
    name = "huffman_test",
    srcs = ["huffman_test.cc"],
    deps = [
        ":bit_stream",
        ":huffman",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ]
)

cc_library(
    name = "char",
    hdrs = ["char.h"],
    srcs = ["char.cc"],
    deps = [
        ":bit_stream",
        "@abseil-cpp//absl/log:absl_check",
    ]
)

cc_library(
    name = "util",
    hdrs = ["util.h"],
    srcs = ["util.cc"],
    deps = [
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ]
)
