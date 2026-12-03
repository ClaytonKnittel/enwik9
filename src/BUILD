cc_binary(
    name = "main",
    srcs = ["main.cc"],
    deps = [
        ":arithmetic_coder",
        ":compressor",
        ":huffman",
        ":simple_predictor",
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
    name = "arithmetic_coder",
    hdrs = ["arithmetic_coder.h"],
    srcs = ["arithmetic_coder.cc"],
    deps = [
        ":bit_stream",
        ":compressor",
        ":distribution",
        ":fixed32",
        ":prediction_model",
        ":token",
        "@abseil-cpp//absl/status:statusor",
    ]
)

cc_test(
    name = "arithmetic_coder_test",
    srcs = ["arithmetic_coder_test.cc"],
    deps = [
        ":arithmetic_coder",
        ":bit_stream",
        ":distribution",
        ":fixed32",
        ":prediction_model",
        ":simple_predictor",
        ":test_util",
        ":token",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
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
    name = "distribution",
    hdrs = ["distribution.h"],
    srcs = ["distribution.cc"],
    deps = [
        ":fixed32",
        ":libdivide",
        ":token",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/types:span",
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
        ":test_util",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ]
)

cc_library(
    name = "libdivide",
    hdrs = ["libdivide.h"],
)

cc_library(
    name = "prediction_model",
    hdrs = ["prediction_model.h"],
    deps = [
        ":distribution",
        ":token",
    ]
)

cc_library(
    name = "simple_predictor",
    hdrs = ["simple_predictor.h"],
    deps = [
        ":distribution",
        ":prediction_model",
        ":token",
    ]
)

cc_library(
    name = "test_util",
    hdrs = ["test_util.h"],
    testonly = 1,
    deps = [
        ":bit_stream",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ]
)

cc_library(
    name = "token",
    hdrs = ["token.h"],
    srcs = ["token.cc"],
    deps = [
        "@abseil-cpp//absl/log:absl_check",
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
