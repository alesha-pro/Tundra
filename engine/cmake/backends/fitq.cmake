# SPDX-License-Identifier: MIT
# cmake/backends/fitq.cmake - strata_fitq: model-agnostic FITQ 2.0 codec library,
# sharded safetensors container reader/verifier, and FitqRowTable (mmap / O_DIRECT).
#
#   strata_fitq       portable C++20 static library (zero ggml dependency):
#                     - All 15 FITQ 2.0 trellis codes (fq0p5..fq6) + plain8 + int8row + packedrow
#                     - Sylvester Hadamard rotations, block-128 dynamic A8, FP32 reference math
#                     - FITQ 2.0 sharded safetensors container reader & SHA-256 verifier
#                     - Generic FitqRowTable (mmap and O_DIRECT via DirectFile)
#   fitq_codec_test   self-contained host conformance & error-path test (ctest)
set(_strata_fitq_root "${CMAKE_CURRENT_LIST_DIR}/../..")

macro(strata_fitq_layer)
  if(NOT TARGET strata_fitq)
    add_library(strata_fitq STATIC
      ${_strata_fitq_root}/src/quant/fitq_codecs.cpp
      ${_strata_fitq_root}/src/artifact/fitq_reader.cpp
      ${_strata_fitq_root}/src/platform/direct_file.cpp
    )
    target_include_directories(strata_fitq PUBLIC ${_strata_fitq_root}/include)
    target_compile_features(strata_fitq PUBLIC cxx_std_20)
    if(TARGET strata_warnings)
      target_link_libraries(strata_fitq PRIVATE strata_warnings)
    endif()
    find_package(Threads)
    if(Threads_FOUND)
      target_link_libraries(strata_fitq PUBLIC Threads::Threads)
    endif()
  endif()

  if(STRATA_BUILD_TESTS)
    if(NOT TARGET fitq_codec_test)
      add_executable(fitq_codec_test ${_strata_fitq_root}/tests/fitq/fitq_codec_test.cpp)
      target_link_libraries(fitq_codec_test PRIVATE strata_fitq)
      if(TARGET strata_warnings)
        target_link_libraries(fitq_codec_test PRIVATE strata_warnings)
      endif()
      add_test(NAME fitq_codec_test COMMAND fitq_codec_test)
      set_tests_properties(fitq_codec_test PROPERTIES TIMEOUT 120)
    endif()
  endif()
endmacro()
