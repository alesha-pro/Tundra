# SPDX-License-Identifier: MIT
# cmake/backends/fitq.cmake - strata_fitq: model-agnostic FITQ 2.0 (primary) and deprecated FITQ 1.0
# weight container reader, codec library, row-table reader, and CUDA execution kernels.
#
#   strata_fitq             portable C++20 static library (no ggml dependency):
#                           - FITQ 2.0 sharded safetensors container reader & verifier
#                           - All 15 FITQ 2.0 codes (fq0p5..fq6) + plain8 + int8row + packedrow
#                           - Generic FitqRowTable (mmap and O_DIRECT via DirectFile)
#                           - Optional deprecated FITQ 1.0 (.fitq v1 + t2..t6) behind TUNDRA_FITQ_V1
#                           - With native CUDA enabled: compiles src/kernels/cuda/fitq/*.cu and
#                             defines STRATA_FITQ_HAVE_CUDA=1
#   fitq_codec_test         host conformance test (ctest)
#   fitq_cuda_parity_test   CUDA parity test across all codes (ctest; exits 77 if no GPU)
#
# Call strata_fitq_layer() from CMakeLists.txt after the CUDA toolchain is configured.
set(_strata_fitq_root "${CMAKE_CURRENT_LIST_DIR}/../..")
option(TUNDRA_FITQ_V1 "Deprecated FITQ 1.0 (.fitq container v1 and legacy t2..t6 codecs) support" ON)

macro(strata_fitq_layer)
  if(NOT TARGET strata_fitq)
    set(_strata_fitq_srcs
      ${_strata_fitq_root}/src/quant/fitq_codecs.cpp
      ${_strata_fitq_root}/src/artifact/fitq_reader.cpp
      ${_strata_fitq_root}/src/platform/direct_file.cpp
    )
    if(TUNDRA_FITQ_V1)
      list(APPEND _strata_fitq_srcs
        ${_strata_fitq_root}/src/quant/fitq_v1_deprecated.cpp
        ${_strata_fitq_root}/src/artifact/fitq_v1_deprecated.cpp
      )
    endif()

    add_library(strata_fitq STATIC ${_strata_fitq_srcs})
    target_include_directories(strata_fitq PUBLIC ${_strata_fitq_root}/include)
    target_compile_features(strata_fitq PUBLIC cxx_std_20)
    if(TUNDRA_FITQ_V1)
      target_compile_definitions(strata_fitq PUBLIC TUNDRA_FITQ_V1=1)
    endif()
    if(TARGET strata_warnings)
      target_link_libraries(strata_fitq PRIVATE strata_warnings)
    endif()
    find_package(Threads)
    if(Threads_FOUND)
      target_link_libraries(strata_fitq PUBLIC Threads::Threads)
    endif()

    set(_strata_fitq_cuda OFF)
    if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906 AND CMAKE_CUDA_COMPILER)
      if(NOT TARGET CUDA::cudart)
        find_package(CUDAToolkit QUIET)
      endif()
      if(TARGET CUDA::cudart AND TARGET CUDA::cublas)
        set(_strata_fitq_cuda ON)
      endif()
    endif()

    if(_strata_fitq_cuda)
      set(_strata_fitq_cu_srcs
        ${_strata_fitq_root}/src/kernels/cuda/fitq/fitq_rot_cuda.cu
        ${_strata_fitq_root}/src/kernels/cuda/fitq/fitq_dequant_cuda.cu
        ${_strata_fitq_root}/src/kernels/cuda/fitq/fitq_linear_cuda.cu
        ${_strata_fitq_root}/src/kernels/cuda/fitq/fitq_moe_cuda.cu
      )
      target_sources(strata_fitq PRIVATE ${_strata_fitq_cu_srcs})
      set_source_files_properties(${_strata_fitq_cu_srcs} PROPERTIES LANGUAGE CUDA)
      set_target_properties(strata_fitq PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
      target_compile_definitions(strata_fitq PUBLIC STRATA_FITQ_HAVE_CUDA=1)
      target_link_libraries(strata_fitq PUBLIC CUDA::cudart CUDA::cublas)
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

    if(_strata_fitq_cuda AND NOT TARGET fitq_cuda_parity_test)
      add_executable(fitq_cuda_parity_test ${_strata_fitq_root}/tests/fitq/fitq_cuda_parity_test.cu)
      set_source_files_properties(${_strata_fitq_root}/tests/fitq/fitq_cuda_parity_test.cu PROPERTIES LANGUAGE CUDA)
      set_target_properties(fitq_cuda_parity_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
      target_link_libraries(fitq_cuda_parity_test PRIVATE strata_fitq)
      add_test(NAME fitq_cuda_parity_test COMMAND fitq_cuda_parity_test)
      set_tests_properties(fitq_cuda_parity_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    endif()
  endif()
endmacro()
