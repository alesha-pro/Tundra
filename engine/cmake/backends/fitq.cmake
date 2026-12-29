# SPDX-License-Identifier: MIT
# cmake/backends/fitq.cmake - strata_fitq: model-agnostic FITQ 2.0 codec library,
# sharded safetensors container reader/verifier, FitqRowTable, and CUDA execution kernels.
#
#   strata_fitq             portable C++20 static library (zero ggml dependency):
#                           - All 15 FITQ 2.0 trellis codes (fq0p5..fq6) + plain8 + int8row + packedrow
#                           - Sylvester Hadamard rotations, block-128 dynamic A8, FP32 reference math
#                           - FITQ 2.0 sharded safetensors container reader & SHA-256 verifier
#                           - Generic FitqRowTable (mmap and O_DIRECT via DirectFile)
#                           - With native CUDA enabled: compiles src/kernels/cuda/fitq/*.cu, defines
#                             STRATA_FITQ_HAVE_CUDA=1, and joins SpillGate under Ampere profiles
#   fitq_codec_test         self-contained host conformance & error-path test (ctest)
#   fitq_cuda_parity_test   CUDA parity test across all FITQ 2.0 codes & MoE (ctest; exits 77 if no GPU)
set(_strata_fitq_root "${CMAKE_CURRENT_LIST_DIR}/../..")

function(_strata_fitq_spill_gate_finish)
  if(NOT TARGET ampere-products OR NOT TARGET strata_fitq)
    return()
  endif()
  get_target_property(_fitq_cuda_defs strata_fitq INTERFACE_COMPILE_DEFINITIONS)
  if(NOT _fitq_cuda_defs OR NOT "STRATA_FITQ_HAVE_CUDA=1" IN_LIST _fitq_cuda_defs)
    return()
  endif()
  # SpillGate audits the Ninja closure of ampere-products. Attach strata_fitq so every
  # FITQ 2.0 CUDA kernel is verified for zero register spills even before engine wiring.
  add_dependencies(ampere-products strata_fitq)
  if(TARGET SpillGate)
    get_target_property(_fitq_archs strata_fitq CUDA_ARCHITECTURES)
    get_target_property(_fitq_launcher strata_fitq CUDA_COMPILER_LAUNCHER)
    if(NOT "${_fitq_archs}" STREQUAL "${CMAKE_CUDA_ARCHITECTURES}")
      message(FATAL_ERROR "strata_fitq sets CUDA_ARCHITECTURES='${_fitq_archs}', ${AMPERE_PROFILE} pins '${CMAKE_CUDA_ARCHITECTURES}'")
    endif()
    if(NOT "${_fitq_launcher}" MATCHES "capture\\.py")
      message(FATAL_ERROR "strata_fitq drops the ptxas receipt launcher, SpillGate cannot audit its objects")
    endif()
  endif()
endfunction()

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
      cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _strata_fitq_spill_gate_finish)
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
