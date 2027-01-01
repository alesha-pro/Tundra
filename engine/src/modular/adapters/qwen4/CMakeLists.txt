# SPDX-License-Identifier: MIT
get_filename_component(qwen4_engine "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.22)
  project(tundra_qwen4 LANGUAGES CXX)
  enable_testing()
endif()

add_library(tundra_adapter_qwen4 STATIC qwen4_adapter.cpp qwen4_tp_shard_plan.cpp
            "${qwen4_engine}/src/q4lite/q4_modular_session.cpp")
target_compile_features(tundra_adapter_qwen4 PUBLIC cxx_std_20)
target_include_directories(tundra_adapter_qwen4 PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" "${qwen4_engine}/include")
if(TARGET tundra_plugins AND EXISTS "${qwen4_engine}/include/tundra/plugins/hook_chain.hpp")
  target_compile_definitions(tundra_adapter_qwen4 PUBLIC TUNDRA_QWEN4_HOOKS=1)
  target_link_libraries(tundra_adapter_qwen4 PUBLIC tundra_plugins)
  if(TUNDRA_MODULAR_CUDA AND TARGET tundra_experts AND TARGET tundra_parallel
     AND EXISTS "${qwen4_engine}/include/tundra/experts/tiered_expert_store.hpp"
     AND EXISTS "${qwen4_engine}/include/tundra/parallel/ep_dispatch.cuh")
    target_compile_definitions(tundra_adapter_qwen4 PUBLIC TUNDRA_QWEN4_GPU_RUNTIME=1)
    target_link_libraries(tundra_adapter_qwen4 PUBLIC tundra_experts tundra_parallel CUDA::cudart)
    if(TARGET tundra_gpu_plugins AND EXISTS "${qwen4_engine}/include/tundra/gpu_plugins/expert_predictor_gpu.hpp")
      target_compile_definitions(tundra_adapter_qwen4 PUBLIC TUNDRA_QWEN4_GPU_PLUGINS=1)
      target_link_libraries(tundra_adapter_qwen4 PUBLIC tundra_gpu_plugins)
    endif()
  endif()
endif()
if(TARGET tundra_core)
  target_link_libraries(tundra_adapter_qwen4 PUBLIC tundra_core)
  if(EXISTS "${qwen4_engine}/include/tundra/core/adapter_registry.hpp")
    target_compile_definitions(tundra_adapter_qwen4 PRIVATE TUNDRA_QWEN4_REGISTRY)
    # Both GGUF geometries share the original generate.cpp, not q36_main.
    # Only wrap its host entry when the modular build and its parser exist.
    if(TARGET strata AND TUNDRA_MODULAR_CUDA AND STRATA_GEOMETRY MATCHES "^(q4_lite|flash_next)$")
      set_property(SOURCE "${qwen4_engine}/src/program/generate.cpp" TARGET_DIRECTORY strata
                   APPEND PROPERTY COMPILE_DEFINITIONS main=tundra_qwen4_native_main)
      target_sources(strata PRIVATE "${qwen4_engine}/src/q4lite/q4_modular_entry.cpp")
      target_link_libraries(strata PRIVATE tundra_adapter_qwen4)
    endif()
  endif()
endif()
if(COMMAND tundra_modular_test AND TUNDRA_MODULAR_TESTS)
  tundra_modular_test(adapter_qwen4_test SOURCES adapter_qwen4_test.cpp LIBS tundra_adapter_qwen4)
  if(TUNDRA_MODULAR_CUDA AND TARGET strata_kernels AND STRATA_GEOMETRY MATCHES "^(q4_lite|flash_next)$")
    tundra_modular_test(kv_type_test SOURCES "${qwen4_engine}/tests/core/kv_type_test.cpp")
    tundra_modular_test(kv_paged_codec_test GPU SOURCES "${qwen4_engine}/tests/core/kv_paged_codec_test.cpp"
                        LIBS strata_kernels CUDA::cudart)
  endif()
elseif(COMMAND tundra_modular_test)
  add_executable(adapter_qwen4_test EXCLUDE_FROM_ALL "${qwen4_engine}/tests/modular/adapter_qwen4_test.cpp")
  target_link_libraries(adapter_qwen4_test PRIVATE tundra_adapter_qwen4)
else()
  add_executable(adapter_qwen4_test "${qwen4_engine}/tests/modular/adapter_qwen4_test.cpp")
  target_link_libraries(adapter_qwen4_test PRIVATE tundra_adapter_qwen4)
  add_test(NAME adapter_qwen4_test COMMAND adapter_qwen4_test)
endif()

if(TUNDRA_MODULAR_CUDA AND STRATA_GEOMETRY STREQUAL "q4_lite"
    AND TARGET strata_kernels_cpu AND TARGET strata_kernels AND TARGET strata_pf_own)
  target_compile_definitions(tundra_adapter_qwen4 PRIVATE TUNDRA_FROST_RUNNER)
  if(TARGET strata)
    set_property(SOURCE "${qwen4_engine}/src/q4lite/q4_modular_entry.cpp" TARGET_DIRECTORY strata
                 APPEND PROPERTY COMPILE_DEFINITIONS TUNDRA_FROST_RUNNER)
  endif()
  # Keep the native ABI. As for the entry point above, name the original
  # implementations locally, then delegate every ordinary type unchanged.
  function(qwen4_frost_dispatch target source adapter)
    foreach(symbol IN LISTS ARGN)
      set_property(SOURCE "${qwen4_engine}/src/${source}" TARGET_DIRECTORY ${target}
                   APPEND PROPERTY COMPILE_DEFINITIONS "${symbol}=stock_${symbol}")
    endforeach()
    target_sources(${target} PRIVATE "${qwen4_engine}/src/q4_lite/${adapter}")
  endfunction()
  qwen4_frost_dispatch(strata_kernels_cpu kernels/cpu/native_expert.cpp frost_cpu.cpp
    native_fmt native_fmt_asym native_gu_rows native_down_rows native_gu_rows_invariant native_down_rows_invariant)
  qwen4_frost_dispatch(strata_kernels kernels/cuda/iq_kernels.cu frost_decode.cu
    native_expert_supported native_expert_layout native_expert_grouped iq_row_bytes)
  qwen4_frost_dispatch(strata_pf_own prefill/moe_fused_iq.cu frost_prompt.cu
    native_supported experts_native)
endif()

if(COMMAND tundra_modular_test AND TUNDRA_MODULAR_TESTS)
  tundra_modular_test(frost_host_test SOURCES frost_host_test.cpp LIBS tundra_adapter_qwen4)
  if(TUNDRA_MODULAR_CUDA AND STRATA_GEOMETRY STREQUAL "q4_lite")
    tundra_modular_test(frost_gpu_test GPU SOURCES frost_gpu_test.cu LIBS CUDA::cudart)
  endif()
endif()
