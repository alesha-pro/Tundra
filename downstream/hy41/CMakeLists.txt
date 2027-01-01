# Keep the direct 42-layer engine separate from the upstream pack runtime.
if(NOT MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=tundra/hy41>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=tundra/hy41>")
endif()
include_directories(BEFORE include "${CMAKE_SOURCE_DIR}/include")
# Strata's own prompt GEMM for the Hy4 GGUF engine (clean-room; no ggml, no llama.cpp kernels).
add_library(tundra_hy41_own STATIC src/hy4flash_gguf/pgemm/prompt_gemm.cu src/hy4flash_gguf/pgemm/dense_gemm.cu src/hy4flash_gguf/own/rms_norm.cu src/hy4flash_gguf/own/router.cu
    src/hy4flash_gguf/own/decode_mv.cu src/hy4flash_gguf/own/decode_misc.cu
    src/hy4flash_gguf/own/fused_glue.cu src/hy4flash_gguf/profile.cpp)
target_include_directories(tundra_hy41_own PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(tundra_hy41_own PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_include_directories(tundra_hy41_own PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(tundra_hy41_own PUBLIC CUDA::cudart CUDA::cublas tundra_parallel)
add_library(tundra_hy41_cpu STATIC
    src/hy4flash_gguf/host_memory.cpp src/hy4flash_gguf/cpu/expert_layout.cpp
    src/hy4flash_gguf/cpu/native_expert.cpp src/hy4flash_gguf/cpu/own_rows.cpp src/hy4flash_gguf/cpu/pool.cpp)
# Strata's own CPU row kernels (cpu/own_rows.hpp): no ggml. The float sequence of every tier is the same fixed one (32 lane partials, explicit fused multiply-adds, the GPU decode kernels butterfly) with
# no fused multiply-add, so contraction is off for every file of the row kernels (and the glue that does the SwiGLU).
target_include_directories(tundra_hy41_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
if(NOT MSVC)
  set_source_files_properties(src/hy4flash_gguf/cpu/own_rows.cpp src/hy4flash_gguf/cpu/native_expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(STRATA_CPU_X86)
  target_compile_definitions(tundra_hy41_cpu PUBLIC STRATA_OWN_ROWS_X86=1)
  target_sources(tundra_hy41_cpu PRIVATE src/hy4flash_gguf/cpu/own_rows_avx2.cpp src/hy4flash_gguf/cpu/own_rows_vnni.cpp)
  if(MSVC)
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_vnni.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mf16c;-mfma;-mavx512f;-mavx512vl;-mavx512bw;-mavx512dq;-mavx512vnni;-ffp-contract=off")
  endif()
endif()
target_link_libraries(tundra_hy41_cpu PUBLIC strata_kernels_cpu)
add_library(tundra_hy41 STATIC src/hy4flash_gguf/cpu_experts.cpp src/hy4flash_gguf/engine.cpp src/hy4flash_gguf/geometry.cpp src/hy4flash_gguf/ihc.cu
                                  src/hy4flash_gguf/engram.cpp src/hy4flash_gguf/attention.cu
                                  src/hy4flash_gguf/engram_layer.cu src/hy4flash_gguf/mat.cu src/hy4flash_gguf/head.cu
                                  src/hy4flash_gguf/engram_io.cpp
                                  src/hy4flash_gguf/engram_provider.cpp src/hy4flash_gguf/engram_unpack.cpp
                                  src/hy4flash_gguf/prefill_copy.cpp
                                  src/hy4flash_gguf/forward.cu src/hy4flash_gguf/kv_cache.cu
                                  src/hy4flash_gguf/prefill_moe.cu src/hy4flash_gguf/indexer.cu
                                  src/hy4flash_gguf/sampler.cpp src/hy4flash_gguf/conversation_cache.cpp src/hy4flash_gguf/serve.cpp src/hy4flash_gguf/mtp.cu
                                  src/hy4flash_gguf/dfly.cu src/hy4flash_gguf/dfly_loop.cpp src/hy4flash_gguf/dfly_policy.cpp
                                  src/moe/expert_predictor.cu)
set(STRATA_HY41_SM86_MOE ON)
if(STRATA_HY41_SM86_MOE)
  target_sources(tundra_hy41_own PRIVATE src/hy4flash_gguf/own/hy41_moe.cu)
  target_sources(tundra_hy41 PRIVATE src/hy4flash_gguf/own/hy41_hybrid.cu)
  target_compile_definitions(tundra_hy41_cpu PRIVATE STRATA_HY41_SM86_MOE=1)
  target_compile_definitions(tundra_hy41 PRIVATE STRATA_HY41_SM86_MOE=1)
endif()
target_include_directories(tundra_hy41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                           PRIVATE ${_strata_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/moe)
target_link_libraries(tundra_hy41 PUBLIC strata_engine PRIVATE tundra_hy41_cpu tundra_hy41_own strata_warnings
                      ${_strata_gpu_runtime_target})
target_link_libraries(strata PRIVATE tundra_hy41)
target_sources(tundra_hy41 PRIVATE src/hy4flash_gguf/smart_cache.cu src/mla_latent_attn.cu)
target_include_directories(tundra_hy41 PRIVATE "${CMAKE_SOURCE_DIR}/src")

target_sources(tundra_hy41 PRIVATE src/hy4flash_gguf/peer_team.cu
  src/hy4flash_gguf/gpu_sampler.cu)
# CUDA 12.8 spills in CUB's FP32 radix downsweep on GA100 at the default
# register usage level (5). Keep the adjustment local to the sampler.
if("80-real" IN_LIST CMAKE_CUDA_ARCHITECTURES AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  set_property(SOURCE src/hy4flash_gguf/gpu_sampler.cu APPEND PROPERTY
               COMPILE_OPTIONS "-Xptxas=--register-usage-level=4")
endif()
target_compile_definitions(tundra_hy41 PRIVATE STRATA_HY4_FLASH_VISION=1 STRATA_HY4_FLASH_GPU_SAMPLER=1)
target_link_libraries(tundra_hy41 PRIVATE CUDA::cublas strata_hy4_flash)
target_link_libraries(${_strata_hy4_standalone_target} PRIVATE tundra_hy41)
foreach(program strata ${_strata_hy4_standalone_target})
  target_compile_definitions(${program} PRIVATE TUNDRA_HAVE_HY41=1)
endforeach()
if(STRATA_BUILD_TESTS)
  add_executable(direct_kv_type_test tests/hy4flash_gguf/kv_type_test.cpp)
  target_include_directories(direct_kv_type_test PRIVATE src/hy4flash_gguf)
  target_link_libraries(direct_kv_type_test PRIVATE tundra_core)
  add_executable(direct_kv_codec_test tests/hy4flash_gguf/kv_codec_test.cpp)
  target_link_libraries(direct_kv_codec_test PRIVATE CUDA::toolkit)
  add_test(NAME direct_kv_type_test COMMAND direct_kv_type_test)
  add_test(NAME direct_kv_codec_test COMMAND direct_kv_codec_test)
  add_test(NAME direct_kv_cli_exit COMMAND "${CMAKE_COMMAND}"
    "-DRUNNER=$<TARGET_FILE:${_strata_hy4_standalone_target}>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/kv_cli_exit.cmake")
  foreach(test hy41_cvec_test.cu peer_plan_test.cpp dfly_tree_test.cpp engram_provider_test.cpp hy4_256k_swa_dsa_test.cu
               hy41_tp_prompt_test.cu hy41_prompt_swa_test.cu session_test.cpp kv_numeric_test.cu)
    get_filename_component(name "${test}" NAME_WE)
    add_executable(direct_${name} EXCLUDE_FROM_ALL tests/hy4flash_gguf/${test})
    target_include_directories(direct_${name} PRIVATE src/hy4flash_gguf)
    target_compile_options(direct_${name} PRIVATE -UNDEBUG)
    target_compile_definitions(direct_${name} PRIVATE STRATA_HY41_SM86_MOE=1)
    target_link_libraries(direct_${name} PRIVATE tundra_hy41 tundra_hy41_own CUDA::cudart)
  endforeach()
  foreach(test hy41_gsq_rco_cpu_test.cpp hy41_gsq_rco_gpu_test.cu)
    get_filename_component(name "${test}" NAME_WE)
    add_executable(direct_${name} tests/hy4flash_gguf/${test})
    target_include_directories(direct_${name} PRIVATE src/hy4flash_gguf)
    target_compile_options(direct_${name} PRIVATE -UNDEBUG)
    target_compile_definitions(direct_${name} PRIVATE STRATA_HY41_SM86_MOE=1)
    target_link_libraries(direct_${name} PRIVATE tundra_hy41 tundra_hy41_own CUDA::cudart)
    add_test(NAME direct_${name} COMMAND direct_${name})
  endforeach()
endif()
