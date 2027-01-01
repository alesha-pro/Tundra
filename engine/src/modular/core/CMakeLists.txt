# tundra_core: the frozen contracts, the adapter registry, the unified command
# line and the session router of the modular engine. Host C++20 only: it needs no
# GPU toolkit and no other engine library, and it configures on its own:
#   cmake -S engine/src/modular/core -B build && cmake --build build && ctest --test-dir build
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(tundra_core LANGUAGES CXX)
  enable_testing()
  set(_tundra_core_tests_default ON)
elseif(DEFINED STRATA_BUILD_TESTS)
  set(_tundra_core_tests_default ${STRATA_BUILD_TESTS})
else()
  set(_tundra_core_tests_default OFF)
endif()
option(TUNDRA_CORE_BUILD_TESTS "Build core_cli_test" ${_tundra_core_tests_default})
get_filename_component(_tundra_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(NOT TARGET tundra_core)
  add_library(tundra_core STATIC
    execution_config.cpp
    adapter_registry.cpp
    cli_parser.cpp
    session_router.cpp)
  target_compile_features(tundra_core PUBLIC cxx_std_20)
  set_target_properties(tundra_core PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_include_directories(tundra_core PUBLIC "${_tundra_engine_root}/include")
  target_compile_definitions(tundra_core PRIVATE $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>)
  target_compile_options(tundra_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4;/permissive->)
endif()

if(TARGET strata AND TARGET tundra_core)
  target_link_libraries(strata PRIVATE tundra_core)
endif()

if(TUNDRA_CORE_BUILD_TESTS AND NOT TARGET core_cli_test)
  find_package(Threads REQUIRED)
  add_executable(core_cli_test "${_tundra_engine_root}/tests/modular/core_cli_test.cpp")
  target_link_libraries(core_cli_test PRIVATE tundra_core Threads::Threads)
  target_compile_options(core_cli_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4;/permissive->)
  add_test(NAME core_cli_test COMMAND core_cli_test)
  set_tests_properties(core_cli_test PROPERTIES TIMEOUT 60)
  add_executable(additive_cvec_test "${_tundra_engine_root}/tests/modular/additive_cvec_test.cpp")
  target_link_libraries(additive_cvec_test PRIVATE tundra_core Threads::Threads)
  target_compile_options(additive_cvec_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4;/permissive->)
  add_test(NAME additive_cvec_test COMMAND additive_cvec_test)
  set_tests_properties(additive_cvec_test PROPERTIES TIMEOUT 60)
  add_executable(lora_gguf_test "${_tundra_engine_root}/tests/modular/lora_gguf_test.cpp")
  target_link_libraries(lora_gguf_test PRIVATE tundra_core Threads::Threads)
  target_compile_options(lora_gguf_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4;/permissive->)
  add_test(NAME lora_gguf_test COMMAND lora_gguf_test)
  set_tests_properties(lora_gguf_test PROPERTIES TIMEOUT 60)
endif()
