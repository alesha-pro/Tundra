"""Configure and build the modular target graph around small stand-in subsystems.

The graph must work with no subsystem at all and with any subset of them.
A host compiler is enough. The Ampere product and gate targets are stand-ins.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "engine/cmake/ModularTundra.cmake"
NAMES = ("core", "plugins", "parallel", "experts", "gpu_plugins",
         "adapter_hy41", "adapter_qwen4", "adapter_glimmer_nano", "adapter_inkling_dsv41")


def cmake_version():
    if not shutil.which("cmake") or not shutil.which("ninja"):
        return (0, 0)
    found = re.search(r"(\d+)\.(\d+)", subprocess.check_output(["cmake", "--version"], text=True))
    return int(found[1]), int(found[2])


VERSION = cmake_version()
pytestmark = pytest.mark.skipif(VERSION < (3, 24), reason="needs CMake 3.24 or newer and Ninja")

TOP = """cmake_minimum_required(VERSION 3.24)
project(strata LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(STRATA_BUILD_TESTS "" ON)
option(FAKE_AMPERE "" OFF)
if(STRATA_BUILD_TESTS)
  enable_testing()
endif()
if(FAKE_AMPERE)
  # The Ampere profile creates its product and gate targets in a deferred call.
  set(AMPERE_PROFILE AMPERE_FIRST)
  set(Python3_EXECUTABLE python3)
  set(CUDAToolkit_BIN_DIR /cuda/bin)
  set(CMAKE_CUDA_ARCHITECTURES 86-real)
  set(CMAKE_CUDA_COMPILER_LAUNCHER "python3;/gate/capture.py")
  function(fake_finish)
    add_executable(product consumer.cpp)
    add_custom_target(ampere-products DEPENDS product)
    add_custom_target(SpillGate COMMAND ${CMAKE_COMMAND} -E echo gate DEPENDS ampere-products)
  endfunction()
  cmake_language(DEFER CALL fake_finish)
endif()
add_executable(consumer consumer.cpp)
include(cmake/ModularTundra.cmake OPTIONAL)
target_link_libraries(consumer PRIVATE tundra_adapters)
"""
HEADER = """#pragma once
#include <span>
namespace tundra::core { struct ExecutionConfig { int tp_degree = 1; }; int degree(const ExecutionConfig&); }
namespace tundra::plugins { int hooks(); }
"""
CONSUMER = """#include "tundra/core/execution_config.hpp"
int main() { return tundra::core::ExecutionConfig{.tp_degree = 1}.tp_degree - 1; }
"""
# The subsystem sets no include directory and no standard of its own.
CORE = """add_library(tundra_core STATIC core.cpp)
if(TUNDRA_MODULAR_TESTS)
  add_executable(core_cli_test ../../../tests/modular/core_cli_test.cpp)
  target_link_libraries(core_cli_test PRIVATE tundra_core)
  add_test(NAME core_cli_test COMMAND core_cli_test)
endif()
"""
# A subsystem that did not use the canonical target name.
PLUGINS = """add_library(plugin_registry STATIC registry.cpp)
target_link_libraries(plugin_registry PUBLIC tundra_core)
"""
NEEDS_CUDA = 'message(FATAL_ERROR "this subsystem cannot be configured without CUDA")\n'


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def project(tmp_path, subsystems=()):
    engine = tmp_path / "engine"
    write(engine / "CMakeLists.txt", TOP)
    write(engine / "consumer.cpp", CONSUMER)
    write(engine / "include/tundra/core/execution_config.hpp", HEADER)
    (engine / "cmake").mkdir()
    shutil.copy2(MODULE, engine / "cmake" / MODULE.name)
    modular, tests = engine / "src/modular", engine / "tests/modular"
    if "core" in subsystems:
        write(modular / "core/CMakeLists.txt", CORE)
        write(modular / "core/core.cpp", '#include "tundra/core/execution_config.hpp"\n'
              "int tundra::core::degree(const ExecutionConfig& c) { return c.tp_degree; }\n")
        write(tests / "core_cli_test.cpp", '#include "tundra/core/execution_config.hpp"\n'
              "int main() { return tundra::core::degree({}) - 1; }\n")
    if "plugins" in subsystems:
        write(modular / "plugins/CMakeLists.txt", PLUGINS)
        write(modular / "plugins/registry.cpp", '#include "tundra/core/execution_config.hpp"\n'
              "int tundra::plugins::hooks() { return tundra::core::degree({}); }\n")
        # No target compiles this test. The graph registers it.
        write(tests / "plugin_registry_test.cpp", '#include "tundra/core/execution_config.hpp"\n'
              "int main() { return tundra::plugins::hooks() - 1; }\n")
    for name in ("parallel", "experts", "gpu_plugins", "adapters/hy41"):
        if name in subsystems:
            write(modular / name / "CMakeLists.txt", NEEDS_CUDA)
    if "parallel" in subsystems:
        write(tests / "parallel_engine_test.cu", "int main() { return 0; }\n")
        write(tests / "adapter_hy41_test.cpp", "int main() { return 0; }\n")
    return engine


def run(*cmd, ok=True):
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    assert (proc.returncode == 0) == ok, proc.stdout
    return proc.stdout


def configure(engine, *options, ok=True):
    return run("cmake", "-G", "Ninja", "-S", str(engine), "-B", str(engine / "build"),
               "-DCMAKE_BUILD_TYPE=Release", *options, ok=ok)


def summary(output):
    line = re.search(r"tundra modular: (.*), (\d+) targets, (\d+) with CUDA sources", output)
    assert line, output
    return dict(item.split("=") for item in line[1].split(" ")), int(line[2]), int(line[3])


def test_graph_without_any_subsystem(tmp_path):
    engine = project(tmp_path)
    states, targets, cuda = summary(configure(engine))
    assert states == dict.fromkeys(NAMES, "placeholder") and (targets, cuda) == (0, 0)
    # Placeholders carry the include directory and C++20 to a consumer.
    run("cmake", "--build", str(engine / "build"), "--target", "consumer", "tundra_modular")
    run(str(engine / "build/consumer"))
    assert "Total Tests: 0" in run("ctest", "--test-dir", str(engine / "build"), "-N")
    run("ctest", "--test-dir", str(engine / "build"), "-L", "modular", "--no-tests=ignore")


def test_hook_is_optional(tmp_path):
    engine = project(tmp_path)
    (engine / "cmake" / MODULE.name).unlink()
    assert "tundra modular" not in configure(engine)


def test_host_subsystems_build_and_cuda_ones_wait(tmp_path):
    engine = project(tmp_path, ("core", "plugins", "parallel", "experts", "gpu_plugins", "adapters/hy41"))
    output = configure(engine)
    states, targets, cuda = summary(output)
    assert states == {
        "core": "built", "plugins": "built", "parallel": "no-cuda", "experts": "no-cuda",
        "gpu_plugins": "no-cuda", "adapter_hy41": "no-cuda", "adapter_qwen4": "placeholder",
        "adapter_glimmer_nano": "placeholder", "adapter_inkling_dsv41": "placeholder",
    }
    assert (targets, cuda) == (4, 0)
    assert "plugin_registry_test registered against tundra_plugins" in output
    assert "parallel_engine_test is not built" in output and "adapter_hy41_test is not built" in output
    build = str(engine / "build")
    run("cmake", "--build", build, "--target", "tundra_modular", "consumer")
    listed = run("ctest", "--test-dir", build, "-N")
    assert listed.count("core_cli_test") == 1 and listed.count("plugin_registry_test") == 1
    assert "Total Tests: 2" in listed
    labelled = run("ctest", "--test-dir", build, "-L", "modular", "--output-on-failure")
    assert f"100% tests passed, 0 tests failed out of {2 if VERSION >= (3, 28) else 1}" in labelled


def test_subsystem_selection(tmp_path):
    engine = project(tmp_path, ("core", "plugins", "experts"))
    assert summary(configure(engine, "-DTUNDRA_MODULAR=OFF", "-DSTRATA_BUILD_TESTS=OFF"))[0] == {
        **dict.fromkeys(NAMES, "placeholder"), "core": "off", "plugins": "off", "experts": "off"}
    run("cmake", "--build", str(engine / "build"), "--target", "consumer")
    # A subsystem named as host-capable is configured without CUDA too.
    output = configure(engine, "-DTUNDRA_MODULAR=ON", "-DTUNDRA_MODULAR_HOST_SUBSYSTEMS=core;plugins;experts", ok=False)
    assert "this subsystem cannot be configured without CUDA" in output


def test_ampere_closure_and_gate_wiring(tmp_path):
    engine = project(tmp_path, ("core", "plugins"))
    build = str(engine / "build")
    configure(engine, "-DFAKE_AMPERE=ON")
    products = run("ninja", "-C", build, "-t", "commands", "ampere-products")
    for source in ("core.cpp", "registry.cpp", "core_cli_test.cpp", "plugin_registry_test.cpp"):
        assert source in products, source
    gate = [line for line in run("ninja", "-C", build, "-t", "commands", "SpillGate").splitlines()
            if "modular_spills.py" in line]
    assert len(gate) == 1
    for part in ("--cuobjdump /cuda/bin/cuobjdump", "--arch 86-real", f"--source {engine.as_posix()}",
                 "tundra_core", "plugin_registry", "core_cli_test", "plugin_registry_test"):
        assert part in gate[0], part
    assert "--report-stack-frames" not in gate[0]
    configure(engine, "-DFAKE_AMPERE=ON", "-DTUNDRA_MODULAR_STACK_FRAMES=report")
    assert "--report-stack-frames" in run("ninja", "-C", build, "-t", "commands", "ModularSpillGate")
    assert "must be reject or report" in configure(engine, "-DFAKE_AMPERE=ON", "-DTUNDRA_MODULAR_STACK_FRAMES=off", ok=False)


@pytest.mark.parametrize("override,message", [
    ("", None),
    ("set_target_properties(tundra_core PROPERTIES CUDA_ARCHITECTURES 80-real)", "sets CUDA_ARCHITECTURES='80-real'"),
    ('set_target_properties(tundra_core PROPERTIES CUDA_COMPILER_LAUNCHER "")', "drops the ptxas receipt launcher"),
])
def test_cuda_target_must_inherit_the_profile(tmp_path, override, message):
    engine = project(tmp_path, ("core",))
    listing = engine / "src/modular/core/CMakeLists.txt"
    listing.write_text(listing.read_text().replace("core.cpp)", "core.cpp kernel.cu)", 1) + override + "\n")
    write(listing.parent / "kernel.cu", "")
    output = configure(engine, "-DFAKE_AMPERE=ON", ok=message is None)
    if message:
        assert message in output
    else:
        assert summary(output)[2] == 1
