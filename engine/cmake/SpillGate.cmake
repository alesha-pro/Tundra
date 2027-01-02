find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_gate "${CMAKE_CURRENT_LIST_DIR}/../../tools/ampere_gate")
# Capture nvcc diagnostics on both compiler cache hits and misses.
list(PREPEND CMAKE_CUDA_COMPILER_LAUNCHER "${Python3_EXECUTABLE}" "${_gate}/capture.py")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v;-lineinfo>")
function(ampere_spill_gate)
  set(products strata strata-vision)
  foreach(t strata-hy4 strata-hy4-gguf strata-inkling strata-dsv41 strata-glimmer strata-nemochonk strata-ling32 strata-split-2 strata-split-3 strata-split-4
            strata-nemochonk-sm86 nc_tp_probe strata-glimmer-sm86 glimmer86_probe)
    if(TARGET ${t})
      list(APPEND products ${t})
    endif()
  endforeach()
  brand_startup(${products})
  set(args)
  foreach(t IN LISTS products)
    list(APPEND args "$<TARGET_FILE:${t}>")
  endforeach()
  add_custom_target(ampere-products DEPENDS ${products})
  set(ACTIVE_KERNEL_TRACES "" CACHE STRING "Semicolon-separated active kernel JSON traces")
  set(check "${Python3_EXECUTABLE}" "${_gate}/check_ptxas_spills.py"
            --cuobjdump "${ampere_toolkit}/bin/cuobjdump" --geometry "${STRATA_GEOMETRY}")
  set(delta --compare-upstream)
  file(GLOB profiles CONFIGURE_DEPENDS "${_gate}/../../configs/ampere-profiles/active/*.json")
  foreach(profile IN LISTS profiles ACTIVE_KERNEL_TRACES)
    list(APPEND delta --active "${profile}")
  endforeach()
  add_custom_target(SpillGate
    COMMAND ${check} ${delta} --arch "${_sms}" ${args}
    DEPENDS ampere-products VERBATIM)
  add_custom_target(SpillGateBytes
    COMMAND ${check} ${delta} --reject-byte-growth --arch "${_sms}" ${args}
    DEPENDS ampere-products VERBATIM)
  add_custom_target(SpillGateStrict
    COMMAND ${check} --arch "${_sms}" ${args}
    DEPENDS ampere-products VERBATIM)
endfunction()
