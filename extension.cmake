# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) external model extension.

gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    runtime/tokenizer.cpp
    text_contract.cpp
    tool_calls.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    PkgConfig::icu-uc
)

if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

gufo_extension_target(
  NAME gufo_nemochonk_hip
  SOURCES
    runtime/nemochonk_forward.cpp
    runtime/nemochonk_model.cpp
    runtime/nemochonk_session.cpp
    runtime/nemochonk_vision.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    roc::hipblas
    roc::hipblaslt
    Threads::Threads
)

if(TARGET gufo_nemochonk_hip)
  gufo_extension_hip_sources(gufo_nemochonk_hip
    SOURCES
      kernels/rocm/nemochonk_gdp.hip.cpp
      kernels/rocm/nemochonk_kernels.hip.cpp
      kernels/rocm/nemochonk_mxfp4.hip.cpp
      kernels/rocm/nemochonk_vision.hip.cpp
  )
  target_compile_options(gufo_nemochonk_hip PRIVATE
    -O3 $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  target_include_directories(gufo_nemochonk_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

gufo_extension_target(
  NAME gufo_nemochonk_text
  SOURCES
    continuation_adapter.cpp
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_nemochonk_hip
    gufo_nemochonk
    gufo_ext_cache
    gufo_ext_runtime
    gufo_ext_hip
)
if(TARGET gufo_nemochonk_text)
  target_compile_options(gufo_nemochonk_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

if(BUILD_TESTING AND NOT TARGET nemochonk_tests)
  add_custom_target(nemochonk_tests)
endif()

gufo_extension_target(
  NAME nemochonk_eval_probe
  SOURCES tools/probe/eval_probe.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET nemochonk_eval_probe)
  set_target_properties(nemochonk_eval_probe PROPERTIES EXCLUDE_FROM_ALL TRUE)
  target_compile_options(nemochonk_eval_probe PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

function(_nemochonk_test name labels)
  cmake_parse_arguments(ARG "" "" "LINK_LIBRARIES" ${ARGN})
  set(target nemochonk_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  add_test(NAME nemochonk.${name} COMMAND ${target})
  set_tests_properties(nemochonk.${name} PROPERTIES
    LABELS "nemochonk;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(nemochonk_tests ${target})
endfunction()

_nemochonk_test(chat_template "cpu;tokenization;tools"
  LINK_LIBRARIES gufo_nemochonk gufo_ext_core)
_nemochonk_test(kernels "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_nemochonk_hip gufo_ext_hip roc::hipblas)
_nemochonk_test(vision "hip;gpu;vision;gfx1151"
  LINK_LIBRARIES gufo_nemochonk_hip gufo_ext_hip roc::hipblas)
_nemochonk_test(adapter "hip;gpu;cache;gfx1151"
  LINK_LIBRARIES gufo_nemochonk_text gufo_nemochonk_hip gufo_nemochonk gufo_ext_cache gufo_ext_hip)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk)
