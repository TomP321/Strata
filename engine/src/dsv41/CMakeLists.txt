# engine/src/dsv41/CMakeLists.txt - the DeepSeek-V4.1-Flash-1214 engine (strata-dsv41).
get_filename_component(_dsv41_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_dsv41_tests_dir "${_dsv41_engine_root}/tests/dsv41")

set(_dsv41_q10_cpu_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
)
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")
# Host-only core library (Q1_0 + cleanroom quant CPU lane + Direct-GGUF / 3-format Engram loader).
add_library(strata_dsv41_host STATIC
  ${_dsv41_q10_cpu_srcs}
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gg_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_direct_gguf.cpp"
)
target_include_directories(strata_dsv41_host PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_dsv41_engine_root}/include"
)
target_link_libraries(strata_dsv41_host PUBLIC strata_quant Threads::Threads)

# Verify the selected expert file against the SHA-256 digest in its name before reading weights.
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
target_compile_definitions(strata_dsv41_host PRIVATE STRATA_EXPERT_SHA256)
target_link_libraries(strata_dsv41_host PRIVATE OpenSSL::Crypto)

# Host unit tests (build and run with zero GPU required).
if(STRATA_BUILD_TESTS)
  add_executable(ds4_marks_test "${_dsv41_tests_dir}/ds4_marks_test.cpp")
  target_include_directories(ds4_marks_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  set_target_properties(ds4_marks_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_marks_test COMMAND ds4_marks_test)

  add_executable(ds4_flow_test "${_dsv41_tests_dir}/ds4_flow_test.cpp")
  target_include_directories(ds4_flow_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${_dsv41_engine_root}/include")
  target_link_libraries(ds4_flow_test PRIVATE Threads::Threads)
  set_target_properties(ds4_flow_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_flow_test COMMAND ds4_flow_test)

  add_executable(ds4_stage_test "${_dsv41_tests_dir}/ds4_stage_test.cpp" ds4_stage.cpp)
  target_include_directories(ds4_stage_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(ds4_stage_test PRIVATE Threads::Threads)
  set_target_properties(ds4_stage_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_stage_test COMMAND ds4_stage_test)
  set_tests_properties(ds4_stage_test PROPERTIES TIMEOUT 20)

  add_executable(ds4_q10_test "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  target_link_libraries(ds4_q10_test PRIVATE strata_dsv41_host)
  set_target_properties(ds4_q10_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q10_test COMMAND ds4_q10_test)

  add_executable(ds4_iq1_s_test "${_dsv41_tests_dir}/ds4_iq1_s_test.cpp")
  target_link_libraries(ds4_iq1_s_test PRIVATE strata_quant)
  set_target_properties(ds4_iq1_s_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_iq1_s_test COMMAND ds4_iq1_s_test)
  set_tests_properties(ds4_iq1_s_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(ds4_iq1_s_pack_test "${_dsv41_tests_dir}/ds4_iq1_s_pack_test.cpp")
  target_link_libraries(ds4_iq1_s_pack_test PRIVATE strata_quant)
  set_target_properties(ds4_iq1_s_pack_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_iq1_s_pack_test COMMAND ds4_iq1_s_pack_test)
  set_tests_properties(ds4_iq1_s_pack_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# CUDA kernels and server.
add_library(strata_dsv41_kernels STATIC
  ds4_kernels.cu ds4_iq.cu
  vendor/exl3.cu vendor/sampler.cu vendor/moe_win.cu
  vendor/exl3_cpu.cpp vendor/exl3_legacy.cu)
target_include_directories(strata_dsv41_kernels PRIVATE ${_dsv41_engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(strata_dsv41_kernels PRIVATE CUDA::cudart)

if(STRATA_BUILD_CUDA_TESTS)
  add_executable(ds4_attention_test "${_dsv41_tests_dir}/ds4_attention_test.cu")
  target_include_directories(ds4_attention_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${_dsv41_engine_root}/include)
  target_link_libraries(ds4_attention_test PRIVATE strata_dsv41_kernels CUDA::cudart)
  set_target_properties(ds4_attention_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_attention_test COMMAND ds4_attention_test)
  set_tests_properties(ds4_attention_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(ds4_q6_head_test "${_dsv41_tests_dir}/ds4_q6_head_test.cu")
  target_include_directories(ds4_q6_head_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${_dsv41_engine_root}/include)
  target_link_libraries(ds4_q6_head_test PRIVATE strata_dsv41_kernels CUDA::cudart)
  set_target_properties(ds4_q6_head_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q6_head_test COMMAND ds4_q6_head_test)
  set_tests_properties(ds4_q6_head_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(ds4_k_rows_test "${_dsv41_tests_dir}/ds4_k_rows_test.cu")
  target_include_directories(ds4_k_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${_dsv41_engine_root}/include)
  target_link_libraries(ds4_k_rows_test PRIVATE strata_dsv41_kernels CUDA::cudart)
  set_target_properties(ds4_k_rows_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_k_rows_test COMMAND ds4_k_rows_test)
  set_tests_properties(ds4_k_rows_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(ds4_iq1_light_test "${_dsv41_tests_dir}/ds4_iq1_light_test.cu" ds4_gguf.cu)
  target_include_directories(ds4_iq1_light_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${_dsv41_engine_root}/include)
  target_link_libraries(ds4_iq1_light_test PRIVATE strata_dsv41_kernels strata_quant CUDA::cudart)
  set_target_properties(ds4_iq1_light_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_iq1_light_test COMMAND ds4_iq1_light_test)
  set_tests_properties(ds4_iq1_light_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(ds4_prefill_test "${_dsv41_tests_dir}/ds4_prefill_test.cu")
  target_include_directories(ds4_prefill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${_dsv41_engine_root}/include)
  target_link_libraries(ds4_prefill_test PRIVATE strata_dsv41_kernels CUDA::cudart)
  set_target_properties(ds4_prefill_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_prefill_test COMMAND ds4_prefill_test)
  set_tests_properties(ds4_prefill_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(strata-dsv41
  ds4_main.cpp ds4_stage.cpp ds4_model.cu ds4_vision.cu
  ds4_gguf.cu ds4_gguf_cpu.cpp ds4_packinfo.cpp
  ${_dsv41_engine_root}/src/platform/io_priority.cpp)
set_source_files_properties(ds4_main.cpp PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"1214-dual-cuda\"")
target_include_directories(strata-dsv41 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${_dsv41_engine_root}/include)
target_link_libraries(strata-dsv41 PRIVATE strata_dsv41_host strata_dsv41_kernels CUDA::cudart CUDA::cublas Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(strata-dsv41 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
