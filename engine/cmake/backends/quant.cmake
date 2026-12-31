# cmake/backends/quant.cmake - the quant layer and the x86 CPU tiers.
macro(strata_quant_layer)
  set(_sq ${CMAKE_CURRENT_SOURCE_DIR})
  set(q ${_sq}/src/quant)

  add_library(strata_quant STATIC
    ${q}/types.cpp ${q}/isa.cpp ${q}/dispatch.cpp ${q}/selfcheck.cpp
    ${q}/act_ref.cpp ${q}/dot_generic.cpp ${q}/dequant.cpp
    ${q}/x86/dot_avx2.cpp ${q}/x86/act_avx2.cpp ${q}/x86/iq1_s_avx2.cpp ${q}/x86/iq1_s_pack_avx2.cpp
    ${q}/x86/dot_avx.cpp ${q}/x86/act_avx.cpp
    ${q}/x86/dot_avx512.cpp ${q}/x86/act_avx512.cpp)
  target_include_directories(strata_quant PUBLIC ${_sq}/include PRIVATE ${q})
  target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1)

  # Isolate ISA-specific translation units. Neither reference CPU has AVX-512.
  set(avx2 -mavx2 -mfma -mf16c)
  set(avx512 -mavx512f -mavx512bw -mavx512vl -mavx512dq)
  set_source_files_properties(${q}/act_ref.cpp ${q}/dot_generic.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  set_source_files_properties(${q}/x86/dot_avx.cpp ${q}/x86/act_avx.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
  set_source_files_properties(${q}/x86/dot_avx2.cpp ${q}/x86/act_avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2};-ffp-contract=fast")
  # Tune the IQ1_S loop for the 1920X. The ISA stays at AVX2 on both hosts.
  set_source_files_properties(${q}/x86/iq1_s_avx2.cpp ${q}/x86/iq1_s_pack_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "${avx2};-ffp-contract=fast;-mtune=znver1")
  set_source_files_properties(${q}/x86/dot_avx512.cpp ${q}/x86/act_avx512.cpp PROPERTIES COMPILE_OPTIONS "${avx512};-mavx512vnni;${avx2};-ffp-contract=fast")
endmacro()
