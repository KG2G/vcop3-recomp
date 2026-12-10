# Portable libm (musl, MIT): bit-identical results on every platform (see README.md).
add_library(vc3_portable_libm STATIC
  sin.c cos.c tan.c __sin.c __cos.c __tan.c __rem_pio2.c __rem_pio2_large.c atan2.c atan.c
  log2.c log2_data.c exp2.c exp_data.c __math_oflow.c __math_uflow.c __math_xflow.c __math_divzero.c __math_invalid.c)
target_include_directories(vc3_portable_libm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(vc3_portable_libm PRIVATE hidden=)
# Exactly IEEE: no fused multiply-adds or other value-changing optimisations, whatever the build's defaults.
target_compile_options(vc3_portable_libm PRIVATE -O2 -fno-fast-math -ffp-contract=off -fno-builtin -w)
