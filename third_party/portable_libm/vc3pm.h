/* Portable double-precision sin, cos, tan, atan2, log2 and exp2 (musl's, MIT; see COPYRIGHT.musl), so the
   Windows and Linux builds compute bit-identical results (each system's own libm differs in the last bits, and
   netplay needs both games to stay identical). */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
double vc3pm_sin(double x);
double vc3pm_cos(double x);
double vc3pm_tan(double x);
double vc3pm_atan2(double y, double x);
double vc3pm_log2(double x);
double vc3pm_exp2(double x);
#ifdef __cplusplus
}
#endif
