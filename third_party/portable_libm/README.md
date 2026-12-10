# portable_libm

A few double-precision functions from [musl](https://musl.libc.org/) (MIT licence, see `COPYRIGHT.musl`),
renamed `vc3pm_*`, so both the Windows and the Linux builds compute the x87 transcendental instructions
(FSIN, FCOS, FSINCOS, FPTAN, FPATAN, FYL2X, F2XM1) with exactly the same results. Each platform's own maths
library rounds the last bits differently, which would make two netplay games drift apart.

Files are musl's `src/math` sources with the names prefixed (`sed`), plus `shim/endian.h`.
