/* (portable_libm) the only endian.h bits musl's libm.h needs: x86-64 is little-endian on every platform built for. */
#pragma once
#define __LITTLE_ENDIAN 1234
#define __BIG_ENDIAN 4321
#define __BYTE_ORDER __LITTLE_ENDIAN
