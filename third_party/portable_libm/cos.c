/* origin: FreeBSD /usr/src/lib/msun/src/s_cos.c */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
/* vc3pm_cos(x)
 * Return cosine function of x.
 *
 * kernel function:
 *      vc3pm_k__sin           ... sine function on [-pi/4,pi/4]
 *      vc3pm_k__cos           ... cosine function on [-pi/4,pi/4]
 *      vc3pm_k__rem_pio2      ... argument reduction routine
 *
 * Method.
 *      Let S,C and T denote the vc3pm_sin, vc3pm_cos and vc3pm_tan respectively on
 *      [-PI/4, +PI/4]. Reduce the argument x to y1+y2 = x-k*pi/2
 *      in [-pi/4 , +pi/4], and let n = k mod 4.
 *      We have
 *
 *          n        vc3pm_sin(x)      vc3pm_cos(x)        vc3pm_tan(x)
 *     ----------------------------------------------------------
 *          0          S           C             T
 *          1          C          -S            -1/T
 *          2         -S          -C             T
 *          3         -C           S            -1/T
 *     ----------------------------------------------------------
 *
 * Special cases:
 *      Let trig be any of vc3pm_sin, vc3pm_cos, or vc3pm_tan.
 *      trig(+-INF)  is NaN, with signals;
 *      trig(NaN)    is that NaN;
 *
 * Accuracy:
 *      TRIG(x) returns trig(x) nearly rounded
 */

#include "libm.h"

double vc3pm_cos(double x)
{
	double y[2];
	uint32_t ix;
	unsigned n;

	GET_HIGH_WORD(ix, x);
	ix &= 0x7fffffff;

	/* |x| ~< pi/4 */
	if (ix <= 0x3fe921fb) {
		if (ix < 0x3e46a09e) {  /* |x| < 2**-27 * sqrt(2) */
			/* raise inexact if x!=0 */
			FORCE_EVAL(x + 0x1p120f);
			return 1.0;
		}
		return vc3pm_k__cos(x, 0);
	}

	/* vc3pm_cos(Inf or NaN) is NaN */
	if (ix >= 0x7ff00000)
		return x-x;

	/* argument reduction */
	n = vc3pm_k__rem_pio2(x, y);
	switch (n&3) {
	case 0: return  vc3pm_k__cos(y[0], y[1]);
	case 1: return -vc3pm_k__sin(y[0], y[1], 1);
	case 2: return -vc3pm_k__cos(y[0], y[1]);
	default:
		return  vc3pm_k__sin(y[0], y[1], 1);
	}
}
