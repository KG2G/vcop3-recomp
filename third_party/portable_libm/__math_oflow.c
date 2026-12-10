#include "libm.h"

double vc3pm_k__math_oflow(uint32_t sign)
{
	return vc3pm_k__math_xflow(sign, 0x1p769);
}
