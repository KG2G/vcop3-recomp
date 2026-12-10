/* musl's sources include <features.h>; MinGW has none. Where the system has one (glibc), it is used. */
#if defined(__has_include_next)
#if __has_include_next(<features.h>)
#include_next <features.h>
#endif
#endif
