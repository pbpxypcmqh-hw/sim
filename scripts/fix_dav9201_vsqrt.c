#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t (*sqrt_tier2_fn_t)(const uint32_t *, const void *, uint8_t *);

static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static sqrt_tier2_fn_t g_real_fn = NULL;

static void init_real_sqrt_tier2(void) {
    void *sym = dlsym(RTLD_NEXT, "_Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus");
    if (!sym) {
        void *h = dlopen("libpem_davinci.so", RTLD_LAZY | RTLD_NOLOAD);
        if (h) {
            sym = dlsym(h, "_Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus");
            dlclose(h);
        }
    }
    g_real_fn = (sqrt_tier2_fn_t)sym;
}

static sqrt_tier2_fn_t resolve_real_sqrt_tier2(void) {
    pthread_once(&g_once, init_real_sqrt_tier2);
    return g_real_fn;
}

/*
 * Optional LD_PRELOAD workaround for dav_9201/camodel/libpem_davinci.so
 * (CANN 9.3.0-1103) VSQRT.f32 bug:
 * In _Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus, the negative 32-bit
 * quadratic term is zero-extended (`mov 0x1c(%rsp), %eax`) instead of
 * sign-extended (`movslq`), injecting +2^32 and producing a constant
 * -0x2fb0cc ULP (-0.1862915 on [0.5, 1.0)) error for odd true exponents.
 *
 * Build:
 *   gcc -O2 -shared -fPIC fix_dav9201_vsqrt.c -o libfix_dav9201_vsqrt.so -lm -ldl -lpthread
 * Use:
 *   LD_PRELOAD=/path/to/libfix_dav9201_vsqrt.so <command>
 */
uint32_t _Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus(
    const uint32_t *x_bits, const void *op_info, uint8_t *fp_status) {
    uint32_t u = *x_bits;
    uint32_t sign = u >> 31;
    uint32_t exp = (u >> 23) & 0xffu;

    /* Positive normal FP32: exact IEEE-754 sqrtf with clean fp_status[0..6]=0. */
    if (sign == 0u && exp >= 1u && exp <= 254u) {
        if (fp_status) {
            memset(fp_status, 0, 7);
        }
        float f;
        memcpy(&f, &u, sizeof(f));
        float r = sqrtf(f);
        uint32_t out;
        memcpy(&out, &r, sizeof(out));
        return out;
    }

    /* Special cases (0, -0, subnormal, negative, Inf, NaN): delegate to real simulator. */
    sqrt_tier2_fn_t real_fn = resolve_real_sqrt_tier2();
    if (real_fn) {
        return real_fn(x_bits, op_info, fp_status);
    }

    if (fp_status) {
        memset(fp_status, 0, 7);
    }
    if ((u & 0x7fffffffu) == 0u) {
        return u;
    }
    if (sign != 0u) {
        if (fp_status) fp_status[4] = 1;
        return 0x7fffffffu;
    }
    if (exp == 0xffu) {
        if ((u & 0x7fffffu) == 0u) {
            if (fp_status) fp_status[3] = 1;
            return 0x7f800000u;
        }
        if (fp_status) fp_status[2] = 1;
        return 0x7fffffffu;
    }
    /* Subnormal positive -> flushed to 0 in simulator */
    return 0u;
}
