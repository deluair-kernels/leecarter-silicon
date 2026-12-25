/*
 * Fair NEON-SIMD C Baseline for leecarter-silicon
 * Compiled with: clang -O3 -mcpu=native
 *
 * Uses <arm_neon.h> explicit 128-bit FP64 NEON intrinsics with the EXACT SAME
 * polynomial coefficients, inlined 4-way full-range split-k exp (neon_exp_8d),
 * 4-way branchless 2^54 <=2-ULP ln (neon_ln_8d), 4-way 3-part Cody-Waite
 * cos/sin (neon_cos_sin_8d), vectorized SplitMix64 + 4-way Box-Muller,
 * 8-path L1-streaming Monte Carlo with telescoped survival & branch-free
 * period accumulation, incremental-range Quickselect, pre-touch, hardening guards
 * (deferred output open, TOCTOU-free alias check, checked close), and CNTVCT_EL0 /
 * CNTFRQ_EL0 timer boundaries as dist/leecarter_arm64. Strict IEEE-754 (no -ffast-math).
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    EXIT_OK_CODE = 0,
    EXIT_BAD_ARGC = 2,
    EXIT_INPUT_IO = 3,
    EXIT_OUTPUT_IO = 4,
    EXIT_ALIAS = 12,
    EXIT_BAD_HEADER = 20,
    EXIT_BAD_DIMS = 21,
    EXIT_BAD_DOMAIN = 22,
    EXIT_NONFINITE_OUTPUT = 25
};

typedef struct {
    float64x2_t v0, v1, v2, v3;
} f64x8_t;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline double u64_to_f64(uint64_t u) {
    double d;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static inline uint64_t f64_to_u64(double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static int check_finite_buf(const double *p, size_t n) {
    const uint64_t mask = 0x7FF0000000000000ULL;
    for (size_t i = 0; i < n; ++i) {
        if ((f64_to_u64(p[i]) & mask) == mask) return 1;
    }
    return 0;
}

static int check_pos_finite_buf(const double *p, size_t n) {
    const uint64_t mask = 0x7FF0000000000000ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = f64_to_u64(p[i]);
        if (u == 0 || (u >> 63) != 0 || (u & mask) == mask) return 1;
    }
    return 0;
}

static int read_all(int fd, uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, buf + done, len - done);
        if (n < 0) { if (errno == EINTR) continue; return 1; }
        if (n == 0) return 1;
        done += (size_t)n;
    }
    return 0;
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, buf + done, len - done);
        if (n < 0) { if (errno == EINTR) continue; return 1; }
        if (n == 0) return 1;
        done += (size_t)n;
    }
    return 0;
}

/* Explicit NEON 2D FP64 math primitives matching dist/leecarter_arm64 bit-for-bit */
static inline float64x2_t neon_exp_2d(float64x2_t x) {
    x = vmaxq_f64(x, vdupq_n_f64(-746.0));
    x = vminq_f64(x, vdupq_n_f64(715.0));
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(u64_to_f64(0x3FE62E42FEFA39EFULL));
    const float64x2_t ln2_lo = vdupq_n_f64(u64_to_f64(0x3C7ABC9E3B39803FULL));
    float64x2_t kf = vrndnq_f64(vmulq_f64(x, inv_ln2));
    float64x2_t r = vfmsq_f64(x, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);
    int64x2_t k = vcvtq_s64_f64(kf);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t pe = vdupq_n_f64(u64_to_f64(0x3E9289272E8FAE0DULL));
    float64x2_t po = vdupq_n_f64(u64_to_f64(0x3E5AF80AC1F14964ULL));
    pe = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3EFA019B850B88EEULL)), r2, pe);
    po = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3EC71DDEAF704026ULL)), r2, po);
    pe = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3F56C16C178BA394ULL)), r2, pe);
    po = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3F2A01A01B391122ULL)), r2, po);
    pe = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3FA5555555553CE4ULL)), r2, pe);
    po = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3F8111111110EEC4ULL)), r2, po);
    pe = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3FE0000000000002ULL)), r2, pe);
    po = vfmaq_f64(vdupq_n_f64(u64_to_f64(0x3FC5555555555559ULL)), r2, po);
    float64x2_t one = vdupq_n_f64(1.0);
    pe = vfmaq_f64(one, r2, pe);
    po = vfmaq_f64(one, r2, po);
    float64x2_t p = vfmaq_f64(pe, r, po);

    int64x2_t k1 = vshrq_n_s64(k, 1);
    int64x2_t k2 = vsubq_s64(k, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    return vmulq_f64(vmulq_f64(p, s1), s2);
}

/* 4-way interleaved (8-lane) full-range split-k exp matching ARM64 emit_exp_8d_body */
static inline __attribute__((always_inline)) f64x8_t neon_exp_8d(f64x8_t x) {
    const float64x2_t vlo = vdupq_n_f64(-746.0);
    const float64x2_t vhi = vdupq_n_f64(715.0);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(u64_to_f64(0x3FE62E42FEFA39EFULL));
    const float64x2_t ln2_lo = vdupq_n_f64(u64_to_f64(0x3C7ABC9E3B39803FULL));
    const float64x2_t c10 = vdupq_n_f64(u64_to_f64(0x3E9289272E8FAE0DULL));
    const float64x2_t c11 = vdupq_n_f64(u64_to_f64(0x3E5AF80AC1F14964ULL));
    const float64x2_t c8  = vdupq_n_f64(u64_to_f64(0x3EFA019B850B88EEULL));
    const float64x2_t c9  = vdupq_n_f64(u64_to_f64(0x3EC71DDEAF704026ULL));
    const float64x2_t c6  = vdupq_n_f64(u64_to_f64(0x3F56C16C178BA394ULL));
    const float64x2_t c7  = vdupq_n_f64(u64_to_f64(0x3F2A01A01B391122ULL));
    const float64x2_t c4  = vdupq_n_f64(u64_to_f64(0x3FA5555555553CE4ULL));
    const float64x2_t c5  = vdupq_n_f64(u64_to_f64(0x3F8111111110EEC4ULL));
    const float64x2_t c2  = vdupq_n_f64(u64_to_f64(0x3FE0000000000002ULL));
    const float64x2_t c3  = vdupq_n_f64(u64_to_f64(0x3FC5555555555559ULL));
    const float64x2_t one = vdupq_n_f64(1.0);
    const int64x2_t bias = vdupq_n_s64(1023);

    float64x2_t x0 = vminq_f64(vmaxq_f64(x.v0, vlo), vhi);
    float64x2_t x1 = vminq_f64(vmaxq_f64(x.v1, vlo), vhi);
    float64x2_t x2 = vminq_f64(vmaxq_f64(x.v2, vlo), vhi);
    float64x2_t x3 = vminq_f64(vmaxq_f64(x.v3, vlo), vhi);

    float64x2_t kf0 = vrndnq_f64(vmulq_f64(x0, inv_ln2));
    float64x2_t kf1 = vrndnq_f64(vmulq_f64(x1, inv_ln2));
    float64x2_t kf2 = vrndnq_f64(vmulq_f64(x2, inv_ln2));
    float64x2_t kf3 = vrndnq_f64(vmulq_f64(x3, inv_ln2));

    float64x2_t r0 = vfmsq_f64(vfmsq_f64(x0, kf0, ln2_hi), kf0, ln2_lo);
    float64x2_t r1 = vfmsq_f64(vfmsq_f64(x1, kf1, ln2_hi), kf1, ln2_lo);
    float64x2_t r2 = vfmsq_f64(vfmsq_f64(x2, kf2, ln2_hi), kf2, ln2_lo);
    float64x2_t r3 = vfmsq_f64(vfmsq_f64(x3, kf3, ln2_hi), kf3, ln2_lo);

    int64x2_t k0 = vcvtq_s64_f64(kf0);
    int64x2_t k1 = vcvtq_s64_f64(kf1);
    int64x2_t k2 = vcvtq_s64_f64(kf2);
    int64x2_t k3 = vcvtq_s64_f64(kf3);

    float64x2_t q0 = vmulq_f64(r0, r0);
    float64x2_t q1 = vmulq_f64(r1, r1);
    float64x2_t q2 = vmulq_f64(r2, r2);
    float64x2_t q3 = vmulq_f64(r3, r3);

    float64x2_t pe0 = vfmaq_f64(c8, q0, c10), po0 = vfmaq_f64(c9, q0, c11);
    float64x2_t pe1 = vfmaq_f64(c8, q1, c10), po1 = vfmaq_f64(c9, q1, c11);
    float64x2_t pe2 = vfmaq_f64(c8, q2, c10), po2 = vfmaq_f64(c9, q2, c11);
    float64x2_t pe3 = vfmaq_f64(c8, q3, c10), po3 = vfmaq_f64(c9, q3, c11);

    pe0 = vfmaq_f64(c6, q0, pe0); po0 = vfmaq_f64(c7, q0, po0);
    pe1 = vfmaq_f64(c6, q1, pe1); po1 = vfmaq_f64(c7, q1, po1);
    pe2 = vfmaq_f64(c6, q2, pe2); po2 = vfmaq_f64(c7, q2, po2);
    pe3 = vfmaq_f64(c6, q3, pe3); po3 = vfmaq_f64(c7, q3, po3);

    pe0 = vfmaq_f64(c4, q0, pe0); po0 = vfmaq_f64(c5, q0, po0);
    pe1 = vfmaq_f64(c4, q1, pe1); po1 = vfmaq_f64(c5, q1, po1);
    pe2 = vfmaq_f64(c4, q2, pe2); po2 = vfmaq_f64(c5, q2, po2);
    pe3 = vfmaq_f64(c4, q3, pe3); po3 = vfmaq_f64(c5, q3, po3);

    pe0 = vfmaq_f64(c2, q0, pe0); po0 = vfmaq_f64(c3, q0, po0);
    pe1 = vfmaq_f64(c2, q1, pe1); po1 = vfmaq_f64(c3, q1, po1);
    pe2 = vfmaq_f64(c2, q2, pe2); po2 = vfmaq_f64(c3, q2, po2);
    pe3 = vfmaq_f64(c2, q3, pe3); po3 = vfmaq_f64(c3, q3, po3);

    pe0 = vfmaq_f64(one, q0, pe0); po0 = vfmaq_f64(one, q0, po0);
    pe1 = vfmaq_f64(one, q1, pe1); po1 = vfmaq_f64(one, q1, po1);
    pe2 = vfmaq_f64(one, q2, pe2); po2 = vfmaq_f64(one, q2, po2);
    pe3 = vfmaq_f64(one, q3, pe3); po3 = vfmaq_f64(one, q3, po3);

    float64x2_t p0 = vfmaq_f64(pe0, r0, po0);
    float64x2_t p1 = vfmaq_f64(pe1, r1, po1);
    float64x2_t p2 = vfmaq_f64(pe2, r2, po2);
    float64x2_t p3 = vfmaq_f64(pe3, r3, po3);

    int64x2_t k0a = vshrq_n_s64(k0, 1), k0b = vsubq_s64(k0, k0a);
    int64x2_t k1a = vshrq_n_s64(k1, 1), k1b = vsubq_s64(k1, k1a);
    int64x2_t k2a = vshrq_n_s64(k2, 1), k2b = vsubq_s64(k2, k2a);
    int64x2_t k3a = vshrq_n_s64(k3, 1), k3b = vsubq_s64(k3, k3a);

    f64x8_t out;
    out.v0 = vmulq_f64(vmulq_f64(p0, vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k0a, bias), 52))),
                       vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k0b, bias), 52)));
    out.v1 = vmulq_f64(vmulq_f64(p1, vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1a, bias), 52))),
                       vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1b, bias), 52)));
    out.v2 = vmulq_f64(vmulq_f64(p2, vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2a, bias), 52))),
                       vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2b, bias), 52)));
    out.v3 = vmulq_f64(vmulq_f64(p3, vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k3a, bias), 52))),
                       vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k3b, bias), 52)));
    return out;
}

static inline __attribute__((always_inline)) f64x8_t neon_dual_exp_8d(f64x8_t z) {
    f64x8_t m = neon_exp_8d(z);
    m.v0 = vnegq_f64(m.v0);
    m.v1 = vnegq_f64(m.v1);
    m.v2 = vnegq_f64(m.v2);
    m.v3 = vnegq_f64(m.v3);
    return neon_exp_8d(m);
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    const float64x2_t min_norm = vdupq_n_f64(u64_to_f64(0x0010000000000000ULL));
    uint64x2_t is_sub = vcgtq_f64(min_norm, x);
    float64x2_t x_sc = vmulq_f64(x, vdupq_n_f64(u64_to_f64(0x4350000000000000ULL)));
    float64x2_t xn = vbslq_f64(is_sub, x_sc, x);
    int64x2_t e_adj = vreinterpretq_s64_u64(vandq_u64(is_sub, vreinterpretq_u64_s64(vdupq_n_s64(-54))));

    uint64x2_t bits = vreinterpretq_u64_f64(xn);
    int64x2_t e = vaddq_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023)), e_adj);
    uint64x2_t mbits = vorrq_u64(vandq_u64(bits, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)), vdupq_n_u64(0x3FF0000000000000ULL));
    float64x2_t m = vreinterpretq_f64_u64(mbits);
    uint64x2_t gt = vcgtq_f64(m, vdupq_n_f64(1.41421356237309504880));
    m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    e = vaddq_s64(e, vreinterpretq_s64_u64(vandq_u64(gt, vdupq_n_u64(1))));
    float64x2_t ef = vcvtq_f64_s64(e);

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t u = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), u2, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), u2, p);
    float64x2_t two_u = vmulq_f64(vdupq_n_f64(2.0), u);
    float64x2_t ln_m = vfmaq_f64(two_u, vmulq_f64(two_u, u2), p);
    const float64x2_t ln2_hi = vdupq_n_f64(u64_to_f64(0x3FE62E42FEFA39EFULL));
    const float64x2_t ln2_lo = vdupq_n_f64(u64_to_f64(0x3C7ABC9E3B39803FULL));
    return vfmaq_f64(vfmaq_f64(ln_m, ef, ln2_lo), ef, ln2_hi);
}

/* 4-way interleaved (8-lane) branchless 2^54 subnormal-safe ln matching ARM64 _ln_8d */
static inline __attribute__((always_inline)) f64x8_t neon_ln_8d(f64x8_t x) {
    const float64x2_t min_norm = vdupq_n_f64(u64_to_f64(0x0010000000000000ULL));
    const float64x2_t two54 = vdupq_n_f64(u64_to_f64(0x4350000000000000ULL));
    const uint64x2_t neg54 = vreinterpretq_u64_s64(vdupq_n_s64(-54));
    const int64x2_t bias = vdupq_n_s64(1023);
    const uint64x2_t mmask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const uint64x2_t ezero = vdupq_n_u64(0x3FF0000000000000ULL);
    const float64x2_t sqrt2 = vdupq_n_f64(1.41421356237309504880);
    const float64x2_t half = vdupq_n_f64(0.5);
    const uint64x2_t uone = vdupq_n_u64(1);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t two = vdupq_n_f64(2.0);
    const float64x2_t ln2_hi = vdupq_n_f64(u64_to_f64(0x3FE62E42FEFA39EFULL));
    const float64x2_t ln2_lo = vdupq_n_f64(u64_to_f64(0x3C7ABC9E3B39803FULL));

    float64x2_t xs[4] = { x.v0, x.v1, x.v2, x.v3 };
    float64x2_t ef[4], u[4], u2[4], p[4];

    for (int i = 0; i < 4; ++i) {
        uint64x2_t is_sub = vcgtq_f64(min_norm, xs[i]);
        float64x2_t xn = vbslq_f64(is_sub, vmulq_f64(xs[i], two54), xs[i]);
        int64x2_t e_adj = vreinterpretq_s64_u64(vandq_u64(is_sub, neg54));
        uint64x2_t bits = vreinterpretq_u64_f64(xn);
        int64x2_t e = vaddq_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), bias), e_adj);
        float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(bits, mmask), ezero));
        uint64x2_t gt = vcgtq_f64(m, sqrt2);
        m = vbslq_f64(gt, vmulq_f64(m, half), m);
        e = vaddq_s64(e, vreinterpretq_s64_u64(vandq_u64(gt, uone)));
        ef[i] = vcvtq_f64_s64(e);
        u[i] = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
        u2[i] = vmulq_f64(u[i], u[i]);
    }
    const float64x2_t r19 = vdupq_n_f64(1.0 / 19.0);
    const float64x2_t r17 = vdupq_n_f64(1.0 / 17.0);
    const float64x2_t r15 = vdupq_n_f64(1.0 / 15.0);
    const float64x2_t r13 = vdupq_n_f64(1.0 / 13.0);
    const float64x2_t r11 = vdupq_n_f64(1.0 / 11.0);
    const float64x2_t r9  = vdupq_n_f64(1.0 / 9.0);
    const float64x2_t r7  = vdupq_n_f64(1.0 / 7.0);
    const float64x2_t r5  = vdupq_n_f64(1.0 / 5.0);
    const float64x2_t r3  = vdupq_n_f64(1.0 / 3.0);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r17, u2[i], r19);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r15, u2[i], p[i]);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r13, u2[i], p[i]);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r11, u2[i], p[i]);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r9,  u2[i], p[i]);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r7,  u2[i], p[i]);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r5,  u2[i], p[i]);
    for (int i = 0; i < 4; ++i) p[i] = vfmaq_f64(r3,  u2[i], p[i]);
    for (int i = 0; i < 4; ++i) {
        float64x2_t two_u = vmulq_f64(two, u[i]);
        float64x2_t ln_m = vfmaq_f64(two_u, vmulq_f64(two_u, u2[i]), p[i]);
        xs[i] = vfmaq_f64(vfmaq_f64(ln_m, ef[i], ln2_lo), ef[i], ln2_hi);
    }
    f64x8_t out = { xs[0], xs[1], xs[2], xs[3] };
    return out;
}

static inline void neon_cos_sin_2d(float64x2_t x, float64x2_t *oc, float64x2_t *os) {
    const float64x2_t inv_pi2 = vdupq_n_f64(0.63661977236758134308);
    const float64x2_t pi2_hi = vdupq_n_f64(u64_to_f64(0x3FF921FB54442D18ULL));
    const float64x2_t pi2_mid = vdupq_n_f64(u64_to_f64(0x3C91A62633145C07ULL));
    const float64x2_t pi2_lo = vdupq_n_f64(u64_to_f64(0xB91F1976B7ED8FBCULL));
    float64x2_t qf = vrndnq_f64(vmulq_f64(x, inv_pi2));
    float64x2_t r = vfmsq_f64(x, qf, pi2_hi);
    r = vfmsq_f64(r, qf, pi2_mid);
    r = vfmsq_f64(r, qf, pi2_lo);
    int64x2_t q = vcvtq_s64_f64(qf);
    float64x2_t r2 = vmulq_f64(r, r);

    float64x2_t s = vdupq_n_f64(1.0 / 355687428096000.0);
    s = vfmaq_f64(vdupq_n_f64(-1.0 / 1307674368000.0), r2, s);
    s = vfmaq_f64(vdupq_n_f64(1.0 / 6227020800.0), r2, s);
    s = vfmaq_f64(vdupq_n_f64(-1.0 / 39916800.0), r2, s);
    s = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), r2, s);
    s = vfmaq_f64(vdupq_n_f64(-1.0 / 5040.0), r2, s);
    s = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r2, s);
    s = vfmaq_f64(vdupq_n_f64(-1.0 / 6.0), r2, s);
    float64x2_t sin_r = vfmaq_f64(r, vmulq_f64(r, r2), s);

    float64x2_t c = vdupq_n_f64(1.0 / 20922789888000.0);
    c = vfmaq_f64(vdupq_n_f64(-1.0 / 87178291200.0), r2, c);
    c = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r2, c);
    c = vfmaq_f64(vdupq_n_f64(-1.0 / 3628800.0), r2, c);
    c = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r2, c);
    c = vfmaq_f64(vdupq_n_f64(-1.0 / 720.0), r2, c);
    c = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r2, c);
    c = vfmaq_f64(vdupq_n_f64(-0.5), r2, c);
    float64x2_t cos_r = vfmaq_f64(vdupq_n_f64(1.0), r2, c);

    uint64x2_t qu = vreinterpretq_u64_s64(q);
    uint64x2_t sw = vtstq_u64(qu, vdupq_n_u64(1));
    float64x2_t cr = vbslq_f64(sw, sin_r, cos_r);
    float64x2_t sr = vbslq_f64(sw, cos_r, sin_r);
    uint64x2_t sgn = vdupq_n_u64(0x8000000000000000ULL);
    uint64x2_t fs = vandq_u64(vtstq_u64(qu, vdupq_n_u64(2)), sgn);
    uint64x2_t fc = vandq_u64(vtstq_u64(vaddq_u64(qu, vdupq_n_u64(1)), vdupq_n_u64(2)), sgn);
    *os = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sr), fs));
    *oc = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cr), fc));
}

/* 4-way interleaved (8-lane) 3-part Cody-Waite cos/sin matching ARM64 _cos_sin_8d */
static inline __attribute__((always_inline)) void neon_cos_sin_8d(f64x8_t x, f64x8_t *oc, f64x8_t *os) {
    const float64x2_t inv_pi2 = vdupq_n_f64(0.63661977236758134308);
    const float64x2_t pi2_hi  = vdupq_n_f64(u64_to_f64(0x3FF921FB54442D18ULL));
    const float64x2_t pi2_mid = vdupq_n_f64(u64_to_f64(0x3C91A62633145C07ULL));
    const float64x2_t pi2_lo  = vdupq_n_f64(u64_to_f64(0xB91F1976B7ED8FBCULL));
    const float64x2_t one = vdupq_n_f64(1.0);
    const uint64x2_t u1 = vdupq_n_u64(1);
    const uint64x2_t u2 = vdupq_n_u64(2);
    const uint64x2_t sgn = vdupq_n_u64(0x8000000000000000ULL);

    float64x2_t xs[4] = { x.v0, x.v1, x.v2, x.v3 };
    float64x2_t r[4], r2[4], s[4], c[4], sin_r[4], cos_r[4];
    int64x2_t q[4];

    for (int i = 0; i < 4; ++i) {
        float64x2_t qf = vrndnq_f64(vmulq_f64(xs[i], inv_pi2));
        float64x2_t ri = vfmsq_f64(xs[i], qf, pi2_hi);
        ri = vfmsq_f64(ri, qf, pi2_mid);
        r[i] = vfmsq_f64(ri, qf, pi2_lo);
        q[i] = vcvtq_s64_f64(qf);
        r2[i] = vmulq_f64(r[i], r[i]);
    }

    const float64x2_t s17 = vdupq_n_f64(1.0 / 355687428096000.0);
    const float64x2_t s15 = vdupq_n_f64(-1.0 / 1307674368000.0);
    const float64x2_t s13 = vdupq_n_f64(1.0 / 6227020800.0);
    const float64x2_t s11 = vdupq_n_f64(-1.0 / 39916800.0);
    const float64x2_t s9  = vdupq_n_f64(1.0 / 362880.0);
    const float64x2_t s7  = vdupq_n_f64(-1.0 / 5040.0);
    const float64x2_t s5  = vdupq_n_f64(1.0 / 120.0);
    const float64x2_t s3  = vdupq_n_f64(-1.0 / 6.0);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s15, r2[i], s17);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s13, r2[i], s[i]);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s11, r2[i], s[i]);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s9,  r2[i], s[i]);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s7,  r2[i], s[i]);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s5,  r2[i], s[i]);
    for (int i = 0; i < 4; ++i) s[i] = vfmaq_f64(s3,  r2[i], s[i]);
    for (int i = 0; i < 4; ++i) sin_r[i] = vfmaq_f64(r[i], vmulq_f64(r[i], r2[i]), s[i]);

    const float64x2_t c16 = vdupq_n_f64(1.0 / 20922789888000.0);
    const float64x2_t c14 = vdupq_n_f64(-1.0 / 87178291200.0);
    const float64x2_t c12 = vdupq_n_f64(1.0 / 479001600.0);
    const float64x2_t c10 = vdupq_n_f64(-1.0 / 3628800.0);
    const float64x2_t c8  = vdupq_n_f64(1.0 / 40320.0);
    const float64x2_t c6  = vdupq_n_f64(-1.0 / 720.0);
    const float64x2_t c4  = vdupq_n_f64(1.0 / 24.0);
    const float64x2_t c2  = vdupq_n_f64(-0.5);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c14, r2[i], c16);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c12, r2[i], c[i]);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c10, r2[i], c[i]);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c8,  r2[i], c[i]);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c6,  r2[i], c[i]);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c4,  r2[i], c[i]);
    for (int i = 0; i < 4; ++i) c[i] = vfmaq_f64(c2,  r2[i], c[i]);
    for (int i = 0; i < 4; ++i) cos_r[i] = vfmaq_f64(one, r2[i], c[i]);

    float64x2_t co[4], so[4];
    for (int i = 0; i < 4; ++i) {
        uint64x2_t qu = vreinterpretq_u64_s64(q[i]);
        uint64x2_t sw = vtstq_u64(qu, u1);
        float64x2_t cr = vbslq_f64(sw, sin_r[i], cos_r[i]);
        float64x2_t sr = vbslq_f64(sw, cos_r[i], sin_r[i]);
        uint64x2_t fs = vandq_u64(vtstq_u64(qu, u2), sgn);
        uint64x2_t fc = vandq_u64(vtstq_u64(vaddq_u64(qu, u1), u2), sgn);
        so[i] = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sr), fs));
        co[i] = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cr), fc));
    }
    oc->v0 = co[0]; oc->v1 = co[1]; oc->v2 = co[2]; oc->v3 = co[3];
    os->v0 = so[0]; os->v1 = so[1]; os->v2 = so[2]; os->v3 = so[3];
}

static inline double fast_exp_1(double x) {
    return vgetq_lane_f64(neon_exp_2d(vdupq_n_f64(x)), 0);
}

static inline double fast_ln_1(double x) {
    return vgetq_lane_f64(neon_ln_2d(vdupq_n_f64(x)), 0);
}

static inline __attribute__((always_inline)) uint64_t sm64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double quickselect_range(double *restrict arr, size_t left, size_t right, size_t k) {
    while (left < right) {
        if (right == left + 1) {
            if (arr[left] > arr[right]) {
                double t = arr[left]; arr[left] = arr[right]; arr[right] = t;
            }
            break;
        }
        size_t mid = (left + right) >> 1;
        double a = arr[left], b = arr[mid], c = arr[right];
        if (a > b) { double t = a; a = b; b = t; }
        if (b > c) { double t = b; b = c; c = t; }
        if (a > b) { double t = a; a = b; b = t; }
        arr[left] = a; arr[mid] = b; arr[right] = c;
        double pivot = b;
        size_t i = left, j = right;
        for (;;) {
            while (arr[i] < pivot) ++i;
            while (arr[j] > pivot) --j;
            if (i > j) break;
            double t = arr[i]; arr[i] = arr[j]; arr[j] = t;
            ++i;
            if (j == 0) break;
            --j;
        }
        if (k <= j) right = j;
        else if (k >= i) left = i;
        else break;
    }
    return arr[k];
}

static void compute_fan_stats(double *restrict arr, size_t M, double out5[5]) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0), s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 8 <= M; i += 8) {
        s0 = vaddq_f64(s0, vld1q_f64(arr + i));
        s1 = vaddq_f64(s1, vld1q_f64(arr + i + 2));
        s2 = vaddq_f64(s2, vld1q_f64(arr + i + 4));
        s3 = vaddq_f64(s3, vld1q_f64(arr + i + 6));
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    for (; i < M; ++i) sum += arr[i];
    out5[0] = sum / (double)M;
    size_t right = M - 1;
    double dm = (double)right;
    size_t k05 = (size_t)(0.05 * dm);
    size_t k50 = (size_t)(0.50 * dm);
    size_t k95 = (size_t)(0.95 * dm);
    size_t k995 = (size_t)(0.995 * dm);
    /* Matched incremental-range Quickselect narrowing left monotonically */
    out5[1] = quickselect_range(arr, 0, right, k05);
    out5[2] = quickselect_range(arr, k05, right, k50);
    out5[3] = quickselect_range(arr, k50, right, k95);
    out5[4] = quickselect_range(arr, k95, right, k995);
}

static void life_exp_scalar(const double *mx, uint32_t A, uint32_t x_ann, double *e0, double *eann) {
    double l_surv = 1.0, T0 = 0.0, Tann = 0.0, lann = 1.0;
    for (uint32_t x = 0; x < A - 1; ++x) {
        if (x == x_ann) lann = l_surv;
        double p = fast_exp_1(-mx[x]);
        double l_next = l_surv * p;
        double a_sep = (x == 0) ? 0.1 : 0.5;
        double Lx = l_surv * a_sep + l_next * (1.0 - a_sep);
        T0 += Lx;
        if (x >= x_ann) Tann += Lx;
        l_surv = l_next;
    }
    double L_last = l_surv / mx[A - 1];
    *e0 = T0 + L_last;
    *eann = (Tann + L_last) / lann;
}

static double static_annuity_scalar(const double *mx, uint32_t A, uint32_t x_ann, double v_disc) {
    double S = 1.0, vk = 1.0, ann = 0.0;
    for (uint32_t x = x_ann; x < A - 1; ++x) {
        S *= fast_exp_1(-mx[x]);
        vk *= v_disc;
        ann += vk * S;
    }
    double p_tail = fast_exp_1(-mx[A - 1]);
    double vp = v_disc * p_tail;
    ann += S * (vk * vp) / (1.0 - vp);
    return ann;
}

static double poisson_deviance(const double *D, const double *E, const double *a, const double *b, const double *k, uint32_t A, uint32_t T) {
    double acc = 0.0;
    for (uint32_t x = 0; x < A; ++x) {
        for (uint32_t t = 0; t < T; ++t) {
            size_t idx = (size_t)x * T + t;
            double dh = E[idx] * fast_exp_1(a[x] + b[x] * k[t]);
            double d = D[idx];
            acc += d * fast_ln_1(d / dh) - (d - dh);
        }
    }
    return 2.0 * acc;
}

/* 4-way interleaved (8-path) SplitMix64 + neon_ln_8d + neon_cos_sin_8d matching ARM64 _boxmuller_8d */
static inline __attribute__((always_inline)) void boxmuller_8_neon(uint64_t *restrict st, f64x8_t *restrict zc, f64x8_t *restrict zs) {
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t scale = vdupq_n_f64(1.11022302462515654042e-16);
    const float64x2_t neg2 = vdupq_n_f64(-2.0);
    const float64x2_t twopi = vdupq_n_f64(6.28318530717958647693);
    float64x2_t u1v[4], u2v[4];

    for (int p = 0; p < 4; ++p) {
        uint64_t s0 = st[2 * p] + 0x9E3779B97F4A7C15ULL;
        uint64_t s1 = st[2 * p + 1] + 0x9E3779B97F4A7C15ULL;
        uint64x2_t q1 = vsetq_lane_u64(sm64_mix(s1) >> 11, vdupq_n_u64(sm64_mix(s0) >> 11), 1);
        u1v[p] = vmulq_f64(vaddq_f64(vcvtq_f64_u64(q1), half), scale);

        s0 += 0x9E3779B97F4A7C15ULL;
        s1 += 0x9E3779B97F4A7C15ULL;
        st[2 * p] = s0;
        st[2 * p + 1] = s1;
        uint64x2_t q2 = vsetq_lane_u64(sm64_mix(s1) >> 11, vdupq_n_u64(sm64_mix(s0) >> 11), 1);
        u2v[p] = vmulq_f64(vaddq_f64(vcvtq_f64_u64(q2), half), scale);
    }

    f64x8_t u1 = { u1v[0], u1v[1], u1v[2], u1v[3] };
    f64x8_t lu = neon_ln_8d(u1);
    float64x2_t r0 = vsqrtq_f64(vmulq_f64(neg2, lu.v0));
    float64x2_t r1 = vsqrtq_f64(vmulq_f64(neg2, lu.v1));
    float64x2_t r2 = vsqrtq_f64(vmulq_f64(neg2, lu.v2));
    float64x2_t r3 = vsqrtq_f64(vmulq_f64(neg2, lu.v3));

    f64x8_t ang = {
        vmulq_f64(twopi, u2v[0]), vmulq_f64(twopi, u2v[1]),
        vmulq_f64(twopi, u2v[2]), vmulq_f64(twopi, u2v[3])
    };
    f64x8_t c, s;
    neon_cos_sin_8d(ang, &c, &s);

    zc->v0 = vmulq_f64(r0, c.v0); zc->v1 = vmulq_f64(r1, c.v1);
    zc->v2 = vmulq_f64(r2, c.v2); zc->v3 = vmulq_f64(r3, c.v3);
    zs->v0 = vmulq_f64(r0, s.v0); zs->v1 = vmulq_f64(r1, s.v1);
    zs->v2 = vmulq_f64(r2, s.v2); zs->v3 = vmulq_f64(r3, s.v3);
}

static void run_mc_stage(
    uint32_t A, uint32_t T, uint32_t H, uint32_t x_ann, uint32_t M,
    uint64_t seed, double v_disc,
    const double *restrict a_bdv, const double *restrict b_bdv,
    const double *restrict k_bdv, const double *restrict vpow,
    double *restrict kpm, double *restrict kpsq,
    double *restrict e0H_arr, double *restrict e65H_arr,
    double *restrict e65C_arr, double *restrict a65_arr,
    double *restrict kH_arr,
    double *restrict sc,
    double *restrict out_rwd_mu, double *restrict out_rwd_sig, double *restrict out_rwd_semu
) {
    double rwd_mu = (k_bdv[T - 1] - k_bdv[0]) / (double)(T - 1);
    double s2 = 0.0;
    for (uint32_t t = 1; t < T; ++t) {
        double dk = (k_bdv[t] - k_bdv[t - 1]) - rwd_mu;
        s2 += dk * dk;
    }
    double rwd_var = s2 / (double)(T - 2);
    double rwd_sig = sqrt(rwd_var > 0.0 ? rwd_var : 0.0);
    double rwd_semu = rwd_sig / sqrt((double)(T - 1));
    *out_rwd_mu = rwd_mu;
    *out_rwd_sig = rwd_sig;
    *out_rwd_semu = rwd_semu;
    for (uint32_t h = 0; h < H; ++h) { kpm[h] = 0.0; kpsq[h] = 0.0; }

    f64x8_t k_chunk[80];
    const float64x2_t v_mu0 = vdupq_n_f64(rwd_mu);
    const float64x2_t v_semu = vdupq_n_f64(rwd_semu);
    const float64x2_t v_sig = vdupq_n_f64(rwd_sig);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_half = vdupq_n_f64(0.5);
    const float64x2_t v_zero = vdupq_n_f64(0.0);
    const float64x2_t v_d = vdupq_n_f64(v_disc);
    const float64x2_t v_asep0 = vdupq_n_f64(0.1);
    const float64x2_t v_1p4 = vdupq_n_f64(1.4);
    const float64x2_t v_klast = vdupq_n_f64(k_bdv[T - 1]);

    for (uint32_t m = 0; m < M; m += 8) {
        uint32_t act = (M - m < 8) ? (M - m) : 8;
        uint64_t st[8];
        for (uint32_t l = 0; l < 8; ++l) {
            st[l] = sm64_mix(seed ^ ((uint64_t)(m + l + 1) * 0x9E3779B97F4A7C15ULL));
        }
        f64x8_t mu_p, spare;
        boxmuller_8_neon(st, &mu_p, &spare);
        mu_p.v0 = vfmaq_f64(v_mu0, v_semu, mu_p.v0);
        mu_p.v1 = vfmaq_f64(v_mu0, v_semu, mu_p.v1);
        mu_p.v2 = vfmaq_f64(v_mu0, v_semu, mu_p.v2);
        mu_p.v3 = vfmaq_f64(v_mu0, v_semu, mu_p.v3);
        f64x8_t kcur = { v_klast, v_klast, v_klast, v_klast };

        for (uint32_t h = 0; h < H; ++h) {
            f64x8_t eps;
            if ((h & 1) == 0) {
                eps = spare;
            } else {
                boxmuller_8_neon(st, &eps, &spare);
            }
            kcur.v0 = vfmaq_f64(vaddq_f64(kcur.v0, mu_p.v0), v_sig, eps.v0);
            kcur.v1 = vfmaq_f64(vaddq_f64(kcur.v1, mu_p.v1), v_sig, eps.v1);
            kcur.v2 = vfmaq_f64(vaddq_f64(kcur.v2, mu_p.v2), v_sig, eps.v2);
            kcur.v3 = vfmaq_f64(vaddq_f64(kcur.v3, mu_p.v3), v_sig, eps.v3);
            k_chunk[h] = kcur;
            if (act == 8) {
                float64x2_t sm = vaddq_f64(vaddq_f64(kcur.v0, kcur.v1), vaddq_f64(kcur.v2, kcur.v3));
                float64x2_t sq = vaddq_f64(
                    vaddq_f64(vmulq_f64(kcur.v0, kcur.v0), vmulq_f64(kcur.v1, kcur.v1)),
                    vaddq_f64(vmulq_f64(kcur.v2, kcur.v2), vmulq_f64(kcur.v3, kcur.v3)));
                kpm[h] += vaddvq_f64(sm);
                kpsq[h] += vaddvq_f64(sq);
            } else {
                double tmp[8];
                vst1q_f64(tmp + 0, kcur.v0); vst1q_f64(tmp + 2, kcur.v1);
                vst1q_f64(tmp + 4, kcur.v2); vst1q_f64(tmp + 6, kcur.v3);
                for (uint32_t l = 0; l < act; ++l) {
                    kpm[h] += tmp[l]; kpsq[h] += tmp[l] * tmp[l];
                }
            }
        }

        /* Cohort: matched telescoped survival + inlined fused dual neon_exp_8d */
        f64x8_t S = { v_one, v_one, v_one, v_one };
        f64x8_t ecoh = { v_half, v_half, v_half, v_half };
        f64x8_t a65 = { v_zero, v_zero, v_zero, v_zero };
        for (uint32_t k_step = 0; k_step < A - 1 - x_ann; ++k_step) {
            uint32_t age = x_ann + k_step;
            uint32_t hi = (k_step < H - 1) ? k_step : (H - 1);
            float64x2_t va = vdupq_n_f64(a_bdv[age]);
            float64x2_t vb = vdupq_n_f64(b_bdv[age]);
            float64x2_t vp = vdupq_n_f64(vpow[k_step]);
            f64x8_t kc = k_chunk[hi];
            f64x8_t z = {
                vfmaq_f64(va, vb, kc.v0), vfmaq_f64(va, vb, kc.v1),
                vfmaq_f64(va, vb, kc.v2), vfmaq_f64(va, vb, kc.v3)
            };
            f64x8_t p = neon_dual_exp_8d(z);
            S.v0 = vmulq_f64(S.v0, p.v0); ecoh.v0 = vaddq_f64(ecoh.v0, S.v0); a65.v0 = vfmaq_f64(a65.v0, vp, S.v0);
            S.v1 = vmulq_f64(S.v1, p.v1); ecoh.v1 = vaddq_f64(ecoh.v1, S.v1); a65.v1 = vfmaq_f64(a65.v1, vp, S.v1);
            S.v2 = vmulq_f64(S.v2, p.v2); ecoh.v2 = vaddq_f64(ecoh.v2, S.v2); a65.v2 = vfmaq_f64(a65.v2, vp, S.v2);
            S.v3 = vmulq_f64(S.v3, p.v3); ecoh.v3 = vaddq_f64(ecoh.v3, S.v3); a65.v3 = vfmaq_f64(a65.v3, vp, S.v3);
        }
        {
            uint32_t k_step = A - 1 - x_ann;
            uint32_t hi = (k_step < H - 1) ? k_step : (H - 1);
            float64x2_t va = vdupq_n_f64(a_bdv[A - 1]);
            float64x2_t vb = vdupq_n_f64(b_bdv[A - 1]);
            float64x2_t vpn = vdupq_n_f64(vpow[k_step]);
            f64x8_t kc = k_chunk[hi];
            f64x8_t z = {
                vfmaq_f64(va, vb, kc.v0), vfmaq_f64(va, vb, kc.v1),
                vfmaq_f64(va, vb, kc.v2), vfmaq_f64(va, vb, kc.v3)
            };
            f64x8_t mt = neon_exp_8d(z);
            f64x8_t nmt = { vnegq_f64(mt.v0), vnegq_f64(mt.v1), vnegq_f64(mt.v2), vnegq_f64(mt.v3) };
            f64x8_t pt = neon_exp_8d(nmt);

            ecoh.v0 = vaddq_f64(vfmsq_f64(ecoh.v0, S.v0, v_half), vdivq_f64(S.v0, mt.v0));
            ecoh.v1 = vaddq_f64(vfmsq_f64(ecoh.v1, S.v1, v_half), vdivq_f64(S.v1, mt.v1));
            ecoh.v2 = vaddq_f64(vfmsq_f64(ecoh.v2, S.v2, v_half), vdivq_f64(S.v2, mt.v2));
            ecoh.v3 = vaddq_f64(vfmsq_f64(ecoh.v3, S.v3, v_half), vdivq_f64(S.v3, mt.v3));

            a65.v0 = vaddq_f64(a65.v0, vdivq_f64(vmulq_f64(S.v0, vmulq_f64(vpn, pt.v0)), vsubq_f64(v_one, vmulq_f64(v_d, pt.v0))));
            a65.v1 = vaddq_f64(a65.v1, vdivq_f64(vmulq_f64(S.v1, vmulq_f64(vpn, pt.v1)), vsubq_f64(v_one, vmulq_f64(v_d, pt.v1))));
            a65.v2 = vaddq_f64(a65.v2, vdivq_f64(vmulq_f64(S.v2, vmulq_f64(vpn, pt.v2)), vsubq_f64(v_one, vmulq_f64(v_d, pt.v2))));
            a65.v3 = vaddq_f64(a65.v3, vdivq_f64(vmulq_f64(S.v3, vmulq_f64(vpn, pt.v3)), vsubq_f64(v_one, vmulq_f64(v_d, pt.v3))));

            if (act == 8) {
                vst1q_f64(e65C_arr + m + 0, ecoh.v0); vst1q_f64(e65C_arr + m + 2, ecoh.v1);
                vst1q_f64(e65C_arr + m + 4, ecoh.v2); vst1q_f64(e65C_arr + m + 6, ecoh.v3);
                vst1q_f64(a65_arr + m + 0, a65.v0); vst1q_f64(a65_arr + m + 2, a65.v1);
                vst1q_f64(a65_arr + m + 4, a65.v2); vst1q_f64(a65_arr + m + 6, a65.v3);
            } else {
                double te[8], ta[8];
                vst1q_f64(te + 0, ecoh.v0); vst1q_f64(te + 2, ecoh.v1); vst1q_f64(te + 4, ecoh.v2); vst1q_f64(te + 6, ecoh.v3);
                vst1q_f64(ta + 0, a65.v0);  vst1q_f64(ta + 2, a65.v1);  vst1q_f64(ta + 4, a65.v2);  vst1q_f64(ta + 6, a65.v3);
                for (uint32_t l = 0; l < act; ++l) { e65C_arr[m + l] = te[l]; a65_arr[m + l] = ta[l]; }
            }
        }

        /* Period H: matched peeled age-0 + branch-free telescoped survival */
        f64x8_t lp, Srun, T0at65, l65;
        {
            float64x2_t va = vdupq_n_f64(a_bdv[0]), vb = vdupq_n_f64(b_bdv[0]);
            f64x8_t z = {
                vfmaq_f64(va, vb, kcur.v0), vfmaq_f64(va, vb, kcur.v1),
                vfmaq_f64(va, vb, kcur.v2), vfmaq_f64(va, vb, kcur.v3)
            };
            lp = neon_dual_exp_8d(z);
            Srun.v0 = vfmaq_f64(v_asep0, v_1p4, lp.v0);
            Srun.v1 = vfmaq_f64(v_asep0, v_1p4, lp.v1);
            Srun.v2 = vfmaq_f64(v_asep0, v_1p4, lp.v2);
            Srun.v3 = vfmaq_f64(v_asep0, v_1p4, lp.v3);
        }
        if (x_ann == 0) {
            l65 = (f64x8_t){ v_one, v_one, v_one, v_one };
            T0at65 = (f64x8_t){ v_zero, v_zero, v_zero, v_zero };
        }
        for (uint32_t x = 1; x < x_ann; ++x) {
            float64x2_t va = vdupq_n_f64(a_bdv[x]), vb = vdupq_n_f64(b_bdv[x]);
            f64x8_t z = {
                vfmaq_f64(va, vb, kcur.v0), vfmaq_f64(va, vb, kcur.v1),
                vfmaq_f64(va, vb, kcur.v2), vfmaq_f64(va, vb, kcur.v3)
            };
            f64x8_t p = neon_dual_exp_8d(z);
            lp.v0 = vmulq_f64(lp.v0, p.v0); Srun.v0 = vaddq_f64(Srun.v0, lp.v0);
            lp.v1 = vmulq_f64(lp.v1, p.v1); Srun.v1 = vaddq_f64(Srun.v1, lp.v1);
            lp.v2 = vmulq_f64(lp.v2, p.v2); Srun.v2 = vaddq_f64(Srun.v2, lp.v2);
            lp.v3 = vmulq_f64(lp.v3, p.v3); Srun.v3 = vaddq_f64(Srun.v3, lp.v3);
        }
        if (x_ann > 0) {
            l65 = lp;
            T0at65.v0 = vfmsq_f64(Srun.v0, lp.v0, v_half);
            T0at65.v1 = vfmsq_f64(Srun.v1, lp.v1, v_half);
            T0at65.v2 = vfmsq_f64(Srun.v2, lp.v2, v_half);
            T0at65.v3 = vfmsq_f64(Srun.v3, lp.v3, v_half);
        }
        uint32_t x_start = (x_ann > 1) ? x_ann : 1;
        for (uint32_t x = x_start; x < A - 1; ++x) {
            float64x2_t va = vdupq_n_f64(a_bdv[x]), vb = vdupq_n_f64(b_bdv[x]);
            f64x8_t z = {
                vfmaq_f64(va, vb, kcur.v0), vfmaq_f64(va, vb, kcur.v1),
                vfmaq_f64(va, vb, kcur.v2), vfmaq_f64(va, vb, kcur.v3)
            };
            f64x8_t p = neon_dual_exp_8d(z);
            lp.v0 = vmulq_f64(lp.v0, p.v0); Srun.v0 = vaddq_f64(Srun.v0, lp.v0);
            lp.v1 = vmulq_f64(lp.v1, p.v1); Srun.v1 = vaddq_f64(Srun.v1, lp.v1);
            lp.v2 = vmulq_f64(lp.v2, p.v2); Srun.v2 = vaddq_f64(Srun.v2, lp.v2);
            lp.v3 = vmulq_f64(lp.v3, p.v3); Srun.v3 = vaddq_f64(Srun.v3, lp.v3);
        }
        {
            float64x2_t va = vdupq_n_f64(a_bdv[A - 1]), vb = vdupq_n_f64(b_bdv[A - 1]);
            f64x8_t z = {
                vfmaq_f64(va, vb, kcur.v0), vfmaq_f64(va, vb, kcur.v1),
                vfmaq_f64(va, vb, kcur.v2), vfmaq_f64(va, vb, kcur.v3)
            };
            f64x8_t ml = neon_exp_8d(z);
            f64x8_t e0v, e65v;
            e0v.v0 = vaddq_f64(vfmsq_f64(Srun.v0, lp.v0, v_half), vdivq_f64(lp.v0, ml.v0));
            e0v.v1 = vaddq_f64(vfmsq_f64(Srun.v1, lp.v1, v_half), vdivq_f64(lp.v1, ml.v1));
            e0v.v2 = vaddq_f64(vfmsq_f64(Srun.v2, lp.v2, v_half), vdivq_f64(lp.v2, ml.v2));
            e0v.v3 = vaddq_f64(vfmsq_f64(Srun.v3, lp.v3, v_half), vdivq_f64(lp.v3, ml.v3));

            e65v.v0 = vdivq_f64(vsubq_f64(e0v.v0, T0at65.v0), l65.v0);
            e65v.v1 = vdivq_f64(vsubq_f64(e0v.v1, T0at65.v1), l65.v1);
            e65v.v2 = vdivq_f64(vsubq_f64(e0v.v2, T0at65.v2), l65.v2);
            e65v.v3 = vdivq_f64(vsubq_f64(e0v.v3, T0at65.v3), l65.v3);

            if (act == 8) {
                vst1q_f64(e0H_arr + m + 0, e0v.v0); vst1q_f64(e0H_arr + m + 2, e0v.v1);
                vst1q_f64(e0H_arr + m + 4, e0v.v2); vst1q_f64(e0H_arr + m + 6, e0v.v3);
                vst1q_f64(e65H_arr + m + 0, e65v.v0); vst1q_f64(e65H_arr + m + 2, e65v.v1);
                vst1q_f64(e65H_arr + m + 4, e65v.v2); vst1q_f64(e65H_arr + m + 6, e65v.v3);
                vst1q_f64(kH_arr + m + 0, kcur.v0); vst1q_f64(kH_arr + m + 2, kcur.v1);
                vst1q_f64(kH_arr + m + 4, kcur.v2); vst1q_f64(kH_arr + m + 6, kcur.v3);
            } else {
                double t0a[8], t65a[8], tk[8];
                vst1q_f64(t0a + 0, e0v.v0); vst1q_f64(t0a + 2, e0v.v1); vst1q_f64(t0a + 4, e0v.v2); vst1q_f64(t0a + 6, e0v.v3);
                vst1q_f64(t65a + 0, e65v.v0); vst1q_f64(t65a + 2, e65v.v1); vst1q_f64(t65a + 4, e65v.v2); vst1q_f64(t65a + 6, e65v.v3);
                vst1q_f64(tk + 0, kcur.v0); vst1q_f64(tk + 2, kcur.v1); vst1q_f64(tk + 4, kcur.v2); vst1q_f64(tk + 6, kcur.v3);
                for (uint32_t l = 0; l < act; ++l) {
                    e0H_arr[m + l] = t0a[l]; e65H_arr[m + l] = t65a[l]; kH_arr[m + l] = tk[l];
                }
            }
        }
    }
    for (uint32_t h = 0; h < H; ++h) {
        double mn = kpm[h] / (double)M;
        double vr = (kpsq[h] / (double)M) - mn * mn;
        kpm[h] = mn; kpsq[h] = sqrt(vr > 0.0 ? vr : 0.0);
    }

    memset(sc, 0, 48 * sizeof(double));
    compute_fan_stats(e0H_arr, M, sc + 12);
    compute_fan_stats(e65H_arr, M, sc + 17);
    compute_fan_stats(e65C_arr, M, sc + 22);
    compute_fan_stats(a65_arr, M, sc + 27);
    compute_fan_stats(kH_arr, M, sc + 34);
    sc[32] = sc[31] - sc[27];
    sc[33] = 100.0 * sc[32] / sc[27];
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_BAD_ARGC;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return EXIT_INPUT_IO;
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) { close(in_fd); return EXIT_INPUT_IO; }

    if (st_in.st_size < 64 || st_in.st_size > 64 * 1024 * 1024) {
        close(in_fd); return EXIT_BAD_DIMS;
    }
    size_t in_sz = (size_t)st_in.st_size;
    uint8_t *in_buf = mmap(NULL, in_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) { close(in_fd); return EXIT_INPUT_IO; }
    if (read_all(in_fd, in_buf, in_sz) != 0) { close(in_fd); return EXIT_INPUT_IO; }

    uint64_t magic, seed, reserved;
    uint32_t ver, mode, A, T, H, x_ann, M, n_bdv;
    double disc;
    memcpy(&magic, in_buf + 0, 8);
    memcpy(&ver, in_buf + 8, 4);
    memcpy(&mode, in_buf + 12, 4);
    memcpy(&A, in_buf + 16, 4);
    memcpy(&T, in_buf + 20, 4);
    memcpy(&H, in_buf + 24, 4);
    memcpy(&x_ann, in_buf + 28, 4);
    memcpy(&M, in_buf + 32, 4);
    memcpy(&n_bdv, in_buf + 36, 4);
    memcpy(&disc, in_buf + 40, 8);
    memcpy(&seed, in_buf + 48, 8);
    memcpy(&reserved, in_buf + 56, 8);

    uint64_t expect_magic;
    memcpy(&expect_magic, "LCRTIN01", 8);
    if (magic != expect_magic || ver != 1 || reserved != 0 || (mode != 0 && mode != 1 && mode != 99)) {
        close(in_fd); return EXIT_BAD_HEADER;
    }

    uint8_t *out_buf = NULL;
    size_t out_sz = 0;

    if (mode == 1 || mode == 99) {
        uint32_t N = A;
        if (N < 1 || N > 65536 || T || H || x_ann || M || n_bdv || in_sz != 64 + 24ULL * N) {
            close(in_fd); return EXIT_BAD_DIMS;
        }
        if (check_finite_buf(&disc, 1)) { close(in_fd); return EXIT_BAD_DOMAIN; }
        if (disc != 0.0) { close(in_fd); return EXIT_BAD_DIMS; }

        const double *ln_in = (const double *)(in_buf + 64);
        const double *exp_in = ln_in + N;
        const double *trig_in = exp_in + N;
        if (check_pos_finite_buf(ln_in, N) || check_finite_buf(exp_in, N) || check_finite_buf(trig_in, N)) {
            close(in_fd); return EXIT_BAD_DOMAIN;
        }
        for (uint32_t i = 0; i < N; ++i) {
            if (fabs(trig_in[i]) > 1e7) { close(in_fd); return EXIT_BAD_DOMAIN; }
        }
        out_sz = 64 + 32ULL * N;
        out_buf = mmap(NULL, out_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (out_buf == MAP_FAILED) { close(in_fd); return EXIT_OUTPUT_IO; }
        double *ln_out = (double *)(out_buf + 64);
        double *exp_out = ln_out + N;
        double *cos_out = exp_out + N;
        double *sin_out = cos_out + N;
        uint64_t t0 = read_cntvct();
        if (mode == 99) {
            uint32_t i = 0;
            for (; i + 8 <= N; i += 8) {
                f64x8_t lv = { vld1q_f64(ln_in + i), vld1q_f64(ln_in + i + 2), vld1q_f64(ln_in + i + 4), vld1q_f64(ln_in + i + 6) };
                lv = neon_ln_8d(lv);
                vst1q_f64(ln_out + i, lv.v0); vst1q_f64(ln_out + i + 2, lv.v1);
                vst1q_f64(ln_out + i + 4, lv.v2); vst1q_f64(ln_out + i + 6, lv.v3);

                f64x8_t ev = { vld1q_f64(exp_in + i), vld1q_f64(exp_in + i + 2), vld1q_f64(exp_in + i + 4), vld1q_f64(exp_in + i + 6) };
                ev = neon_exp_8d(ev);
                vst1q_f64(exp_out + i, ev.v0); vst1q_f64(exp_out + i + 2, ev.v1);
                vst1q_f64(exp_out + i + 4, ev.v2); vst1q_f64(exp_out + i + 6, ev.v3);

                f64x8_t tv = { vld1q_f64(trig_in + i), vld1q_f64(trig_in + i + 2), vld1q_f64(trig_in + i + 4), vld1q_f64(trig_in + i + 6) };
                f64x8_t cv, sv;
                neon_cos_sin_8d(tv, &cv, &sv);
                vst1q_f64(cos_out + i, cv.v0); vst1q_f64(cos_out + i + 2, cv.v1);
                vst1q_f64(cos_out + i + 4, cv.v2); vst1q_f64(cos_out + i + 6, cv.v3);
                vst1q_f64(sin_out + i, sv.v0); vst1q_f64(sin_out + i + 2, sv.v1);
                vst1q_f64(sin_out + i + 4, sv.v2); vst1q_f64(sin_out + i + 6, sv.v3);
            }
            if (i < N) {
                double lb[8] = {1, 1, 1, 1, 1, 1, 1, 1};
                double eb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                double tb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                double cb[8], sb[8];
                uint32_t rem = N - i;
                for (uint32_t k = 0; k < rem; ++k) {
                    lb[k] = ln_in[i + k];
                    eb[k] = exp_in[i + k];
                    tb[k] = trig_in[i + k];
                }
                f64x8_t lv = neon_ln_8d((f64x8_t){ vld1q_f64(lb), vld1q_f64(lb + 2), vld1q_f64(lb + 4), vld1q_f64(lb + 6) });
                f64x8_t ev = neon_exp_8d((f64x8_t){ vld1q_f64(eb), vld1q_f64(eb + 2), vld1q_f64(eb + 4), vld1q_f64(eb + 6) });
                f64x8_t cv, sv;
                neon_cos_sin_8d((f64x8_t){ vld1q_f64(tb), vld1q_f64(tb + 2), vld1q_f64(tb + 4), vld1q_f64(tb + 6) }, &cv, &sv);
                vst1q_f64(lb, lv.v0); vst1q_f64(lb + 2, lv.v1); vst1q_f64(lb + 4, lv.v2); vst1q_f64(lb + 6, lv.v3);
                vst1q_f64(eb, ev.v0); vst1q_f64(eb + 2, ev.v1); vst1q_f64(eb + 4, ev.v2); vst1q_f64(eb + 6, ev.v3);
                vst1q_f64(cb, cv.v0); vst1q_f64(cb + 2, cv.v1); vst1q_f64(cb + 4, cv.v2); vst1q_f64(cb + 6, cv.v3);
                vst1q_f64(sb, sv.v0); vst1q_f64(sb + 2, sv.v1); vst1q_f64(sb + 4, sv.v2); vst1q_f64(sb + 6, sv.v3);
                for (uint32_t k = 0; k < rem; ++k) {
                    ln_out[i + k] = lb[k];
                    exp_out[i + k] = eb[k];
                    cos_out[i + k] = cb[k];
                    sin_out[i + k] = sb[k];
                }
            }
        } else {
            uint32_t i = 0;
            for (; i + 1 < N; i += 2) {
                vst1q_f64(ln_out + i, neon_ln_2d(vld1q_f64(ln_in + i)));
                vst1q_f64(exp_out + i, neon_exp_2d(vld1q_f64(exp_in + i)));
                float64x2_t vc, vs;
                neon_cos_sin_2d(vld1q_f64(trig_in + i), &vc, &vs);
                vst1q_f64(cos_out + i, vc);
                vst1q_f64(sin_out + i, vs);
            }
            if (i < N) {
                ln_out[i] = fast_ln_1(ln_in[i]);
                exp_out[i] = fast_exp_1(exp_in[i]);
                float64x2_t vc, vs;
                neon_cos_sin_2d(vdupq_n_f64(trig_in[i]), &vc, &vs);
                cos_out[i] = vgetq_lane_f64(vc, 0);
                sin_out[i] = vgetq_lane_f64(vs, 0);
            }
        }
        uint64_t t1 = read_cntvct();
        if (check_finite_buf(ln_out, 4ULL * N)) { close(in_fd); return EXIT_NONFINITE_OUTPUT; }
        memcpy(out_buf + 0, "LCRTOUT1", 8);
        uint32_t z0 = 0, one = 1;
        uint64_t dt = t1 - t0, fq = read_cntfrq(), z64 = 0;
        memcpy(out_buf + 8, &one, 4); memcpy(out_buf + 12, &mode, 4);
        memcpy(out_buf + 16, &N, 4); memcpy(out_buf + 20, &z0, 4);
        memcpy(out_buf + 24, &z0, 4); memcpy(out_buf + 28, &z0, 4);
        memcpy(out_buf + 32, &dt, 8); memcpy(out_buf + 40, &fq, 8);
        memcpy(out_buf + 48, &z64, 8); memcpy(out_buf + 56, &z64, 8);
    } else {
        if (A < 2 || A > 128 || T < 3 || T > 256 || H < 1 || H > 80 || x_ann >= A - 1 ||
            M < 1 || M > 200000 || n_bdv < 1 || n_bdv > 500 || in_sz != 64 + 16ULL * A * T) {
            close(in_fd); return EXIT_BAD_DIMS;
        }
        const double *D = (const double *)(in_buf + 64);
        const double *E = D + (size_t)A * T;
        if (check_finite_buf(&disc, 1) || disc < 0.0 || disc > 0.50 ||
            check_pos_finite_buf(D, (size_t)A * T) || check_pos_finite_buf(E, (size_t)A * T)) {
            close(in_fd); return EXIT_BAD_DOMAIN;
        }

        size_t arena_sz = 2 * 1024 * 1024 + 40ULL * (M + 16);
        uint8_t *arena = mmap(NULL, arena_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (arena == MAP_FAILED) { close(in_fd); return EXIT_OUTPUT_IO; }
        for (size_t off = 0; off < arena_sz; off += 16384) arena[off] = 0;

        size_t cur = 0;
        #define CARVE(ptr, bytes) do { ptr = (double *)(arena + cur); cur += (((bytes) + 63ULL) & ~63ULL); } while (0)
        double *logm, *Z, *G, *a_lc, *b_lc, *k_svd, *k_lc2, *D_tot;
        double *a_bdv, *b_bdv, *k_bdv, *u_vec, *v_vec, *w_vec, *kpm, *kpsq, *vpow;
        double *e0H_arr, *e65H_arr, *e65C_arr, *a65_arr, *kH_arr;
        CARVE(logm, 128 * 256 * 8); CARVE(Z, 128 * 256 * 8); CARVE(G, 256 * 256 * 8);
        CARVE(a_lc, 128 * 8); CARVE(b_lc, 128 * 8);
        CARVE(k_svd, 256 * 8); CARVE(k_lc2, 256 * 8); CARVE(D_tot, 256 * 8);
        CARVE(a_bdv, 128 * 8); CARVE(b_bdv, 128 * 8); CARVE(k_bdv, 256 * 8);
        CARVE(u_vec, 128 * 8); CARVE(v_vec, 256 * 8); CARVE(w_vec, 256 * 8);
        CARVE(kpm, 128 * 8); CARVE(kpsq, 128 * 8); CARVE(vpow, 128 * 8);
        out_buf = arena + cur; cur += 32768;
        CARVE(e0H_arr, (M + 16ULL) * 8); CARVE(e65H_arr, (M + 16ULL) * 8);
        CARVE(e65C_arr, (M + 16ULL) * 8); CARVE(a65_arr, (M + 16ULL) * 8);
        CARVE(kH_arr, (M + 16ULL) * 8);
        #undef CARVE
        out_sz = 64 + 384 + 8ULL * (4ULL * A + 3ULL * T + 2ULL * H);

        uint64_t t0 = read_cntvct();

        /* Stage 1: Lee-Carter SVD (NEON ln) */
        size_t AT = (size_t)A * T, idx_i = 0;
        for (; idx_i + 1 < AT; idx_i += 2) {
            vst1q_f64(logm + idx_i, neon_ln_2d(vdivq_f64(vld1q_f64(D + idx_i), vld1q_f64(E + idx_i))));
        }
        if (idx_i < AT) logm[idx_i] = fast_ln_1(D[idx_i] / E[idx_i]);

        double frob2 = 0.0;
        for (uint32_t x = 0; x < A; ++x) {
            double s = 0.0;
            for (uint32_t t = 0; t < T; ++t) s += logm[x * T + t];
            a_lc[x] = s / (double)T;
            for (uint32_t t = 0; t < T; ++t) {
                double z = logm[x * T + t] - a_lc[x];
                Z[x * T + t] = z; frob2 += z * z;
            }
        }
        for (uint32_t i = 0; i < T; ++i) {
            for (uint32_t j = i; j < T; ++j) {
                double s = 0.0;
                for (uint32_t x = 0; x < A; ++x) s += Z[x * T + i] * Z[x * T + j];
                G[i * T + j] = G[j * T + i] = s;
            }
        }
        double nv2 = 0.0;
        for (uint32_t t = 0; t < T; ++t) { v_vec[t] = (double)t - 0.5 * (double)(T - 1); nv2 += v_vec[t] * v_vec[t]; }
        double nv = sqrt(nv2);
        for (uint32_t t = 0; t < T; ++t) v_vec[t] /= nv;
        for (int it = 0; it < 64; ++it) {
            double nw2 = 0.0;
            for (uint32_t i = 0; i < T; ++i) {
                double s = 0.0;
                for (uint32_t j = 0; j < T; ++j) s += G[i * T + j] * v_vec[j];
                w_vec[i] = s; nw2 += s * s;
            }
            double nw = sqrt(nw2);
            if (nw <= 0.0) break;
            for (uint32_t i = 0; i < T; ++i) v_vec[i] = w_vec[i] / nw;
        }
        double u2 = 0.0;
        for (uint32_t x = 0; x < A; ++x) {
            double s = 0.0;
            for (uint32_t t = 0; t < T; ++t) s += Z[x * T + t] * v_vec[t];
            u_vec[x] = s; u2 += s * s;
        }
        double sigma1 = sqrt(u2);
        if (!(sigma1 > 0.0)) { close(in_fd); return EXIT_NONFINITE_OUTPUT; }
        double svd_r2 = (frob2 > 0.0) ? (u2 / frob2) : 1.0;
        double Sb = 0.0;
        for (uint32_t x = 0; x < A; ++x) { u_vec[x] /= sigma1; Sb += u_vec[x]; }
        if (!(fabs(Sb) > 0.0)) { close(in_fd); return EXIT_NONFINITE_OUTPUT; }
        if (Sb < 0.0) {
            Sb = -Sb;
            for (uint32_t x = 0; x < A; ++x) u_vec[x] = -u_vec[x];
            for (uint32_t t = 0; t < T; ++t) v_vec[t] = -v_vec[t];
        }
        for (uint32_t x = 0; x < A; ++x) b_lc[x] = u_vec[x] / Sb;
        double ks = 0.0;
        for (uint32_t t = 0; t < T; ++t) { k_svd[t] = sigma1 * Sb * v_vec[t]; ks += k_svd[t]; }
        ks /= (double)T;
        for (uint32_t t = 0; t < T; ++t) { k_svd[t] -= ks; k_lc2[t] = k_svd[t]; }

        /* Stage 2: Lee-Carter Stage-2 NR */
        for (uint32_t t = 0; t < T; ++t) {
            double s = 0.0;
            for (uint32_t x = 0; x < A; ++x) s += D[x * T + t];
            D_tot[t] = s;
        }
        for (uint32_t t = 0; t < T; ++t) {
            double kt = k_lc2[t], dt = D_tot[t];
            for (int it = 0; it < 30; ++it) {
                double f = 0.0, fp = 0.0;
                for (uint32_t x = 0; x < A; ++x) {
                    double dh = E[x * T + t] * fast_exp_1(a_lc[x] + b_lc[x] * kt);
                    f += dh; fp += b_lc[x] * dh;
                }
                f -= dt;
                if (fabs(f) <= 1e-12 * dt || fabs(fp) < 1e-30) break;
                double step = f / fp;
                if (step > 50.0) step = 50.0;
                if (step < -50.0) step = -50.0;
                kt -= step;
            }
            k_lc2[t] = kt;
        }
        double kb = 0.0;
        for (uint32_t t = 0; t < T; ++t) kb += k_lc2[t];
        kb /= (double)T;
        for (uint32_t x = 0; x < A; ++x) a_lc[x] += b_lc[x] * kb;
        for (uint32_t t = 0; t < T; ++t) k_lc2[t] -= kb;

        double max_dmerr = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            double s = 0.0;
            for (uint32_t x = 0; x < A; ++x) s += E[x * T + t] * fast_exp_1(a_lc[x] + b_lc[x] * k_lc2[t]);
            double rel = fabs(s - D_tot[t]) / D_tot[t];
            if (rel > max_dmerr) max_dmerr = rel;
        }
        double dev_lc2 = poisson_deviance(D, E, a_lc, b_lc, k_lc2, A, T);

        /* Stage 3: BDV (2002) Poisson Bilinear MLE (NEON vectorized!) */
        uint64_t t_bdv0 = read_cntvct();
        memcpy(a_bdv, a_lc, A * sizeof(double));
        memcpy(b_bdv, b_lc, A * sizeof(double));
        memcpy(k_bdv, k_lc2, T * sizeof(double));
        for (uint32_t it = 0; it < n_bdv; ++it) {
            for (uint32_t x = 0; x < A; ++x) {
                float64x2_t va = vdupq_n_f64(a_bdv[x]), vb = vdupq_n_f64(b_bdv[x]);
                float64x2_t vnum = vdupq_n_f64(0.0), vden = vdupq_n_f64(0.0);
                uint32_t t = 0;
                for (; t + 1 < T; t += 2) {
                    size_t idx = (size_t)x * T + t;
                    float64x2_t dh = vmulq_f64(vld1q_f64(E + idx), neon_exp_2d(vfmaq_f64(va, vb, vld1q_f64(k_bdv + t))));
                    vnum = vaddq_f64(vnum, vsubq_f64(vld1q_f64(D + idx), dh));
                    vden = vaddq_f64(vden, dh);
                }
                double num = vaddvq_f64(vnum), den = vaddvq_f64(vden);
                if (t < T) {
                    size_t idx = (size_t)x * T + t;
                    double dh = E[idx] * fast_exp_1(a_bdv[x] + b_bdv[x] * k_bdv[t]);
                    num += D[idx] - dh; den += dh;
                }
                double st = num / (den > 1e-30 ? den : 1e-30);
                if (st > 2.0) st = 2.0; if (st < -2.0) st = -2.0;
                a_bdv[x] += st;
            }
            double ksum = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                float64x2_t vk = vdupq_n_f64(k_bdv[t]);
                float64x2_t vnum = vdupq_n_f64(0.0), vden = vdupq_n_f64(0.0);
                uint32_t x = 0;
                for (; x + 1 < A; x += 2) {
                    float64x2_t va = vld1q_f64(a_bdv + x), vb = vld1q_f64(b_bdv + x);
                    float64x2_t ex = neon_exp_2d(vfmaq_f64(va, vb, vk));
                    double ea[2] = { E[(size_t)x * T + t], E[(size_t)(x + 1) * T + t] };
                    double da[2] = { D[(size_t)x * T + t], D[(size_t)(x + 1) * T + t] };
                    float64x2_t dh = vmulq_f64(vld1q_f64(ea), ex);
                    vnum = vfmaq_f64(vnum, vb, vsubq_f64(vld1q_f64(da), dh));
                    vden = vfmaq_f64(vden, vmulq_f64(vb, vb), dh);
                }
                double num = vaddvq_f64(vnum), den = vaddvq_f64(vden);
                if (x < A) {
                    size_t idx = (size_t)x * T + t;
                    double bx = b_bdv[x];
                    double dh = E[idx] * fast_exp_1(a_bdv[x] + bx * k_bdv[t]);
                    num += bx * (D[idx] - dh); den += bx * bx * dh;
                }
                double st = num / (den > 1e-30 ? den : 1e-30);
                if (st > 20.0) st = 20.0; if (st < -20.0) st = -20.0;
                k_bdv[t] += st; ksum += k_bdv[t];
            }
            double kbar = ksum / (double)T;
            for (uint32_t x = 0; x < A; ++x) a_bdv[x] += b_bdv[x] * kbar;
            for (uint32_t t = 0; t < T; ++t) k_bdv[t] -= kbar;

            double bsum = 0.0;
            for (uint32_t x = 0; x < A; ++x) {
                float64x2_t va = vdupq_n_f64(a_bdv[x]), vb = vdupq_n_f64(b_bdv[x]);
                float64x2_t vnum = vdupq_n_f64(0.0), vden = vdupq_n_f64(0.0);
                uint32_t t = 0;
                for (; t + 1 < T; t += 2) {
                    size_t idx = (size_t)x * T + t;
                    float64x2_t vk = vld1q_f64(k_bdv + t);
                    float64x2_t dh = vmulq_f64(vld1q_f64(E + idx), neon_exp_2d(vfmaq_f64(va, vb, vk)));
                    vnum = vfmaq_f64(vnum, vk, vsubq_f64(vld1q_f64(D + idx), dh));
                    vden = vfmaq_f64(vden, vmulq_f64(vk, vk), dh);
                }
                double num = vaddvq_f64(vnum), den = vaddvq_f64(vden);
                if (t < T) {
                    size_t idx = (size_t)x * T + t;
                    double kt = k_bdv[t];
                    double dh = E[idx] * fast_exp_1(a_bdv[x] + b_bdv[x] * kt);
                    num += kt * (D[idx] - dh); den += kt * kt * dh;
                }
                double st = num / (den > 1e-30 ? den : 1e-30);
                if (st > 0.5) st = 0.5; if (st < -0.5) st = -0.5;
                b_bdv[x] += st; bsum += b_bdv[x];
            }
            if (!(fabs(bsum) > 0.0)) { close(in_fd); return EXIT_NONFINITE_OUTPUT; }
            for (uint32_t x = 0; x < A; ++x) b_bdv[x] /= bsum;
            for (uint32_t t = 0; t < T; ++t) k_bdv[t] *= bsum;
        }
        uint64_t t_bdv1 = read_cntvct();
        double dev_bdv = poisson_deviance(D, E, a_bdv, b_bdv, k_bdv, A, T);

        double base_e0_obs, base_e65_obs, base_e0_fit, base_e65_fit;
        for (uint32_t x = 0; x < A; ++x) u_vec[x] = D[x * T + (T - 1)] / E[x * T + (T - 1)];
        life_exp_scalar(u_vec, A, x_ann, &base_e0_obs, &base_e65_obs);
        for (uint32_t x = 0; x < A; ++x) u_vec[x] = fast_exp_1(a_bdv[x] + b_bdv[x] * k_bdv[T - 1]);
        life_exp_scalar(u_vec, A, x_ann, &base_e0_fit, &base_e65_fit);
        double v_disc = 1.0 / (1.0 + disc);
        double vk = v_disc;
        for (uint32_t x = 0; x < A; ++x) { vpow[x] = vk; vk *= v_disc; }
        double base_a65_static = static_annuity_scalar(u_vec, A, x_ann, v_disc);

        /* Stage 4: RWD + 8-path NEON Monte Carlo (matched inlined 4-way exp + 4-way Box-Muller!) */
        uint64_t t_mc0 = read_cntvct();
        double *sc = (double *)(out_buf + 64);
        double rwd_mu, rwd_sig, rwd_semu;
        run_mc_stage(
            A, T, H, x_ann, M, seed, v_disc,
            a_bdv, b_bdv, k_bdv, vpow,
            kpm, kpsq, e0H_arr, e65H_arr, e65C_arr, a65_arr, kH_arr,
            sc, &rwd_mu, &rwd_sig, &rwd_semu
        );
        uint64_t t_mc1 = read_cntvct();
        uint64_t t1 = read_cntvct();

        sc[0] = sigma1; sc[1] = svd_r2; sc[2] = dev_lc2; sc[3] = dev_bdv;
        sc[4] = rwd_mu; sc[5] = rwd_sig; sc[6] = rwd_semu;
        sc[7] = base_e0_obs; sc[8] = base_e65_obs;
        sc[9] = base_e0_fit; sc[10] = base_e65_fit;
        sc[11] = base_a65_static;
        sc[39] = max_dmerr;

        double *dst = sc + 48;
        memcpy(dst, a_lc, A * 8); dst += A;
        memcpy(dst, b_lc, A * 8); dst += A;
        memcpy(dst, k_svd, T * 8); dst += T;
        memcpy(dst, k_lc2, T * 8); dst += T;
        memcpy(dst, a_bdv, A * 8); dst += A;
        memcpy(dst, b_bdv, A * 8); dst += A;
        memcpy(dst, k_bdv, T * 8); dst += T;
        memcpy(dst, kpm, H * 8); dst += H;
        memcpy(dst, kpsq, H * 8); dst += H;

        if (check_finite_buf(sc, (out_sz - 64) / 8)) { close(in_fd); return EXIT_NONFINITE_OUTPUT; }

        uint32_t one = 1, z0 = 0;
        uint64_t dt = t1 - t0, fq = read_cntfrq(), dbdv = t_bdv1 - t_bdv0, dmc = t_mc1 - t_mc0;
        memcpy(out_buf + 0, "LCRTOUT1", 8);
        memcpy(out_buf + 8, &one, 4); memcpy(out_buf + 12, &z0, 4);
        memcpy(out_buf + 16, &A, 4); memcpy(out_buf + 20, &T, 4);
        memcpy(out_buf + 24, &H, 4); memcpy(out_buf + 28, &M, 4);
        memcpy(out_buf + 32, &dt, 8); memcpy(out_buf + 40, &fq, 8);
        memcpy(out_buf + 48, &dbdv, 8); memcpy(out_buf + 56, &dmc, 8);
    }

    /* Deferred output open (NO empty file on validation/compute error) + TOCTOU-free alias check */
    int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) { close(in_fd); return EXIT_OUTPUT_IO; }
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) { close(in_fd); close(out_fd); return EXIT_OUTPUT_IO; }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(in_fd); close(out_fd); return EXIT_ALIAS;
    }
    if (close(in_fd) != 0) { close(out_fd); return EXIT_INPUT_IO; }
    if (ftruncate(out_fd, 0) != 0) { close(out_fd); return EXIT_OUTPUT_IO; }
    if (write_all(out_fd, out_buf, out_sz) != 0) { close(out_fd); return EXIT_OUTPUT_IO; }
    if (close(out_fd) != 0) return EXIT_OUTPUT_IO;
    return EXIT_OK_CODE;
}
