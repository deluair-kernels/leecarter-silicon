/*
 * Fair NEON-SIMD C Baseline for leecarter-silicon
 * Compiled with: clang -O3 -mcpu=native
 *
 * Uses <arm_neon.h> explicit 128-bit FP64 NEON intrinsics with the EXACT SAME
 * polynomial coefficients, full-range split-k exp (4-way interleaved neon_exp_8d),
 * branchless 2^54 <=2-ULP ln, 3-part Cody-Waite cos/sin, bijective SplitMix64
 * seeding, 8-path L1-streaming Monte Carlo with telescoped survival & branch-free
 * period accumulation, incremental-range Quickselect, pre-touch, hardening guards
 * (deferred output open, TOCTOU-free alias check, checked close), and CNTVCT_EL0 /
 * CNTFRQ_EL0 timer boundaries as dist/leecarter_arm64. 100% matched, NEVER handicapped.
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

/* 4-way interleaved (8-lane) full-range split-k exp matching ARM64 hot loop */
static inline void neon_exp_8d(float64x2_t x[4]) {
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

    float64x2_t r[4], r2[4], pe[4], po[4];
    int64x2_t k[4];
    for (int i = 0; i < 4; ++i) {
        float64x2_t xi = vminq_f64(vmaxq_f64(x[i], vlo), vhi);
        float64x2_t kf = vrndnq_f64(vmulq_f64(xi, inv_ln2));
        r[i] = vfmsq_f64(vfmsq_f64(xi, kf, ln2_hi), kf, ln2_lo);
        k[i] = vcvtq_s64_f64(kf);
        r2[i] = vmulq_f64(r[i], r[i]);
    }
    for (int i = 0; i < 4; ++i) { pe[i] = vfmaq_f64(c8, r2[i], c10); po[i] = vfmaq_f64(c9, r2[i], c11); }
    for (int i = 0; i < 4; ++i) { pe[i] = vfmaq_f64(c6, r2[i], pe[i]); po[i] = vfmaq_f64(c7, r2[i], po[i]); }
    for (int i = 0; i < 4; ++i) { pe[i] = vfmaq_f64(c4, r2[i], pe[i]); po[i] = vfmaq_f64(c5, r2[i], po[i]); }
    for (int i = 0; i < 4; ++i) { pe[i] = vfmaq_f64(c2, r2[i], pe[i]); po[i] = vfmaq_f64(c3, r2[i], po[i]); }
    for (int i = 0; i < 4; ++i) { pe[i] = vfmaq_f64(one, r2[i], pe[i]); po[i] = vfmaq_f64(one, r2[i], po[i]); }
    for (int i = 0; i < 4; ++i) {
        float64x2_t p = vfmaq_f64(pe[i], r[i], po[i]);
        int64x2_t k1 = vshrq_n_s64(k[i], 1);
        int64x2_t k2 = vsubq_s64(k[i], k1);
        float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
        float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
        x[i] = vmulq_f64(vmulq_f64(p, s1), s2);
    }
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

static inline double fast_exp_1(double x) {
    return vgetq_lane_f64(neon_exp_2d(vdupq_n_f64(x)), 0);
}

static inline double fast_ln_1(double x) {
    return vgetq_lane_f64(neon_ln_2d(vdupq_n_f64(x)), 0);
}

static inline uint64_t sm64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double sm64_u(uint64_t *st) {
    uint64_t s = (*st += 0x9E3779B97F4A7C15ULL);
    uint64_t z = sm64_mix(s);
    return ((double)(z >> 11) + 0.5) * 1.11022302462515654042e-16;
}

static double quickselect_range(double *arr, size_t left, size_t right, size_t k) {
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

static void compute_fan_stats(double *arr, size_t M, double out5[5]) {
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

static inline void boxmuller_8_neon(uint64_t st[8], float64x2_t zc[4], float64x2_t zs[4]) {
    double u1[8], u2[8];
    for (int l = 0; l < 8; ++l) {
        u1[l] = sm64_u(&st[l]);
        u2[l] = sm64_u(&st[l]);
    }
    const float64x2_t neg2 = vdupq_n_f64(-2.0);
    const float64x2_t twopi = vdupq_n_f64(6.28318530717958647693);
    for (int p = 0; p < 4; ++p) {
        float64x2_t rad = vsqrtq_f64(vmulq_f64(neg2, neon_ln_2d(vld1q_f64(u1 + 2 * p))));
        float64x2_t c, s;
        neon_cos_sin_2d(vmulq_f64(twopi, vld1q_f64(u2 + 2 * p)), &c, &s);
        zc[p] = vmulq_f64(rad, c);
        zs[p] = vmulq_f64(rad, s);
    }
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
                float64x2_t ev[4];
                for (int p = 0; p < 4; ++p) {
                    vst1q_f64(ln_out + i + 2 * p, neon_ln_2d(vld1q_f64(ln_in + i + 2 * p)));
                    ev[p] = vld1q_f64(exp_in + i + 2 * p);
                    float64x2_t vc, vs;
                    neon_cos_sin_2d(vld1q_f64(trig_in + i + 2 * p), &vc, &vs);
                    vst1q_f64(cos_out + i + 2 * p, vc);
                    vst1q_f64(sin_out + i + 2 * p, vs);
                }
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) vst1q_f64(exp_out + i + 2 * p, ev[p]);
            }
            if (i < N) {
                double eb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                uint32_t rem = N - i;
                for (uint32_t k = 0; k < rem; ++k) {
                    ln_out[i + k] = fast_ln_1(ln_in[i + k]);
                    eb[k] = exp_in[i + k];
                    float64x2_t vc, vs;
                    neon_cos_sin_2d(vdupq_n_f64(trig_in[i + k]), &vc, &vs);
                    cos_out[i + k] = vgetq_lane_f64(vc, 0);
                    sin_out[i + k] = vgetq_lane_f64(vs, 0);
                }
                float64x2_t ev[4];
                for (int p = 0; p < 4; ++p) ev[p] = vld1q_f64(eb + 2 * p);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) vst1q_f64(eb + 2 * p, ev[p]);
                for (uint32_t k = 0; k < rem; ++k) exp_out[i + k] = eb[k];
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

        /* Stage 4: RWD + 8-path NEON Monte Carlo (matched telescoped survival + 4-way exp!) */
        uint64_t t_mc0 = read_cntvct();
        double rwd_mu = (k_bdv[T - 1] - k_bdv[0]) / (double)(T - 1);
        double s2 = 0.0;
        for (uint32_t t = 1; t < T; ++t) {
            double dk = (k_bdv[t] - k_bdv[t - 1]) - rwd_mu;
            s2 += dk * dk;
        }
        double rwd_var = s2 / (double)(T - 2);
        double rwd_sig = sqrt(rwd_var > 0.0 ? rwd_var : 0.0);
        double rwd_semu = rwd_sig / sqrt((double)(T - 1));
        for (uint32_t h = 0; h < H; ++h) { kpm[h] = 0.0; kpsq[h] = 0.0; }

        float64x2_t k_chunk[80][4];
        const float64x2_t v_mu0 = vdupq_n_f64(rwd_mu);
        const float64x2_t v_semu = vdupq_n_f64(rwd_semu);
        const float64x2_t v_sig = vdupq_n_f64(rwd_sig);
        const float64x2_t v_one = vdupq_n_f64(1.0);
        const float64x2_t v_half = vdupq_n_f64(0.5);
        const float64x2_t v_zero = vdupq_n_f64(0.0);
        const float64x2_t v_d = vdupq_n_f64(v_disc);
        const float64x2_t v_asep0 = vdupq_n_f64(0.1);
        const float64x2_t v_1p4 = vdupq_n_f64(1.4);

        for (uint32_t m = 0; m < M; m += 8) {
            uint32_t act = (M - m < 8) ? (M - m) : 8;
            uint64_t st[8];
            for (uint32_t l = 0; l < 8; ++l) {
                st[l] = sm64_mix(seed ^ ((uint64_t)(m + l + 1) * 0x9E3779B97F4A7C15ULL));
            }
            float64x2_t mu_p[4], spare[4], kcur[4];
            boxmuller_8_neon(st, mu_p, spare);
            for (int p = 0; p < 4; ++p) {
                mu_p[p] = vfmaq_f64(v_mu0, v_semu, mu_p[p]);
                kcur[p] = vdupq_n_f64(k_bdv[T - 1]);
            }
            for (uint32_t h = 0; h < H; ++h) {
                float64x2_t eps[4];
                if ((h & 1) == 0) {
                    for (int p = 0; p < 4; ++p) eps[p] = spare[p];
                } else {
                    boxmuller_8_neon(st, eps, spare);
                }
                for (int p = 0; p < 4; ++p) {
                    kcur[p] = vfmaq_f64(vaddq_f64(kcur[p], mu_p[p]), v_sig, eps[p]);
                    k_chunk[h][p] = kcur[p];
                }
                if (act == 8) {
                    float64x2_t sm = vaddq_f64(vaddq_f64(kcur[0], kcur[1]), vaddq_f64(kcur[2], kcur[3]));
                    float64x2_t sq = vaddq_f64(
                        vaddq_f64(vmulq_f64(kcur[0], kcur[0]), vmulq_f64(kcur[1], kcur[1])),
                        vaddq_f64(vmulq_f64(kcur[2], kcur[2]), vmulq_f64(kcur[3], kcur[3])));
                    kpm[h] += vaddvq_f64(sm);
                    kpsq[h] += vaddvq_f64(sq);
                } else {
                    double tmp[8];
                    for (int p = 0; p < 4; ++p) vst1q_f64(tmp + 2 * p, kcur[p]);
                    for (uint32_t l = 0; l < act; ++l) {
                        kpm[h] += tmp[l]; kpsq[h] += tmp[l] * tmp[l];
                    }
                }
            }
            /* Cohort: matched telescoped survival + 4-way split-k neon_exp_8d */
            float64x2_t S[4], ecoh[4], a65[4];
            for (int p = 0; p < 4; ++p) { S[p] = v_one; ecoh[p] = v_half; a65[p] = v_zero; }
            for (uint32_t k_step = 0; k_step < A - 1 - x_ann; ++k_step) {
                uint32_t age = x_ann + k_step;
                uint32_t hi = (k_step < H - 1) ? k_step : (H - 1);
                float64x2_t va = vdupq_n_f64(a_bdv[age]), vb = vdupq_n_f64(b_bdv[age]), vp = vdupq_n_f64(vpow[k_step]);
                float64x2_t ev[4];
                for (int p = 0; p < 4; ++p) ev[p] = vfmaq_f64(va, vb, k_chunk[hi][p]);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) ev[p] = vnegq_f64(ev[p]);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) {
                    float64x2_t Sn = vmulq_f64(S[p], ev[p]);
                    ecoh[p] = vaddq_f64(ecoh[p], Sn);
                    a65[p] = vfmaq_f64(a65[p], vp, Sn);
                    S[p] = Sn;
                }
            }
            {
                uint32_t k_step = A - 1 - x_ann;
                uint32_t hi = (k_step < H - 1) ? k_step : (H - 1);
                float64x2_t va = vdupq_n_f64(a_bdv[A - 1]), vb = vdupq_n_f64(b_bdv[A - 1]), vpn = vdupq_n_f64(vpow[k_step]);
                float64x2_t mt[4], pt[4];
                for (int p = 0; p < 4; ++p) mt[p] = vfmaq_f64(va, vb, k_chunk[hi][p]);
                neon_exp_8d(mt);
                for (int p = 0; p < 4; ++p) pt[p] = vnegq_f64(mt[p]);
                neon_exp_8d(pt);
                for (int p = 0; p < 4; ++p) {
                    ecoh[p] = vaddq_f64(vfmsq_f64(ecoh[p], S[p], v_half), vdivq_f64(S[p], mt[p]));
                    float64x2_t vpt = vmulq_f64(v_d, pt[p]);
                    a65[p] = vaddq_f64(a65[p], vdivq_f64(vmulq_f64(S[p], vmulq_f64(vpn, pt[p])), vsubq_f64(v_one, vpt)));
                }
                if (act == 8) {
                    for (int p = 0; p < 4; ++p) {
                        vst1q_f64(e65C_arr + m + 2 * p, ecoh[p]);
                        vst1q_f64(a65_arr + m + 2 * p, a65[p]);
                    }
                } else {
                    double te[8], ta[8];
                    for (int p = 0; p < 4; ++p) { vst1q_f64(te + 2 * p, ecoh[p]); vst1q_f64(ta + 2 * p, a65[p]); }
                    for (uint32_t l = 0; l < act; ++l) { e65C_arr[m + l] = te[l]; a65_arr[m + l] = ta[l]; }
                }
            }
            /* Period H: matched peeled age-0 + branch-free telescoped survival */
            float64x2_t lp[4], Srun[4], T0at65[4], l65[4];
            {
                float64x2_t va = vdupq_n_f64(a_bdv[0]), vb = vdupq_n_f64(b_bdv[0]);
                for (int p = 0; p < 4; ++p) lp[p] = vfmaq_f64(va, vb, kcur[p]);
                neon_exp_8d(lp);
                for (int p = 0; p < 4; ++p) lp[p] = vnegq_f64(lp[p]);
                neon_exp_8d(lp);
                for (int p = 0; p < 4; ++p) Srun[p] = vfmaq_f64(v_asep0, v_1p4, lp[p]);
            }
            if (x_ann == 0) {
                for (int p = 0; p < 4; ++p) { l65[p] = v_one; T0at65[p] = v_zero; }
            }
            for (uint32_t x = 1; x < x_ann; ++x) {
                float64x2_t va = vdupq_n_f64(a_bdv[x]), vb = vdupq_n_f64(b_bdv[x]);
                float64x2_t ev[4];
                for (int p = 0; p < 4; ++p) ev[p] = vfmaq_f64(va, vb, kcur[p]);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) ev[p] = vnegq_f64(ev[p]);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) {
                    lp[p] = vmulq_f64(lp[p], ev[p]);
                    Srun[p] = vaddq_f64(Srun[p], lp[p]);
                }
            }
            if (x_ann > 0) {
                for (int p = 0; p < 4; ++p) {
                    l65[p] = lp[p];
                    T0at65[p] = vfmsq_f64(Srun[p], lp[p], v_half);
                }
            }
            uint32_t x_start = (x_ann > 1) ? x_ann : 1;
            for (uint32_t x = x_start; x < A - 1; ++x) {
                float64x2_t va = vdupq_n_f64(a_bdv[x]), vb = vdupq_n_f64(b_bdv[x]);
                float64x2_t ev[4];
                for (int p = 0; p < 4; ++p) ev[p] = vfmaq_f64(va, vb, kcur[p]);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) ev[p] = vnegq_f64(ev[p]);
                neon_exp_8d(ev);
                for (int p = 0; p < 4; ++p) {
                    lp[p] = vmulq_f64(lp[p], ev[p]);
                    Srun[p] = vaddq_f64(Srun[p], lp[p]);
                }
            }
            {
                float64x2_t va = vdupq_n_f64(a_bdv[A - 1]), vb = vdupq_n_f64(b_bdv[A - 1]);
                float64x2_t ml[4], e0v[4], e65v[4];
                for (int p = 0; p < 4; ++p) ml[p] = vfmaq_f64(va, vb, kcur[p]);
                neon_exp_8d(ml);
                for (int p = 0; p < 4; ++p) {
                    float64x2_t Ll = vdivq_f64(lp[p], ml[p]);
                    e0v[p] = vaddq_f64(vfmsq_f64(Srun[p], lp[p], v_half), Ll);
                    e65v[p] = vdivq_f64(vsubq_f64(e0v[p], T0at65[p]), l65[p]);
                }
                if (act == 8) {
                    for (int p = 0; p < 4; ++p) {
                        vst1q_f64(e0H_arr + m + 2 * p, e0v[p]);
                        vst1q_f64(e65H_arr + m + 2 * p, e65v[p]);
                        vst1q_f64(kH_arr + m + 2 * p, kcur[p]);
                    }
                } else {
                    double t0a[8], t65a[8], tk[8];
                    for (int p = 0; p < 4; ++p) {
                        vst1q_f64(t0a + 2 * p, e0v[p]);
                        vst1q_f64(t65a + 2 * p, e65v[p]);
                        vst1q_f64(tk + 2 * p, kcur[p]);
                    }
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

        double *sc = (double *)(out_buf + 64);
        memset(sc, 0, 48 * sizeof(double));
        compute_fan_stats(e0H_arr, M, sc + 12);
        compute_fan_stats(e65H_arr, M, sc + 17);
        compute_fan_stats(e65C_arr, M, sc + 22);
        compute_fan_stats(a65_arr, M, sc + 27);
        compute_fan_stats(kH_arr, M, sc + 34);
        sc[32] = sc[31] - sc[27];
        sc[33] = 100.0 * sc[32] / sc[27];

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
