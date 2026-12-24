/*
 * Fair Scalar C Baseline for leecarter-silicon
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize
 *
 * Uses the EXACT SAME wire format, exit codes, deferred output open,
 * TOCTOU-free aliasing guard, checked input/output close, private
 * MAP_PRIVATE|MAP_ANON input copy, IEEE-754 0x7FF finiteness guards,
 * full-range split-k exp, <=2-ULP ln, 3-part Cody-Waite cos/sin, bijective
 * SplitMix64 seeding, Box-Muller, 8-path L1-streaming Monte Carlo with
 * telescoped survival & branch-free period accumulation, incremental-range
 * Quickselect, pre-touch, and hardware timer boundaries as dist/leecarter_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if !defined(__aarch64__)
#include <time.h>
#endif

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

#if defined(__aarch64__)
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
#else
static inline uint64_t read_cntvct(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t read_cntfrq(void) {
    return 1000000000ULL;
}
#endif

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
        if (n < 0) {
            if (errno == EINTR) continue;
            return 1;
        }
        if (n == 0) return 1;
        done += (size_t)n;
    }
    return 0;
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, buf + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 1;
        }
        if (n == 0) return 1;
        done += (size_t)n;
    }
    return 0;
}

/* Identical full-range split-k polynomial math kernels to dist/leecarter_arm64 */
static inline double fast_exp_s(double x) {
    if (x < -746.0) x = -746.0;
    if (x > 715.0) x = 715.0;
    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi = u64_to_f64(0x3FE62E42FEFA39EFULL);
    const double ln2_lo = u64_to_f64(0x3C7ABC9E3B39803FULL);
    double kf = rint(x * inv_ln2);
    double r = fma(-kf, ln2_hi, x);
    r = fma(-kf, ln2_lo, r);
    int64_t k = (int64_t)kf;
    double r2 = r * r;

    double pe = u64_to_f64(0x3E9289272E8FAE0DULL); /* c10 */
    double po = u64_to_f64(0x3E5AF80AC1F14964ULL); /* c11 */
    pe = fma(r2, pe, u64_to_f64(0x3EFA019B850B88EEULL)); /* c8 */
    po = fma(r2, po, u64_to_f64(0x3EC71DDEAF704026ULL)); /* c9 */
    pe = fma(r2, pe, u64_to_f64(0x3F56C16C178BA394ULL)); /* c6 */
    po = fma(r2, po, u64_to_f64(0x3F2A01A01B391122ULL)); /* c7 */
    pe = fma(r2, pe, u64_to_f64(0x3FA5555555553CE4ULL)); /* c4 */
    po = fma(r2, po, u64_to_f64(0x3F8111111110EEC4ULL)); /* c5 */
    pe = fma(r2, pe, u64_to_f64(0x3FE0000000000002ULL)); /* c2 */
    po = fma(r2, po, u64_to_f64(0x3FC5555555555559ULL)); /* c3 */
    pe = fma(r2, pe, 1.0);
    po = fma(r2, po, 1.0);
    double p = fma(r, po, pe);

    int64_t k1 = k >> 1;
    int64_t k2 = k - k1;
    double s1 = u64_to_f64((uint64_t)(k1 + 1023) << 52);
    double s2 = u64_to_f64((uint64_t)(k2 + 1023) << 52);
    return (p * s1) * s2;
}

static inline double fast_ln_s(double x) {
    const double min_norm = u64_to_f64(0x0010000000000000ULL);
    int64_t e_adj = 0;
    if (x < min_norm) {
        x *= u64_to_f64(0x4350000000000000ULL);
        e_adj = -54;
    }
    uint64_t bits = f64_to_u64(x);
    int64_t e = (int64_t)(bits >> 52) - 1023 + e_adj;
    double m = u64_to_f64((bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
    if (m > 1.41421356237309504880) {
        m *= 0.5;
        e += 1;
    }
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double p = 1.0 / 19.0;
    p = fma(u2, p, 1.0 / 17.0);
    p = fma(u2, p, 1.0 / 15.0);
    p = fma(u2, p, 1.0 / 13.0);
    p = fma(u2, p, 1.0 / 11.0);
    p = fma(u2, p, 1.0 / 9.0);
    p = fma(u2, p, 1.0 / 7.0);
    p = fma(u2, p, 1.0 / 5.0);
    p = fma(u2, p, 1.0 / 3.0);
    double two_u = 2.0 * u;
    double ln_m = fma(two_u * u2, p, two_u);
    const double ln2_hi = u64_to_f64(0x3FE62E42FEFA39EFULL);
    const double ln2_lo = u64_to_f64(0x3C7ABC9E3B39803FULL);
    double ef = (double)e;
    return fma(ef, ln2_hi, fma(ef, ln2_lo, ln_m));
}

static inline void fast_cos_sin_s(double x, double *out_c, double *out_s) {
    const double inv_pi2 = 0.63661977236758134308;
    const double pi2_hi = u64_to_f64(0x3FF921FB54442D18ULL);
    const double pi2_mid = u64_to_f64(0x3C91A62633145C07ULL);
    const double pi2_lo = u64_to_f64(0xB91F1976B7ED8FBCULL);
    double qf = rint(x * inv_pi2);
    double r = fma(-qf, pi2_hi, x);
    r = fma(-qf, pi2_mid, r);
    r = fma(-qf, pi2_lo, r);
    int64_t q = (int64_t)qf;
    double r2 = r * r;

    double s = 1.0 / 355687428096000.0;
    s = fma(r2, s, -1.0 / 1307674368000.0);
    s = fma(r2, s, 1.0 / 6227020800.0);
    s = fma(r2, s, -1.0 / 39916800.0);
    s = fma(r2, s, 1.0 / 362880.0);
    s = fma(r2, s, -1.0 / 5040.0);
    s = fma(r2, s, 1.0 / 120.0);
    s = fma(r2, s, -1.0 / 6.0);
    double sin_r = fma(r * r2, s, r);

    double c = 1.0 / 20922789888000.0;
    c = fma(r2, c, -1.0 / 87178291200.0);
    c = fma(r2, c, 1.0 / 479001600.0);
    c = fma(r2, c, -1.0 / 3628800.0);
    c = fma(r2, c, 1.0 / 40320.0);
    c = fma(r2, c, -1.0 / 720.0);
    c = fma(r2, c, 1.0 / 24.0);
    c = fma(r2, c, -0.5);
    double cos_r = fma(r2, c, 1.0);

    double cr = (q & 1) ? sin_r : cos_r;
    double sr = (q & 1) ? cos_r : sin_r;
    if (q & 2) sr = -sr;
    if ((q + 1) & 2) cr = -cr;
    *out_c = cr;
    *out_s = sr;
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
    double sum = 0.0;
    for (size_t i = 0; i < M; ++i) sum += arr[i];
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
        double p = fast_exp_s(-mx[x]);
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
        S *= fast_exp_s(-mx[x]);
        vk *= v_disc;
        ann += vk * S;
    }
    double p_tail = fast_exp_s(-mx[A - 1]);
    double vp = v_disc * p_tail;
    ann += S * (vk * vp) / (1.0 - vp);
    return ann;
}

static double poisson_deviance(const double *D, const double *E, const double *a, const double *b, const double *k, uint32_t A, uint32_t T) {
    double acc = 0.0;
    for (uint32_t x = 0; x < A; ++x) {
        for (uint32_t t = 0; t < T; ++t) {
            size_t idx = (size_t)x * T + t;
            double dh = E[idx] * fast_exp_s(a[x] + b[x] * k[t]);
            double d = D[idx];
            acc += d * fast_ln_s(d / dh) - (d - dh);
        }
    }
    return 2.0 * acc;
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
        for (uint32_t i = 0; i < N; ++i) {
            ln_out[i] = fast_ln_s(ln_in[i]);
            exp_out[i] = fast_exp_s(exp_in[i]);
            fast_cos_sin_s(trig_in[i], &cos_out[i], &sin_out[i]);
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
        /* Pre-touch every 16KB page before compute timer starts */
        for (size_t off = 0; off < arena_sz; off += 16384) arena[off] = 0;

        size_t cur = 0;
        #define CARVE(ptr, bytes) do { ptr = (double *)(arena + cur); cur += (((bytes) + 63ULL) & ~63ULL); } while (0)
        double *logm, *Z, *G, *a_lc, *b_lc, *k_svd, *k_lc2, *D_tot;
        double *a_bdv, *b_bdv, *k_bdv, *u_vec, *v_vec, *w_vec, *kpm, *kpsq, *vpow;
        double *e0H_arr, *e65H_arr, *e65C_arr, *a65_arr, *kH_arr;
        CARVE(logm, 128 * 256 * 8);
        CARVE(Z, 128 * 256 * 8);
        CARVE(G, 256 * 256 * 8);
        CARVE(a_lc, 128 * 8); CARVE(b_lc, 128 * 8);
        CARVE(k_svd, 256 * 8); CARVE(k_lc2, 256 * 8); CARVE(D_tot, 256 * 8);
        CARVE(a_bdv, 128 * 8); CARVE(b_bdv, 128 * 8); CARVE(k_bdv, 256 * 8);
        CARVE(u_vec, 128 * 8); CARVE(v_vec, 256 * 8); CARVE(w_vec, 256 * 8);
        CARVE(kpm, 128 * 8); CARVE(kpsq, 128 * 8); CARVE(vpow, 128 * 8);
        out_buf = arena + cur; cur += 32768;
        CARVE(e0H_arr, (M + 16ULL) * 8);
        CARVE(e65H_arr, (M + 16ULL) * 8);
        CARVE(e65C_arr, (M + 16ULL) * 8);
        CARVE(a65_arr, (M + 16ULL) * 8);
        CARVE(kH_arr, (M + 16ULL) * 8);
        #undef CARVE
        out_sz = 64 + 384 + 8ULL * (4ULL * A + 3ULL * T + 2ULL * H);

        uint64_t t0 = read_cntvct();

        /* Stage 1: Lee-Carter SVD */
        for (size_t i = 0; i < (size_t)A * T; ++i) logm[i] = fast_ln_s(D[i] / E[i]);
        double frob2 = 0.0;
        for (uint32_t x = 0; x < A; ++x) {
            double s = 0.0;
            for (uint32_t t = 0; t < T; ++t) s += logm[x * T + t];
            a_lc[x] = s / (double)T;
            for (uint32_t t = 0; t < T; ++t) {
                double z = logm[x * T + t] - a_lc[x];
                Z[x * T + t] = z;
                frob2 += z * z;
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

        /* Stage 2: Lee-Carter Stage-2 exact death-count NR */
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
                    double dh = E[x * T + t] * fast_exp_s(a_lc[x] + b_lc[x] * kt);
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
            for (uint32_t x = 0; x < A; ++x) s += E[x * T + t] * fast_exp_s(a_lc[x] + b_lc[x] * k_lc2[t]);
            double rel = fabs(s - D_tot[t]) / D_tot[t];
            if (rel > max_dmerr) max_dmerr = rel;
        }
        double dev_lc2 = poisson_deviance(D, E, a_lc, b_lc, k_lc2, A, T);

        /* Stage 3: Brouhns-Denuit-Vermunt (2002) Poisson Bilinear MLE */
        uint64_t t_bdv0 = read_cntvct();
        memcpy(a_bdv, a_lc, A * sizeof(double));
        memcpy(b_bdv, b_lc, A * sizeof(double));
        memcpy(k_bdv, k_lc2, T * sizeof(double));
        for (uint32_t it = 0; it < n_bdv; ++it) {
            for (uint32_t x = 0; x < A; ++x) {
                double num = 0.0, den = 0.0, ax = a_bdv[x], bx = b_bdv[x];
                for (uint32_t t = 0; t < T; ++t) {
                    size_t idx = (size_t)x * T + t;
                    double dh = E[idx] * fast_exp_s(ax + bx * k_bdv[t]);
                    num += D[idx] - dh; den += dh;
                }
                double st = num / (den > 1e-30 ? den : 1e-30);
                if (st > 2.0) st = 2.0; if (st < -2.0) st = -2.0;
                a_bdv[x] = ax + st;
            }
            double ksum = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                double num = 0.0, den = 0.0, kt = k_bdv[t];
                for (uint32_t x = 0; x < A; ++x) {
                    size_t idx = (size_t)x * T + t;
                    double bx = b_bdv[x];
                    double dh = E[idx] * fast_exp_s(a_bdv[x] + bx * kt);
                    num += bx * (D[idx] - dh); den += bx * bx * dh;
                }
                double st = num / (den > 1e-30 ? den : 1e-30);
                if (st > 20.0) st = 20.0; if (st < -20.0) st = -20.0;
                k_bdv[t] = kt + st; ksum += k_bdv[t];
            }
            double kbar = ksum / (double)T;
            for (uint32_t x = 0; x < A; ++x) a_bdv[x] += b_bdv[x] * kbar;
            for (uint32_t t = 0; t < T; ++t) k_bdv[t] -= kbar;

            double bsum = 0.0;
            for (uint32_t x = 0; x < A; ++x) {
                double num = 0.0, den = 0.0, ax = a_bdv[x], bx = b_bdv[x];
                for (uint32_t t = 0; t < T; ++t) {
                    size_t idx = (size_t)x * T + t;
                    double kt = k_bdv[t];
                    double dh = E[idx] * fast_exp_s(ax + bx * kt);
                    num += kt * (D[idx] - dh); den += kt * kt * dh;
                }
                double st = num / (den > 1e-30 ? den : 1e-30);
                if (st > 0.5) st = 0.5; if (st < -0.5) st = -0.5;
                b_bdv[x] = bx + st; bsum += b_bdv[x];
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
        for (uint32_t x = 0; x < A; ++x) u_vec[x] = fast_exp_s(a_bdv[x] + b_bdv[x] * k_bdv[T - 1]);
        life_exp_scalar(u_vec, A, x_ann, &base_e0_fit, &base_e65_fit);
        double v_disc = 1.0 / (1.0 + disc);
        double vk = v_disc;
        for (uint32_t x = 0; x < A; ++x) { vpow[x] = vk; vk *= v_disc; }
        double base_a65_static = static_annuity_scalar(u_vec, A, x_ann, v_disc);

        /* Stage 4: RWD + 8-path L1-streaming Monte Carlo (matched telescoped survival!) */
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

        double k_chunk[80][8];
        const double two_pi = 6.28318530717958647693;
        for (uint32_t m = 0; m < M; m += 8) {
            uint32_t act = (M - m < 8) ? (M - m) : 8;
            uint64_t st[8];
            double mu_p[8], spare[8], kcur[8];
            for (uint32_t l = 0; l < 8; ++l) {
                st[l] = sm64_mix(seed ^ ((uint64_t)(m + l + 1) * 0x9E3779B97F4A7C15ULL));
                double u1 = sm64_u(&st[l]), u2 = sm64_u(&st[l]);
                double rad = sqrt(-2.0 * fast_ln_s(u1));
                double c, s;
                fast_cos_sin_s(two_pi * u2, &c, &s);
                mu_p[l] = rwd_mu + rwd_semu * (rad * c);
                spare[l] = rad * s;
                kcur[l] = k_bdv[T - 1];
            }
            for (uint32_t h = 0; h < H; ++h) {
                double eps[8];
                if ((h & 1) == 0) {
                    for (uint32_t l = 0; l < 8; ++l) eps[l] = spare[l];
                } else {
                    for (uint32_t l = 0; l < 8; ++l) {
                        double u1 = sm64_u(&st[l]), u2 = sm64_u(&st[l]);
                        double rad = sqrt(-2.0 * fast_ln_s(u1));
                        double c, s;
                        fast_cos_sin_s(two_pi * u2, &c, &s);
                        eps[l] = rad * c;
                        spare[l] = rad * s;
                    }
                }
                for (uint32_t l = 0; l < 8; ++l) {
                    kcur[l] = kcur[l] + mu_p[l] + rwd_sig * eps[l];
                    k_chunk[h][l] = kcur[l];
                }
                for (uint32_t l = 0; l < act; ++l) {
                    kpm[h] += kcur[l];
                    kpsq[h] += kcur[l] * kcur[l];
                }
            }
            /* Cohort: matched telescoped survival sum */
            double S[8], ecoh[8], a65[8];
            for (uint32_t l = 0; l < 8; ++l) { S[l] = 1.0; ecoh[l] = 0.5; a65[l] = 0.0; }
            for (uint32_t k_step = 0; k_step < A - 1 - x_ann; ++k_step) {
                uint32_t age = x_ann + k_step;
                uint32_t hi = (k_step < H - 1) ? k_step : (H - 1);
                double ax = a_bdv[age], bx = b_bdv[age], vp = vpow[k_step];
                for (uint32_t l = 0; l < 8; ++l) {
                    double mc = fast_exp_s(ax + bx * k_chunk[hi][l]);
                    double pc = fast_exp_s(-mc);
                    double Sn = S[l] * pc;
                    ecoh[l] += Sn;
                    a65[l] += vp * Sn;
                    S[l] = Sn;
                }
            }
            {
                uint32_t k_step = A - 1 - x_ann;
                uint32_t hi = (k_step < H - 1) ? k_step : (H - 1);
                double ax = a_bdv[A - 1], bx = b_bdv[A - 1], vp_next = vpow[k_step];
                for (uint32_t l = 0; l < act; ++l) {
                    double mt = fast_exp_s(ax + bx * k_chunk[hi][l]);
                    double pt = fast_exp_s(-mt);
                    ecoh[l] = fma(-0.5, S[l], ecoh[l]) + S[l] / mt;
                    double vpt = v_disc * pt;
                    a65[l] += S[l] * (vp_next * pt) / (1.0 - vpt);
                    e65C_arr[m + l] = ecoh[l];
                    a65_arr[m + l] = a65[l];
                }
            }
            /* Period H: matched peeled age-0 + branch-free telescoped survival */
            double lp[8], Srun[8], T0at65[8], l65[8];
            {
                double a0 = a_bdv[0], b0 = b_bdv[0];
                for (uint32_t l = 0; l < 8; ++l) {
                    double m0 = fast_exp_s(a0 + b0 * kcur[l]);
                    double l1 = fast_exp_s(-m0);
                    lp[l] = l1;
                    Srun[l] = fma(1.4, l1, 0.1);
                }
            }
            if (x_ann == 0) {
                for (uint32_t l = 0; l < 8; ++l) { l65[l] = 1.0; T0at65[l] = 0.0; }
            }
            for (uint32_t x = 1; x < x_ann; ++x) {
                double ax = a_bdv[x], bx = b_bdv[x];
                for (uint32_t l = 0; l < 8; ++l) {
                    double mh = fast_exp_s(ax + bx * kcur[l]);
                    double ln = lp[l] * fast_exp_s(-mh);
                    lp[l] = ln;
                    Srun[l] += ln;
                }
            }
            if (x_ann > 0) {
                for (uint32_t l = 0; l < 8; ++l) {
                    l65[l] = lp[l];
                    T0at65[l] = fma(-0.5, lp[l], Srun[l]);
                }
            }
            uint32_t x_start = (x_ann > 1) ? x_ann : 1;
            for (uint32_t x = x_start; x < A - 1; ++x) {
                double ax = a_bdv[x], bx = b_bdv[x];
                for (uint32_t l = 0; l < 8; ++l) {
                    double mh = fast_exp_s(ax + bx * kcur[l]);
                    double ln = lp[l] * fast_exp_s(-mh);
                    lp[l] = ln;
                    Srun[l] += ln;
                }
            }
            {
                double ax = a_bdv[A - 1], bx = b_bdv[A - 1];
                for (uint32_t l = 0; l < act; ++l) {
                    double ml = fast_exp_s(ax + bx * kcur[l]);
                    double Ll = lp[l] / ml;
                    double e0v = fma(-0.5, lp[l], Srun[l]) + Ll;
                    e0H_arr[m + l] = e0v;
                    e65H_arr[m + l] = (e0v - T0at65[l]) / l65[l];
                    kH_arr[m + l] = kcur[l];
                }
            }
        }
        for (uint32_t h = 0; h < H; ++h) {
            double mn = kpm[h] / (double)M;
            double vr = (kpsq[h] / (double)M) - mn * mn;
            kpm[h] = mn;
            kpsq[h] = sqrt(vr > 0.0 ? vr : 0.0);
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
        close(in_fd); close(out_fd);
        return EXIT_ALIAS;
    }
    if (close(in_fd) != 0) { close(out_fd); return EXIT_INPUT_IO; }
    if (ftruncate(out_fd, 0) != 0) { close(out_fd); return EXIT_OUTPUT_IO; }
    if (write_all(out_fd, out_buf, out_sz) != 0) { close(out_fd); return EXIT_OUTPUT_IO; }
    if (close(out_fd) != 0) return EXIT_OUTPUT_IO;
    return EXIT_OK_CODE;
}
