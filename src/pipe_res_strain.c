#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

#include "pipe_res_strain.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

/* ============================================================================
 * Mutant compilation switches (used ONLY for negative-control G0 tests)
 *   - Clean build:          FE_UPWARD / FE_DOWNWARD, envelope sign +1
 *   - MUTANT_ROUNDING_ONLY: swaps FE_UPWARD <-> FE_DOWNWARD and omits op err
 *   - MUTANT_ENVELOPE_SIGN: negates rounding/propagation error radii
 *   - MUTANT_HALF_GAMMA:    halves operation/propagation error radii
 *   - MUTANT_FMA_INJECT:    emits hardware FMA probe for disassembly audit
 * ============================================================================ */
#if defined(MUTANT_ROUNDING_ONLY)
#define PIPE_RS_FE_UP FE_DOWNWARD
#define PIPE_RS_FE_DN FE_UPWARD
#else
#define PIPE_RS_FE_UP FE_UPWARD
#define PIPE_RS_FE_DN FE_DOWNWARD
#endif

int pipe_rs_is_mutant_build(void) {
#if defined(MUTANT_ROUNDING_ONLY) || defined(MUTANT_ENVELOPE_SIGN) || defined(MUTANT_FMA_INJECT) || defined(MUTANT_HALF_GAMMA)
    return 1;
#else
    return 0;
#endif
}

void pipe_rs_set_threads(int omp_threads) {
    if (omp_threads > 0) {
        omp_set_num_threads(omp_threads);
    }
}

#if defined(MUTANT_FMA_INJECT)
/* Positive control for objdump FMA detection on arm64 and x86_64. */
double pipe_rs_mutant_fma_probe(double a, double b, double c) {
#if defined(__aarch64__)
    double out;
    __asm__ volatile("fmadd %d0, %d1, %d2, %d3" : "=w"(out) : "w"(a), "w"(b), "w"(c));
    return out;
#else
    return __builtin_fma(a, b, c);
#endif
}
#endif

/* Compiler optimization barrier for binary64 values: prevents hoisting or
 * folding arithmetic across fesetround() or cancelling -(-x). */
static inline double fp_b(double x) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("" : "+x"(x));
#elif defined(__aarch64__)
    __asm__ volatile("" : "+w"(x));
#else
    volatile double vx = x;
    x = vx;
#endif
    return x;
}

static inline void set_ru(void) {
    if (fesetround(PIPE_RS_FE_UP) != 0) abort();
    __asm__ volatile("" ::: "memory");
}

static inline void set_rn(void) {
    if (fesetround(FE_TONEAREST) != 0) abort();
    __asm__ volatile("" ::: "memory");
}

/* Directed-rounding primitives assuming active PIPE_RS_FE_UP rounding mode.
 * Exact IEEE-754 identity: RD(x op y) == -RU(-(x op y)). */
static inline double ru_add(double a, double b) {
    return fp_b(fp_b(a) + fp_b(b));
}
static inline double rd_add(double a, double b) {
    return -fp_b(fp_b(-a) + fp_b(-b));
}
static inline double ru_sub(double a, double b) {
    return fp_b(fp_b(a) + fp_b(-b));
}
static inline double rd_sub(double a, double b) {
    return -fp_b(fp_b(-a) + fp_b(b));
}
static inline double ru_mul(double a, double b) {
    return fp_b(fp_b(a) * fp_b(b));
}
static inline double rd_mul(double a, double b) {
    return -fp_b(fp_b(-a) * fp_b(b));
}
static inline double ru_div(double a, double b) {
    return fp_b(fp_b(a) / fp_b(b));
}
static inline double rd_div(double a, double b) {
    return -fp_b(fp_b(-a) / fp_b(b));
}

/* Safe max/min that never suppress NaN. */
static inline double safe_max2(double a, double b) {
    if (isnan(a) || isnan(b)) return a + b;
    return (a > b) ? a : b;
}
static inline double safe_min2(double a, double b) {
    if (isnan(a) || isnan(b)) return a + b;
    return (a < b) ? a : b;
}

/* Midpoint-radius scalar ops (assuming active PIPE_RS_FE_UP rounding mode). */
static inline void mr_add(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    double hi = ru_add(am, bm);
    double lo = rd_add(am, bm);
    double half_w = ru_mul(0.5, ru_sub(hi, lo));
    double mid = ru_add(lo, half_w);
    double e1 = ru_sub(hi, mid);
    double e2 = ru_sub(mid, lo);
    double er = safe_max2(e1, e2);
#if defined(MUTANT_ROUNDING_ONLY)
    er = 0.0;
#elif defined(MUTANT_ENVELOPE_SIGN)
    er = -fabs(er);
#elif defined(MUTANT_HALF_GAMMA)
    er = ru_mul(0.5, er);
#endif
    *cm = mid;
    *cr = ru_add(ru_add(ar, br), er);
}

static inline void mr_sub(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    mr_add(am, ar, -bm, br, cm, cr);
}

static inline void mr_mul(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    double hi = ru_mul(am, bm);
    double lo = rd_mul(am, bm);
    double half_w = ru_mul(0.5, ru_sub(hi, lo));
    double mid = ru_add(lo, half_w);
    double e1 = ru_sub(hi, mid);
    double e2 = ru_sub(mid, lo);
    double er = safe_max2(e1, e2);
    double abs_a = fabs(am);
    double abs_b = fabs(bm);
    double prop = ru_add(ru_mul(abs_a, br), ru_mul(ar, ru_add(abs_b, br)));
#if defined(MUTANT_ROUNDING_ONLY)
    er = 0.0;
#elif defined(MUTANT_ENVELOPE_SIGN)
    er = -fabs(er);
    prop = -fabs(prop);
#elif defined(MUTANT_HALF_GAMMA)
    er = ru_mul(0.5, er);
    prop = ru_mul(0.5, prop);
#endif
    *cm = mid;
    *cr = ru_add(prop, er);
}

static inline void mr_cmul(double arm, double arr, double aim, double air,
                           double brm, double brr, double bim, double bir,
                           double *crm, double *crr, double *cim, double *cir) {
    double t1m, t1r, t2m, t2r, t3m, t3r, t4m, t4r;
    mr_mul(arm, arr, brm, brr, &t1m, &t1r);
    mr_mul(aim, air, bim, bir, &t2m, &t2r);
    mr_sub(t1m, t1r, t2m, t2r, crm, crr);
    mr_mul(arm, arr, bim, bir, &t3m, &t3r);
    mr_mul(aim, air, brm, brr, &t4m, &t4r);
    mr_add(t3m, t3r, t4m, t4r, cim, cir);
}

static inline void mr_cmac(double arm, double arr, double aim, double air,
                           double brm, double brr, double bim, double bir,
                           double *acc_rm, double *acc_rr,
                           double *acc_im, double *acc_ir) {
    double pm_r, pr_r, pm_i, pr_i;
    mr_cmul(arm, arr, aim, air, brm, brr, bim, bir, &pm_r, &pr_r, &pm_i, &pr_i);
    mr_add(*acc_rm, *acc_rr, pm_r, pr_r, acc_rm, acc_rr);
    mr_add(*acc_im, *acc_ir, pm_i, pr_i, acc_im, acc_ir);
}

/* Interval [lo, hi] arithmetic assuming active PIPE_RS_FE_UP rounding mode. */
typedef struct {
    double lo;
    double hi;
} iv_t;

static inline iv_t iv_add(iv_t a, iv_t b) {
    iv_t r;
    r.lo = rd_add(a.lo, b.lo);
    r.hi = ru_add(a.hi, b.hi);
    return r;
}

static inline iv_t iv_sub(iv_t a, iv_t b) {
    iv_t r;
    r.lo = rd_sub(a.lo, b.hi);
    r.hi = ru_sub(a.hi, b.lo);
    return r;
}

static inline iv_t iv_mul(iv_t a, iv_t b) {
    double u1 = ru_mul(a.lo, b.lo);
    double u2 = ru_mul(a.lo, b.hi);
    double u3 = ru_mul(a.hi, b.lo);
    double u4 = ru_mul(a.hi, b.hi);
    double hi = fmax(fmax(u1, u2), fmax(u3, u4));

    double d1 = rd_mul(a.lo, b.lo);
    double d2 = rd_mul(a.lo, b.hi);
    double d3 = rd_mul(a.hi, b.lo);
    double d4 = rd_mul(a.hi, b.hi);
    double lo = fmin(fmin(d1, d2), fmin(d3, d4));

    iv_t r = {lo, hi};
    return r;
}

static inline iv_t iv_sqr(iv_t a) {
    iv_t r;
    if (a.lo >= 0.0) {
        r.lo = rd_mul(a.lo, a.lo);
        r.hi = ru_mul(a.hi, a.hi);
    } else if (a.hi <= 0.0) {
        r.lo = rd_mul(a.hi, a.hi);
        r.hi = ru_mul(a.lo, a.lo);
    } else {
        double m = fmax(fabs(a.lo), fabs(a.hi));
        r.lo = 0.0;
        r.hi = ru_mul(m, m);
    }
    return r;
}

static inline iv_t iv_mul_half(iv_t a) {
    iv_t r;
    r.lo = rd_mul(0.5, a.lo);
    r.hi = ru_mul(0.5, a.hi);
    return r;
}

/* ============================================================================
 * 1. Per-Thread IEEE-754 Hardware Environment Verification
 * ============================================================================ */
static int pipe_rs_check_thread_env(void) {
    if (fegetround() != FE_TONEAREST) return -1;

#if defined(__x86_64__) || defined(_M_X64)
    unsigned int mxcsr = _mm_getcsr();
    /* Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040): both MUST be 0. */
    if ((mxcsr & 0x8040u) != 0u) return -2;
#elif defined(__aarch64__)
    uint64_t fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    /* Bit 24 = FZ (flush-to-zero): MUST be 0. */
    if ((fpcr & (1ULL << 24)) != 0ULL) return -2;
#endif

    /* Live subnormal arithmetic tests (1e-308 * 1e-10 != 0 and DBL_MIN * 0.5 != 0). */
    volatile double s1 = 1e-308;
    volatile double s2 = 1e-10;
    double sub1 = fp_b(s1 * s2);
    if (!(sub1 > 0.0 && sub1 < DBL_MIN)) return -3;

    volatile double dm = DBL_MIN;
    volatile double half = 0.5;
    double sub2 = fp_b(dm * half);
    if (!(sub2 > 0.0 && sub2 < DBL_MIN && fp_b(sub2 + sub2) == DBL_MIN)) return -3;

    if (!pipe_rs_is_mutant_build()) {
        set_ru();
        double up = ru_add(1.0, 1e-300);
        double dn = rd_sub(1.0, 1e-300);
        set_rn();
        if (!(up > 1.0 && dn < 1.0)) return -4;
    }
    return 0;
}

int pipe_rs_check_ieee754_env(void) {
    int rc = pipe_rs_check_thread_env();
    if (rc != 0) return rc;

    int omp_rc = 0;
    #pragma omp parallel
    {
        int trc = pipe_rs_check_thread_env();
        if (trc != 0) {
            #pragma omp critical
            {
                if (omp_rc == 0 || trc < omp_rc) omp_rc = trc;
            }
        }
    }
    return omp_rc;
}

/* ============================================================================
 * 2. Zero-FMA Midpoint-Radius Radix-2 1D & 2D FFT Helpers
 * ============================================================================ */
static int is_pow2(int n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}

static int validate_twiddles(int N,
                             const double *tw_rm, const double *tw_rr,
                             const double *tw_im, const double *tw_ir) {
    if (!is_pow2(N) || N < 2 || !tw_rm || !tw_rr || !tw_im || !tw_ir) return -1;
    int half = N >> 1;
    for (int k = 0; k < half; k++) {
        if (!isfinite(tw_rm[k]) || !isfinite(tw_rr[k]) ||
            !isfinite(tw_im[k]) || !isfinite(tw_ir[k]) ||
            !(tw_rr[k] >= 0.0) || !(tw_ir[k] >= 0.0)) {
            return -5;
        }
    }
    return 0;
}

static void fft1d_mr_inplace_ru(
    int N, int stride, int tw_sign,
    double *rm, double *rr, double *im, double *ir,
    const double *tw_rm, const double *tw_rr,
    const double *tw_im, const double *tw_ir,
    double scale
) {
    int j = 0;
    for (int i = 1; i < N; i++) {
        int bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            size_t pi = (size_t)i * (size_t)stride;
            size_t pj = (size_t)j * (size_t)stride;
            double t;
            t = rm[pi]; rm[pi] = rm[pj]; rm[pj] = t;
            t = rr[pi]; rr[pi] = rr[pj]; rr[pj] = t;
            t = im[pi]; im[pi] = im[pj]; im[pj] = t;
            t = ir[pi]; ir[pi] = ir[pj]; ir[pj] = t;
        }
    }

    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int tw_step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                int tw_idx = k * tw_step;
                size_t p0 = (size_t)(i + k) * (size_t)stride;
                size_t p1 = (size_t)(i + k + half) * (size_t)stride;

                double tw_im_m = (tw_sign >= 0) ? tw_im[tw_idx] : -tw_im[tw_idx];
                double ur_m = rm[p0], ur_r = rr[p0];
                double ui_m = im[p0], ui_r = ir[p0];
                double vr_m, vr_r, vi_m, vi_r;
                mr_cmul(rm[p1], rr[p1], im[p1], ir[p1],
                        tw_rm[tw_idx], tw_rr[tw_idx], tw_im_m, tw_ir[tw_idx],
                        &vr_m, &vr_r, &vi_m, &vi_r);

                mr_add(ur_m, ur_r, vr_m, vr_r, &rm[p0], &rr[p0]);
                mr_add(ui_m, ui_r, vi_m, vi_r, &im[p0], &ir[p0]);
                mr_sub(ur_m, ur_r, vr_m, vr_r, &rm[p1], &rr[p1]);
                mr_sub(ui_m, ui_r, vi_m, vi_r, &im[p1], &ir[p1]);
            }
        }
    }

    if (scale != 1.0) {
        for (int i = 0; i < N; i++) {
            size_t p = (size_t)i * (size_t)stride;
            double m1, r1, m2, r2;
            mr_mul(rm[p], rr[p], scale, 0.0, &m1, &r1);
            mr_mul(im[p], ir[p], scale, 0.0, &m2, &r2);
            rm[p] = m1; rr[p] = r1;
            im[p] = m2; ir[p] = r2;
        }
    }
}

static void fft2d_mr_inplace_ru(
    int N0, int N1, int tw_sign,
    double *rm, double *rr, double *im, double *ir,
    const double *tw0_rm, const double *tw0_rr,
    const double *tw0_im, const double *tw0_ir,
    const double *tw1_rm, const double *tw1_rr,
    const double *tw1_im, const double *tw1_ir,
    double scale
) {
    for (int r = 0; r < N0; r++) {
        size_t roff = (size_t)r * (size_t)N1;
        fft1d_mr_inplace_ru(N1, 1, tw_sign,
                            rm + roff, rr + roff, im + roff, ir + roff,
                            tw1_rm, tw1_rr, tw1_im, tw1_ir, 1.0);
    }
    for (int c = 0; c < N1; c++) {
        size_t coff = (size_t)c;
        fft1d_mr_inplace_ru(N0, N1, tw_sign,
                            rm + coff, rr + coff, im + coff, ir + coff,
                            tw0_rm, tw0_rr, tw0_im, tw0_ir, scale);
    }
}

/* ============================================================================
 * 3. Clean-Room Zero-FMA Midpoint-Radius 3D Cylindrical PDE Residual
 * ============================================================================ */
int pipe_rs_residual_3d_mr(
    int Nth_r, int Nz_r, int N_q_res,
    double Re_P,
    int nth_half, int nz_half,
    const double *twth_rm, const double *twth_rr,
    const double *twth_im, const double *twth_ir,
    const double *twz_rm,  const double *twz_rr,
    const double *twz_im,  const double *twz_ir,
    const double *sp_mr, const double *sp_rr,
    const double *sp_mi, const double *sp_ri,
    const double *w_mu_hi,
    int n_orbs,
    const int32_t *orb_im, const int32_t *orb_ik,
    const double *orb_morb, const double *orb_invlam_hi,
    double *res_mr, double *res_rr,
    double *res_mi, double *res_ri,
    double *E_orb_poinc_hi
) {
    if (!is_pow2(Nth_r) || Nth_r < 2 || !is_pow2(Nz_r) || Nz_r < 2 || N_q_res < 1) return -1;
    if (nth_half < 1 || nth_half > Nth_r || nz_half < 1 || nz_half > Nz_r || n_orbs < 1) return -1;
    if (!isfinite(Re_P) || !(Re_P >= 0.0)) return -1;
    if (!sp_mr || !sp_rr || !sp_mi || !sp_ri || !w_mu_hi ||
        !orb_im || !orb_ik || !orb_morb || !orb_invlam_hi ||
        !res_mr || !res_rr || !res_mi || !res_ri || !E_orb_poinc_hi) {
        return -1;
    }

    if (validate_twiddles(Nth_r, twth_rm, twth_rr, twth_im, twth_ir) != 0) return -5;
    if (validate_twiddles(Nz_r, twz_rm, twz_rr, twz_im, twz_ir) != 0) return -5;

    size_t plane_2d = (size_t)Nth_r * (size_t)Nz_r;
    if ((double)plane_2d > 4503599627370496.0) return -6; /* > 2^52 */
    if (plane_2d > SIZE_MAX / (size_t)N_q_res) return -6;
    size_t plane_3d = plane_2d * (size_t)N_q_res;
    if (plane_3d > SIZE_MAX / 12ULL || plane_2d > SIZE_MAX / (24ULL * sizeof(double))) return -6;

    for (int q = 0; q < N_q_res; q++) {
        if (!isfinite(w_mu_hi[q]) || !(w_mu_hi[q] > 0.0)) return -5;
    }
    for (int i = 0; i < n_orbs; i++) {
        if (orb_im[i] < 0 || orb_im[i] >= nth_half || orb_ik[i] < 0 || orb_ik[i] >= nz_half) {
            return -7;
        }
        if (!isfinite(orb_morb[i]) || !(orb_morb[i] > 0.0) ||
            !isfinite(orb_invlam_hi[i]) || !(orb_invlam_hi[i] > 0.0)) {
            return -7;
        }
    }

    double inv_sc = 1.0 / (double)plane_2d;
    int g_env_err = 0;
    int g_alloc_err = 0;
    int g_val_err = 0;

    #pragma omp parallel
    {
        int trc = pipe_rs_check_thread_env();
        if (trc != 0) {
            #pragma omp critical
            {
                if (g_env_err == 0 || trc < g_env_err) g_env_err = trc;
            }
        }

        /* 6 thread-local complex MR planes: ur, uth, ueff, np_p/rp, nz_p/rz, tmp(derivs/nm_p/rm) */
        double *work = (double *)malloc(6ULL * 4ULL * plane_2d * sizeof(double));
        if (!work) {
            #pragma omp atomic write
            g_alloc_err = 1;
        }

        #pragma omp barrier
        if (g_env_err == 0 && g_alloc_err == 0) {
            set_ru();

            double *u_rm[3], *u_rr[3], *u_im[3], *u_ir[3];
            for (int c = 0; c < 3; c++) {
                double *base = work + (size_t)c * 4ULL * plane_2d;
                u_rm[c] = base + 0ULL * plane_2d;
                u_rr[c] = base + 1ULL * plane_2d;
                u_im[c] = base + 2ULL * plane_2d;
                u_ir[c] = base + 3ULL * plane_2d;
            }
            double *acc_rm[2], *acc_rr[2], *acc_im[2], *acc_ir[2];
            for (int c = 0; c < 2; c++) {
                double *base = work + (size_t)(3 + c) * 4ULL * plane_2d;
                acc_rm[c] = base + 0ULL * plane_2d;
                acc_rr[c] = base + 1ULL * plane_2d;
                acc_im[c] = base + 2ULL * plane_2d;
                acc_ir[c] = base + 3ULL * plane_2d;
            }
            double *tmp_base = work + 5ULL * 4ULL * plane_2d;
            double *tmp_rm = tmp_base + 0ULL * plane_2d;
            double *tmp_rr = tmp_base + 1ULL * plane_2d;
            double *tmp_im = tmp_base + 2ULL * plane_2d;
            double *tmp_ir = tmp_base + 3ULL * plane_2d;

            #pragma omp for schedule(dynamic, 1)
            for (int q = 0; q < N_q_res; q++) {
                int abort_q = 0;
                #pragma omp atomic read
                abort_q = g_val_err;
                if (abort_q != 0) continue;

                int local_bad = 0;
                /* 1. Gather and forward-FFT ur (0), uth (1), ueff (2). */
                for (int c = 0; c < 3; c++) {
                    const double *f_mr = sp_mr + (size_t)c * plane_3d + (size_t)q;
                    const double *f_rr = sp_rr + (size_t)c * plane_3d + (size_t)q;
                    const double *f_mi = sp_mi + (size_t)c * plane_3d + (size_t)q;
                    const double *f_ri = sp_ri + (size_t)c * plane_3d + (size_t)q;
                    for (size_t p = 0; p < plane_2d; p++) {
                        size_t src = p * (size_t)N_q_res;
                        double rm = f_mr[src], rr = f_rr[src];
                        double im = f_mi[src], ir = f_ri[src];
                        if (!isfinite(rm) || !isfinite(rr) || !isfinite(im) || !isfinite(ir) ||
                            !(rr >= 0.0) || !(ir >= 0.0)) {
                            local_bad = 1;
                            break;
                        }
                        u_rm[c][p] = rm; u_rr[c][p] = rr;
                        u_im[c][p] = im; u_ir[c][p] = ir;
                    }
                    if (local_bad) break;
                    fft2d_mr_inplace_ru(Nth_r, Nz_r, +1,
                                        u_rm[c], u_rr[c], u_im[c], u_ir[c],
                                        twth_rm, twth_rr, twth_im, twth_ir,
                                        twz_rm, twz_rr, twz_im, twz_ir, 1.0);
                }
                if (local_bad) {
                    #pragma omp atomic write
                    g_val_err = -30;
                    continue;
                }

                memset(acc_rm[0], 0, 8ULL * plane_2d * sizeof(double));

                /* 2. Accumulate advection products into acc[0] (np) and acc[1] (nz). */
                for (int out_c = 0; out_c < 2; out_c++) {
                    for (int vel_c = 0; vel_c < 3; vel_c++) {
                        int f_idx = 3 + out_c * 3 + vel_c;
                        const double *f_mr = sp_mr + (size_t)f_idx * plane_3d + (size_t)q;
                        const double *f_rr = sp_rr + (size_t)f_idx * plane_3d + (size_t)q;
                        const double *f_mi = sp_mi + (size_t)f_idx * plane_3d + (size_t)q;
                        const double *f_ri = sp_ri + (size_t)f_idx * plane_3d + (size_t)q;
                        for (size_t p = 0; p < plane_2d; p++) {
                            size_t src = p * (size_t)N_q_res;
                            double rm = f_mr[src], rr = f_rr[src];
                            double im = f_mi[src], ir = f_ri[src];
                            if (!isfinite(rm) || !isfinite(rr) || !isfinite(im) || !isfinite(ir) ||
                                !(rr >= 0.0) || !(ir >= 0.0)) {
                                local_bad = 1;
                                break;
                            }
                            tmp_rm[p] = rm; tmp_rr[p] = rr;
                            tmp_im[p] = im; tmp_ir[p] = ir;
                        }
                        if (local_bad) break;
                        fft2d_mr_inplace_ru(Nth_r, Nz_r, +1,
                                            tmp_rm, tmp_rr, tmp_im, tmp_ir,
                                            twth_rm, twth_rr, twth_im, twth_ir,
                                            twz_rm, twz_rr, twz_im, twz_ir, 1.0);
                        for (size_t p = 0; p < plane_2d; p++) {
                            mr_cmac(u_rm[vel_c][p], u_rr[vel_c][p], u_im[vel_c][p], u_ir[vel_c][p],
                                    tmp_rm[p], tmp_rr[p], tmp_im[p], tmp_ir[p],
                                    &acc_rm[out_c][p], &acc_rr[out_c][p],
                                    &acc_im[out_c][p], &acc_ir[out_c][p]);
                        }
                    }
                    if (local_bad) break;
                }
                if (local_bad) {
                    #pragma omp atomic write
                    g_val_err = -30;
                    continue;
                }

                /* Scale by Re_P and set tmp = nm_p = conj(np_p). */
                for (size_t p = 0; p < plane_2d; p++) {
                    double m_r, r_r, m_i, r_i;
                    mr_mul(acc_rm[0][p], acc_rr[0][p], Re_P, 0.0, &m_r, &r_r);
                    mr_mul(acc_im[0][p], acc_ir[0][p], Re_P, 0.0, &m_i, &r_i);
                    acc_rm[0][p] = m_r; acc_rr[0][p] = r_r;
                    acc_im[0][p] = m_i; acc_ir[0][p] = r_i;
                    tmp_rm[p] = m_r;    tmp_rr[p] = r_r;
                    tmp_im[p] = -m_i;   tmp_ir[p] = r_i;

                    mr_mul(acc_rm[1][p], acc_rr[1][p], Re_P, 0.0, &m_r, &r_r);
                    mr_mul(acc_im[1][p], acc_ir[1][p], Re_P, 0.0, &m_i, &r_i);
                    acc_rm[1][p] = m_r; acc_rr[1][p] = r_r;
                    acc_im[1][p] = m_i; acc_ir[1][p] = r_i;
                }

                /* 3. Inverse 2D FFT on (np_p -> acc[0], nm_p -> tmp, nz_p -> acc[1]). */
                fft2d_mr_inplace_ru(Nth_r, Nz_r, -1,
                                    acc_rm[0], acc_rr[0], acc_im[0], acc_ir[0],
                                    twth_rm, twth_rr, twth_im, twth_ir,
                                    twz_rm, twz_rr, twz_im, twz_ir, inv_sc);
                fft2d_mr_inplace_ru(Nth_r, Nz_r, -1,
                                    tmp_rm, tmp_rr, tmp_im, tmp_ir,
                                    twth_rm, twth_rr, twth_im, twth_ir,
                                    twz_rm, twz_rr, twz_im, twz_ir, inv_sc);
                fft2d_mr_inplace_ru(Nth_r, Nz_r, -1,
                                    acc_rm[1], acc_rr[1], acc_im[1], acc_ir[1],
                                    twth_rm, twth_rr, twth_im, twth_ir,
                                    twz_rm, twz_rr, twz_im, twz_ir, inv_sc);

                /* 4. Add mlap_p (9), mlap_m (10), mlap_z (11) and write res[0..2]. */
                double *src_rm[3] = {acc_rm[0], tmp_rm, acc_rm[1]};
                double *src_rr[3] = {acc_rr[0], tmp_rr, acc_rr[1]};
                double *src_im[3] = {acc_im[0], tmp_im, acc_im[1]};
                double *src_ir[3] = {acc_ir[0], tmp_ir, acc_ir[1]};
                for (int c = 0; c < 3; c++) {
                    const double *l_mr = sp_mr + (size_t)(9 + c) * plane_3d + (size_t)q;
                    const double *l_rr = sp_rr + (size_t)(9 + c) * plane_3d + (size_t)q;
                    const double *l_mi = sp_mi + (size_t)(9 + c) * plane_3d + (size_t)q;
                    const double *l_ri = sp_ri + (size_t)(9 + c) * plane_3d + (size_t)q;
                    double *o_mr = res_mr + (size_t)c * plane_3d + (size_t)q;
                    double *o_rr = res_rr + (size_t)c * plane_3d + (size_t)q;
                    double *o_mi = res_mi + (size_t)c * plane_3d + (size_t)q;
                    double *o_ri = res_ri + (size_t)c * plane_3d + (size_t)q;
                    for (size_t p = 0; p < plane_2d; p++) {
                        size_t idx = p * (size_t)N_q_res;
                        double lm_r = l_mr[idx], lr_r = l_rr[idx];
                        double lm_i = l_mi[idx], lr_i = l_ri[idx];
                        if (!isfinite(lm_r) || !isfinite(lr_r) || !isfinite(lm_i) || !isfinite(lr_i) ||
                            !(lr_r >= 0.0) || !(lr_i >= 0.0)) {
                            local_bad = 1;
                            break;
                        }
                        double om_r, or_r, om_i, or_i;
                        mr_add(src_rm[c][p], src_rr[c][p], lm_r, lr_r, &om_r, &or_r);
                        mr_add(src_im[c][p], src_ir[c][p], lm_i, lr_i, &om_i, &or_i);
                        if (!isfinite(om_r) || !isfinite(or_r) || !isfinite(om_i) || !isfinite(or_i)) {
                            local_bad = 1;
                            break;
                        }
                        o_mr[idx] = om_r; o_rr[idx] = or_r;
                        o_mi[idx] = om_i; o_ri[idx] = or_i;
                    }
                    if (local_bad) break;
                }
                if (local_bad) {
                    #pragma omp atomic write
                    g_val_err = -30;
                }
            }

            /* Implicit barrier at end of omp for guarantees res_* complete and g_val_err visible. */
            int err_now = 0;
            #pragma omp atomic read
            err_now = g_val_err;
            if (err_now == 0) {
                #pragma omp for schedule(static)
                for (int i = 0; i < n_orbs; i++) {
                    size_t mode_off = ((size_t)orb_im[i] * (size_t)Nz_r + (size_t)orb_ik[i]) * (size_t)N_q_res;
                    const double *rp_mr_p = res_mr + 0ULL * plane_3d + mode_off;
                    const double *rp_rr_p = res_rr + 0ULL * plane_3d + mode_off;
                    const double *rp_mi_p = res_mi + 0ULL * plane_3d + mode_off;
                    const double *rp_ri_p = res_ri + 0ULL * plane_3d + mode_off;
                    const double *rm_mr_p = res_mr + 1ULL * plane_3d + mode_off;
                    const double *rm_rr_p = res_rr + 1ULL * plane_3d + mode_off;
                    const double *rm_mi_p = res_mi + 1ULL * plane_3d + mode_off;
                    const double *rm_ri_p = res_ri + 1ULL * plane_3d + mode_off;
                    const double *rz_mr_p = res_mr + 2ULL * plane_3d + mode_off;
                    const double *rz_rr_p = res_rr + 2ULL * plane_3d + mode_off;
                    const double *rz_mi_p = res_mi + 2ULL * plane_3d + mode_off;
                    const double *rz_ri_p = res_ri + 2ULL * plane_3d + mode_off;

                    double s_l2 = 0.0;
                    for (int q = 0; q < N_q_res; q++) {
                        double pr_b = ru_add(fabs(rp_mr_p[q]), rp_rr_p[q]);
                        double pi_b = ru_add(fabs(rp_mi_p[q]), rp_ri_p[q]);
                        double mr_b = ru_add(fabs(rm_mr_p[q]), rm_rr_p[q]);
                        double mi_b = ru_add(fabs(rm_mi_p[q]), rm_ri_p[q]);
                        double zr_b = ru_add(fabs(rz_mr_p[q]), rz_rr_p[q]);
                        double zi_b = ru_add(fabs(rz_mi_p[q]), rz_ri_p[q]);
#if defined(MUTANT_ENVELOPE_SIGN)
                        if (pr_b < 0.0) pr_b = 0.0;
                        if (pi_b < 0.0) pi_b = 0.0;
                        if (mr_b < 0.0) mr_b = 0.0;
                        if (mi_b < 0.0) mi_b = 0.0;
                        if (zr_b < 0.0) zr_b = 0.0;
                        if (zi_b < 0.0) zi_b = 0.0;
#endif
                        double rp2 = ru_add(ru_mul(pr_b, pr_b), ru_mul(pi_b, pi_b));
                        double rm2 = ru_add(ru_mul(mr_b, mr_b), ru_mul(mi_b, mi_b));
                        double rz2 = ru_add(ru_mul(zr_b, zr_b), ru_mul(zi_b, zi_b));
                        double dens_q = ru_add(ru_mul(0.5, ru_add(rp2, rm2)), rz2);
                        s_l2 = ru_add(s_l2, ru_mul(w_mu_hi[q], dens_q));
                    }
                    double e_p = ru_mul(ru_mul(orb_morb[i], orb_invlam_hi[i]), s_l2);
                    if (!isfinite(e_p) || !(e_p >= 0.0)) {
                        #pragma omp atomic write
                        g_val_err = -30;
                        e_p = INFINITY;
                    }
                    E_orb_poinc_hi[i] = e_p;
                }
            }
            set_rn();
        }
        free(work);
    }

    if (g_env_err != 0) return g_env_err;
    if (g_alloc_err != 0) return -20;
    if (g_val_err != 0) return g_val_err;
    return 0;
}

/* ============================================================================
 * 4. Verified Zero-FMA 3x3 Sylvester Strain PD Checker & D_3 Burnside Verifier
 * ============================================================================ */
static inline int check_sylvester_3x3_one(
    iv_t s00, iv_t s11, iv_t s22,
    iv_t s01, iv_t s02, iv_t s12,
    double S_grid,
    double *m3_lo_out,
    double *eig_lo_out,
    int *passed_out
) {
    iv_t sg = {S_grid, S_grid};
    iv_t a11 = iv_add(s00, sg);
    iv_t a22 = iv_add(s11, sg);
    iv_t a33 = iv_add(s22, sg);
    iv_t a12 = s01;
    iv_t a13 = s02;
    iv_t a23 = s12;

    if (!isfinite(a11.lo) || !isfinite(a11.hi) ||
        !isfinite(a22.lo) || !isfinite(a22.hi) ||
        !isfinite(a33.lo) || !isfinite(a33.hi) ||
        !isfinite(a12.lo) || !isfinite(a12.hi) ||
        !isfinite(a13.lo) || !isfinite(a13.hi) ||
        !isfinite(a23.lo) || !isfinite(a23.hi)) {
        *m3_lo_out = -INFINITY;
        *eig_lo_out = -INFINITY;
        *passed_out = 0;
        return -1;
    }

    iv_t m1 = a11;
    iv_t m2 = iv_sub(iv_mul(a11, a22), iv_sqr(a12));
    iv_t c1 = iv_sub(iv_mul(a22, a33), iv_sqr(a23));
    iv_t c2 = iv_sub(iv_mul(a12, a33), iv_mul(a13, a23));
    iv_t c3 = iv_sub(iv_mul(a12, a23), iv_mul(a13, a22));
    iv_t m3 = iv_add(iv_sub(iv_mul(a11, c1), iv_mul(a12, c2)), iv_mul(a13, c3));
    iv_t c4 = iv_sub(iv_mul(a11, a33), iv_sqr(a13));

    if (!isfinite(m1.lo) || !isfinite(m2.lo) || !isfinite(m2.hi) ||
        !isfinite(c1.hi) || !isfinite(c4.hi) ||
        !isfinite(m3.lo) || !isfinite(m3.hi)) {
        *m3_lo_out = -INFINITY;
        *eig_lo_out = -INFINITY;
        *passed_out = 0;
        return -1;
    }

    int ok = (m1.lo > 0.0 && m2.lo > 0.0 && m3.lo > 0.0) ? 1 : 0;
    *m3_lo_out = m3.lo;
    *passed_out = ok;

    if (ok) {
        double p2_hi = ru_add(ru_add(m2.hi, c1.hi), c4.hi);
        if (!isfinite(p2_hi)) {
            *passed_out = 0;
            return -1;
        }
        *eig_lo_out = (p2_hi > 0.0) ? rd_div(m3.lo, p2_hi) : 0.0;
    } else {
        double abs12 = fmax(fabs(a12.lo), fabs(a12.hi));
        double abs13 = fmax(fabs(a13.lo), fabs(a13.hi));
        double abs23 = fmax(fabs(a23.lo), fabs(a23.hi));
        double g0 = rd_sub(a11.lo, ru_add(abs12, abs13));
        double g1 = rd_sub(a22.lo, ru_add(abs12, abs23));
        double g2 = rd_sub(a33.lo, ru_add(abs13, abs23));
        double gersh = safe_min2(g0, safe_min2(g1, g2));
        if (!isfinite(gersh)) return -1;
        *eig_lo_out = safe_min2(0.0, gersh);
    }
    return 0;
}

int64_t pipe_rs_strain_d3_sylvester(
    int r_cnt, int N_phi, int N_z,
    int n_modes,
    const int32_t *mode_im, const int32_t *mode_ik,
    double S_grid,
    const double *b_rm, const double *b_rr,
    const double *b_im, const double *b_ir,
    const double *twp_rm, const double *twp_rr,
    const double *twp_im, const double *twp_ir,
    const double *twz_rm, const double *twz_rr,
    const double *twz_im, const double *twz_ir,
    double *out_min_m3_lo,
    double *out_min_eig_lo
) {
    if (r_cnt < 1 || !is_pow2(N_phi) || N_phi < 2 || !is_pow2(N_z) || N_z < 2 || n_modes < 1) {
        return -1;
    }
    if (!isfinite(S_grid) || !mode_im || !mode_ik || !b_rm || !b_rr || !b_im || !b_ir) {
        return -1;
    }
    if (validate_twiddles(N_phi, twp_rm, twp_rr, twp_im, twp_ir) != 0) return -5;
    if (validate_twiddles(N_z,   twz_rm, twz_rr, twz_im, twz_ir) != 0) return -5;

    size_t plane_2d = (size_t)N_phi * (size_t)N_z;
    if (plane_2d > SIZE_MAX / (24ULL * sizeof(double))) return -6;
    if ((size_t)n_modes > SIZE_MAX / 6ULL) return -6;
    size_t slice_6m = 6ULL * (size_t)n_modes;
    if ((size_t)r_cnt > SIZE_MAX / slice_6m) return -6;

    /* Validate mode indices and guard against aliasing/duplicates mod (N_phi, N_z). */
    size_t *mode_flat = (size_t *)malloc((size_t)n_modes * sizeof(size_t));
    uint8_t *seen = (uint8_t *)calloc(plane_2d, sizeof(uint8_t));
    if (!mode_flat || !seen) {
        free(mode_flat);
        free(seen);
        return -20;
    }
    for (int n = 0; n < n_modes; n++) {
        int raw_im = mode_im[n];
        int raw_ik = mode_ik[n];
        if (raw_im <= -N_phi || raw_im >= N_phi || raw_ik <= -N_z || raw_ik >= N_z) {
            free(mode_flat);
            free(seen);
            return -7;
        }
        int im = ((raw_im % N_phi) + N_phi) % N_phi;
        int ik = ((raw_ik % N_z) + N_z) % N_z;
        size_t fidx = (size_t)im * (size_t)N_z + (size_t)ik;
        if (seen[fidx]) {
            free(mode_flat);
            free(seen);
            return -8;
        }
        seen[fidx] = 1;
        mode_flat[n] = fidx;
    }
    free(seen);

    int half_nz = N_z >> 1;
    int g_env_err = 0;
    int g_alloc_err = 0;
    int g_val_err = 0;
    int64_t g_fails = 0;
    double g_min_m3 = INFINITY;
    double g_min_eig = INFINITY;

    #pragma omp parallel
    {
        int trc = pipe_rs_check_thread_env();
        if (trc != 0) {
            #pragma omp critical
            {
                if (g_env_err == 0 || trc < g_env_err) g_env_err = trc;
            }
        }

        double *work = (double *)malloc(6ULL * 4ULL * plane_2d * sizeof(double));
        if (!work) {
            #pragma omp atomic write
            g_alloc_err = 1;
        }

        #pragma omp barrier
        if (g_env_err == 0 && g_alloc_err == 0) {
            set_ru();

            double *p_rm[6], *p_rr[6], *p_im[6], *p_ir[6];
            for (int c = 0; c < 6; c++) {
                double *base = work + (size_t)c * 4ULL * plane_2d;
                p_rm[c] = base + 0ULL * plane_2d;
                p_rr[c] = base + 1ULL * plane_2d;
                p_im[c] = base + 2ULL * plane_2d;
                p_ir[c] = base + 3ULL * plane_2d;
            }

            int64_t loc_fails = 0;
            double loc_min_m3 = INFINITY;
            double loc_min_eig = INFINITY;
            int loc_val_err = 0;

            #pragma omp for schedule(dynamic, 4)
            for (int ri = 0; ri < r_cnt; ri++) {
                if (loc_val_err != 0) continue;

                memset(work, 0, 6ULL * 4ULL * plane_2d * sizeof(double));
                size_t r_base = (size_t)ri * slice_6m;

                for (int c = 0; c < 6; c++) {
                    size_t c_base = r_base + (size_t)c * (size_t)n_modes;
                    for (int n = 0; n < n_modes; n++) {
                        size_t src = c_base + (size_t)n;
                        double rm = b_rm[src], rr = b_rr[src];
                        double im = b_im[src], ir = b_ir[src];
                        if (!isfinite(rm) || !isfinite(rr) || !isfinite(im) || !isfinite(ir) ||
                            !(rr >= 0.0) || !(ir >= 0.0)) {
                            loc_val_err = -30;
                            break;
                        }
                        size_t dst = mode_flat[n];
                        p_rm[c][dst] = rm; p_rr[c][dst] = rr;
                        p_im[c][dst] = im; p_ir[c][dst] = ir;
                    }
                    if (loc_val_err != 0) break;
                    fft2d_mr_inplace_ru(N_phi, N_z, +1,
                                        p_rm[c], p_rr[c], p_im[c], p_ir[c],
                                        twp_rm, twp_rr, twp_im, twp_ir,
                                        twz_rm, twz_rr, twz_im, twz_ir, 1.0);
                }
                if (loc_val_err != 0) continue;

                /* 6x Burnside D_3 reduction: R_3 -> [0..N_phi-1], S -> k_z in [0..N_z/2 - 1]. */
                for (int j_phi = 0; j_phi < N_phi; j_phi++) {
                    size_t row_off = (size_t)j_phi * (size_t)N_z;
                    for (int k_z = 0; k_z < half_nz; k_z++) {
                        size_t idx = row_off + (size_t)k_z;

                        iv_t b0r = {rd_sub(p_rm[0][idx], p_rr[0][idx]), ru_add(p_rm[0][idx], p_rr[0][idx])};
                        iv_t b0i = {rd_sub(p_im[0][idx], p_ir[0][idx]), ru_add(p_im[0][idx], p_ir[0][idx])};
                        iv_t b1r = {rd_sub(p_rm[1][idx], p_rr[1][idx]), ru_add(p_rm[1][idx], p_rr[1][idx])};
                        iv_t b1i = {rd_sub(p_im[1][idx], p_ir[1][idx]), ru_add(p_im[1][idx], p_ir[1][idx])};
                        iv_t b2r = {rd_sub(p_rm[2][idx], p_rr[2][idx]), ru_add(p_rm[2][idx], p_rr[2][idx])};
                        iv_t b2i = {rd_sub(p_im[2][idx], p_ir[2][idx]), ru_add(p_im[2][idx], p_ir[2][idx])};
                        iv_t b3r = {rd_sub(p_rm[3][idx], p_rr[3][idx]), ru_add(p_rm[3][idx], p_rr[3][idx])};
                        iv_t b4r = {rd_sub(p_rm[4][idx], p_rr[4][idx]), ru_add(p_rm[4][idx], p_rr[4][idx])};
                        iv_t b5r = {rd_sub(p_rm[5][idx], p_rr[5][idx]), ru_add(p_rm[5][idx], p_rr[5][idx])};

                        iv_t s00 = b0r;
                        iv_t s11 = b1i;
                        iv_t s22 = b5r;
                        iv_t s01 = iv_mul_half(iv_add(b0i, b1r));
                        iv_t s02 = iv_mul_half(iv_add(b3r, b2r));
                        iv_t s12 = iv_mul_half(iv_add(b4r, b2i));

                        double m3_lo = 0.0, eig_lo = 0.0;
                        int passed = 0;
                        if (check_sylvester_3x3_one(s00, s11, s22, s01, s02, s12,
                                                    S_grid, &m3_lo, &eig_lo, &passed) != 0) {
                            loc_val_err = -30;
                            break;
                        }
                        if (!passed) loc_fails++;
                        loc_min_m3 = safe_min2(loc_min_m3, m3_lo);
                        loc_min_eig = safe_min2(loc_min_eig, eig_lo);
                    }
                    if (loc_val_err != 0) break;
                }
            }

            #pragma omp critical
            {
                if (loc_val_err != 0) g_val_err = loc_val_err;
                g_fails += loc_fails;
                g_min_m3 = safe_min2(g_min_m3, loc_min_m3);
                g_min_eig = safe_min2(g_min_eig, loc_min_eig);
            }
            set_rn();
        }
        free(work);
    }

    free(mode_flat);

    if (g_env_err != 0) return (int64_t)g_env_err;
    if (g_alloc_err != 0) return -20;
    if (g_val_err != 0) return (int64_t)g_val_err;
    if (!isfinite(g_min_m3) || !isfinite(g_min_eig)) return -30;

    if (out_min_m3_lo) *out_min_m3_lo = g_min_m3;
    if (out_min_eig_lo) *out_min_eig_lo = g_min_eig;
    return g_fails;
}

/* ============================================================================
 * 5. Single-Point Zero-FMA Strain Tensor & Sylvester Evaluator
 * ============================================================================ */
int pipe_rs_eval_strain_point(
    int n_modes,
    double S_grid,
    const double *b_slice_rm, const double *b_slice_rr,
    const double *b_slice_im, const double *b_slice_ir,
    const double *phase_rm, const double *phase_rr,
    const double *phase_im, const double *phase_ir,
    double out_s_lo[6],
    double out_s_hi[6],
    double *out_m3_lo,
    int *out_passed
) {
    if (n_modes < 1 || !isfinite(S_grid) ||
        !b_slice_rm || !b_slice_rr || !b_slice_im || !b_slice_ir ||
        !phase_rm || !phase_rr || !phase_im || !phase_ir ||
        !out_s_lo || !out_s_hi) {
        return -1;
    }

    int trc = pipe_rs_check_thread_env();
    if (trc != 0) return trc;

    for (int n = 0; n < n_modes; n++) {
        if (!isfinite(phase_rm[n]) || !isfinite(phase_rr[n]) ||
            !isfinite(phase_im[n]) || !isfinite(phase_ir[n]) ||
            !(phase_rr[n] >= 0.0) || !(phase_ir[n] >= 0.0)) {
            return -5;
        }
    }

    set_ru();

    double b_pt_rm[6], b_pt_rr[6], b_pt_im[6], b_pt_ir[6];
    for (int c = 0; c < 6; c++) {
        size_t off = (size_t)c * (size_t)n_modes;
        double acc_rm = 0.0, acc_rr = 0.0, acc_im = 0.0, acc_ir = 0.0;
        for (int n = 0; n < n_modes; n++) {
            double rm = b_slice_rm[off + (size_t)n], rr = b_slice_rr[off + (size_t)n];
            double im = b_slice_im[off + (size_t)n], ir = b_slice_ir[off + (size_t)n];
            if (!isfinite(rm) || !isfinite(rr) || !isfinite(im) || !isfinite(ir) ||
                !(rr >= 0.0) || !(ir >= 0.0)) {
                set_rn();
                return -30;
            }
            mr_cmac(rm, rr, im, ir,
                    phase_rm[n], phase_rr[n], phase_im[n], phase_ir[n],
                    &acc_rm, &acc_rr, &acc_im, &acc_ir);
        }
        b_pt_rm[c] = acc_rm; b_pt_rr[c] = acc_rr;
        b_pt_im[c] = acc_im; b_pt_ir[c] = acc_ir;
    }

    iv_t b0r = {rd_sub(b_pt_rm[0], b_pt_rr[0]), ru_add(b_pt_rm[0], b_pt_rr[0])};
    iv_t b0i = {rd_sub(b_pt_im[0], b_pt_ir[0]), ru_add(b_pt_im[0], b_pt_ir[0])};
    iv_t b1r = {rd_sub(b_pt_rm[1], b_pt_rr[1]), ru_add(b_pt_rm[1], b_pt_rr[1])};
    iv_t b1i = {rd_sub(b_pt_im[1], b_pt_ir[1]), ru_add(b_pt_im[1], b_pt_ir[1])};
    iv_t b2r = {rd_sub(b_pt_rm[2], b_pt_rr[2]), ru_add(b_pt_rm[2], b_pt_rr[2])};
    iv_t b2i = {rd_sub(b_pt_im[2], b_pt_ir[2]), ru_add(b_pt_im[2], b_pt_ir[2])};
    iv_t b3r = {rd_sub(b_pt_rm[3], b_pt_rr[3]), ru_add(b_pt_rm[3], b_pt_rr[3])};
    iv_t b4r = {rd_sub(b_pt_rm[4], b_pt_rr[4]), ru_add(b_pt_rm[4], b_pt_rr[4])};
    iv_t b5r = {rd_sub(b_pt_rm[5], b_pt_rr[5]), ru_add(b_pt_rm[5], b_pt_rr[5])};

    iv_t s[6];
    s[0] = b0r;
    s[1] = b1i;
    s[2] = b5r;
    s[3] = iv_mul_half(iv_add(b0i, b1r));
    s[4] = iv_mul_half(iv_add(b3r, b2r));
    s[5] = iv_mul_half(iv_add(b4r, b2i));

    iv_t sg = {S_grid, S_grid};
    out_s_lo[0] = rd_add(s[0].lo, sg.lo); out_s_hi[0] = ru_add(s[0].hi, sg.hi);
    out_s_lo[1] = rd_add(s[1].lo, sg.lo); out_s_hi[1] = ru_add(s[1].hi, sg.hi);
    out_s_lo[2] = rd_add(s[2].lo, sg.lo); out_s_hi[2] = ru_add(s[2].hi, sg.hi);
    out_s_lo[3] = s[3].lo;                out_s_hi[3] = s[3].hi;
    out_s_lo[4] = s[4].lo;                out_s_hi[4] = s[4].hi;
    out_s_lo[5] = s[5].lo;                out_s_hi[5] = s[5].hi;

    double m3_lo = 0.0, eig_lo = 0.0;
    int passed = 0;
    int sy_rc = check_sylvester_3x3_one(s[0], s[1], s[2], s[3], s[4], s[5],
                                        S_grid, &m3_lo, &eig_lo, &passed);
    set_rn();
    if (sy_rc != 0) return -30;

    if (out_m3_lo) *out_m3_lo = m3_lo;
    if (out_passed) *out_passed = passed;
    return 0;
}
