#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

#include "pipe_rump_core.h"

#include <cblas.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(HAVE_LAPACKE) && HAVE_LAPACKE
  #if defined(__has_include)
    #if __has_include(<lapacke.h>)
      #include <lapacke.h>
    #elif __has_include(<lapacke/lapacke.h>)
      #include <lapacke/lapacke.h>
    #else
      #ifndef LAPACK_ROW_MAJOR
      #define LAPACK_ROW_MAJOR 101
      #endif
      #ifndef lapack_int
      #define lapack_int int
      #endif
      extern lapack_int LAPACKE_dgetrf(int matrix_layout, lapack_int m, lapack_int n, double *a, lapack_int lda, lapack_int *ipiv);
      extern lapack_int LAPACKE_dgetri(int matrix_layout, lapack_int n, double *a, lapack_int lda, const lapack_int *ipiv);
      extern lapack_int LAPACKE_dpotrf(int matrix_layout, char uplo, lapack_int n, double *a, lapack_int lda);
      extern lapack_int LAPACKE_dsyevd(int matrix_layout, char jobz, char uplo, lapack_int n, double *a, lapack_int lda, double *w);
    #endif
  #else
    #include <lapacke.h>
  #endif
#else
  /* Fortran LAPACK fallback when LAPACKE is unavailable on minimal systems. */
  extern void dgetrf_(const int *m, const int *n, double *a, const int *lda, int *ipiv, int *info);
  extern void dgetri_(const int *n, double *a, const int *lda, const int *ipiv, double *work, const int *lwork, int *info);
  extern void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
  extern void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda, double *w,
                      double *work, const int *lwork, int *iwork, const int *liwork, int *info);
#endif

#if defined(__linux__) || defined(__APPLE__)
extern void openblas_set_num_threads(int num_threads);
extern int  openblas_get_num_threads(void);
extern char *openblas_get_config(void) __attribute__((weak));
extern char *openblas_get_corename(void) __attribute__((weak));
extern int  openblas_get_parallel(void) __attribute__((weak));
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

static int g_max_blas_threads = 0;
static int g_cur_blas_threads = 0;

static int enforce_single_thread_blas(void) {
#if defined(__linux__) || defined(__APPLE__)
    if (g_cur_blas_threads != 1) {
        openblas_set_num_threads(1);
        g_cur_blas_threads = 1;
    }
    int nt = openblas_get_num_threads();
    if (nt != 1) {
        openblas_set_num_threads(1);
        nt = openblas_get_num_threads();
        if (nt != 1) return -41;
    }
    g_cur_blas_threads = 1;
    return 0;
#else
    return -41;
#endif
}

void pipe_rump_set_threads(int omp_threads, int blas_threads) {
    if (omp_threads > 0) {
        /* Ubuntu/Linux system OpenBLAS is typically built with MAX_THREADS=64;
         * cap OpenMP caller threads to 64 so concurrent tile calls never exceed
         * OpenBLAS's precompiled thread-metadata table. */
        int capped_omp = (omp_threads > 64) ? 64 : omp_threads;
        omp_set_num_threads(capped_omp);
    }
    if (blas_threads > 0) {
        g_max_blas_threads = (blas_threads > 64) ? 64 : blas_threads;
    }
    /* Proof-bearing BLAS always executes strictly single-threaded inside
     * checked OpenMP worker tiles; g_max_blas_threads is used only inside
     * untrusted LAPACK guess routines and restored to 1 immediately after. */
    (void)enforce_single_thread_blas();
}

static inline void ensure_blas_threads(int want) {
#if defined(__linux__) || defined(__APPLE__)
    if (g_max_blas_threads <= 0) {
        g_max_blas_threads = openblas_get_num_threads();
        if (g_max_blas_threads <= 0) g_max_blas_threads = 1;
        g_cur_blas_threads = g_max_blas_threads;
    }
    int target = (want <= 0 || want > g_max_blas_threads) ? g_max_blas_threads : want;
    if (target != g_cur_blas_threads) {
        openblas_set_num_threads(target);
        g_cur_blas_threads = target;
    }
#else
    (void)want;
#endif
}

int pipe_rump_get_blas_provenance(
    char *config_buf, int config_cap,
    char *core_buf, int core_cap,
    int *out_parallel,
    int *out_blas_threads,
    int *out_omp_max_threads
) {
    const char *cfg = "unknown";
    const char *core = "unknown";
    int par = -1;
    int bt = -1;
#if defined(__linux__) || defined(__APPLE__)
    if (openblas_get_config) {
        const char *p = openblas_get_config();
        if (p) cfg = p;
    }
    if (openblas_get_corename) {
        const char *p = openblas_get_corename();
        if (p) core = p;
    }
    if (openblas_get_parallel) {
        par = openblas_get_parallel();
    }
    int rc_st = enforce_single_thread_blas();
    bt = openblas_get_num_threads();
    if (rc_st != 0 || bt != 1) {
        if (out_blas_threads) *out_blas_threads = bt;
        return -41;
    }
#else
    return -41;
#endif
    if (config_buf && config_cap > 0) {
        strncpy(config_buf, cfg, (size_t)config_cap - 1);
        config_buf[config_cap - 1] = '\0';
    }
    if (core_buf && core_cap > 0) {
        strncpy(core_buf, core, (size_t)core_cap - 1);
        core_buf[core_cap - 1] = '\0';
    }
    if (out_parallel) *out_parallel = par;
    if (out_blas_threads) *out_blas_threads = bt;
    if (out_omp_max_threads) *out_omp_max_threads = omp_get_max_threads();
    return 0;
}

/* ============================================================================
 * Mutant compilation switches (used ONLY for negative-control Gate G0 tests)
 *   0 = clean verified build
 *   1 = MUTANT_ROUNDING_ONLY         (swaps FE_UPWARD <-> FE_DOWNWARD)
 *   2 = MUTANT_ENVELOPE_SIGN         (negates radius/envelope bounds)
 *   3 = MUTANT_FMA_INJECT            (explicit FMA probe for disassembly detection)
 *   4 = MUTANT_HALF_GAMMA            (halves k -> k/2 in Jeannerod-Rump bounds)
 *   5 = MUTANT_OMP_WORKER_SKIP_ROUND (skips FE_UPWARD on OpenMP worker threads > 0)
 *   6 = MUTANT_ABS_DGEMM_FTZ         (flushes subnormal inputs ONLY in |A|*|B| DGEMM radius product)
 *   7 = MUTANT_ABS_DSYRK_FTZ         (flushes subnormal inputs ONLY in |A|*|A|^T DSYRK radius product)
 * ============================================================================ */
#if defined(MUTANT_ROUNDING_ONLY)
#define PIPE_FE_UP FE_DOWNWARD
#define PIPE_FE_DN FE_UPWARD
#else
#define PIPE_FE_UP FE_UPWARD
#define PIPE_FE_DN FE_DOWNWARD
#endif

int pipe_rump_is_mutant_build(void) {
#if defined(MUTANT_ROUNDING_ONLY)
    return 1;
#elif defined(MUTANT_ENVELOPE_SIGN)
    return 2;
#elif defined(MUTANT_FMA_INJECT)
    return 3;
#elif defined(MUTANT_HALF_GAMMA)
    return 4;
#elif defined(MUTANT_OMP_WORKER_SKIP_ROUND)
    return 5;
#elif defined(MUTANT_ABS_DGEMM_FTZ)
    return 6;
#elif defined(MUTANT_ABS_DSYRK_FTZ)
    return 7;
#else
    return 0;
#endif
}

#if defined(MUTANT_FMA_INJECT)
double pipe_rump_mutant_fma_probe(double a, double b, double c) {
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
#if defined(MUTANT_OMP_WORKER_SKIP_ROUND)
    if (omp_in_parallel() && omp_get_thread_num() > 0) {
        __asm__ volatile("" ::: "memory");
        return;
    }
#endif
    if (fesetround(PIPE_FE_UP) != 0) abort();
    __asm__ volatile("" ::: "memory");
}

static inline void set_rn(void) {
    if (fesetround(FE_TONEAREST) != 0) abort();
    __asm__ volatile("" ::: "memory");
}

/* Directed-rounding primitives assuming active thread rounding == PIPE_FE_UP!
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
static inline double ru_sqrt(double a) {
    return fp_b(sqrt(fp_b(a)));
}

/* Midpoint-radius scalar ops (assuming active PIPE_FE_UP rounding mode!) */
static inline void mr_add(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    double hi = ru_add(am, bm);
    double lo = rd_add(am, bm);
    double half_w = ru_mul(0.5, ru_sub(hi, lo));
    double mid = ru_add(lo, half_w);
    double e1 = ru_sub(hi, mid);
    double e2 = ru_sub(mid, lo);
    double er = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
    er = -fabs(er);
    *cm = mid;
    *cr = ru_add(-fabs(ru_add(ar, br)), er);
#else
    *cm = mid;
    *cr = ru_add(ru_add(ar, br), er);
#endif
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
    double er = (e1 > e2) ? e1 : e2;
    double abs_a = fabs(am);
    double abs_b = fabs(bm);
    double prop = ru_add(ru_mul(abs_a, br), ru_mul(ar, ru_add(abs_b, br)));
#if defined(MUTANT_ENVELOPE_SIGN)
    er = -fabs(er);
    prop = -fabs(prop);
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

typedef struct {
    double lo;
    double hi;
} iv_t;

static inline iv_t iv_mul(iv_t a, iv_t b) {
    double u1 = ru_mul(a.lo, b.lo);
    double u2 = ru_mul(a.lo, b.hi);
    double u3 = ru_mul(a.hi, b.lo);
    double u4 = ru_mul(a.hi, b.hi);
    double hi = u1;
    if (u2 > hi) hi = u2;
    if (u3 > hi) hi = u3;
    if (u4 > hi) hi = u4;

    double d1 = rd_mul(a.lo, b.lo);
    double d2 = rd_mul(a.lo, b.hi);
    double d3 = rd_mul(a.hi, b.lo);
    double d4 = rd_mul(a.hi, b.hi);
    double lo = d1;
    if (d2 < lo) lo = d2;
    if (d3 < lo) lo = d3;
    if (d4 < lo) lo = d4;

    iv_t r = {lo, hi};
    return r;
}

static inline void iv_to_mr_ru(iv_t iv, double *cm, double *cr) {
    double half_w = ru_mul(0.5, ru_sub(iv.hi, iv.lo));
    double mid = ru_add(iv.lo, half_w);
    double e1 = ru_sub(iv.hi, mid);
    double e2 = ru_sub(mid, iv.lo);
    double rad = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
    rad = -fabs(rad);
#endif
    *cm = mid;
    *cr = rad;
}

/* ============================================================================
 * 1. Per-Thread & Entry IEEE-754 Hardware Environment Verification
 * ============================================================================ */
static int check_thread_ieee754_env(void) {
    if (fegetround() != FE_TONEAREST) return -1;

#if defined(__x86_64__) || defined(_M_X64)
    unsigned int mxcsr = _mm_getcsr();
    /* Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040): both MUST be 0! */
    if ((mxcsr & 0x8040u) != 0u) return -2;
#elif defined(__aarch64__)
    uint64_t fpcr = 0ULL;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    /* Bit 24 = FZ (flush-to-zero): MUST be 0! */
    if ((fpcr & (1ULL << 24)) != 0ULL) return -2;
#endif

    /* Live volatile subnormal multiplication + DAZ check (catches FTZ=1 or DAZ=1). */
    volatile double sub_a = 1e-308;
    volatile double sub_b = 1e-10;
    double sub_p = fp_b(sub_a * sub_b);
    if (!(sub_p > 0.0 && sub_p < DBL_MIN)) {
        return -3;
    }

    volatile double s = DBL_MIN;
    volatile double half = 0.5;
    volatile double one = 1.0;
    double sub = fp_b(s * half);
    if (!(sub > 0.0 && sub < DBL_MIN && fp_b(sub * one) == sub && fp_b(sub + sub) == DBL_MIN)) {
        return -3;
    }
    /* Deepest binary64 subnormal input x large normal (2^-1074 * 2^1023 == 2^-51):
     * catches DAZ=1 on subnormal inputs that would otherwise silently zero out 2^-51. */
    volatile double tiny_sub = ldexp(1.0, -1074);
    volatile double big_nrm = ldexp(1.0, 1023);
    if (fp_b(tiny_sub * big_nrm) != ldexp(1.0, -51)) {
        return -3;
    }
    return 0;
}

int pipe_rump_check_ieee754_env(void) {
    int rc = check_thread_ieee754_env();
    if (rc != 0) return rc;

    /* Live FE_UPWARD / FE_DOWNWARD verification (skipped only for MUTANT_ROUNDING_ONLY). */
    if (pipe_rump_is_mutant_build() != 1) {
        set_ru();
        double up = ru_add(1.0, 1e-300);
        double dn = rd_sub(1.0, 1e-300);
        set_rn();
        if (!(up > 1.0 && dn < 1.0)) return -4;
    }
    return 0;
}

/* Proof-bearing BLAS wrappers: enforce strictly single-threaded BLAS
 * (openblas_get_num_threads() == 1 asserted) inside our own OpenMP output-tile
 * loops, verifying FTZ=0, DAZ=0, FE_TONEAREST, and 2^-1074 * 2^1023 == 2^-51
 * on EVERY worker thread immediately before and after every BLAS tile call. */
static int checked_dgemm_omp(
    CBLAS_TRANSPOSE tA, CBLAS_TRANSPOSE tB,
    int m, int n, int k,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
) {
    int brc = enforce_single_thread_blas();
    if (brc != 0) return brc;
    if (check_thread_ieee754_env() != 0) return -2;
    if (m <= 0 || n <= 0 || k <= 0) return 0;

    int max_th = omp_get_max_threads();
    size_t work_macs = (size_t)m * (size_t)n * (size_t)k;
    if (max_th <= 1 || work_macs < 262144ULL || (m <= 96 && n <= 96)) {
        set_rn();
        cblas_dgemm(CblasRowMajor, tA, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        if (check_thread_ieee754_env() != 0) return -2;
        return 0;
    }

    int TB = 256;
    if (((m + 255) / 256) * ((n + 255) / 256) < max_th) TB = 128;
    if (((m + 127) / 128) * ((n + 127) / 128) < max_th && (m >= 128 || n >= 128)) TB = 64;
    int mt = (m + TB - 1) / TB;
    int nt = (n + TB - 1) / TB;
    int total_tiles = mt * nt;
    int bad_rc = 0;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int tid = 0; tid < total_tiles; tid++) {
        int cur_bad = 0;
        #pragma omp atomic read
        cur_bad = bad_rc;
        if (cur_bad != 0) continue;

        if (check_thread_ieee754_env() != 0) {
            #pragma omp atomic write
            bad_rc = -2;
            continue;
        }
        int it = tid / nt;
        int jt = tid % nt;
        int i0 = it * TB;
        int j0 = jt * TB;
        int r = (i0 + TB <= m) ? TB : (m - i0);
        int c = (j0 + TB <= n) ? TB : (n - j0);
        const double *A_blk = (tA == CblasNoTrans) ? (A + (size_t)i0 * (size_t)lda) : (A + (size_t)i0);
        const double *B_blk = (tB == CblasNoTrans) ? (B + (size_t)j0) : (B + (size_t)j0 * (size_t)ldb);
        double *C_blk = C + (size_t)i0 * (size_t)ldc + (size_t)j0;
        set_rn();
        cblas_dgemm(CblasRowMajor, tA, tB, r, c, k, alpha, A_blk, lda, B_blk, ldb, beta, C_blk, ldc);
        if (check_thread_ieee754_env() != 0) {
            #pragma omp atomic write
            bad_rc = -2;
        }
    }
    return bad_rc;
}

static int checked_dsyrk_lower_omp(
    CBLAS_TRANSPOSE tA,
    int m, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc
) {
    int brc = enforce_single_thread_blas();
    if (brc != 0) return brc;
    if (check_thread_ieee754_env() != 0) return -2;
    if (m <= 0 || k <= 0) return 0;

    int max_th = omp_get_max_threads();
    size_t work_macs = (size_t)m * (size_t)m * (size_t)k;
    if (max_th <= 1 || work_macs < 262144ULL || m <= 96) {
        set_rn();
        cblas_dsyrk(CblasRowMajor, CblasLower, tA, m, k, alpha, A, lda, beta, C, ldc);
        if (check_thread_ieee754_env() != 0) return -2;
        return 0;
    }

    int TB = 256;
    if ((((m + 255) / 256) * (((m + 255) / 256) + 1)) / 2 < max_th) TB = 128;
    if ((((m + 127) / 128) * (((m + 127) / 128) + 1)) / 2 < max_th && m >= 128) TB = 64;
    int mt = (m + TB - 1) / TB;
    int total_tiles = (mt * (mt + 1)) / 2;
    CBLAS_TRANSPOSE tB = (tA == CblasNoTrans) ? CblasTrans : CblasNoTrans;
    int bad_rc = 0;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int tid = 0; tid < total_tiles; tid++) {
        int cur_bad = 0;
        #pragma omp atomic read
        cur_bad = bad_rc;
        if (cur_bad != 0) continue;

        if (check_thread_ieee754_env() != 0) {
            #pragma omp atomic write
            bad_rc = -2;
            continue;
        }
        int it = (int)((sqrt(8.0 * (double)tid + 1.0) - 1.0) * 0.5);
        while (((it + 1) * (it + 2)) / 2 <= tid) it++;
        while ((it * (it + 1)) / 2 > tid) it--;
        int jt = tid - (it * (it + 1)) / 2;
        int i0 = it * TB;
        int j0 = jt * TB;
        int r = (i0 + TB <= m) ? TB : (m - i0);
        int c = (j0 + TB <= m) ? TB : (m - j0);
        const double *A_i = (tA == CblasNoTrans) ? (A + (size_t)i0 * (size_t)lda) : (A + (size_t)i0);
        double *C_ij = C + (size_t)i0 * (size_t)ldc + (size_t)j0;
        set_rn();
        if (it == jt) {
            cblas_dsyrk(CblasRowMajor, CblasLower, tA, r, k, alpha, A_i, lda, beta, C_ij, ldc);
        } else {
            const double *A_j = (tA == CblasNoTrans) ? (A + (size_t)j0 * (size_t)lda) : (A + (size_t)j0);
            cblas_dgemm(CblasRowMajor, tA, tB, r, c, k, alpha, A_i, lda, A_j, lda, beta, C_ij, ldc);
        }
        if (check_thread_ieee754_env() != 0) {
            #pragma omp atomic write
            bad_rc = -2;
        }
    }
    return bad_rc;
}

static inline int valid_rad(double r) {
#if defined(MUTANT_ENVELOPE_SIGN)
    return isfinite(r);
#else
    return isfinite(r) && (r >= 0.0);
#endif
}

/* ============================================================================
 * 2. Strict FE_UPWARD Norm Bounds & Midpoint-Radius Elementwise Helpers
 * ============================================================================ */
double pipe_rump_frob_norm_ub(const double *M, size_t n) {
    if (pipe_rump_check_ieee754_env() != 0) return NAN;
    if (n == 0) return 0.0;
    if (!M) return NAN;

    double total = 0.0;
    int bad = 0;
    #pragma omp parallel if (n >= 4096ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (loc_bad) continue;
            double v = M[i];
            if (!isfinite(v)) {
                loc_bad = 1;
                continue;
            }
            loc = ru_add(loc, ru_mul(v, v));
            if (!isfinite(loc)) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                set_ru();
                total = ru_add(total, loc);
                set_rn();
            }
        }
    }
    if (bad || !isfinite(total)) return NAN;
    set_ru();
    double res = ru_sqrt(total);
    set_rn();
    return isfinite(res) ? res : NAN;
}

double pipe_rump_frob_norm_mr_ub(const double *M_mid, const double *M_rad, size_t n) {
    if (pipe_rump_check_ieee754_env() != 0) return NAN;
    if (n == 0) return 0.0;
    if (!M_mid) return NAN;

    double total = 0.0;
    int bad = 0;
    #pragma omp parallel if (n >= 4096ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (loc_bad) continue;
            double m = M_mid[i];
            double r = M_rad ? M_rad[i] : 0.0;
            if (!isfinite(m) || !valid_rad(r)) {
                loc_bad = 1;
                continue;
            }
            double mag = ru_add(fabs(m), r);
            loc = ru_add(loc, ru_mul(mag, mag));
            if (!isfinite(loc)) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                set_ru();
                total = ru_add(total, loc);
                set_rn();
            }
        }
    }
    if (bad || !isfinite(total)) return NAN;
    set_ru();
    double res = ru_sqrt(total);
    set_rn();
    return isfinite(res) ? res : NAN;
}

double pipe_rump_frob_norm_scrad_ub(const double *M_mid, const double *col_rad,
                                    int rows, int cols, int ld) {
    if (pipe_rump_check_ieee754_env() != 0) return NAN;
    if (rows < 0 || cols < 0 || ld < cols) return NAN;
    if (rows == 0 || cols == 0) return 0.0;
    if (!M_mid) return NAN;

    if (col_rad) {
        for (int j = 0; j < cols; j++) {
            if (!valid_rad(col_rad[j])) return NAN;
        }
    }

    double total = 0.0;
    int bad = 0;
    #pragma omp parallel if ((size_t)rows * (size_t)cols >= 4096ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; i++) {
            if (loc_bad) continue;
            const double *row = M_mid + (size_t)i * (size_t)ld;
            for (int j = 0; j < cols; j++) {
                double m = row[j];
                if (!isfinite(m)) {
                    loc_bad = 1;
                    break;
                }
                double r = col_rad ? col_rad[j] : 0.0;
                double mag = ru_add(fabs(m), r);
                loc = ru_add(loc, ru_mul(mag, mag));
            }
            if (!isfinite(loc)) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                set_ru();
                total = ru_add(total, loc);
                set_rn();
            }
        }
    }
    if (bad || !isfinite(total)) return NAN;
    set_ru();
    double res = ru_sqrt(total);
    set_rn();
    return isfinite(res) ? res : NAN;
}

double pipe_rump_row_l1_ub(const double *M, int rows, int cols, int ld) {
    if (pipe_rump_check_ieee754_env() != 0) return NAN;
    if (rows < 0 || cols < 0 || ld < cols) return NAN;
    if (rows == 0 || cols == 0) return 0.0;
    if (!M) return NAN;

    double global_max = 0.0;
    int bad = 0;
    #pragma omp parallel if ((size_t)rows * (size_t)cols >= 4096ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc_max = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; i++) {
            if (loc_bad) continue;
            const double *row = M + (size_t)i * (size_t)ld;
            double s = 0.0;
            for (int j = 0; j < cols; j++) {
                double v = row[j];
                if (!isfinite(v)) {
                    loc_bad = 1;
                    break;
                }
                s = ru_add(s, fabs(v));
            }
            if (!isfinite(s)) {
                loc_bad = 1;
            } else if (s > loc_max) {
                loc_max = s;
            }
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                if (loc_max > global_max) global_max = loc_max;
            }
        }
    }
    if (bad || !isfinite(global_max)) return NAN;
    return global_max;
}

int pipe_rump_sqrt_ub_array(size_t n, const double *src, double *dst) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n == 0) return 0;
    if (!src || !dst) return -1;

    int bad = 0;
    #pragma omp parallel if (n >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (loc_bad) continue;
            double x = src[i];
            if (!isfinite(x) || !(x >= 0.0)) {
                loc_bad = 1;
                continue;
            }
            double y = (x > 0.0) ? ru_sqrt(x) : 0.0;
            if (!isfinite(y)) {
                loc_bad = 1;
                continue;
            }
            dst[i] = y;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        }
    }
    return bad ? -30 : 0;
}

int pipe_rump_mr_mat_add(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n == 0) return 0;
    if (!Am || !Bm || !Cm || !Cr) return -1;

    int bad = 0;
    #pragma omp parallel if (n >= 32768ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (loc_bad) continue;
            double am = Am[i], ar = Ar ? Ar[i] : 0.0;
            double bm = Bm[i], br = Br ? Br[i] : 0.0;
            if (!isfinite(am) || !valid_rad(ar) || !isfinite(bm) || !valid_rad(br)) {
                loc_bad = 1;
                continue;
            }
            mr_add(am, ar, bm, br, &Cm[i], &Cr[i]);
            if (!isfinite(Cm[i]) || !isfinite(Cr[i])) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        }
    }
    return bad ? -30 : 0;
}

int pipe_rump_mr_mat_sub(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n == 0) return 0;
    if (!Am || !Bm || !Cm || !Cr) return -1;

    int bad = 0;
    #pragma omp parallel if (n >= 32768ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (loc_bad) continue;
            double am = Am[i], ar = Ar ? Ar[i] : 0.0;
            double bm = Bm[i], br = Br ? Br[i] : 0.0;
            if (!isfinite(am) || !valid_rad(ar) || !isfinite(bm) || !valid_rad(br)) {
                loc_bad = 1;
                continue;
            }
            mr_sub(am, ar, bm, br, &Cm[i], &Cr[i]);
            if (!isfinite(Cm[i]) || !isfinite(Cr[i])) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        }
    }
    return bad ? -30 : 0;
}

int pipe_rump_mr_mat_scale_iv(
    size_t n,
    const double *Am, const double *Ar,
    double s_lo, double s_hi,
    double *Cm, double *Cr
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n == 0) return 0;
    if (!Am || !Cm || !Cr || !isfinite(s_lo) || !isfinite(s_hi) || !(s_lo <= s_hi)) return -1;

    iv_t s = {s_lo, s_hi};
    int bad = 0;
    #pragma omp parallel if (n >= 32768ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (loc_bad) continue;
            double am = Am[i], ar = Ar ? Ar[i] : 0.0;
            if (!isfinite(am) || !valid_rad(ar)) {
                loc_bad = 1;
                continue;
            }
            iv_t a = {rd_sub(am, ar), ru_add(am, ar)};
            iv_t p = iv_mul(a, s);
            iv_to_mr_ru(p, &Cm[i], &Cr[i]);
            if (!isfinite(Cm[i]) || !isfinite(Cr[i])) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        }
    }
    return bad ? -30 : 0;
}

/* ============================================================================
 * 3. Order-Independent Jeannerod-Rump BLAS Error Bounds
 *
 * For any inner dimension k with k * u < 0.25 (u = 2^-53):
 *   gamma_k  = k*u / (1 - k*u)
 *   |fl(A B) - A B| <= gamma_k |A||B| + (k + 2)*DBL_MIN
 * And because P_hat = fl(|A||B|) >= (1 - gamma_k)|A||B| - (k + 2)*DBL_MIN:
 *   |A||B|          <= (P_hat + (k + 2)*DBL_MIN) / (1 - gamma_k)
 *   |fl(A B) - A B| <= (gamma_k / (1 - gamma_k)) * P_hat
 *                      + ((k + 2)*DBL_MIN) / (1 - gamma_k)
 * Under MUTANT_HALF_GAMMA, k_eff = k / 2 (testing undersized gamma_{k/2}).
 * ============================================================================ */
typedef struct {
    double inv_1mgk_hi;
    double cmul_hi;
    double uf_hi;
} rump_k_consts_t;

static int compute_rump_k_consts(int k, rump_k_consts_t *out) {
    if (k < 1) return -10;
    const double u = 0x1.0p-53;
#if defined(MUTANT_HALF_GAMMA)
    int k_eff = k / 2;
#else
    int k_eff = k;
#endif
    set_ru();
    double ku_hi = ru_mul((double)k_eff, u);
    if (!(ku_hi < 0.25)) {
        set_rn();
        return -11;
    }
    double one_m_ku_lo = rd_sub(1.0, ku_hi);
    double gk_hi = ru_div(ku_hi, one_m_ku_lo);
    double one_m_gk_lo = rd_sub(1.0, gk_hi);
    if (!(one_m_gk_lo > 0.5)) {
        set_rn();
        return -12;
    }
    out->inv_1mgk_hi = ru_div(1.0, one_m_gk_lo);
    out->cmul_hi = ru_div(gk_hi, one_m_gk_lo);
    out->uf_hi = ru_div(ru_mul((double)k_eff + 2.0, DBL_MIN), one_m_gk_lo);
#if defined(MUTANT_ENVELOPE_SIGN)
    out->inv_1mgk_hi = -fabs(out->inv_1mgk_hi);
    out->cmul_hi = -fabs(out->cmul_hi);
    out->uf_hi = -fabs(out->uf_hi);
#endif
    set_rn();
    return 0;
}

static int extract_slab_abs_and_opt_rad(
    int is_A, int trans, const double *M, const double *M_rad, int ldm,
    int idx0, int len, int k, double *abs_buf, double *rad_buf
) {
    int bad = 0;
    if (is_A && !trans) {
        /* A is (m_tot x k), extract rows idx0..idx0+len-1 as (len x k) row-major. */
        #pragma omp parallel if ((size_t)len * (size_t)k >= 32768ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                bad = 1;
            }
            int loc_bad = !th_ok;
            #pragma omp for schedule(static)
            for (int i = 0; i < len; i++) {
                if (loc_bad) continue;
                const double *sm = M + (size_t)(idx0 + i) * (size_t)ldm;
                const double *sr = M_rad ? (M_rad + (size_t)(idx0 + i) * (size_t)ldm) : NULL;
                double *da = abs_buf + (size_t)i * (size_t)k;
                double *dr = rad_buf ? (rad_buf + (size_t)i * (size_t)k) : NULL;
                for (int l = 0; l < k; l++) {
                    double v = sm[l];
                    if (!isfinite(v)) { loc_bad = 1; break; }
                    da[l] = fabs(v);
                    if (dr) {
                        double rv = sr ? sr[l] : 0.0;
                        if (!valid_rad(rv)) { loc_bad = 1; break; }
                        dr[l] = rv;
                    }
                }
            }
            if (loc_bad) {
                #pragma omp atomic write
                bad = 1;
            }
        }
    } else if (is_A && trans) {
        /* A is (k x m_tot); extract cols idx0..idx0+len-1 transposed as (len x k) row-major. */
        #pragma omp parallel if ((size_t)len * (size_t)k >= 32768ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                bad = 1;
            }
            int loc_bad = !th_ok;
            #pragma omp for schedule(static)
            for (int i = 0; i < len; i++) {
                if (loc_bad) continue;
                int col_orig = idx0 + i;
                double *da = abs_buf + (size_t)i * (size_t)k;
                double *dr = rad_buf ? (rad_buf + (size_t)i * (size_t)k) : NULL;
                for (int l = 0; l < k; l++) {
                    size_t off = (size_t)l * (size_t)ldm + (size_t)col_orig;
                    double v = M[off];
                    if (!isfinite(v)) { loc_bad = 1; break; }
                    da[l] = fabs(v);
                    if (dr) {
                        double rv = M_rad ? M_rad[off] : 0.0;
                        if (!valid_rad(rv)) { loc_bad = 1; break; }
                        dr[l] = rv;
                    }
                }
            }
            if (loc_bad) {
                #pragma omp atomic write
                bad = 1;
            }
        }
    } else if (!is_A && trans) {
        /* B is (n_tot x k); extract rows idx0..idx0+len-1 transposed as (k x len) row-major. */
        #pragma omp parallel if ((size_t)k * (size_t)len >= 32768ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                bad = 1;
            }
            int loc_bad = !th_ok;
            #pragma omp for schedule(static)
            for (int l = 0; l < k; l++) {
                if (loc_bad) continue;
                double *da = abs_buf + (size_t)l * (size_t)len;
                double *dr = rad_buf ? (rad_buf + (size_t)l * (size_t)len) : NULL;
                for (int j = 0; j < len; j++) {
                    size_t off = (size_t)(idx0 + j) * (size_t)ldm + (size_t)l;
                    double v = M[off];
                    if (!isfinite(v)) { loc_bad = 1; break; }
                    da[j] = fabs(v);
                    if (dr) {
                        double rv = M_rad ? M_rad[off] : 0.0;
                        if (!valid_rad(rv)) { loc_bad = 1; break; }
                        dr[j] = rv;
                    }
                }
            }
            if (loc_bad) {
                #pragma omp atomic write
                bad = 1;
            }
        }
    } else {
        /* !is_A && !trans: B is (k x n_tot); extract cols idx0..idx0+len-1 as (k x len) row-major. */
        #pragma omp parallel if ((size_t)k * (size_t)len >= 32768ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                bad = 1;
            }
            int loc_bad = !th_ok;
            #pragma omp for schedule(static)
            for (int l = 0; l < k; l++) {
                if (loc_bad) continue;
                const double *sm = M + (size_t)l * (size_t)ldm + (size_t)idx0;
                const double *sr = M_rad ? (M_rad + (size_t)l * (size_t)ldm + (size_t)idx0) : NULL;
                double *da = abs_buf + (size_t)l * (size_t)len;
                double *dr = rad_buf ? (rad_buf + (size_t)l * (size_t)len) : NULL;
                for (int j = 0; j < len; j++) {
                    double v = sm[j];
                    if (!isfinite(v)) { loc_bad = 1; break; }
                    da[j] = fabs(v);
                    if (dr) {
                        double rv = sr ? sr[j] : 0.0;
                        if (!valid_rad(rv)) { loc_bad = 1; break; }
                        dr[j] = rv;
                    }
                }
            }
            if (loc_bad) {
                #pragma omp atomic write
                bad = 1;
            }
        }
    }
    return bad ? -30 : 0;
}

int pipe_rump_dgemm_mr(
    int transA, int transB,
    int m, int n, int k,
    const double *A_mid, const double *A_rad, int lda,
    const double *B_mid, const double *B_rad, int ldb,
    double *C_mid, double *C_rad, int ldc
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (m <= 0 || n <= 0 || k <= 0 || !A_mid || !B_mid || !C_mid || !C_rad) return -1;
    if (lda < (transA ? m : k) || ldb < (transB ? k : n) || ldc < n) return -1;

    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    rc = enforce_single_thread_blas();
    if (rc != 0) return rc;

    const int MB = (m > 2048) ? 2048 : m;
    const int NB = (n > 2048) ? 2048 : n;
    double *absA = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *absB = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *P_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *radA = A_rad ? (double *)malloc((size_t)MB * (size_t)k * sizeof(double)) : NULL;
    double *radB = B_rad ? (double *)malloc((size_t)k * (size_t)NB * sizeof(double)) : NULL;
    if (!absA || !absB || !P_slab || (A_rad && !radA) || (B_rad && !radB)) {
        free(absA); free(absB); free(P_slab); free(radA); free(radB);
        return -20;
    }

    CBLAS_TRANSPOSE tA = transA ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tB = transB ? CblasTrans : CblasNoTrans;
    int err_rc = checked_dgemm_omp(tA, tB, m, n, k, 1.0, A_mid, lda, B_mid, ldb, 0.0, C_mid, ldc);
    for (int i0 = 0; i0 < m && err_rc == 0; i0 += MB) {
        int r = (i0 + MB <= m) ? MB : (m - i0);
        err_rc = extract_slab_abs_and_opt_rad(1, transA, A_mid, A_rad, lda, i0, r, k, absA, radA);
        if (err_rc != 0) break;

        for (int j0 = 0; j0 < n && err_rc == 0; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            err_rc = extract_slab_abs_and_opt_rad(0, transB, B_mid, B_rad, ldb, j0, c, k, absB, radB);
            if (err_rc != 0) break;

            /* P0 = |op(A)| * |op(B)| */
#if defined(MUTANT_ABS_DGEMM_FTZ)
            for (size_t idx = 0; idx < (size_t)r * (size_t)k; idx++) {
                if (absA[idx] < DBL_MIN) absA[idx] = 0.0;
            }
            for (size_t idx = 0; idx < (size_t)k * (size_t)c; idx++) {
                if (absB[idx] < DBL_MIN) absB[idx] = 0.0;
            }
#endif
            err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                       1.0, absA, k, absB, c, 0.0, P_slab, c);
            if (err_rc != 0) break;

            int slab_bad = 0;
            #pragma omp parallel if ((size_t)r * (size_t)c >= 32768ULL)
            {
                int th_ok = (check_thread_ieee754_env() == 0);
                if (!th_ok) {
                    #pragma omp atomic write
                    slab_bad = 1;
                }
                if (th_ok) set_ru();
                int loc_bad = !th_ok;
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    if (loc_bad) continue;
                    const double *cmr = C_mid + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0;
                    double *crr = C_rad + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0;
                    const double *pr = P_slab + (size_t)i * (size_t)c;
                    for (int j = 0; j < c; j++) {
                        if (!isfinite(cmr[j]) || !isfinite(pr[j])) {
                            loc_bad = 1;
                            break;
                        }
                        double v = ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi);
                        if (!isfinite(v)) { loc_bad = 1; break; }
                        crr[j] = v;
                    }
                }
                if (th_ok) set_rn();
                if (loc_bad) {
                    #pragma omp atomic write
                    slab_bad = 1;
                }
            }
            if (slab_bad) { err_rc = -30; break; }

            if (B_rad != NULL) {
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                           1.0, absA, k, radB, c, 0.0, P_slab, c);
                if (err_rc != 0) break;
                #pragma omp parallel if ((size_t)r * (size_t)c >= 32768ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        slab_bad = 1;
                    }
                    if (th_ok) set_ru();
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        double *crr = C_rad + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0;
                        const double *pr = P_slab + (size_t)i * (size_t)c;
                        for (int j = 0; j < c; j++) {
                            if (!isfinite(pr[j])) { loc_bad = 1; break; }
#if defined(MUTANT_ENVELOPE_SIGN)
                            double term = -fabs(ru_add(ru_mul(fabs(kc.inv_1mgk_hi), fabs(pr[j])), fabs(kc.uf_hi)));
#else
                            double term = ru_add(ru_mul(kc.inv_1mgk_hi, pr[j]), kc.uf_hi);
#endif
                            double nxt = ru_add(crr[j], term);
                            if (!isfinite(nxt)) { loc_bad = 1; break; }
                            crr[j] = nxt;
                        }
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        slab_bad = 1;
                    }
                }
                if (slab_bad) { err_rc = -30; break; }
            }

            if (A_rad != NULL) {
                if (B_rad != NULL) {
                    size_t kb = (size_t)k * (size_t)c;
                    #pragma omp parallel if (kb >= 32768ULL)
                    {
                        int th_ok = (check_thread_ieee754_env() == 0);
                        if (!th_ok) {
                            #pragma omp atomic write
                            slab_bad = 1;
                        }
                        if (th_ok) set_ru();
                        int loc_bad = !th_ok;
                        #pragma omp for schedule(static)
                        for (size_t idx = 0; idx < kb; idx++) {
                            if (loc_bad) continue;
#if defined(MUTANT_ENVELOPE_SIGN)
                            double s = ru_add(absB[idx], fabs(radB[idx]));
#else
                            double s = ru_add(absB[idx], radB[idx]);
#endif
                            if (!isfinite(s)) loc_bad = 1;
                            absB[idx] = s;
                        }
                        if (th_ok) set_rn();
                        if (loc_bad) {
                            #pragma omp atomic write
                            slab_bad = 1;
                        }
                    }
                    if (slab_bad) { err_rc = -30; break; }
                }
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                           1.0, radA, k, absB, c, 0.0, P_slab, c);
                if (err_rc != 0) break;
                #pragma omp parallel if ((size_t)r * (size_t)c >= 32768ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        slab_bad = 1;
                    }
                    if (th_ok) set_ru();
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        double *crr = C_rad + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0;
                        const double *pr = P_slab + (size_t)i * (size_t)c;
                        for (int j = 0; j < c; j++) {
                            if (!isfinite(pr[j])) { loc_bad = 1; break; }
#if defined(MUTANT_ENVELOPE_SIGN)
                            double term = -fabs(ru_add(ru_mul(fabs(kc.inv_1mgk_hi), fabs(pr[j])), fabs(kc.uf_hi)));
#else
                            double term = ru_add(ru_mul(kc.inv_1mgk_hi, pr[j]), kc.uf_hi);
#endif
                            double nxt = ru_add(crr[j], term);
                            if (!isfinite(nxt)) { loc_bad = 1; break; }
                            crr[j] = nxt;
                        }
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        slab_bad = 1;
                    }
                }
                if (slab_bad) { err_rc = -30; break; }
            }
        }
    }

    free(absA); free(absB); free(P_slab); free(radA); free(radB);
    return err_rc;
}

int pipe_rump_dgemm_exactA_scradB(
    int transA, int transB,
    int m, int n, int k,
    const double *A_exact, int lda,
    const double *B_mid, const double *B_rad, double scale_B_rad, int ldb,
    double *C_mid, double *C_rad, int ldc
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (m <= 0 || n <= 0 || k <= 0 || !A_exact || !B_mid || !C_mid || !C_rad) return -1;
    if (lda < (transA ? m : k) || ldb < (transB ? k : n) || ldc < n) return -1;
    if (!valid_rad(scale_B_rad)) return -1;

    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    rc = enforce_single_thread_blas();
    if (rc != 0) return rc;

    const int MB = (m > 2048) ? 2048 : m;
    const int NB = (n > 2048) ? 2048 : n;
    double *absA = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *absB = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *P_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *radB = B_rad ? (double *)malloc((size_t)k * (size_t)NB * sizeof(double)) : NULL;
    double *P_rad = B_rad ? (double *)malloc((size_t)MB * (size_t)NB * sizeof(double)) : NULL;
    double *row_prop = (!B_rad) ? (double *)malloc((size_t)MB * sizeof(double)) : NULL;
    if (!absA || !absB || !P_slab || (B_rad && (!radB || !P_rad)) || (!B_rad && !row_prop)) {
        free(absA); free(absB); free(P_slab); free(radB); free(P_rad); free(row_prop);
        return -20;
    }

    CBLAS_TRANSPOSE tA = transA ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tB = transB ? CblasTrans : CblasNoTrans;
    int err_rc = checked_dgemm_omp(tA, tB, m, n, k, 1.0, A_exact, lda, B_mid, ldb, 0.0, C_mid, ldc);
    for (int i0 = 0; i0 < m && err_rc == 0; i0 += MB) {
        int r = (i0 + MB <= m) ? MB : (m - i0);
        err_rc = extract_slab_abs_and_opt_rad(1, transA, A_exact, NULL, lda, i0, r, k, absA, NULL);
        if (err_rc != 0) break;

        if (!B_rad) {
            if (scale_B_rad == 0.0) {
                memset(row_prop, 0, (size_t)r * sizeof(double));
            } else {
                int rp_bad = 0;
                #pragma omp parallel if ((size_t)r * (size_t)k >= 16384ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        rp_bad = 1;
                    }
                    if (th_ok) set_ru();
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        const double *arow = absA + (size_t)i * (size_t)k;
                        double s = 0.0;
                        for (int l = 0; l < k; l++) s = ru_add(s, arow[l]);
                        double rp = ru_mul(s, scale_B_rad);
#if defined(MUTANT_ENVELOPE_SIGN)
                        rp = -fabs(rp);
#endif
                        if (!isfinite(rp)) loc_bad = 1;
                        row_prop[i] = rp;
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        rp_bad = 1;
                    }
                }
                if (rp_bad) { err_rc = -30; break; }
            }
        }

        for (int j0 = 0; j0 < n && err_rc == 0; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            err_rc = extract_slab_abs_and_opt_rad(0, transB, B_mid, B_rad, ldb, j0, c, k, absB, radB);
            if (err_rc != 0) break;

            err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                       1.0, absA, k, absB, c, 0.0, P_slab, c);
            if (err_rc != 0) break;
            if (B_rad && scale_B_rad != 0.0) {
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                           1.0, absA, k, radB, c, 0.0, P_rad, c);
                if (err_rc != 0) break;
            }

            int slab_bad = 0;
            #pragma omp parallel if ((size_t)r * (size_t)c >= 32768ULL)
            {
                int th_ok = (check_thread_ieee754_env() == 0);
                if (!th_ok) {
                    #pragma omp atomic write
                    slab_bad = 1;
                }
                if (th_ok) set_ru();
                int loc_bad = !th_ok;
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    if (loc_bad) continue;
                    const double *cmr = C_mid + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0;
                    double *crr = C_rad + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0;
                    const double *pr = P_slab + (size_t)i * (size_t)c;
                    const double *prad = (B_rad && scale_B_rad != 0.0) ? (P_rad + (size_t)i * (size_t)c) : NULL;
                    double rp = (!B_rad) ? row_prop[i] : 0.0;
                    for (int j = 0; j < c; j++) {
                        if (!isfinite(cmr[j]) || !isfinite(pr[j])) { loc_bad = 1; break; }
                        double rad = ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi);
                        if (prad) {
                            if (!isfinite(prad[j])) { loc_bad = 1; break; }
                            double bterm = ru_add(ru_mul(kc.inv_1mgk_hi, prad[j]), kc.uf_hi);
                            rad = ru_add(rad, ru_mul(scale_B_rad, bterm));
                        } else if (rp != 0.0) {
                            rad = ru_add(rad, rp);
                        }
                        if (!isfinite(rad)) { loc_bad = 1; break; }
                        crr[j] = rad;
                    }
                }
                if (th_ok) set_rn();
                if (loc_bad) {
                    #pragma omp atomic write
                    slab_bad = 1;
                }
            }
            if (slab_bad) { err_rc = -30; break; }
        }
    }

    free(absA); free(absB); free(P_slab); free(radB); free(P_rad); free(row_prop);
    return err_rc;
}

int pipe_rump_residual_frob_ub(
    int m, int n, int k,
    int have_I, double scale_I,
    const double *A_mid, const double *A_rad, int lda,
    const double *B_mid, const double *B_rad, int ldb,
    const double *C_mid, const double *C_rad, int ldc,
    double *out_frob_ub
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (m <= 0 || n <= 0 || k <= 0 || !A_mid || !B_mid || !out_frob_ub) return -1;
    if (!have_I && !C_mid) return -1;
    if (have_I && (m != n || !isfinite(scale_I))) return -2;
    if (lda < k || ldb < n || (C_mid && ldc < n)) return -1;

    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    rc = enforce_single_thread_blas();
    if (rc != 0) return rc;

    const int MB = (m > 2048) ? 2048 : m;
    const int NB = (n > 2048) ? 2048 : n;
    double *A_slab = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *B_slab = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *absA = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *absB = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *C_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *P_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *P_rad1 = B_rad ? (double *)malloc((size_t)MB * (size_t)NB * sizeof(double)) : NULL;
    double *P_rad2 = A_rad ? (double *)malloc((size_t)MB * (size_t)NB * sizeof(double)) : NULL;
    double *radA = A_rad ? (double *)malloc((size_t)MB * (size_t)k * sizeof(double)) : NULL;
    double *radB = B_rad ? (double *)malloc((size_t)k * (size_t)NB * sizeof(double)) : NULL;
    if (!A_slab || !B_slab || !absA || !absB || !C_slab || !P_slab ||
        (B_rad && (!P_rad1 || !radB)) || (A_rad && (!P_rad2 || !radA))) {
        free(A_slab); free(B_slab); free(absA); free(absB);
        free(C_slab); free(P_slab); free(P_rad1); free(P_rad2);
        free(radA); free(radB);
        return -20;
    }

    double frob_sq = 0.0;
    int err_rc = 0;
    for (int i0 = 0; i0 < m && err_rc == 0; i0 += MB) {
        int r = (i0 + MB <= m) ? MB : (m - i0);
        int a_bad = 0;
        #pragma omp parallel if ((size_t)r * (size_t)k >= 32768ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                a_bad = 1;
            }
            int loc_bad = !th_ok;
            #pragma omp for schedule(static)
            for (int i = 0; i < r; i++) {
                if (loc_bad) continue;
                const double *sm = A_mid + (size_t)(i0 + i) * (size_t)lda;
                const double *sr = A_rad ? (A_rad + (size_t)(i0 + i) * (size_t)lda) : NULL;
                double *d1 = A_slab + (size_t)i * (size_t)k;
                double *d2 = absA + (size_t)i * (size_t)k;
                double *d3 = radA ? (radA + (size_t)i * (size_t)k) : NULL;
                for (int l = 0; l < k; l++) {
                    double v = sm[l];
                    if (!isfinite(v)) { loc_bad = 1; break; }
                    d1[l] = v;
                    d2[l] = fabs(v);
                    if (d3) {
                        double rv = sr[l];
                        if (!valid_rad(rv)) { loc_bad = 1; break; }
                        d3[l] = rv;
                    }
                }
            }
            if (loc_bad) {
                #pragma omp atomic write
                a_bad = 1;
            }
        }
        if (a_bad) { err_rc = -30; break; }

        for (int j0 = 0; j0 < n && err_rc == 0; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            int b_bad = 0;
            #pragma omp parallel if ((size_t)k * (size_t)c >= 32768ULL)
            {
                int th_ok = (check_thread_ieee754_env() == 0);
                if (!th_ok) {
                    #pragma omp atomic write
                    b_bad = 1;
                }
                int loc_bad = !th_ok;
                #pragma omp for schedule(static)
                for (int l = 0; l < k; l++) {
                    if (loc_bad) continue;
                    const double *sm = B_mid + (size_t)l * (size_t)ldb + (size_t)j0;
                    const double *sr = B_rad ? (B_rad + (size_t)l * (size_t)ldb + (size_t)j0) : NULL;
                    double *d1 = B_slab + (size_t)l * (size_t)c;
                    double *d2 = absB + (size_t)l * (size_t)c;
                    double *d3 = radB ? (radB + (size_t)l * (size_t)c) : NULL;
                    for (int j = 0; j < c; j++) {
                        double v = sm[j];
                        if (!isfinite(v)) { loc_bad = 1; break; }
                        d1[j] = v;
                        d2[j] = fabs(v);
                        if (d3) {
                            double rv = sr[j];
                            if (!valid_rad(rv)) { loc_bad = 1; break; }
                            d3[j] = rv;
                        }
                    }
                }
                if (loc_bad) {
                    #pragma omp atomic write
                    b_bad = 1;
                }
            }
            if (b_bad) { err_rc = -30; break; }

            err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                       1.0, A_slab, k, B_slab, c, 0.0, C_slab, c);
            if (err_rc != 0) break;
            err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                       1.0, absA, k, absB, c, 0.0, P_slab, c);
            if (err_rc != 0) break;
            if (B_rad != NULL) {
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                           1.0, absA, k, radB, c, 0.0, P_rad1, c);
                if (err_rc != 0) break;
            }
            if (A_rad != NULL) {
                if (B_rad != NULL) {
                    size_t kb = (size_t)k * (size_t)c;
                    int s_bad = 0;
                    #pragma omp parallel if (kb >= 32768ULL)
                    {
                        int th_ok = (check_thread_ieee754_env() == 0);
                        if (!th_ok) {
                            #pragma omp atomic write
                            s_bad = 1;
                        }
                        if (th_ok) set_ru();
                        int loc_bad = !th_ok;
                        #pragma omp for schedule(static)
                        for (size_t idx = 0; idx < kb; idx++) {
                            if (loc_bad) continue;
                            double s = ru_add(absB[idx], radB[idx]);
                            if (!isfinite(s)) loc_bad = 1;
                            absB[idx] = s;
                        }
                        if (th_ok) set_rn();
                        if (loc_bad) {
                            #pragma omp atomic write
                            s_bad = 1;
                        }
                    }
                    if (s_bad) { err_rc = -30; break; }
                }
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasNoTrans, r, c, k,
                                           1.0, radA, k, absB, c, 0.0, P_rad2, c);
                if (err_rc != 0) break;
            }

            double loc_sq = 0.0;
            int slab_bad = 0;
            #pragma omp parallel if ((size_t)r * (size_t)c >= 16384ULL)
            {
                int th_ok = (check_thread_ieee754_env() == 0);
                if (!th_ok) {
                    #pragma omp atomic write
                    slab_bad = 1;
                }
                if (th_ok) set_ru();
                double t_sq = 0.0;
                int loc_bad = !th_ok;
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    if (loc_bad) continue;
                    int gi = i0 + i;
                    const double *ab_m = C_slab + (size_t)i * (size_t)c;
                    const double *p0 = P_slab + (size_t)i * (size_t)c;
                    const double *p1 = P_rad1 ? (P_rad1 + (size_t)i * (size_t)c) : NULL;
                    const double *p2 = P_rad2 ? (P_rad2 + (size_t)i * (size_t)c) : NULL;
                    const double *cm = C_mid ? (C_mid + (size_t)gi * (size_t)ldc + (size_t)j0) : NULL;
                    const double *cr = (C_mid && C_rad) ? (C_rad + (size_t)gi * (size_t)ldc + (size_t)j0) : NULL;
                    for (int j = 0; j < c; j++) {
                        int gj = j0 + j;
                        if (!isfinite(ab_m[j]) || !isfinite(p0[j])) { loc_bad = 1; break; }
                        double ab_rad = ru_add(ru_mul(kc.cmul_hi, p0[j]), kc.uf_hi);
                        if (p1) {
                            if (!isfinite(p1[j])) { loc_bad = 1; break; }
                            ab_rad = ru_add(ab_rad, ru_add(ru_mul(kc.inv_1mgk_hi, p1[j]), kc.uf_hi));
                        }
                        if (p2) {
                            if (!isfinite(p2[j])) { loc_bad = 1; break; }
                            ab_rad = ru_add(ab_rad, ru_add(ru_mul(kc.inv_1mgk_hi, p2[j]), kc.uf_hi));
                        }
                        double ab_hi = ru_add(ab_m[j], ab_rad);
                        double ab_lo = rd_sub(ab_m[j], ab_rad);
                        double d_lo, d_hi;
                        if (cm) {
                            double cv = cm[j];
                            double cvr = cr ? cr[j] : 0.0;
                            if (!isfinite(cv) || !valid_rad(cvr)) { loc_bad = 1; break; }
#if defined(MUTANT_ENVELOPE_SIGN)
                            double cvr_eff = -fabs(cvr);
#else
                            double cvr_eff = cvr;
#endif
                            if (have_I && gi == gj) {
                                d_lo = rd_sub(rd_add(scale_I, cv), cvr_eff);
                                d_hi = ru_add(ru_add(scale_I, cv), cvr_eff);
                            } else {
                                d_lo = rd_sub(cv, cvr_eff);
                                d_hi = ru_add(cv, cvr_eff);
                            }
                        } else {
                            double dv = (gi == gj) ? scale_I : 0.0;
                            d_lo = dv;
                            d_hi = dv;
                        }
                        double res_lo = rd_sub(d_lo, ab_hi);
                        double res_hi = ru_sub(d_hi, ab_lo);
                        double mag;
                        if (res_lo > res_hi) {
#if defined(MUTANT_ENVELOPE_SIGN)
                            mag = 0.0;
#else
                            loc_bad = 1;
                            break;
#endif
                        } else {
                            mag = (fabs(res_lo) > fabs(res_hi)) ? fabs(res_lo) : fabs(res_hi);
                        }
                        t_sq = ru_add(t_sq, ru_mul(mag, mag));
                    }
                    if (!isfinite(t_sq)) loc_bad = 1;
                }
                if (th_ok) set_rn();
                if (loc_bad) {
                    #pragma omp atomic write
                    slab_bad = 1;
                } else {
                    #pragma omp critical
                    {
                        set_ru();
                        loc_sq = ru_add(loc_sq, t_sq);
                        set_rn();
                    }
                }
            }
            if (slab_bad) { err_rc = -30; break; }
            set_ru();
            frob_sq = ru_add(frob_sq, loc_sq);
            set_rn();
            if (!isfinite(frob_sq)) { err_rc = -30; break; }
        }
    }

    free(A_slab); free(B_slab); free(absA); free(absB);
    free(C_slab); free(P_slab); free(P_rad1); free(P_rad2);
    free(radA); free(radB);
    if (err_rc != 0) return err_rc;

    set_ru();
    double res = ru_sqrt(frob_sq);
    set_rn();
    if (!isfinite(res)) return -30;
    *out_frob_ub = res;
    return 0;
}

static int sym_gram_impl(
    int m, int k, int use_AtA,
    const double *A_mid, const double *A_rad, int lda,
    double *G_mid, double *G_rad, int ldg,
    double *out_rad_frob
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (m <= 0 || k <= 0 || !A_mid || !G_mid) return -1;
    if (lda < (use_AtA ? m : k) || ldg < m) return -1;

    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    rc = enforce_single_thread_blas();
    if (rc != 0) return rc;

    CBLAS_TRANSPOSE tA = use_AtA ? CblasTrans : CblasNoTrans;
    rc = checked_dsyrk_lower_omp(tA, m, k, 1.0, A_mid, lda, 0.0, G_mid, ldg);
    if (rc != 0) return rc;
    #pragma omp parallel for schedule(static) if ((size_t)m * (size_t)m >= 32768ULL)
    for (int i = 0; i < m; i++) {
        for (int j = i + 1; j < m; j++) {
            G_mid[(size_t)i * (size_t)ldg + (size_t)j] = G_mid[(size_t)j * (size_t)ldg + (size_t)i];
        }
    }

    const int NB = (m > 2048) ? 2048 : m;
    double *absA_i = (double *)malloc((size_t)NB * (size_t)k * sizeof(double));
    double *absA_j = (double *)malloc((size_t)NB * (size_t)k * sizeof(double));
    double *P_blk  = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    double *radA_i = A_rad ? (double *)malloc((size_t)NB * (size_t)k * sizeof(double)) : NULL;
    double *radA_j = A_rad ? (double *)malloc((size_t)NB * (size_t)k * sizeof(double)) : NULL;
    double *H_i    = A_rad ? (double *)malloc((size_t)NB * (size_t)k * sizeof(double)) : NULL;
    double *H_j    = A_rad ? (double *)malloc((size_t)NB * (size_t)k * sizeof(double)) : NULL;
    double *Q_ij   = A_rad ? (double *)malloc((size_t)NB * (size_t)NB * sizeof(double)) : NULL;
    double *Q_ji   = A_rad ? (double *)malloc((size_t)NB * (size_t)NB * sizeof(double)) : NULL;

    if (!absA_i || !absA_j || !P_blk ||
        (A_rad && (!radA_i || !radA_j || !H_i || !H_j || !Q_ij || !Q_ji))) {
        free(absA_i); free(absA_j); free(P_blk);
        free(radA_i); free(radA_j); free(H_i); free(H_j); free(Q_ij); free(Q_ji);
        return -20;
    }

    double frob_sq = 0.0;
    int err_rc = 0;

    for (int i0 = 0; i0 < m && err_rc == 0; i0 += NB) {
        int r = (i0 + NB <= m) ? NB : (m - i0);
        err_rc = extract_slab_abs_and_opt_rad(1, use_AtA, A_mid, A_rad, lda, i0, r, k, absA_i, radA_i);
        if (err_rc != 0) break;

        if (A_rad) {
            size_t rk = (size_t)r * (size_t)k;
            int h_bad = 0;
            #pragma omp parallel if (rk >= 32768ULL)
            {
                int th_ok = (check_thread_ieee754_env() == 0);
                if (!th_ok) {
                    #pragma omp atomic write
                    h_bad = 1;
                }
                if (th_ok) set_ru();
                int loc_bad = !th_ok;
                #pragma omp for schedule(static)
                for (size_t idx = 0; idx < rk; idx++) {
                    if (loc_bad) continue;
                    double h = ru_add(absA_i[idx], ru_mul(0.5, radA_i[idx]));
                    if (!isfinite(h)) loc_bad = 1;
                    H_i[idx] = h;
                }
                if (th_ok) set_rn();
                if (loc_bad) {
                    #pragma omp atomic write
                    h_bad = 1;
                }
            }
            if (h_bad) { err_rc = -30; break; }
        }

        for (int j0 = 0; j0 <= i0 && err_rc == 0; j0 += NB) {
            int c = (j0 + NB <= m) ? NB : (m - j0);
            if (j0 == i0) {
#if defined(MUTANT_ABS_DSYRK_FTZ)
                for (size_t idx = 0; idx < (size_t)r * (size_t)k; idx++) {
                    if (absA_i[idx] < DBL_MIN) absA_i[idx] = 0.0;
                }
#endif
                err_rc = checked_dsyrk_lower_omp(CblasNoTrans, r, k,
                                                 1.0, absA_i, k, 0.0, P_blk, c);
                if (err_rc != 0) break;
                if (A_rad) {
                    err_rc = checked_dgemm_omp(CblasNoTrans, CblasTrans, r, r, k,
                                               1.0, radA_i, k, H_i, k, 0.0, Q_ij, r);
                    if (err_rc != 0) break;
                }

                double loc_sq = 0.0;
                int blk_bad = 0;
                #pragma omp parallel if ((size_t)r * (size_t)r >= 16384ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    }
                    if (th_ok) set_ru();
                    double t_sq = 0.0;
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        int gi = i0 + i;
                        for (int j = 0; j <= i; j++) {
                            int gj = j0 + j;
                            double gm = G_mid[(size_t)gi * (size_t)ldg + (size_t)gj];
                            double pv = P_blk[(size_t)i * (size_t)c + (size_t)j];
                            if (!isfinite(gm) || !isfinite(pv)) { loc_bad = 1; break; }
                            double rad = ru_add(ru_mul(kc.cmul_hi, pv), kc.uf_hi);
                            if (A_rad) {
                                double q1 = Q_ij[(size_t)i * (size_t)r + (size_t)j];
                                double q2 = Q_ij[(size_t)j * (size_t)r + (size_t)i];
                                if (!isfinite(q1) || !isfinite(q2)) { loc_bad = 1; break; }
                                double t1 = ru_add(ru_mul(kc.inv_1mgk_hi, q1), kc.uf_hi);
                                double t2 = ru_add(ru_mul(kc.inv_1mgk_hi, q2), kc.uf_hi);
                                rad = ru_add(rad, ru_add(t1, t2));
                            }
                            if (!isfinite(rad)) { loc_bad = 1; break; }
                            if (G_rad) {
                                G_rad[(size_t)gi * (size_t)ldg + (size_t)gj] = rad;
                                G_rad[(size_t)gj * (size_t)ldg + (size_t)gi] = rad;
                            }
                            if (out_rad_frob) {
                                double r2 = ru_mul(rad, rad);
                                t_sq = ru_add(t_sq, (gi == gj) ? r2 : ru_mul(2.0, r2));
                            }
                        }
                        if (!isfinite(t_sq)) loc_bad = 1;
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    } else if (out_rad_frob) {
                        #pragma omp critical
                        {
                            set_ru();
                            loc_sq = ru_add(loc_sq, t_sq);
                            set_rn();
                        }
                    }
                }
                if (blk_bad) { err_rc = -30; break; }
                if (out_rad_frob) {
                    set_ru();
                    frob_sq = ru_add(frob_sq, loc_sq);
                    set_rn();
                }
            } else {
                err_rc = extract_slab_abs_and_opt_rad(1, use_AtA, A_mid, A_rad, lda, j0, c, k, absA_j, radA_j);
                if (err_rc != 0) break;

                if (A_rad) {
                    size_t ck = (size_t)c * (size_t)k;
                    int h_bad = 0;
                    #pragma omp parallel if (ck >= 32768ULL)
                    {
                        int th_ok = (check_thread_ieee754_env() == 0);
                        if (!th_ok) {
                            #pragma omp atomic write
                            h_bad = 1;
                        }
                        if (th_ok) set_ru();
                        int loc_bad = !th_ok;
                        #pragma omp for schedule(static)
                        for (size_t idx = 0; idx < ck; idx++) {
                            if (loc_bad) continue;
                            double h = ru_add(absA_j[idx], ru_mul(0.5, radA_j[idx]));
                            if (!isfinite(h)) loc_bad = 1;
                            H_j[idx] = h;
                        }
                        if (th_ok) set_rn();
                        if (loc_bad) {
                            #pragma omp atomic write
                            h_bad = 1;
                        }
                    }
                    if (h_bad) { err_rc = -30; break; }
                }

                err_rc = checked_dgemm_omp(CblasNoTrans, CblasTrans, r, c, k,
                                           1.0, absA_i, k, absA_j, k, 0.0, P_blk, c);
                if (err_rc != 0) break;
                if (A_rad) {
                    err_rc = checked_dgemm_omp(CblasNoTrans, CblasTrans, r, c, k,
                                               1.0, radA_i, k, H_j, k, 0.0, Q_ij, c);
                    if (err_rc != 0) break;
                    err_rc = checked_dgemm_omp(CblasNoTrans, CblasTrans, c, r, k,
                                               1.0, radA_j, k, H_i, k, 0.0, Q_ji, r);
                    if (err_rc != 0) break;
                }

                double loc_sq = 0.0;
                int blk_bad = 0;
                #pragma omp parallel if ((size_t)r * (size_t)c >= 16384ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    }
                    if (th_ok) set_ru();
                    double t_sq = 0.0;
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        int gi = i0 + i;
                        const double *pr = P_blk + (size_t)i * (size_t)c;
                        const double *q1r = Q_ij ? (Q_ij + (size_t)i * (size_t)c) : NULL;
                        for (int j = 0; j < c; j++) {
                            int gj = j0 + j;
                            double gm = G_mid[(size_t)gi * (size_t)ldg + (size_t)gj];
                            if (!isfinite(gm) || !isfinite(pr[j])) { loc_bad = 1; break; }
                            double rad = ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi);
                            if (A_rad) {
                                double q1 = q1r[j];
                                double q2 = Q_ji[(size_t)j * (size_t)r + (size_t)i];
                                if (!isfinite(q1) || !isfinite(q2)) { loc_bad = 1; break; }
                                double t1 = ru_add(ru_mul(kc.inv_1mgk_hi, q1), kc.uf_hi);
                                double t2 = ru_add(ru_mul(kc.inv_1mgk_hi, q2), kc.uf_hi);
                                rad = ru_add(rad, ru_add(t1, t2));
                            }
                            if (!isfinite(rad)) { loc_bad = 1; break; }
                            if (G_rad) {
                                G_rad[(size_t)gi * (size_t)ldg + (size_t)gj] = rad;
                                G_rad[(size_t)gj * (size_t)ldg + (size_t)gi] = rad;
                            }
                            if (out_rad_frob) {
                                t_sq = ru_add(t_sq, ru_mul(2.0, ru_mul(rad, rad)));
                            }
                        }
                        if (!isfinite(t_sq)) loc_bad = 1;
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    } else if (out_rad_frob) {
                        #pragma omp critical
                        {
                            set_ru();
                            loc_sq = ru_add(loc_sq, t_sq);
                            set_rn();
                        }
                    }
                }
                if (blk_bad) { err_rc = -30; break; }
                if (out_rad_frob) {
                    set_ru();
                    frob_sq = ru_add(frob_sq, loc_sq);
                    set_rn();
                }
            }
        }
    }

    free(absA_i); free(absA_j); free(P_blk);
    free(radA_i); free(radA_j); free(H_i); free(H_j); free(Q_ij); free(Q_ji);
    if (err_rc != 0) return err_rc;

    if (out_rad_frob) {
        if (!isfinite(frob_sq)) return -30;
        set_ru();
        double res = ru_sqrt(frob_sq);
        set_rn();
        if (!isfinite(res)) return -30;
        *out_rad_frob = res;
    }
    return 0;
}

int pipe_rump_sym_gram_exact(
    int m, int k, int use_AtA,
    const double *A, int lda,
    double *G_mid, double *G_rad, int ldg
) {
    return sym_gram_impl(m, k, use_AtA, A, NULL, lda, G_mid, G_rad, ldg, NULL);
}

int pipe_rump_sym_gram_exact_frob(
    int m, int k, int use_AtA,
    const double *A, int lda,
    double *G_mid, int ldg,
    double *out_rad_frob
) {
    if (!out_rad_frob) return -1;
    return sym_gram_impl(m, k, use_AtA, A, NULL, lda, G_mid, NULL, ldg, out_rad_frob);
}

int pipe_rump_sym_gram_mr(
    int m, int k, int use_AtA,
    const double *A_mid, const double *A_rad, int lda,
    double *G_mid, double *G_rad, int ldg
) {
    return sym_gram_impl(m, k, use_AtA, A_mid, A_rad, lda, G_mid, G_rad, ldg, NULL);
}

int pipe_rump_verify_cholesky_residual(
    int n,
    const double *M_mid,
    double shift,
    const double *L_lower,
    double *out_eps_chol_frob
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !M_mid || !L_lower || !out_eps_chol_frob || !isfinite(shift)) return -1;

    rump_k_consts_t kc_n;
    int rc = compute_rump_k_consts(n, &kc_n);
    if (rc != 0) return rc;

    int bad = 0;
    int env_bad = 0;
    #pragma omp parallel if ((size_t)n * (size_t)n >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            env_bad = 1;
        }
        int loc_bad = 0;
        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            if (!th_ok) continue;
            const double *lrow = L_lower + (size_t)i * (size_t)n;
            if (!(isfinite(lrow[i]) && lrow[i] > 0.0)) loc_bad |= 1;
            if (!isfinite(M_mid[(size_t)i * (size_t)n + (size_t)i])) loc_bad |= 2;
            for (int j = 0; j < i; j++) {
                if (!isfinite(lrow[j])) loc_bad |= 1;
            }
        }
        if (loc_bad) {
            #pragma omp atomic
            bad |= loc_bad;
        }
    }
    if (env_bad) return -2;
    if (bad & 1) return -2;
    if (bad & 2) return -3;

    const int SB = 64;
    int sym_bad = 0;
    #pragma omp parallel if (n >= 256)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            sym_bad = 1;
        }
        int loc_bad = !th_ok;
        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < n; bi += SB) {
            if (loc_bad) continue;
            int i_end = (bi + SB < n) ? (bi + SB) : n;
            for (int bj = 0; bj <= bi; bj += SB) {
                int j_end = (bj + SB < n) ? (bj + SB) : n;
                for (int i = bi; i < i_end; i++) {
                    int j_lim = (bj == bi) ? i : j_end;
                    for (int j = bj; j < j_lim; j++) {
                        double a = M_mid[(size_t)i * (size_t)n + (size_t)j];
                        double b = M_mid[(size_t)j * (size_t)n + (size_t)i];
                        if (!isfinite(a) || !isfinite(b) || a != b) {
                            loc_bad = 1;
                            break;
                        }
                    }
                    if (loc_bad) break;
                }
                if (loc_bad) break;
            }
        }
        if (loc_bad) {
            #pragma omp atomic write
            sym_bad = 1;
        }
    }
    if (sym_bad) return -3;

    const int NB = (n > 2048) ? 2048 : n;
    double *L_i   = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *L_j   = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *aL_i  = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *aL_j  = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *C_blk = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    double *P_blk = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    if (!L_i || !L_j || !aL_i || !aL_j || !C_blk || !P_blk) {
        free(L_i); free(L_j); free(aL_i); free(aL_j); free(C_blk); free(P_blk);
        return -20;
    }

    double frob_sq = 0.0;
    int err_rc = 0;

    for (int i0 = 0; i0 < n && err_rc == 0; i0 += NB) {
        int r = (i0 + NB <= n) ? NB : (n - i0);
        int k_max_i = i0 + r;
        int copy_bad = 0;
        #pragma omp parallel if ((size_t)r * (size_t)k_max_i >= 32768ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                copy_bad = 1;
            }
            #pragma omp for schedule(static)
            for (int i = 0; i < r; i++) {
                if (!th_ok) continue;
                int gi = i0 + i;
                const double *src = L_lower + (size_t)gi * (size_t)n;
                double *d1 = L_i + (size_t)i * (size_t)k_max_i;
                double *d2 = aL_i + (size_t)i * (size_t)k_max_i;
                for (int l = 0; l <= gi; l++) { d1[l] = src[l]; d2[l] = fabs(src[l]); }
                for (int l = gi + 1; l < k_max_i; l++) { d1[l] = 0.0; d2[l] = 0.0; }
            }
        }
        if (copy_bad) { err_rc = -2; break; }

        for (int j0 = 0; j0 <= i0 && err_rc == 0; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            int k_eff = j0 + c;
            rump_k_consts_t kc_eff;
            int rc_eff = compute_rump_k_consts(k_eff, &kc_eff);
            if (rc_eff != 0) { err_rc = rc_eff; break; }

            if (j0 == i0) {
                err_rc = checked_dsyrk_lower_omp(CblasNoTrans, r, k_eff,
                                                 1.0, L_i, k_max_i, 0.0, C_blk, c);
                if (err_rc != 0) break;
                err_rc = checked_dsyrk_lower_omp(CblasNoTrans, r, k_eff,
                                                 1.0, aL_i, k_max_i, 0.0, P_blk, c);
                if (err_rc != 0) break;
                double loc_sq = 0.0;
                int blk_bad = 0;
                #pragma omp parallel if ((size_t)r * (size_t)r >= 16384ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    }
                    if (th_ok) set_ru();
                    double t_sq = 0.0;
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        int gi = i0 + i;
                        const double *mrow = M_mid + (size_t)gi * (size_t)n;
                        for (int j = 0; j <= i; j++) {
                            int gj = j0 + j;
                            double c_val = C_blk[(size_t)i * (size_t)c + (size_t)j];
                            double p_val = P_blk[(size_t)i * (size_t)c + (size_t)j];
                            double c_rad = ru_add(ru_mul(kc_eff.cmul_hi, p_val), kc_eff.uf_hi);
                            double c_hi = ru_add(c_val, c_rad);
                            double c_lo = rd_sub(c_val, c_rad);
                            double m_lo, m_hi;
                            if (gi == gj) {
                                m_lo = rd_sub(mrow[gj], shift);
                                m_hi = ru_sub(mrow[gj], shift);
                            } else {
                                m_lo = mrow[gj];
                                m_hi = mrow[gj];
                            }
                            double r_lo = rd_sub(m_lo, c_hi);
                            double r_hi = ru_sub(m_hi, c_lo);
                            double mag;
                            if (r_lo > r_hi) {
#if defined(MUTANT_ENVELOPE_SIGN)
                                mag = 0.0;
#else
                                loc_bad = 1;
                                break;
#endif
                            } else {
                                mag = (fabs(r_lo) > fabs(r_hi)) ? fabs(r_lo) : fabs(r_hi);
                            }
                            double m2 = ru_mul(mag, mag);
                            t_sq = ru_add(t_sq, (gi == gj) ? m2 : ru_mul(2.0, m2));
                        }
                        if (!isfinite(t_sq)) loc_bad = 1;
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    } else {
                        #pragma omp critical
                        {
                            set_ru();
                            loc_sq = ru_add(loc_sq, t_sq);
                            set_rn();
                        }
                    }
                }
                if (blk_bad) { err_rc = -3; break; }
                set_ru();
                frob_sq = ru_add(frob_sq, loc_sq);
                set_rn();
            } else {
                int cpy_bad = 0;
                #pragma omp parallel if ((size_t)c * (size_t)k_eff >= 32768ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        cpy_bad = 1;
                    }
                    #pragma omp for schedule(static)
                    for (int j = 0; j < c; j++) {
                        if (!th_ok) continue;
                        int gj = j0 + j;
                        const double *src = L_lower + (size_t)gj * (size_t)n;
                        double *d1 = L_j + (size_t)j * (size_t)k_eff;
                        double *d2 = aL_j + (size_t)j * (size_t)k_eff;
                        for (int l = 0; l <= gj; l++) { d1[l] = src[l]; d2[l] = fabs(src[l]); }
                        for (int l = gj + 1; l < k_eff; l++) { d1[l] = 0.0; d2[l] = 0.0; }
                    }
                }
                if (cpy_bad) { err_rc = -2; break; }
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasTrans, r, c, k_eff,
                                           1.0, L_i, k_max_i, L_j, k_eff, 0.0, C_blk, c);
                if (err_rc != 0) break;
                err_rc = checked_dgemm_omp(CblasNoTrans, CblasTrans, r, c, k_eff,
                                           1.0, aL_i, k_max_i, aL_j, k_eff, 0.0, P_blk, c);
                if (err_rc != 0) break;
                double loc_sq = 0.0;
                int blk_bad = 0;
                #pragma omp parallel if ((size_t)r * (size_t)c >= 16384ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    }
                    if (th_ok) set_ru();
                    double t_sq = 0.0;
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        if (loc_bad) continue;
                        int gi = i0 + i;
                        const double *mrow = M_mid + (size_t)gi * (size_t)n + (size_t)j0;
                        const double *crow = C_blk + (size_t)i * (size_t)c;
                        const double *prow = P_blk + (size_t)i * (size_t)c;
                        for (int j = 0; j < c; j++) {
                            double c_rad = ru_add(ru_mul(kc_eff.cmul_hi, prow[j]), kc_eff.uf_hi);
                            double c_hi = ru_add(crow[j], c_rad);
                            double c_lo = rd_sub(crow[j], c_rad);
                            double r_lo = rd_sub(mrow[j], c_hi);
                            double r_hi = ru_sub(mrow[j], c_lo);
                            double mag;
                            if (r_lo > r_hi) {
#if defined(MUTANT_ENVELOPE_SIGN)
                                mag = 0.0;
#else
                                loc_bad = 1;
                                break;
#endif
                            } else {
                                mag = (fabs(r_lo) > fabs(r_hi)) ? fabs(r_lo) : fabs(r_hi);
                            }
                            t_sq = ru_add(t_sq, ru_mul(2.0, ru_mul(mag, mag)));
                        }
                        if (!isfinite(t_sq)) loc_bad = 1;
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        blk_bad = 1;
                    } else {
                        #pragma omp critical
                        {
                            set_ru();
                            loc_sq = ru_add(loc_sq, t_sq);
                            set_rn();
                        }
                    }
                }
                if (blk_bad) { err_rc = -3; break; }
                set_ru();
                frob_sq = ru_add(frob_sq, loc_sq);
                set_rn();
            }
        }
    }

    free(L_i); free(L_j); free(aL_i); free(aL_j); free(C_blk); free(P_blk);
    if (err_rc != 0) return err_rc;

    set_ru();
    double res = ru_sqrt(frob_sq);
    set_rn();
    if (!isfinite(res)) return -3;
    *out_eps_chol_frob = res;
    return 0;
}

/* ============================================================================
 * 4. LAPACKE Wrappers Executed in Strict FE_TONEAREST
 * ============================================================================ */
int pipe_rump_lapack_inv(int n, const double *A_in, double *A_out) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !A_in || !A_out) return -1;

    size_t nn = (size_t)n * (size_t)n;
    for (size_t i = 0; i < nn; i++) {
        if (!isfinite(A_in[i])) return -30;
    }
    if (A_out != A_in) {
        memcpy(A_out, A_in, nn * sizeof(double));
    }

    set_rn();
    if (g_max_blas_threads > 1) ensure_blas_threads(g_max_blas_threads);
#if defined(HAVE_LAPACKE) && HAVE_LAPACKE
    lapack_int *ipiv = (lapack_int *)malloc((size_t)n * sizeof(lapack_int));
    if (!ipiv) { (void)enforce_single_thread_blas(); return -20; }
    lapack_int info = LAPACKE_dgetrf(LAPACK_ROW_MAJOR, (lapack_int)n, (lapack_int)n, A_out, (lapack_int)n, ipiv);
    if (info == 0) {
        info = LAPACKE_dgetri(LAPACK_ROW_MAJOR, (lapack_int)n, A_out, (lapack_int)n, ipiv);
    }
    free(ipiv);
    (void)enforce_single_thread_blas();
    if (info != 0) return (info > 0) ? -(int)info : -50;
#else
    /* Transpose A^T into col-major (= A row-major), invert A^T via Fortran, transpose back. */
    int *ipiv = (int *)malloc((size_t)n * sizeof(int));
    if (!ipiv) { (void)enforce_single_thread_blas(); return -20; }
    int info = 0;
    dgetrf_(&n, &n, A_out, &n, ipiv, &info);
    if (info == 0) {
        double wq = 0.0;
        int lwork = -1;
        dgetri_(&n, A_out, &n, ipiv, &wq, &lwork, &info);
        lwork = (info == 0 && (int)wq > n) ? (int)wq : n * 64;
        double *work = (double *)malloc((size_t)lwork * sizeof(double));
        if (!work) { free(ipiv); (void)enforce_single_thread_blas(); return -20; }
        dgetri_(&n, A_out, &n, ipiv, work, &lwork, &info);
        free(work);
    }
    free(ipiv);
    (void)enforce_single_thread_blas();
    if (info != 0) return (info > 0) ? -(int)info : -50;
#endif
    for (size_t i = 0; i < nn; i++) {
        if (!isfinite(A_out[i])) return -30;
    }
    return 0;
}

int pipe_rump_lapack_cholesky(int n, double *M_inout) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !M_inout) return -1;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double a = M_inout[(size_t)i * (size_t)n + (size_t)j];
            double b = M_inout[(size_t)j * (size_t)n + (size_t)i];
            if (!isfinite(a) || !isfinite(b) || a != b) return -3;
        }
    }

    set_rn();
    if (g_max_blas_threads > 1) ensure_blas_threads(g_max_blas_threads);
#if defined(HAVE_LAPACKE) && HAVE_LAPACKE
    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', (lapack_int)n, M_inout, (lapack_int)n);
    (void)enforce_single_thread_blas();
    if (info != 0) return -40;
#else
    /* Row-major lower == Fortran col-major upper: dpotrf('U') computes U^T U = M, storing L^T in upper col-major (= L in lower row-major)! */
    char uplo = 'U';
    int info = 0;
    dpotrf_(&uplo, &n, M_inout, &n, &info);
    (void)enforce_single_thread_blas();
    if (info != 0) return -40;
#endif
    for (int i = 0; i < n; i++) {
        double *row = M_inout + (size_t)i * (size_t)n;
        if (!isfinite(row[i]) || !(row[i] > 0.0)) return -40;
        for (int j = 0; j < i; j++) {
            if (!isfinite(row[j])) return -30;
        }
        for (int j = i + 1; j < n; j++) {
            row[j] = 0.0;
        }
    }
    return 0;
}

int pipe_rump_lapack_eigh_sym(int n, double *M_inout, double *evals_out) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !M_inout || !evals_out) return -1;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double a = M_inout[(size_t)i * (size_t)n + (size_t)j];
            double b = M_inout[(size_t)j * (size_t)n + (size_t)i];
            if (!isfinite(a) || !isfinite(b) || a != b) return -3;
        }
    }

    set_rn();
    if (g_max_blas_threads > 1) ensure_blas_threads(g_max_blas_threads);
#if defined(HAVE_LAPACKE) && HAVE_LAPACKE
    lapack_int info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'L', (lapack_int)n, M_inout, (lapack_int)n, evals_out);
    (void)enforce_single_thread_blas();
    if (info != 0) return -45;
#else
    /* Symmetric M: row-major == col-major; dsyevd('V', 'U') stores eigenvectors in col-major cols -> transpose M_inout to row-major! */
    char jobz = 'V', uplo = 'U';
    int info = 0, lwork = -1, liwork = -1, iwq = 0;
    double wq = 0.0;
    dsyevd_(&jobz, &uplo, &n, M_inout, &n, evals_out, &wq, &lwork, &iwq, &liwork, &info);
    if (info != 0) { (void)enforce_single_thread_blas(); return -45; }
    lwork = (int)wq + 1;
    liwork = iwq + 1;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
    if (!work || !iwork) { free(work); free(iwork); (void)enforce_single_thread_blas(); return -20; }
    dsyevd_(&jobz, &uplo, &n, M_inout, &n, evals_out, work, &lwork, iwork, &liwork, &info);
    free(work); free(iwork);
    (void)enforce_single_thread_blas();
    if (info != 0) return -45;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double t = M_inout[(size_t)i * (size_t)n + (size_t)j];
            M_inout[(size_t)i * (size_t)n + (size_t)j] = M_inout[(size_t)j * (size_t)n + (size_t)i];
            M_inout[(size_t)j * (size_t)n + (size_t)i] = t;
        }
    }
#endif
    for (int i = 0; i < n; i++) {
        if (!isfinite(evals_out[i])) return -30;
    }
    size_t nn = (size_t)n * (size_t)n;
    for (size_t i = 0; i < nn; i++) {
        if (!isfinite(M_inout[i])) return -30;
    }
    return 0;
}

/* ============================================================================
 * 5. Directed-Rounding Matrix Update & Capture Helpers
 * ============================================================================ */
int pipe_rump_add_diag_inplace_err(int n, double *M, int lda, double add_val, double *out_max_err) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !M || lda < n || !isfinite(add_val)) return -1;

    double max_e = 0.0;
    set_ru();
    for (int i = 0; i < n; i++) {
        size_t idx = (size_t)i * (size_t)lda + (size_t)i;
        double m = M[idx];
        if (!isfinite(m)) { set_rn(); return -30; }
        double hi = ru_add(m, add_val);
        double lo = rd_add(m, add_val);
        double mid = ru_add(lo, ru_mul(0.5, ru_sub(hi, lo)));
        double e1 = ru_sub(hi, mid);
        double e2 = ru_sub(mid, lo);
        double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
        e = -fabs(e);
#endif
        if (!isfinite(mid) || !isfinite(e)) { set_rn(); return -30; }
        M[idx] = mid;
        if (e > max_e) max_e = e;
#if defined(MUTANT_ENVELOPE_SIGN)
        if (i == 0 || e < max_e) max_e = e;
#endif
    }
    set_rn();
    if (out_max_err) *out_max_err = max_e;
    return 0;
}

int pipe_rump_symmetrize_inplace_err(int n, double *M, int ldm, double *out_frob_err) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !M || ldm < n) return -1;

    double total_sq = 0.0;
    int bad = 0;
    #pragma omp parallel if ((size_t)n * (size_t)n >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc_sq = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            if (loc_bad) continue;
            double *row_i = M + (size_t)i * (size_t)ldm;
            for (int j = 0; j <= i; j++) {
                double a = row_i[j];
                double b = M[(size_t)j * (size_t)ldm + (size_t)i];
                if (!isfinite(a) || !isfinite(b)) { loc_bad = 1; break; }
                double s_lo = rd_add(a, b);
                double s_hi = ru_add(a, b);
                double h_lo = rd_mul(0.5, s_lo);
                double h_hi = ru_mul(0.5, s_hi);
                double mid = ru_add(h_lo, ru_mul(0.5, ru_sub(h_hi, h_lo)));
                double e1 = ru_sub(h_hi, mid);
                double e2 = ru_sub(mid, h_lo);
                double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
                e = -fabs(e);
#endif
                row_i[j] = mid;
                M[(size_t)j * (size_t)ldm + (size_t)i] = mid;
                double e2sq = ru_mul(e, e);
                loc_sq = ru_add(loc_sq, (i == j) ? e2sq : ru_mul(2.0, e2sq));
            }
            if (!isfinite(loc_sq)) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                set_ru();
                total_sq = ru_add(total_sq, loc_sq);
                set_rn();
            }
        }
    }
    if (bad || !isfinite(total_sq)) return -30;
    set_ru();
    double res = ru_sqrt(total_sq);
    set_rn();
    if (!isfinite(res)) return -30;
    if (out_frob_err) *out_frob_err = res;
    return 0;
}

int pipe_rump_sub_scaled_add_diag_inplace_err(
    int n, double *M, double tau, const double *G, double diag_add, double *out_frob_err
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n <= 0 || !M || !G || !isfinite(tau) || !isfinite(diag_add)) return -1;

    double total_sq = 0.0;
    int bad = 0;
    #pragma omp parallel if ((size_t)n * (size_t)n >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc_sq = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            if (loc_bad) continue;
            double *mrow = M + (size_t)i * (size_t)n;
            const double *grow = G + (size_t)i * (size_t)n;
            for (int j = 0; j <= i; j++) {
                double m = mrow[j];
                double g = grow[j];
                if (!isfinite(m) || !isfinite(g)) { loc_bad = 1; break; }
                double tg_lo = rd_mul(tau, g);
                double tg_hi = ru_mul(tau, g);
                double r_lo = rd_sub(m, tg_hi);
                double r_hi = ru_sub(m, tg_lo);
                if (i == j) {
                    r_lo = rd_add(r_lo, diag_add);
                    r_hi = ru_add(r_hi, diag_add);
                }
                double mid = ru_add(r_lo, ru_mul(0.5, ru_sub(r_hi, r_lo)));
                double e1 = ru_sub(r_hi, mid);
                double e2 = ru_sub(mid, r_lo);
                double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
                e = -fabs(e);
#endif
                mrow[j] = mid;
                M[(size_t)j * (size_t)n + (size_t)i] = mid;
                double e2sq = ru_mul(e, e);
                loc_sq = ru_add(loc_sq, (i == j) ? e2sq : ru_mul(2.0, e2sq));
            }
            if (!isfinite(loc_sq)) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                set_ru();
                total_sq = ru_add(total_sq, loc_sq);
                set_rn();
            }
        }
    }
    if (bad || !isfinite(total_sq)) return -30;
    set_ru();
    double res = ru_sqrt(total_sq);
    set_rn();
    if (!isfinite(res)) return -30;
    if (out_frob_err) *out_frob_err = res;
    return 0;
}

int pipe_rump_form_D_off_with_err(
    int n_col, int nc_aug, double tau,
    const double *L_col_c_mid, const double *X_mid,
    double *D_off_mid, double *out_frob_err
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n_col <= 0 || nc_aug <= 0 || !L_col_c_mid || !X_mid || !D_off_mid || !isfinite(tau)) return -1;

    double total_sq = 0.0;
    int bad = 0;
    #pragma omp parallel if ((size_t)n_col * (size_t)nc_aug >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        double loc_sq = 0.0;
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (int i = 0; i < n_col; i++) {
            if (loc_bad) continue;
            const double *lrow = L_col_c_mid + (size_t)i * (size_t)nc_aug;
            double *drow = D_off_mid + (size_t)i * (size_t)nc_aug;
            for (int j = 0; j < nc_aug; j++) {
                double a = lrow[j];
                double b = X_mid[(size_t)j * (size_t)n_col + (size_t)i];
                if (!isfinite(a) || !isfinite(b)) { loc_bad = 1; break; }
                double tb_lo = rd_mul(tau, b);
                double tb_hi = ru_mul(tau, b);
                double s_lo = rd_add(a, tb_lo);
                double s_hi = ru_add(a, tb_hi);
                double d_lo = -s_hi;
                double d_hi = -s_lo;
                double d_mid = ru_add(d_lo, ru_mul(0.5, ru_sub(d_hi, d_lo)));
                double e1 = ru_sub(d_hi, d_mid);
                double e2 = ru_sub(d_mid, d_lo);
                double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
                e = -fabs(e);
#endif
                drow[j] = d_mid;
                loc_sq = ru_add(loc_sq, ru_mul(e, e));
            }
            if (!isfinite(loc_sq)) loc_bad = 1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        } else {
            #pragma omp critical
            {
                set_ru();
                total_sq = ru_add(total_sq, loc_sq);
                set_rn();
            }
        }
    }
    if (bad || !isfinite(total_sq)) return -30;
    set_ru();
    double res = ru_sqrt(total_sq);
    set_rn();
    if (!isfinite(res)) return -30;
    if (out_frob_err) *out_frob_err = res;
    return 0;
}

int pipe_rump_cap_sq_accum_lo(
    int n_rows, int n_cols, int trans,
    const double *M_mid, const double *M_rad, int ldm,
    const int32_t *row_grp_id, int n_grps,
    double *cap_sq_lo
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (n_rows < 0 || n_cols < 0 || n_grps <= 0) return -1;
    if (n_rows == 0 || n_cols == 0) return 0;
    if (!M_mid || !row_grp_id || !cap_sq_lo) return -1;
    if (ldm < (trans ? n_rows : n_cols)) return -1;

    for (int r = 0; r < n_rows; r++) {
        if (row_grp_id[r] >= n_grps) return -1;
    }

    int bad = 0;
    #pragma omp parallel if ((size_t)n_rows * (size_t)n_cols >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        /* Parallelize over columns c so cap_sq_lo[gid * n_cols + c] has zero race. */
        #pragma omp for schedule(static)
        for (int c = 0; c < n_cols; c++) {
            if (loc_bad) continue;
            for (int r = 0; r < n_rows; r++) {
                int gid = (int)row_grp_id[r];
                if (gid < 0) continue;
                size_t idx = trans ? ((size_t)c * (size_t)ldm + (size_t)r)
                                   : ((size_t)r * (size_t)ldm + (size_t)c);
                double vm = M_mid[idx];
                double vr = M_rad ? M_rad[idx] : 0.0;
                if (!isfinite(vm) || !valid_rad(vr)) { loc_bad = 1; break; }
                double mag = rd_sub(fabs(vm), vr);
                if (mag > 0.0) {
                    double sq = rd_mul(mag, mag);
                    size_t dst = (size_t)gid * (size_t)n_cols + (size_t)c;
                    double nxt = rd_add(cap_sq_lo[dst], sq);
                    if (!isfinite(nxt)) { loc_bad = 1; break; }
                    cap_sq_lo[dst] = nxt;
                }
            }
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        }
    }
    return bad ? -30 : 0;
}

int pipe_rump_cap_rows_accum_lo(
    int K_s, int n_cols,
    const double *Cm, const double *Cr, int ldc,
    double *cap_rows_lo
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (K_s < 0 || n_cols < 0 || ldc < n_cols) return -1;
    if (K_s == 0 || n_cols == 0) return 0;
    if (!Cm || !cap_rows_lo) return -1;

    int bad = 0;
    #pragma omp parallel if ((size_t)K_s * (size_t)n_cols >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (int a = 0; a < K_s; a++) {
            if (loc_bad) continue;
            const double *cmr = Cm + (size_t)a * (size_t)ldc;
            const double *crr = Cr ? (Cr + (size_t)a * (size_t)ldc) : NULL;
            double acc = cap_rows_lo[a];
            if (!isfinite(acc)) { loc_bad = 1; continue; }
            for (int j = 0; j < n_cols; j++) {
                double vm = cmr[j];
                double vr = crr ? crr[j] : 0.0;
                if (!isfinite(vm) || !valid_rad(vr)) { loc_bad = 1; break; }
                double mag = rd_sub(fabs(vm), vr);
                if (mag > 0.0) {
                    acc = rd_add(acc, rd_mul(mag, mag));
                    if (!isfinite(acc)) { loc_bad = 1; break; }
                }
            }
            cap_rows_lo[a] = acc;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            bad = 1;
        }
    }
    return bad ? -30 : 0;
}

/* ============================================================================
 * 6. Pipe-3D Shared Harmonic Forcing Kernel (Direct & Adjoint, Active Columns)
 * ============================================================================ */
static inline int bf_lookup_slot(int lm, int lk, int M_bf, int K_bf,
                                 const uint8_t *bf_present) {
    if (lm < -M_bf || lm > M_bf || lk < -K_bf || lk > K_bf) return -1;
    if ((lm % 3) != 0) return -1;
    int im = (lm + M_bf) / 3;
    int ik = lk + K_bf;
    int n_lk = 2 * K_bf + 1;
    int slot = im * n_lk + ik;
    return bf_present[slot] ? slot : -1;
}

static int col_is_reachable_mk(
    int mr, int kr, int mc, int kc,
    int M_bf, int K_bf, const uint8_t *bf_present
) {
    int n_orbs = 1;
    int osx[4] = {mc, 0, 0, 0};
    int osz[4] = {kc, 0, 0, 0};
    if (mc > 0) { osx[n_orbs] = -mc; osz[n_orbs] = kc; n_orbs++; }
    if (kc > 0) { osx[n_orbs] = -mc; osz[n_orbs] = -kc; n_orbs++; }
    if (mc > 0 && kc > 0) { osx[n_orbs] = mc; osz[n_orbs] = -kc; n_orbs++; }
    for (int o = 0; o < n_orbs; o++) {
        if (bf_lookup_slot(mr - osx[o], kr - osz[o], M_bf, K_bf, bf_present) >= 0) {
            return 1;
        }
    }
    return 0;
}

/* Compute (gp, gm, gz) on N_pts nodes for target harmonic (mr, kr) and column (cp0, cph),
 * assuming active PIPE_FE_UP thread rounding mode! */
static void eval_harmonic_forcing_col_ru(
    int mr, int kr, int adj, int N_pts, double alpha, double scale_ReP,
    int cp0, int cph,
    const int32_t *can_m, const int32_t *can_k, const double *can_s_ref,
    const double *col_can_grid, int col_stride_dbls,
    int M_bf, int K_bf, const uint8_t *bf_present, const double *bf_grid,
    double *gp_rm, double *gp_rr, double *gp_im, double *gp_ir,
    double *gm_rm, double *gm_rr, double *gm_im, double *gm_ir,
    double *gz_rm, double *gz_rr, double *gz_im, double *gz_ir
) {
    int m_c = (int)can_m[cp0];
    int k_c = (int)can_k[cp0];
    double s_c = can_s_ref[cp0];

    int osx[4], osz[4], oswp[4], odc[4];
    double osg[4];
    int n_orbs = 0;
    osx[n_orbs] = m_c;  osz[n_orbs] = k_c;  oswp[n_orbs] = 0; odc[n_orbs] = 0; osg[n_orbs] = 1.0; n_orbs++;
    if (m_c > 0) {
        osx[n_orbs] = -m_c; osz[n_orbs] = k_c;  oswp[n_orbs] = 1; odc[n_orbs] = 0; osg[n_orbs] = s_c; n_orbs++;
    }
    if (k_c > 0) {
        osx[n_orbs] = -m_c; osz[n_orbs] = -k_c; oswp[n_orbs] = 1; odc[n_orbs] = 1; osg[n_orbs] = 1.0; n_orbs++;
    }
    if (m_c > 0 && k_c > 0) {
        osx[n_orbs] = m_c;  osz[n_orbs] = -k_c; oswp[n_orbs] = 0; odc[n_orbs] = 1; osg[n_orbs] = s_c; n_orbs++;
    }

    const double *cg = col_can_grid + (size_t)cp0 * (size_t)col_stride_dbls;
    const size_t N = (size_t)N_pts;
    const double *up_rm = cg + 0 * N, *up_rr = cg + 1 * N, *up_im = cg + 2 * N, *up_ir = cg + 3 * N;
    const double *um_rm = cg + 4 * N, *um_rr = cg + 5 * N, *um_im = cg + 6 * N, *um_ir = cg + 7 * N;
    const double *uz_rm = cg + 8 * N, *uz_rr = cg + 9 * N, *uz_im = cg + 10 * N, *uz_ir = cg + 11 * N;
    const double *dup_rm = cg + 12 * N, *dup_rr = cg + 13 * N, *dup_im = cg + 14 * N, *dup_ir = cg + 15 * N;
    const double *dum_rm = cg + 16 * N, *dum_rr = cg + 17 * N, *dum_im = cg + 18 * N, *dum_ir = cg + 19 * N;
    const double *duz_rm = cg + 20 * N, *duz_rr = cg + 21 * N, *duz_im = cg + 22 * N, *duz_ir = cg + 23 * N;

    for (int q = 0; q < N_pts; q++) {
        /* Apply phase ph in {0, 1}: ph=1 multiplies complex values by +i = (-im, re). */
        double b_up_rm = cph ? -up_im[q] : up_rm[q];
        double b_up_rr = cph ?  up_ir[q] : up_rr[q];
        double b_up_im = cph ?  up_rm[q] : up_im[q];
        double b_up_ir = cph ?  up_rr[q] : up_ir[q];

        double b_um_rm = cph ? -um_im[q] : um_rm[q];
        double b_um_rr = cph ?  um_ir[q] : um_rr[q];
        double b_um_im = cph ?  um_rm[q] : um_im[q];
        double b_um_ir = cph ?  um_rr[q] : um_ir[q];

        double b_uz_rm = cph ? -uz_im[q] : uz_rm[q];
        double b_uz_rr = cph ?  uz_ir[q] : uz_rr[q];
        double b_uz_im = cph ?  uz_rm[q] : uz_im[q];
        double b_uz_ir = cph ?  uz_rr[q] : uz_ir[q];

        double b_dup_rm = cph ? -dup_im[q] : dup_rm[q];
        double b_dup_rr = cph ?  dup_ir[q] : dup_rr[q];
        double b_dup_im = cph ?  dup_rm[q] : dup_im[q];
        double b_dup_ir = cph ?  dup_rr[q] : dup_ir[q];

        double b_dum_rm = cph ? -dum_im[q] : dum_rm[q];
        double b_dum_rr = cph ?  dum_ir[q] : dum_rr[q];
        double b_dum_im = cph ?  dum_rm[q] : dum_im[q];
        double b_dum_ir = cph ?  dum_rr[q] : dum_ir[q];

        double b_duz_rm = cph ? -duz_im[q] : duz_rm[q];
        double b_duz_rr = cph ?  duz_ir[q] : duz_rr[q];
        double b_duz_im = cph ?  duz_rm[q] : duz_im[q];
        double b_duz_ir = cph ?  duz_rr[q] : duz_ir[q];

        double fp_rm = 0.0, fp_rr = 0.0, fp_im = 0.0, fp_ir = 0.0;
        double fm_rm = 0.0, fm_rr = 0.0, fm_im = 0.0, fm_ir = 0.0;
        double fz_rm = 0.0, fz_rr = 0.0, fz_im = 0.0, fz_ir = 0.0;

        for (int o = 0; o < n_orbs; o++) {
            int sm = osx[o], sk = osz[o];
            int slot = bf_lookup_slot(mr - sm, kr - sk, M_bf, K_bf, bf_present);
            if (slot < 0) continue;

            int swp = oswp[o];
            double sg_r = osg[o];
            double sg_i = odc[o] ? -osg[o] : osg[o];

            double vp_rm = sg_r * (swp ? b_um_rm : b_up_rm), vp_rr = swp ? b_um_rr : b_up_rr;
            double vp_im = sg_i * (swp ? b_um_im : b_up_im), vp_ir = swp ? b_um_ir : b_up_ir;
            double vm_rm = sg_r * (swp ? b_up_rm : b_um_rm), vm_rr = swp ? b_up_rr : b_um_rr;
            double vm_im = sg_i * (swp ? b_up_im : b_um_im), vm_ir = swp ? b_up_ir : b_um_ir;
            double vz_rm = sg_r * b_uz_rm,                   vz_rr = b_uz_rr;
            double vz_im = sg_i * b_uz_im,                   vz_ir = b_uz_ir;

            double dvp_rm = sg_r * (swp ? b_dum_rm : b_dup_rm), dvp_rr = swp ? b_dum_rr : b_dup_rr;
            double dvp_im = sg_i * (swp ? b_dum_im : b_dup_im), dvp_ir = swp ? b_dum_ir : b_dup_ir;
            double dvm_rm = sg_r * (swp ? b_dup_rm : b_dum_rm), dvm_rr = swp ? b_dup_rr : b_dum_rr;
            double dvm_im = sg_i * (swp ? b_dup_im : b_dum_im), dvm_ir = swp ? b_dup_ir : b_dum_ir;
            double dvz_rm = sg_r * b_duz_rm,                    dvz_rr = b_duz_rr;
            double dvz_im = sg_i * b_duz_im,                    dvz_ir = b_duz_ir;

            double kap_m, kap_r;
            mr_mul(alpha, 0.0, (double)sk, 0.0, &kap_m, &kap_r);

            double dtp_rm, dtp_rr, dtp_im, dtp_ir;
            double dtm_rm, dtm_rr, dtm_im, dtm_ir;
            double dtz_rm, dtz_rr, dtz_im, dtz_ir;
            mr_mul((double)(-(sm + 1)), 0.0, vp_im, vp_ir, &dtp_rm, &dtp_rr);
            mr_mul((double)(sm + 1),    0.0, vp_rm, vp_rr, &dtp_im, &dtp_ir);
            mr_mul((double)(-(sm - 1)), 0.0, vm_im, vm_ir, &dtm_rm, &dtm_rr);
            mr_mul((double)(sm - 1),    0.0, vm_rm, vm_rr, &dtm_im, &dtm_ir);
            mr_mul((double)(-sm),       0.0, vz_im, vz_ir, &dtz_rm, &dtz_rr);
            mr_mul((double)(sm),        0.0, vz_rm, vz_rr, &dtz_im, &dtz_ir);

            double dzp_rm, dzp_rr, dzp_im, dzp_ir;
            double dzm_rm, dzm_rr, dzm_im, dzm_ir;
            double dzz_rm, dzz_rr, dzz_im, dzz_ir;
            mr_mul(-kap_m, kap_r, vp_im, vp_ir, &dzp_rm, &dzp_rr);
            mr_mul( kap_m, kap_r, vp_rm, vp_rr, &dzp_im, &dzp_ir);
            mr_mul(-kap_m, kap_r, vm_im, vm_ir, &dzm_rm, &dzm_rr);
            mr_mul( kap_m, kap_r, vm_rm, vm_rr, &dzm_im, &dzm_ir);
            mr_mul(-kap_m, kap_r, vz_im, vz_ir, &dzz_rm, &dzz_rr);
            mr_mul( kap_m, kap_r, vz_rm, vz_rr, &dzz_im, &dzz_ir);

            const double *bf = bf_grid + (size_t)slot * 48ULL * N;
            #define BF(fi) bf[(4*(fi)+0)*N + (size_t)q], bf[(4*(fi)+1)*N + (size_t)q], bf[(4*(fi)+2)*N + (size_t)q], bf[(4*(fi)+3)*N + (size_t)q]

            double ap_rm = 0.0, ap_rr = 0.0, ap_im = 0.0, ap_ir = 0.0;
            double am_rm = 0.0, am_rr = 0.0, am_im = 0.0, am_ir = 0.0;
            double az_rm = 0.0, az_rr = 0.0, az_im = 0.0, az_ir = 0.0;

            mr_cmac(BF(0), dvp_rm, dvp_rr, dvp_im, dvp_ir, &ap_rm, &ap_rr, &ap_im, &ap_ir);
            mr_cmac(BF(1), dtp_rm, dtp_rr, dtp_im, dtp_ir, &ap_rm, &ap_rr, &ap_im, &ap_ir);
            mr_cmac(BF(2), dzp_rm, dzp_rr, dzp_im, dzp_ir, &ap_rm, &ap_rr, &ap_im, &ap_ir);

            mr_cmac(BF(0), dvm_rm, dvm_rr, dvm_im, dvm_ir, &am_rm, &am_rr, &am_im, &am_ir);
            mr_cmac(BF(1), dtm_rm, dtm_rr, dtm_im, dtm_ir, &am_rm, &am_rr, &am_im, &am_ir);
            mr_cmac(BF(2), dzm_rm, dzm_rr, dzm_im, dzm_ir, &am_rm, &am_rr, &am_im, &am_ir);

            mr_cmac(BF(0), dvz_rm, dvz_rr, dvz_im, dvz_ir, &az_rm, &az_rr, &az_im, &az_ir);
            mr_cmac(BF(1), dtz_rm, dtz_rr, dtz_im, dtz_ir, &az_rm, &az_rr, &az_im, &az_ir);
            mr_cmac(BF(2), dzz_rm, dzz_rr, dzz_im, dzz_ir, &az_rm, &az_rr, &az_im, &az_ir);

            if (adj == 0) {
                double s_rm, s_rr, s_im, s_ir, d_rm, d_rr, d_im, d_ir;
                mr_add(vp_rm, vp_rr, vm_rm, vm_rr, &s_rm, &s_rr);
                mr_add(vp_im, vp_ir, vm_im, vm_ir, &s_im, &s_ir);
                mr_sub(vp_rm, vp_rr, vm_rm, vm_rr, &d_rm, &d_rr);
                mr_sub(vp_im, vp_ir, vm_im, vm_ir, &d_im, &d_ir);

                double vr_rm, vr_rr, vr_im, vr_ir;
                double vth_rm, vth_rr, vth_im, vth_ir;
                mr_mul(0.5, 0.0, s_rm, s_rr, &vr_rm, &vr_rr);
                mr_mul(0.5, 0.0, s_im, s_ir, &vr_im, &vr_ir);
                mr_mul( 0.5, 0.0, d_im, d_ir, &vth_rm, &vth_rr);
                mr_mul(-0.5, 0.0, d_rm, d_rr, &vth_im, &vth_ir);

                mr_cmac(BF(3),  vr_rm,  vr_rr,  vr_im,  vr_ir,  &ap_rm, &ap_rr, &ap_im, &ap_ir);
                mr_cmac(BF(4),  vth_rm, vth_rr, vth_im, vth_ir, &ap_rm, &ap_rr, &ap_im, &ap_ir);
                mr_cmac(BF(5),  vz_rm,  vz_rr,  vz_im,  vz_ir,  &ap_rm, &ap_rr, &ap_im, &ap_ir);

                mr_cmac(BF(6),  vr_rm,  vr_rr,  vr_im,  vr_ir,  &am_rm, &am_rr, &am_im, &am_ir);
                mr_cmac(BF(7),  vth_rm, vth_rr, vth_im, vth_ir, &am_rm, &am_rr, &am_im, &am_ir);
                mr_cmac(BF(8),  vz_rm,  vz_rr,  vz_im,  vz_ir,  &am_rm, &am_rr, &am_im, &am_ir);

                mr_cmac(BF(9),  vr_rm,  vr_rr,  vr_im,  vr_ir,  &az_rm, &az_rr, &az_im, &az_ir);
                mr_cmac(BF(10), vth_rm, vth_rr, vth_im, vth_ir, &az_rm, &az_rr, &az_im, &az_ir);
                mr_cmac(BF(11), vz_rm,  vz_rr,  vz_im,  vz_ir,  &az_rm, &az_rr, &az_im, &az_ir);

                mr_add(fp_rm, fp_rr, ap_rm, ap_rr, &fp_rm, &fp_rr);
                mr_add(fp_im, fp_ir, ap_im, ap_ir, &fp_im, &fp_ir);
                mr_add(fm_rm, fm_rr, am_rm, am_rr, &fm_rm, &fm_rr);
                mr_add(fm_im, fm_ir, am_im, am_ir, &fm_im, &fm_ir);
                mr_add(fz_rm, fz_rr, az_rm, az_rr, &fz_rm, &fz_rr);
                mr_add(fz_im, fz_ir, az_im, az_ir, &fz_im, &fz_ir);
            } else {
                double gtr_rm = 0.0, gtr_rr = 0.0, gtr_im = 0.0, gtr_ir = 0.0;
                double gtt_rm = 0.0, gtt_rr = 0.0, gtt_im = 0.0, gtt_ir = 0.0;
                double gtz_rm = 0.0, gtz_rr = 0.0, gtz_im = 0.0, gtz_ir = 0.0;

                mr_cmac(BF(6), vp_rm, vp_rr, vp_im, vp_ir, &gtr_rm, &gtr_rr, &gtr_im, &gtr_ir);
                mr_cmac(BF(3), vm_rm, vm_rr, vm_im, vm_ir, &gtr_rm, &gtr_rr, &gtr_im, &gtr_ir);
                mr_mul(0.5, 0.0, gtr_rm, gtr_rr, &gtr_rm, &gtr_rr);
                mr_mul(0.5, 0.0, gtr_im, gtr_ir, &gtr_im, &gtr_ir);
                mr_cmac(BF(9), vz_rm, vz_rr, vz_im, vz_ir, &gtr_rm, &gtr_rr, &gtr_im, &gtr_ir);

                mr_cmac(BF(7), vp_rm, vp_rr, vp_im, vp_ir, &gtt_rm, &gtt_rr, &gtt_im, &gtt_ir);
                mr_cmac(BF(4), vm_rm, vm_rr, vm_im, vm_ir, &gtt_rm, &gtt_rr, &gtt_im, &gtt_ir);
                mr_mul(0.5, 0.0, gtt_rm, gtt_rr, &gtt_rm, &gtt_rr);
                mr_mul(0.5, 0.0, gtt_im, gtt_ir, &gtt_im, &gtt_ir);
                mr_cmac(BF(10), vz_rm, vz_rr, vz_im, vz_ir, &gtt_rm, &gtt_rr, &gtt_im, &gtt_ir);

                mr_cmac(BF(8), vp_rm, vp_rr, vp_im, vp_ir, &gtz_rm, &gtz_rr, &gtz_im, &gtz_ir);
                mr_cmac(BF(5), vm_rm, vm_rr, vm_im, vm_ir, &gtz_rm, &gtz_rr, &gtz_im, &gtz_ir);
                mr_mul(0.5, 0.0, gtz_rm, gtz_rr, &gtz_rm, &gtz_rr);
                mr_mul(0.5, 0.0, gtz_im, gtz_ir, &gtz_im, &gtz_ir);
                mr_cmac(BF(11), vz_rm, vz_rr, vz_im, vz_ir, &gtz_rm, &gtz_rr, &gtz_im, &gtz_ir);

                /* igt = i * gtt = (-gtt_im, +gtt_re) */
                double sp_rm, sp_rr, sp_im, sp_ir;
                double sm_rm, sm_rr, sm_im, sm_ir;
                mr_add(gtr_rm, gtr_rr, -gtt_im, gtt_ir, &sp_rm, &sp_rr);
                mr_add(gtr_im, gtr_ir,  gtt_rm, gtt_rr, &sp_im, &sp_ir);
                mr_sub(gtr_rm, gtr_rr, -gtt_im, gtt_ir, &sm_rm, &sm_rr);
                mr_sub(gtr_im, gtr_ir,  gtt_rm, gtt_rr, &sm_im, &sm_ir);

                double op_rm, op_rr, op_im, op_ir;
                double om_rm, om_rr, om_im, om_ir;
                double oz_rm, oz_rr, oz_im, oz_ir;
                mr_sub(sp_rm, sp_rr, ap_rm, ap_rr, &op_rm, &op_rr);
                mr_sub(sp_im, sp_ir, ap_im, ap_ir, &op_im, &op_ir);
                mr_sub(sm_rm, sm_rr, am_rm, am_rr, &om_rm, &om_rr);
                mr_sub(sm_im, sm_ir, am_im, am_ir, &om_im, &om_ir);
                mr_sub(gtz_rm, gtz_rr, az_rm, az_rr, &oz_rm, &oz_rr);
                mr_sub(gtz_im, gtz_ir, az_im, az_ir, &oz_im, &oz_ir);

                mr_add(fp_rm, fp_rr, op_rm, op_rr, &fp_rm, &fp_rr);
                mr_add(fp_im, fp_ir, op_im, op_ir, &fp_im, &fp_ir);
                mr_add(fm_rm, fm_rr, om_rm, om_rr, &fm_rm, &fm_rr);
                mr_add(fm_im, fm_ir, om_im, om_ir, &fm_im, &fm_ir);
                mr_add(fz_rm, fz_rr, oz_rm, oz_rr, &fz_rm, &fz_rr);
                mr_add(fz_im, fz_ir, oz_im, oz_ir, &fz_im, &fz_ir);
            }
            #undef BF
        }

        if (scale_ReP != 1.0) {
            mr_mul(scale_ReP, 0.0, fp_rm, fp_rr, &fp_rm, &fp_rr);
            mr_mul(scale_ReP, 0.0, fp_im, fp_ir, &fp_im, &fp_ir);
            mr_mul(scale_ReP, 0.0, fm_rm, fm_rr, &fm_rm, &fm_rr);
            mr_mul(scale_ReP, 0.0, fm_im, fm_ir, &fm_im, &fm_ir);
            mr_mul(scale_ReP, 0.0, fz_rm, fz_rr, &fz_rm, &fz_rr);
            mr_mul(scale_ReP, 0.0, fz_im, fz_ir, &fz_im, &fz_ir);
        }

        gp_rm[q] = fp_rm; gp_rr[q] = fp_rr; gp_im[q] = fp_im; gp_ir[q] = fp_ir;
        gm_rm[q] = fm_rm; gm_rr[q] = fm_rr; gm_im[q] = fm_im; gm_ir[q] = fm_ir;
        gz_rm[q] = fz_rm; gz_rr[q] = fz_rr; gz_im[q] = fz_im; gz_ir[q] = fz_ir;
    }
}

/* ============================================================================
 * 7. Pipe-3D C/OpenMP Jacobian Block Assembler
 * ============================================================================ */
typedef struct {
    int32_t mr;
    int32_t kr;
    int32_t r_glob;
} row_sort_rec_t;

static int cmp_row_sort_rec(const void *a, const void *b) {
    const row_sort_rec_t *x = (const row_sort_rec_t *)a;
    const row_sort_rec_t *y = (const row_sort_rec_t *)b;
    if (x->mr != y->mr) return (x->mr < y->mr) ? -1 : 1;
    if (x->kr != y->kr) return (x->kr < y->kr) ? -1 : 1;
    return (x->r_glob < y->r_glob) ? -1 : (x->r_glob > y->r_glob ? 1 : 0);
}

static int validate_canonical_table(
    int n_can, const int32_t *can_m, const int32_t *can_k,
    const double *can_morb, const double *can_s_ref
) {
    for (int p = 0; p < n_can; p++) {
        int m = (int)can_m[p], k = (int)can_k[p];
        if (m < 0 || (m % 3) != 0 || k < 0) return -1;
        if (can_morb) {
            double exp_morb = (m == 0 ? 1.0 : 2.0) * (k == 0 ? 1.0 : 2.0);
            if (!isfinite(can_morb[p]) || can_morb[p] != exp_morb) return -1;
        }
        if (can_s_ref) {
            double exp_s = ((k & 1) == 0) ? 1.0 : -1.0;
            if (!isfinite(can_s_ref[p]) || can_s_ref[p] != exp_s) return -1;
        }
    }
    return 0;
}

int pipe_rump_assemble_jac_block(
    int adj,
    int N_q,
    double alpha,
    double Re_P,
    double quad_err_entry_hi,
    const double *wq_mid,
    const double *wq_rad,
    int n_can,
    const int32_t *can_m,
    const int32_t *can_k,
    const double *can_morb,
    const double *can_s_ref,
    int n_vel_rows,
    const int32_t *row_p0_idx,
    const int32_t *row_ph,
    const double *row_can_grid,
    int row_stride_dbls,
    int n_vel_cols,
    const int32_t *col_p0_idx,
    const int32_t *col_ph,
    const double *col_can_grid,
    int col_stride_dbls,
    int M_bf,
    int K_bf,
    const uint8_t *bf_present,
    const double *bf_grid,
    int add_diag_flag,
    int diag_col_offset,
    int has_pin_row,
    int pin_c_loc,
    int has_ws_col,
    const double *ws_col_mid,
    const double *ws_col_rad,
    int row_start,
    int row_end,
    double *out_mid,
    double *out_rad,
    int ld_out
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (N_q <= 0 || n_can <= 0 || n_vel_rows < 0 || n_vel_cols < 0 || M_bf < 0 || (M_bf % 3) != 0 || K_bf < 0) return -1;
    if (!wq_mid || !can_m || !can_k || !can_morb || !can_s_ref || !bf_present || !bf_grid || !out_mid || !out_rad) return -1;
    if (n_vel_rows > 0 && (!row_p0_idx || !row_ph || !row_can_grid || row_stride_dbls < 12 * N_q)) return -1;
    if (n_vel_cols > 0 && (!col_p0_idx || !col_ph || !col_can_grid || col_stride_dbls < 24 * N_q)) return -1;
    if (!isfinite(alpha) || !isfinite(Re_P) || !isfinite(quad_err_entry_hi) || !(quad_err_entry_hi >= 0.0)) return -1;
    if (has_ws_col && n_vel_rows > 0 && !ws_col_mid) return -1;

    int total_rows = n_vel_rows + (has_pin_row ? 1 : 0);
    int total_cols = n_vel_cols + (has_ws_col ? 1 : 0);
    if (row_start < 0 || row_end < row_start || row_end > total_rows || ld_out < total_cols) return -1;
    if (row_start == row_end || total_cols == 0) return 0;

    if (validate_canonical_table(n_can, can_m, can_k, can_morb, can_s_ref) != 0) return -1;
    for (int q = 0; q < N_q; q++) {
        if (!isfinite(wq_mid[q]) || (wq_rad && !valid_rad(wq_rad[q]))) return -30;
    }
    for (int r = 0; r < n_vel_rows; r++) {
        int p0 = (int)row_p0_idx[r], ph = (int)row_ph[r];
        if (p0 < 0 || p0 >= n_can || (ph != 0 && ph != 1)) return -1;
    }
    for (int c = 0; c < n_vel_cols; c++) {
        int p0 = (int)col_p0_idx[c], ph = (int)col_ph[c];
        if (p0 < 0 || p0 >= n_can || (ph != 0 && ph != 1)) return -1;
    }

    int n_slice = row_end - row_start;
    for (int i = 0; i < n_slice; i++) {
        memset(out_mid + (size_t)i * (size_t)ld_out, 0, (size_t)total_cols * sizeof(double));
        memset(out_rad + (size_t)i * (size_t)ld_out, 0, (size_t)total_cols * sizeof(double));
    }

    int vel_end = (row_end < n_vel_rows) ? row_end : n_vel_rows;
    int n_vel_slice = (vel_end > row_start) ? (vel_end - row_start) : 0;

    if (n_vel_slice > 0 && n_vel_cols > 0) {
        row_sort_rec_t *recs = (row_sort_rec_t *)malloc((size_t)n_vel_slice * sizeof(row_sort_rec_t));
        if (!recs) return -20;
        for (int i = 0; i < n_vel_slice; i++) {
            int rg = row_start + i;
            int p0 = (int)row_p0_idx[rg];
            recs[i].mr = can_m[p0];
            recs[i].kr = can_k[p0];
            recs[i].r_glob = rg;
        }
        qsort(recs, (size_t)n_vel_slice, sizeof(row_sort_rec_t), cmp_row_sort_rec);

        int max_rg = 0;
        for (int i = 0; i < n_vel_slice; ) {
            int j = i + 1;
            while (j < n_vel_slice && recs[j].mr == recs[i].mr && recs[j].kr == recs[i].kr) j++;
            if (j - i > max_rg) max_rg = j - i;
            i = j;
        }

        const int K_dot = 6 * N_q;
        const int CB = (n_vel_cols > 1024) ? 1024 : n_vel_cols;
        double *U_mid = (double *)malloc((size_t)max_rg * (size_t)K_dot * sizeof(double));
        double *U_rad = (double *)malloc((size_t)max_rg * (size_t)K_dot * sizeof(double));
        double *G_mid = (double *)malloc((size_t)K_dot * (size_t)CB * sizeof(double));
        double *G_rad = (double *)malloc((size_t)K_dot * (size_t)CB * sizeof(double));
        double *B_mid = (double *)malloc((size_t)max_rg * (size_t)CB * sizeof(double));
        double *B_rad = (double *)malloc((size_t)max_rg * (size_t)CB * sizeof(double));
        int32_t *act_cols = (int32_t *)malloc((size_t)CB * sizeof(int32_t));
        if (!U_mid || !U_rad || !G_mid || !G_rad || !B_mid || !B_rad || !act_cols) {
            free(recs); free(U_mid); free(U_rad); free(G_mid); free(G_rad);
            free(B_mid); free(B_rad); free(act_cols);
            return -20;
        }

        int err_rc = 0;
        const size_t Nq_u = (size_t)N_q;
        for (int g_start = 0; g_start < n_vel_slice && err_rc == 0; ) {
            int mr = (int)recs[g_start].mr;
            int kr = (int)recs[g_start].kr;
            int g_end = g_start + 1;
            while (g_end < n_vel_slice && recs[g_end].mr == mr && recs[g_end].kr == kr) g_end++;
            int R_g = g_end - g_start;
            double morb_r = (mr == 0 && kr == 0) ? 1.0 : ((mr == 0 || kr == 0) ? 2.0 : 4.0);

            /* Pack U_mid/U_rad (R_g x 6*N_q) once for this (mr, kr) harmonic group. */
            int u_bad = 0;
            #pragma omp parallel if ((size_t)R_g * (size_t)K_dot >= 16384ULL)
            {
                int th_ok = (check_thread_ieee754_env() == 0);
                if (!th_ok) {
                    #pragma omp atomic write
                    u_bad = 1;
                }
                int loc_bad = !th_ok;
                #pragma omp for schedule(static)
                for (int ri = 0; ri < R_g; ri++) {
                    if (loc_bad) continue;
                    int rg = recs[g_start + ri].r_glob;
                    int rp0 = (int)row_p0_idx[rg];
                    int rph = (int)row_ph[rg];
                    const double *rgrid = row_can_grid + (size_t)rp0 * (size_t)row_stride_dbls;
                    double *um = U_mid + (size_t)ri * (size_t)K_dot;
                    double *ur = U_rad + (size_t)ri * (size_t)K_dot;
                    for (int comp = 0; comp < 3; comp++) {
                        const double *cm_rm = rgrid + (size_t)(4 * comp + 0) * Nq_u;
                        const double *cm_rr = rgrid + (size_t)(4 * comp + 1) * Nq_u;
                        const double *cm_im = rgrid + (size_t)(4 * comp + 2) * Nq_u;
                        const double *cm_ir = rgrid + (size_t)(4 * comp + 3) * Nq_u;
                        double *dm_re = um + (size_t)(2 * comp + 0) * Nq_u;
                        double *dm_im = um + (size_t)(2 * comp + 1) * Nq_u;
                        double *dr_re = ur + (size_t)(2 * comp + 0) * Nq_u;
                        double *dr_im = ur + (size_t)(2 * comp + 1) * Nq_u;
                        for (int q = 0; q < N_q; q++) {
                            double vre = rph ? -cm_im[q] : cm_rm[q];
                            double rre = rph ?  cm_ir[q] : cm_rr[q];
                            double vim = rph ?  cm_rm[q] : cm_im[q];
                            double rim = rph ?  cm_rr[q] : cm_ir[q];
                            if (!isfinite(vre) || !isfinite(vim) || !valid_rad(rre) || !valid_rad(rim)) {
                                loc_bad = 1;
                                break;
                            }
                            dm_re[q] = vre; dr_re[q] = rre;
                            dm_im[q] = vim; dr_im[q] = rim;
                        }
                        if (loc_bad) break;
                    }
                }
                if (loc_bad) {
                    #pragma omp atomic write
                    u_bad = 1;
                }
            }
            if (u_bad) { err_rc = -30; break; }

            for (int c0 = 0; c0 < n_vel_cols && err_rc == 0; c0 += CB) {
                int c_lim = (c0 + CB <= n_vel_cols) ? (c0 + CB) : n_vel_cols;
                int C_act = 0;
                for (int c = c0; c < c_lim; c++) {
                    int cp0 = (int)col_p0_idx[c];
                    if (col_is_reachable_mk(mr, kr, (int)can_m[cp0], (int)can_k[cp0],
                                            M_bf, K_bf, bf_present)) {
                        act_cols[C_act++] = c;
                    }
                }
                if (C_act == 0) continue;

                /* Build G_mid/G_rad (6*N_q x C_act) across active columns in parallel. */
                int g_bad = 0;
                #pragma omp parallel if ((size_t)C_act * (size_t)N_q >= 256ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        g_bad = 1;
                    }
                    double *buf = (double *)malloc(12 * Nq_u * sizeof(double));
                    if (!buf) th_ok = 0;
                    if (th_ok) set_ru();
                    int loc_bad = !th_ok;

                    #pragma omp for schedule(static)
                    for (int aj = 0; aj < C_act; aj++) {
                        if (loc_bad) continue;
                        int c = act_cols[aj];
                        int cp0 = (int)col_p0_idx[c];
                        int cph = (int)col_ph[c];
                        double *gp_rm = buf +  0 * Nq_u, *gp_rr = buf +  1 * Nq_u;
                        double *gp_im = buf +  2 * Nq_u, *gp_ir = buf +  3 * Nq_u;
                        double *gm_rm = buf +  4 * Nq_u, *gm_rr = buf +  5 * Nq_u;
                        double *gm_im = buf +  6 * Nq_u, *gm_ir = buf +  7 * Nq_u;
                        double *gz_rm = buf +  8 * Nq_u, *gz_rr = buf +  9 * Nq_u;
                        double *gz_im = buf + 10 * Nq_u, *gz_ir = buf + 11 * Nq_u;

                        eval_harmonic_forcing_col_ru(
                            mr, kr, adj, N_q, alpha, 1.0,
                            cp0, cph, can_m, can_k, can_s_ref,
                            col_can_grid, col_stride_dbls,
                            M_bf, K_bf, bf_present, bf_grid,
                            gp_rm, gp_rr, gp_im, gp_ir,
                            gm_rm, gm_rr, gm_im, gm_ir,
                            gz_rm, gz_rr, gz_im, gz_ir
                        );

                        double remorb_m, remorb_r;
                        mr_mul(Re_P, 0.0, morb_r, 0.0, &remorb_m, &remorb_r);

                        for (int q = 0; q < N_q; q++) {
                            double w_m = wq_mid[q], w_r = wq_rad ? wq_rad[q] : 0.0;
                            double wsc_m, wsc_r, wh_m, wh_r;
                            mr_mul(remorb_m, remorb_r, w_m, w_r, &wsc_m, &wsc_r);
                            mr_mul(wsc_m, wsc_r, 0.5, 0.0, &wh_m, &wh_r);

                            double v_m[6], v_r[6];
                            mr_mul(gp_rm[q], gp_rr[q], wh_m, wh_r, &v_m[0], &v_r[0]);
                            mr_mul(gp_im[q], gp_ir[q], wh_m, wh_r, &v_m[1], &v_r[1]);
                            mr_mul(gm_rm[q], gm_rr[q], wh_m, wh_r, &v_m[2], &v_r[2]);
                            mr_mul(gm_im[q], gm_ir[q], wh_m, wh_r, &v_m[3], &v_r[3]);
                            mr_mul(gz_rm[q], gz_rr[q], wsc_m, wsc_r, &v_m[4], &v_r[4]);
                            mr_mul(gz_im[q], gz_ir[q], wsc_m, wsc_r, &v_m[5], &v_r[5]);

                            for (int s = 0; s < 6; s++) {
                                if (!isfinite(v_m[s]) || !isfinite(v_r[s])) loc_bad = 1;
                                size_t dst = ((size_t)s * Nq_u + (size_t)q) * (size_t)C_act + (size_t)aj;
                                G_mid[dst] = v_m[s];
                                G_rad[dst] = v_r[s];
                            }
                        }
                    }
                    if (th_ok) set_rn();
                    free(buf);
                    if (loc_bad) {
                        #pragma omp atomic write
                        g_bad = 1;
                    }
                }
                if (g_bad) { err_rc = -30; break; }

                err_rc = pipe_rump_dgemm_mr(
                    0, 0, R_g, C_act, K_dot,
                    U_mid, U_rad, K_dot,
                    G_mid, G_rad, C_act,
                    B_mid, B_rad, C_act
                );
                if (err_rc != 0) break;

                /* Scatter B_mid/B_rad and apply outward quadrature error bound. */
                int sc_bad = 0;
                #pragma omp parallel if ((size_t)R_g * (size_t)C_act >= 16384ULL)
                {
                    int th_ok = (check_thread_ieee754_env() == 0);
                    if (!th_ok) {
                        #pragma omp atomic write
                        sc_bad = 1;
                    }
                    if (th_ok) set_ru();
                    int loc_bad = !th_ok;
                    #pragma omp for schedule(static)
                    for (int ri = 0; ri < R_g; ri++) {
                        if (loc_bad) continue;
                        int ri_loc = recs[g_start + ri].r_glob - row_start;
                        double *om = out_mid + (size_t)ri_loc * (size_t)ld_out;
                        double *orad = out_rad + (size_t)ri_loc * (size_t)ld_out;
                        const double *bm = B_mid + (size_t)ri * (size_t)C_act;
                        const double *br = B_rad + (size_t)ri * (size_t)C_act;
                        for (int aj = 0; aj < C_act; aj++) {
                            int c = act_cols[aj];
                            double mv = bm[aj];
                            double rv = br[aj];
                            if (quad_err_entry_hi > 0.0) {
                                rv = ru_add(rv, quad_err_entry_hi);
                            }
                            if (!isfinite(mv) || !isfinite(rv)) { loc_bad = 1; break; }
                            om[c] = mv;
                            orad[c] = rv;
                        }
                    }
                    if (th_ok) set_rn();
                    if (loc_bad) {
                        #pragma omp atomic write
                        sc_bad = 1;
                    }
                }
                if (sc_bad) { err_rc = -30; break; }
            }
            g_start = g_end;
        }

        free(recs); free(U_mid); free(U_rad); free(G_mid); free(G_rad);
        free(B_mid); free(B_rad); free(act_cols);
        if (err_rc != 0) return err_rc;
    }

    if (add_diag_flag && n_vel_slice > 0) {
        set_ru();
        for (int rg = row_start; rg < vel_end; rg++) {
            int cg = rg - diag_col_offset;
            if (cg >= 0 && cg < n_vel_cols) {
                size_t idx = (size_t)(rg - row_start) * (size_t)ld_out + (size_t)cg;
                double m_out, r_out;
                mr_add(out_mid[idx], out_rad[idx], 1.0, 0.0, &m_out, &r_out);
                if (!isfinite(m_out) || !isfinite(r_out)) { set_rn(); return -30; }
                out_mid[idx] = m_out;
                out_rad[idx] = r_out;
            }
        }
        set_rn();
    }

    if (has_ws_col && n_vel_slice > 0) {
        for (int rg = row_start; rg < vel_end; rg++) {
            double wm = ws_col_mid[rg];
            double wr = ws_col_rad ? ws_col_rad[rg] : 0.0;
            if (!isfinite(wm) || !valid_rad(wr)) return -30;
            size_t idx = (size_t)(rg - row_start) * (size_t)ld_out + (size_t)n_vel_cols;
            out_mid[idx] = wm;
            out_rad[idx] = wr;
        }
    }

    if (has_pin_row && row_start <= n_vel_rows && n_vel_rows < row_end) {
        if (pin_c_loc >= 0 && pin_c_loc < n_vel_cols) {
            size_t idx = (size_t)(n_vel_rows - row_start) * (size_t)ld_out + (size_t)pin_c_loc;
            out_mid[idx] = 1.0;
            out_rad[idx] = 0.0;
        }
    }
    return 0;
}

/* ============================================================================
 * 8. Pipe-3D Discretization-Free Continuous Cylindrical Far-Tail Kernel
 * ============================================================================ */
static int eval_svd_fartail_sector(
    int K_svd, int n_act, int M_g, int is_region_B,
    double morb_r, double delta_bess, double inv_lam_lb_hi,
    const int32_t *active_cols,
    const double *S_K, int ld_SK,
    const double *Q_up_mid, const double *Q_up_rad,
    const double *G_pm_mid, const double *G_pm_rad,
    const double *G_z_mid, const double *G_z_rad,
    const double *C_stacked_mid, const double *C_stacked_rad,
    const double *cap_S_lo,
    double *frob_S_far_sq
) {
    if (K_svd <= 0 || !S_K || !frob_S_far_sq || ld_SK <= 0) return -1;
    const int D3 = 3 * M_g;
    const int D6 = 6 * M_g;

    double *S_act  = (double *)malloc((size_t)K_svd * (size_t)n_act * sizeof(double));
    double *l1_act = (double *)malloc((size_t)K_svd * sizeof(double));
    double *Cs_m   = (double *)malloc((size_t)D6 * (size_t)K_svd * sizeof(double));
    double *Cs_r   = (double *)malloc((size_t)D6 * (size_t)K_svd * sizeof(double));
    double *Ys_m   = (double *)malloc((size_t)D6 * (size_t)K_svd * sizeof(double));
    double *Ys_r   = (double *)malloc((size_t)D6 * (size_t)K_svd * sizeof(double));
    if (!S_act || !l1_act || !Cs_m || !Cs_r || !Ys_m || !Ys_r) {
        free(S_act); free(l1_act); free(Cs_m); free(Cs_r); free(Ys_m); free(Ys_r);
        return -20;
    }

    int s_bad = 0;
    #pragma omp parallel if ((size_t)K_svd * (size_t)n_act >= 16384ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            s_bad = 1;
        }
        if (th_ok) set_ru();
        int loc_bad = !th_ok;
        #pragma omp for schedule(static)
        for (int a = 0; a < K_svd; a++) {
            if (loc_bad) continue;
            const double *srow = S_K + (size_t)a * (size_t)ld_SK;
            double *drow = S_act + (size_t)a * (size_t)n_act;
            double l1 = 0.0;
            for (int j = 0; j < n_act; j++) {
                double v = srow[active_cols[j]];
                if (!isfinite(v)) { loc_bad = 1; break; }
                drow[j] = v;
                l1 = ru_add(l1, fabs(v));
            }
            if (!isfinite(l1)) loc_bad = 1;
            l1_act[a] = l1;
        }
        if (th_ok) set_rn();
        if (loc_bad) {
            #pragma omp atomic write
            s_bad = 1;
        }
    }
    if (s_bad) {
        free(S_act); free(l1_act); free(Cs_m); free(Cs_r); free(Ys_m); free(Ys_r);
        return -30;
    }

    /* C_svd (6*M_g x K_svd) = C_stacked (6*M_g x n_act) * S_act^T (n_act x K_svd) */
    int rc = pipe_rump_dgemm_mr(
        0, 1, D6, K_svd, n_act,
        C_stacked_mid, C_stacked_rad, n_act,
        S_act, NULL, n_act,
        Cs_m, Cs_r, K_svd
    );
    if (rc == 0) {
        if (is_region_B) {
            rc = pipe_rump_dgemm_mr(
                0, 0, D3, K_svd, D3,
                Q_up_mid, Q_up_rad, D3,
                Cs_m, Cs_r, K_svd,
                Ys_m, Ys_r, K_svd
            );
            if (rc == 0) {
                rc = pipe_rump_dgemm_mr(
                    0, 0, D3, K_svd, D3,
                    Q_up_mid, Q_up_rad, D3,
                    Cs_m + (size_t)D3 * (size_t)K_svd, Cs_r + (size_t)D3 * (size_t)K_svd, K_svd,
                    Ys_m + (size_t)D3 * (size_t)K_svd, Ys_r + (size_t)D3 * (size_t)K_svd, K_svd
                );
            }
        } else {
            const double *Gm[3] = {G_pm_mid, G_pm_mid, G_z_mid};
            const double *Gr[3] = {G_pm_rad, G_pm_rad, G_z_rad};
            for (int part = 0; part < 2 && rc == 0; part++) {
                size_t poff = (size_t)part * (size_t)D3 * (size_t)K_svd;
                for (int comp = 0; comp < 3 && rc == 0; comp++) {
                    size_t coff = poff + (size_t)comp * (size_t)M_g * (size_t)K_svd;
                    rc = pipe_rump_dgemm_mr(
                        0, 0, M_g, K_svd, M_g,
                        Gm[comp], Gr[comp], M_g,
                        Cs_m + coff, Cs_r + coff, K_svd,
                        Ys_m + coff, Ys_r + coff, K_svd
                    );
                }
            }
        }
    }

    int err_rc = rc;
    if (err_rc == 0) {
        int q_bad = 0;
        int cap_bad = 0;
        #pragma omp parallel if ((size_t)K_svd * (size_t)D3 >= 16384ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                q_bad = 1;
            }
            if (th_ok) set_ru();
            int loc_qbad = !th_ok;
            int loc_cbad = 0;
            #pragma omp for schedule(static)
            for (int a = 0; a < K_svd; a++) {
                if (loc_qbad || loc_cbad) continue;
                double e_hi = 0.0;
                if (is_region_B) {
                    double q_sum = 0.0;
                    for (int part = 0; part < 2; part++) {
                        size_t poff = (size_t)part * (size_t)D3 * (size_t)K_svd;
                        for (int i = 0; i < D3; i++) {
                            size_t idx = poff + (size_t)i * (size_t)K_svd + (size_t)a;
                            double pm, pr;
                            mr_mul(Cs_m[idx], Cs_r[idx], Ys_m[idx], Ys_r[idx], &pm, &pr);
                            q_sum = ru_add(q_sum, ru_add(pm, pr));
                        }
                    }
                    e_hi = ru_mul(morb_r, q_sum);
                } else {
                    double e_comp[3] = {0.0, 0.0, 0.0};
                    for (int comp = 0; comp < 3; comp++) {
                        double ec = 0.0;
                        for (int part = 0; part < 2; part++) {
                            size_t coff = ((size_t)part * 3ULL + (size_t)comp) * (size_t)M_g * (size_t)K_svd;
                            for (int i = 0; i < M_g; i++) {
                                size_t idx = coff + (size_t)i * (size_t)K_svd + (size_t)a;
                                double pm, pr;
                                mr_mul(Cs_m[idx], Cs_r[idx], Ys_m[idx], Ys_r[idx], &pm, &pr);
                                ec = ru_add(ec, ru_add(pm, pr));
                            }
                        }
                        e_comp[comp] = ec;
                    }
                    double l2 = ru_add(ru_mul(0.5, ru_add(e_comp[0], e_comp[1])), e_comp[2]);
                    e_hi = ru_mul(ru_mul(morb_r, l2), inv_lam_lb_hi);
                }

                if (!isfinite(e_hi) || !(e_hi >= 0.0)) { loc_qbad = 1; continue; }
                double sq_e = (e_hi > 0.0) ? ru_sqrt(e_hi) : 0.0;
                double delta_a = ru_mul(l1_act[a], delta_bess);
                double bess_e = ru_add(sq_e, delta_a);
                double bess_sq = ru_mul(bess_e, bess_e);
                double cap_v = cap_S_lo ? cap_S_lo[a] : 0.0;
                if (!isfinite(bess_sq) || !isfinite(cap_v) || !(cap_v >= 0.0)) { loc_qbad = 1; continue; }
                double rem = ru_sub(bess_sq, cap_v);
                if (!isfinite(rem)) { loc_qbad = 1; continue; }
                if (rem < 0.0) { loc_cbad = 1; continue; }
                double nxt = ru_add(frob_S_far_sq[a], rem);
                if (!isfinite(nxt)) { loc_qbad = 1; continue; }
                frob_S_far_sq[a] = nxt;
            }
            if (th_ok) set_rn();
            if (loc_qbad) {
                #pragma omp atomic write
                q_bad = 1;
            }
            if (loc_cbad) {
                #pragma omp atomic write
                cap_bad = 1;
            }
        }
        if (q_bad) err_rc = -30;
        else if (cap_bad) err_rc = -32;
    }

    free(S_act); free(l1_act); free(Cs_m); free(Cs_r); free(Ys_m); free(Ys_r);
    return err_rc;
}

int pipe_rump_fartail_eval_sector(
    int mr,
    int kr,
    int adj,
    int N_cc,
    int M_g,
    double alpha,
    double Re_P,
    double delta_bess,
    int is_region_B,
    const double *T_pm_mid,
    const double *T_pm_rad,
    const double *T_z_mid,
    const double *T_z_rad,
    const double *Q_up_mid,
    const double *Q_up_rad,
    const double *G_pm_mid,
    const double *G_pm_rad,
    const double *G_z_mid,
    const double *G_z_rad,
    double inv_lam_lb_hi,
    int n_can,
    const int32_t *can_m,
    const int32_t *can_k,
    const double *can_s_ref,
    int n_vel_cols,
    const int32_t *col_p0_idx,
    const int32_t *col_ph,
    const double *col_can_grid,
    int col_stride_dbls,
    int M_bf,
    int K_bf,
    const uint8_t *bf_present,
    const double *bf_grid,
    int n_act,
    const int32_t *active_cols,
    const double *cap_col_lo,
    double *out_M_far_col,
    double *out_E_poly_hi,
    int K_svd,
    const double *S_KA,
    int ld_SKA,
    const double *cap_SA_lo,
    double *frob_SA_far_sq,
    const double *S_KW,
    int ld_SKW,
    const double *cap_SW_lo,
    double *frob_SW_far_sq
) {
    int env_rc = pipe_rump_check_ieee754_env();
    if (env_rc != 0) return env_rc;
    if (mr < 0 || (mr % 3) != 0 || kr < 0 || N_cc <= 0 || M_g <= 0 || M_g > N_cc) return -1;
    if (n_can <= 0 || n_vel_cols <= 0 || n_act < 0 || M_bf < 0 || (M_bf % 3) != 0 || K_bf < 0) return -1;
    if (!isfinite(alpha) || !isfinite(Re_P) || !isfinite(delta_bess) || !(delta_bess >= 0.0)) return -1;
    if (!T_pm_mid || !T_z_mid || !can_m || !can_k || !can_s_ref || !col_p0_idx || !col_ph || !col_can_grid) return -1;
    if (col_stride_dbls < 24 * N_cc || !bf_present || !bf_grid || !out_M_far_col) return -1;
    if (is_region_B && !Q_up_mid) return -1;
    if (!is_region_B && (!G_pm_mid || !G_z_mid || !isfinite(inv_lam_lb_hi) || !(inv_lam_lb_hi > 0.0))) return -1;
    if (validate_canonical_table(n_can, can_m, can_k, NULL, can_s_ref) != 0) return -1;

    memset(out_M_far_col, 0, (size_t)n_vel_cols * sizeof(double));
    if (out_E_poly_hi) memset(out_E_poly_hi, 0, (size_t)n_vel_cols * sizeof(double));
    if (n_act == 0) return 0;
    if (!active_cols) return -1;
    for (int j = 0; j < n_act; j++) {
        int c = (int)active_cols[j];
        if (c < 0 || c >= n_vel_cols) return -1;
        int p0 = (int)col_p0_idx[c], ph = (int)col_ph[c];
        if (p0 < 0 || p0 >= n_can || (ph != 0 && ph != 1)) return -1;
    }

    const int B2 = 2 * n_act;
    const int D3 = 3 * M_g;
    const size_t Ncc_u = (size_t)N_cc;
    const double morb_r = (mr == 0 && kr == 0) ? 1.0 : ((mr == 0 || kr == 0) ? 2.0 : 4.0);

    /* Nodal forcing arrays (3 * N_cc x 2*n_act) and Chebyshev coefficient arrays (3 * M_g x 2*n_act). */
    double *Gp_m = (double *)malloc(Ncc_u * (size_t)B2 * sizeof(double));
    double *Gp_r = (double *)malloc(Ncc_u * (size_t)B2 * sizeof(double));
    double *Gm_m = (double *)malloc(Ncc_u * (size_t)B2 * sizeof(double));
    double *Gm_r = (double *)malloc(Ncc_u * (size_t)B2 * sizeof(double));
    double *Gz_m = (double *)malloc(Ncc_u * (size_t)B2 * sizeof(double));
    double *Gz_r = (double *)malloc(Ncc_u * (size_t)B2 * sizeof(double));
    double *Ca_m = (double *)malloc((size_t)D3 * (size_t)B2 * sizeof(double));
    double *Ca_r = (double *)malloc((size_t)D3 * (size_t)B2 * sizeof(double));
    double *Ya_m = (double *)malloc((size_t)D3 * (size_t)B2 * sizeof(double));
    double *Ya_r = (double *)malloc((size_t)D3 * (size_t)B2 * sizeof(double));
    if (!Gp_m || !Gp_r || !Gm_m || !Gm_r || !Gz_m || !Gz_r || !Ca_m || !Ca_r || !Ya_m || !Ya_r) {
        free(Gp_m); free(Gp_r); free(Gm_m); free(Gm_r); free(Gz_m); free(Gz_r);
        free(Ca_m); free(Ca_r); free(Ya_m); free(Ya_r);
        return -20;
    }

    int err_rc = 0;
    int f_bad = 0;
    #pragma omp parallel if ((size_t)n_act * Ncc_u >= 256ULL)
    {
        int th_ok = (check_thread_ieee754_env() == 0);
        if (!th_ok) {
            #pragma omp atomic write
            f_bad = 1;
        }
        double *buf = (double *)malloc(12 * Ncc_u * sizeof(double));
        if (!buf) th_ok = 0;
        if (th_ok) set_ru();
        int loc_bad = !th_ok;

        #pragma omp for schedule(static)
        for (int aj = 0; aj < n_act; aj++) {
            if (loc_bad) continue;
            int c = (int)active_cols[aj];
            int cp0 = (int)col_p0_idx[c];
            int cph = (int)col_ph[c];
            double *gp_rm = buf +  0 * Ncc_u, *gp_rr = buf +  1 * Ncc_u;
            double *gp_im = buf +  2 * Ncc_u, *gp_ir = buf +  3 * Ncc_u;
            double *gm_rm = buf +  4 * Ncc_u, *gm_rr = buf +  5 * Ncc_u;
            double *gm_im = buf +  6 * Ncc_u, *gm_ir = buf +  7 * Ncc_u;
            double *gz_rm = buf +  8 * Ncc_u, *gz_rr = buf +  9 * Ncc_u;
            double *gz_im = buf + 10 * Ncc_u, *gz_ir = buf + 11 * Ncc_u;

            eval_harmonic_forcing_col_ru(
                mr, kr, adj, N_cc, alpha, Re_P,
                cp0, cph, can_m, can_k, can_s_ref,
                col_can_grid, col_stride_dbls,
                M_bf, K_bf, bf_present, bf_grid,
                gp_rm, gp_rr, gp_im, gp_ir,
                gm_rm, gm_rr, gm_im, gm_ir,
                gz_rm, gz_rr, gz_im, gz_ir
            );

            for (int q = 0; q < N_cc; q++) {
                size_t col_re = (size_t)q * (size_t)B2 + (size_t)aj;
                size_t col_im = col_re + (size_t)n_act;
                Gp_m[col_re] = gp_rm[q]; Gp_r[col_re] = gp_rr[q];
                Gp_m[col_im] = gp_im[q]; Gp_r[col_im] = gp_ir[q];
                Gm_m[col_re] = gm_rm[q]; Gm_r[col_re] = gm_rr[q];
                Gm_m[col_im] = gm_im[q]; Gm_r[col_im] = gm_ir[q];
                if (is_region_B && kr > 0) {
                    /* Scale g_z by -i = (im, -re) for real symmetric Region B Q_up! */
                    Gz_m[col_re] =  gz_im[q]; Gz_r[col_re] = gz_ir[q];
                    Gz_m[col_im] = -gz_rm[q]; Gz_r[col_im] = gz_rr[q];
                } else {
                    Gz_m[col_re] = gz_rm[q]; Gz_r[col_re] = gz_rr[q];
                    Gz_m[col_im] = gz_im[q]; Gz_r[col_im] = gz_ir[q];
                }
                if (!isfinite(Gp_m[col_re]) || !isfinite(Gp_m[col_im]) ||
                    !isfinite(Gm_m[col_re]) || !isfinite(Gm_m[col_im]) ||
                    !isfinite(Gz_m[col_re]) || !isfinite(Gz_m[col_im]) ||
                    !isfinite(Gp_r[col_re]) || !isfinite(Gp_r[col_im]) ||
                    !isfinite(Gm_r[col_re]) || !isfinite(Gm_r[col_im]) ||
                    !isfinite(Gz_r[col_re]) || !isfinite(Gz_r[col_im])) {
                    loc_bad = 1;
                }
            }
        }
        if (th_ok) set_rn();
        free(buf);
        if (loc_bad) {
            #pragma omp atomic write
            f_bad = 1;
        }
    }
    if (f_bad) err_rc = -30;

    /* Transform nodal forcing -> parity-Chebyshev coefficients Ca_m/Ca_r (3*M_g x 2*n_act). */
    const size_t blk_c = (size_t)M_g * (size_t)B2;
    double *Cp_m = Ca_m + 0 * blk_c, *Cp_r = Ca_r + 0 * blk_c;
    double *Cm_m = Ca_m + 1 * blk_c, *Cm_r = Ca_r + 1 * blk_c;
    double *Cz_m = Ca_m + 2 * blk_c, *Cz_r = Ca_r + 2 * blk_c;
    double *Yp_m = Ya_m + 0 * blk_c, *Yp_r = Ya_r + 0 * blk_c;
    double *Ym_m = Ya_m + 1 * blk_c, *Ym_r = Ya_r + 1 * blk_c;
    double *Yz_m = Ya_m + 2 * blk_c, *Yz_r = Ya_r + 2 * blk_c;

    if (err_rc == 0) {
        err_rc = pipe_rump_dgemm_mr(0, 0, M_g, B2, N_cc, T_pm_mid, T_pm_rad, N_cc, Gp_m, Gp_r, B2, Cp_m, Cp_r, B2);
    }
    if (err_rc == 0) {
        err_rc = pipe_rump_dgemm_mr(0, 0, M_g, B2, N_cc, T_pm_mid, T_pm_rad, N_cc, Gm_m, Gm_r, B2, Cm_m, Cm_r, B2);
    }
    if (err_rc == 0) {
        err_rc = pipe_rump_dgemm_mr(0, 0, M_g, B2, N_cc, T_z_mid,  T_z_rad,  N_cc, Gz_m, Gz_r, B2, Cz_m, Cz_r, B2);
    }
    free(Gp_m); free(Gp_r); free(Gm_m); free(Gm_r); free(Gz_m); free(Gz_r);

    /* Contract Chebyshev coefficients against Region B Q_up OR Region A Gram G_pm/G_z. */
    if (err_rc == 0) {
        if (is_region_B) {
            err_rc = pipe_rump_dgemm_mr(0, 0, D3, B2, D3, Q_up_mid, Q_up_rad, D3, Ca_m, Ca_r, B2, Ya_m, Ya_r, B2);
        } else {
            err_rc = pipe_rump_dgemm_mr(0, 0, M_g, B2, M_g, G_pm_mid, G_pm_rad, M_g, Cp_m, Cp_r, B2, Yp_m, Yp_r, B2);
            if (err_rc == 0) {
                err_rc = pipe_rump_dgemm_mr(0, 0, M_g, B2, M_g, G_pm_mid, G_pm_rad, M_g, Cm_m, Cm_r, B2, Ym_m, Ym_r, B2);
            }
            if (err_rc == 0) {
                err_rc = pipe_rump_dgemm_mr(0, 0, M_g, B2, M_g, G_z_mid,  G_z_rad,  M_g, Cz_m, Cz_r, B2, Yz_m, Yz_r, B2);
            }
        }
    }

    if (err_rc == 0) {
        int q_bad = 0, cap_bad = 0;
        #pragma omp parallel if ((size_t)n_act * (size_t)D3 >= 16384ULL)
        {
            int th_ok = (check_thread_ieee754_env() == 0);
            if (!th_ok) {
                #pragma omp atomic write
                q_bad = 1;
            }
            if (th_ok) set_ru();
            int loc_qbad = !th_ok;
            int loc_cbad = 0;
            #pragma omp for schedule(static)
            for (int aj = 0; aj < n_act; aj++) {
                if (loc_qbad || loc_cbad) continue;
                int c = (int)active_cols[aj];
                double e_hi = 0.0;
                if (is_region_B) {
                    double q_sum = 0.0;
                    for (int i = 0; i < D3; i++) {
                        size_t ir = (size_t)i * (size_t)B2 + (size_t)aj;
                        size_t ii = ir + (size_t)n_act;
                        double p1m, p1r, p2m, p2r;
                        mr_mul(Ca_m[ir], Ca_r[ir], Ya_m[ir], Ya_r[ir], &p1m, &p1r);
                        mr_mul(Ca_m[ii], Ca_r[ii], Ya_m[ii], Ya_r[ii], &p2m, &p2r);
                        q_sum = ru_add(q_sum, ru_add(ru_add(p1m, p1r), ru_add(p2m, p2r)));
                    }
                    e_hi = ru_mul(morb_r, q_sum);
                } else {
                    double ep = 0.0, em = 0.0, ez = 0.0;
                    for (int i = 0; i < M_g; i++) {
                        size_t ir = (size_t)i * (size_t)B2 + (size_t)aj;
                        size_t ii = ir + (size_t)n_act;
                        double p1m, p1r, p2m, p2r;
                        mr_mul(Cp_m[ir], Cp_r[ir], Yp_m[ir], Yp_r[ir], &p1m, &p1r);
                        mr_mul(Cp_m[ii], Cp_r[ii], Yp_m[ii], Yp_r[ii], &p2m, &p2r);
                        ep = ru_add(ep, ru_add(ru_add(p1m, p1r), ru_add(p2m, p2r)));

                        mr_mul(Cm_m[ir], Cm_r[ir], Ym_m[ir], Ym_r[ir], &p1m, &p1r);
                        mr_mul(Cm_m[ii], Cm_r[ii], Ym_m[ii], Ym_r[ii], &p2m, &p2r);
                        em = ru_add(em, ru_add(ru_add(p1m, p1r), ru_add(p2m, p2r)));

                        mr_mul(Cz_m[ir], Cz_r[ir], Yz_m[ir], Yz_r[ir], &p1m, &p1r);
                        mr_mul(Cz_m[ii], Cz_r[ii], Yz_m[ii], Yz_r[ii], &p2m, &p2r);
                        ez = ru_add(ez, ru_add(ru_add(p1m, p1r), ru_add(p2m, p2r)));
                    }
                    double l2 = ru_add(ru_mul(0.5, ru_add(ep, em)), ez);
                    e_hi = ru_mul(ru_mul(morb_r, l2), inv_lam_lb_hi);
                }

                if (!isfinite(e_hi) || !(e_hi >= 0.0)) { loc_qbad = 1; continue; }
                if (out_E_poly_hi) out_E_poly_hi[c] = e_hi;

                double sq_e = (e_hi > 0.0) ? ru_sqrt(e_hi) : 0.0;
                double bess_e = ru_add(sq_e, delta_bess);
                double bess_sq = ru_mul(bess_e, bess_e);
                double cap_v = cap_col_lo ? cap_col_lo[c] : 0.0;
                if (!isfinite(bess_sq) || !isfinite(cap_v) || !(cap_v >= 0.0)) { loc_qbad = 1; continue; }
                double rem = ru_sub(bess_sq, cap_v);
                if (!isfinite(rem)) { loc_qbad = 1; continue; }
                if (rem < 0.0) { loc_cbad = 1; continue; }
                out_M_far_col[c] = (rem > 0.0) ? ru_sqrt(rem) : 0.0;
            }
            if (th_ok) set_rn();
            if (loc_qbad) {
                #pragma omp atomic write
                q_bad = 1;
            }
            if (loc_cbad) {
                #pragma omp atomic write
                cap_bad = 1;
            }
        }
        if (q_bad) err_rc = -30;
        else if (cap_bad) err_rc = -32;
    }

    free(Ya_m); free(Ya_r);

    if (err_rc == 0 && (S_KA != NULL || S_KW != NULL)) {
        if (K_svd <= 0) {
            err_rc = -1;
        } else {
            /* Repack Ca_m/Ca_r (3*M_g x 2*n_act) into contiguous Re-top / Im-bottom (6*M_g x n_act). */
            const int D6 = 6 * M_g;
            double *C_stk_m = (double *)malloc((size_t)D6 * (size_t)n_act * sizeof(double));
            double *C_stk_r = (double *)malloc((size_t)D6 * (size_t)n_act * sizeof(double));
            if (!C_stk_m || !C_stk_r) {
                free(C_stk_m); free(C_stk_r);
                free(Ca_m); free(Ca_r);
                return -20;
            }
            for (int i = 0; i < D3; i++) {
                memcpy(C_stk_m + (size_t)i * (size_t)n_act,
                       Ca_m + (size_t)i * (size_t)B2,
                       (size_t)n_act * sizeof(double));
                memcpy(C_stk_r + (size_t)i * (size_t)n_act,
                       Ca_r + (size_t)i * (size_t)B2,
                       (size_t)n_act * sizeof(double));
                memcpy(C_stk_m + (size_t)(D3 + i) * (size_t)n_act,
                       Ca_m + (size_t)i * (size_t)B2 + (size_t)n_act,
                       (size_t)n_act * sizeof(double));
                memcpy(C_stk_r + (size_t)(D3 + i) * (size_t)n_act,
                       Ca_r + (size_t)i * (size_t)B2 + (size_t)n_act,
                       (size_t)n_act * sizeof(double));
            }

            if (S_KA != NULL) {
                err_rc = eval_svd_fartail_sector(
                    K_svd, n_act, M_g, is_region_B, morb_r, delta_bess, inv_lam_lb_hi,
                    active_cols, S_KA, ld_SKA,
                    Q_up_mid, Q_up_rad, G_pm_mid, G_pm_rad, G_z_mid, G_z_rad,
                    C_stk_m, C_stk_r, cap_SA_lo, frob_SA_far_sq
                );
            }
            if (err_rc == 0 && S_KW != NULL) {
                err_rc = eval_svd_fartail_sector(
                    K_svd, n_act, M_g, is_region_B, morb_r, delta_bess, inv_lam_lb_hi,
                    active_cols, S_KW, ld_SKW,
                    Q_up_mid, Q_up_rad, G_pm_mid, G_pm_rad, G_z_mid, G_z_rad,
                    C_stk_m, C_stk_r, cap_SW_lo, frob_SW_far_sq
                );
            }
            free(C_stk_m); free(C_stk_r);
        }
    }

    free(Ca_m); free(Ca_r);
    return err_rc;
}
