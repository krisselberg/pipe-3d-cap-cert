#ifndef PIPE_RUMP_CORE_H
#define PIPE_RUMP_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Open-CPU Rump-BLAS, Directed-Rounding & Pipe-3D Verification Core (MIT)
 * 3D Circular Hagen-Poiseuille Pipe Traveling-Wave Computer-Assisted Proof
 *
 * Pure open-source CPU methods:
 *   - IEEE-754 binary64 directed rounding (FE_UPWARD / FE_DOWNWARD) with
 *     zero-FMA compilation (-frounding-math -ffp-contract=off [-mno-fma])
 *     and explicit compiler optimization barriers.
 *   - Order-independent Jeannerod-Rump / Rump-Higham BLAS error bounds:
 *       |fl(A B) - A B| <= gamma_k |A||B| + (k+2)*DBL_MIN
 *     evaluated via standard CBLAS/LAPACKE in FE_TONEAREST, with all error
 *     envelopes and norm reductions evaluated under strict FE_UPWARD.
 * ============================================================================ */

/* Return mutant build code:
 *   0 = clean verified build
 *   1 = MUTANT_ROUNDING_ONLY
 *   2 = MUTANT_ENVELOPE_SIGN
 *   3 = MUTANT_FMA_INJECT
 *   4 = MUTANT_HALF_GAMMA
 *   5 = MUTANT_OMP_WORKER_SKIP_ROUND */
int pipe_rump_is_mutant_build(void);

/* Query active BLAS / OpenMP build & runtime provenance (returns 0 on success). */
int pipe_rump_get_blas_provenance(
    char *config_buf, int config_cap,
    char *core_buf, int core_cap,
    int *out_parallel,
    int *out_blas_threads,
    int *out_omp_max_threads
);

/* Verify IEEE-754 binary64 environment:
 *   - fegetround() == FE_TONEAREST
 *   - x86_64 MXCSR FTZ/DAZ bits (0x8040) == 0, aarch64 FPCR FZ bit (1<<24) == 0
 *   - Live volatile subnormal multiplication (1e-308 * 1e-10) != 0.0 and gradual underflow
 *   - Live FE_UPWARD/FE_DOWNWARD switching (skipped only for MUTANT_ROUNDING_ONLY)
 * Returns 0 on success, negative error code on failure. */
int pipe_rump_check_ieee754_env(void);

/* Configure OpenMP and OpenBLAS thread counts (<= 0 leaves unchanged). */
void pipe_rump_set_threads(int omp_threads, int blas_threads);

/* Strict FE_UPWARD norm upper bounds (return NAN on IEEE-754 guard failure or nonfinite input). */
double pipe_rump_frob_norm_ub(const double *M, size_t n);
double pipe_rump_frob_norm_mr_ub(const double *M_mid, const double *M_rad, size_t n);
double pipe_rump_frob_norm_scrad_ub(const double *M_mid, const double *col_rad, int rows, int cols, int ld);
double pipe_rump_row_l1_ub(const double *M, int rows, int cols, int ld);

/* Elementwise upward square root (fails closed with -30 on negative or nonfinite entries). */
int pipe_rump_sqrt_ub_array(size_t n, const double *src, double *dst);

/* Elementwise midpoint-radius matrix helpers (returns 0 on success, negative on error). */
int pipe_rump_mr_mat_add(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
);
int pipe_rump_mr_mat_sub(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
);
int pipe_rump_mr_mat_scale_iv(
    size_t n,
    const double *Am, const double *Ar,
    double s_lo, double s_hi,
    double *Cm, double *Cr
);

/* Jeannerod-Rump midpoint-radius matrix multiply: C = op(A) * op(B) (m x n, inner dim k). */
int pipe_rump_dgemm_mr(
    int transA, int transB,
    int m, int n, int k,
    const double *A_mid, const double *A_rad, int lda,
    const double *B_mid, const double *B_rad, int ldb,
    double *C_mid, double *C_rad, int ldc
);

/* Specialized product for exact A and midpoint-radius B.
 * If B_rad != NULL, entrywise radius is scale_B_rad * B_rad;
 * if B_rad == NULL, uniform scalar radius is scale_B_rad. */
int pipe_rump_dgemm_exactA_scradB(
    int transA, int transB,
    int m, int n, int k,
    const double *A_exact, int lda,
    const double *B_mid, const double *B_rad, double scale_B_rad, int ldb,
    double *C_mid, double *C_rad, int ldc
);

/* Certified Frobenius norm upper bound of residual:
 *   have_I != 0, C_mid == NULL : R = scale_I * I - A * B
 *   have_I == 0, C_mid != NULL : R = C - A * B
 *   have_I != 0, C_mid != NULL : R = scale_I * I + C - A * B */
int pipe_rump_residual_frob_ub(
    int m, int n, int k,
    int have_I, double scale_I,
    const double *A_mid, const double *A_rad, int lda,
    const double *B_mid, const double *B_rad, int ldb,
    const double *C_mid, const double *C_rad, int ldc,
    double *out_frob_ub
);

/* Certified symmetric Gram matrix G = A^T A (use_AtA != 0) or A A^T (use_AtA == 0), m x m. */
int pipe_rump_sym_gram_exact(
    int m, int k, int use_AtA,
    const double *A, int lda,
    double *G_mid, double *G_rad, int ldg
);

/* Same as pipe_rump_sym_gram_exact without storing full G_rad, returning ||G_rad||_F instead. */
int pipe_rump_sym_gram_exact_frob(
    int m, int k, int use_AtA,
    const double *A, int lda,
    double *G_mid, int ldg,
    double *out_rad_frob
);

int pipe_rump_sym_gram_mr(
    int m, int k, int use_AtA,
    const double *A_mid, const double *A_rad, int lda,
    double *G_mid, double *G_rad, int ldg
);

/* Verify Rump-Cholesky residual || (M_mid - shift * I) - L_lower L_lower^T ||_F. */
int pipe_rump_verify_cholesky_residual(
    int n,
    const double *M_mid,
    double shift,
    const double *L_lower,
    double *out_eps_chol_frob
);

/* LAPACKE wrappers executed strictly in FE_TONEAREST (return 0 on success, negative on failure). */
int pipe_rump_lapack_inv(int n, const double *A_in, double *A_out);
int pipe_rump_lapack_cholesky(int n, double *M_inout);
int pipe_rump_lapack_eigh_sym(int n, double *M_inout, double *evals_out);

/* Directed-rounding matrix update helpers with strict FE_UPWARD error bounds. */
int pipe_rump_add_diag_inplace_err(int n, double *M, int lda, double add_val, double *out_max_err);
int pipe_rump_symmetrize_inplace_err(int n, double *M, int ldm, double *out_frob_err);
int pipe_rump_sub_scaled_add_diag_inplace_err(
    int n, double *M, double tau, const double *G, double diag_add, double *out_frob_err
);
int pipe_rump_form_D_off_with_err(
    int n_col, int nc_aug, double tau,
    const double *L_col_c_mid, const double *X_mid,
    double *D_off_mid, double *out_frob_err
);

/* Strict FE_DOWNWARD captured-energy accumulation into cap_sq_lo[n_grps, n_cols]:
 * for each row r with gid = row_grp_id[r] in [0, n_grps) and column c in [0, n_cols):
 *   mag_lo = max(0, rd_sub(|M_mid|, M_rad))
 *   cap_sq_lo[gid * n_cols + c] = rd_add(cap_sq_lo[gid * n_cols + c], rd_mul(mag_lo, mag_lo)).
 * If trans != 0, reads M as (n_cols x n_rows) transposed (M[c * ldm + r]). */
int pipe_rump_cap_sq_accum_lo(
    int n_rows, int n_cols, int trans,
    const double *M_mid, const double *M_rad, int ldm,
    const int32_t *row_grp_id, int n_grps,
    double *cap_sq_lo
);

/* Strict FE_DOWNWARD row captured-energy accumulation into cap_rows_lo[K_s]. */
int pipe_rump_cap_rows_accum_lo(
    int K_s, int n_cols,
    const double *Cm, const double *Cr, int ldc,
    double *cap_rows_lo
);

/* Assemble row slice [row_start, row_end) of a Pipe-3D Jacobian block (adj=0 direct, adj=1 adjoint).
 *
 * Canonical mode grids:
 *   row_can_grid: per p0, [up, um, uz] each 4*N_q dbls (re_mid, re_rad, im_mid, im_rad), stride >= 12*N_q.
 *   col_can_grid: per p0, [up, um, uz, dup, dum, duz] each 4*N_q dbls, stride >= 24*N_q.
 * Base-field grid:
 *   lm in [-M_bf..M_bf] step 3 (n_lm = 2*(M_bf/3) + 1), lk in [-K_bf..K_bf] (n_lk = 2*K_bf + 1).
 *   slot = ((lm + M_bf) / 3) * n_lk + (lk + K_bf).
 *   bf_present[slot] in {0, 1}; bf_grid + slot * 48 * N_q stores 12 complex mid+rad arrays of length N_q.
 * Optional augmented pin row (global row n_vel_rows, value 1.0 at pin_c_loc >= 0) and
 * wave-speed col (global col n_vel_cols, ws_col_mid/rad[0..n_vel_rows-1]). */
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
);

/* Evaluate Pipe-3D far-tail upper bound on ONE canonical target harmonic (mr, kr) over N_cc nodes.
 *   is_region_B != 0 : Q_up (3*M_g x 3*M_g); applies -i scaling gz_s = (gz_im, -gz_re) when kr > 0.
 *   is_region_B == 0 : Region A weighted Chebyshev Gram G_pm, G_z (M_g x M_g) + inv_lam_lb_hi.
 * Computes out_M_far_col[c] = sqrt_up(max(0, (sqrt_up(E_poly_hi) + delta_bess)^2 - cap_col_lo[c]))
 * (and optional raw out_E_poly_hi[c]), plus optional SVD squared energy accumulation into
 * frob_SA_far_sq[0..K_svd-1] and frob_SW_far_sq[0..K_svd-1].
 * Returns 0 on success, -30 on nonfinite/negative energy, -32 on enclosure contradiction (bess_sq < cap). */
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
);

#ifdef __cplusplus
}
#endif

#endif /* PIPE_RUMP_CORE_H */
