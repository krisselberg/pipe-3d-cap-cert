#ifndef PIPE_RES_STRAIN_H
#define PIPE_RES_STRAIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Clean-Room Open-CPU 3D Cylindrical PDE Residual & 6x Burnside D_3 Strain
 * Verifier (MIT License)
 * 3D Circular Hagen-Poiseuille Pipe Traveling-Wave Computer-Assisted Proof
 *
 * Pure open-source CPU methods:
 *   - Hardware IEEE-754 binary64 directed rounding (FE_UPWARD / FE_DOWNWARD)
 *     with zero-FMA compilation (-frounding-math -ffp-contract=off [-mno-fma])
 *     and explicit compiler optimization barriers.
 *   - Per-thread verification of FE_TONEAREST default, MXCSR FTZ=0/DAZ=0
 *     (x86_64), FPCR FZ=0 (aarch64), and live gradual subnormal arithmetic
 *     (1e-308 * 1e-10 != 0) inside OpenMP parallel regions.
 * ============================================================================ */

/* Return 1 if compiled with negative-control mutant flags, 0 for clean build. */
int pipe_rs_is_mutant_build(void);

/* Dynamically set OpenMP thread count if omp_threads > 0. */
void pipe_rs_set_threads(int omp_threads);

/* Verify IEEE-754 binary64 environment on calling thread AND across OpenMP
 * worker threads (FE_TONEAREST default, FTZ=0/DAZ=0/FZ=0, gradual subnormals,
 * live FE_UPWARD/FE_DOWNWARD switching when not mutant).
 * Returns 0 on success, negative error code on failure. */
int pipe_rs_check_ieee754_env(void);

/* Clean-Room Zero-FMA Midpoint-Radius 3D Cylindrical PDE Residual:
 *
 * Evaluates the exact moving-frame nonlinear advection + negative Laplacian
 * residual across N_q_res Gauss-Legendre radial slabs on the fundamental
 * (Nth_r, Nz_r) power-of-2 grid in parallel across OpenMP threads.
 *
 * Inputs:
 *   Nth_r, Nz_r      : positive powers of 2 (>= 2), fundamental sector grid dims.
 *   N_q_res          : >= 1 radial Gauss-Legendre quadrature slab count.
 *   Re_P             : finite nonnegative Reynolds number.
 *   nth_half         : half-mode azimuthal bound (1 <= nth_half <= Nth_r).
 *   nz_half          : half-mode axial bound (1 <= nz_half <= Nz_r).
 *   twth_rm/rr/im/ir : Arb-certified 1D radix-2 forward (+1) twiddles for Nth_r
 *                      (at least Nth_r/2 entries; size Nth_r or Nth_r/2).
 *   twz_rm/rr/im/ir  : Arb-certified 1D radix-2 forward (+1) twiddles for Nz_r
 *                      (at least Nz_r/2 entries; size Nz_r or Nz_r/2).
 *   sp_mr/rr/mi/ri   : 12 packed complex midpoint-radius spectra indexed
 *                      [12, Nth_r, Nz_r, N_q_res]:
 *                        0: ur, 1: uth, 2: ueff,
 *                        3: drup, 4: dtup, 5: dzup,
 *                        6: druz, 7: dtuz, 8: dzuz,
 *                        9: mlap_p, 10: mlap_m, 11: mlap_z.
 *   w_mu_hi          : [N_q_res] outward-rounded upper bounds on 2*r_q*dr_q weights.
 *   n_orbs           : >= 1 number of canonical output orbits.
 *   orb_im           : [n_orbs] azimuthal DFT indices in [0, nth_half - 1].
 *   orb_ik           : [n_orbs] axial DFT indices in [0, nz_half - 1].
 *   orb_morb         : [n_orbs] canonical orbit multiplicities in {1, 2, 4}.
 *   orb_invlam_hi    : [n_orbs] upper bounds on 1 / lambda_lb(m, k).
 *
 * Outputs:
 *   res_mr/rr/mi/ri  : [3, Nth_r, Nz_r, N_q_res] packed (rp, rm, rz) residual spectra.
 *   E_orb_poinc_hi   : [n_orbs] rigorous FE_UPWARD Poincare squared V*-norm bounds.
 *
 * Returns 0 on success, negative error code on failure. */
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
);

/* Clean-Room Zero-FMA 6x Burnside D_3 Cylindrical Strain Sylvester Verifier:
 *
 * Verifies S(U_0)(r, theta, z) + S_grid * I_3 > 0 on all
 * r_cnt * N_phi * (N_z / 2) unique Burnside orbits of D_3 = <R_3, S>,
 * covering 100% of the R_3 sector (r_cnt * N_phi * N_z) and 100% of the
 * full cylinder (r_cnt * 3*N_phi * N_z) by exact orthogonal similarity
 * S(U_0)(r, -theta, z + L_z/2) = J_S S(U_0)(r, theta, z) J_S.
 *
 * Inputs:
 *   r_cnt          : >= 1 radial points in this batch.
 *   N_phi, N_z     : positive powers of 2 (>= 2) azimuthal/axial grid dims.
 *   n_modes        : >= 1 active signed Fourier modes (sm, sk) of u_0.
 *   mode_im        : [n_modes] signed or wrapped azimuthal indices (im = sm/3,
 *                    in [-(N_phi-1), N_phi-1], unique mod (N_phi, N_z)).
 *   mode_ik        : [n_modes] signed or wrapped axial indices (ik = sk,
 *                    in [-(N_z-1), N_z-1]).
 *   S_grid         : finite candidate grid strain bound.
 *   b_rm/rr/im/ir  : [r_cnt, 6, n_modes] complex midpoint-radius spectra of
 *                    (b_0..b_5) with -2*r_i already added to (0,0) of b_3.
 *   twp_rm/rr/im/ir: Arb-certified forward (+1) twiddles for N_phi.
 *   twz_rm/rr/im/ir: Arb-certified forward (+1) twiddles for N_z.
 *
 * Outputs (nullable):
 *   out_min_m3_lo  : minimum lower bound of 3rd principal minor d_3 across orbits.
 *   out_min_eig_lo : rigorous lower bound on min lambda_min(S(U_0) + S_grid*I_3)
 *                    (> 0 when passed; <= 0 when any orbit fails).
 *
 * Returns:
 *   0   : all r_cnt * N_phi * (N_z / 2) Burnside orbits strictly certified PD.
 *   > 0 : exact count of Burnside orbits failing Sylvester PD verification.
 *   < 0 : fatal precondition, IEEE-754/FTZ environment, or allocation error. */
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
);

/* Single-Point Zero-FMA Strain Tensor & Sylvester Evaluator:
 * Evaluates S(U_0) + S_grid * I_3 at one physical point given Arb-certified
 * Fourier phases phase[n] = exp(i * (m_n * theta + alpha * k_n * z)).
 * out_s_lo/hi[6] store intervals for (S_rr, S_thth, S_zz, S_rth, S_rz, S_thz).
 * Returns 0 on success, negative error code on failure. */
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
);

#ifdef __cplusplus
}
#endif

#endif /* PIPE_RES_STRAIN_H */
