#!/usr/bin/env python3
"""
Standalone ZERO-GPU >=266-bit CPU FLINT/Arb Verifier for the
3D Circular Hagen-Poiseuille Pipe Navier-Stokes Traveling-Wave CAP
(G = <R_3, S> ~= D_3, exact binary-dyadic alpha = 39/16, Re_P = 2048..2304; distinct from PDK2009 N3).

Note on shared library & computational trust boundary:
  - Imports shared mathematical primitives from src/pipe_poly_basis.py (also used by
    the pre-certification generator for Q_up and complementary-energy witnesses).
  - Independently recomputes on CPU from raw polynomial files:
      * Exact cylindrical Sobolev C4^2 (4096 subintervals) & j_{0,1} IVT.
      * Exact V_G membership (r=1 no-slip, div=0 at 3 interior radii to 1e-50 threshold,
        algebraic r=0 pole regularity, G=<R_3,S> symmetry) across ALL 596 canonical orbits
        of u_bar and ALL 579 canonical orbits of u_0.
      * Exact zero-quadrature-error ||u_bar||_V, ||u_ax||_V, ||u_az||_V, ||u_bar - u_0||_V,
        augmented operator defect eps_dL, wave-speed far-tail c_far_ub, conservative far-tail
        zero-energy mask allowance D = sqrt(n_c)*delta_bessel_V_exact*3/96, and bulk Re_m / c*/U_bulk.
      * COMPLETE all-orbit PDE residual ||F(u_bar, c_bar)||_V* on CPU (176 Gauss nodes,
        zero-aliasing 128x128 2D outward-rounded Mid-Rad Radix-2 FFT with Arb-certified
        twiddles, all 2,703 canonical output orbits up to (2*m_max, 2*k_max) via 266-bit Arb
        complementary-energy witnesses or Poincare bounds). This CPU value feeds Y_0 directly;
        GPU residuals are comparison-only.
      * Sampled 266-bit Arb audits (ZERO heuristic pad) of G1 PTX/SASS + kernel battery,
        Jacobian entries across ALL 5 blocks (using all 20,661 rows of L_cc_mid_64 and
        stratified m>=3, k>=1 core columns), Region A + Region B far-tail upper bounds,
        lifted full-core cap_sq_lb groups (>40 modes), and ALL 384 strictly disjoint
        (256 structured + 128 random) (I_c - A_c L_cc_mid) & |A_c|*J_rad <= E_cc checks
        using the augmented column arrays L_cc_cols_16 (16 structured cols) and
        L_cc_rand_cols_32 (32 random cols; 48 distinct columns disjoint from L_cc_mid_64).
  - Global operator norms & coercivity scalars produced by the closed GPU engine
    (S_max, alpha_col, alpha_inf, E_cc, ||A_c||, ||W_c,col||, R_off, mu_col, ||L_col,c||,
    ||A_c L_c,col||, d1/d2 ext & far, SVD u_hi/rem_hi/frob_far) are ONLY sampled on CPU
    and are explicitly flagged "NOT INDEPENDENTLY CHECKED (closed GPU certificate)" below.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
from flint import arb, acb, arb_mat, ctx

ctx.dps = 80

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
RES_DIR = os.path.join(ROOT_DIR, "results")
DATA_DIR = os.path.join(ROOT_DIR, "data")
sys.path.insert(0, THIS_DIR)

from pipe_poly_basis import (
    arb_to_f64_iv,
    acb_to_f64_iv,
    compute_cylindrical_C4_sq_arb,
    compute_bessel_j_first_zero_arb,
    compute_bessel_mode_l2_sq_lommel_arb,
    build_weighted_cheb_gram_arb,
    eval_exact_poly_field_mk_arb,
    eval_exact_poly_field_mk_arb_fast,
    build_jacobi_arb_mat_cache,
    build_cyl_stokes_trial_and_Q_up,
    build_gauss_legendre_arb,
    build_gauss_legendre_01_arb,
    certify_residual_orbit_arb_witness,
    exact_m_orb,
    exact_s_ref,
    refuse_python_optimize,
    require_cond,
    validate_poly_field_npz,
    validate_stokes_catalog_npz,
)

# Exact archived v1.2.0 upper uniqueness radii r_+ (tested directly after folding D_far_mask!)
ARCHIVED_V120_R_PLUS = {
    (2048, "sm_80"): 5.19162871986778e-07,
    (2112, "sm_80"): 1.1913144393174115e-06,
    (2176, "sm_80"): 1.258925110407871e-06,
    (2240, "sm_80"): 1.0795202206709262e-06,
    (2304, "sm_80"): 7.144153034403388e-07,
    (2048, "sm_90"): 5.1916685688595e-07,
}


ALLOWED_SASS_RN_ROLES = frozenset({
    "div_sqrt_mufu_emulation",
    "exact_dyadic_wavenumber_scaling",
    "exact_pow2_or_index_nonbound",
    "exact_u128_pow2_limb_scale",
    "exact_unary_negation_negRZ",
    "midpoint_split_only",
    "quadrant_or_octave_index_only",
})
REQUIRED_PIPE_KERNEL_SUBSTRINGS = (
    "midrad_2d_prep_kernel",
    "pipe3d_fartail_nodal_batch_kernel",
    "pipe3d_fartail_core_kernel",
    "build_pipe3d_jacobian_fused_kernel",
)


def validate_sass_audit_record(sass):
    """
    Strictly validate a published compiled-kernel PTX/SASS classification record.
    Enforces:
      - Exact kernel count (50), zero excluded, zero PTX fma / non-MUFU DFMA / FFMA / bare ldexp / unexplained RN
      - Complete DFMA partition: total_DFMA_all_kernels == dfma_in_dsqrt_ru_mufu_rsq + dfma_in_ddiv_r_mufu_rcp64h + dfma_outside_mufu_window_count
      - Complete per-kernel opcode/role reconciliation across all 27 classified kernels:
          * Strict whitelist of allowed non-bound-path roles (no unclassified/unknown roles, no duplicates)
          * rn_exact_neg <= DADD_RN (unary negation DADD Rd, -RZ, -Rs cannot be claimed by DMUL-only kernels!)
          * Exact biconditionals linking rn_exact_neg / rn_in_mufu_window / rn_outside_mufu counts to claimed roles
      - 4 strictly distinct required pipe kernels present in rn_by_kernel.
    Returns (ok: bool, reasons: list[str]).
    """
    reasons = []
    if not isinstance(sass, dict):
        return False, ["SASS record is not a JSON object"]

    def _is_strict_int(v):
        return isinstance(v, int) and not isinstance(v, bool)

    if not (_is_strict_int(sass.get("total_kernels_audited")) and sass["total_kernels_audited"] == 50):
        reasons.append(f"total_kernels_audited={sass.get('total_kernels_audited')!r} != 50")
    if sass.get("excluded_kernels") != []:
        reasons.append(f"excluded_kernels={sass.get('excluded_kernels')!r} != []")
    for k_zero in (
        "ptx_fma_f64_count",
        "ptx_fma_f32_count",
        "dfma_outside_mufu_window_count",
        "all_kernels_FFMA_count",
        "bare_ldexp_call_count",
        "unexplained_rn_in_bound_path_count",
    ):
        if not (_is_strict_int(sass.get(k_zero)) and sass[k_zero] == 0):
            reasons.append(f"{k_zero}={sass.get(k_zero)!r} != 0")
    # Complete DFMA accounting partition check
    dfma_tot = sass.get("total_DFMA_all_kernels")
    dfma_rsq = sass.get("dfma_in_dsqrt_ru_mufu_rsq")
    dfma_rcp = sass.get("dfma_in_ddiv_r_mufu_rcp64h")
    dfma_out = sass.get("dfma_outside_mufu_window_count")
    if not all(_is_strict_int(v) and v >= 0 for v in (dfma_tot, dfma_rsq, dfma_rcp, dfma_out)):
        reasons.append("Missing or non-integer DFMA partition counts")
    elif dfma_tot != dfma_rsq + dfma_rcp + dfma_out:
        reasons.append(f"Incomplete DFMA partition: total_DFMA_all_kernels={dfma_tot} != {dfma_rsq}+{dfma_rcp}+{dfma_out}")

    if sass.get("unexplained_rn_details") != []:
        reasons.append("unexplained_rn_details must be empty list")
    for k_true in (
        "fmad_disabled_verified",
        "directed_rounding_verified",
        "rn_non_bound_path_verified",
        "subnormal_safe_ldexp_verified",
    ):
        if sass.get(k_true) is not True:
            reasons.append(f"{k_true}={sass.get(k_true)!r} is not True")

    rn_cls_cnt = sass.get("rn_kernels_classified_count")
    dadd_rn_tot = sass.get("DADD_RN_count")
    dmul_rn_tot = sass.get("DMUL_RN_count")
    rb = sass.get("rn_by_kernel")
    if not (_is_strict_int(rn_cls_cnt) and rn_cls_cnt == 27):
        reasons.append(f"rn_kernels_classified_count={rn_cls_cnt!r} != 27")
    if not (_is_strict_int(dadd_rn_tot) and dadd_rn_tot == 176):
        reasons.append(f"DADD_RN_count={dadd_rn_tot!r} != 176")
    if not (_is_strict_int(dmul_rn_tot) and dmul_rn_tot == 239):
        reasons.append(f"DMUL_RN_count={dmul_rn_tot!r} != 239")
    if not isinstance(rb, dict) or len(rb) != 27:
        reasons.append(f"rn_by_kernel must be a dict of 27 classified kernels (got {type(rb).__name__}, len={len(rb) if isinstance(rb, dict) else 'N/A'})")
    else:
        sum_dadd = 0
        sum_dmul = 0
        for kname, entry in rb.items():
            if not isinstance(entry, dict):
                reasons.append(f"rn_by_kernel[{kname!r}] is not a dict")
                continue
            vals = {}
            bad_entry = False
            for fk in ("DADD_RN", "DMUL_RN", "rn_in_mufu_window", "rn_exact_neg", "rn_outside_mufu"):
                fv = entry.get(fk)
                if not (_is_strict_int(fv) and fv >= 0):
                    reasons.append(f"rn_by_kernel[{kname!r}].{fk}={fv!r} invalid")
                    bad_entry = True
                else:
                    vals[fk] = fv
            cls_list = entry.get("classification")
            if not (isinstance(cls_list, list) and len(cls_list) >= 1 and all(isinstance(c, str) and c for c in cls_list)):
                reasons.append(f"rn_by_kernel[{kname!r}].classification must be non-empty list of strings")
                bad_entry = True
            else:
                unknown_roles = [c for c in cls_list if c not in ALLOWED_SASS_RN_ROLES]
                if unknown_roles:
                    reasons.append(f"rn_by_kernel[{kname!r}] contains disallowed/unclassified role(s): {unknown_roles}")
                    bad_entry = True
                if len(set(cls_list)) != len(cls_list):
                    reasons.append(f"rn_by_kernel[{kname!r}] contains duplicate role(s): {cls_list}")
                    bad_entry = True
            if not bad_entry:
                if vals["DADD_RN"] + vals["DMUL_RN"] != vals["rn_in_mufu_window"] + vals["rn_exact_neg"] + vals["rn_outside_mufu"]:
                    reasons.append(f"rn_by_kernel[{kname!r}] RN subtotal mismatch")
                if vals["rn_exact_neg"] > vals["DADD_RN"]:
                    reasons.append(f"rn_by_kernel[{kname!r}] rn_exact_neg={vals['rn_exact_neg']} exceeds DADD_RN={vals['DADD_RN']}")
                cls_set = set(cls_list)
                if ("exact_unary_negation_negRZ" in cls_set) != (vals["rn_exact_neg"] > 0):
                    reasons.append(f"rn_by_kernel[{kname!r}] exact_unary_negation_negRZ role inconsistent with rn_exact_neg={vals['rn_exact_neg']}")
                if ("div_sqrt_mufu_emulation" in cls_set) != (vals["rn_in_mufu_window"] > 0):
                    reasons.append(f"rn_by_kernel[{kname!r}] div_sqrt_mufu_emulation role inconsistent with rn_in_mufu_window={vals['rn_in_mufu_window']}")
                other_roles = cls_set - {"div_sqrt_mufu_emulation", "exact_unary_negation_negRZ"}
                if (len(other_roles) > 0) != (vals["rn_outside_mufu"] > 0):
                    reasons.append(f"rn_by_kernel[{kname!r}] outside-MUFU roles {sorted(other_roles)} inconsistent with rn_outside_mufu={vals['rn_outside_mufu']}")
                sum_dadd += vals["DADD_RN"]
                sum_dmul += vals["DMUL_RN"]
        if sum_dadd != 176 or sum_dmul != 239:
            reasons.append(f"rn_by_kernel tallies (DADD_RN={sum_dadd}, DMUL_RN={sum_dmul}) != (176, 239)")
        pk = sass.get("pipe_kernels_present")
        if not (isinstance(pk, list) and len(pk) == 4 and len(set(pk)) == 4 and all(isinstance(k, str) and k in rb for k in pk)):
            reasons.append("pipe_kernels_present must list 4 strictly distinct pipe kernels present in rn_by_kernel")
        else:
            for req_sub in REQUIRED_PIPE_KERNEL_SUBSTRINGS:
                if not any(req_sub in k for k in pk):
                    reasons.append(f"pipe_kernels_present missing required kernel matching '{req_sub}'")
    return (len(reasons) == 0), reasons


def _exact_trig_range_arb(a_a, b_a):
    """
    Exact 266-bit Arb range enclosures (sin_lo, sin_hi), (cos_lo, cos_hi) over the full
    closed interval [a_a, b_a], capturing ALL interior extrema (pi/2 + 2*pi*n, etc.)
    and pinning known attained extrema to exact +/-1 so valid [-1, 1] enclosures never
    suffer spurious ball-overestimation failures near attained extrema.
    """
    pi_a = arb.pi()
    two_pi = arb(2) * pi_a
    half_pi = pi_a / arb(2)

    def _has_integer_in(u_a, v_a):
        # Returns True if any integer n could lie in [u_a, v_a] (conservative for soundness).
        n_lo = math.ceil(float(u_a.lower()))
        n_hi = math.floor(float(v_a.upper()))
        for n in range(n_lo - 1, n_hi + 2):
            na = arb(n)
            if not bool(na < u_a) and not bool(na > v_a):
                return True
        return False

    def _clamp_trig_lo(b):
        # Exact zero-radius lower bound clamped to universal trig range [-1, 1].
        lo = b.lower()
        return arb(-1) if bool(lo < arb(-1)) else lo

    def _clamp_trig_hi(b):
        # Exact zero-radius upper bound clamped to universal trig range [-1, 1].
        hi = b.upper()
        return arb(1) if bool(hi > arb(1)) else hi

    # Exact sin([a, b])
    sa, sb = a_a.sin(), b_a.sin()
    sin_attains_max = bool(b_a - a_a >= two_pi) or _has_integer_in((a_a - half_pi) / two_pi, (b_a - half_pi) / two_pi)
    sin_attains_min = bool(b_a - a_a >= two_pi) or _has_integer_in((a_a + half_pi) / two_pi, (b_a + half_pi) / two_pi)
    s_min = arb(-1) if sin_attains_min else _clamp_trig_lo(sa.min(sb))
    s_max = arb(1) if sin_attains_max else _clamp_trig_hi(sa.max(sb))

    # Exact cos([a, b])
    ca, cb = a_a.cos(), b_a.cos()
    cos_attains_max = bool(b_a - a_a >= two_pi) or _has_integer_in(a_a / two_pi, b_a / two_pi)
    cos_attains_min = bool(b_a - a_a >= two_pi) or _has_integer_in((a_a - pi_a) / two_pi, (b_a - pi_a) / two_pi)
    c_min = arb(-1) if cos_attains_min else _clamp_trig_lo(ca.min(cb))
    c_max = arb(1) if cos_attains_max else _clamp_trig_hi(ca.max(cb))

    return s_min, s_max, c_min, c_max


def _count_strict_interior_trig_extrema(a_a, b_a):
    """Count strictly interior critical points j*pi/2 (j in Z) satisfying a_a < j*pi/2 < b_a in Arb."""
    if not bool(a_a < b_a):
        return 0
    half_pi = arb.pi() / arb(2)
    j_lo = math.floor(float((a_a / half_pi).lower())) - 1
    j_hi = math.ceil(float((b_a / half_pi).upper())) + 1
    cnt = 0
    for j in range(j_lo, j_hi + 1):
        u = arb(j) * half_pi
        if bool(a_a < u) and bool(u < b_a):
            cnt += 1
    return cnt


def _check_finite_ordered_iv(lo_arr, hi_arr, name):
    """Require every element finite and lo <= hi."""
    lo = np.asarray(lo_arr, dtype=np.float64)
    hi = np.asarray(hi_arr, dtype=np.float64)
    if lo.shape != hi.shape:
        raise ValueError(f"Interval '{name}' shape mismatch: {lo.shape} vs {hi.shape}")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi)):
        raise ValueError(f"Interval '{name}' has non-finite or inverted (lo > hi) entries!")
    return lo, hi


def _require_nonneg_finite(val, name):
    v = float(val)
    if not (math.isfinite(v) and v >= 0.0):
        raise ValueError(f"Scalar '{name}' must be finite and >= 0, got {val!r}")
    return v


def _require_finite(val, name):
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"Scalar '{name}' must be finite, got {val!r}")
    return v


def _is_strict_int_array(arr, name):
    """Reject floating-point, object, timedelta64, or boolean arrays passed as integer IDs/indices."""
    a = np.asarray(arr)
    if a.dtype.kind not in ("i", "u"):
        raise ValueError(f"Array '{name}' must have strict integer dtype, got {a.dtype}")
    return a


def build_half_cheb_dct_arb_local(N_half_cc, M_g):
    ctx.dps = 80
    M = 2 * N_half_cc + 1
    N_cc = N_half_cc + 1
    pi_a = arb.pi()
    th_a = [pi_a * arb(j) / arb(M) for j in range(N_cc)]
    r_a = [t.cos() for t in th_a]
    V = arb_mat(N_cc, N_cc)
    for j in range(N_cc):
        for k in range(N_cc):
            V[j, k] = (arb(2 * k) * th_a[j]).cos()
    mu = arb_mat(N_cc, 1)
    for k in range(0, N_cc, 2):
        mu[k, 0] = arb(1) / arb(1 - k * k)
    w_sol = V.transpose().solve(mu)
    w_a = [w_sol[j, 0] for j in range(N_cc)]
    Tinv_ev = arb_mat(M_g, N_cc)
    Tinv_od = arb_mat(M_g, N_cc)
    fac_base = arb(4) / arb(M)
    half = arb(1) / arb(2)
    for i in range(M_g):
        n_ev = 2 * i
        n_od = 2 * i + 1
        d_ev = half if n_ev == 0 else arb(1)
        for j in range(N_cc):
            eta = half if j == 0 else arb(1)
            Tinv_ev[i, j] = fac_base * d_ev * eta * (arb(n_ev) * th_a[j]).cos()
            Tinv_od[i, j] = fac_base * eta * (arb(n_od) * th_a[j]).cos()
    return r_a, w_a, Tinv_ev, Tinv_od


def arb_cheb_fourier_conv3d_exact(ar, ai, br, bi):
    Nx, Nz, Ny = ar.shape
    a_nz, b_nz = [], []
    for ix in range(Nx):
        for iz in range(Nz):
            for m in range(Ny):
                rv, iv = float(ar[ix, iz, m]), float(ai[ix, iz, m])
                if rv != 0.0 or iv != 0.0:
                    a_nz.append((ix, iz, m, acb(arb(rv), arb(iv))))
                rv2, iv2 = float(br[ix, iz, m]), float(bi[ix, iz, m])
                if rv2 != 0.0 or iv2 != 0.0:
                    b_nz.append((ix, iz, m, acb(arb(rv2), arb(iv2))))
    half = arb(1) / arb(2)
    out = [[[acb(0) for _ in range(Ny)] for _ in range(Nz)] for _ in range(Nx)]
    for ax, az, m, za in a_nz:
        for bx, bz, n, zb in b_nz:
            kx = (ax + bx) % Nx
            kz = (az + bz) % Nz
            prod = (za * zb) * half
            k1 = m + n
            k2 = abs(m - n)
            if k1 < Ny:
                out[kx][kz][k1] = out[kx][kz][k1] + prod
            if k2 < Ny:
                out[kx][kz][k2] = out[kx][kz][k2] + prod
    return out


def arb_cheb_fourier_conv3d_iv(arl, arh, ail, aih, brl, brh, bil, bih):
    """Whole-box >=266-bit Arb complex-interval 3D Chebyshev-Fourier convolution."""
    Nx, Nz, Ny = arl.shape
    a_nz, b_nz = [], []
    for ix in range(Nx):
        for iz in range(Nz):
            for m in range(Ny):
                rl, rh = float(arl[ix, iz, m]), float(arh[ix, iz, m])
                il, ih = float(ail[ix, iz, m]), float(aih[ix, iz, m])
                if rl != 0.0 or rh != 0.0 or il != 0.0 or ih != 0.0:
                    a_nz.append((ix, iz, m, acb(arb(rl).union(arb(rh)), arb(il).union(arb(ih)))))
                rl2, rh2 = float(brl[ix, iz, m]), float(brh[ix, iz, m])
                il2, ih2 = float(bil[ix, iz, m]), float(bih[ix, iz, m])
                if rl2 != 0.0 or rh2 != 0.0 or il2 != 0.0 or ih2 != 0.0:
                    b_nz.append((ix, iz, m, acb(arb(rl2).union(arb(rh2)), arb(il2).union(arb(ih2)))))
    half = arb(1) / arb(2)
    out = [[[acb(0) for _ in range(Ny)] for _ in range(Nz)] for _ in range(Nx)]
    for ax, az, m, za in a_nz:
        for bx, bz, n, zb in b_nz:
            kx = (ax + bx) % Nx
            kz = (az + bz) % Nz
            prod = (za * zb) * half
            k1 = m + n
            k2 = abs(m - n)
            if k1 < Ny:
                out[kx][kz][k1] = out[kx][kz][k1] + prod
            if k2 < Ny:
                out[kx][kz][k2] = out[kx][kz][k2] + prod
    return out


def _unit_root_exact_acb(r, N, two_pi_a):
    """Exact quarter-turn root of unity exp(+2*pi*i*r/N) so 0, pi/2, pi, 3*pi/2 have zero Arb ball radius."""
    r = r % N
    if r == 0:
        return acb(arb(1), arb(0))
    if 2 * r == N:
        return acb(arb(-1), arb(0))
    if 4 * r == N:
        return acb(arb(0), arb(1))
    if 4 * r == 3 * N:
        return acb(arb(0), arb(-1))
    ang = two_pi_a * arb(r) / arb(N)
    return acb(ang.cos(), ang.sin())


def verify_g1_arb(sass_json, battery_npz, require_point_ro=False):
    t0 = time.perf_counter()
    print("=== [G1 Zero-GPU >=266-bit CPU FLINT/Arb Kernel & SASS Audit] ===", flush=True)
    with open(sass_json) as f:
        sass = json.load(f)
    d = np.load(battery_npz)

    sass_ok, sass_reasons = validate_sass_audit_record(sass)
    rn_checked = bool(
        ("unexplained_rn_in_bound_path_count" in sass)
        and ("rn_non_bound_path_verified" in sass)
        and isinstance(sass.get("rn_by_kernel"), dict)
        and len(sass["rn_by_kernel"]) == 27
    )
    print(f"  [G1a PTX+SASS ({sass.get('arch', '?')})] ok={sass_ok} ({sass.get('total_kernels_audited')} kernels, "
          f"PTX_fma=0, DFMA_out_MUFU=0, FFMA=0, bare_ldexp=0, rn_checked={rn_checked}"
          f"{'' if sass_ok else ', errs=' + '; '.join(sass_reasons[:3])})", flush=True)

    output_shapes_and_finite_ok = True

    def _check_clean_tensor(arr_name, expected_shape):
        nonlocal output_shapes_and_finite_ok
        if arr_name not in d.files:
            output_shapes_and_finite_ok = False
            return False
        arr = np.asarray(d[arr_name], dtype=np.float64)
        if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
            output_shapes_and_finite_ok = False
            return False
        return True

    # 1. Conv3D (12) — rigorous WHOLE-BOX >=266-bit Arb interval arithmetic!
    conv_v = conv_ro = conv_ev = conv_e = 0
    conv_sh = d["conv_a_rl"].shape
    for nm in ("conv_a_rl", "conv_a_rh", "conv_a_il", "conv_a_ih", "conv_b_rl", "conv_b_rh", "conv_b_il", "conv_b_ih"):
        _check_clean_tensor(nm, conv_sh)
    for tag in ("c", "ro", "ev"):
        for cp in ("rl", "rh", "il", "ih"):
            arr = np.asarray(d[f"conv_{tag}_{cp}"], dtype=np.float64)
            if arr.shape != conv_sh or (tag == "c" and not np.all(np.isfinite(arr))):
                output_shapes_and_finite_ok = False
    for t in range(conv_sh[0]):
        arl, arh = _check_finite_ordered_iv(d["conv_a_rl"][t], d["conv_a_rh"][t], f"conv_a_r[{t}]")
        ail, aih = _check_finite_ordered_iv(d["conv_a_il"][t], d["conv_a_ih"][t], f"conv_a_i[{t}]")
        brl, brh = _check_finite_ordered_iv(d["conv_b_rl"][t], d["conv_b_rh"][t], f"conv_b_r[{t}]")
        bil, bih = _check_finite_ordered_iv(d["conv_b_il"][t], d["conv_b_ih"][t], f"conv_b_i[{t}]")
        ref = arb_cheb_fourier_conv3d_iv(arl, arh, ail, aih, brl, brh, bil, bih)
        Nx, Nz, Ny = arl.shape
        def chk(tag):
            v = 0
            rl, rh, il, ih = d[f"conv_{tag}_rl"][t], d[f"conv_{tag}_rh"][t], d[f"conv_{tag}_il"][t], d[f"conv_{tag}_ih"][t]
            if rl.shape != (Nx, Nz, Ny) or rh.shape != (Nx, Nz, Ny) or il.shape != (Nx, Nz, Ny) or ih.shape != (Nx, Nz, Ny):
                return Nx * Nz * Ny
            for ix in range(Nx):
                for iz in range(Nz):
                    for n in range(Ny):
                        z = ref[ix][iz][n]
                        rli, rhi, ili, ihi = float(rl[ix, iz, n]), float(rh[ix, iz, n]), float(il[ix, iz, n]), float(ih[ix, iz, n])
                        if not (math.isfinite(rli) and math.isfinite(rhi) and math.isfinite(ili) and math.isfinite(ihi)
                                and rli <= rhi and ili <= ihi
                                and bool(arb(rli) <= z.real) and bool(arb(rhi) >= z.real)
                                and bool(arb(ili) <= z.imag) and bool(arb(ihi) >= z.imag)):
                            v += 1
            return v
        vc = chk("c"); vro = chk("ro"); vev = chk("ev")
        conv_v += vc; conv_e += Nx * Nz * Ny
        if vro > 0: conv_ro += 1
        if vev > 0: conv_ev += 1
    print(f"  [G1b Conv3D (whole-box Arb)] viols={conv_v}/{conv_e:,} | RO_mut={conv_ro}/12 | Env_mut={conv_ev}/12", flush=True)

    # 2. Ozaki-II GEMMs (12 incl. 4 explicit deep-subnormal ~1e-320!)
    oz_v = oz_sub_v = oz_ro = oz_ev = oz_e = oz_sub_cnt = oz_verified_sub_trials = 0
    oz_sh = d["oz_A"].shape
    _check_clean_tensor("oz_A", oz_sh)
    _check_clean_tensor("oz_B", oz_sh)
    for tag in ("c", "ro", "ev"):
        for cp in ("lo", "hi"):
            arr = np.asarray(d[f"oz_{tag}_{cp}"], dtype=np.float64)
            if arr.shape != oz_sh or (tag == "c" and not np.all(np.isfinite(arr))):
                output_shapes_and_finite_ok = False
    subnormal_thresh_a = arb("1e-315")  # deep-subnormal regime (~1e-320; strictly rejects 2^-1023 ~ 1.11e-308!)
    for g in range(oz_sh[0]):
        A, B = d["oz_A"][g], d["oz_B"][g]
        subI = int(d["oz_sub"][g]); is_sub = int(d["oz_is_sub"][g])
        if is_sub: oz_sub_cnt += 1
        dim = A.shape[0]
        ctx.dps = 400 if (is_sub and subI) else 80
        Am = arb_mat([[arb(float(A[i, j])) for j in range(dim)] for i in range(dim)])
        Bm = arb_mat([[arb(float(B[i, j])) for j in range(dim)] for i in range(dim)])
        Cm = Am * Bm
        if subI:
            Im = arb_mat([[arb(1) if i == j else arb(0) for j in range(dim)] for i in range(dim)])
            Cm = Im - Cm
        if is_sub:
            has_true_subnormal = False
            for i in range(dim):
                for j in range(dim):
                    av = abs(Cm[i, j])
                    if bool(av > 0) and bool(av < subnormal_thresh_a):
                        has_true_subnormal = True
                        break
                if has_true_subnormal:
                    break
            if has_true_subnormal:
                oz_verified_sub_trials += 1
        def chk_o(tag):
            v = 0
            lo, hi = d[f"oz_{tag}_lo"][g], d[f"oz_{tag}_hi"][g]
            if lo.shape != (dim, dim) or hi.shape != (dim, dim):
                return dim * dim
            for i in range(dim):
                for j in range(dim):
                    val = Cm[i, j]
                    loi, hii = float(lo[i, j]), float(hi[i, j])
                    if not (math.isfinite(loi) and math.isfinite(hii) and loi <= hii and bool(arb(loi) <= val) and bool(arb(hii) >= val)):
                        v += 1
            return v
        vc = chk_o("c"); vro = chk_o("ro"); vev = chk_o("ev")
        ctx.dps = 80
        oz_v += vc; oz_e += dim * dim
        if is_sub: oz_sub_v += vc
        if vro > 0: oz_ro += 1
        if vev > 0: oz_ev += 1
    print(f"  [G1c Ozaki-II] viols={oz_v}/{oz_e:,} (subnormal_viols={oz_sub_v}, verified_deep_sub_trials={oz_verified_sub_trials}/4) | RO_mut={oz_ro}/12 | Env_mut={oz_ev}/12", flush=True)

    # 3. Hardware iv_sincos & iv_exp_neg (8) — FULL-INTERVAL EXACT RANGE (catches all interior extrema!)
    tr_v = tr_ro = tr_ev = tr_e = 0
    trig_interior_extrema_count = 0
    tr_sh = d["trig_xlo"].shape
    for tag in ("c", "ro", "ev"):
        for cp in ("slo", "shi", "clo", "chi", "elo", "ehi"):
            arr = np.asarray(d[f"trig_{tag}_{cp}"], dtype=np.float64)
            if arr.shape != tr_sh or (tag == "c" and not np.all(np.isfinite(arr))):
                output_shapes_and_finite_ok = False
    for t in range(tr_sh[0]):
        xlo, xhi, tlo, thi = d["trig_xlo"][t], d["trig_xhi"][t], d["trig_tlo"][t], d["trig_thi"][t]
        _check_finite_ordered_iv(xlo, xhi, f"trig_x[{t}]")
        _check_finite_ordered_iv(tlo, thi, f"trig_t[{t}]")
        nt = len(xlo)
        # Precompute exact full-interval sin/cos/exp ranges in 266-bit Arb once per test fixture!
        exact_ranges = []
        for i in range(nt):
            xa, xb = arb(float(xlo[i])), arb(float(xhi[i]))
            trig_interior_extrema_count += _count_strict_interior_trig_extrema(xa, xb)
            s_min, s_max, c_min, c_max = _exact_trig_range_arb(xa, xb)
            e_min = (-arb(float(thi[i]))).exp()
            e_max = (-arb(float(tlo[i]))).exp()
            exact_ranges.append((s_min, s_max, c_min, c_max, e_min, e_max))

        def chk_t(tag):
            v = 0
            sl, sh, cl, ch, el, eh = [d[f"trig_{tag}_{k}"][t] for k in ("slo", "shi", "clo", "chi", "elo", "ehi")]
            for i in range(nt):
                s_min, s_max, c_min, c_max, e_min, e_max = exact_ranges[i]
                sli, shi = float(sl[i]), float(sh[i])
                cli, chi = float(cl[i]), float(ch[i])
                eli, ehi = float(el[i]), float(eh[i])
                if not (math.isfinite(sli) and math.isfinite(shi) and sli <= shi and bool(arb(sli) <= s_min) and bool(arb(shi) >= s_max)):
                    v += 1
                if not (math.isfinite(cli) and math.isfinite(chi) and cli <= chi and bool(arb(cli) <= c_min) and bool(arb(chi) >= c_max)):
                    v += 1
                if not (math.isfinite(eli) and math.isfinite(ehi) and eli <= ehi and bool(arb(eli) <= e_min) and bool(arb(ehi) >= e_max)):
                    v += 1
            return v
        vc = chk_t("c"); vro = chk_t("ro"); vev = chk_t("ev")
        tr_v += vc; tr_e += 3 * nt
        if vro > 0: tr_ro += 1
        if vev > 0: tr_ev += 1
    print(f"  [G1d iv_sincos/exp (full-interval exact range)] viols={tr_v}/{tr_e:,} | interior_extrema={trig_interior_extrema_count} | RO_mut={tr_ro}/8 | Env_mut={tr_ev}/8", flush=True)

    # 4. Batched IvGEMM (8)
    bg_v = bg_ro = bg_ev = bg_e = 0
    bg_sh = d["bg_Al"].shape
    for tag in ("c", "ro", "ev"):
        for cp in ("lo", "hi"):
            arr = np.asarray(d[f"bg_{tag}_{cp}"], dtype=np.float64)
            if arr.shape != bg_sh or (tag == "c" and not np.all(np.isfinite(arr))):
                output_shapes_and_finite_ok = False
    for b in range(bg_sh[0]):
        Al, Ah = _check_finite_ordered_iv(d["bg_Al"][b], d["bg_Ah"][b], f"bg_A[{b}]")
        Bl, Bh = _check_finite_ordered_iv(d["bg_Bl"][b], d["bg_Bh"][b], f"bg_B[{b}]")
        dim = Al.shape[0]
        Aa = arb_mat([[arb(float(Al[i, j])).union(arb(float(Ah[i, j]))) for j in range(dim)] for i in range(dim)])
        Ba = arb_mat([[arb(float(Bl[i, j])).union(arb(float(Bh[i, j]))) for j in range(dim)] for i in range(dim)])
        Ca = Aa * Ba
        def chk_b(tag):
            v = 0
            lo, hi = d[f"bg_{tag}_lo"][b], d[f"bg_{tag}_hi"][b]
            if lo.shape != (dim, dim) or hi.shape != (dim, dim):
                return dim * dim
            for i in range(dim):
                for j in range(dim):
                    val = Ca[i, j]
                    loi, hii = float(lo[i, j]), float(hi[i, j])
                    if not (math.isfinite(loi) and math.isfinite(hii) and loi <= hii and bool(arb(loi) <= val) and bool(arb(hii) >= val)):
                        v += 1
            return v
        vc = chk_b("c"); vro = chk_b("ro"); vev = chk_b("ev")
        bg_v += vc; bg_e += dim * dim
        if vro > 0: bg_ro += 1
        if vev > 0: bg_ev += 1
    print(f"  [G1e Batched IvGEMM] viols={bg_v}/{bg_e:,} | RO_mut={bg_ro}/8 | Env_mut={bg_ev}/8", flush=True)

    # 5. Sylvester 3x3 Strain PD (6)
    syl_fc = d["syl_clean_fc"]
    syl_ok = bool(len(syl_fc) == 6 and np.all(syl_fc[:3] == 0) and np.all(syl_fc[3:] == 1))
    print(f"  [G1f 3x3 Sylvester] ok={syl_ok} fc={syl_fc.tolist()}", flush=True)

    # 6. Cylindrical Pipe 3D Fused Interval Jacobian (8 blocks, fwd + adj)
    pj_v = pj_ro = pj_ev = pj_e = 0
    alpha_a = arb(39) / arb(16); Re_a = arb(2048); half = arb(1) / arb(2)
    Mt_t = int(d["pj_Mt_b"]); Kz_t = int(d["pj_Kz_b"]); Skz_t = 2 * Kz_t + 1
    grp_m = _is_strict_int_array(d["pj_grp_m"], "pj_grp_m")
    grp_k = _is_strict_int_array(d["pj_grp_k"], "pj_grp_k")
    grp_morb = np.asarray(d["pj_grp_morb"], dtype=np.float64)
    grp_r0 = _is_strict_int_array(d["pj_grp_r0"], "pj_grp_r0")
    grp_r1 = _is_strict_int_array(d["pj_grp_r1"], "pj_grp_r1")
    r_gid = _is_strict_int_array(d["pj_r_gid"], "pj_r_gid")
    c_gid = _is_strict_int_array(d["pj_c_gid"], "pj_c_gid")
    c_on, c_osm, c_osk = d["pj_c_on"], d["pj_c_osm"], d["pj_c_osk"]
    c_oswp, c_ocnj, c_osgn = d["pj_c_oswp"], d["pj_c_ocnj"], d["pj_c_osgn"]
    w_a = [arb(float(v)) for v in d["pj_w"]]; Nq_t = len(w_a)
    ru_r, ru_i = d["pj_ru_r"], d["pj_ru_i"]; cu_r, cu_i = d["pj_cu_r"], d["pj_cu_i"]
    nr_t, nc_t = len(r_gid), len(c_gid)

    # Validate a complete, pairwise-disjoint, in-range row partition covering ALL nr_t rows!
    pj_partition_ok = True
    if not (len(grp_m) == len(grp_k) == len(grp_morb) == len(grp_r0) == len(grp_r1) and len(grp_m) > 0):
        pj_partition_ok = False
    else:
        row_cov = [0] * nr_t
        for g_i in range(len(grp_m)):
            r0_i, r1_i = int(grp_r0[g_i]), int(grp_r1[g_i])
            if not (0 <= r0_i < r1_i <= nr_t):
                pj_partition_ok = False
                break
            for r_idx in range(r0_i, r1_i):
                row_cov[r_idx] += 1
        if pj_partition_ok and not all(cnt == 1 for cnt in row_cov):
            pj_partition_ok = False
    if not pj_partition_ok:
        raise ValueError(
            f"G1 active pipe Jacobian row partition invalid: grp_r0={grp_r0.tolist()}, grp_r1={grp_r1.tolist()}, nr={nr_t} "
            f"(must form a complete, pairwise-disjoint partition of [0, {nr_t}))!"
        )
    pj_out_sh = (d["pj_bf_r"].shape[0], nr_t, nc_t)
    for tag in ("c", "ro", "ev"):
        for cp in ("lo", "hi"):
            arr = np.asarray(d[f"pj_{tag}_{cp}"], dtype=np.float64)
            if arr.shape != pj_out_sh or (tag == "c" and not np.all(np.isfinite(arr))):
                output_shapes_and_finite_ok = False

    def eval_pj_ref(bfr, bfi, adj):
        ref_M = [[None] * nc_t for _ in range(nr_t)]
        for g_i in range(len(grp_m)):
            mr, kr, morb = int(grp_m[g_i]), int(grp_k[g_i]), arb(float(grp_morb[g_i]))
            for c in range(nc_t):
                fp = [acb(0)] * Nq_t; fm = [acb(0)] * Nq_t; fz = [acb(0)] * Nq_t
                for o in range(int(c_on[c])):
                    ob = 4 * c + o
                    sm, sk = int(c_osm[ob]), int(c_osk[ob])
                    lm, lk = mr - sm, kr - sk
                    if lm % 3 != 0: continue
                    lmt = lm // 3
                    if abs(lmt) > Mt_t or abs(lk) > Kz_t: continue
                    midx = (lmt + Mt_t) * Skz_t + (lk + Kz_t)
                    swp, dc, sg = int(c_oswp[ob]), int(c_ocnj[ob]), arb(float(c_osgn[ob]))
                    kap = alpha_a * arb(sk)
                    for q in range(Nq_t):
                        def gcu(idx):
                            z = acb(arb(float(cu_r[idx, c, q])), arb(float(cu_i[idx, c, q])))
                            return (z.conjugate() if dc else z) * acb(sg)
                        vp = gcu(1 if swp else 0); vm = gcu(0 if swp else 1); vz = gcu(2)
                        dvp = gcu(4 if swp else 3); dvm = gcu(3 if swp else 4); dvz = gcu(5)
                        dtp = acb(arb(0), arb(sm + 1)) * vp; dtm = acb(arb(0), arb(sm - 1)) * vm; dtz = acb(arb(0), arb(sm)) * vz
                        dzp = acb(arb(0), kap) * vp; dzm = acb(arb(0), kap) * vm; dzz = acb(arb(0), kap) * vz
                        bf = [acb(arb(float(bfr[fi, midx, q])), arb(float(bfi[fi, midx, q]))) for fi in range(12)]
                        adv_p = bf[0] * dvp + bf[1] * dtp + bf[2] * dzp
                        adv_m = bf[0] * dvm + bf[1] * dtm + bf[2] * dzm
                        adv_z = bf[0] * dvz + bf[1] * dtz + bf[2] * dzz
                        if adj == 0:
                            vr = (vp + vm) * acb(half); vth = (vp - vm) * acb(arb(0), -half)
                            fp[q] = fp[q] + adv_p + vr * bf[3] + vth * bf[4] + vz * bf[5]
                            fm[q] = fm[q] + adv_m + vr * bf[6] + vth * bf[7] + vz * bf[8]
                            fz[q] = fz[q] + adv_z + vr * bf[9] + vth * bf[10] + vz * bf[11]
                        else:
                            gt_r = (vp * bf[6] + vm * bf[3]) * acb(half) + vz * bf[9]
                            gt_th = (vp * bf[7] + vm * bf[4]) * acb(half) + vz * bf[10]
                            gt_z = (vp * bf[8] + vm * bf[5]) * acb(half) + vz * bf[11]
                            igt = acb(arb(0), arb(1)) * gt_th
                            fp[q] = fp[q] - adv_p + gt_r + igt
                            fm[q] = fm[q] - adv_m + gt_r - igt
                            fz[q] = fz[q] - adv_z + gt_z
                for q in range(Nq_t):
                    fp[q] = fp[q] * acb(Re_a); fm[q] = fm[q] * acb(Re_a); fz[q] = fz[q] * acb(Re_a)
                for r in range(int(grp_r0[g_i]), int(grp_r1[g_i])):
                    acc = arb(0)
                    for q in range(Nq_t):
                        rup = acb(arb(float(ru_r[0, r, q])), arb(float(ru_i[0, r, q])))
                        rum = acb(arb(float(ru_r[1, r, q])), arb(float(ru_i[1, r, q])))
                        ruz = acb(arb(float(ru_r[2, r, q])), arb(float(ru_i[2, r, q])))
                        dot = half * ((fp[q] * rup.conjugate()).real + (fm[q] * rum.conjugate()).real) + (fz[q] * ruz.conjugate()).real
                        acc = acc + dot * w_a[q]
                    ref_M[r][c] = morb * acc + (arb(1) if int(r_gid[r]) == int(c_gid[c]) else arb(0))
        return ref_M

    for t in range(d["pj_bf_r"].shape[0]):
        ref_M = eval_pj_ref(d["pj_bf_r"][t], d["pj_bf_i"][t], int(d["pj_adj"][t]))
        def chk_pj(tag):
            v = 0
            lo, hi = d[f"pj_{tag}_lo"][t], d[f"pj_{tag}_hi"][t]
            if lo.shape != (nr_t, nc_t) or hi.shape != (nr_t, nc_t):
                return nr_t * nc_t
            for r in range(nr_t):
                for c in range(nc_t):
                    val = ref_M[r][c]
                    loi, hii = float(lo[r, c]), float(hi[r, c])
                    if not (math.isfinite(loi) and math.isfinite(hii) and loi <= hii and bool(arb(loi) <= val) and bool(arb(hii) >= val)):
                        v += 1
            return v
        vc = chk_pj("c"); vro = chk_pj("ro"); vev = chk_pj("ev")
        pj_v += vc; pj_e += nr_t * nc_t
        if vro > 0: pj_ro += 1
        if vev > 0: pj_ev += 1
    print(f"  [G1g Pipe3D Fused Jac (fwd+adj)] viols={pj_v}/{pj_e:,} | RO_mut={pj_ro}/8 | Env_mut={pj_ev}/8", flush=True)

    # 7. 2D Mid-Rad FFT roundtrip (4)
    f2_v = f2_ro = f2_ev = f2_e = 0
    f2_sh = d["f2_in_r"].shape
    _check_clean_tensor("f2_in_r", f2_sh)
    _check_clean_tensor("f2_in_i", f2_sh)
    for tag in ("c", "ro", "ev"):
        for cp in ("rl", "rh", "il", "ih"):
            arr = np.asarray(d[f"f2_{tag}_{cp}"], dtype=np.float64)
            if arr.shape != f2_sh or (tag == "c" and not np.all(np.isfinite(arr))):
                output_shapes_and_finite_ok = False
    for t in range(f2_sh[0]):
        ir, ii = d["f2_in_r"][t], d["f2_in_i"][t]
        sh = ir.shape
        def chk_f2(tag):
            v = 0
            rl, rh, il, ih = d[f"f2_{tag}_rl"][t], d[f"f2_{tag}_rh"][t], d[f"f2_{tag}_il"][t], d[f"f2_{tag}_ih"][t]
            if rl.shape != sh or rh.shape != sh or il.shape != sh or ih.shape != sh:
                return int(np.prod(sh))
            for idx in np.ndindex(sh):
                zr, zi = arb(float(ir[idx])), arb(float(ii[idx]))
                rli, rhi, ili, ihi = float(rl[idx]), float(rh[idx]), float(il[idx]), float(ih[idx])
                if not (math.isfinite(rli) and math.isfinite(rhi) and math.isfinite(ili) and math.isfinite(ihi)
                        and rli <= rhi and ili <= ihi
                        and bool(arb(rli) <= zr) and bool(arb(rhi) >= zr)
                        and bool(arb(ili) <= zi) and bool(arb(ihi) >= zi)):
                    v += 1
            return v
        vc = chk_f2("c"); vro = chk_f2("ro"); vev = chk_f2("ev")
        f2_v += vc; f2_e += int(np.prod(sh))
        if vro > 0: f2_ro += 1
        if vev > 0: f2_ev += 1
    print(f"  [G1h 2D Mid-Rad FFT] viols={f2_v}/{f2_e:,} | RO_mut={f2_ro}/4 | Env_mut={f2_ev}/4", flush=True)

    # 8. Dedicated Point-Input Zero-Envelope RO Mutant Suites (present on sm_80 & sm_90 batteries!)
    point_ro_summary = {}
    point_ro_clean_viols = 0
    point_ro_all_100 = True
    if "conv_pt_ar" in d.files:
        # Check exact output shapes & finiteness on all point-RO suites!
        cpt_sh = d["conv_pt_ar"].shape
        fpt_sh = d["f2_pt_ir"].shape
        opt_sh = d["oz_pt_A"].shape
        ppt_sh = (d["pj_pt_bf_r"].shape[0], nr_t, nc_t)
        for pref, sh_exp, cps in (
            ("conv_pt", cpt_sh, ("rl", "rh", "il", "ih")),
            ("f2_pt", fpt_sh, ("rl", "rh", "il", "ih")),
            ("oz_pt", opt_sh, ("lo", "hi")),
            ("pj_pt", ppt_sh, ("lo", "hi")),
        ):
            for tag in ("c", "ro", "ev"):
                for cp in cps:
                    arr = np.asarray(d[f"{pref}_{tag}_{cp}"], dtype=np.float64)
                    if arr.shape != sh_exp or (tag == "c" and not np.all(np.isfinite(arr))):
                        output_shapes_and_finite_ok = False
        # 8a. conv3d_point_ro
        n_p = cpt_sh[0]
        vc_tot = ro_c = ev_c = 0
        for t in range(n_p):
            ref = arb_cheb_fourier_conv3d_exact(d["conv_pt_ar"][t], d["conv_pt_ai"][t], d["conv_pt_br"][t], d["conv_pt_bi"][t])
            Nx, Nz, Ny = d["conv_pt_ar"][t].shape
            def chk_cp(tag):
                v = 0
                rl, rh, il, ih = d[f"conv_pt_{tag}_rl"][t], d[f"conv_pt_{tag}_rh"][t], d[f"conv_pt_{tag}_il"][t], d[f"conv_pt_{tag}_ih"][t]
                if rl.shape != (Nx, Nz, Ny) or rh.shape != (Nx, Nz, Ny) or il.shape != (Nx, Nz, Ny) or ih.shape != (Nx, Nz, Ny):
                    return Nx * Nz * Ny
                for ix in range(Nx):
                    for iz in range(Nz):
                        for n in range(Ny):
                            z = ref[ix][iz][n]
                            rli, rhi, ili, ihi = float(rl[ix, iz, n]), float(rh[ix, iz, n]), float(il[ix, iz, n]), float(ih[ix, iz, n])
                            if not (math.isfinite(rli) and math.isfinite(rhi) and math.isfinite(ili) and math.isfinite(ihi)
                                    and rli <= rhi and ili <= ihi
                                    and bool(arb(rli) <= z.real) and bool(arb(rhi) >= z.real)
                                    and bool(arb(ili) <= z.imag) and bool(arb(ihi) >= z.imag)):
                                v += 1
                return v
            vc_tot += chk_cp("c")
            if chk_cp("ro") > 0: ro_c += 1
            if chk_cp("ev") > 0: ev_c += 1
        point_ro_clean_viols += vc_tot
        point_ro_summary["conv3d_point_ro"] = f"{ro_c}/{n_p}"
        point_ro_summary["conv3d_point_env"] = f"{ev_c}/{n_p}"
        if n_p != 8 or ro_c != n_p or ev_c != n_p or vc_tot != 0: point_ro_all_100 = False

        # 8b. fft2d_point_ro: exact full 2D DFT (sign +1) in >=266-bit Arb on ALL nonzero input bins,
        #     using exact quarter-turn roots of unity (0, pi/2, pi, 3*pi/2) so Nyquist-only exact inputs
        #     produce zero spurious Arb ball radius!
        n_p = fpt_sh[0]
        vc_tot = ro_c = ev_c = 0
        two_pi_a = arb(2) * arb.pi()
        for t in range(n_p):
            sc_a = arb(float(d["f2_pt_scales"][t]))
            ir_t = d["f2_pt_ir"][t]; ii_t = d["f2_pt_ii"][t]
            sh = ir_t.shape
            N0_f, N1_f, N2_f = sh
            nz_by_q = [[] for _ in range(N2_f)]
            has_nondc = False
            for k0 in range(N0_f):
                for k1 in range(N1_f):
                    for q in range(N2_f):
                        rv, iv = float(ir_t[k0, k1, q]), float(ii_t[k0, k1, q])
                        if rv != 0.0 or iv != 0.0:
                            nz_by_q[q].append((k0, k1, acb(arb(rv), arb(iv))))
                            if k0 != 0 or k1 != 0:
                                has_nondc = True
            if not has_nondc:
                ref_r_dc = [arb(float(ir_t[0, 0, q])) * sc_a for q in range(N2_f)]
                ref_i_dc = [arb(float(ii_t[0, 0, q])) * sc_a for q in range(N2_f)]
                ref_grid = None
            else:
                # Exact 2D DFT X[p0, p1, q] = sc * sum_{k0,k1} x[k0,k1,q] * exp(+2*pi*i*(k0*p0/N0 + k1*p1/N1))
                w0_pow = [_unit_root_exact_acb(r, N0_f, two_pi_a) for r in range(N0_f)]
                w1_pow = [_unit_root_exact_acb(r, N1_f, two_pi_a) for r in range(N1_f)]
                ref_grid = [[[acb(0) for _ in range(N2_f)] for _ in range(N1_f)] for _ in range(N0_f)]
                sc_c = acb(sc_a)
                for q in range(N2_f):
                    terms = nz_by_q[q]
                    if not terms:
                        continue
                    for p0 in range(N0_f):
                        for p1 in range(N1_f):
                            acc_z = acb(0)
                            for (k0, k1, z_in) in terms:
                                acc_z = acc_z + z_in * w0_pow[(k0 * p0) % N0_f] * w1_pow[(k1 * p1) % N1_f]
                            ref_grid[p0][p1][q] = acc_z * sc_c
            def chk_fp(tag):
                v = 0
                rl, rh, il, ih = d[f"f2_pt_{tag}_rl"][t], d[f"f2_pt_{tag}_rh"][t], d[f"f2_pt_{tag}_il"][t], d[f"f2_pt_{tag}_ih"][t]
                if rl.shape != sh or rh.shape != sh or il.shape != sh or ih.shape != sh:
                    return int(np.prod(sh))
                for p0 in range(N0_f):
                    for p1 in range(N1_f):
                        for q in range(N2_f):
                            rr_ref = ref_r_dc[q] if ref_grid is None else ref_grid[p0][p1][q].real
                            ri_ref = ref_i_dc[q] if ref_grid is None else ref_grid[p0][p1][q].imag
                            rli, rhi = float(rl[p0, p1, q]), float(rh[p0, p1, q])
                            ili, ihi = float(il[p0, p1, q]), float(ih[p0, p1, q])
                            if not (math.isfinite(rli) and math.isfinite(rhi) and math.isfinite(ili) and math.isfinite(ihi)
                                    and rli <= rhi and ili <= ihi
                                    and bool(arb(rli) <= rr_ref) and bool(arb(rhi) >= rr_ref)
                                    and bool(arb(ili) <= ri_ref) and bool(arb(ihi) >= ri_ref)):
                                v += 1
                return v
            vc_tot += chk_fp("c")
            if chk_fp("ro") > 0: ro_c += 1
            if chk_fp("ev") > 0: ev_c += 1
        point_ro_clean_viols += vc_tot
        point_ro_summary["fft2d_point_ro"] = f"{ro_c}/{n_p}"
        point_ro_summary["fft2d_point_env"] = f"{ev_c}/{n_p}"
        if n_p != 8 or ro_c != n_p or ev_c != n_p or vc_tot != 0: point_ro_all_100 = False

        # 8c. ozaki2_point_ro (count non-exact trials separately so mathematically exact binary64 products like 2^55+16 are reported transparently)
        n_p = opt_sh[0]
        vc_tot = ro_c = ev_c = non_exact_cnt = 0
        for t in range(n_p):
            A, B = d["oz_pt_A"][t], d["oz_pt_B"][t]; subI = int(d["oz_pt_sub"][t])
            dim = A.shape[0]
            Am = arb_mat([[arb(float(A[i, j])) for j in range(dim)] for i in range(dim)])
            Bm = arb_mat([[arb(float(B[i, j])) for j in range(dim)] for i in range(dim)])
            Cm = Am * Bm
            if subI:
                Im = arb_mat([[arb(1) if i == j else arb(0) for j in range(dim)] for i in range(dim)])
                Cm = Im - Cm
            def chk_op(tag):
                v = 0
                lo, hi = d[f"oz_pt_{tag}_lo"][t], d[f"oz_pt_{tag}_hi"][t]
                if lo.shape != (dim, dim) or hi.shape != (dim, dim):
                    return dim * dim
                for i in range(dim):
                    for j in range(dim):
                        val = Cm[i, j]
                        loi, hii = float(lo[i, j]), float(hi[i, j])
                        if not (math.isfinite(loi) and math.isfinite(hii) and loi <= hii and bool(arb(loi) <= val) and bool(arb(hii) >= val)):
                            v += 1
                return v
            vc_tot += chk_op("c")
            is_exact_f64 = bool(np.max(d["oz_pt_c_hi"][t] - d["oz_pt_c_lo"][t]) == 0.0)
            if not is_exact_f64:
                non_exact_cnt += 1
            if chk_op("ro") > 0: ro_c += 1
            if chk_op("ev") > 0: ev_c += 1
        point_ro_clean_viols += vc_tot
        point_ro_summary["ozaki2_point_ro"] = f"{ro_c}/{non_exact_cnt}"
        point_ro_summary["ozaki2_point_ro_raw"] = f"{ro_c}/{n_p}"
        point_ro_summary["ozaki2_point_env"] = f"{ev_c}/{non_exact_cnt}"
        if n_p != 8 or ro_c != non_exact_cnt or ev_c != non_exact_cnt or non_exact_cnt < 7 or vc_tot != 0: point_ro_all_100 = False

        # 8d. pipe_jac_point_ro
        n_p = d["pj_pt_bf_r"].shape[0]
        vc_tot = ro_c = ev_c = 0
        for t in range(n_p):
            ref_M = eval_pj_ref(d["pj_pt_bf_r"][t], d["pj_pt_bf_i"][t], int(d["pj_pt_adj"][t]))
            def chk_pp(tag):
                v = 0
                lo, hi = d[f"pj_pt_{tag}_lo"][t], d[f"pj_pt_{tag}_hi"][t]
                if lo.shape != (nr_t, nc_t) or hi.shape != (nr_t, nc_t):
                    return nr_t * nc_t
                for r in range(nr_t):
                    for c in range(nc_t):
                        val = ref_M[r][c]
                        loi, hii = float(lo[r, c]), float(hi[r, c])
                        if not (math.isfinite(loi) and math.isfinite(hii) and loi <= hii and bool(arb(loi) <= val) and bool(arb(hii) >= val)):
                            v += 1
                return v
            vc_tot += chk_pp("c")
            if chk_pp("ro") > 0: ro_c += 1
            if chk_pp("ev") > 0: ev_c += 1
        point_ro_clean_viols += vc_tot
        point_ro_summary["pipe_jac_point_ro"] = f"{ro_c}/{n_p}"
        point_ro_summary["pipe_jac_point_env"] = f"{ev_c}/{n_p}"
        if n_p != 8 or ro_c != n_p or ev_c != n_p or vc_tot != 0: point_ro_all_100 = False

        point_ro_summary["trig_point_ro"] = f"{tr_ro}/8"
        point_ro_summary["bg_point_ro"] = f"{bg_ro}/8"
        if tr_ro != 8 or bg_ro != 8:
            point_ro_all_100 = False
        print(f"  [G1i Point-Input RO Mutants] clean_viols={point_ro_clean_viols} | all_100pct={point_ro_all_100} | {point_ro_summary}", flush=True)
    elif require_point_ro:
        raise RuntimeError("Battery NPZ is missing dedicated point-input RO mutant suites!")

    tot_viols = conv_v + oz_v + tr_v + bg_v + pj_v + f2_v + point_ro_clean_viols
    pt_shapes_ok = (
        True if "conv_pt_ar" not in d.files else bool(
            d["conv_pt_ar"].shape == (8, 8, 8, 16)
            and d["f2_pt_ir"].shape == (8, 16, 16, 4)
            and d["f2_pt_ii"].shape == (8, 16, 16, 4)
            and d["oz_pt_A"].shape == (8, 64, 64)
            and d["pj_pt_bf_r"].shape == (8, 12, 25, 16)
        )
    )
    inventory_ok = bool(
        output_shapes_and_finite_ok
        and pj_partition_ok
        and d["conv_a_rl"].shape == (12, 8, 8, 16)
        and d["oz_A"].shape == (12, 64, 64) and oz_sub_cnt == 4 and oz_verified_sub_trials == 4
        and d["trig_xlo"].shape == (8, 128)
        and trig_interior_extrema_count >= 16
        and d["bg_Al"].shape == (8, 32, 32)
        and d["pj_bf_r"].shape == (8, 12, 25, 16)
        and d["f2_in_r"].shape == (4, 16, 16, 12) and d["f2_in_i"].shape == (4, 16, 16, 12)
        and f2_e == 12288
        and pt_shapes_ok
    )
    g1_pass = bool(
        sass_ok and syl_ok and inventory_ok and tot_viols == 0 and oz_sub_v == 0
        and (conv_ev == 12) and (oz_ev == 12) and (tr_ev == 8) and (bg_ev == 8) and (pj_ev == 8) and (f2_ev == 4)
        and (point_ro_all_100 if (require_point_ro or "conv_pt_ar" in d.files) else True)
    )
    return {
        "G1_PASS": g1_pass, "arch": sass.get("arch", "unknown"), "sass_ok": sass_ok, "rn_checked": rn_checked,
        "inventory_ok": inventory_ok, "fft2d_roundtrip_entries_checked": f2_e,
        "ozaki_verified_subnormal_trials": oz_verified_sub_trials,
        "trig_interior_extrema_count": trig_interior_extrema_count,
        "syl_ok": syl_ok, "total_clean_violations": tot_viols,
        "subnormal_ozaki_violations": oz_sub_v,
        "mutants_caught": {
            "conv_ro": f"{conv_ro}/12", "conv_env": f"{conv_ev}/12",
            "oz_ro": f"{oz_ro}/12", "oz_env": f"{oz_ev}/12",
            "trig_ro": f"{tr_ro}/8", "trig_env": f"{tr_ev}/8",
            "bg_ro": f"{bg_ro}/8", "bg_env": f"{bg_ev}/8",
            "pipe_jac_ro": f"{pj_ro}/8", "pipe_jac_env": f"{pj_ev}/8",
            "fft2d_ro": f"{f2_ro}/4", "fft2d_env": f"{f2_ev}/4",
        },
        "point_ro_mutants_caught": point_ro_summary,
        "point_ro_all_100pct": point_ro_all_100 if "conv_pt_ar" in d.files else None,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


class ArbModeReconstructor:
    """
    Reconstructs ANY exact 266-bit Arb Cylindrical Bessel-Stokes eigenmode on demand
    directly from the compact 2 MB mode catalog (pipe_mode_catalog_R128.npz),
    independently re-verifying the Bessel root IVT sign change det(gamma_lo)*det(gamma_hi) < 0!
    """
    KIND_NAMES = {0: "ax_00", 1: "ax_m0", 2: "roll_m0", 3: "sw_0k", 4: "pol_0k", 5: "mk"}

    def __init__(self, cat_npz):
        self.cat = np.load(cat_npz)
        meta, cols = validate_stokes_catalog_npz(self.cat)
        self.alpha_num = meta["alpha_num"]
        self.alpha_den = meta["alpha_den"]
        require_cond(self.alpha_num == 39 and self.alpha_den == 16, f"Expected alpha=39/16, got {self.alpha_num}/{self.alpha_den}", ValueError)
        self.alpha_a = arb(self.alpha_num) / arb(self.alpha_den)
        self.N_q = meta["N_q"]
        self.N_half_cc = meta["N_half_cc"]
        self.N_cc = meta["N_cc"]
        self.M_g = meta["M_g"]
        self.N_tr = meta["N_tr"]
        if self.N_tr < 48:
            self.N_tr = 48
        self.r_q_a, self.w_q_a = build_gauss_legendre_01_arb(self.N_q)
        self.r_cc_a, self.w_cc_a, self.Tev_a, self.Tod_a = build_half_cheb_dct_arb_local(self.N_half_cc, self.M_g)
        self.Gev_a, self.God_a = build_weighted_cheb_gram_arb(self.M_g)
        self.m = cols["m"]
        self.k = cols["k"]
        self.kind_code = cols["kind_code"]
        self.has_p1 = cols["has_p1"]
        self.M_orb = cols["M_orb"]
        self.s_ref = cols["s_ref"]
        self.gamma_lo, self.gamma_hi = cols["gamma_lo"], cols["gamma_hi"]
        self.lam_lo, self.lam_hi = cols["lam_lo"], cols["lam_hi"]
        self._cache = {}
        self._I_cache = {}
        self.ivt_roots_verified = 0
        self.ivt_root_p0_set = set()

    def _get_I_arrays(self, m, k, grid_tag):
        key = (m, k, grid_tag)
        if key in self._I_cache:
            return self._I_cache[key]
        r_a = self.r_q_a if grid_tag == "q" else self.r_cc_a
        n = len(r_a)
        kap_a = arb(k) * self.alpha_a
        half = arb(1) / arb(2)
        if m == 0:
            I0_k = kap_a.bessel_i(arb(0)); I1_k = kap_a.bessel_i(arb(1))
            rho1 = I1_k / I0_k
            I0_r = [(kap_a * rq).bessel_i(arb(0)) / I0_k for rq in r_a]
            I1_r = [(kap_a * rq).bessel_i(arb(1)) / I0_k for rq in r_a]
            dI0_r = [kap_a * I1_r[q] for q in range(n)]
            dI1_r = [kap_a * I0_r[q] - I1_r[q] / r_a[q] for q in range(n)]
            res = (rho1, I0_r, I1_r, dI0_r, dI1_r)
        else:
            Im1_k = kap_a.bessel_i(arb(m - 1))
            Im0_k = kap_a.bessel_i(arb(m))
            Imp1_k = kap_a.bessel_i(arb(m + 1))
            rho_0 = Im0_k / Im1_k; rho_p = Imp1_k / Im1_k
            Imm_r = [(kap_a * r_a[q]).bessel_i(arb(m - 1)) / Im1_k for q in range(n)]
            Im_r = [(kap_a * r_a[q]).bessel_i(arb(m)) / Im1_k for q in range(n)]
            Imp_r = [(kap_a * r_a[q]).bessel_i(arb(m + 1)) / Im1_k for q in range(n)]
            dImm_r = [kap_a * Im_r[q] + (arb(m - 1) / r_a[q]) * Imm_r[q] for q in range(n)]
            dIm_r = [half * kap_a * (Imm_r[q] + Imp_r[q]) for q in range(n)]
            dImp_r = [kap_a * Im_r[q] - (arb(m + 1) / r_a[q]) * Imp_r[q] for q in range(n)]
            res = (rho_0, rho_p, Imm_r, Im_r, Imp_r, dImm_r, dIm_r, dImp_r)
        self._I_cache[key] = res
        return res

    def _refine_and_verify_root(self, p0_i):
        m = int(self.m[p0_i]); k = int(self.k[p0_i])
        kind = self.KIND_NAMES[int(self.kind_code[p0_i])]
        kap_a = arb(k) * self.alpha_a
        g_lo = arb(float(self.gamma_lo[p0_i])); g_hi = arb(float(self.gamma_hi[p0_i]))
        if kind == "ax_00":
            fn = lambda g: g.bessel_j(arb(0))
        elif kind == "ax_m0":
            fn = lambda g: g.bessel_j(arb(m))
        elif kind == "roll_m0":
            fn = lambda g: g.bessel_j(arb(m + 1))
        elif kind == "sw_0k":
            fn = lambda g: g.bessel_j(arb(1))
        elif kind == "pol_0k":
            rho1 = self._get_I_arrays(0, k, "q")[0]
            fn = lambda g: g.bessel_j(arb(1)) - (g / kap_a) * g.bessel_j(arb(0)) * rho1
        else:
            rho_0, rho_p = self._get_I_arrays(m, k, "q")[:2]
            fn = lambda g: (arb(2) * kap_a / g) * g.bessel_j(arb(m + 1)) * g.bessel_j(arb(m - 1)) * rho_0 - g.bessel_j(arb(m)) * (rho_p * g.bessel_j(arb(m - 1)) - g.bessel_j(arb(m + 1)))
        # Strict IVT sign change check on the stored binary64 bracket [g_lo, g_hi]!
        fa, fb = fn(g_lo), fn(g_hi)
        if not bool(fa * fb < 0):
            raise AssertionError(f"Bessel root IVT FAILED for p0={p0_i} (m={m}, k={k}, kind={kind})")
        # Tighten to 1e-40 ball strictly inside [g_lo, g_hi] by 4 Newton steps + IVT!
        g = (g_lo + g_hi) / arb(2)
        dg = arb(1e-18)
        for _ in range(5):
            gm = arb(g.mid())
            f0 = fn(gm)
            if float(abs(f0).upper()) < 1e-50:
                break
            fp = (fn(gm + dg) - fn(gm - dg)) / (arb(2) * dg)
            g = gm - f0 / fp
        gm = arb(g.mid())
        eps = arb(10) ** (-40)
        a, b = gm - eps, gm + eps
        require_cond(bool(a >= g_lo) and bool(b <= g_hi) and bool(fn(a) * fn(b) < 0), f"Tightened IVT failed at p0={p0_i}")
        self.ivt_roots_verified += 1
        self.ivt_root_p0_set.add(int(p0_i))
        return a.union(b)

    def get_mode(self, p0_i, ph_i, grid_tag="q", need_deriv=False):
        p0_i = int(p0_i); ph_i = int(ph_i)
        if not (0 <= p0_i < len(self.m)):
            raise ValueError(f"Mode index p0={p0_i} out of bounds [0, {len(self.m)})!")
        if ph_i not in (0, 1) or ph_i > int(self.has_p1[p0_i]):
            raise ValueError(f"Invalid mode phase ph={ph_i} for p0={p0_i} (has_p1={int(self.has_p1[p0_i])})!")
        ckey = (p0_i, grid_tag, bool(need_deriv))
        if ckey not in self._cache:
            m = int(self.m[p0_i]); k = int(self.k[p0_i])
            kind = self.KIND_NAMES[int(self.kind_code[p0_i])]
            M_orb = float(self.M_orb[p0_i]); s_ref = float(self.s_ref[p0_i])
            morb_ex = exact_m_orb(m, k)
            require_cond(M_orb == float(morb_ex), f"M_orb exact mismatch at p0={p0_i} (m={m},k={k}): {M_orb!r} != {morb_ex}", ValueError)
            require_cond(s_ref == exact_s_ref(k), f"s_ref exact mismatch at p0={p0_i} (k={k}): {s_ref!r} != {exact_s_ref(k)}", ValueError)
            kap_a = arb(k) * self.alpha_a
            half = arb(1) / arb(2); i_u = acb(arb(0), arb(1))
            g_a = self._refine_and_verify_root(p0_i)
            lam_a = g_a * g_a + kap_a * kap_a
            require_cond(bool(arb(float(self.lam_lo[p0_i])) <= lam_a) and bool(arb(float(self.lam_hi[p0_i])) >= lam_a), f"lam bracket enclosure failed at p0={p0_i}")

            def eval_on_grid(gt, nd):
                r_a = self.r_q_a if gt == "q" else self.r_cc_a
                n = len(r_a)
                m_a, mp1_a, mm1_a = arb(m), arb(m + 1), arb(m - 1)
                jm1, jm, jp1 = [None] * n, [None] * n, [None] * n
                djm1 = [None] * n if nd else None
                djm = [None] * n if nd else None
                djp1 = [None] * n if nd else None
                for q in range(n):
                    rq = r_a[q]; gr = g_a * rq
                    vm = gr.bessel_j(m_a); vp = gr.bessel_j(mp1_a)
                    vmm = -vp if m == 0 else gr.bessel_j(mm1_a)
                    jm1[q], jm[q], jp1[q] = vmm, vm, vp
                    if nd:
                        djm1[q] = -g_a * vm + (mm1_a / rq) * vmm
                        djm[q] = half * g_a * (vmm - vp)
                        djp1[q] = g_a * vm - (mp1_a / rq) * vp
                z0 = [acb(0)] * n
                l2_sq = None
                if kind in ("ax_00", "ax_m0"):
                    up, um, uz = z0, z0, [acb(v) for v in jm]
                    dup, dum, duz = (z0, z0, [acb(v) for v in djm]) if nd else (None, None, None)
                    l2_sq = compute_bessel_mode_l2_sq_lommel_arb(kind, m, g_a)
                elif kind == "roll_m0":
                    jmm1 = g_a.bessel_j(arb(m - 1))
                    up = [acb(v) for v in jp1]
                    um = [acb(jm1[q] - jmm1 * (r_a[q] ** (m - 1))) for q in range(n)]
                    uz = z0
                    if nd:
                        dup = [acb(v) for v in djp1]
                        dum = [acb(djm1[q] - jmm1 * arb(m - 1) * (r_a[q] ** (m - 2))) for q in range(n)]
                        duz = z0
                    else:
                        dup = dum = duz = None
                    l2_sq = compute_bessel_mode_l2_sq_lommel_arb("roll_m0", m, g_a, jmm1=jmm1)
                elif kind == "sw_0k":
                    up = [i_u * acb(v) for v in jp1]; um = [(-i_u) * acb(v) for v in jp1]; uz = z0
                    if nd:
                        dup = [i_u * acb(v) for v in djp1]; dum = [(-i_u) * acb(v) for v in djp1]; duz = z0
                    else:
                        dup = dum = duz = None
                    l2_sq = compute_bessel_mode_l2_sq_lommel_arb("sw_0k", 0, g_a)
                elif kind == "pol_0k":
                    rho1, I0_r, I1_r, dI0_r, dI1_r = self._get_I_arrays(0, k, gt)
                    j1g = g_a.bessel_j(arb(1))
                    cp = rho1; p_sc = -j1g; cz_im = (g_a / kap_a) * cp; cz = i_u * acb(cz_im)
                    up = [acb(cp * jp1[q] + p_sc * I1_r[q]) for q in range(n)]
                    um = up
                    uz = [cz * acb(jm[q]) + i_u * acb(p_sc * I0_r[q]) for q in range(n)]
                    if nd:
                        dup = [acb(cp * djp1[q] + p_sc * dI1_r[q]) for q in range(n)]
                        dum = dup
                        duz = [cz * acb(djm[q]) + i_u * acb(p_sc * dI0_r[q]) for q in range(n)]
                    else:
                        dup = dum = duz = None
                    I0_k = kap_a.bessel_i(arb(0))
                    l2_sq = compute_bessel_mode_l2_sq_lommel_arb("pol_0k", 0, g_a, kap_a=kap_a, cp=cp, p_sc=p_sc, cz_im=cz_im, denom_I=I0_k)
                else:
                    rho_0, rho_p, Imm_r, Im_r, Imp_r, dImm_r, dIm_r, dImp_r = self._get_I_arrays(m, k, gt)
                    jp_g = g_a.bessel_j(arb(m + 1)); jmm_g = g_a.bessel_j(arb(m - 1))
                    cp = rho_p * jmm_g; cm = jp_g; p_sc = -(jp_g * jmm_g)
                    mags = [float(abs(cp).mid()), float(abs(cm).mid()), float(abs(p_sc).mid())]
                    if [float(cp.mid()), float(cm.mid()), float(p_sc.mid())][int(np.argmax(mags))] < 0:
                        cp, cm, p_sc = -cp, -cm, -p_sc
                    cz_im = (half * g_a / kap_a) * (cp - cm)
                    cz = i_u * acb(cz_im)
                    up = [acb(cp * jp1[q] + p_sc * Imp_r[q]) for q in range(n)]
                    um = [acb(cm * jm1[q] + p_sc * Imm_r[q]) for q in range(n)]
                    uz = [cz * acb(jm[q]) + i_u * acb(p_sc * Im_r[q]) for q in range(n)]
                    if nd:
                        dup = [acb(cp * djp1[q] + p_sc * dImp_r[q]) for q in range(n)]
                        dum = [acb(cm * djm1[q] + p_sc * dImm_r[q]) for q in range(n)]
                        duz = [cz * acb(djm[q]) + i_u * acb(p_sc * dIm_r[q]) for q in range(n)]
                    else:
                        dup = dum = duz = None
                    Im1_k = kap_a.bessel_i(arb(m - 1))
                    l2_sq = compute_bessel_mode_l2_sq_lommel_arb("mk", m, g_a, kap_a=kap_a, cp=cp, cm=cm, p_sc=p_sc, cz_im=cz_im, denom_I=Im1_k)
                return up, um, uz, dup, dum, duz, l2_sq

            # Exact continuous analytical Lommel V-normalization (ZERO quadrature error!)
            up, um, uz, dup, dum, duz, l2_sq = eval_on_grid(grid_tag, need_deriv)
            scale_a = arb(1) / (lam_a * arb(M_orb) * l2_sq).sqrt()
            n = len(up)
            rec = {
                "m": m, "k": k, "M_orb": M_orb, "s_ref": s_ref,
                "up": [up[q] * scale_a for q in range(n)],
                "um": [um[q] * scale_a for q in range(n)],
                "uz": [uz[q] * scale_a for q in range(n)],
            }
            if need_deriv:
                rec["dup"] = [dup[q] * scale_a for q in range(n)]
                rec["dum"] = [dum[q] * scale_a for q in range(n)]
                rec["duz"] = [duz[q] * scale_a for q in range(n)]
            self._cache[ckey] = rec

        base = self._cache[ckey]
        if ph_i == 0:
            return base
        i_u = acb(arb(0), arb(1))
        out = {
            "m": base["m"], "k": base["k"], "M_orb": base["M_orb"], "s_ref": base["s_ref"],
            "up": [i_u * z for z in base["up"]],
            "um": [i_u * z for z in base["um"]],
            "uz": [i_u * z for z in base["uz"]],
        }
        if need_deriv:
            out["dup"] = [i_u * z for z in base["dup"]]
            out["dum"] = [i_u * z for z in base["dum"]]
            out["duz"] = [i_u * z for z in base["duz"]]
        return out


def build_base_field_arb_for_modes(u0_npz_path, c_bar, alpha_a, r_a_list, needed_signed_mks):
    """Evaluate exact 266-bit Arb base field bf[0..11] ONLY for needed signed (lm, lk) modes from raw u0 poly!"""
    u0 = np.load(u0_npz_path)
    pf_u0 = validate_poly_field_npz(u0, tag=os.path.basename(str(u0_npz_path)))
    mk_m = pf_u0["mk_m"]
    mk_k = pf_u0["mk_k"]
    mk_nb = pf_u0["mk_nb"]
    cr_a, ci_a = pf_u0["coeffs_re"], pf_u0["coeffs_im"]
    u0_map = {(int(mk_m[i]), int(mk_k[i])): i for i in range(len(mk_m))}
    half = arb(1) / arb(2)
    N_r = len(r_a_list)

    # Identify unique unsigned (|lm|, |lk|) orbits needed
    unsigned_needed = sorted(set((abs(lm), abs(lk)) for (lm, lk) in needed_signed_mks if (abs(lm), abs(lk)) in u0_map))
    eval_cache = {}
    for (m, k) in unsigned_needed:
        oi = u0_map[(m, k)]
        nb = int(mk_nb[oi])
        eval_cache[(m, k)] = eval_exact_poly_field_mk_arb(m, k, alpha_a, cr_a[oi, :nb], ci_a[oi, :nb], r_a_list)

    bf_map = {}
    for (sm, sk) in needed_signed_mks:
        m, k = abs(sm), abs(sk)
        if (m, k) not in eval_cache:
            continue
        ev = eval_cache[(m, k)]
        s_ref = arb(1 if (k % 2 == 0) else -1)
        # Map canonical (m >= 0, k >= 0) -> signed (sm, sk)
        if sm >= 0 and sk >= 0:
            swp, dc, sg = False, False, arb(1)
        elif sm < 0 and sk >= 0:
            swp, dc, sg = True, False, s_ref
        elif sm <= 0 and sk < 0:
            swp, dc, sg = True, True, arb(1)
        else:  # sm > 0 and sk < 0
            swp, dc, sg = False, True, s_ref
        kap_s = arb(sk) * alpha_a
        cols = [[acb(0)] * N_r for _ in range(12)]
        for q in range(N_r):
            def xf(a):
                return (a.conjugate() if dc else a) * acb(sg)
            vp = xf(ev["um"][q] if swp else ev["up"][q])
            vm = xf(ev["up"][q] if swp else ev["um"][q])
            vz = xf(ev["uz"][q])
            dvp = xf(ev["dum"][q] if swp else ev["dup"][q])
            dvm = xf(ev["dup"][q] if swp else ev["dum"][q])
            dvz = xf(ev["duz"][q])
            vpor = xf(ev["um_over_r"][q] if swp else ev["up_over_r"][q])
            vmor = xf(ev["up_over_r"][q] if swp else ev["um_over_r"][q])
            vzor = xf(ev["uz_over_r"][q])
            vr = (vp + vm) * acb(half)
            vth_or = (vpor - vmor) * acb(arb(0), -half)
            ueff = vz
            druz = dvz
            if sm == 0 and sk == 0:
                rq = r_a_list[q]
                ueff = ueff + acb(arb(1) - rq * rq - arb(c_bar))
                druz = druz + acb(arb(-2) * rq)
            dtup = acb(arb(0), arb(sm + 1)) * vpor
            dtum = acb(arb(0), arb(sm - 1)) * vmor
            dtuz = acb(arb(0), arb(sm)) * vzor
            dzup = acb(arb(0), kap_s) * vp
            dzum = acb(arb(0), kap_s) * vm
            dzuz = acb(arb(0), kap_s) * vz
            vals12 = [vr, vth_or, ueff, dvp, dtup, dzup, dvm, dtum, dzum, druz, dtuz, dzuz]
            for fi in range(12):
                cols[fi][q] = vals12[fi]
        bf_map[(sm, sk)] = cols
    return bf_map


_U2_F64 = 2.0 ** -52  # nextafter(|z|*2^-52, +inf) > |fl(op) - exact(op)| for ALL finite f64 (+,-,*, normal & subnormal)
_CPU_TWIDDLE_CACHE = {}


def _ru_add_arr(a, b):
    return np.nextafter(a + b, np.inf)


def _ru_mul_arr(a, b):
    return np.nextafter(a * b, np.inf)


def _op_err_arr(z):
    return np.nextafter(np.abs(z) * _U2_F64, np.inf)


def _c_mul_mr(ar, arr, ai, air, br, brr, bi, bir):
    """Rigorous IEEE-754 midpoint-radius complex multiplication on CPU."""
    p1 = ar * br; e1 = _op_err_arr(p1)
    p2 = ai * bi; e2 = _op_err_arr(p2)
    cr = p1 - p2; e_cr = _op_err_arr(cr)
    p3 = ar * bi; e3 = _op_err_arr(p3)
    p4 = ai * br; e4 = _op_err_arr(p4)
    ci = p3 + p4; e_ci = _op_err_arr(ci)
    a_r_hi = _ru_add_arr(np.abs(ar), arr)
    a_i_hi = _ru_add_arr(np.abs(ai), air)
    b_r_abs = np.abs(br); b_i_abs = np.abs(bi)
    crr = _ru_add_arr(
        _ru_add_arr(_ru_mul_arr(a_r_hi, brr), _ru_mul_arr(arr, b_r_abs)),
        _ru_add_arr(_ru_mul_arr(a_i_hi, bir), _ru_mul_arr(air, b_i_abs)),
    )
    crr = _ru_add_arr(crr, _ru_add_arr(_ru_add_arr(e1, e2), e_cr))
    cir = _ru_add_arr(
        _ru_add_arr(_ru_mul_arr(a_r_hi, bir), _ru_mul_arr(arr, b_i_abs)),
        _ru_add_arr(_ru_mul_arr(a_i_hi, brr), _ru_mul_arr(air, b_r_abs)),
    )
    cir = _ru_add_arr(cir, _ru_add_arr(_ru_add_arr(e3, e4), e_ci))
    return cr, crr, ci, cir


def _c_add_mr(ar, arr, ai, air, br, brr, bi, bir):
    cr = ar + br; e_cr = _op_err_arr(cr)
    ci = ai + bi; e_ci = _op_err_arr(ci)
    return cr, _ru_add_arr(_ru_add_arr(arr, brr), e_cr), ci, _ru_add_arr(_ru_add_arr(air, bir), e_ci)


def _c_sub_mr(ar, arr, ai, air, br, brr, bi, bir):
    cr = ar - br; e_cr = _op_err_arr(cr)
    ci = ai - bi; e_ci = _op_err_arr(ci)
    return cr, _ru_add_arr(_ru_add_arr(arr, brr), e_cr), ci, _ru_add_arr(_ru_add_arr(air, bir), e_ci)


def _get_arb_twiddles_cpu(N, sign):
    key = (N, sign)
    if key in _CPU_TWIDDLE_CACHE:
        return _CPU_TWIDDLE_CACHE[key]
    old_dps = ctx.dps
    ctx.dps = 80
    tw = {}
    m = 2
    two_pi = arb(2) * arb.pi()
    while m <= N:
        half = m // 2
        wr_m = np.empty(half, dtype=np.float64); wr_r = np.empty(half, dtype=np.float64)
        wi_m = np.empty(half, dtype=np.float64); wi_r = np.empty(half, dtype=np.float64)
        for j in range(half):
            ang = arb(sign) * two_pi * arb(j) / arb(m)
            c_lo, c_hi = arb_to_f64_iv(ang.cos())
            s_lo, s_hi = arb_to_f64_iv(ang.sin())
            cm = 0.5 * (c_lo + c_hi); sm = 0.5 * (s_lo + s_hi)
            cr = 0.0 if c_lo == c_hi else max(math.nextafter(abs(c_hi - cm), math.inf), math.nextafter(abs(cm - c_lo), math.inf))
            sr = 0.0 if s_lo == s_hi else max(math.nextafter(abs(s_hi - sm), math.inf), math.nextafter(abs(sm - s_lo), math.inf))
            require_cond(bool(arb(cm) - arb(cr) <= ang.cos()) and bool(arb(cm) + arb(cr) >= ang.cos()), "CPU FFT cos twiddle enclosure failed")
            require_cond(bool(arb(sm) - arb(sr) <= ang.sin()) and bool(arb(sm) + arb(sr) >= ang.sin()), "CPU FFT sin twiddle enclosure failed")
            wr_m[j], wr_r[j], wi_m[j], wi_r[j] = cm, cr, sm, sr
        tw[m] = (wr_m, wr_r, wi_m, wi_r)
        m <<= 1
    ctx.dps = old_dps
    _CPU_TWIDDLE_CACHE[key] = tw
    return tw


def _bit_reverse_perm_cpu(N):
    bits = N.bit_length() - 1
    perm = np.empty(N, dtype=np.intp)
    for i in range(N):
        r = 0; x = i
        for _ in range(bits):
            r = (r << 1) | (x & 1)
            x >>= 1
        perm[i] = r
    return perm


def fft1d_mr_axis0_cpu(ar, arr, ai, air, sign):
    """Rigorous outward-rounded radix-2 Cooley-Tukey 1D FFT along axis 0 on CPU (Arb-certified twiddles)."""
    N = ar.shape[0]
    require_cond((N & (N - 1)) == 0 and N > 0, f"FFT length must be positive power of 2, got {N}", ValueError)
    perm = _bit_reverse_perm_cpu(N)
    xr, xrr, xi, xir = ar[perm].copy(), arr[perm].copy(), ai[perm].copy(), air[perm].copy()
    tw = _get_arb_twiddles_cpu(N, sign)
    rest = xr.shape[1:]; extra_ndim = len(rest)
    m = 2
    while m <= N:
        half = m // 2; groups = N // m
        xr = xr.reshape((groups, 2, half) + rest); xrr = xrr.reshape((groups, 2, half) + rest)
        xi = xi.reshape((groups, 2, half) + rest); xir = xir.reshape((groups, 2, half) + rest)
        wr_m, wr_r, wi_m, wi_r = tw[m]
        tw_shape = (1, half) + (1,) * extra_ndim
        tr, trr, ti, tir = _c_mul_mr(
            xr[:, 1], xrr[:, 1], xi[:, 1], xir[:, 1],
            wr_m.reshape(tw_shape), wr_r.reshape(tw_shape),
            wi_m.reshape(tw_shape), wi_r.reshape(tw_shape),
        )
        ur, urr, ui, uir = xr[:, 0], xrr[:, 0], xi[:, 0], xir[:, 0]
        yr0, yrr0, yi0, yir0 = _c_add_mr(ur, urr, ui, uir, tr, trr, ti, tir)
        yr1, yrr1, yi1, yir1 = _c_sub_mr(ur, urr, ui, uir, tr, trr, ti, tir)
        xr = np.stack([yr0, yr1], axis=1).reshape((N,) + rest)
        xrr = np.stack([yrr0, yrr1], axis=1).reshape((N,) + rest)
        xi = np.stack([yi0, yi1], axis=1).reshape((N,) + rest)
        xir = np.stack([yir0, yir1], axis=1).reshape((N,) + rest)
        m <<= 1
    return xr, xrr, xi, xir


def fft2d_mr_cpu(ar, arr, ai, air, sign, scale=1.0):
    """Rigorous outward-rounded 2D FFT along axes (0, 1) of shape (Nth, Nz, Nq) on CPU."""
    xr, xrr, xi, xir = fft1d_mr_axis0_cpu(ar, arr, ai, air, sign)
    xr, xrr, xi, xir = fft1d_mr_axis0_cpu(
        np.swapaxes(xr, 0, 1), np.swapaxes(xrr, 0, 1),
        np.swapaxes(xi, 0, 1), np.swapaxes(xir, 0, 1),
        sign,
    )
    xr = np.swapaxes(xr, 0, 1); xrr = np.swapaxes(xrr, 0, 1)
    xi = np.swapaxes(xi, 0, 1); xir = np.swapaxes(xir, 0, 1)
    if scale != 1.0:
        xr = xr * scale; xi = xi * scale
        xrr = _ru_add_arr(_ru_mul_arr(xrr, abs(scale)), _op_err_arr(xr))
        xir = _ru_add_arr(_ru_mul_arr(xir, abs(scale)), _op_err_arr(xi))
    return xr, xrr, xi, xir


def compute_full_pde_residual_cpu(sol_npz_path, Re_P_expected, c_bar_expected, j01_a, alpha_num=39, alpha_den=16, N_q_res=176, N_tr_res=92):
    """
    COMPLETE zero-GPU CPU all-orbit PDE residual bound ||F(u_bar, c_bar)||_{V^*}
    computed directly from raw binary64 polynomial file data/n3_Re*_exact_poly.npz:
      1. 266-bit Arb exact evaluation of u_bar, grad u_bar, -Delta u_bar on N_q_res=176
         Gauss-Legendre nodes in x = 2*r^2 - 1 (exact up to deg 351 in r^2).
      2. Rigorous outward-rounded CPU 2D Mid-Rad Radix-2 FFT (Arb-certified twiddles,
         zero PocketFFT/GPU trust) on zero-aliasing (Nth_r, Nz_r, 176) grid + outward-rounded
         pointwise nonlinear advection Re_P * (u_bar . nabla u_bar + ...).
      3. Rigorous 266-bit Arb complementary-energy witness (for every orbit with Poincare > 1e-11)
         or outward-rounded Poincare bound across EVERY canonical output orbit up to (2*m_max, 2*k_max).
    Feeds Y_0 DIRECTLY in Theorem 1.1 (GPU residual is comparison-only).
    """
    t0 = time.perf_counter()
    ctx.dps = 80
    sol = np.load(sol_npz_path)
    Re_P = float(sol["Re_P"]); c_bar = float(sol["c_bar"])
    require_cond(abs(Re_P - float(Re_P_expected)) == 0.0, f"Re_P mismatch: sol={Re_P} vs cert={Re_P_expected}", ValueError)
    require_cond(abs(c_bar - float(c_bar_expected)) == 0.0, f"c_bar mismatch: sol={c_bar} vs cert={c_bar_expected}", ValueError)
    alpha_a = arb(alpha_num) / arb(alpha_den)
    half = arb(1) / arb(2)

    x_gl_a, w_gl_a = build_gauss_legendre_arb(N_q_res)
    r2_gl_a = [(xq + arb(1)) * half for xq in x_gl_a]
    r_gl_a = [r2q.sqrt() for r2q in r2_gl_a]
    w_mu_a = [wq * half for wq in w_gl_a]
    r_gl_fp = np.array([float(r.mid()) for r in r_gl_a], dtype=np.float64)
    w_mu_fp = np.array([float(w.mid()) for w in w_mu_a], dtype=np.float64)
    j01_lo_f = arb_to_f64_iv(j01_a)[0]

    pf_sol = validate_poly_field_npz(sol, tag=os.path.basename(str(sol_npz_path)))
    mk_m = pf_sol["mk_m"]
    mk_k = pf_sol["mk_k"]
    mk_nb = pf_sol["mk_nb"]
    cr_a, ci_a = pf_sol["coeffs_re"], pf_sol["coeffs_im"]
    # Strictly enforce radial quadrature exactness for |r_{m,k}|^2 in s = r^2 on N_q_res Gauss-Legendre nodes!
    res_sq_deg_s = max(pf_sol["max_deg_r_lap"], max(pf_sol["max_deg_r_u"], 2) + max(pf_sol["max_deg_r_grad"], 1))
    if res_sq_deg_s > 2 * N_q_res - 1:
        raise ValueError(
            f"Unsupported polynomial degree for GL{N_q_res} residual quadrature in {sol_npz_path}: "
            f"|r|^2 has deg_s={res_sq_deg_s} > {2 * N_q_res - 1}!"
        )
    m_max = int(np.max(mk_m)); k_max = int(np.max(mk_k))
    Nth_r = 1 << int(math.ceil(math.log2(max(32, 2 * (2 * m_max // 3) + 4))))
    Nz_r = 1 << int(math.ceil(math.log2(max(32, 2 * (2 * k_max) + 4))))

    max_b_nr = {}
    for oi in range(len(mk_m)):
        m = int(mk_m[oi]); k = int(mk_k[oi]); nb = int(mk_nb[oi])
        N_r = nb if (m == 0) else (nb // 2 if k == 0 else (nb + 1) // 2)
        b = max(0, m - 1)
        max_b_nr[b] = max(max_b_nr.get(b, 0), N_r + 2)
    jac_mats = build_jacobi_arb_mat_cache(x_gl_a, max_b_nr)

    names = ["ur", "uth", "ueff", "drup", "dtup", "dzup", "druz", "dtuz", "dzuz", "mlap_p", "mlap_m", "mlap_z"]
    sp_mr = {nm: np.zeros((Nth_r, Nz_r, N_q_res), dtype=np.float64) for nm in names}
    sp_rr = {nm: np.zeros((Nth_r, Nz_r, N_q_res), dtype=np.float64) for nm in names}
    sp_mi = {nm: np.zeros((Nth_r, Nz_r, N_q_res), dtype=np.float64) for nm in names}
    sp_ri = {nm: np.zeros((Nth_r, Nz_r, N_q_res), dtype=np.float64) for nm in names}

    for oi in range(len(mk_m)):
        m = int(mk_m[oi]); k = int(mk_k[oi]); nb = int(mk_nb[oi])
        ev = eval_exact_poly_field_mk_arb_fast(m, k, alpha_a, cr_a[oi, :nb], ci_a[oi, :nb], r_gl_a, r2_gl_a, jac_mats)
        s_ref = arb(1 if (k % 2 == 0) else -1)
        orbs = [(m, k, False, False, arb(1))]
        if m > 0: orbs.append((-m, k, True, False, s_ref))
        if k > 0: orbs.append((-m, -k, True, True, arb(1)))
        if m > 0 and k > 0: orbs.append((m, -k, False, True, s_ref))
        for (sm, sk, swp, dc, sg) in orbs:
            im = (sm // 3) % Nth_r; ik = sk % Nz_r
            kap_s = arb(sk) * alpha_a
            for q in range(N_q_res):
                def xf(a): return (a.conjugate() if dc else a) * acb(sg)
                vp = xf(ev["um"][q] if swp else ev["up"][q]); vm = xf(ev["up"][q] if swp else ev["um"][q]); vz = xf(ev["uz"][q])
                dvp = xf(ev["dum"][q] if swp else ev["dup"][q]); dvz = xf(ev["duz"][q])
                vpor = xf(ev["um_over_r"][q] if swp else ev["up_over_r"][q]); vzor = xf(ev["uz_over_r"][q])
                lp = xf(ev["lap_m"][q] if swp else ev["lap_p"][q]); lm = xf(ev["lap_p"][q] if swp else ev["lap_m"][q]); lz = xf(ev["lap_z"][q])
                rq = r_gl_a[q]
                vr = (vp + vm) * acb(half)
                vth = (vp - vm) * acb(arb(0), -half)
                ueff = vz + (acb(arb(1) - rq * rq - arb(c_bar)) if (sm == 0 and sk == 0) else acb(0))
                druz = dvz + (acb(arb(-2) * rq) if (sm == 0 and sk == 0) else acb(0))
                vals = [vr, vth, ueff, dvp, acb(arb(0), arb(sm + 1)) * vpor, acb(arb(0), kap_s) * vp,
                        druz, acb(arb(0), arb(sm)) * vzor, acb(arb(0), kap_s) * vz, -lp, -lm, -lz]
                for nm, zv in zip(names, vals):
                    rl, rh, il, ih = acb_to_f64_iv(zv)
                    mr_v = 0.5 * (rl + rh); mi_v = 0.5 * (il + ih)
                    sp_mr[nm][im, ik, q] = mr_v
                    sp_rr[nm][im, ik, q] = max(math.nextafter(abs(rh - mr_v), math.inf), math.nextafter(abs(mr_v - rl), math.inf))
                    sp_mi[nm][im, ik, q] = mi_v
                    sp_ri[nm][im, ik, q] = max(math.nextafter(abs(ih - mi_v), math.inf), math.nextafter(abs(mi_v - il), math.inf))

    ph = {nm: fft2d_mr_cpu(sp_mr[nm], sp_rr[nm], sp_mi[nm], sp_ri[nm], +1, scale=1.0) for nm in names[:9]}

    def mac3_mr(t1, t2, t3):
        c = _c_mul_mr(*t1[0], *t1[1])
        c = _c_add_mr(*c, *_c_mul_mr(*t2[0], *t2[1]))
        c = _c_add_mr(*c, *_c_mul_mr(*t3[0], *t3[1]))
        mr = c[0] * Re_P; mi = c[2] * Re_P
        rr = _ru_add_arr(_ru_mul_arr(c[1], abs(Re_P)), _op_err_arr(mr))
        ri = _ru_add_arr(_ru_mul_arr(c[3], abs(Re_P)), _op_err_arr(mi))
        return mr, rr, mi, ri

    np_p = mac3_mr((ph["ur"], ph["drup"]), (ph["uth"], ph["dtup"]), (ph["ueff"], ph["dzup"]))
    nz_p = mac3_mr((ph["ur"], ph["druz"]), (ph["uth"], ph["dtuz"]), (ph["ueff"], ph["dzuz"]))
    nm_p = (np_p[0], np_p[1], -np_p[2], np_p[3])
    del ph

    inv_sc = 1.0 / float(Nth_r * Nz_r)
    rp_h = _c_add_mr(*fft2d_mr_cpu(*np_p, -1, scale=inv_sc), sp_mr["mlap_p"], sp_rr["mlap_p"], sp_mi["mlap_p"], sp_ri["mlap_p"])
    rm_h = _c_add_mr(*fft2d_mr_cpu(*nm_p, -1, scale=inv_sc), sp_mr["mlap_m"], sp_rr["mlap_m"], sp_mi["mlap_m"], sp_ri["mlap_m"])
    rz_h = _c_add_mr(*fft2d_mr_cpu(*nz_p, -1, scale=inv_sc), sp_mr["mlap_z"], sp_rr["mlap_z"], sp_mi["mlap_z"], sp_ri["mlap_z"])
    del np_p, nm_p, nz_p

    orb_m, orb_k, orb_morb, orb_invlam, orb_im, orb_ik = [], [], [], [], [], []
    for mt in range(0, min(Nth_r // 2, 2 * (m_max // 3) + 1)):
        m = 3 * mt
        for k in range(0, min(Nz_r // 2, 2 * k_max + 1)):
            orb_m.append(m); orb_k.append(k)
            orb_im.append(mt); orb_ik.append(k)
            orb_morb.append(1.0 if (m == 0 and k == 0) else (2.0 if (m == 0 or k == 0) else 4.0))
            j_lb = j01_a if m <= 1 else arb(m - 1)
            lam_lb = (arb(k) * alpha_a) ** 2 + j_lb * j_lb
            orb_invlam.append(arb_to_f64_iv(arb(1) / lam_lb)[1])
    N_mk = len(orb_m)

    E_orb = np.zeros(N_mk, dtype=np.float64)
    n_wit_used = 0
    n_poinc_used = 0
    for i in range(N_mk):
        im, ik = orb_im[i], orb_ik[i]
        def _abs2_ub(mr, rr, mi, ri):
            rb = _ru_add_arr(np.abs(mr), rr)
            ib = _ru_add_arr(np.abs(mi), ri)
            return _ru_add_arr(_ru_mul_arr(rb, rb), _ru_mul_arr(ib, ib))
        rp2 = _abs2_ub(rp_h[0][im, ik], rp_h[1][im, ik], rp_h[2][im, ik], rp_h[3][im, ik])
        rm2 = _abs2_ub(rm_h[0][im, ik], rm_h[1][im, ik], rm_h[2][im, ik], rm_h[3][im, ik])
        rz2 = _abs2_ub(rz_h[0][im, ik], rz_h[1][im, ik], rz_h[2][im, ik], rz_h[3][im, ik])
        s_l2 = arb(0)
        for q in range(N_q_res):
            s_l2 = s_l2 + w_mu_a[q] * (half * (arb(float(rp2[q])) + arb(float(rm2[q]))) + arb(float(rz2[q])))
        e_p = arb_to_f64_iv(arb(orb_morb[i]) * arb(orb_invlam[i]) * s_l2)[1]
        E_orb[i] = e_p
        if e_p > 1e-22:
            # Convert midpoint-radius strictly outward to [lo, hi] for certify_residual_orbit_arb_witness!
            def _mr_to_iv(mr, rr):
                return np.nextafter(mr - rr, -np.inf), np.nextafter(mr + rr, np.inf)
            p_rl, p_rh = _mr_to_iv(rp_h[0][im, ik], rp_h[1][im, ik])
            p_il, p_ih = _mr_to_iv(rp_h[2][im, ik], rp_h[3][im, ik])
            m_rl, m_rh = _mr_to_iv(rm_h[0][im, ik], rm_h[1][im, ik])
            m_il, m_ih = _mr_to_iv(rm_h[2][im, ik], rm_h[3][im, ik])
            z_rl, z_rh = _mr_to_iv(rz_h[0][im, ik], rz_h[1][im, ik])
            z_il, z_ih = _mr_to_iv(rz_h[2][im, ik], rz_h[3][im, ik])
            e_w, _ = certify_residual_orbit_arb_witness(
                orb_m[i], orb_k[i], alpha_num, alpha_den, j01_lo_f, N_tr_res,
                x_gl_a, w_gl_a, r_gl_fp, w_mu_fp,
                p_rl, p_rh, p_il, p_ih,
                m_rl, m_rh, m_il, m_ih,
                z_rl, z_rh, z_il, z_ih,
                witness=None,
            )
            if e_w < E_orb[i]:
                E_orb[i] = e_w
                n_wit_used += 1
            else:
                n_poinc_used += 1
        else:
            n_poinc_used += 1

    tot_sq = arb(0)
    for v in E_orb:
        tot_sq = tot_sq + arb(float(v))
    res_a = tot_sq.sqrt()
    res_hi = arb_to_f64_iv(res_a)[1]
    worst_i = int(np.argmax(E_orb))
    return {
        "res_Vstar_cpu_a": res_a,
        "res_Vstar_cpu_hi": res_hi,
        "total_orbits": N_mk,
        "witness_orbits": n_wit_used,
        "poincare_orbits": n_poinc_used,
        "worst_orbit": [int(orb_m[worst_i]), int(orb_k[worst_i])],
        "worst_orbit_Vstar_hi": math.sqrt(max(0.0, float(E_orb[worst_i]))),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def compute_exact_norms_and_aug_eps_dL_arb(sol_npz_path, u0_npz_path, Re_P, c4_a, j01_a, alpha_num=39, alpha_den=16):
    """
    Independently recompute exact zero-quadrature-error 266-bit Arb norms
    ||u_bar||_V, ||u_ax||_V, ||u_az||_V, ||u_bar - u_0||_V, bulk velocity U_bulk(u_bar),
    exact wave-speed far-tail c_far_ub, and the exact augmented operator defect eps_dL
    directly from raw polynomial coefficient arrays using C-level arb_mat!
    """
    ctx.dps = 100
    alpha_a = arb(alpha_num) / arb(alpha_den)
    half = arb(1) / arb(2)
    sol = np.load(sol_npz_path)
    u0 = np.load(u0_npz_path)
    pf_sol = validate_poly_field_npz(sol, tag=os.path.basename(str(sol_npz_path)))
    pf_u0 = validate_poly_field_npz(u0, tag=os.path.basename(str(u0_npz_path)))
    N_q_norm = 176
    max_gl_deg_s = 2 * N_q_norm - 1
    # Check exact polynomial degree in s = r^2 for EVERY integrand evaluated on GL176:
    # (-lap(u_bar)*u_bar, -lap(u_bar - u_0)*(u_bar - u_0), |lap(u_0)|^2, mean u_z)
    all_mks_deg = sorted(set(pf_sol["per_orbit_deg"].keys()) | set(pf_u0["per_orbit_deg"].keys()))
    for mk_key in all_mks_deg:
        du_b, _, dl_b = pf_sol["per_orbit_deg"].get(mk_key, (0, 0, 0))
        du_0, _, dl_0 = pf_u0["per_orbit_deg"].get(mk_key, (0, 0, 0))
        deg_s_dir = (max(du_b, du_0) + max(dl_b, dl_0)) // 2
        deg_s_lap0 = dl_0
        if deg_s_dir > max_gl_deg_s or deg_s_lap0 > max_gl_deg_s:
            raise ValueError(
                f"Unsupported radial polynomial degree at orbit {mk_key} for GL{N_q_norm} quadrature "
                f"(max deg_s={max(deg_s_dir, deg_s_lap0)} > {max_gl_deg_s})!"
            )

    x_a, w_a = build_gauss_legendre_arb(N_q_norm)
    w_mu_a = [wq * half for wq in w_a]
    r2_a = [(xq + arb(1)) * half for xq in x_a]
    r_a = [r2q.sqrt() for r2q in r2_a]

    bar_m = pf_sol["mk_m"]
    bar_k = pf_sol["mk_k"]
    bar_nb = pf_sol["mk_nb"]
    u0_m = pf_u0["mk_m"]
    u0_k = pf_u0["mk_k"]
    u0_nb = pf_u0["mk_nb"]

    bar_map = {(int(bar_m[i]), int(bar_k[i])): (pf_sol["coeffs_re"][i, :int(bar_nb[i])], pf_sol["coeffs_im"][i, :int(bar_nb[i])]) for i in range(len(bar_m))}
    u0_map = {(int(u0_m[i]), int(u0_k[i])): (pf_u0["coeffs_re"][i, :int(u0_nb[i])], pf_u0["coeffs_im"][i, :int(u0_nb[i])]) for i in range(len(u0_m))}
    all_mks = sorted(set(bar_map.keys()) | set(u0_map.keys()))

    max_b_nr = {}
    for (m_i, k_i) in all_mks:
        b = max(0, m_i - 1)
        for mp in (bar_map, u0_map):
            if (m_i, k_i) in mp:
                nb = len(mp[(m_i, k_i)][0])
                N_r = nb if (m_i == 0) else (nb // 2 if k_i == 0 else (nb + 1) // 2)
                max_b_nr[b] = max(max_b_nr.get(b, 0), N_r + 2)
    jac_mats = build_jacobi_arb_mat_cache(x_a, max_b_nr)

    u_V2 = arb(0); u_ax2 = arb(0); u_az2 = arb(0); u_01_V2 = arb(0); diff_V2 = arb(0); lap_dz_u0_l2_sq = arb(0)
    mean_uz_00 = arb(0)
    for (m_i, k_i) in all_mks:
        ev_b = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, *bar_map[(m_i, k_i)], r_a, r2_a, jac_mats) if (m_i, k_i) in bar_map else None
        ev_0 = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, *u0_map[(m_i, k_i)], r_a, r2_a, jac_mats) if (m_i, k_i) in u0_map else None
        morb = arb(1 if (m_i == 0 and k_i == 0) else (2 if (m_i == 0 or k_i == 0) else 4))
        sb = arb(0); sd = arb(0); sl0 = arb(0)
        for q in range(len(r_a)):
            wq = w_mu_a[q]
            if ev_b is not None:
                bp, bm, bz = ev_b["up"][q], ev_b["um"][q], ev_b["uz"][q]
                blp, blm, blz = ev_b["lap_p"][q], ev_b["lap_m"][q], ev_b["lap_z"][q]
                sb = sb + wq * (half * ((-blp) * bp.conjugate() + (-blm) * bm.conjugate()) + (-blz) * bz.conjugate()).real
                if m_i == 0 and k_i == 0:
                    mean_uz_00 = mean_uz_00 + wq * bz.real
            else:
                bp = bm = bz = blp = blm = blz = acb(0)
            if ev_0 is not None:
                dp, dm, dz = bp - ev_0["up"][q], bm - ev_0["um"][q], bz - ev_0["uz"][q]
                dlp, dlm, dlz = blp - ev_0["lap_p"][q], blm - ev_0["lap_m"][q], blz - ev_0["lap_z"][q]
                if k_i >= 1:
                    sl0 = sl0 + wq * (half * (abs(ev_0["lap_p"][q]) ** 2 + abs(ev_0["lap_m"][q]) ** 2) + abs(ev_0["lap_z"][q]) ** 2)
            else:
                dp, dm, dz, dlp, dlm, dlz = bp, bm, bz, blp, blm, blz
            sd = sd + wq * (half * ((-dlp) * dp.conjugate() + (-dlm) * dm.conjugate()) + (-dlz) * dz.conjugate()).real
        vb = morb * sb; vd = morb * sd
        u_V2 = u_V2 + vb
        if k_i >= 1: u_ax2 = u_ax2 + vb
        if m_i >= 1: u_az2 = u_az2 + vb
        if m_i == 0 and k_i == 1: u_01_V2 = u_01_V2 + vb
        diff_V2 = diff_V2 + vd
        if ev_0 is not None and k_i >= 1:
            kap_sq = (arb(k_i) * alpha_a) ** 2
            lap_dz_u0_l2_sq = lap_dz_u0_l2_sq + morb * kap_sq * sl0

    ctx.dps = 80
    gc_a = arb(1) / arb(2)
    aug_c_a = ((arb(2) * c4_a) ** 2 + (arb(1) / (gc_a * j01_a)) ** 2).sqrt()
    diff_V_a = diff_V2.sqrt()
    eps_dL_aug_a = arb(Re_P) * aug_c_a * diff_V_a
    eps_dL_vel_a = arb(2) * arb(Re_P) * c4_a * diff_V_a
    # Use proved completeness radius R_N = 96 (Prop. 4.1) so c_far_ub requires zero completeness on 96 < R <= 128.
    c_far_ub_a = (arb(Re_P) / (gc_a * (arb(96) ** 3))) * lap_dz_u0_l2_sq.sqrt()
    U_bulk_bar_a = half + mean_uz_00
    return {
        "u_V_lo": arb_to_f64_iv(u_V2.sqrt())[0],
        "u_V_hi": arb_to_f64_iv(u_V2.sqrt())[1],
        "u_ax_lo": arb_to_f64_iv(u_ax2.sqrt())[0],
        "u_az_lo": arb_to_f64_iv(u_az2.sqrt())[0],
        "u_01_V_lo": arb_to_f64_iv(u_01_V2.sqrt())[0],
        "diff_V_hi": arb_to_f64_iv(diff_V_a)[1],
        "eps_dL_vel_hi": arb_to_f64_iv(eps_dL_vel_a)[1],
        "eps_dL_aug_a": eps_dL_aug_a,
        "eps_dL_aug_hi": arb_to_f64_iv(eps_dL_aug_a)[1],
        "c_far_ub_a": c_far_ub_a,
        "c_far_ub_hi": arb_to_f64_iv(c_far_ub_a)[1],
        "U_bulk_bar_a": U_bulk_bar_a,
    }


def _require_fixed_gamma_c(cert):
    """Enforce the fixed theorem weight gamma_c = 1/2 exactly (rejects -0.5, 2, 1e10, bool, NaN, missing)."""
    if "gamma_c" not in cert:
        raise ValueError("Certificate missing mandatory 'gamma_c' field!")
    raw = cert["gamma_c"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Certificate 'gamma_c' must be numeric 0.5, got {type(raw).__name__}({raw!r})")
    val = float(raw)
    if not (math.isfinite(val) and val == 0.5):
        raise ValueError(f"Certificate 'gamma_c' must equal fixed theorem parameter 0.5 exactly, got {val!r}")
    return arb(1) / arb(2)


def compute_delta_bessel_V_exact_arb(u0_npz_path, Re_P, c_bar, j01_a, alpha_a, M_g=124, R_c_val=78, N_ch=136):
    """
    Independently compute the exact >=266-bit Arb radial Chebyshev truncation + discrete aliasing bound
    delta_bessel_V (Lemma 5.2, Trefethen Thm 8.2) directly from raw u0 polynomial coefficients using
    fast C-level arb_mat evaluation. Used to certify the conservative far-tail zero-energy mask allowance
    D = sqrt(n_c) * delta_bessel_V_exact * 3 / 96.
    """
    old_dps = ctx.dps
    ctx.dps = 100
    try:
        u0 = np.load(u0_npz_path)
        pf_u0 = validate_poly_field_npz(u0, tag=os.path.basename(str(u0_npz_path)))
        max_deg_r = max(pf_u0["max_deg_r_u"], pf_u0["max_deg_r_grad"])
        if max_deg_r > N_ch:
            raise ValueError(
                f"Unsupported radial polynomial degree in {u0_npz_path} for N_ch={N_ch} half-grid DCT-I: "
                f"max_deg_r={max_deg_r} > {N_ch}!"
            )
        mk_m = pf_u0["mk_m"]
        mk_k = pf_u0["mk_k"]
        mk_nb = pf_u0["mk_nb"]
        cr_a, ci_a = pf_u0["coeffs_re"], pf_u0["coeffs_im"]

        pi_a = arb.pi()
        half = arb(1) / arb(2)
        M_half = N_ch // 2
        r_pos = [arb(1) if q == 0 else (arb(0) if q == M_half else (pi_a * arb(q) / arb(N_ch)).cos()) for q in range(M_half + 1)]
        r2_pos = [r * r for r in r_pos]
        x_pos = [arb(2) * r2 - arb(1) for r2 in r2_pos]

        max_b_nr = {}
        for i in range(len(mk_m)):
            m = int(mk_m[i]); k = int(mk_k[i]); nb = int(mk_nb[i])
            N_r = nb if (m == 0) else (nb // 2 if k == 0 else (nb + 1) // 2)
            b = max(0, m - 1)
            max_b_nr[b] = max(max_b_nr.get(b, 0), N_r + 2)
        jac_mats = build_jacobi_arb_mat_cache(x_pos, max_b_nr)

        C_mat = {}
        C_ns = {}
        for parity in (0, 1):
            ns = list(range(parity, N_ch + 1, 2))
            C_ns[parity] = ns
            M_p = arb_mat(len(ns), M_half + 1)
            for ri, n in enumerate(ns):
                fac = (arb(1) if (n == 0 or n == N_ch) else arb(2)) / arb(N_ch)
                for q in range(M_half + 1):
                    wq = half if (q == 0 or q == M_half) else arb(1)
                    M_p[ri, q] = fac * arb(2) * wq * (pi_a * arb(n * q) / arb(N_ch)).cos()
            C_mat[parity] = M_p

        c_vel = [arb(0)] * (N_ch + 1)
        c_grd = [arb(0)] * (N_ch + 1)
        c_vel[0] = c_vel[0] + abs(half - arb(c_bar))
        c_vel[2] = c_vel[2] + half
        c_grd[1] = c_grd[1] + arb(2)

        def add_parity_cheb_l1(vals_pos, parity, dst, weight_mult):
            vr = arb_mat([[v.real] for v in vals_pos])
            vi = arb_mat([[v.imag] for v in vals_pos])
            sr = C_mat[parity] * vr
            si = C_mat[parity] * vi
            for ri, n in enumerate(C_ns[parity]):
                dst[n] = dst[n] + weight_mult * abs(acb(sr[ri, 0], si[ri, 0]))

        i_u = acb(arb(0), arb(1))
        for i in range(len(mk_m)):
            m = int(mk_m[i]); k = int(mk_k[i]); nb = int(mk_nb[i])
            ev = eval_exact_poly_field_mk_arb_fast(m, k, alpha_a, cr_a[i, :nb], ci_a[i, :nb], r_pos, r2_pos, jac_mats)
            morb = arb(1 if (m == 0 and k == 0) else (2 if (m == 0 or k == 0) else 4))
            p_pm = (abs(m) + 1) % 2
            p_z = abs(m) % 2
            p_dpm = abs(m) % 2
            p_dz = (abs(m) + 1) % 2
            add_parity_cheb_l1(ev["up"], p_pm, c_vel, morb)
            add_parity_cheb_l1(ev["um"], p_pm, c_vel, morb)
            add_parity_cheb_l1(ev["uz"], p_z, c_vel, morb)
            kap_a = arb(k) * alpha_a
            dtup = [i_u * acb(arb(m + 1)) * v for v in ev["up_over_r"]]
            dzup = [i_u * acb(kap_a) * v for v in ev["up"]]
            dtum = [i_u * acb(arb(m - 1)) * v for v in ev["um_over_r"]]
            dzum = [i_u * acb(kap_a) * v for v in ev["um"]]
            dtuz = [i_u * acb(arb(m)) * v for v in ev["uz_over_r"]]
            dzuz = [i_u * acb(kap_a) * v for v in ev["uz"]]
            add_parity_cheb_l1(ev["dup"], p_dpm, c_grd, morb)
            add_parity_cheb_l1(dtup, p_dpm, c_grd, morb)
            add_parity_cheb_l1(dzup, p_pm, c_grd, morb)
            add_parity_cheb_l1(ev["dum"], p_dpm, c_grd, morb)
            add_parity_cheb_l1(dtum, p_dpm, c_grd, morb)
            add_parity_cheb_l1(dzum, p_pm, c_grd, morb)
            add_parity_cheb_l1(ev["duz"], p_dz, c_grd, morb)
            add_parity_cheb_l1(dtuz, p_dz, c_grd, morb)
            add_parity_cheb_l1(dzuz, p_z, c_grd, morb)

        R_c = arb(R_c_val)
        A_c = arb("0.801")
        best_db = None
        for r100 in range(155, 195, 5):
            rho_b = arb(r100) / arb(100)
            a_b = (rho_b + arb(1) / rho_b) / arb(2)
            im_b = (rho_b - arb(1) / rho_b) / arb(2)
            require_cond(bool((a_b.log() ** 2 + (a_b - arb(1)) ** 2).sqrt() < im_b), f"Bernstein ellipse condition failed at rho_b={rho_b}")
            M_vel = sum(c_vel[n] * (rho_b ** n) for n in range(len(c_vel)))
            M_grd = sum(c_grd[n] * (rho_b ** n) for n in range(len(c_grd)))
            M_f = arb(6) * arb(Re_P) * a_b * A_c * (R_c * M_vel + M_grd) * (im_b * R_c).exp()
            tail_sup = (arb(2) * M_f * (arb(1) + rho_b ** (-7))) / ((rho_b - arb(1)) * (rho_b ** (2 * M_g - 1)))
            db_bnd = arb(2) * arb(3).sqrt() * tail_sup / j01_a
            if best_db is None or bool(db_bnd.upper() < best_db.upper()):
                best_db = db_bnd
        return best_db
    finally:
        ctx.dps = old_dps


def verify_point_arb(cert_json, spot_npz, sol_npz, u0_npz, mode_rec, cert_log=None, recompute_full_norms=True, qup_N_tr=48, require_closure=True, require_cap_zero_pad=True, expected_arch="sm_80"):
    t0 = time.perf_counter()
    with open(cert_json) as f:
        cert = json.load(f)
    with open(spot_npz, "rb") as _sf:
        spot_sha256 = hashlib.sha256(_sf.read()).hexdigest()
    sampling_seed_u64 = int(spot_sha256[:16], 16)
    sp = np.load(spot_npz)
    sol = np.load(sol_npz)
    u0 = np.load(u0_npz)

    # Validate BOTH polynomial field NPZs (unique canonical (m,k) keys, strict dtypes, valid degrees) BEFORE any computation!
    pf_sol = validate_poly_field_npz(sol, tag=os.path.basename(str(sol_npz)))
    pf_u0 = validate_poly_field_npz(u0, tag=os.path.basename(str(u0_npz)))

    Re_P = _require_nonneg_finite(cert["Re_P"], "cert.Re_P")
    if not (Re_P > 0.0):
        raise ValueError(f"cert.Re_P must be > 0, got {Re_P!r}")
    c_bar = _require_finite(cert["c_bar"], "cert.c_bar")
    gc_a = _require_fixed_gamma_c(cert)

    # Fail-closed architecture & archived v1.2.0 r_+ binding (Opus M2 = Astra M4)!
    cert_arch = cert.get("gpu", {}).get("arch")
    if not isinstance(cert_arch, str) or cert_arch != expected_arch:
        raise ValueError(f"Certificate gpu.arch={cert_arch!r} does not match expected architecture {expected_arch!r}!")
    if (int(Re_P), cert_arch) not in ARCHIVED_V120_R_PLUS:
        raise ValueError(f"Unknown (Re_P={int(Re_P)}, arch={cert_arch!r}): missing mandatory archived v1.2.0 r_+ reference!")
    archived_rp_val = ARCHIVED_V120_R_PLUS[(int(Re_P), cert_arch)]

    # Bind spotcheck NPZ Re_P / c_bar scalars directly to certificate JSON!
    sp_Re_P = _require_nonneg_finite(sp["Re_P"], "sp.Re_P")
    sp_c_bar = _require_finite(sp["c_bar"], "sp.c_bar")
    if sp_Re_P != Re_P or sp_c_bar != c_bar:
        raise ValueError(f"Spotcheck NPZ (Re_P={sp_Re_P}, c_bar={sp_c_bar}) != cert JSON ({Re_P}, {c_bar})!")

    # Explicit zero pinning residual check (Opus Minor 3)!
    pin_res_hi_check = _require_nonneg_finite(cert["radii_polynomial"]["pin_res_hi"], "radii_polynomial.pin_res_hi")
    if pin_res_hi_check != 0.0:
        raise ValueError(f"Expected exact zero pinning residual pin_res_hi == 0.0, got {pin_res_hi_check!r}!")
    if "pin_c_loc" not in cert.get("constants", {}):
        raise ValueError("Certificate missing mandatory constants.pin_c_loc!")
    pin_c_loc_raw = cert["constants"]["pin_c_loc"]
    if isinstance(pin_c_loc_raw, bool) or not isinstance(pin_c_loc_raw, int):
        raise ValueError(f"constants.pin_c_loc must be strict int, got {pin_c_loc_raw!r}")
    pin_c_loc = int(pin_c_loc_raw)

    alpha_a = arb(39) / arb(16); half = arb(1) / arb(2)
    print(f"\n=== [G3+G4 Standalone >=266-bit CPU FLINT/Arb Audit: Re_P={int(Re_P)} ({cert_arch})] ===", flush=True)

    # Strict integer dtype verification on ALL index arrays in spotcheck NPZ!
    core_p0_64 = _is_strict_int_array(sp["core_p0_64"], "core_p0_64")
    core_ph_64 = _is_strict_int_array(sp["core_ph_64"], "core_ph_64")
    col_p0_256 = _is_strict_int_array(sp["col_p0_256"], "col_p0_256")
    col_ph_256 = _is_strict_int_array(sp["col_ph_256"], "col_ph_256")
    ext_p0_256 = _is_strict_int_array(sp["ext_p0_256"], "ext_p0_256")
    ext_ph_256 = _is_strict_int_array(sp["ext_ph_256"], "ext_ph_256")
    reach_m = _is_strict_int_array(sp["reach_m"], "reach_m")
    reach_k = _is_strict_int_array(sp["reach_k"], "reach_k")
    reach_rgrp = _is_strict_int_array(sp["reach_rgrp"], "reach_rgrp")
    grp_m_s = _is_strict_int_array(sp["grp_m"], "grp_m")
    grp_k_s = _is_strict_int_array(sp["grp_k"], "grp_k")
    res_m = _is_strict_int_array(sp["res_spot_m"], "res_spot_m")
    res_k = _is_strict_int_array(sp["res_spot_k"], "res_spot_k")
    samp_ecc_i = _is_strict_int_array(sp["samp_ecc_i"], "samp_ecc_i")
    samp_ecc_j = _is_strict_int_array(sp["samp_ecc_j"], "samp_ecc_j")
    ecc_row_ids_16 = _is_strict_int_array(sp["ecc_row_ids_16"], "ecc_row_ids_16")
    ecc_col_ids_16 = _is_strict_int_array(sp["ecc_col_ids_16"], "ecc_col_ids_16")
    # Fail-fast structural, canonical-domain, phase, distinctness, finiteness, ordering, and nonnegativity pre-checks:
    n_c_expected = int(cert["shells"]["n_c"])
    if n_c_expected <= 0 or not (0 <= pin_c_loc < n_c_expected):
        raise ValueError(f"Invalid cert shells.n_c={n_c_expected} or pin_c_loc={pin_c_loc}")
    if len(res_m) != 32 or len(res_k) != 32:
        raise ValueError(f"Expected 32 residual spotcheck orbits, got len(res_m)={len(res_m)}, len(res_k)={len(res_k)}")
    # Enforce canonical G = <R_3, S> half-plane support BEFORE counting distinct residual orbits (Astra M5)!
    if not (np.all(res_m >= 0) and np.all(res_m % 3 == 0) and np.all(res_k >= 0)):
        raise ValueError("res_spot_(m, k) contains non-canonical harmonic outside 3*Z_>=0 x Z_>=0!")
    res_unique_orbits = set(zip(res_m.tolist(), res_k.tolist()))
    if len(res_unique_orbits) != 32:
        raise ValueError(f"Expected 32 strictly distinct canonical residual spotcheck (m, k) orbits, got {len(res_unique_orbits)} unique!")
    if len(core_p0_64) != 64 or len(core_ph_64) != 64:
        raise ValueError(f"Expected 64 core spotcheck columns, got {len(core_p0_64)}, {len(core_ph_64)}")
    if len(col_p0_256) != 256 or len(col_ph_256) != 256 or len(ext_p0_256) != 256 or len(ext_ph_256) != 256:
        raise ValueError("Expected 256 collar and 256 extended spotcheck rows!")
    # Validate strict phase identity (ph in {0, 1} and ph <= has_p1[p0]) on ALL index/phase pairs!
    n_cat_modes = len(mode_rec.m)
    def _validate_p0_ph(p0_arr, ph_arr, lbl):
        if len(p0_arr) != len(ph_arr):
            raise ValueError(f"{lbl}: p0/ph length mismatch {len(p0_arr)} vs {len(ph_arr)}")
        if not (np.all((p0_arr >= 0) & (p0_arr < n_cat_modes))):
            raise ValueError(f"{lbl}: out-of-range p0 index!")
        if not np.all((ph_arr == 0) | (ph_arr == 1)):
            raise ValueError(f"{lbl}: invalid phase value outside {{0, 1}}!")
        if not np.all(ph_arr <= mode_rec.has_p1[p0_arr]):
            raise ValueError(f"{lbl}: phase=1 specified for mode with has_p1=0!")
    _validate_p0_ph(core_p0_64, core_ph_64, "core_64")
    _validate_p0_ph(col_p0_256, col_ph_256, "col_256")
    _validate_p0_ph(ext_p0_256, ext_ph_256, "ext_256")
    if len(ecc_row_ids_16) != 16 or len(set(int(x) for x in ecc_row_ids_16)) != 16:
        raise ValueError(f"ecc_row_ids_16 must contain 16 strictly distinct integers (got len={len(ecc_row_ids_16)})")
    if len(ecc_col_ids_16) != 16 or len(set(int(x) for x in ecc_col_ids_16)) != 16:
        raise ValueError(f"ecc_col_ids_16 must contain 16 strictly distinct integers (got len={len(ecc_col_ids_16)})")
    if len(samp_ecc_i) != 128 or len(samp_ecc_j) != 128 or len(set(zip(samp_ecc_i.tolist(), samp_ecc_j.tolist()))) != 128:
        raise ValueError(f"samp_ecc_(i,j) must contain 128 strictly distinct coordinates (got len={len(samp_ecc_i)}, unique={len(set(zip(samp_ecc_i.tolist(), samp_ecc_j.tolist())))})")
    _pre_struct_ecc = {(int(r), int(c)) for r in ecc_row_ids_16 for c in ecc_col_ids_16}
    _pre_rand_ecc = set(zip(samp_ecc_i.tolist(), samp_ecc_j.tolist()))
    if (_pre_struct_ecc & _pre_rand_ecc) or len(_pre_struct_ecc | _pre_rand_ecc) != 384:
        raise ValueError(
            f"Ecc structured (256) and random (128) coordinates must be strictly pairwise disjoint "
            f"(expected 384 unique coordinates, got overlap={len(_pre_struct_ecc & _pre_rand_ecc)}, union={len(_pre_struct_ecc | _pre_rand_ecc)})!"
        )
    # Fail-fast cross-block Ecc row/column vector consistency check (Astra M6)!
    if "ecc_rand_rows_32" in sp.files and "ecc_rand_cols_32" in sp.files and "A_c_rows_16" in sp.files and "A_c_rand_rows_32" in sp.files:
        _r32_pre = _is_strict_int_array(sp["ecc_rand_rows_32"], "ecc_rand_rows_32")
        _c32_pre = _is_strict_int_array(sp["ecc_rand_cols_32"], "ecc_rand_cols_32")
        _r16_pre_m = {int(v): i for i, v in enumerate(ecc_row_ids_16)}
        _c16_pre_m = {int(v): i for i, v in enumerate(ecc_col_ids_16)}
        for _i32, _rg in enumerate(_r32_pre):
            if int(_rg) in _r16_pre_m:
                if not np.array_equal(sp["A_c_rows_16"][_r16_pre_m[int(_rg)]], sp["A_c_rand_rows_32"][_i32]):
                    raise ValueError(f"Inconsistent A_c vector for shared global row ID {int(_rg)} between structured and random Ecc blocks!")
        for _j32, _cg in enumerate(_c32_pre):
            if int(_cg) in _c16_pre_m:
                if not np.array_equal(sp["L_cc_cols_16"][:, _c16_pre_m[int(_cg)]], sp["L_cc_rand_cols_32"][:, _j32]):
                    raise ValueError(f"Inconsistent L_cc vector for shared global col ID {int(_cg)} between structured and random Ecc blocks!")
    # Bind spot NPZ max_rad_cc and cert JSON max_jac_entry_rad.cc to ONE authoritative value!
    max_rad_cc_json_f = _require_nonneg_finite(cert["max_jac_entry_rad"]["cc"], "cert.max_jac_entry_rad.cc")
    max_rad_cc_npz_f = _require_nonneg_finite(sp["max_rad_cc"], "sp.max_rad_cc")
    if max_rad_cc_npz_f != max_rad_cc_json_f:
        raise ValueError(
            f"Inconsistent max_rad_cc between spotcheck NPZ ({max_rad_cc_npz_f!r}) "
            f"and cert JSON max_jac_entry_rad.cc ({max_rad_cc_json_f!r})!"
        )
    max_rad_cc_auth = max_rad_cc_json_f
    _check_finite_ordered_iv(sp["ecc_check_lo_16x16"], sp["ecc_check_hi_16x16"], "ecc_check_16x16")
    _check_finite_ordered_iv(sp["samp_ecc_lo"], sp["samp_ecc_hi"], "samp_ecc")
    _check_finite_ordered_iv(sp["res_spot_rp_rl"], sp["res_spot_rp_rh"], "res_spot_rp_re")
    _check_finite_ordered_iv(sp["res_spot_rp_il"], sp["res_spot_rp_ih"], "res_spot_rp_im")
    _check_finite_ordered_iv(sp["res_spot_rm_rl"], sp["res_spot_rm_rh"], "res_spot_rm_re")
    _check_finite_ordered_iv(sp["res_spot_rm_il"], sp["res_spot_rm_ih"], "res_spot_rm_im")
    _check_finite_ordered_iv(sp["res_spot_rz_rl"], sp["res_spot_rz_rh"], "res_spot_rz_re")
    _check_finite_ordered_iv(sp["res_spot_rz_il"], sp["res_spot_rz_ih"], "res_spot_rz_im")
    for _rk, _rv in cert.get("max_jac_entry_rad", {}).items():
        _require_nonneg_finite(_rv, f"max_jac_entry_rad.{_rk}")
    for _dk in ("d1_ext_hi", "d2_ext_hi", "d1_far_hi", "d2_far_hi", "d1_col_hi", "d2_col_hi",
                "eps_dL_hi", "eps_dL_aug_hi", "delta_col_hi", "Z1_hi", "Z2_hi", "Y0_hi", "K0_hi", "r_star"):
        if _dk in cert.get("radii_polynomial", {}):
            _require_nonneg_finite(cert["radii_polynomial"][_dk], f"radii_polynomial.{_dk}")

    # 1. Independent C4^2 & j01 + Exact V_G regularity on ALL 596 orbits for BOTH u_bar and u_0!
    c4_a, j01_a = compute_cylindrical_C4_sq_arb(39, 16, N_sub=4096)
    require_cond(bool(arb(float(cert["constants"]["C4_sq_hi"])) >= c4_a), "C4^2 not upper bound!")
    require_cond(bool(arb(float(cert["constants"]["j01_lo"])) <= j01_a), "j01 not lower bound!")

    u0 = np.load(u0_npz)
    r_test = [arb(1), arb(1) / arb(3), arb(2) / arb(3), arb(1) / arb(100), arb(0)]
    r2_test = [r * r for r in r_test]
    x_test = [arb(2) * r2 - arb(1) for r2 in r2_test]

    def _audit_vg_all_orbits(npz_obj, tag):
        pf_v = validate_poly_field_npz(npz_obj, tag=tag)
        m_arr = pf_v["mk_m"]
        k_arr = pf_v["mk_k"]
        nb_arr = pf_v["mk_nb"]
        cr_f, ci_f = pf_v["coeffs_re"], pf_v["coeffs_im"]
        require_cond(bool(np.all(m_arr % 3 == 0)), f"Non-G azimuthal harmonic (m % 3 != 0) in {tag}!", ValueError)
        k0_im = float(np.max(np.abs(ci_f[k_arr == 0]))) if np.any(k_arr == 0) else 0.0
        require_cond(k0_im == 0.0, f"Nonzero imaginary coefficient on k=0 orbit in {tag}: {k0_im}", ValueError)
        max_b = {}
        for oi in range(len(m_arr)):
            m_i, k_i, nb_i = int(m_arr[oi]), int(k_arr[oi]), int(nb_arr[oi])
            N_r_i = nb_i if (m_i == 0) else (nb_i // 2 if k_i == 0 else (nb_i + 1) // 2)
            b_i = max(0, m_i - 1)
            max_b[b_i] = max(max_b.get(b_i, 0), N_r_i + 2)
        jm_test = build_jacobi_arb_mat_cache(x_test, max_b)
        mbc = 0.0; mdiv = 0.0
        for oi in range(len(m_arr)):
            m_i, k_i, nb_i = int(m_arr[oi]), int(k_arr[oi]), int(nb_arr[oi])
            ev = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, cr_f[oi, :nb_i], ci_f[oi, :nb_i], r_test, r2_test, jm_test)
            mbc = max(mbc, float(abs(ev["up"][0]).upper()), float(abs(ev["um"][0]).upper()), float(abs(ev["uz"][0]).upper()))
            kap = arb(k_i) * alpha_a
            for q in (1, 2, 3):
                dv = (half * (ev["dup"][q] + acb(arb(m_i + 1)) * ev["up_over_r"][q])
                      + half * (ev["dum"][q] - acb(arb(m_i - 1)) * ev["um_over_r"][q])
                      + acb(arb(0), kap) * ev["uz"][q])
                mdiv = max(mdiv, float(abs(dv).upper()))
        return len(m_arr), mbc, mdiv, k0_im

    n_orb_ubar, max_bc_ubar, max_div_ubar, k0_im_ubar = _audit_vg_all_orbits(sol, "u_bar")
    n_orb_u0, max_bc_u0, max_div_u0, k0_im_u0 = _audit_vg_all_orbits(u0, "u_0")
    max_bc = max(max_bc_ubar, max_bc_u0)
    max_div = max(max_div_ubar, max_div_u0)
    vg_ok = (max_bc < 1e-50 and max_div < 1e-50 and k0_im_ubar == 0.0 and k0_im_u0 == 0.0)
    print(f"  [1. Exact V_G & r=0/r=1 regularity (ALL {n_orb_ubar} u_bar + ALL {n_orb_u0} u_0 orbits)] "
          f"ok={vg_ok} | u_bar: bc<={max_bc_ubar:.2e} div<={max_div_ubar:.2e} | u_0: bc<={max_bc_u0:.2e} div<={max_div_u0:.2e}", flush=True)

    # Exact augmented eps_dL, wave-speed far-tail c_far_ub, & bulk velocity U_bulk (directly from raw u_bar and u_0!)
    norms_d = compute_exact_norms_and_aug_eps_dL_arb(sol_npz, u0_npz, Re_P, c4_a, j01_a)
    eps_dL_aug_a = norms_d["eps_dL_aug_a"]
    c_far_ub_a = norms_d["c_far_ub_a"]
    c_far_ub_hi = norms_d["c_far_ub_hi"]
    u_V_lo_arb = norms_d["u_V_lo"]
    u_ax_lo_arb = norms_d["u_ax_lo"]
    u_az_lo_arb = norms_d["u_az_lo"]
    u_01_V_lo_arb = norms_d["u_01_V_lo"]
    diff_V_hi_arb = norms_d["diff_V_hi"]
    U_bulk_bar_a = norms_d["U_bulk_bar_a"]
    eps_dL_aug_hi = arb_to_f64_iv(eps_dL_aug_a)[1]
    print(f"  [1b. Exact Augmented eps_dL (vel + phase-speed col)] eps_dL_aug <= {eps_dL_aug_hi:.6e} | ||u_bar||_V >= {u_V_lo_arb:.8f}", flush=True)

    # 2a. Complete all-orbit CPU PDE residual ||F(u_bar, c_bar)||_V* (feeds Y_0 directly)
    cpu_res_d = compute_full_pde_residual_cpu(sol_npz, Re_P, c_bar, j01_a)
    res_Vstar_cpu_a = cpu_res_d["res_Vstar_cpu_a"]
    res_Vstar_cpu_hi = cpu_res_d["res_Vstar_cpu_hi"]
    res_Vstar_gpu_hi = float(cert["radii_polynomial"]["res_Vstar_hi"])
    print(f"  [2a. COMPLETE CPU All-Orbit PDE Residual ({cpu_res_d['total_orbits']:,} orbits: "
          f"{cpu_res_d['witness_orbits']} Arb witnesses + {cpu_res_d['poincare_orbits']} Poincare, {cpu_res_d['wall_s']}s)] "
          f"||F(u_bar,c_bar)||_V* <= {res_Vstar_cpu_hi:.6e} (feeds Y_0 directly; GPU comparison={res_Vstar_gpu_hi:.6e})", flush=True)

    # 2b. Comparison-only audit of GPU-exported residual spotcheck orbits (exact witness vs Poincare counts!)
    res_E_gpu = np.asarray(sp["res_spot_E_hi"], dtype=np.float64)
    if not (np.all(np.isfinite(res_E_gpu)) and np.all(res_E_gpu >= 0.0)):
        raise ValueError("res_spot_E_hi contains non-finite or negative values!")
    # Strictly enforce ordered finite [lo, hi] endpoints on ALL GPU residual spotcheck intervals!
    for comp_tag in ("rp", "rm", "rz"):
        _check_finite_ordered_iv(sp[f"res_spot_{comp_tag}_rl"], sp[f"res_spot_{comp_tag}_rh"], f"res_spot_{comp_tag}_re")
        _check_finite_ordered_iv(sp[f"res_spot_{comp_tag}_il"], sp[f"res_spot_{comp_tag}_ih"], f"res_spot_{comp_tag}_im")
    N_q_res = int(sp["res_spot_N_q_res"])
    x_gl_res, w_gl_res = build_gauss_legendre_arb(N_q_res)
    w_mu_res = [wq * half for wq in w_gl_res]
    j01_lo_f = float(cert["constants"]["j01_lo"])
    res_viols = 0
    res_spot_wit_cnt = 0
    res_spot_poinc_cnt = 0
    for si in range(len(res_m)):
        mr, kr = int(res_m[si]), int(res_k[si])
        has_w = int(sp["res_spot_has_w"][si])
        if has_w:
            res_spot_wit_cnt += 1
            nw_i = int(sp["res_spot_nw"][si]); nq_i = int(sp["res_spot_nq"][si])
            wit = {
                "cw_re": sp["res_spot_cw_re"][si, :nw_i], "cw_im": sp["res_spot_cw_im"][si, :nw_i],
                "cq_re": sp["res_spot_cq_re"][si, :nq_i], "cq_im": sp["res_spot_cq_im"][si, :nq_i],
            }
            E_arb_hi, _ = certify_residual_orbit_arb_witness(
                mr, kr, 39, 16, j01_lo_f, int(sp["res_spot_N_tr"]),
                x_gl_res, w_gl_res, None, None,
                sp["res_spot_rp_rl"][si], sp["res_spot_rp_rh"][si], sp["res_spot_rp_il"][si], sp["res_spot_rp_ih"][si],
                sp["res_spot_rm_rl"][si], sp["res_spot_rm_rh"][si], sp["res_spot_rm_il"][si], sp["res_spot_rm_ih"][si],
                sp["res_spot_rz_rl"][si], sp["res_spot_rz_rh"][si], sp["res_spot_rz_il"][si], sp["res_spot_rz_ih"][si],
                witness=wit,
            )
            if not (E_arb_hi <= float(res_E_gpu[si])):
                res_viols += 1
        else:
            res_spot_poinc_cnt += 1
            morb = arb(1 if (mr == 0 and kr == 0) else (2 if (mr == 0 or kr == 0) else 4))
            j_lb = j01_a if mr <= 1 else arb(mr - 1)
            lam_lb = (arb(kr) * alpha_a) ** 2 + j_lb * j_lb
            l2 = arb(0)
            for q in range(N_q_res):
                def _abs2_rect(rl_v, rh_v, il_v, ih_v):
                    rm = max(abs(float(rl_v)), abs(float(rh_v)))
                    im = max(abs(float(il_v)), abs(float(ih_v)))
                    return arb(rm) ** 2 + arb(im) ** 2
                l2 = l2 + w_mu_res[q] * (
                    half * (
                        _abs2_rect(sp["res_spot_rp_rl"][si, q], sp["res_spot_rp_rh"][si, q], sp["res_spot_rp_il"][si, q], sp["res_spot_rp_ih"][si, q])
                        + _abs2_rect(sp["res_spot_rm_rl"][si, q], sp["res_spot_rm_rh"][si, q], sp["res_spot_rm_il"][si, q], sp["res_spot_rm_ih"][si, q])
                    )
                    + _abs2_rect(sp["res_spot_rz_rl"][si, q], sp["res_spot_rz_rh"][si, q], sp["res_spot_rz_il"][si, q], sp["res_spot_rz_ih"][si, q])
                )
            E_arb = morb * l2 / lam_lb
            if not bool(E_arb.upper() <= arb(float(res_E_gpu[si]))):
                res_viols += 1
    print(f"  [2b. GPU Residual Spot-Check Comparison ({len(res_m)} orbits: {res_spot_wit_cnt} witnesses + {res_spot_poinc_cnt} Poincare, ZERO pad)] violations={res_viols}", flush=True)

    # Independently certify Lemma 5.2 delta_bessel_V_exact on CPU BEFORE far-tail zero-mask auditing!
    delta_bessel_V_exact_a = compute_delta_bessel_V_exact_arb(u0_npz, Re_P, c_bar, j01_a, alpha_a)
    require_cond(bool(delta_bessel_V_exact_a <= arb(cert["constants"]["delta_bessel_V_hi"])), "delta_bessel_V_exact exceeds cert delta_bessel_V_hi!")
    require_cond(bool(arb(3).bessel_j(arb(0)) < 0), "Independent j_{0,1} < 3 check failed!")
    D_far_mask_a = arb(n_c_expected).sqrt() * delta_bessel_V_exact_a * arb(3) / arb(96)
    D_far_mask_hi = arb_to_f64_iv(D_far_mask_a)[1]
    # Per-column squared energy allowance for a masked zero entry under Lemma 5.3 / D_far_mask
    D_mask_col_sq_a = (delta_bessel_V_exact_a * arb(3) / arb(96)) ** 2
    print(f"  [3a-mask. Conservative Far-Tail Zero-Energy Mask Allowance] delta_exact<={arb_to_f64_iv(delta_bessel_V_exact_a)[1]:.3e} -> D_far_mask<={D_far_mask_hi:.6e}", flush=True)

    # 3. Sampled 266-bit Arb Jacobian spot-check across ALL 5 blocks (nonzero + reachable |x|<=1e-12, SHA-derived seed, ZERO heuristic pad!)
    #    AND lifted full-core cap_sq_lb (INCLUDING >40-mode coupled groups, ZERO heuristic pad!)
    #    AND sampled Ecc L_cc_cols_16 / L_cc_rand_cols_32 vs 266-bit Arb Jacobian!
    N_q = mode_rec.N_q; wq_a = mode_rec.w_q_a
    N_cc = mode_rec.N_cc; wcc_a = mode_rec.w_cc_a; M_g = mode_rec.M_g
    Tev_a, Tod_a = mode_rec.Tev_a, mode_rec.Tod_a
    Gev_a, God_a = mode_rec.Gev_a, mode_rec.God_a

    # Deterministic sampling seed derived from SHA-256 of the spotcheck NPZ (never hardcoded!)
    rng_j = np.random.default_rng(sampling_seed_u64)
    u0_max_m = int(np.max(pf_u0["mk_m"]))
    u0_max_k = int(np.max(pf_u0["mk_k"]))
    u0_mk_map = {(int(pf_u0["mk_m"][i]), int(pf_u0["mk_k"][i])): i for i in range(len(pf_u0["mk_m"]))}

    max_rads = cert["max_jac_entry_rad"]
    for rad_k in ("cc", "col_c", "ext_c", "c_col", "c_ext"):
        _require_nonneg_finite(max_rads[rad_k], f"max_jac_entry_rad.{rad_k}")
    jac_picks = []
    needed_bf_q = set()

    def collect_needed_bf(mr, kr, cm_m, cm_k, target_set):
        orbs = [(cm_m, cm_k)]
        if cm_m > 0: orbs.append((-cm_m, cm_k))
        if cm_k > 0: orbs.append((-cm_m, -cm_k))
        if cm_m > 0 and cm_k > 0: orbs.append((cm_m, -cm_k))
        for (sm, sk) in orbs:
            lm, lk = mr - sm, kr - sk
            if lm % 3 == 0:
                target_set.add((lm, lk))

    # Use ALL 20,661 rows of L_cc_mid_64 & verify stratified m>=3, k>=1 core columns;
    # enforce exact expected shapes, phase validity, and finiteness on ALL 5 Jacobian spotcheck blocks!
    if not ("core_p0_all" in sp.files and "core_ph_all" in sp.files and "spot_core_idx" in sp.files):
        raise ValueError("Spotcheck NPZ missing mandatory core_p0_all / core_ph_all / spot_core_idx arrays!")
    core_p0_all = _is_strict_int_array(sp["core_p0_all"], "core_p0_all")
    core_ph_all = _is_strict_int_array(sp["core_ph_all"], "core_ph_all")
    spot_core_idx = _is_strict_int_array(sp["spot_core_idx"], "spot_core_idx")
    if len(core_p0_all) != n_c_expected or len(core_ph_all) != n_c_expected or len(spot_core_idx) != 64:
        raise ValueError(f"Unexpected core index shapes: core_p0_all={len(core_p0_all)}, spot_core_idx={len(spot_core_idx)} (expected {n_c_expected}, 64)")
    _validate_p0_ph(core_p0_all, core_ph_all, "core_all")
    if not np.all((spot_core_idx >= 0) & (spot_core_idx < n_c_expected)):
        raise ValueError("Out-of-bounds indices in spot_core_idx!")
    L_cc_mat = np.asarray(sp["L_cc_mid_64"], dtype=np.float64)
    L_col_c_mat = np.asarray(sp["L_col_c_mid_64"], dtype=np.float64)
    L_ext_c_mat = np.asarray(sp["L_ext_c_mid_64"], dtype=np.float64)
    L_c_col_mat = np.asarray(sp["L_c_col_mid_64"], dtype=np.float64)
    L_c_ext_mat = np.asarray(sp["L_c_ext_mid_64"], dtype=np.float64)
    for arr_name, arr_val, exp_sh in [
        ("L_cc_mid_64", L_cc_mat, (n_c_expected, 64)),
        ("L_col_c_mid_64", L_col_c_mat, (256, 64)),
        ("L_ext_c_mid_64", L_ext_c_mat, (256, 64)),
        ("L_c_col_mid_64", L_c_col_mat, (64, 256)),
        ("L_c_ext_mid_64", L_c_ext_mat, (64, 256)),
    ]:
        if arr_val.shape != exp_sh:
            raise ValueError(f"Jacobian spotcheck array '{arr_name}' shape {arr_val.shape} != expected {exp_sh}")
        if not np.all(np.isfinite(arr_val)):
            raise ValueError(f"Jacobian spotcheck array '{arr_name}' contains non-finite (NaN/inf) values!")
    L_cc_rp0, L_cc_rph = core_p0_all, core_ph_all

    core_m3k1_cnt = sum(1 for p0 in core_p0_64 if int(mode_rec.m[int(p0)]) >= 3 and int(mode_rec.k[int(p0)]) >= 1)
    c_m_64 = mode_rec.m[core_p0_64][None, :]
    c_k_64 = mode_rec.k[core_p0_64][None, :]

    jac_per_block_counts = {}
    jac_small_reach_counts = {}
    for blk_name, mat, r_p0s, r_phs, adj, rad_k in [
        ("L_cc", L_cc_mat, L_cc_rp0, L_cc_rph, 0, "cc"),
        ("L_col_c", L_col_c_mat, col_p0_256, col_ph_256, 0, "col_c"),
        ("L_ext_c", L_ext_c_mat, ext_p0_256, ext_ph_256, 0, "ext_c"),
        ("L_c_col", L_c_col_mat.T, col_p0_256, col_ph_256, 1, "c_col"),
        ("L_c_ext", L_c_ext_mat.T, ext_p0_256, ext_ph_256, 1, "c_ext"),
    ]:
        nz_pos = np.argwhere(np.abs(mat) > 1e-12)
        if len(nz_pos) < 16:
            raise ValueError(f"Jacobian block '{blk_name}' has only {len(nz_pos)} nonzero entries > 1e-12 (required >= 16)!")
        picks_nz = nz_pos[rng_j.choice(len(nz_pos), size=16, replace=False)]

        # Opus M1: ALSO sample 8 small/zero entries (|x| <= 1e-12) at kinematically reachable couplings!
        rm_arr = mode_rec.m[r_p0s][:, None]
        rk_arr = mode_rec.k[r_p0s][:, None]
        reach_mask = (
            (np.minimum(np.abs(rm_arr - c_m_64), np.abs(rm_arr + c_m_64)) <= u0_max_m)
            & (np.minimum(np.abs(rk_arr - c_k_64), np.abs(rk_arr + c_k_64)) <= u0_max_k)
        )
        sr_pos = np.argwhere(reach_mask & (np.abs(mat) <= 1e-12))
        if len(sr_pos) < 8:
            raise ValueError(f"Jacobian block '{blk_name}' has only {len(sr_pos)} reachable |x|<=1e-12 entries (required >= 8)!")
        picks_sr = sr_pos[rng_j.choice(len(sr_pos), size=8, replace=False)]

        jac_per_block_counts[blk_name] = len(picks_nz) + len(picks_sr)
        jac_small_reach_counts[blk_name] = len(picks_sr)
        rad_use = max_rad_cc_auth if rad_k == "cc" else float(max_rads[rad_k])
        for is_sr_flag, picks_arr in ((False, picks_nz), (True, picks_sr)):
            for (ri, ci) in picks_arr:
                ri, ci = int(ri), int(ci)
                rp0, rph = int(r_p0s[ri]), int(r_phs[ri])
                cp0, cph = int(core_p0_64[ci]), int(core_ph_64[ci])
                is_diag_e = (blk_name == "L_cc" and ri == int(spot_core_idx[ci]))
                jac_picks.append((blk_name, ri, ci, rp0, rph, cp0, cph, adj, float(mat[ri, ci]), rad_use, is_diag_e, is_sr_flag))
                collect_needed_bf(int(mode_rec.m[rp0]), int(mode_rec.k[rp0]), int(mode_rec.m[cp0]), int(mode_rec.k[cp0]), needed_bf_q)
    jac_small_reach_total = sum(jac_small_reach_counts.values())
    if len(jac_picks) != 120 or jac_small_reach_total != 40 or any(v != 24 for v in jac_per_block_counts.values()):
        raise ValueError(f"Incomplete Jacobian spotcheck coverage: total={len(jac_picks)}, small_reach={jac_small_reach_total}, per_block={jac_per_block_counts}")

    # Pre-select sampled entries of ALL 48 exported Ecc L_cc columns (16 structured + 32 random)
    # so their needed base-field modes are built in the SAME bf_q pass!
    ecc_col_ids_16_pre = _is_strict_int_array(sp["ecc_col_ids_16"], "ecc_col_ids_16")
    ecc_rand_cols_32_pre = _is_strict_int_array(sp["ecc_rand_cols_32"], "ecc_rand_cols_32")
    L_cc_cols_16_pre = np.asarray(sp["L_cc_cols_16"], dtype=np.float64)
    L_cc_rand_cols_32_pre = np.asarray(sp["L_cc_rand_cols_32"], dtype=np.float64)
    nc_aug_pre = n_c_expected + 1
    if L_cc_cols_16_pre.shape != (nc_aug_pre, 16) or L_cc_rand_cols_32_pre.shape != (nc_aug_pre, len(ecc_rand_cols_32_pre)):
        raise ValueError(f"Unexpected L_cc_cols shapes: {L_cc_cols_16_pre.shape}, {L_cc_rand_cols_32_pre.shape}")
    if not (np.all(np.isfinite(L_cc_cols_16_pre)) and np.all(np.isfinite(L_cc_rand_cols_32_pre))):
        raise ValueError("Non-finite values in L_cc_cols_16 or L_cc_rand_cols_32!")
    if not (np.all((ecc_col_ids_16_pre >= 0) & (ecc_col_ids_16_pre < nc_aug_pre)) and np.all((ecc_rand_cols_32_pre >= 0) & (ecc_rand_cols_32_pre < nc_aug_pre))):
        raise ValueError("Out-of-bounds col IDs in ecc_col_ids_16 / ecc_rand_cols_32!")
    ecc_lcc_jac_picks = []  # (src_tag, loc_j, r_glob, c_glob, stored_val)
    for src_tag, col_ids_arr, L_mat_arr in (
        ("struct16", ecc_col_ids_16_pre, L_cc_cols_16_pre),
        ("rand32", ecc_rand_cols_32_pre, L_cc_rand_cols_32_pre),
    ):
        for loc_j, c_glob_raw in enumerate(col_ids_arr):
            c_glob = int(c_glob_raw)
            col_vec = L_mat_arr[:, loc_j]
            # 2 uniformly random velocity rows in [0, n_c - 1]
            unif_rows = [int(x) for x in rng_j.choice(n_c_expected, size=2, replace=False)]
            picked_rows = list(unif_rows)
            # + 2 nonzero velocity rows (|val| > 1e-12, disjoint from unif_rows if available)
            nz_vel = np.flatnonzero(np.abs(col_vec[:n_c_expected]) > 1e-12)
            nz_avail = np.array([r for r in nz_vel if int(r) not in picked_rows], dtype=np.int64)
            if len(nz_avail) >= 2:
                nz_rows = [int(x) for x in rng_j.choice(nz_avail, size=2, replace=False)]
            elif len(nz_avail) > 0:
                nz_rows = [int(x) for x in nz_avail]
            else:
                nz_rows = []
            picked_rows.extend(nz_rows)
            while len(picked_rows) < 4:
                cand_r = int(rng_j.integers(0, n_c_expected))
                if cand_r not in picked_rows:
                    picked_rows.append(cand_r)
            # Always also check the augmented pin row r_glob = n_c!
            picked_rows.append(n_c_expected)
            for r_glob in picked_rows:
                ecc_lcc_jac_picks.append((src_tag, loc_j, r_glob, c_glob, float(col_vec[r_glob])))
                if r_glob < n_c_expected and c_glob < n_c_expected:
                    rp0 = int(core_p0_all[r_glob]); cp0 = int(core_p0_all[c_glob])
                    collect_needed_bf(int(mode_rec.m[rp0]), int(mode_rec.k[rp0]), int(mode_rec.m[cp0]), int(mode_rec.k[cp0]), needed_bf_q)

    # LIFTED full-core cap_sq_lb selection across ALL 64 stratified core columns (including m>=3, k>=1 & >40 modes)!
    R_ext_f = float(sp["R_ext"])
    mk_to_rows = {}
    for p0_i in range(len(mode_rec.m)):
        if float(mode_rec.lam_lo[p0_i]) > R_ext_f * R_ext_f:
            continue
        key = (int(mode_rec.m[p0_i]), int(mode_rec.k[p0_i]))
        mk_to_rows.setdefault(key, []).append((p0_i, 0))
        if int(mode_rec.has_p1[p0_i]) == 1:
            mk_to_rows[key].append((p0_i, 1))

    cap_B_lo_64 = np.asarray(sp["cap_B_lo_64"], dtype=np.float64)
    cap_Bs_lo_64 = np.asarray(sp["cap_Bs_lo_64"], dtype=np.float64)
    if not (np.all(np.isfinite(cap_B_lo_64)) and np.all(cap_B_lo_64 >= 0.0) and np.all(np.isfinite(cap_Bs_lo_64)) and np.all(cap_Bs_lo_64 >= 0.0)):
        raise ValueError("cap_B_lo_64 / cap_Bs_lo_64 contains non-finite or negative entries!")
    cap_picks = []
    for adj, cap_arr in ((0, cap_B_lo_64), (1, cap_Bs_lo_64)):
        cands_big = []
        cands_med = []
        for gi in range(len(grp_m_s)):
            key = (int(grp_m_s[gi]), int(grp_k_s[gi]))
            n_modes_g = len(mk_to_rows.get(key, []))
            if n_modes_g == 0:
                continue
            sub = cap_arr[:, gi]
            mx = float(np.max(sub))
            if mx > 1e-6:
                ci_best = int(np.argmax(sub))
                if n_modes_g > 40:
                    cands_big.append((mx, n_modes_g, ci_best, gi))
                else:
                    cands_med.append((mx, n_modes_g, ci_best, gi))
        cands_big.sort(reverse=True)
        cands_med.sort(reverse=True)
        chosen = cands_big[:2] + (cands_med[:1] if cands_med else cands_big[2:3])
        for (mx, n_modes_g, ci, gi) in chosen:
            cap_picks.append((adj, ci, gi, n_modes_g, float(cap_arr[ci, gi])))
            cp0 = int(core_p0_64[ci])
            collect_needed_bf(int(grp_m_s[gi]), int(grp_k_s[gi]), int(mode_rec.m[cp0]), int(mode_rec.k[cp0]), needed_bf_q)

    # Pick 32 far-tail upper-bound pairs across ALL 64 stratified core columns (16 Region B Q_up + 16 Region A Poincare):
    # per (adj, Region): 3 largest + 1 small positive + 1 median positive + 2 uniform random positive + 1 zero-but-reachable!
    inner_set = set((int(grp_m_s[i]), int(grp_k_s[i])) for i in range(len(grp_m_s)))
    spot_E_B = np.asarray(sp["spot_E_B_hi"], dtype=np.float64)
    spot_E_Bs = np.asarray(sp["spot_E_Bs_hi"], dtype=np.float64)
    if not (np.all(np.isfinite(spot_E_B)) and np.all(spot_E_B >= 0.0) and np.all(np.isfinite(spot_E_Bs)) and np.all(spot_E_Bs >= 0.0)):
        raise ValueError("spot_E_B_hi / spot_E_Bs_hi contains non-finite or negative entries!")
    ft_picks = []  # (adj, reg_name, stratum, ci, j_reach, mr, kr, E_gpu)
    needed_bf_cc = set()
    regB = [ri for ri in range(len(reach_m)) if (int(reach_m[ri]), int(reach_k[ri])) in inner_set]
    regA = [ri for ri in range(len(reach_m)) if (int(reach_m[ri]), int(reach_k[ri])) not in inner_set]
    regB_mask_1d = np.array([(int(reach_m[ri]), int(reach_k[ri])) in inner_set for ri in range(len(reach_m))], dtype=bool)
    ft_reach_mask = (
        (np.minimum(np.abs(reach_m[None, :] - mode_rec.m[core_p0_64][:, None]), np.abs(reach_m[None, :] + mode_rec.m[core_p0_64][:, None])) <= u0_max_m)
        & (np.minimum(np.abs(reach_k[None, :] - mode_rec.k[core_p0_64][:, None]), np.abs(reach_k[None, :] + mode_rec.k[core_p0_64][:, None])) <= u0_max_k)
    )
    for adj, E_arr in ((0, spot_E_B), (1, spot_E_Bs)):
        for reg_name, pool, rmask in (("RegionB", regB, regB_mask_1d), ("RegionA", regA, ~regB_mask_1d)):
            picked_pairs = set()
            def _add_ft(stratum, ci_v, j_v):
                ci_v, j_v = int(ci_v), int(j_v)
                if (ci_v, j_v) in picked_pairs:
                    return False
                picked_pairs.add((ci_v, j_v))
                mr, kr = int(reach_m[j_v]), int(reach_k[j_v])
                ft_picks.append((adj, reg_name, stratum, ci_v, j_v, mr, kr, float(E_arr[ci_v, j_v])))
                cp0 = int(core_p0_64[ci_v])
                collect_needed_bf(mr, kr, int(mode_rec.m[cp0]), int(mode_rec.k[cp0]), needed_bf_cc)
                return True

            # 3 largest (prioritizing m>=3, k>=1 core columns)
            picked_top = 0
            e_thresh = 1e-12 if reg_name == "RegionB" else 0.0
            m3k1_cols = [ci for ci in range(len(core_p0_64)) if int(mode_rec.m[int(core_p0_64[ci])]) >= 3 and int(mode_rec.k[int(core_p0_64[ci])]) >= 1]
            other_cols = [ci for ci in range(len(core_p0_64)) if ci not in set(m3k1_cols)]
            if reg_name == "RegionA" and len(pool) > 0:
                m3k1_cols.sort(key=lambda ci: float(np.max(E_arr[ci, pool])), reverse=True)
                other_cols.sort(key=lambda ci: float(np.max(E_arr[ci, pool])), reverse=True)
            for ci in m3k1_cols + other_cols:
                if picked_top >= 3: break
                sub_e = E_arr[ci, pool]
                if len(sub_e) == 0 or float(np.max(sub_e)) <= e_thresh: continue
                best_j = int(pool[int(np.argmax(sub_e))])
                if _add_ft("top", ci, best_j):
                    picked_top += 1

            # Positive pool for small, median, and 2 uniform random picks
            pos_coords = np.argwhere((rmask[None, :]) & (E_arr > 0.0))
            pos_avail = [tuple(int(x) for x in rc) for rc in pos_coords if (int(rc[0]), int(rc[1])) not in picked_pairs]
            if len(pos_avail) >= 4:
                pos_vals = np.array([E_arr[ci, j] for (ci, j) in pos_avail], dtype=np.float64)
                order_p = np.argsort(pos_vals)
                n_pa = len(order_p)
                # 1 small positive (bottom quartile)
                q1_hi = max(1, n_pa // 4)
                idx_sm = int(order_p[int(rng_j.integers(0, q1_hi))])
                _add_ft("small", *pos_avail[idx_sm])
                # 1 median positive (45%-55% band)
                m_lo = max(0, int(0.45 * n_pa)); m_hi = max(m_lo + 1, int(0.55 * n_pa))
                for _ in range(16):
                    idx_md = int(order_p[int(rng_j.integers(m_lo, min(m_hi, n_pa)))])
                    if _add_ft("median", *pos_avail[idx_md]):
                        break
                # 2 uniform random positive
                rem_pos = [rc for rc in pos_avail if rc not in picked_pairs]
                if len(rem_pos) >= 2:
                    for ch_i in rng_j.choice(len(rem_pos), size=2, replace=False):
                        _add_ft("rand", *rem_pos[int(ch_i)])

            # 1 zero-but-kinematically-reachable entry (uses D_mask_col_sq_a allowance when masked!)
            zreach_coords = np.argwhere(ft_reach_mask & (rmask[None, :]) & (E_arr == 0.0))
            if len(zreach_coords) > 0:
                zr_i = int(rng_j.integers(0, len(zreach_coords)))
                _add_ft("zero_reach", int(zreach_coords[zr_i, 0]), int(zreach_coords[zr_i, 1]))

    # Evaluate exact 266-bit Arb base field bf[0..11] on N_q and N_cc ONLY for the needed signed modes!
    bf_q = build_base_field_arb_for_modes(u0_npz, c_bar, alpha_a, mode_rec.r_q_a, needed_bf_q)
    bf_cc = build_base_field_arb_for_modes(u0_npz, c_bar, alpha_a, mode_rec.r_cc_a, needed_bf_cc)

    def recompute_jac_entry_arb(rm, cm, adj, is_diag):
        mr, kr, morb = rm["m"], rm["k"], arb(rm["M_orb"])
        m_c, k_c, s_c = cm["m"], cm["k"], cm["s_ref"]
        orbs = [(m_c, k_c, False, False, arb(1))]
        if m_c > 0: orbs.append((-m_c, k_c, True, False, arb(s_c)))
        if k_c > 0: orbs.append((-m_c, -k_c, True, True, arb(1)))
        if m_c > 0 and k_c > 0: orbs.append((m_c, -k_c, False, True, arb(s_c)))
        acc = arb(0)
        for (sm, sk, swp, dc, sg) in orbs:
            lm, lk = mr - sm, kr - sk
            if (lm, lk) not in bf_q: continue
            bf_cols = bf_q[(lm, lk)]
            kap = alpha_a * arb(sk)
            for q in range(N_q):
                def xf(a): return (a.conjugate() if dc else a) * acb(sg)
                vp = xf(cm["um"][q] if swp else cm["up"][q]); vm = xf(cm["up"][q] if swp else cm["um"][q]); vz = xf(cm["uz"][q])
                dvp = xf(cm["dum"][q] if swp else cm["dup"][q]); dvm = xf(cm["dup"][q] if swp else cm["dum"][q]); dvz = xf(cm["duz"][q])
                dtp = acb(arb(0), arb(sm + 1)) * vp; dtm = acb(arb(0), arb(sm - 1)) * vm; dtz = acb(arb(0), arb(sm)) * vz
                dzp = acb(arb(0), kap) * vp; dzm = acb(arb(0), kap) * vm; dzz = acb(arb(0), kap) * vz
                bf = [bf_cols[fi][q] for fi in range(12)]
                adv_p = bf[0] * dvp + bf[1] * dtp + bf[2] * dzp
                adv_m = bf[0] * dvm + bf[1] * dtm + bf[2] * dzm
                adv_z = bf[0] * dvz + bf[1] * dtz + bf[2] * dzz
                if adj == 0:
                    vr = (vp + vm) * acb(half); vth = (vp - vm) * acb(arb(0), -half)
                    fp = adv_p + vr * bf[3] + vth * bf[4] + vz * bf[5]
                    fm = adv_m + vr * bf[6] + vth * bf[7] + vz * bf[8]
                    fz = adv_z + vr * bf[9] + vth * bf[10] + vz * bf[11]
                else:
                    gt_r = (vp * bf[6] + vm * bf[3]) * acb(half) + vz * bf[9]
                    gt_th = (vp * bf[7] + vm * bf[4]) * acb(half) + vz * bf[10]
                    gt_z = (vp * bf[8] + vm * bf[5]) * acb(half) + vz * bf[11]
                    igt = acb(arb(0), arb(1)) * gt_th
                    fp = -adv_p + gt_r + igt; fm = -adv_m + gt_r - igt; fz = -adv_z + gt_z
                dot = half * ((fp * rm["up"][q].conjugate()).real + (fm * rm["um"][q].conjugate()).real) + (fz * rm["uz"][q].conjugate()).real
                acc = acc + dot * wq_a[q]
        return arb(Re_P) * morb * acc + (arb(1) if is_diag else arb(0))

    # Execute Jacobian spot-check (nonzero + reachable |x|<=1e-12, ZERO heuristic pad!)
    jac_viols = 0
    jac_small_reach_viols = 0
    max_jac_ratio = 0.0
    jac_m3k1_cnt = 0
    for (blk_name, ri, ci, rp0, rph, cp0, cph, adj, mid_g, rad_b, is_diag_e, is_sr_flag) in jac_picks:
        rm = mode_rec.get_mode(rp0, rph, "q", False)
        cm = mode_rec.get_mode(cp0, cph, "q", True)
        if cm["m"] >= 3 and cm["k"] >= 1:
            jac_m3k1_cnt += 1
        val_arb = recompute_jac_entry_arb(rm, cm, adj, is_diag_e)
        lo_g = arb(mid_g) - arb(rad_b); hi_g = arb(mid_g) + arb(rad_b)
        diff_hi = float(abs(val_arb - arb(mid_g)).upper())
        if rad_b > 0:
            max_jac_ratio = max(max_jac_ratio, diff_hi / rad_b)
        if not (bool(lo_g <= val_arb) and bool(hi_g >= val_arb)):
            jac_viols += 1
            if is_sr_flag:
                jac_small_reach_viols += 1
    print(f"  [3. Sampled 266-bit Arb Jacobian ({len(jac_picks)} entries = 80 nz + {jac_small_reach_total} small/zero reachable, 5 blocks, {jac_m3k1_cnt} with m>=3&k>=1, L_cc rows={L_cc_mat.shape[0]:,}, ZERO pad)] "
          f"violations={jac_viols} (small_reach_viols={jac_small_reach_viols}) | max|err|/rad={max_jac_ratio:.4f}", flush=True)

    # Execute sampled Ecc L_cc column verification directly against 266-bit Arb Jacobian (Opus M1)!
    # Checks ALL 48 exported columns (16 in L_cc_cols_16 + 32 in L_cc_rand_cols_32) on 2 uniform random
    # velocity rows + 2 nonzero velocity rows + the augmented pin row r_glob = n_c!
    u0_q_eval_cache = {}
    def recompute_ws_col_entry_arb(rm):
        m_r, k_r, morb = rm["m"], rm["k"], arb(rm["M_orb"])
        if k_r == 0 or (m_r, k_r) not in u0_mk_map:
            return arb(0)
        if (m_r, k_r) not in u0_q_eval_cache:
            oi = u0_mk_map[(m_r, k_r)]
            nb_i = int(pf_u0["mk_nb"][oi])
            u0_q_eval_cache[(m_r, k_r)] = eval_exact_poly_field_mk_arb(
                m_r, k_r, alpha_a, pf_u0["coeffs_re"][oi, :nb_i], pf_u0["coeffs_im"][oi, :nb_i], mode_rec.r_q_a
            )
        ev_u0 = u0_q_eval_cache[(m_r, k_r)]
        i_kap = acb(arb(0), arb(k_r) * alpha_a)
        acc = arb(0)
        for q in range(N_q):
            dzp = i_kap * ev_u0["up"][q]
            dzm = i_kap * ev_u0["um"][q]
            dzz = i_kap * ev_u0["uz"][q]
            dot = half * ((dzp * rm["up"][q].conjugate()).real + (dzm * rm["um"][q].conjugate()).real) + (dzz * rm["uz"][q].conjugate()).real
            acc = acc + dot * wq_a[q]
        return -(arb(Re_P) / gc_a) * morb * acc

    ecc_lcc_jac_checked = 0
    ecc_lcc_jac_viols = 0
    ecc_lcc_max_ratio = 0.0
    for (_src_tag, _loc_j, r_glob, c_glob, stored_val) in ecc_lcc_jac_picks:
        if r_glob == n_c_expected:
            # Augmented pin row: <h, phi_pin>_V = 1 iff c_glob == pin_c_loc else 0
            val_arb = arb(1) if c_glob == pin_c_loc else arb(0)
        elif c_glob == n_c_expected:
            # Augmented wave-speed column: (-Re_P / gamma_c) * P(d_z u_0)
            rm = mode_rec.get_mode(int(core_p0_all[r_glob]), int(core_ph_all[r_glob]), "q", False)
            val_arb = recompute_ws_col_entry_arb(rm)
        else:
            rm = mode_rec.get_mode(int(core_p0_all[r_glob]), int(core_ph_all[r_glob]), "q", False)
            cm = mode_rec.get_mode(int(core_p0_all[c_glob]), int(core_ph_all[c_glob]), "q", True)
            val_arb = recompute_jac_entry_arb(rm, cm, 0, r_glob == c_glob)
        lo_g = arb(stored_val) - arb(max_rad_cc_auth)
        hi_g = arb(stored_val) + arb(max_rad_cc_auth)
        diff_hi = float(abs(val_arb - arb(stored_val)).upper())
        if max_rad_cc_auth > 0:
            ecc_lcc_max_ratio = max(ecc_lcc_max_ratio, diff_hi / max_rad_cc_auth)
        if not (bool(lo_g <= val_arb) and bool(hi_g >= val_arb)):
            ecc_lcc_jac_viols += 1
        ecc_lcc_jac_checked += 1
    print(f"  [3a. Sampled Ecc L_cc Columns vs 266-bit Arb Jacobian ({ecc_lcc_jac_checked} entries across all 48 exported cols, ZERO pad)] "
          f"violations={ecc_lcc_jac_viols} | max|err|/rad={ecc_lcc_max_ratio:.4f}", flush=True)

    # Execute LIFTED full-core cap_sq_lb audit (ZERO heuristic pad!)
    cap_viols = 0
    cap_group_sizes = []
    max_cap_ratio = 0.0
    for (adj, ci, gi, n_modes_g, cap_gpu_lo) in cap_picks:
        key = (int(grp_m_s[gi]), int(grp_k_s[gi]))
        cm_q = mode_rec.get_mode(int(core_p0_64[ci]), int(core_ph_64[ci]), "q", True)
        sum_sq = arb(0)
        for (rp0, rph) in mk_to_rows[key]:
            rm_q = mode_rec.get_mode(rp0, rph, "q", False)
            val_a = recompute_jac_entry_arb(rm_q, cm_q, adj, False)
            sum_sq = sum_sq + val_a * val_a
        cap_group_sizes.append(n_modes_g)
        if float(sum_sq.lower()) > 0:
            max_cap_ratio = max(max_cap_ratio, cap_gpu_lo / float(sum_sq.lower()))
        # ZERO heuristic pad: strict cap_gpu_lo <= sum_sq.lower()!
        if not bool(arb(cap_gpu_lo) <= sum_sq.lower()):
            cap_viols += 1

    # Execute Two-Sided Far-Tail Upper Bound audit (top + small + median + uniform random + zero-but-reachable, ZERO heuristic pad!)
    Qup_cache = {}
    ft_viols = 0
    ft_zero_reach_checked = 0
    ft_zero_reach_masked_used = 0
    min_ft_ratio = float("inf")
    for (adj, reg_name, stratum, ci, best_j, mr, kr, E_gpu) in ft_picks:
        cm = mode_rec.get_mode(int(core_p0_64[ci]), int(core_ph_64[ci]), "cc", True)
        morb = arb(1 if (mr == 0 and kr == 0) else (2 if (mr == 0 or kr == 0) else 4))
        m_c, k_c, s_c = cm["m"], cm["k"], cm["s_ref"]
        orbs = [(m_c, k_c, False, False, arb(1))]
        if m_c > 0: orbs.append((-m_c, k_c, True, False, arb(s_c)))
        if k_c > 0: orbs.append((-m_c, -k_c, True, True, arb(1)))
        if m_c > 0 and k_c > 0: orbs.append((m_c, -k_c, False, True, arb(s_c)))
        gp = [acb(0)] * N_cc; gm = [acb(0)] * N_cc; gz = [acb(0)] * N_cc
        for (sm, sk, swp, dc, sg) in orbs:
            lm, lk = mr - sm, kr - sk
            if (lm, lk) not in bf_cc: continue
            bf_cols = bf_cc[(lm, lk)]
            kap = alpha_a * arb(sk)
            for q in range(N_cc):
                def xf(a): return (a.conjugate() if dc else a) * acb(sg)
                vp = xf(cm["um"][q] if swp else cm["up"][q]); vm = xf(cm["up"][q] if swp else cm["um"][q]); vz = xf(cm["uz"][q])
                dvp = xf(cm["dum"][q] if swp else cm["dup"][q]); dvm = xf(cm["dup"][q] if swp else cm["dum"][q]); dvz = xf(cm["duz"][q])
                dtp = acb(arb(0), arb(sm + 1)) * vp; dtm = acb(arb(0), arb(sm - 1)) * vm; dtz = acb(arb(0), arb(sm)) * vz
                dzp = acb(arb(0), kap) * vp; dzm = acb(arb(0), kap) * vm; dzz = acb(arb(0), kap) * vz
                bf = [bf_cols[fi][q] for fi in range(12)]
                adv_p = bf[0] * dvp + bf[1] * dtp + bf[2] * dzp
                adv_m = bf[0] * dvm + bf[1] * dtm + bf[2] * dzm
                adv_z = bf[0] * dvz + bf[1] * dtz + bf[2] * dzz
                if adj == 0:
                    vr = (vp + vm) * acb(half); vth = (vp - vm) * acb(arb(0), -half)
                    fp = adv_p + vr * bf[3] + vth * bf[4] + vz * bf[5]
                    fm = adv_m + vr * bf[6] + vth * bf[7] + vz * bf[8]
                    fz = adv_z + vr * bf[9] + vth * bf[10] + vz * bf[11]
                else:
                    gt_r = (vp * bf[6] + vm * bf[3]) * acb(half) + vz * bf[9]
                    gt_th = (vp * bf[7] + vm * bf[4]) * acb(half) + vz * bf[10]
                    gt_z = (vp * bf[8] + vm * bf[5]) * acb(half) + vz * bf[11]
                    igt = acb(arb(0), arb(1)) * gt_th
                    fp = -adv_p + gt_r + igt; fm = -adv_m + gt_r - igt; fz = -adv_z + gt_z
                gp[q] = gp[q] + fp * acb(arb(Re_P))
                gm[q] = gm[q] + fm * acb(arb(Re_P))
                gz[q] = gz[q] + fz * acb(arb(Re_P))
        if reg_name == "RegionB":
            if (mr, kr) not in Qup_cache:
                ntr_eff = max(48, min(80, (168 - mr) // 2)) if qup_N_tr == 0 else qup_N_tr
                qres = build_cyl_stokes_trial_and_Q_up(mr, kr, 39.0 / 16.0, N_g=M_g, N_tr=ntr_eff, use_arb=True)
                dim_q = 3 * M_g
                Qup_cache[(mr, kr)] = arb_mat([[arb(float(qres["Q_lo"][i, j])).union(arb(float(qres["Q_hi"][i, j]))) for j in range(dim_q)] for i in range(dim_q)])
            Qm = Qup_cache[(mr, kr)]
            dim_q = 3 * M_g
            Tpm = Tev_a if ((mr + 1) % 2 == 0) else Tod_a
            Tz = Tev_a if (mr % 2 == 0) else Tod_a
            gz_s = [acb(z.imag, -z.real) for z in gz] if kr > 0 else gz
            vr = arb_mat(dim_q, 1); vi = arb_mat(dim_q, 1)
            for comp, arr, Tm in ((0, gp, Tpm), (1, gm, Tpm), (2, gz_s, Tz)):
                ar_v = Tm * arb_mat([[z.real] for z in arr])
                ai_v = Tm * arb_mat([[z.imag] for z in arr])
                for j in range(M_g):
                    vr[comp * M_g + j, 0] = ar_v[j, 0]; vi[comp * M_g + j, 0] = ai_v[j, 0]
            E_arb = morb * ((vr.transpose() * (Qm * vr))[0, 0] + (vi.transpose() * (Qm * vi))[0, 0])
        else:
            # Region A: EXACT continuous weighted Chebyshev Gram contraction Re(c)^T G Re(c) + Im(c)^T G Im(c)
            # (literal zero quadrature error on retained degree <= 2*M_g - 1; degrees >= 2*M_g bounded by delta_bessel_V!)
            j_lb = j01_a if mr <= 1 else arb(mr - 1)
            lam_lb = (arb(kr) * alpha_a) ** 2 + j_lb * j_lb
            Tpm = Tev_a if ((mr + 1) % 2 == 0) else Tod_a
            Tz = Tev_a if (mr % 2 == 0) else Tod_a
            Gpm = Gev_a if ((mr + 1) % 2 == 0) else God_a
            Gz = Gev_a if (mr % 2 == 0) else God_a
            l2 = arb(0)
            for wt_c, arr, Tm, Gm in ((half, gp, Tpm, Gpm), (half, gm, Tpm, Gpm), (arb(1), gz, Tz, Gz)):
                cr_v = Tm * arb_mat([[z.real] for z in arr])
                ci_v = Tm * arb_mat([[z.imag] for z in arr])
                ec = (cr_v.transpose() * (Gm * cr_v))[0, 0] + (ci_v.transpose() * (Gm * ci_v))[0, 0]
                l2 = l2 + wt_c * ec
            E_arb = morb * l2 / lam_lb
        # ZERO heuristic pad: strict E_arb.upper() <= E_gpu for nonzero entries;
        # when E_gpu == 0.0 (masked by GPU host), apply ONLY the rigorous D_mask per-column squared allowance!
        if not (math.isfinite(E_gpu) and E_gpu >= 0.0):
            ft_viols += 1
        elif E_gpu == 0.0:
            ft_zero_reach_checked += 1
            if not bool(E_arb.upper() <= arb(0)):
                if bool(E_arb.upper() <= D_mask_col_sq_a):
                    ft_zero_reach_masked_used += 1
                else:
                    ft_viols += 1
        else:
            if float(E_arb.mid()) > 0:
                min_ft_ratio = min(min_ft_ratio, E_gpu / float(E_arb.mid()))
            if not bool(E_arb.upper() <= arb(E_gpu)):
                ft_viols += 1
    n_regA_ft = sum(1 for x in ft_picks if x[1] == "RegionA")
    n_regB_ft = sum(1 for x in ft_picks if x[1] == "RegionB")
    print(f"  [3b. Sampled Far-Tail Upper ({len(ft_picks)}: {n_regB_ft} RegionB + {n_regA_ft} RegionA; {ft_zero_reach_checked} zero-reachable, {ft_zero_reach_masked_used} D_mask) & Full-Core cap_sq_lb ({len(cap_picks)}, group_sizes={cap_group_sizes}, ZERO pad)] "
          f"ft_viols={ft_viols} (min E_gpu/E_arb={min_ft_ratio:.12f}) | cap_viols={cap_viols} (max cap_gpu/cap_arb={max_cap_ratio:.12f})", flush=True)

    # 3c. MANDATORY Exported A_c & L_cc rigorous (I_c - A_c L_cc_mid) enclosure + |A_c|*J_rad check
    #     + cross-block row/col vector consistency + Arb ||A_c row||_2 <= norm_Ac_hi across ALL 48 exported rows!
    ecc_jrad_checked = 0; ecc_jrad_viols = 0
    samp_ecc_rand_checked = 0; samp_ecc_rand_viols = 0
    ac_rownorm_checked = 0; ac_rownorm_viols = 0
    max_ac_rownorm_hi = 0.0
    n_c_expected = int(cert["shells"]["n_c"])
    nc_aug_expected = n_c_expected + 1
    norm_Ac_hi_3c = _require_nonneg_finite(cert["norms_and_coercivity"]["norm_Ac_hi"], "norm_Ac_hi")
    norm_Ac_hi_a = arb(norm_Ac_hi_3c)
    required_ecc_keys = (
        "ecc_row_ids_16", "ecc_col_ids_16", "A_c_rows_16", "L_cc_cols_16",
        "ecc_check_lo_16x16", "ecc_check_hi_16x16", "max_rad_cc",
        "ecc_rand_rows_32", "ecc_rand_cols_32", "A_c_rand_rows_32", "L_cc_rand_cols_32",
        "samp_ecc_i", "samp_ecc_j", "samp_ecc_lo", "samp_ecc_hi",
    )
    missing_ecc = [k for k in required_ecc_keys if k not in sp.files]
    if missing_ecc:
        raise ValueError(f"Missing mandatory Ecc spot-check block(s): {missing_ecc}")

    row_ids = _is_strict_int_array(sp["ecc_row_ids_16"], "ecc_row_ids_16")
    col_ids = _is_strict_int_array(sp["ecc_col_ids_16"], "ecc_col_ids_16")
    A_rows = np.asarray(sp["A_c_rows_16"], dtype=np.float64)
    L_cols = np.asarray(sp["L_cc_cols_16"], dtype=np.float64)
    elo, ehi = _check_finite_ordered_iv(sp["ecc_check_lo_16x16"], sp["ecc_check_hi_16x16"], "ecc_check_16x16")
    max_rad_cc_json_3c = _require_nonneg_finite(cert["max_jac_entry_rad"]["cc"], "cert.max_jac_entry_rad.cc")
    max_rad_cc_f = _require_nonneg_finite(sp["max_rad_cc"], "sp.max_rad_cc")
    if max_rad_cc_f != max_rad_cc_json_3c:
        raise ValueError(
            f"Inconsistent max_rad_cc: spot NPZ ({max_rad_cc_f!r}) != cert JSON max_jac_entry_rad.cc ({max_rad_cc_json_3c!r})"
        )
    jrad_a = arb(max_rad_cc_f)
    if len(row_ids) != 16 or len(set(int(x) for x in row_ids)) != 16:
        raise ValueError(f"ecc_row_ids_16 must contain 16 strictly distinct row IDs, got len={len(row_ids)} unique={len(set(int(x) for x in row_ids))}")
    if len(col_ids) != 16 or len(set(int(x) for x in col_ids)) != 16:
        raise ValueError(f"ecc_col_ids_16 must contain 16 strictly distinct col IDs, got len={len(col_ids)} unique={len(set(int(x) for x in col_ids))}")
    if A_rows.shape != (16, nc_aug_expected) or L_cols.shape != (nc_aug_expected, 16) or elo.shape != (16, 16):
        raise ValueError(f"Unexpected Ecc 16x16 shapes: A={A_rows.shape}, L={L_cols.shape}, elo={elo.shape} (expected nc_aug={nc_aug_expected})")
    if not (np.all(np.isfinite(A_rows)) and np.all(np.isfinite(L_cols))):
        raise ValueError("Non-finite values in A_c_rows_16 or L_cc_cols_16!")
    if not (np.all((row_ids >= 0) & (row_ids < nc_aug_expected)) and np.all((col_ids >= 0) & (col_ids < nc_aug_expected))):
        raise ValueError("Out-of-bounds row/col IDs in ecc_row_ids_16 / ecc_col_ids_16!")

    r32 = _is_strict_int_array(sp["ecc_rand_rows_32"], "ecc_rand_rows_32")
    c32 = _is_strict_int_array(sp["ecc_rand_cols_32"], "ecc_rand_cols_32")
    A_r32 = np.asarray(sp["A_c_rand_rows_32"], dtype=np.float64)
    L_c32 = np.asarray(sp["L_cc_rand_cols_32"], dtype=np.float64)
    if A_r32.shape != (len(r32), nc_aug_expected) or L_c32.shape != (nc_aug_expected, len(c32)):
        raise ValueError(f"Unexpected Ecc random shapes: A_r32={A_r32.shape}, L_c32={L_c32.shape}")
    if not (np.all(np.isfinite(A_r32)) and np.all(np.isfinite(L_c32))):
        raise ValueError("Non-finite values in A_c_rand_rows_32 or L_cc_rand_cols_32!")
    if len(set(int(x) for x in r32)) != len(r32) or len(set(int(x) for x in c32)) != len(c32):
        raise ValueError("Duplicate row/col IDs in ecc_rand_rows_32 / ecc_rand_cols_32!")
    # Cross-block vector consistency check (Astra M6): any global row/col ID appearing in BOTH
    # structured and random Ecc payloads MUST supply the exact same vector!
    r16_map = {int(v): idx for idx, v in enumerate(row_ids)}
    c16_map = {int(v): idx for idx, v in enumerate(col_ids)}
    for idx_r32, rg_val in enumerate(r32):
        rg_i = int(rg_val)
        if rg_i in r16_map and not np.array_equal(A_rows[r16_map[rg_i]], A_r32[idx_r32]):
            raise ValueError(f"Inconsistent A_c vector for shared global row ID {rg_i} between structured and random Ecc blocks!")
    for idx_c32, cg_val in enumerate(c32):
        cg_i = int(cg_val)
        if cg_i in c16_map and not np.array_equal(L_cols[:, c16_map[cg_i]], L_c32[:, idx_c32]):
            raise ValueError(f"Inconsistent L_cc vector for shared global col ID {cg_i} between structured and random Ecc blocks!")

    n_r, nc_len = A_rows.shape
    n_c_loc = L_cols.shape[1]
    A_mat = arb_mat(n_r, nc_len)
    L_mat = arb_mat(nc_len, n_c_loc)
    abs_row_sums = [arb(0)] * n_r
    for ii in range(n_r):
        s_abs = arb(0)
        s_sq = arb(0)
        for k in range(nc_len):
            v = arb(float(A_rows[ii, k]))
            A_mat[ii, k] = v
            s_abs = s_abs + abs(v)
            s_sq = s_sq + v * v
        abs_row_sums[ii] = s_abs
        rn2 = s_sq.sqrt()
        max_ac_rownorm_hi = max(max_ac_rownorm_hi, arb_to_f64_iv(rn2)[1])
        if not bool(rn2 <= norm_Ac_hi_a):
            ac_rownorm_viols += 1
        ac_rownorm_checked += 1
    for k in range(nc_len):
        for jj in range(n_c_loc):
            L_mat[k, jj] = arb(float(L_cols[k, jj]))
    prod_mat = A_mat * L_mat
    seen_ecc_coords = set()
    sub_frob_sq = arb(0)
    for ii in range(n_r):
        r_glob = int(row_ids[ii])
        rad_prop = abs_row_sums[ii] * jrad_a
        for jj in range(n_c_loc):
            c_glob = int(col_ids[jj])
            exact_mid = (arb(1) if r_glob == c_glob else arb(0)) - prod_mat[ii, jj]
            lo_a, hi_a = arb(float(elo[ii, jj])), arb(float(ehi[ii, jj]))
            if not (bool(lo_a <= exact_mid) and bool(exact_mid <= hi_a)):
                ecc_jrad_viols += 1
            mag_tot = abs(exact_mid) + rad_prop
            seen_ecc_coords.add((r_glob, c_glob))
            sub_frob_sq = sub_frob_sq + mag_tot * mag_tot
            ecc_jrad_checked += 1

    # Check ALL 128 strictly distinct random samp_ecc entries, pairwise DISJOINT from the 256 structured coordinates
    # (union == 384 unique coordinates), and validate midpoint AND propagated |A_c|*J_rad on EVERY independently supplied row!
    si_arr = _is_strict_int_array(sp["samp_ecc_i"], "samp_ecc_i")
    sj_arr = _is_strict_int_array(sp["samp_ecc_j"], "samp_ecc_j")
    slo_arr, shi_arr = _check_finite_ordered_iv(sp["samp_ecc_lo"], sp["samp_ecc_hi"], "samp_ecc")
    if len(si_arr) != 128 or len(sj_arr) != 128 or len(slo_arr) != 128:
        raise ValueError(f"Expected exactly 128 random samp_ecc entries, got {len(si_arr)}")
    rand_coord_pairs = [(int(si_arr[idx_e]), int(sj_arr[idx_e])) for idx_e in range(len(si_arr))]
    rand_coord_set = set(rand_coord_pairs)
    if len(rand_coord_set) != 128:
        raise ValueError(f"samp_ecc coordinates must be 128 strictly distinct (i, j) pairs, got {len(rand_coord_set)} unique!")
    cross_overlap = seen_ecc_coords & rand_coord_set
    if cross_overlap or len(seen_ecc_coords | rand_coord_set) != 384:
        raise ValueError(
            f"Ecc structured (256) and random (128) coordinates must be strictly pairwise disjoint "
            f"(expected 384 unique coordinates, got overlap={len(cross_overlap)}, union={len(seen_ecc_coords | rand_coord_set)})!"
        )
    r32_map = {int(v): idx for idx, v in enumerate(r32)}
    c32_map = {int(v): idx for idx, v in enumerate(c32)}
    Am32 = arb_mat(len(r32), A_r32.shape[1])
    Lm32 = arb_mat(L_c32.shape[0], len(c32))
    abs_r32_sums = [arb(0)] * len(r32)
    for ii in range(len(r32)):
        s_abs = arb(0)
        s_sq = arb(0)
        for k in range(A_r32.shape[1]):
            v = arb(float(A_r32[ii, k]))
            Am32[ii, k] = v
            s_abs = s_abs + abs(v)
            s_sq = s_sq + v * v
        abs_r32_sums[ii] = s_abs
        rn2 = s_sq.sqrt()
        max_ac_rownorm_hi = max(max_ac_rownorm_hi, arb_to_f64_iv(rn2)[1])
        if not bool(rn2 <= norm_Ac_hi_a):
            ac_rownorm_viols += 1
        ac_rownorm_checked += 1
    for k in range(L_c32.shape[0]):
        for jj in range(len(c32)):
            Lm32[k, jj] = arb(float(L_c32[k, jj]))
    P32 = Am32 * Lm32
    E_cc_hi_f = _require_nonneg_finite(cert["norms_and_coercivity"]["E_cc_hi"], "E_cc_hi")
    E_cc_hi_a = arb(E_cc_hi_f)
    for idx_e in range(len(si_arr)):
        ri_g, cj_g = int(si_arr[idx_e]), int(sj_arr[idx_e])
        if ri_g not in r32_map or cj_g not in c32_map or not (0 <= ri_g < nc_aug_expected and 0 <= cj_g < nc_aug_expected):
            raise ValueError(f"Random samp_ecc coord ({ri_g}, {cj_g}) missing from r32/c32 or out of bounds!")
        ii_loc = r32_map[ri_g]; jj_loc = c32_map[cj_g]
        exact_e = (arb(1) if ri_g == cj_g else arb(0)) - P32[ii_loc, jj_loc]
        lo_e, hi_e = arb(float(slo_arr[idx_e])), arb(float(shi_arr[idx_e]))
        if not (bool(lo_e <= exact_e) and bool(exact_e <= hi_e)):
            samp_ecc_rand_viols += 1
            ecc_jrad_viols += 1
        # Unconditional propagated |A_c|*J_rad bound on EVERY independently supplied random row!
        rad_prop_r = abs_r32_sums[ii_loc] * jrad_a
        mag_tot_r = abs(exact_e) + rad_prop_r
        if not bool(mag_tot_r <= E_cc_hi_a):
            samp_ecc_rand_viols += 1
            ecc_jrad_viols += 1
        seen_ecc_coords.add((ri_g, cj_g))
        sub_frob_sq = sub_frob_sq + mag_tot_r * mag_tot_r
        samp_ecc_rand_checked += 1
        ecc_jrad_checked += 1
    if not bool(sub_frob_sq.sqrt() <= E_cc_hi_a):
        ecc_jrad_viols += 1
    print(f"  [3c. Sampled 266-bit Arb (I_c - A_c L_cc_mid) & |A_c|*J_rad<=E_cc ({ecc_jrad_checked} entries = 256 grid + {samp_ecc_rand_checked} disjoint rand samp_ecc, {len(seen_ecc_coords)} unique) + A_c row 2-norms ({ac_rownorm_checked} rows)] "
          f"ecc_viols={ecc_jrad_viols} | rownorm_viols={ac_rownorm_viols} (max||row||_2={max_ac_rownorm_hi:.4f} <= {norm_Ac_hi_3c:.4f}) | sub_F={float(sub_frob_sq.sqrt().upper()):.3e} <= E_cc={E_cc_hi_f:.3e}", flush=True)

    # Independently certify Lemma 5.2 (already computed above in 3a-mask; re-verify non-empty here)
    require_cond(bool(delta_bessel_V_exact_a <= arb(cert["constants"]["delta_bessel_V_hi"])), "delta_bessel_V_exact exceeds cert delta_bessel_V_hi!")

    # 4. Exact 266-bit Arb Theorem Assembly WITH CPU All-Orbit Residual, Exact Augmented eps_dL, Exact c_far_ub, Exact delta_col!
    nc = cert["norms_and_coercivity"]; rp = cert["radii_polynomial"]; cst = cert["constants"]
    # Strictly enforce finiteness and nonnegativity on ALL error allowances & operator norms at point of use!
    S_max_hi_f = _require_nonneg_finite(cst["S_max_hi"], "S_max_hi")
    alpha_col_lo_f = _require_finite(cst["alpha_col_lo"], "alpha_col_lo")
    alpha_inf_lo_f = _require_finite(cst["alpha_inf_lo"], "alpha_inf_lo")
    R_off_hi_f = _require_nonneg_finite(nc["R_off_hi"], "R_off_hi")
    norm_Ac_hi_f = _require_nonneg_finite(nc["norm_Ac_hi"], "norm_Ac_hi")
    norm_Wccol_hi_f = _require_nonneg_finite(nc["norm_Wccol_hi"], "norm_Wccol_hi")
    norm_Lcolc_hi_f = _require_nonneg_finite(nc["norm_Lcolc_hi"], "norm_Lcolc_hi")
    norm_X_hi_f = _require_nonneg_finite(nc["norm_X_hi"], "norm_X_hi")
    mu_col_lo_f = _require_finite(nc["mu_col_lo"], "mu_col_lo")
    tau_f = _require_nonneg_finite(nc["tau"], "tau")
    if not (tau_f > 0.0):
        raise ValueError(f"tau must be > 0, got {tau_f}")
    d1_ext_hi_f = _require_nonneg_finite(nc["d1_ext_hi"], "d1_ext_hi")
    d1_far_hi_f = _require_nonneg_finite(nc["d1_far_hi"], "d1_far_hi")
    d2_c_ext_hi_f = _require_nonneg_finite(nc["d2_c_ext_hi"], "d2_c_ext_hi")
    d2_c_far_hi_f = _require_nonneg_finite(nc["d2_c_far_hi"], "d2_c_far_hi")
    d2_c_inf_hi_f = _require_nonneg_finite(nc["d2_c_inf_hi"], "d2_c_inf_hi")
    d2_col_ext_hi_f = _require_nonneg_finite(nc["d2_col_ext_hi"], "d2_col_ext_hi")
    d2_col_far_hi_f = _require_nonneg_finite(nc["d2_col_far_hi"], "d2_col_far_hi")
    d2_col_inf_hi_f = _require_nonneg_finite(nc["d2_col_inf_hi"], "d2_col_inf_hi")
    d2_far_hi_f = _require_nonneg_finite(nc["d2_far_hi"], "d2_far_hi")
    pin_res_hi_f = _require_nonneg_finite(rp["pin_res_hi"], "pin_res_hi")
    for svd_k in ("svd_Ac", "svd_Wccol"):
        for sk_i in ("u_hi", "frob_far_hi", "rem_hi"):
            _require_nonneg_finite(nc[svd_k][sk_i], f"{svd_k}.{sk_i}")
    # Trust-boundary transparency: explicitly label every global operator/coercivity scalar from the closed GPU engine.
    closed_engine_scalars = {
        "S_max_hi": S_max_hi_f,
        "alpha_col_lo": alpha_col_lo_f,
        "alpha_inf_lo": alpha_inf_lo_f,
        "E_cc_hi": E_cc_hi_f,
        "R_off_hi": R_off_hi_f,
        "norm_Ac_hi": norm_Ac_hi_f,
        "norm_Wccol_hi": norm_Wccol_hi_f,
        "norm_Lcolc_hi": norm_Lcolc_hi_f,
        "norm_X_hi": norm_X_hi_f,
        "mu_col_lo": mu_col_lo_f,
        "d1_ext_hi": d1_ext_hi_f,
        "d1_far_hi": d1_far_hi_f,
        "d2_c_ext_hi": d2_c_ext_hi_f,
        "d2_c_far_hi": d2_c_far_hi_f,
        "d2_col_ext_hi": d2_col_ext_hi_f,
        "d2_col_far_hi": d2_col_far_hi_f,
        "d2_far_hi": d2_far_hi_f,
        "svd_Ac": nc["svd_Ac"],
        "svd_Wccol": nc["svd_Wccol"],
    }
    run_tag = f"[Re_P={int(Re_P)} {cert_arch}]"
    print(f"  [3d. Closed-Engine Global Bounds Read From GPU JSON (Trust Boundary) {run_tag}]:", flush=True)
    for k_ce, v_ce in closed_engine_scalars.items():
        if isinstance(v_ce, dict):
            v_str = ", ".join(f"{sk}={sv:.6g}" for sk, sv in v_ce.items())
            print(f"      {run_tag} {k_ce} = {{{v_str}}}  -- NOT INDEPENDENTLY CHECKED (closed GPU certificate)", flush=True)
        else:
            print(f"      {run_tag} {k_ce} = {v_ce:.12g}  -- NOT INDEPENDENTLY CHECKED (closed GPU certificate)", flush=True)

    # Verify intermediate scalar coercivity & quadrature assembly inequalities in 266-bit Arb!
    alpha_col_arb = arb(1) - arb(Re_P) * arb(cst["S_max_hi"]) / (arb(78) ** 2)
    alpha_inf_arb = arb(1) - arb(Re_P) * arb(cst["S_max_hi"]) / (arb(96) ** 2)
    require_cond(bool(arb(cst["alpha_col_lo"]) <= alpha_col_arb), "alpha_col_lo exceeds 1 - Re_P*S_max/78^2!")
    require_cond(bool(arb(cst["alpha_inf_lo"]) <= alpha_inf_arb), "alpha_inf_lo exceeds 1 - Re_P*S_max/96^2!")
    # Verify raw unmasked GPU SVD assembly inequalities (prior to conservative far-mask charge D_far_mask_a)
    for d2_key, svd_key in (("d2_c_far_hi", "svd_Ac"), ("d2_col_far_hi", "svd_Wccol")):
        svd_d = nc[svd_key]
        require_cond(bool(arb(nc[d2_key]) >= arb(svd_d["u_hi"]) * arb(svd_d["frob_far_hi"]) + arb(svd_d["rem_hi"]) * arb(nc["d2_far_hi"])), f"{d2_key} < u*frob + rem*d2_far!")
    require_cond(bool(arb(nc["d2_c_inf_hi"]) >= (arb(nc["d2_c_ext_hi"]) ** 2 + arb(nc["d2_c_far_hi"]) ** 2).sqrt()), "raw d2_c_inf_hi < hypot(d2_c_ext, d2_c_far)!")
    require_cond(bool(arb(nc["d2_col_inf_hi"]) >= (arb(nc["d2_col_ext_hi"]) ** 2 + arb(nc["d2_col_far_hi"]) ** 2).sqrt()), "raw d2_col_inf_hi < hypot(d2_col_ext, d2_col_far)!")
    # Unconditionally fold BOTH the conservative far-tail zero-energy mask allowance D_far_mask_a
    # (<= 1.109e-10 on d1_far, and rem_hi * D_far_mask_a on d2_c_far and d2_col_far) AND the
    # exact 266-bit CPU Arb wave-speed far-tail bound c_far_ub in quadrature!
    if "D_far_mask_a" not in locals():
        require_cond(bool(arb(3).bessel_j(arb(0)) < 0), "Independent j_{0,1} < 3 check failed!")
        D_far_mask_a = arb(int(cert["shells"]["n_c"])).sqrt() * arb(cst["delta_bessel_V_hi"]) * arb(3) / arb(96)
        D_far_mask_hi = arb_to_f64_iv(D_far_mask_a)[1]
    d1_far_masked_a = arb(nc["d1_far_hi"]) + D_far_mask_a
    d1_far_exact_a = (d1_far_masked_a ** 2 + c_far_ub_a ** 2).sqrt()
    d1_inf_exact_a = (arb(nc["d1_ext_hi"]) ** 2 + d1_far_masked_a ** 2 + c_far_ub_a ** 2).sqrt()
    d2_c_far_masked_a = arb(nc["d2_c_far_hi"]) + arb(nc["svd_Ac"]["rem_hi"]) * D_far_mask_a
    d2_col_far_masked_a = arb(nc["d2_col_far_hi"]) + arb(nc["svd_Wccol"]["rem_hi"]) * D_far_mask_a
    d2_c_inf_arb_a = (arb(nc["d2_c_ext_hi"]) ** 2 + d2_c_far_masked_a ** 2).sqrt()
    d2_col_inf_arb_a = (arb(nc["d2_col_ext_hi"]) ** 2 + d2_col_far_masked_a ** 2).sqrt()
    d1_inf_exact_hi = arb_to_f64_iv(d1_inf_exact_a)[1]
    d1_far_exact_hi = arb_to_f64_iv(d1_far_exact_a)[1]
    d2_c_inf_exact_hi = arb_to_f64_iv(d2_c_inf_arb_a)[1]
    d2_col_inf_exact_hi = arb_to_f64_iv(d2_col_inf_arb_a)[1]

    # Read norm_Lcolc_hi and norm_X_hi strictly from JSON (zero log-text parsing)
    norm_Lcolc_val = nc["norm_Lcolc_hi"]
    norm_X_val = nc["norm_X_hi"]

    tau_a = arb(nc["tau"]); Ecc_a = arb(nc["E_cc_hi"]); Roff_a = arb(nc["R_off_hi"])
    norm_Lcolc_a = arb(norm_Lcolc_val); norm_X_a = arb(norm_X_val)
    # Exact Collar-Identity algebraic defect:
    # W_{c,col}^T L_{c,col} - (P_0 - tau G) = R_off X + (R_off - L_{col,c} - tau X^T)(I - E)^{-1} E X
    delta_col_a = Roff_a * norm_X_a + (Roff_a + norm_Lcolc_a + tau_a * norm_X_a) * (Ecc_a / (arb(1) - Ecc_a)) * norm_X_a
    delta_col_hi = arb_to_f64_iv(delta_col_a)[1]
    q11 = tau_a * (arb(1) - Ecc_a)
    q22 = arb(nc["mu_col_lo"]) - delta_col_a
    q33 = arb(cst["alpha_inf_lo"])
    q12 = Roff_a / arb(2)
    q13 = (d1_inf_exact_a + tau_a * d2_c_inf_arb_a) / arb(2)
    q23 = d2_col_inf_arb_a / arb(2)
    # Compute tight certified Sylvester lower bound lam_min(Q3) and verify all 3 principal minors > 0 in 266-bit Arb!
    # Tight cushion (1e-11 first, with wider fallback) preserves the archived v1.2.0 upper uniqueness radius r_+ directly.
    Q3_fp = np.array([
        [float(q11.lower()), -float(q12.upper()), -float(q13.upper())],
        [-float(q12.upper()), float(q22.lower()), -float(q23.upper())],
        [-float(q13.upper()), -float(q23.upper()), float(q33.lower())],
    ], dtype=np.float64)
    eig0_fp = float(np.linalg.eigvalsh(Q3_fp)[0])
    lam_eff_f = 0.0
    q3_ok = False
    d3_m = arb(0)
    for syl_margin in (1e-11, 1e-10, 1e-9):
        cand_lam = max(0.0, eig0_fp - syl_margin)
        cand_a = arb(cand_lam)
        d1_c = q11 - cand_a
        d2_c = (q11 - cand_a) * (q22 - cand_a) - q12 * q12
        d3_c = ((q11 - cand_a) * ((q22 - cand_a) * (q33 - cand_a) - q23 * q23)
                - q12 * (q12 * (q33 - cand_a) + q23 * q13)
                - q13 * (q12 * q23 + (q22 - cand_a) * q13))
        if bool(cand_a > 0) and bool(d1_c > 0) and bool(d2_c > 0) and bool(d3_c > 0):
            lam_eff_f = cand_lam
            lam_a = cand_a
            d3_m = d3_c
            q3_ok = True
            break
    if not q3_ok:
        lam_eff_f = max(0.0, eig0_fp - 1e-9)
        lam_a = arb(lam_eff_f)
    q3_d3_lo_out = arb_to_f64_iv(d3_m)[0] if q3_ok else None

    aw = tau_a * arb(nc["norm_Ac_hi"]); bw = arb(nc["norm_Wccol_hi"])
    sw = aw * aw + bw * bw + arb(1)
    norm_W = ((sw + (sw * sw - arb(4) * aw * aw).sqrt()) / arb(2)).sqrt()
    if bool(norm_W.upper() < arb(1)):
        norm_W = arb(1)

    # Enforce fixed theorem parameter gamma_c = 1/2 (reject -0.5, 2, 1e10, NaN, or any mismatch!)
    gc_a = _require_fixed_gamma_c(cert)
    kap_c = arb(1) / (gc_a * c4_a * j01_a)
    M2_a = arb(Re_P) * c4_a * (arb(1) + (arb(1) + kap_c * kap_c).sqrt())
    u_V_a = arb(u_V_lo_arb); u_ax_a = arb(u_ax_lo_arb); u_az_a = arb(u_az_lo_arb)

    # Fail-closed archived v1.2.0 r_+ evaluation (archived_rp_val is strictly bound above — NEVER defaults to True!)
    p_archived_rp_hi_out = None
    p_archived_rp_exported_hi_out = None
    p_exported_rp_hi_out = None
    archived_rp_ok = False
    if q3_ok:
        K0_a = norm_W / lam_a
        # Feed CPU-computed all-orbit PDE residual ||F(u_bar, c_bar)||_V* directly into Y_0 (with verified pin_res_hi == 0.0)
        Y0_a = K0_a * (res_Vstar_cpu_a ** 2 + arb(pin_res_hi_f) ** 2).sqrt()
        Z1_a = K0_a * eps_dL_aug_a
        Z2_a = K0_a * M2_a
        k0_hi_out = arb_to_f64_iv(K0_a)[1]
        y0_hi_out = arb_to_f64_iv(Y0_a)[1]
        z1_hi_out = arb_to_f64_iv(Z1_a)[1]
        z2_hi_out = arb_to_f64_iv(Z2_a)[1]
        one_m_Z1 = arb(1) - Z1_a
        disc_a = one_m_Z1 * one_m_Z1 - arb(2) * Y0_a * Z2_a
        disc_lo_out = arb_to_f64_iv(disc_a)[0]

        def _p_exported_arb(r_f64):
            ra = arb(r_f64)
            return (arb(z2_hi_out) / arb(2)) * ra * ra - (arb(1) - arb(z1_hi_out)) * ra + arb(y0_hi_out)

        if bool(one_m_Z1 > 0) and bool(disc_a > 0):
            r_minus_a = (one_m_Z1 - disc_a.sqrt()) / Z2_a
            r_plus_a = (one_m_Z1 + disc_a.sqrt()) / Z2_a
            r_star_f = arb_to_f64_iv(r_minus_a * arb(15) / arb(10))[1]
            r_s = arb(r_star_f)
            p_r = (Z2_a / arb(2)) * r_s * r_s - one_m_Z1 * r_s + Y0_a
            contr = Z1_a + Z2_a * r_s
            r_lo_sub = arb_to_f64_iv(r_minus_a)[1]
            r_hi_sub = arb_to_f64_iv(r_plus_a)[0]
            # Guarantee the exported outward-rounded triple (Y0_arb_hi, Z1_aug_arb_hi, Z2_arb_hi) ALONE
            # also strictly certifies p_exported(r_plus_lo) < 0 (stepping down by at most a few ULPs if needed)!
            for _step in range(8):
                if bool(_p_exported_arb(r_hi_sub) < 0):
                    break
                r_hi_sub = math.nextafter(r_hi_sub, -math.inf)
            p_r_hi_sub = (Z2_a / arb(2)) * arb(r_hi_sub) * arb(r_hi_sub) - one_m_Z1 * arb(r_hi_sub) + Y0_a
            p_exp_r_hi_sub = _p_exported_arb(r_hi_sub)
            p_exported_rp_hi_out = arb_to_f64_iv(p_exp_r_hi_sub)[1]
            rp_arch_a = arb(archived_rp_val)
            p_arch_a = (Z2_a / arb(2)) * rp_arch_a * rp_arch_a - one_m_Z1 * rp_arch_a + Y0_a
            p_arch_exp_a = _p_exported_arb(archived_rp_val)
            p_archived_rp_hi_out = arb_to_f64_iv(p_arch_a)[1]
            p_archived_rp_exported_hi_out = arb_to_f64_iv(p_arch_exp_a)[1]
            archived_rp_ok = bool(bool(p_arch_a < 0) and bool(p_arch_exp_a < 0) and r_hi_sub >= archived_rp_val)
            c_lo = arb_to_f64_iv(arb(c_bar) - r_s / gc_a)[0]
            c_hi = arb_to_f64_iv(arb(c_bar) + r_s / gc_a)[1]
            c_rad_hi = arb_to_f64_iv(r_s / gc_a)[1]
            c_enc_ok = bool(
                math.isfinite(c_lo) and math.isfinite(c_hi) and c_lo <= c_hi
                and math.isfinite(c_rad_hi) and c_rad_hi >= 0.0
                and math.isfinite(r_star_f) and r_star_f > 0.0
                and math.isfinite(r_lo_sub) and math.isfinite(r_hi_sub) and 0.0 < r_lo_sub < r_star_f < r_hi_sub
            )
            thm_ok = bool(
                q3_ok and c_enc_ok and bool(one_m_Z1 > 0) and bool(disc_a > 0)
                and bool(p_r < 0) and bool(contr < 1)
                and bool(p_r_hi_sub < 0) and bool(p_exp_r_hi_sub < 0)
                and archived_rp_ok
            )
            u_star_V_lo = arb_to_f64_iv(u_V_a - r_s)[0]
            u_star_ax_lo = arb_to_f64_iv(u_ax_a - r_s)[0]
            u_star_az_lo = arb_to_f64_iv(u_az_a - r_s)[0]
            g3_ok = bool(thm_ok and bool(arb(u_star_V_lo) > arb(10000) * r_s)
                         and bool(arb(u_star_ax_lo) > arb(1000) * r_s)
                         and bool(arb(u_star_az_lo) > arb(1000) * r_s))
            # m4: Rigorous 266-bit Arb bulk velocity U_bulk*, bulk Reynolds Re_m*, c*/U_bulk*, friction factor f_D*!
            # |U_bulk(u*) - U_bulk(u_bar)| <= ||u* - u_bar||_{L2_mu} <= ||u* - u_bar||_V / j_{0,1} <= r* / j_{0,1}
            u_bulk_rad = r_s / j01_a
            U_bulk_iv = (U_bulk_bar_a - u_bulk_rad).union(U_bulk_bar_a + u_bulk_rad)
            Re_m_iv = arb(2) * arb(Re_P) * U_bulk_iv
            c_iv = (arb(c_bar) - r_s / gc_a).union(arb(c_bar) + r_s / gc_a)
            c_over_Ub_iv = c_iv / U_bulk_iv
            f_D_iv = arb(16) / (arb(Re_P) * U_bulk_iv * U_bulk_iv)
            U_bulk_enc = list(arb_to_f64_iv(U_bulk_iv))
            Re_m_enc = list(arb_to_f64_iv(Re_m_iv))
            c_over_Ub_enc = list(arb_to_f64_iv(c_over_Ub_iv))
            f_D_enc = list(arb_to_f64_iv(f_D_iv))
            p_r_hi_out = arb_to_f64_iv(p_r)[1]
            contr_hi_out = arb_to_f64_iv(contr)[1]
            nl_rat_out = arb_to_f64_iv(arb(u_star_V_lo) / r_s)[0]
            ax_rat_out = arb_to_f64_iv(arb(u_star_ax_lo) / r_s)[0]
            az_rat_out = arb_to_f64_iv(arb(u_star_az_lo) / r_s)[0]
        else:
            thm_ok = False; g3_ok = False
            r_lo_sub = r_star_f = r_hi_sub = p_r_hi_out = contr_hi_out = None
            c_lo = c_hi = c_rad_hi = None
            u_star_V_lo = u_star_ax_lo = u_star_az_lo = None
            nl_rat_out = ax_rat_out = az_rat_out = None
            U_bulk_enc = Re_m_enc = c_over_Ub_enc = f_D_enc = None
    else:
        thm_ok = False; g3_ok = False
        k0_hi_out = y0_hi_out = z1_hi_out = z2_hi_out = disc_lo_out = None
        r_lo_sub = r_star_f = r_hi_sub = p_r_hi_out = contr_hi_out = None
        c_lo = c_hi = c_rad_hi = None
        u_star_V_lo = u_star_ax_lo = u_star_az_lo = None
        nl_rat_out = ax_rat_out = az_rat_out = None
        U_bulk_enc = Re_m_enc = c_over_Ub_enc = f_D_enc = None

    has_gt40 = any(sz > 40 for sz in cap_group_sizes)
    all_ok = bool(
        vg_ok and res_viols == 0 and len(res_m) == 32 and len(res_unique_orbits) == 32
        and jac_viols == 0 and jac_small_reach_viols == 0
        and len(jac_picks) == 120 and jac_small_reach_total == 40 and all(v == 24 for v in jac_per_block_counts.values())
        and ecc_lcc_jac_checked == 240 and ecc_lcc_jac_viols == 0
        and ac_rownorm_checked == 48 and ac_rownorm_viols == 0
        and ft_viols == 0 and len(ft_picks) == 32 and ft_zero_reach_checked == 4
        and (cap_viols == 0 if require_cap_zero_pad else True)
        and ecc_jrad_checked == 384 and samp_ecc_rand_checked == 128 and len(seen_ecc_coords) == 384
        and ecc_jrad_viols == 0 and samp_ecc_rand_viols == 0
        and len(cap_picks) >= 6 and has_gt40
        and n_regA_ft == 16 and n_regB_ft == 16 and core_m3k1_cnt >= 32
        and pin_res_hi_f == 0.0 and archived_rp_ok
        and ((thm_ok and g3_ok) if require_closure else True)
    )
    if thm_ok:
        arch_msg = (f" | p(v1.2.0 r+)<={p_archived_rp_hi_out:+.3e} (exp<={p_archived_rp_exported_hi_out:+.3e})"
                    if p_archived_rp_hi_out is not None else "")
        d3_disp_floor = math.floor(q3_d3_lo_out * 1e15) / 1e15 if q3_d3_lo_out > 0 else q3_d3_lo_out
        print(f"  [4. 266-bit Arb Exact Augmented Theorem] Q3_PD={q3_ok} (d3>={d3_disp_floor:.3e}) | disc={disc_lo_out:+.6f} | "
              f"r*={r_star_f:.4e} | r+={r_hi_sub:.4e}{arch_msg} | p(r*)={p_r_hi_out:+.3e} | "
              f"Z1+Z2r*={contr_hi_out:.5f} | Re_m={Re_m_enc[0]:.2f} | c*/U_b={c_over_Ub_enc[0]:.4f} | G3={g3_ok} -> ALL_OK={all_ok} ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        print(f"  [4. 266-bit Arb Theorem FAILED/INCOMPLETE (Q3_PD={q3_ok}, disc={disc_lo_out}, thm_ok={thm_ok})] "
              f"vg={vg_ok} res_v={res_viols} jac_v={jac_viols} ecc_lcc_v={ecc_lcc_jac_viols} rn_v={ac_rownorm_viols} ft_v={ft_viols} cap_v={cap_viols} ecc_v={ecc_jrad_viols} -> ALL_OK={all_ok} ({time.perf_counter()-t0:.1f}s)", flush=True)
    jac_triples_local = sorted(set((blk, rp0, rph, cp0, cph) for (blk, _ri, _ci, rp0, rph, cp0, cph, *_rest) in jac_picks))
    jac_lcc_rows_local = sorted(set((rp0, rph) for (blk, _ri, _ci, rp0, rph, _cp0, _cph, *_rest) in jac_picks if blk == "L_cc"))
    return {
        "Re_P": Re_P, "arch": cert_arch, "spotcheck_sha256": spot_sha256, "sampling_seed_u64": sampling_seed_u64,
        "qup_N_tr": qup_N_tr, "POINT_AUDIT_PASS": all_ok,
        "pin_res_hi": pin_res_hi_f, "archived_rp_ok": archived_rp_ok,
        "vg_ok": vg_ok, "vg_orbits_checked_ubar": n_orb_ubar, "vg_orbits_checked_u0": n_orb_u0,
        "max_bc_r1_arb": max_bc, "max_div_arb": max_div,
        "C4_sq_arb_hi": arb_to_f64_iv(c4_a)[1], "j01_arb_lo": arb_to_f64_iv(j01_a)[0],
        "diff_V_arb_hi": diff_V_hi_arb, "eps_dL_aug_arb_hi": eps_dL_aug_hi,
        "res_Vstar_cpu_hi": res_Vstar_cpu_hi,
        "res_Vstar_gpu_comparison_hi": res_Vstar_gpu_hi,
        "cpu_residual_total_orbits": cpu_res_d["total_orbits"],
        "cpu_residual_witness_orbits": cpu_res_d["witness_orbits"],
        "cpu_residual_poincare_orbits": cpu_res_d["poincare_orbits"],
        "cpu_residual_worst_orbit": cpu_res_d["worst_orbit"],
        "cpu_residual_wall_s": cpu_res_d["wall_s"],
        "residual_spot_orbits": len(res_m),
        "residual_spot_unique_orbits": len(res_unique_orbits),
        "residual_spot_witness_count": res_spot_wit_cnt,
        "residual_spot_poincare_count": res_spot_poinc_cnt,
        "residual_violations": res_viols,
        "core_spot_m3k1_count": core_m3k1_cnt,
        "L_cc_spot_rows_used": int(L_cc_mat.shape[0]),
        "jacobian_spot_entries": len(jac_picks), "jacobian_spot_per_block": jac_per_block_counts,
        "jacobian_spot_small_reach_entries": jac_small_reach_total,
        "jacobian_spot_m3k1_entries": jac_m3k1_cnt,
        "jacobian_violations": jac_viols, "jacobian_small_reach_violations": jac_small_reach_viols,
        "jacobian_max_err_over_rad": max_jac_ratio,
        "ecc_lcc_jac_checked": ecc_lcc_jac_checked, "ecc_lcc_jac_violations": ecc_lcc_jac_viols,
        "ecc_lcc_jac_max_err_over_rad": ecc_lcc_max_ratio,
        "ac_rownorm_checked": ac_rownorm_checked, "ac_rownorm_violations": ac_rownorm_viols,
        "ac_max_exported_rownorm_hi": max_ac_rownorm_hi,
        "fartail_upper_checked": len(ft_picks), "fartail_regionB_checked": n_regB_ft, "fartail_regionA_checked": n_regA_ft,
        "fartail_zero_reach_checked": ft_zero_reach_checked, "fartail_zero_reach_dmask_used": ft_zero_reach_masked_used,
        "fartail_upper_violations": ft_viols, "fartail_min_gpu_over_arb": min_ft_ratio,
        "cap_sq_lb_checked": len(cap_picks), "cap_sq_lb_violations": cap_viols,
        "cap_sq_lb_audited_for_closure": bool(require_cap_zero_pad),
        "cap_sq_lb_group_sizes": cap_group_sizes, "cap_sq_lb_has_gt40": has_gt40, "cap_sq_lb_max_gpu_over_arb": max_cap_ratio,
        "ecc_jrad_checked": ecc_jrad_checked, "ecc_rand_samp_checked": samp_ecc_rand_checked,
        "ecc_unique_coords_checked": len(seen_ecc_coords),
        "ecc_jrad_violations": ecc_jrad_viols,
        "closed_engine_scalars_not_independently_checked": closed_engine_scalars,
        "far_mask_charge_D_arb_hi": D_far_mask_hi,
        "c_far_ub_arb_hi": c_far_ub_hi, "d1_far_exact_arb_hi": d1_far_exact_hi, "d1_inf_exact_arb_hi": d1_inf_exact_hi,
        "d2_c_inf_exact_arb_hi": d2_c_inf_exact_hi, "d2_col_inf_exact_arb_hi": d2_col_inf_exact_hi,
        "Q3_PD_arb": q3_ok, "Q3_sylvester_d3_lo": q3_d3_lo_out,
        "thm_closed_arb": thm_ok, "G3_PASS_arb": g3_ok,
        "norm_Lcolc_hi": float(norm_Lcolc_val), "norm_X_hi": float(norm_X_val),
        "delta_col_arb_hi": delta_col_hi, "q22_eff_arb_lo": arb_to_f64_iv(q22)[0],
        "lam_min_Q3_lo": lam_eff_f,
        "norm_W_arb_hi": arb_to_f64_iv(norm_W)[1],
        "K0_arb_hi": k0_hi_out, "M2_arb_hi": arb_to_f64_iv(M2_a)[1],
        "res_Vstar_hi": res_Vstar_cpu_hi,
        "Y0_arb_hi": y0_hi_out, "Z1_aug_arb_hi": z1_hi_out,
        "Z2_arb_hi": z2_hi_out, "disc_aug_arb_lo": disc_lo_out,
        "r_minus_hi": r_lo_sub, "r_star": r_star_f, "r_plus_lo": r_hi_sub,
        "p_exported_r_plus_lo_arb_hi": p_exported_rp_hi_out,
        "archived_v120_r_plus_lo": archived_rp_val,
        "p_archived_v120_r_plus_arb_hi": p_archived_rp_hi_out,
        "p_archived_v120_r_plus_exported_hi": p_archived_rp_exported_hi_out,
        "p_rstar_arb_hi": p_r_hi_out, "contr_arb_hi": contr_hi_out,
        "c_bar": c_bar, "c_enclosure": ([c_lo, c_hi] if c_lo is not None else None), "c_radius_hi": c_rad_hi,
        "U_bulk_enclosure": U_bulk_enc, "Re_m_enclosure": Re_m_enc,
        "c_over_U_bulk_enclosure": c_over_Ub_enc, "f_D_enclosure": f_D_enc,
        "u_bar_V_lo": u_V_lo_arb, "u_star_V_lo": u_star_V_lo,
        "u_star_ax_lo": u_star_ax_lo, "u_star_az_lo": u_star_az_lo,
        "u_01_V_lo": u_01_V_lo_arb,
        "u_star_01_V_lo": (arb_to_f64_iv(arb(u_01_V_lo_arb) - arb(r_star_f))[0] if r_star_f is not None else None),
        "non_laminar_ratio_lo": nl_rat_out,
        "axial_3d_ratio_lo": ax_rat_out,
        "azimuthal_3d_ratio_lo": az_rat_out,
        "_jac_triples_local": jac_triples_local,
        "_jac_lcc_rows_local": jac_lcc_rows_local,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _run_point_worker(task):
    cert_json, spot_npz, sol_npz, u0_npz, catalog_npz, cert_log, qup_N_tr, require_closure, require_cap_zero_pad, expected_arch = task
    mode_rec = ArbModeReconstructor(catalog_npz)
    res = verify_point_arb(
        cert_json, spot_npz, sol_npz, u0_npz, mode_rec,
        cert_log=cert_log, qup_N_tr=qup_N_tr,
        require_closure=require_closure, require_cap_zero_pad=require_cap_zero_pad,
        expected_arch=expected_arch,
    )
    res["ivt_roots_verified_local"] = mode_rec.ivt_roots_verified
    res["ivt_root_p0_list_local"] = sorted(mode_rec.ivt_root_p0_set)
    return res


def main():
    refuse_python_optimize()
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    parser.add_argument("--sass_json", default=os.path.join(RES_DIR, "pipe_sm80_a100_sass_audit.json"))
    parser.add_argument("--battery_npz", default=os.path.join(RES_DIR, "pipe_sm80_a100_g1_battery.npz"))
    parser.add_argument("--h100_sass_json", default=os.path.join(RES_DIR, "pipe_sm90_h100_sass_audit.json"))
    parser.add_argument("--h100_battery_npz", default=os.path.join(RES_DIR, "pipe_sm90_h100_g1_battery.npz"))
    parser.add_argument("--catalog_npz", default=os.path.join(RES_DIR, "pipe_mode_catalog_R128.npz"))
    parser.add_argument("--re_list", default="2048,2112,2176,2240,2304")
    parser.add_argument("--h100_parity", action="store_true", help="Also verify H100 sm_90 G1 battery & Re_P=2048 full closure parity")
    parser.add_argument("--require_point_ro", action="store_true")
    parser.add_argument("--skip_g1", action="store_true", help="Skip G1 kernel battery (for fast single-point negative tests)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--res_dir", default=RES_DIR)
    parser.add_argument("--out_json", default=os.path.join(RES_DIR, "pipe_arb_cpu_verification.json"))
    args = parser.parse_args()

    re_vals = [int(s.strip()) for s in args.re_list.split(",") if s.strip()]
    if not re_vals and not args.h100_parity:
        raise ValueError("Refusing empty CLI run: --re_list is empty and --h100_parity is not set!")
    if args.h100_parity and 2048 not in re_vals:
        raise ValueError("--h100_parity requires Re_P=2048 to be included in --re_list!")

    g1_sm80 = {"G1_PASS": False, "skipped": True} if args.skip_g1 else verify_g1_arb(args.sass_json, args.battery_npz, require_point_ro=args.require_point_ro)
    g1_sm90 = None
    if (not args.skip_g1) and args.h100_parity:
        if not (os.path.isfile(args.h100_sass_json) and os.path.isfile(args.h100_battery_npz)):
            raise FileNotFoundError(f"--h100_parity requires both {args.h100_sass_json} and {args.h100_battery_npz}!")
        g1_sm90 = verify_g1_arb(args.h100_sass_json, args.h100_battery_npz, require_point_ro=args.require_point_ro)

    tasks = []
    for re_i in re_vals:
        tasks.append((
            os.path.join(args.res_dir, f"pipe_cert_Re{re_i}.json"),
            os.path.join(args.res_dir, f"pipe_spotcheck_Re{re_i}.npz"),
            os.path.join(args.data_dir, f"n3_Re{re_i}_exact_poly.npz"),
            os.path.join(args.data_dir, f"u0_Re{re_i}_deg132.npz"),
            args.catalog_npz,
            None,
            0, True, True, "sm_80",
        ))
    if args.h100_parity:
        c_h100_p = os.path.join(args.res_dir, "pipe_cert_Re2048_sm90_h100.json")
        # Require full closure (Q3_PD=True, 0 cap_sq violations, adaptive N_tr=0) on sm_90 H100
        tasks.append((
            c_h100_p,
            os.path.join(args.res_dir, "pipe_spotcheck_Re2048_sm90_h100.npz"),
            os.path.join(args.data_dir, "n3_Re2048_exact_poly.npz"),
            os.path.join(args.data_dir, "u0_Re2048_deg132.npz"),
            args.catalog_npz,
            None,
            0, True, True, "sm_90",
        ))

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
            all_res = list(ex.map(_run_point_worker, tasks))
    else:
        all_res = [_run_point_worker(t) for t in tasks]

    pt_res = all_res[:len(re_vals)]
    h100_res = all_res[len(re_vals)] if args.h100_parity else None
    tot_ivt = sum(int(r.pop("ivt_roots_verified_local", 0)) for r in all_res)
    distinct_p0 = set()
    distinct_jac_triples = set()
    distinct_jac_lcc_rows = set()
    for r in all_res:
        distinct_p0.update(r.pop("ivt_root_p0_list_local", []))
        distinct_jac_triples.update(tuple(x) for x in r.pop("_jac_triples_local", []))
        distinct_jac_lcc_rows.update(tuple(x) for x in r.pop("_jac_lcc_rows_local", []))
    distinct_ivt = len(distinct_p0)

    h100_parity_checks = None
    if args.h100_parity:
        c_h100_p = os.path.join(args.res_dir, "pipe_cert_Re2048_sm90_h100.json")
        c_a100_p = os.path.join(args.res_dir, "pipe_cert_Re2048.json")
        c_h100 = json.load(open(c_h100_p)); c_a100 = json.load(open(c_a100_p))
        def _ppm(va, vh):
            return abs(float(va) - float(vh)) / max(abs(float(va)), abs(float(vh)), 1e-30) * 1e6
        nca, nch = c_a100["norms_and_coercivity"], c_h100["norms_and_coercivity"]
        csa, csh = c_a100["constants"], c_h100["constants"]
        p2048_sm80 = [p for p in pt_res if int(p["Re_P"]) == 2048][0]
        pairs = {
            "C4_sq_hi": _ppm(csa["C4_sq_hi"], csh["C4_sq_hi"]),
            "S_max_hi": _ppm(csa["S_max_hi"], csh["S_max_hi"]),
            "alpha_col_lo": _ppm(csa["alpha_col_lo"], csh["alpha_col_lo"]),
            "alpha_inf_lo": _ppm(csa["alpha_inf_lo"], csh["alpha_inf_lo"]),
            "res_Vstar_hi": _ppm(c_a100["radii_polynomial"]["res_Vstar_hi"], c_h100["radii_polynomial"]["res_Vstar_hi"]),
            "E_cc_hi": _ppm(nca["E_cc_hi"], nch["E_cc_hi"]),
            "norm_Ac_hi": _ppm(nca["norm_Ac_hi"], nch["norm_Ac_hi"]),
            "norm_Lcolc_hi": _ppm(p2048_sm80["norm_Lcolc_hi"], h100_res["norm_Lcolc_hi"]),
            "norm_X_hi": _ppm(p2048_sm80["norm_X_hi"], h100_res["norm_X_hi"]),
            "d1_ext_hi": _ppm(nca["d1_ext_hi"], nch["d1_ext_hi"]),
            "d2_c_ext_hi": _ppm(nca["d2_c_ext_hi"], nch["d2_c_ext_hi"]),
            "d1_far_hi": _ppm(nca["d1_far_hi"], nch["d1_far_hi"]),
            "d2_far_hi": _ppm(nca["d2_far_hi"], nch["d2_far_hi"]),
            "K0_arb_hi": _ppm(p2048_sm80["K0_arb_hi"], h100_res["K0_arb_hi"]),
        }
        max_ppm = max(pairs.values())
        gpu_9_keys = ("S_max_hi", "alpha_col_lo", "alpha_inf_lo",
                      "E_cc_hi", "norm_Ac_hi", "norm_Lcolc_hi", "norm_X_hi", "d1_ext_hi", "d2_c_ext_hi")
        max_9gpu_ppm = max(pairs[k] for k in gpu_9_keys)
        spot_shas_distinct = (p2048_sm80["spotcheck_sha256"] != h100_res["spotcheck_sha256"])
        h100_parity_checks = {
            "sm90_qup_N_tr": 0,
            "sm90_full_closure": bool(h100_res["thm_closed_arb"] and h100_res["Q3_PD_arb"] and h100_res["cap_sq_lb_violations"] == 0),
            "spotcheck_shas_distinct": spot_shas_distinct,
            "shared_block_rel_diff_ppm": pairs,
            "max_shared_block_ppm": max_ppm,
            "PARITY_PASS": bool(
                spot_shas_distinct
                and h100_res["thm_closed_arb"] and h100_res["Q3_PD_arb"] and h100_res["cap_sq_lb_violations"] == 0
                and h100_res["ecc_jrad_checked"] == 384 and h100_res["ecc_jrad_violations"] == 0
                and max_9gpu_ppm <= 2.0
            ),
        }
        print(f"  [Dual-Arch sm_80 vs sm_90 Full Closure Parity] sm90_closed={h100_parity_checks['sm90_full_closure']} | "
              f"max_9gpu_block_ppm={max_9gpu_ppm:.3f} ppm | "
              f"K0_diff_ppm={pairs['K0_arb_hi']:.1f} ppm | PASS={h100_parity_checks['PARITY_PASS']}", flush=True)

    g1_required_ok = True if args.skip_g1 else bool(g1_sm80["G1_PASS"] and (g1_sm90 is not None and g1_sm90["G1_PASS"] if args.h100_parity else True))
    overall = bool(
        g1_required_ok
        and len(all_res) > 0
        and tot_ivt > 0
        and distinct_ivt > 0
        and all(p["POINT_AUDIT_PASS"] for p in pt_res)
        and (h100_res is not None and h100_res["POINT_AUDIT_PASS"] and h100_parity_checks["PARITY_PASS"] if args.h100_parity else True)
    )
    out = {
        "OVERALL_ARB_AUDIT_PASS": overall,
        "g1_audited": not args.skip_g1,
        "h100_parity_audited": bool(args.h100_parity),
        "points_verified": len(all_res),
        "zero_heuristic_tolerances_on_theorem_bounds": True,
        "vg_spot_check_threshold": 1e-50,
        "far_tail_zero_energy_mask_allowance_folded": True,
        "exact_augmented_eps_dL": True,
        "exact_collar_defect_delta_col": True,
        "ivt_bessel_roots_verified": tot_ivt,
        "ivt_bessel_distinct_roots_verified": distinct_ivt,
        "jacobian_distinct_triples_across_runs": len(distinct_jac_triples),
        "jacobian_distinct_core_Lcc_rows_across_runs": len(distinct_jac_lcc_rows),
        "G1": g1_sm80,
        "G1_sm90": g1_sm90,
        "branch_points_sm80": pt_res,
        "h100_sm90_parity_Re2048": h100_res,
        "dual_arch_parity_summary": h100_parity_checks,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n================ [STANDALONE >=266-BIT CPU ARB AUDIT: {'PASS' if overall else 'FAIL'}] -> {args.out_json} ================", flush=True)
    require_cond(overall, "Standalone >=266-bit CPU Arb audit FAILED!")


if __name__ == "__main__":
    main()
