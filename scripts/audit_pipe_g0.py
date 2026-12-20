#!/usr/bin/env python3
"""
Gate G0 Self-Audit & Mutant Battery for Open-CPU Pipe-3D Core (libpipe_rump_core.so).
Zero `assert` statements (100% active under python3 -O / -OO).

Verifies against >=266-bit & 1330-bit CPU FLINT/Arb:
  1. objdump disassembly audit: 0 unguarded FMA instructions in libpipe_rump_core.so
     and positive FMA detection in libpipe_rump_core_mut_fma.so
  2. Live IEEE-754 hardware guard check (FE_TONEAREST, FTZ=0, DAZ=0, live subnormal
     multiplication 1e-308 * 1e-10 != 0, live FE_UPWARD/FE_DOWNWARD) + negative control
     via libpipe_ftz_shim.so enabling FTZ=1/DAZ=1
  3. Jeannerod-Rump DGEMM (pipe_rump_dgemm_mr, pipe_rump_dgemm_exactA_scradB) &
     residuals (pipe_rump_residual_frob_ub): random rectangular, near-inverse I - A*B,
     deep-subnormal 1e-320 at 400-digit (1330-bit) Arb, plus MUTANT_HALF_GAMMA catch
  4. Rump-Cholesky, Gram, LAPACK wrappers, certify_sym_min_eig_lo,
     certify_spec_norm_ub (square & rectangular), certify_svd_split + negative controls
  5. Directed-rounding norm, elementwise, update, and capture helpers + fail-closed checks
  6. Pipe-3D Jacobian block assembly (pipe_rump_assemble_jac_block) vs 266-bit Arb
     across all symmetry families (0,0), (3,0), (0,1), (0,2), (3,1), (6,2), adj={0,1},
     add_diag={0,1}, pin row, wave-speed col, cap_sq_accum_lo
  7. Pipe-3D far-tail sector evaluation (pipe_rump_fartail_eval_sector) vs 266-bit Arb
     for Region B (kr==0 and kr>0 with -i scaling), Region A, and SVD projections S_KA/S_KW,
     plus -32 enclosure-contradiction & mutant catch rate (RO, ENV, FMA, HALF_GAMMA)
"""
import argparse
import ctypes
from decimal import Decimal, getcontext
from fractions import Fraction
import json
import math
import os
import platform
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pipe_poly_basis import arb_to_f64_iv, exact_m_orb, exact_s_ref, require_cond
from pipe_rump_py import (
    HAS_FLINT,
    PipeFtzShim,
    PipeRumpLib,
    audit_objdump_zero_fma,
    collect_build_and_blas_provenance,
    iv_to_mr_arrays,
)

if HAS_FLINT:
    from flint import acb, arb, arb_mat, ctx
    ctx.dps = 80  # >= 266 bits


def arb_mat_from_np(A):
    r, c = A.shape
    return arb_mat([[arb(float(A[i, j])) for j in range(c)] for i in range(r)])


def check_ieee754_and_ftz_suite(lib_clean, lib_ro, lib_env, lib_fma, lib_hg, lib_omp_ro, lib_abs_dgemm_ftz, lib_abs_dsyrk_ftz):
    clean_mut = lib_clean.is_mutant_build()
    mut_codes = {
        "clean": clean_mut,
        "ro": lib_ro.is_mutant_build(),
        "env": lib_env.is_mutant_build(),
        "fma": lib_fma.is_mutant_build(),
        "halfgamma": lib_hg.is_mutant_build(),
        "omp_round": lib_omp_ro.is_mutant_build(),
        "abs_dgemm_ftz": lib_abs_dgemm_ftz.is_mutant_build(),
        "abs_dsyrk_ftz": lib_abs_dsyrk_ftz.is_mutant_build(),
    }
    codes_ok = (mut_codes == {
        "clean": 0, "ro": 1, "env": 2, "fma": 3, "halfgamma": 4,
        "omp_round": 5, "abs_dgemm_ftz": 6, "abs_dsyrk_ftz": 7,
    })

    shim = PipeFtzShim(os.path.join(ROOT, "build", "libpipe_ftz_shim.so"))
    ftz_env_rejected = False
    ftz_dgemm_rejected = False
    ftz_frob_rejected = False
    prev_fp = shim.set_ftz_daz(1)
    try:
        ftz_env_rejected = (lib_clean.check_ieee754_env() != 0)
        A = np.eye(4, dtype=np.float64)
        try:
            lib_clean.dgemm_mr(A, A)
        except RuntimeError:
            ftz_dgemm_rejected = True
        try:
            lib_clean.frob_norm_ub(A)
        except RuntimeError:
            ftz_frob_rejected = True
    finally:
        shim.restore_fp_state(prev_fp)

    restored_ok = (lib_clean.check_ieee754_env() == 0)
    return {
        "mutant_codes": mut_codes,
        "mutant_codes_ok": bool(codes_ok),
        "ftz_env_rejected": bool(ftz_env_rejected),
        "ftz_dgemm_rejected": bool(ftz_dgemm_rejected),
        "ftz_frob_rejected": bool(ftz_frob_rejected),
        "restored_ok": bool(restored_ok),
    }


def check_dgemm_and_residual_suite(lib_clean, lib_ro, lib_env, lib_hg):
    rng = np.random.default_rng(20261217)
    clean_viols = 0
    sub_viols = 0
    total_ents = 0
    env_caught = 0
    ro_caught = 0
    ro_total = 0
    n_cases = 0

    for case_i in range(4):
        n_cases += 1
        transA = bool(case_i & 1)
        transB = bool((case_i >> 1) & 1)
        m, n, k = 18, 14, 22
        A_raw = rng.standard_normal((k, m) if transA else (m, k))
        B_raw = rng.standard_normal((n, k) if transB else (k, n))
        is_iv = (case_i >= 2)
        Ar_raw = (np.abs(rng.standard_normal(A_raw.shape)) * 1e-6) if is_iv else None
        Br_raw = (np.abs(rng.standard_normal(B_raw.shape)) * 1e-6) if is_iv else None

        cm, cr = lib_clean.dgemm_mr(A_raw, B_raw, Ar_raw, Br_raw, transA=transA, transB=transB)
        em, er = lib_env.dgemm_mr(A_raw, B_raw, Ar_raw, Br_raw, transA=transA, transB=transB)

        A_op = A_raw.T if transA else A_raw
        B_op = B_raw.T if transB else B_raw
        Aa = arb_mat_from_np(A_op)
        Ba = arb_mat_from_np(B_op)
        Ca = Aa * Ba
        if is_iv:
            Ar_op = Ar_raw.T if transA else Ar_raw
            Br_op = Br_raw.T if transB else Br_raw
            Aabs_a = arb_mat([[abs(arb(float(A_op[i, l]))) for l in range(k)] for i in range(m)])
            Babs_a = arb_mat([[abs(arb(float(B_op[l, j]))) for j in range(n)] for l in range(k)])
            Ar_a = arb_mat_from_np(Ar_op)
            Br_a = arb_mat_from_np(Br_op)
            Crad_a = Aabs_a * Br_a + Ar_a * (Babs_a + Br_a)
        v_cl = v_env = 0
        for i in range(m):
            for j in range(n):
                val = Ca[i, j]
                lo = arb(float(cm[i, j])) - arb(float(cr[i, j]))
                hi = arb(float(cm[i, j])) + arb(float(cr[i, j]))
                if not (cr[i, j] >= 0.0 and bool(lo <= val) and bool(hi >= val)):
                    v_cl += 1
                if is_iv:
                    vc_lo = Ca[i, j] - Crad_a[i, j]
                    vc_hi = Ca[i, j] + Crad_a[i, j]
                    if not (bool(lo <= vc_lo) and bool(hi >= vc_hi)):
                        v_cl += 1
                elo = arb(float(em[i, j])) - arb(float(er[i, j]))
                ehi = arb(float(em[i, j])) + arb(float(er[i, j]))
                if not (er[i, j] >= 0.0 and bool(elo <= val) and bool(ehi >= val)):
                    v_env += 1

        # Also test dgemm_exactA_scradB (scalar radius & elementwise B_rad)
        sc_m, sc_r = lib_clean.dgemm_exactA_scradB(
            A_raw, B_raw, B_rad=None, scale_B_rad=1e-7, transA=transA, transB=transB
        )
        Bp_a = arb_mat_from_np(B_op + 1e-7 * np.where(B_op >= 0, 1.0, -1.0))
        Cp_a = Aa * Bp_a
        for i in range(m):
            for j in range(n):
                v1, v2 = Ca[i, j], Cp_a[i, j]
                lo = arb(float(sc_m[i, j])) - arb(float(sc_r[i, j]))
                hi = arb(float(sc_m[i, j])) + arb(float(sc_r[i, j]))
                if not (sc_r[i, j] >= 0.0 and bool(lo <= v1) and bool(hi >= v1) and bool(lo <= v2) and bool(hi >= v2)):
                    v_cl += 1

        total_ents += m * n
        clean_viols += v_cl
        if v_env > 0:
            env_caught += 1

    # Ill-conditioned residual I - A*B and scale_I*I + C - A*B
    for res_i in range(2):
        n_cases += 1
        d = 20
        M = rng.standard_normal((d, d)) + 3.0 * np.eye(d)
        A = np.linalg.inv(M)
        if res_i == 0:
            f_cl = lib_clean.residual_frob_ub(A, M, have_I=True, scale_I=1.0)
            f_env = lib_env.residual_frob_ub(A, M, have_I=True, scale_I=1.0)
            Ra = arb_mat([[arb(1) if i == j else arb(0) for j in range(d)] for i in range(d)]) - arb_mat_from_np(A) * arb_mat_from_np(M)
            frob_sq_a = arb(0)
            for i in range(d):
                for j in range(d):
                    frob_sq_a = frob_sq_a + Ra[i, j] * Ra[i, j]
            norm_a = frob_sq_a.sqrt()
        else:
            C_m = rng.standard_normal((d, d)) * 1e-3
            C_r = np.full((d, d), 1e-9, dtype=np.float64)
            f_cl = lib_clean.residual_frob_ub(A, M, C_mid=C_m, C_rad=C_r, have_I=True, scale_I=1.5)
            f_env = lib_env.residual_frob_ub(A, M, C_mid=C_m, C_rad=C_r, have_I=True, scale_I=1.5)
            Da_mid = arb_mat([[arb(1.5 if i == j else 0.0) + arb(float(C_m[i, j])) for j in range(d)] for i in range(d)])
            Ra_mid = Da_mid - arb_mat_from_np(A) * arb_mat_from_np(M)
            frob_sq_a = arb(0)
            for i in range(d):
                for j in range(d):
                    wc_e = abs(Ra_mid[i, j]) + arb(float(C_r[i, j]))
                    frob_sq_a = frob_sq_a + wc_e * wc_e
            norm_a = frob_sq_a.sqrt()
        v_cl = 0 if bool(arb(f_cl) >= norm_a.upper()) else 1
        v_env = 0 if bool(arb(f_env) >= norm_a.lower()) else 1
        total_ents += d * d
        clean_viols += v_cl
        if v_env > 0:
            env_caught += 1

    # Deep subnormal 1e-320 tests verified at 400-digit (1330-bit) Arb
    for sub_i in range(4):
        n_cases += 1
        d = 12
        subI = (sub_i >= 2)
        A = rng.standard_normal((d, d)) * 1e-160
        B = rng.standard_normal((d, d)) * 1e-160
        ctx.dps = 400 if subI else 100
        Aa = arb_mat_from_np(A)
        Ba = arb_mat_from_np(B)
        v_cl = v_env = 0
        if subI:
            # Verify I - A*B (scale_I = 1.0) AND subnormal scale_I = 1e-308 (sensitive to DBL_MIN envelope)
            f_cl1 = lib_clean.residual_frob_ub(A, B, have_I=True, scale_I=1.0)
            Ra1 = arb_mat([[arb(1) if i == j else arb(0) for j in range(d)] for i in range(d)]) - Aa * Ba
            frob_sq1 = arb(0)
            for i in range(d):
                for j in range(d):
                    frob_sq1 = frob_sq1 + Ra1[i, j] * Ra1[i, j]
            if not bool(arb(f_cl1) >= frob_sq1.sqrt().upper()):
                v_cl += 1

            sc_sub = 1e-308
            f_cl = lib_clean.residual_frob_ub(A, B, have_I=True, scale_I=sc_sub)
            f_env = lib_env.residual_frob_ub(A, B, have_I=True, scale_I=sc_sub)
            Ra = arb_mat([[arb(sc_sub) if i == j else arb(0) for j in range(d)] for i in range(d)]) - Aa * Ba
            frob_sq_a = arb(0)
            for i in range(d):
                for j in range(d):
                    frob_sq_a = frob_sq_a + Ra[i, j] * Ra[i, j]
            norm_a = frob_sq_a.sqrt()
            if not bool(arb(f_cl) >= norm_a.upper()):
                v_cl += 1
            if not bool(arb(f_env) >= norm_a.lower()):
                v_env += 1
        else:
            cm, cr = lib_clean.dgemm_mr(A, B)
            em, er = lib_env.dgemm_mr(A, B)
            Ca = Aa * Ba
            for i in range(d):
                for j in range(d):
                    val = Ca[i, j]
                    lo = arb(float(cm[i, j])) - arb(float(cr[i, j]))
                    hi = arb(float(cm[i, j])) + arb(float(cr[i, j]))
                    if not (cr[i, j] >= 0.0 and bool(lo <= val) and bool(hi >= val)):
                        v_cl += 1
                    elo = arb(float(em[i, j])) - arb(float(er[i, j]))
                    ehi = arb(float(em[i, j])) + arb(float(er[i, j]))
                    if not (er[i, j] >= 0.0 and bool(elo <= val) and bool(ehi >= val)):
                        v_env += 1
        ctx.dps = 80
        total_ents += d * d
        clean_viols += v_cl
        sub_viols += v_cl
        if v_env > 0:
            env_caught += 1

    # Adversarial MUTANT_HALF_GAMMA checks on DGEMM
    hg_caught = 0
    hg_total = 0
    for k_adv in (64, 128):
        hg_total += 1
        m_adv, n_adv = 16, 16
        A_adv = np.ones((m_adv, k_adv), dtype=np.float64)
        B_adv = np.full((k_adv, n_adv), (2.0 ** -53) * (1.0 - 2.0 ** -10), dtype=np.float64)
        B_adv[0, :] = 1.0
        cm, cr = lib_clean.dgemm_mr(A_adv, B_adv)
        hm, hr = lib_hg.dgemm_mr(A_adv, B_adv)
        exact_a = arb(1) + arb(k_adv - 1) * arb(float(B_adv[1, 0]))
        if not (cr[0, 0] >= 0.0 and bool(arb(float(cm[0, 0])) - arb(float(cr[0, 0])) <= exact_a)
                and bool(arb(float(cm[0, 0])) + arb(float(cr[0, 0])) >= exact_a)):
            clean_viols += 1
        if not (hr[0, 0] >= 0.0 and bool(arb(float(hm[0, 0])) - arb(float(hr[0, 0])) <= exact_a)
                and bool(arb(float(hm[0, 0])) + arb(float(hr[0, 0])) >= exact_a)):
            hg_caught += 1

    # Adversarial MUTANT_ROUNDING_ONLY checks on DGEMM and residual_frob_ub
    # 1) dgemm_mr: A=[1 +/- 2^-54], B=[0 +/- 1] -> true interval [-1 - 2^-54, 1 + 2^-54];
    #    in FE_DOWNWARD (RO), inv_1mgk_hi=1 and ru_add(1.0, 2^-54)=1.0 < 1.0 + 2^-54.
    ro_total += 1
    A_ro1 = np.array([[1.0]], dtype=np.float64)
    Ar_ro1 = np.array([[2.0 ** -54]], dtype=np.float64)
    B_ro1 = np.array([[0.0]], dtype=np.float64)
    Br_ro1 = np.array([[1.0]], dtype=np.float64)
    cm1, cr1 = lib_clean.dgemm_mr(A_ro1, B_ro1, Ar_ro1, Br_ro1)
    rm1, rr1 = lib_ro.dgemm_mr(A_ro1, B_ro1, Ar_ro1, Br_ro1)
    ex_ro1 = arb(1) + arb(2) ** (-54)
    if not (cr1[0, 0] >= 0.0 and bool(arb(float(cm1[0, 0])) + arb(float(cr1[0, 0])) >= ex_ro1)):
        clean_viols += 1
    if not (rr1[0, 0] >= 0.0 and bool(arb(float(rm1[0, 0])) + arb(float(rr1[0, 0])) >= ex_ro1)):
        ro_caught += 1

    # 2) residual_frob_ub: A=[0], B=[0], C=[1 +/- 2^-54] -> norm max 1 + 2^-54; RO drops to 1.0.
    ro_total += 1
    Z_ro = np.zeros((1, 1), dtype=np.float64)
    Cm_ro2 = np.array([[1.0]], dtype=np.float64)
    Cr_ro2 = np.array([[2.0 ** -54]], dtype=np.float64)
    f_cl_ro2 = lib_clean.residual_frob_ub(Z_ro, Z_ro, C_mid=Cm_ro2, C_rad=Cr_ro2, have_I=False)
    f_ro_ro2 = lib_ro.residual_frob_ub(Z_ro, Z_ro, C_mid=Cm_ro2, C_rad=Cr_ro2, have_I=False)
    if not bool(arb(float(f_cl_ro2)) >= ex_ro1):
        clean_viols += 1
    if not bool(arb(float(f_ro_ro2)) >= ex_ro1):
        ro_caught += 1

    return {
        "cases": n_cases,
        "entries": total_ents,
        "clean_viols": clean_viols,
        "subnormal_1e320_viols": sub_viols,
        "env_mutants_caught": env_caught,
        "env_mutants_total": n_cases,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": ro_total,
        "halfgamma_mutants_caught": hg_caught,
        "halfgamma_mutants_total": hg_total,
    }


def check_cholesky_spec_gram_svd_suite(lib_clean, lib_ro, lib_env):
    rng = np.random.default_rng(20261218)
    clean_viols = 0
    neg_ctrl_caught = 0
    n_neg = 4

    for i in range(4):
        n = 28
        X = rng.standard_normal((n, n))
        M = 0.5 * (X @ X.T) / n + (0.2 + 0.1 * i) * np.eye(n)
        lam_lo, eps_chol, shift = lib_clean.certify_sym_min_eig_lo(M)
        if not (math.isfinite(lam_lo) and math.isfinite(eps_chol) and math.isfinite(shift)):
            clean_viols += 1
        v = np.linalg.eigh(M)[1][:, 0]
        va = arb_mat([[arb(float(v[k]))] for k in range(n)])
        Ma = arb_mat_from_np(M)
        rq = (va.transpose() * (Ma * va))[0, 0] / (va.transpose() * va)[0, 0]
        if not bool(arb(lam_lo) <= rq):
            clean_viols += 1

        # Square & rectangular spectral norms (certify_spec_norm_ub returns (ub, info))
        for shape in ((n, n), (40, 20), (20, 40)):
            Xr = rng.standard_normal(shape)
            s_hi, s_info = lib_clean.certify_spec_norm_ub(Xr)
            if not (math.isfinite(s_hi) and s_hi >= 0.0 and isinstance(s_info, dict) and s_info["use_AtA"] == (shape[0] >= shape[1])):
                clean_viols += 1
            vt_row = np.linalg.svd(Xr, full_matrices=False)[2][0, :]
            ua = arb_mat([[arb(float(vt_row[k]))] for k in range(shape[1])])
            Xa = arb_mat_from_np(Xr)
            Xu = Xa * ua
            sn_lb = ((Xu.transpose() * Xu)[0, 0] / (ua.transpose() * ua)[0, 0]).sqrt()
            if not bool(arb(s_hi) >= sn_lb):
                clean_viols += 1

        # sym_gram_exact and sym_gram_mr vs 266-bit Arb
        Xr = rng.standard_normal((16, 12))
        Xrr = np.abs(rng.standard_normal((16, 12))) * 1e-6
        for use_AtA in (False, True):
            Gm, Gr = lib_clean.sym_gram_mr(Xr, Xrr, use_AtA=use_AtA)
            Xa = arb_mat_from_np(Xr)
            Ga = (Xa.transpose() * Xa) if use_AtA else (Xa * Xa.transpose())
            X_pert = arb_mat_from_np(Xr + np.where(Xr >= 0, Xrr, -Xrr))
            Gp = (X_pert.transpose() * X_pert) if use_AtA else (X_pert * X_pert.transpose())
            dim_g = Ga.nrows()
            for r_i in range(dim_g):
                for c_i in range(dim_g):
                    lo = arb(float(Gm[r_i, c_i])) - arb(float(Gr[r_i, c_i]))
                    hi = arb(float(Gm[r_i, c_i])) + arb(float(Gr[r_i, c_i]))
                    if not (Gr[r_i, c_i] >= 0.0 and bool(lo <= Ga[r_i, c_i]) and bool(hi >= Ga[r_i, c_i])
                            and bool(lo <= Gp[r_i, c_i]) and bool(hi >= Gp[r_i, c_i])):
                        clean_viols += 1

    # certify_svd_split + LAPACK wrappers
    M_svd = rng.standard_normal((36, 24))
    svd_d = lib_clean.certify_svd_split(M_svd, K_svd=8, n_oversamp=8, n_iter=2)
    U_K, S_K = svd_d["U_K"], svd_d["S_K"]
    s_M, _ = lib_clean.certify_spec_norm_ub(M_svd)
    if not (svd_d["u_hi"] >= 1.0 - 1e-10 and svd_d["rem_hi"] >= 0.0 and svd_d["rem_hi"] <= s_M):
        clean_viols += 1
    A_inv_src = rng.standard_normal((12, 12)) + 4.0 * np.eye(12)
    A_inv = lib_clean.lapack_inv(A_inv_src)
    res_inv = lib_clean.residual_frob_ub(A_inv, A_inv_src, have_I=True, scale_I=1.0)
    if not (res_inv < 1e-13):
        clean_viols += 1

    # Negative controls: indefinite & non-symmetric rejection
    for _ in range(n_neg):
        n = 16
        X = rng.standard_normal((n, n))
        M = 0.5 * (X + X.T)
        M -= (float(np.linalg.eigvalsh(M)[0]) + 0.05) * np.eye(n)
        L_bogus = np.eye(n)
        rc, eps_chol = lib_clean.verify_cholesky_residual(M, 0.01, L_bogus)
        if rc != 0 or (0.01 - eps_chol) <= 0.0:
            neg_ctrl_caught += 1

    M_nonsym = np.array([[1.0, 100.0], [0.0, 1.0]], dtype=np.float64)
    rc_ns, _ = lib_clean.verify_cholesky_residual(M_nonsym, 0.0, np.eye(2, dtype=np.float64))
    nonsym_rejected = bool(rc_ns != 0)

    # Check RO & ENV mutants fail verify_cholesky_residual / sym_gram_mr
    vec_m = rng.standard_normal((12, 16))
    Gm_e, Gr_e = lib_env.sym_gram_mr(vec_m, np.full_like(vec_m, 1e-6), use_AtA=False)
    env_gram_caught = bool(np.any(Gr_e < 0.0))
    G_ro, _ = lib_ro.sym_gram_exact(np.array([[1.0] + [2.0 ** -30] * 32], dtype=np.float64), use_AtA=False)
    ro_frob_caught = False
    vec = np.array([1.0] + [2.0 ** -30] * 64, dtype=np.float64)
    fn_ro = lib_ro.frob_norm_ub(vec)
    fn_true = (arb(1) + arb(64) * (arb(2) ** (-60))).sqrt()
    if not bool(arb(fn_ro) >= fn_true):
        ro_frob_caught = True
    if not bool(arb(lib_clean.frob_norm_ub(vec)) >= fn_true):
        clean_viols += 1

    return {
        "clean_viols": clean_viols,
        "neg_ctrl_caught": neg_ctrl_caught,
        "neg_ctrl_total": n_neg,
        "nonsym_rejected": nonsym_rejected,
        "env_gram_caught": env_gram_caught,
        "ro_frob_caught": ro_frob_caught,
    }


def check_helpers_and_capture_suite(lib_clean, lib_ro, lib_env):
    rng = np.random.default_rng(20261219)
    clean_viols = 0
    ro_caught = 0
    ro_total = 0
    env_caught = 0
    env_total = 0

    n = 16
    Am = rng.standard_normal(n); Ar = np.abs(rng.standard_normal(n)) * 1e-7
    Bm = rng.standard_normal(n); Br = np.abs(rng.standard_normal(n)) * 1e-7
    s_lo, s_hi = -1.37500001, -1.37499999
    add_m, add_r = lib_clean.mr_mat_add_c(Am, Ar, Bm, Br)
    sub_m, sub_r = lib_clean.mr_mat_sub_c(Am, Ar, Bm, Br)
    sc_m, sc_r = lib_clean.mr_mat_scale_iv_c(Am, Ar, s_lo, s_hi)
    for i in range(n):
        for sA in (-1.0, 1.0):
            a_ex = arb(float(Am[i])) + arb(sA) * arb(float(Ar[i]))
            for sB in (-1.0, 1.0):
                b_ex = arb(float(Bm[i])) + arb(sB) * arb(float(Br[i]))
                sa = a_ex + b_ex
                da = a_ex - b_ex
                if not (add_r[i] >= 0.0 and bool(arb(float(add_m[i])) - arb(float(add_r[i])) <= sa)
                        and bool(arb(float(add_m[i])) + arb(float(add_r[i])) >= sa)):
                    clean_viols += 1
                if not (sub_r[i] >= 0.0 and bool(arb(float(sub_m[i])) - arb(float(sub_r[i])) <= da)
                        and bool(arb(float(sub_m[i])) + arb(float(sub_r[i])) >= da)):
                    clean_viols += 1
            for sv in (s_lo, s_hi):
                sca = a_ex * arb(sv)
                if not (sc_r[i] >= 0.0 and bool(arb(float(sc_m[i])) - arb(float(sc_r[i])) <= sca)
                        and bool(arb(float(sc_m[i])) + arb(float(sc_r[i])) >= sca)):
                    clean_viols += 1

    # RO & ENV on mr_mat_sub_c
    ro_total += 1
    env_total += 1
    p1 = np.array([1.0]); p2 = np.array([2.0 ** -54]); z1 = np.zeros(1)
    sm_ro, sr_ro = lib_ro.mr_mat_sub_c(p1, z1, p2, z1)
    sm_ev, sr_ev = lib_env.mr_mat_sub_c(p1, z1, p2, z1)
    ex_sub = arb(1) - arb(2) ** (-54)
    if not (sr_ro[0] >= 0.0 and bool(arb(float(sm_ro[0])) - arb(float(sr_ro[0])) <= ex_sub)
            and bool(arb(float(sm_ro[0])) + arb(float(sr_ro[0])) >= ex_sub)):
        ro_caught += 1
    if sr_ev[0] < 0.0:
        env_caught += 1

    # sqrt_ub_array, frob_norm_mr_ub, frob_norm_scrad_ub, row_l1_ub
    ro_total += 1
    xv = np.array([0.0, 2.0, 3.0, 1.0 + 2.0 ** -52, 1e-300], dtype=np.float64)
    sq_cl = lib_clean.sqrt_ub_array(xv)
    sq_ro = lib_ro.sqrt_ub_array(xv)
    ro_missed = False
    for i, xf in enumerate(xv):
        sq_ex = arb(float(xf)).sqrt()
        if not bool(arb(float(sq_cl[i])) >= sq_ex):
            clean_viols += 1
        if not bool(arb(float(sq_ro[i])) >= sq_ex):
            ro_missed = True
    if ro_missed:
        ro_caught += 1

    M_sc = rng.standard_normal((8, 6))
    col_r = np.abs(rng.standard_normal(6)) * 1e-6
    fn_sc = lib_clean.frob_norm_scrad_ub(M_sc, col_r)
    fn_mr = lib_clean.frob_norm_mr_ub(M_sc, np.broadcast_to(col_r[None, :], M_sc.shape))
    rl1_cl = lib_clean.row_l1_ub(M_sc)
    ex_sc_sq = arb(0)
    max_rl1_a = arb(0)
    for i in range(8):
        rs = arb(0)
        for j in range(6):
            mag = abs(arb(float(M_sc[i, j]))) + arb(float(col_r[j]))
            ex_sc_sq = ex_sc_sq + mag * mag
            rs = rs + abs(arb(float(M_sc[i, j])))
        if bool(rs > max_rl1_a):
            max_rl1_a = rs
    if not (bool(arb(fn_sc) >= ex_sc_sq.sqrt()) and bool(arb(fn_mr) >= ex_sc_sq.sqrt()) and bool(arb(rl1_cl) >= max_rl1_a)):
        clean_viols += 1

    # Matrix update helpers
    d = 10
    M0 = rng.standard_normal((d, d))
    M1 = M0.copy()
    d_err = lib_clean.add_diag_inplace_err(M1, d, 0.14)
    for i in range(d):
        ex_ii = arb(float(M0[i, i])) + arb(0.14)
        if not bool(abs(arb(float(M1[i, i])) - ex_ii) <= arb(d_err)):
            clean_viols += 1

    Lcc = rng.standard_normal((8, 6)); Xm = rng.standard_normal((6, 8))
    Doff, doff_err = lib_clean.form_D_off_with_err(0.14, Lcc, Xm)
    err_sq = arb(0)
    for i in range(8):
        for j in range(6):
            ex = -(arb(float(Lcc[i, j])) + arb(0.14) * arb(float(Xm[j, i])))
            diff = arb(float(Doff[i, j])) - ex
            err_sq = err_sq + diff * diff
    if not bool(arb(doff_err) >= err_sq.sqrt()):
        clean_viols += 1

    Ms0 = rng.standard_normal((d, d)); Ms1 = Ms0.copy()
    sym_err = lib_clean.symmetrize_inplace_err(Ms1)
    err_sq = arb(0)
    for i in range(d):
        for j in range(d):
            ex = (arb(float(Ms0[i, j])) + arb(float(Ms0[j, i]))) / arb(2)
            diff = arb(float(Ms1[i, j])) - ex
            err_sq = err_sq + diff * diff
    if not bool(arb(sym_err) >= err_sq.sqrt()):
        clean_viols += 1

    Mg0 = rng.standard_normal((d, d)); Mg0 = 0.5 * (Mg0 + Mg0.T)
    Gg = rng.standard_normal((d, d)); Gg = 0.5 * (Gg + Gg.T)
    Mg1 = Mg0.copy()
    sub_err = lib_clean.sub_scaled_add_diag_inplace_err(Mg1, 0.14, Gg, 0.035)
    err_sq = arb(0)
    for i in range(d):
        for j in range(d):
            ex = arb(float(Mg0[i, j])) - arb(0.14) * arb(float(Gg[i, j])) + (arb(0.035) if i == j else arb(0))
            diff = arb(float(Mg1[i, j])) - ex
            err_sq = err_sq + diff * diff
    if not bool(arb(sub_err) >= err_sq.sqrt()):
        clean_viols += 1

    # cap_sq_accum_lo (both trans=False and trans=True) + RO mutant
    ro_total += 1
    mat_m = np.array([[1.0 + 2.0 ** -52, 0.3], [0.7, 0.2]], dtype=np.float64)
    mat_r = np.full_like(mat_m, 1e-12)
    gids = np.array([0, 0], dtype=np.int32)
    cap_cl = np.zeros((1, 2), dtype=np.float64)
    cap_tr = np.zeros((1, 2), dtype=np.float64)
    cap_ro = np.zeros((1, 2), dtype=np.float64)
    lib_clean.cap_sq_accum_lo(mat_m, mat_r, gids, 1, cap_cl, trans=False)
    lib_clean.cap_sq_accum_lo(mat_m.T, mat_r.T, gids, 1, cap_tr, trans=True)
    lib_ro.cap_sq_accum_lo(mat_m, mat_r, gids, 1, cap_ro, trans=False)
    for col in range(2):
        ex = arb(0)
        for row in range(2):
            mg = max(arb(0), abs(arb(float(mat_m[row, col]))) - arb(float(mat_r[row, col])))
            ex = ex + mg * mg
        if not (bool(arb(float(cap_cl[0, col])) <= ex) and bool(arb(float(cap_tr[0, col])) <= ex)):
            clean_viols += 1
    ex0 = (abs(arb(float(mat_m[0, 0]))) - arb(1e-12)) ** 2 + (abs(arb(float(mat_m[1, 0]))) - arb(1e-12)) ** 2
    if not bool(arb(float(cap_ro[0, 0])) <= ex0):
        ro_caught += 1

    # cap_rows_accum_lo + fail-closed NaN/neg checks
    Cm = np.array([[1.0 + 2.0 ** -52, 0.3], [0.5, 0.4]], dtype=np.float64)
    Cr = np.full_like(Cm, 1e-12)
    cr_cl = np.zeros(2, dtype=np.float64)
    lib_clean.cap_rows_accum_lo(Cm, Cr, cr_cl)
    for row in range(2):
        ex = arb(0)
        for col in range(2):
            mg = max(arb(0), abs(arb(float(Cm[row, col]))) - arb(float(Cr[row, col])))
            ex = ex + mg * mg
        if not bool(arb(float(cr_cl[row])) <= ex):
            clean_viols += 1

    neg_sqrt_rejected = False
    try:
        lib_clean.sqrt_ub_array(np.array([-1.0], dtype=np.float64))
    except RuntimeError:
        neg_sqrt_rejected = True

    nan_dgemm_rejected = False
    try:
        lib_clean.dgemm_mr(np.array([[float("nan")]], dtype=np.float64), np.array([[1.0]], dtype=np.float64))
    except RuntimeError:
        nan_dgemm_rejected = True

    return {
        "clean_viols": clean_viols,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": ro_total,
        "env_mutants_caught": env_caught,
        "env_mutants_total": env_total,
        "neg_sqrt_rejected": neg_sqrt_rejected,
        "nan_dgemm_rejected": nan_dgemm_rejected,
    }


def _build_synthetic_pipe_fixture(N_pts=16, seed=20261220):
    """Build synthetic canonical modes across all Pipe-3D symmetry classes and signed base field."""
    rng = np.random.default_rng(seed)
    # Canonical harmonics covering (0,0), (3,0), (0,1), (0,2), (3,1), (6,2)
    can_specs = [(0, 0), (3, 0), (0, 1), (0, 2), (3, 1), (6, 2)]
    n_can = len(can_specs)
    can_m = np.array([m for (m, _) in can_specs], dtype=np.int32)
    can_k = np.array([k for (_, k) in can_specs], dtype=np.int32)
    can_morb = np.array([exact_m_orb(m, k) for (m, k) in can_specs], dtype=np.float64)
    can_s_ref = np.array([exact_s_ref(k) for (_, k) in can_specs], dtype=np.float64)

    # Row/col modes: expand ph in {0, 1} when k > 0
    mode_p0, mode_ph = [], []
    for p0, (m, k) in enumerate(can_specs):
        mode_p0.append(p0); mode_ph.append(0)
        if k > 0:
            mode_p0.append(p0); mode_ph.append(1)
    mode_p0 = np.array(mode_p0, dtype=np.int32)
    mode_ph = np.array(mode_ph, dtype=np.int32)

    # Canonical mode grid: n_can x 24 * N_pts ([up, um, uz, dup, dum, duz], 4*N_pts each)
    can_grid = np.zeros((n_can, 24 * N_pts), dtype=np.float64)
    for p0, (m, k) in enumerate(can_specs):
        for comp in range(6):
            rm = rng.standard_normal(N_pts) * 0.25
            rr = np.abs(rng.standard_normal(N_pts)) * 1e-12
            im = (np.zeros(N_pts) if k == 0 else rng.standard_normal(N_pts) * 0.25)
            ir = (np.zeros(N_pts) if k == 0 else np.abs(rng.standard_normal(N_pts)) * 1e-12)
            base = 4 * comp * N_pts
            can_grid[p0, base + 0 * N_pts : base + 1 * N_pts] = rm
            can_grid[p0, base + 1 * N_pts : base + 2 * N_pts] = rr
            can_grid[p0, base + 2 * N_pts : base + 3 * N_pts] = im
            can_grid[p0, base + 3 * N_pts : base + 4 * N_pts] = ir

    M_bf, K_bf = 9, 3
    n_lm = 2 * (M_bf // 3) + 1
    n_lk = 2 * K_bf + 1
    bf_present = np.zeros((n_lm * n_lk,), dtype=np.uint8)
    bf_grid = np.zeros((n_lm * n_lk, 48 * N_pts), dtype=np.float64)
    # Populate a realistic sparse subset of signed (lm, lk) modes
    bf_pairs = [(0, 0), (3, 0), (-3, 0), (3, 1), (-3, 1), (3, -1), (-3, -1), (0, 1), (0, -1), (6, 2), (-6, -2)]
    for (lm, lk) in bf_pairs:
        im_idx = (lm + M_bf) // 3
        ik_idx = lk + K_bf
        slot = im_idx * n_lk + ik_idx
        bf_present[slot] = 1
        for fi in range(12):
            rm = rng.standard_normal(N_pts) * 0.3
            rr = np.abs(rng.standard_normal(N_pts)) * 1e-12
            im = rng.standard_normal(N_pts) * 0.3
            ir = np.abs(rng.standard_normal(N_pts)) * 1e-12
            base = 4 * fi * N_pts
            bf_grid[slot, base + 0 * N_pts : base + 1 * N_pts] = rm
            bf_grid[slot, base + 1 * N_pts : base + 2 * N_pts] = rr
            bf_grid[slot, base + 2 * N_pts : base + 3 * N_pts] = im
            bf_grid[slot, base + 3 * N_pts : base + 4 * N_pts] = ir

    return {
        "N_pts": N_pts,
        "can_m": can_m,
        "can_k": can_k,
        "can_morb": can_morb,
        "can_s_ref": can_s_ref,
        "mode_p0": mode_p0,
        "mode_ph": mode_ph,
        "can_grid": can_grid,
        "M_bf": M_bf,
        "K_bf": K_bf,
        "bf_present": bf_present,
        "bf_grid": bf_grid,
    }


def _arb_eval_mode_comp(can_grid, p0, ph, comp, N_pts, sign_mode=0):
    """Return list of N_pts acb intervals [mid - rad, mid + rad] (or midpoint if sign_mode == 0)."""
    base = 4 * comp * N_pts
    rm = can_grid[p0, base + 0 * N_pts : base + 1 * N_pts]
    rr = can_grid[p0, base + 1 * N_pts : base + 2 * N_pts]
    im = can_grid[p0, base + 2 * N_pts : base + 3 * N_pts]
    ir = can_grid[p0, base + 3 * N_pts : base + 4 * N_pts]
    out = []
    i_u = acb(arb(0), arb(1))
    for q in range(N_pts):
        if sign_mode == 0:
            z = acb(arb(float(rm[q])), arb(float(im[q])))
        else:
            re_a = arb(float(rm[q]), float(rr[q]))
            im_a = arb(float(im[q]), float(ir[q]))
            z = acb(re_a, im_a)
        if ph == 1:
            z = i_u * z
        out.append(z)
    return out


def _arb_eval_bf_slot(bf_grid, slot, N_pts, ball_mode=False):
    cols = []
    for fi in range(12):
        base = 4 * fi * N_pts
        rm = bf_grid[slot, base + 0 * N_pts : base + 1 * N_pts]
        rr = bf_grid[slot, base + 1 * N_pts : base + 2 * N_pts]
        im = bf_grid[slot, base + 2 * N_pts : base + 3 * N_pts]
        ir = bf_grid[slot, base + 3 * N_pts : base + 4 * N_pts]
        arr = []
        for q in range(N_pts):
            if ball_mode:
                arr.append(acb(arb(float(rm[q]), float(rr[q])),
                               arb(float(im[q]), float(ir[q]))))
            else:
                arr.append(acb(arb(float(rm[q])), arb(float(im[q]))))
        cols.append(arr)
    return cols


def _arb_harmonic_forcing_col(fx, mr, kr, cp0, cph, adj, alpha_a, Re_P_a, ball_mode=False):
    """Exact 266-bit Arb implementation of verify_arb_cpu_pipe.py lines 2462-2498 / 2600-2635."""
    N_pts = fx["N_pts"]
    M_bf, K_bf = fx["M_bf"], fx["K_bf"]
    n_lk = 2 * K_bf + 1
    m_c = int(fx["can_m"][cp0])
    k_c = int(fx["can_k"][cp0])
    s_c = float(fx["can_s_ref"][cp0])
    orbs = [(m_c, k_c, False, False, arb(1))]
    if m_c > 0:
        orbs.append((-m_c, k_c, True, False, arb(s_c)))
    if k_c > 0:
        orbs.append((-m_c, -k_c, True, True, arb(1)))
    if m_c > 0 and k_c > 0:
        orbs.append((m_c, -k_c, False, True, arb(s_c)))

    c_up = _arb_eval_mode_comp(fx["can_grid"], cp0, cph, 0, N_pts, 1 if ball_mode else 0)
    c_um = _arb_eval_mode_comp(fx["can_grid"], cp0, cph, 1, N_pts, 1 if ball_mode else 0)
    c_uz = _arb_eval_mode_comp(fx["can_grid"], cp0, cph, 2, N_pts, 1 if ball_mode else 0)
    c_dup = _arb_eval_mode_comp(fx["can_grid"], cp0, cph, 3, N_pts, 1 if ball_mode else 0)
    c_dum = _arb_eval_mode_comp(fx["can_grid"], cp0, cph, 4, N_pts, 1 if ball_mode else 0)
    c_duz = _arb_eval_mode_comp(fx["can_grid"], cp0, cph, 5, N_pts, 1 if ball_mode else 0)

    half = arb(1) / arb(2)
    gp = [acb(0)] * N_pts
    gm = [acb(0)] * N_pts
    gz = [acb(0)] * N_pts
    for (sm, sk, swp, dc, sg) in orbs:
        lm, lk = mr - sm, kr - sk
        if lm < -M_bf or lm > M_bf or lk < -K_bf or lk > K_bf or (lm % 3) != 0:
            continue
        slot = ((lm + M_bf) // 3) * n_lk + (lk + K_bf)
        if not fx["bf_present"][slot]:
            continue
        bf_cols = _arb_eval_bf_slot(fx["bf_grid"], slot, N_pts, ball_mode=ball_mode)
        kap = alpha_a * arb(sk)
        for q in range(N_pts):
            def xf(a):
                return (a.conjugate() if dc else a) * acb(sg)
            vp = xf(c_um[q] if swp else c_up[q])
            vm = xf(c_up[q] if swp else c_um[q])
            vz = xf(c_uz[q])
            dvp = xf(c_dum[q] if swp else c_dup[q])
            dvm = xf(c_dup[q] if swp else c_dum[q])
            dvz = xf(c_duz[q])
            dtp = acb(arb(0), arb(sm + 1)) * vp
            dtm = acb(arb(0), arb(sm - 1)) * vm
            dtz = acb(arb(0), arb(sm)) * vz
            dzp = acb(arb(0), kap) * vp
            dzm = acb(arb(0), kap) * vm
            dzz = acb(arb(0), kap) * vz
            bf = [bf_cols[fi][q] for fi in range(12)]
            adv_p = bf[0] * dvp + bf[1] * dtp + bf[2] * dzp
            adv_m = bf[0] * dvm + bf[1] * dtm + bf[2] * dzm
            adv_z = bf[0] * dvz + bf[1] * dtz + bf[2] * dzz
            if adj == 0:
                vr = (vp + vm) * acb(half)
                vth = (vp - vm) * acb(arb(0), -half)
                fp = adv_p + vr * bf[3] + vth * bf[4] + vz * bf[5]
                fm = adv_m + vr * bf[6] + vth * bf[7] + vz * bf[8]
                fz = adv_z + vr * bf[9] + vth * bf[10] + vz * bf[11]
            else:
                gt_r = (vp * bf[6] + vm * bf[3]) * acb(half) + vz * bf[9]
                gt_th = (vp * bf[7] + vm * bf[4]) * acb(half) + vz * bf[10]
                gt_z = (vp * bf[8] + vm * bf[5]) * acb(half) + vz * bf[11]
                igt = acb(arb(0), arb(1)) * gt_th
                fp = -adv_p + gt_r + igt
                fm = -adv_m + gt_r - igt
                fz = -adv_z + gt_z
            gp[q] = gp[q] + fp * acb(Re_P_a)
            gm[q] = gm[q] + fm * acb(Re_P_a)
            gz[q] = gz[q] + fz * acb(Re_P_a)
    return gp, gm, gz


def check_pipe_jac_assembly_suite(lib_clean, lib_ro, lib_env):
    fx = _build_synthetic_pipe_fixture(N_pts=16, seed=20261221)
    N_q = fx["N_pts"]
    alpha_f = 39.0 / 16.0
    alpha_a = arb(39) / arb(16)
    Re_P_f = 2048.0
    Re_P_a = arb(2048)
    rng = np.random.default_rng(20261222)
    wq_mid = np.abs(rng.standard_normal(N_q)) * 0.1 + 0.05
    wq_rad = np.full(N_q, 1e-13, dtype=np.float64)
    n_vel = len(fx["mode_p0"])
    ws_mid = rng.standard_normal(n_vel) * 0.01
    ws_rad = np.full(n_vel, 1e-14, dtype=np.float64)
    pin_c_loc = 3

    clean_viols = 0
    ro_caught = 0
    env_caught = 0
    ro_total = 0
    env_total = 0
    entries_checked = 0

    for adj in (0, 1):
        for add_diag in (0, 1):
            # Test full slice with pin row + wave-speed col when adj==0, and velocity block when adj==1
            use_aug = (adj == 0 and add_diag == 1)
            M_cl, R_cl = lib_clean.assemble_jac_block(
                adj=adj, N_q=N_q, alpha=alpha_f, Re_P=Re_P_f, quad_err_entry_hi=1e-17,
                wq_mid=wq_mid, wq_rad=wq_rad,
                can_m=fx["can_m"], can_k=fx["can_k"], can_morb=fx["can_morb"], can_s_ref=fx["can_s_ref"],
                row_p0_idx=fx["mode_p0"], row_ph=fx["mode_ph"], row_can_grid=fx["can_grid"], row_stride_dbls=24 * N_q,
                col_p0_idx=fx["mode_p0"], col_ph=fx["mode_ph"], col_can_grid=fx["can_grid"], col_stride_dbls=24 * N_q,
                M_bf=fx["M_bf"], K_bf=fx["K_bf"], bf_present=fx["bf_present"], bf_grid=fx["bf_grid"],
                add_diag_flag=add_diag, diag_col_offset=0,
                has_pin_row=int(use_aug), pin_c_loc=pin_c_loc,
                has_ws_col=int(use_aug), ws_col_mid=ws_mid if use_aug else None, ws_col_rad=ws_rad if use_aug else None,
            )
            env_total += 1
            env_hit = False
            try:
                M_ev, R_ev = lib_env.assemble_jac_block(
                    adj=adj, N_q=N_q, alpha=alpha_f, Re_P=Re_P_f, quad_err_entry_hi=0.0,
                    wq_mid=wq_mid, wq_rad=wq_rad,
                    can_m=fx["can_m"], can_k=fx["can_k"], can_morb=fx["can_morb"], can_s_ref=fx["can_s_ref"],
                    row_p0_idx=fx["mode_p0"], row_ph=fx["mode_ph"], row_can_grid=fx["can_grid"], row_stride_dbls=24 * N_q,
                    col_p0_idx=fx["mode_p0"], col_ph=fx["mode_ph"], col_can_grid=fx["can_grid"], col_stride_dbls=24 * N_q,
                    M_bf=fx["M_bf"], K_bf=fx["K_bf"], bf_present=fx["bf_present"], bf_grid=fx["bf_grid"],
                    add_diag_flag=add_diag, diag_col_offset=0,
                    has_pin_row=0, pin_c_loc=-1, has_ws_col=0,
                )
                if np.any(R_ev < 0.0):
                    env_hit = True
            except RuntimeError:
                M_ev = R_ev = None
                env_hit = True

            # Verify row chunking matches full block identically
            if not use_aug:
                M_sl, R_sl = lib_clean.assemble_jac_block(
                    adj=adj, N_q=N_q, alpha=alpha_f, Re_P=Re_P_f, quad_err_entry_hi=1e-17,
                    wq_mid=wq_mid, wq_rad=wq_rad,
                    can_m=fx["can_m"], can_k=fx["can_k"], can_morb=fx["can_morb"], can_s_ref=fx["can_s_ref"],
                    row_p0_idx=fx["mode_p0"], row_ph=fx["mode_ph"], row_can_grid=fx["can_grid"], row_stride_dbls=24 * N_q,
                    col_p0_idx=fx["mode_p0"], col_ph=fx["mode_ph"], col_can_grid=fx["can_grid"], col_stride_dbls=24 * N_q,
                    M_bf=fx["M_bf"], K_bf=fx["K_bf"], bf_present=fx["bf_present"], bf_grid=fx["bf_grid"],
                    add_diag_flag=add_diag, diag_col_offset=0,
                    row_start=2, row_end=6,
                )
                if not (np.array_equal(M_sl, M_cl[2:6]) and np.array_equal(R_sl, R_cl[2:6])):
                    clean_viols += 1

            # 266-bit Arb exact entry-by-entry ball enclosure check
            half = arb(1) / arb(2)
            for ri in range(M_cl.shape[0]):
                for ci in range(M_cl.shape[1]):
                    entries_checked += 1
                    if ri == n_vel:
                        ex_lo = ex_hi = arb(1) if ci == pin_c_loc else arb(0)
                    elif ci == n_vel:
                        ex_lo = arb(float(ws_mid[ri])) - arb(float(ws_rad[ri]))
                        ex_hi = arb(float(ws_mid[ri])) + arb(float(ws_rad[ri]))
                    else:
                        rp0, rph = int(fx["mode_p0"][ri]), int(fx["mode_ph"][ri])
                        cp0, cph = int(fx["mode_p0"][ci]), int(fx["mode_ph"][ci])
                        mr, kr = int(fx["can_m"][rp0]), int(fx["can_k"][rp0])
                        morb = arb(float(fx["can_morb"][rp0]))
                        gp, gm, gz = _arb_harmonic_forcing_col(fx, mr, kr, cp0, cph, adj, alpha_a, Re_P_a, ball_mode=True)
                        r_up = _arb_eval_mode_comp(fx["can_grid"], rp0, rph, 0, N_q, 1)
                        r_um = _arb_eval_mode_comp(fx["can_grid"], rp0, rph, 1, N_q, 1)
                        r_uz = _arb_eval_mode_comp(fx["can_grid"], rp0, rph, 2, N_q, 1)
                        acc = arb(0)
                        for q in range(N_q):
                            dot = half * ((gp[q] * r_up[q].conjugate()).real + (gm[q] * r_um[q].conjugate()).real) + (gz[q] * r_uz[q].conjugate()).real
                            acc = acc + dot * arb(float(wq_mid[q]), float(wq_rad[q]))
                        ex = morb * acc + (arb(1) if (add_diag and ri == ci) else arb(0))
                        ex_lo, ex_hi = ex.lower(), ex.upper()
                    lo = arb(float(M_cl[ri, ci])) - arb(float(R_cl[ri, ci]))
                    hi = arb(float(M_cl[ri, ci])) + arb(float(R_cl[ri, ci]))
                    if not (R_cl[ri, ci] >= 0.0 and bool(lo <= ex_lo) and bool(hi >= ex_hi)):
                        clean_viols += 1
                    if not env_hit and ri < n_vel and ci < n_vel:
                        elo = arb(float(M_ev[ri, ci])) - arb(float(R_ev[ri, ci]))
                        ehi = arb(float(M_ev[ri, ci])) + arb(float(R_ev[ri, ci]))
                        if not (R_ev[ri, ci] >= 0.0 and bool(elo <= ex_lo) and bool(ehi >= ex_hi)):
                            env_hit = True
            if env_hit:
                env_caught += 1

        # Also test cap_sq_accum_lo on raw B (add_diag=0) vs 266-bit Arb
        B_cl, BR_cl = lib_clean.assemble_jac_block(
            adj=adj, N_q=N_q, alpha=alpha_f, Re_P=Re_P_f, quad_err_entry_hi=0.0,
            wq_mid=wq_mid, wq_rad=wq_rad,
            can_m=fx["can_m"], can_k=fx["can_k"], can_morb=fx["can_morb"], can_s_ref=fx["can_s_ref"],
            row_p0_idx=fx["mode_p0"], row_ph=fx["mode_ph"], row_can_grid=fx["can_grid"], row_stride_dbls=24 * N_q,
            col_p0_idx=fx["mode_p0"], col_ph=fx["mode_ph"], col_can_grid=fx["can_grid"], col_stride_dbls=24 * N_q,
            M_bf=fx["M_bf"], K_bf=fx["K_bf"], bf_present=fx["bf_present"], bf_grid=fx["bf_grid"],
            add_diag_flag=0,
        )
        n_grps = len(fx["can_m"])
        cap_lo = np.zeros((n_grps, n_vel), dtype=np.float64)
        lib_clean.cap_sq_accum_lo(B_cl, BR_cl, fx["mode_p0"], n_grps, cap_lo, trans=False)
        for gid in range(n_grps):
            mr, kr = int(fx["can_m"][gid]), int(fx["can_k"][gid])
            morb = arb(float(fx["can_morb"][gid]))
            rows_in_g = [ri for ri in range(n_vel) if int(fx["mode_p0"][ri]) == gid]
            for ci in range(n_vel):
                cp0, cph = int(fx["mode_p0"][ci]), int(fx["mode_ph"][ci])
                gp, gm, gz = _arb_harmonic_forcing_col(fx, mr, kr, cp0, cph, adj, alpha_a, Re_P_a, ball_mode=False)
                sum_sq = arb(0)
                for ri in rows_in_g:
                    rp0, rph = int(fx["mode_p0"][ri]), int(fx["mode_ph"][ri])
                    r_up = _arb_eval_mode_comp(fx["can_grid"], rp0, rph, 0, N_q, 0)
                    r_um = _arb_eval_mode_comp(fx["can_grid"], rp0, rph, 1, N_q, 0)
                    r_uz = _arb_eval_mode_comp(fx["can_grid"], rp0, rph, 2, N_q, 0)
                    acc = arb(0)
                    for q in range(N_q):
                        dot = half * ((gp[q] * r_up[q].conjugate()).real + (gm[q] * r_um[q].conjugate()).real) + (gz[q] * r_uz[q].conjugate()).real
                        acc = acc + dot * arb(float(wq_mid[q]))
                    val_a = morb * acc
                    sum_sq = sum_sq + val_a * val_a
                if not bool(arb(float(cap_lo[gid, ci])) <= sum_sq.lower()):
                    clean_viols += 1

    # Point-input RO mutant test on Jacobian assembly (exact cancellation + 2^-54 perturbation)
    ro_total += 1
    fx1 = _build_synthetic_pipe_fixture(N_pts=2, seed=20261223)
    fx1["can_grid"].fill(0.0)
    fx1["bf_grid"].fill(0.0)
    fx1["bf_present"].fill(0)
    # Single (0,0) mode, slot (lm=0, lk=0)
    n_lk1 = 2 * fx1["K_bf"] + 1
    slot00 = (fx1["M_bf"] // 3) * n_lk1 + fx1["K_bf"]
    fx1["bf_present"][slot00] = 1
    # uz = 1 at q=0, 2^-54 at q=1; duz = 1; bf[2] (ueff) or bf[9] (druz) = 1 at q=0, 1 at q=1
    fx1["can_grid"][0, 2 * 4 * 2 + 0] = 1.0
    fx1["can_grid"][0, 2 * 4 * 2 + 1] = 2.0 ** -27
    fx1["bf_grid"][slot00, 9 * 4 * 2 + 0] = 1.0
    fx1["bf_grid"][slot00, 9 * 4 * 2 + 1] = 2.0 ** -27
    wq1 = np.array([1.0, 1.0], dtype=np.float64)
    zq1 = np.zeros(2, dtype=np.float64)
    p0_1 = np.array([0], dtype=np.int32)
    ph_1 = np.array([0], dtype=np.int32)
    m_ro1, r_ro1 = lib_ro.assemble_jac_block(
        adj=0, N_q=2, alpha=alpha_f, Re_P=1.0, quad_err_entry_hi=0.0,
        wq_mid=wq1, wq_rad=zq1,
        can_m=fx1["can_m"][:1], can_k=fx1["can_k"][:1], can_morb=fx1["can_morb"][:1], can_s_ref=fx1["can_s_ref"][:1],
        row_p0_idx=p0_1, row_ph=ph_1, row_can_grid=fx1["can_grid"][:1], row_stride_dbls=48,
        col_p0_idx=p0_1, col_ph=ph_1, col_can_grid=fx1["can_grid"][:1], col_stride_dbls=48,
        M_bf=fx1["M_bf"], K_bf=fx1["K_bf"], bf_present=fx1["bf_present"], bf_grid=fx1["bf_grid"],
        add_diag_flag=0,
    )
    ex1 = arb(1) + arb(2) ** (-54)
    if not (r_ro1[0, 0] >= 0.0 and bool(arb(float(m_ro1[0, 0])) - arb(float(r_ro1[0, 0])) <= ex1)
            and bool(arb(float(m_ro1[0, 0])) + arb(float(r_ro1[0, 0])) >= ex1)):
        ro_caught += 1

    return {
        "entries_checked": entries_checked,
        "clean_viols": clean_viols,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": ro_total,
        "env_mutants_caught": env_caught,
        "env_mutants_total": env_total,
    }


def check_fartail_sector_suite(lib_clean, lib_ro, lib_env):
    N_cc, M_g = 16, 12
    fx = _build_synthetic_pipe_fixture(N_pts=N_cc, seed=20261224)
    rng = np.random.default_rng(20261225)
    alpha_f = 39.0 / 16.0
    alpha_a = arb(39) / arb(16)
    Re_P_f = 2048.0
    Re_P_a = arb(2048)

    # Synthetic verified transforms T_ev, T_od (M_g x N_cc) and PD Gram / Q_up
    T_ev_m = rng.standard_normal((M_g, N_cc)) * 0.2
    T_ev_r = np.abs(rng.standard_normal((M_g, N_cc))) * 1e-13
    T_od_m = rng.standard_normal((M_g, N_cc)) * 0.2
    T_od_r = np.abs(rng.standard_normal((M_g, N_cc))) * 1e-13

    X_g = rng.standard_normal((M_g, M_g)) * 0.2
    G_ev_m = 0.5 * (X_g @ X_g.T) + 0.5 * np.eye(M_g)
    G_ev_r = np.full((M_g, M_g), 1e-13, dtype=np.float64)
    X_g2 = rng.standard_normal((M_g, M_g)) * 0.2
    G_od_m = 0.5 * (X_g2 @ X_g2.T) + 0.5 * np.eye(M_g)
    G_od_r = np.full((M_g, M_g), 1e-13, dtype=np.float64)

    X_q = rng.standard_normal((3 * M_g, 3 * M_g)) * 0.15
    Q_up_m = 0.5 * (X_q @ X_q.T) + 0.4 * np.eye(3 * M_g)
    Q_up_r = np.full((3 * M_g, 3 * M_g), 1e-13, dtype=np.float64)

    n_vel = len(fx["mode_p0"])
    K_svd = 4
    S_KA = rng.standard_normal((K_svd, n_vel)) * 0.25
    S_KW = rng.standard_normal((K_svd, n_vel)) * 0.25

    clean_viols = 0
    ro_caught = 0
    ro_total = 0
    env_caught = 0
    env_total = 0

    def _arb_mat_ball(Mm, Mr):
        r, c = Mm.shape
        return arb_mat([[arb(float(Mm[i, j]), float(Mr[i, j])) for j in range(c)] for i in range(r)])

    T_ev_a = _arb_mat_ball(T_ev_m, T_ev_r)
    T_od_a = _arb_mat_ball(T_od_m, T_od_r)
    G_ev_a = _arb_mat_ball(G_ev_m, G_ev_r)
    G_od_a = _arb_mat_ball(G_od_m, G_od_r)
    Q_up_a = _arb_mat_ball(Q_up_m, Q_up_r)

    # Test Region B for kr==0 (3, 0) AND kr>0 (3, 1) (explicitly checking -i scaling on gz!) and Region A (6, 2)
    sectors = [
        (3, 0, True),
        (3, 1, True),
        (6, 2, False),
    ]
    for (mr, kr, is_regB) in sectors:
        morb_a = arb(exact_m_orb(mr, kr))
        T_pm_m, T_pm_r = (T_ev_m, T_ev_r) if ((mr + 1) % 2 == 0) else (T_od_m, T_od_r)
        T_z_m, T_z_r = (T_ev_m, T_ev_r) if (mr % 2 == 0) else (T_od_m, T_od_r)
        T_pm_a = T_ev_a if ((mr + 1) % 2 == 0) else T_od_a
        T_z_a = T_ev_a if (mr % 2 == 0) else T_od_a
        G_pm_m, G_pm_r = (G_ev_m, G_ev_r) if ((mr + 1) % 2 == 0) else (G_od_m, G_od_r)
        G_z_m, G_z_r = (G_ev_m, G_ev_r) if (mr % 2 == 0) else (G_od_m, G_od_r)
        G_pm_a = G_ev_a if ((mr + 1) % 2 == 0) else G_od_a
        G_z_a = G_ev_a if (mr % 2 == 0) else G_od_a

        j_lb = arb(2.4048255) if mr <= 1 else arb(mr - 1)
        lam_lb_a = (arb(kr) * alpha_a) ** 2 + j_lb * j_lb
        inv_lam_hi = arb_to_f64_iv(arb(1) / lam_lb_a)[1]

        # Active cols for this target (mr, kr)
        act_cols = []
        n_lk = 2 * fx["K_bf"] + 1
        for c in range(n_vel):
            cp0 = int(fx["mode_p0"][c])
            mc, kc = int(fx["can_m"][cp0]), int(fx["can_k"][cp0])
            orbs = [(mc, kc)]
            if mc > 0: orbs.append((-mc, kc))
            if kc > 0: orbs.append((-mc, -kc))
            if mc > 0 and kc > 0: orbs.append((mc, -kc))
            hit = False
            for (sm, sk) in orbs:
                lm, lk = mr - sm, kr - sk
                if -fx["M_bf"] <= lm <= fx["M_bf"] and -fx["K_bf"] <= lk <= fx["K_bf"] and (lm % 3) == 0:
                    if fx["bf_present"][((lm + fx["M_bf"]) // 3) * n_lk + (lk + fx["K_bf"])]:
                        hit = True
                        break
            if hit:
                act_cols.append(c)
        act_np = np.array(act_cols, dtype=np.int32)
        delta_bess = 1e-10

        for adj in (0, 1):
            cap_col = np.zeros(n_vel, dtype=np.float64)
            cap_SA = np.zeros(K_svd, dtype=np.float64)
            cap_SW = np.zeros(K_svd, dtype=np.float64)
            frob_SA = np.zeros(K_svd, dtype=np.float64)
            frob_SW = np.zeros(K_svd, dtype=np.float64)

            # First evaluate raw E_poly_hi with delta_bess=0 and cap=0 to verify against Arb exact E_arb
            M_far0, E_poly0 = lib_clean.fartail_eval_sector(
                mr, kr, adj, N_cc, M_g, alpha_f, Re_P_f, 0.0, is_regB,
                T_pm_m, T_pm_r, T_z_m, T_z_r,
                Q_up_m if is_regB else None, Q_up_r if is_regB else None,
                None if is_regB else G_pm_m, None if is_regB else G_pm_r,
                None if is_regB else G_z_m, None if is_regB else G_z_r,
                inv_lam_hi,
                fx["can_m"], fx["can_k"], fx["can_s_ref"],
                fx["mode_p0"], fx["mode_ph"], fx["can_grid"], 24 * N_cc,
                fx["M_bf"], fx["K_bf"], fx["bf_present"], fx["bf_grid"],
                act_np, cap_col_lo=None, return_E_poly=True,
                S_KA=S_KA, cap_SA_lo=None, frob_SA_far_sq=frob_SA,
                S_KW=S_KW, cap_SW_lo=None, frob_SW_far_sq=frob_SW,
            )

            # Compare column E_poly0 and SVD frob_SA / frob_SW against 266-bit Arb
            C_r_cols = {}
            C_i_cols = {}
            for c in act_cols:
                cp0, cph = int(fx["mode_p0"][c]), int(fx["mode_ph"][c])
                gp, gm, gz = _arb_harmonic_forcing_col(fx, mr, kr, cp0, cph, adj, alpha_a, Re_P_a, ball_mode=True)
                gz_s = [acb(z.imag, -z.real) for z in gz] if (is_regB and kr > 0) else gz
                cp_r = T_pm_a * arb_mat([[z.real] for z in gp]); cp_i = T_pm_a * arb_mat([[z.imag] for z in gp])
                cm_r = T_pm_a * arb_mat([[z.real] for z in gm]); cm_i = T_pm_a * arb_mat([[z.imag] for z in gm])
                cz_r = T_z_a * arb_mat([[z.real] for z in gz_s]); cz_i = T_z_a * arb_mat([[z.imag] for z in gz_s])
                C_r_cols[c] = (cp_r, cm_r, cz_r)
                C_i_cols[c] = (cp_i, cm_i, cz_i)

                if is_regB:
                    vr = arb_mat(3 * M_g, 1); vi = arb_mat(3 * M_g, 1)
                    for blk_i, (ar_v, ai_v) in enumerate((
                        (cp_r, cp_i), (cm_r, cm_i), (cz_r, cz_i)
                    )):
                        for q in range(M_g):
                            vr[blk_i * M_g + q, 0] = ar_v[q, 0]
                            vi[blk_i * M_g + q, 0] = ai_v[q, 0]
                    E_arb = morb_a * ((vr.transpose() * (Q_up_a * vr))[0, 0] + (vi.transpose() * (Q_up_a * vi))[0, 0])
                else:
                    half = arb(1) / arb(2)
                    l2 = arb(0)
                    for wt_c, ar_v, ai_v, Gm in ((half, cp_r, cp_i, G_pm_a), (half, cm_r, cm_i, G_pm_a), (arb(1), cz_r, cz_i, G_z_a)):
                        ec = (ar_v.transpose() * (Gm * ar_v))[0, 0] + (ai_v.transpose() * (Gm * ai_v))[0, 0]
                        l2 = l2 + wt_c * ec
                    E_arb = morb_a * l2 / lam_lb_a
                if not bool(E_arb.upper() <= arb(float(E_poly0[c]))):
                    clean_viols += 1
                if not bool(E_arb.sqrt().upper() <= arb(float(M_far0[c]))):
                    clean_viols += 1

            # Verify SVD rows against Arb
            for S_K_ref, frob_ref in ((S_KA, frob_SA), (S_KW, frob_SW)):
                for a in range(K_svd):
                    sr_p = arb_mat(M_g, 1); si_p = arb_mat(M_g, 1)
                    sr_m = arb_mat(M_g, 1); si_m = arb_mat(M_g, 1)
                    sr_z = arb_mat(M_g, 1); si_z = arb_mat(M_g, 1)
                    for c in act_cols:
                        sc_a = arb(float(S_K_ref[a, c]))
                        cp_r, cm_r, cz_r = C_r_cols[c]
                        cp_i, cm_i, cz_i = C_i_cols[c]
                        sr_p = sr_p + cp_r * sc_a; si_p = si_p + cp_i * sc_a
                        sr_m = sr_m + cm_r * sc_a; si_m = si_m + cm_i * sc_a
                        sr_z = sr_z + cz_r * sc_a; si_z = si_z + cz_i * sc_a
                    if is_regB:
                        vr = arb_mat(3 * M_g, 1); vi = arb_mat(3 * M_g, 1)
                        for blk_i, (ar_v, ai_v) in enumerate(((sr_p, si_p), (sr_m, si_m), (sr_z, si_z))):
                            for q in range(M_g):
                                vr[blk_i * M_g + q, 0] = ar_v[q, 0]
                                vi[blk_i * M_g + q, 0] = ai_v[q, 0]
                        Es_arb = morb_a * ((vr.transpose() * (Q_up_a * vr))[0, 0] + (vi.transpose() * (Q_up_a * vi))[0, 0])
                    else:
                        half = arb(1) / arb(2)
                        l2 = arb(0)
                        for wt_c, ar_v, ai_v, Gm in ((half, sr_p, si_p, G_pm_a), (half, sr_m, si_m, G_pm_a), (arb(1), sr_z, si_z, G_z_a)):
                            ec = (ar_v.transpose() * (Gm * ar_v))[0, 0] + (ai_v.transpose() * (Gm * ai_v))[0, 0]
                            l2 = l2 + wt_c * ec
                        Es_arb = morb_a * l2 / lam_lb_a
                    if not bool(Es_arb.upper() <= arb(float(frob_ref[a]))):
                        clean_viols += 1

            # Now test with nonzero delta_bess and nonzero cap_col = 0.25 * E_poly0
            for c in act_cols:
                cap_col[c] = 0.25 * E_poly0[c]
            cap_SA[:] = 0.25 * frob_SA
            cap_SW[:] = 0.25 * frob_SW
            frob_SA2 = np.zeros(K_svd, dtype=np.float64)
            frob_SW2 = np.zeros(K_svd, dtype=np.float64)
            M_far1 = lib_clean.fartail_eval_sector(
                mr, kr, adj, N_cc, M_g, alpha_f, Re_P_f, delta_bess, is_regB,
                T_pm_m, T_pm_r, T_z_m, T_z_r,
                Q_up_m if is_regB else None, Q_up_r if is_regB else None,
                None if is_regB else G_pm_m, None if is_regB else G_pm_r,
                None if is_regB else G_z_m, None if is_regB else G_z_r,
                inv_lam_hi,
                fx["can_m"], fx["can_k"], fx["can_s_ref"],
                fx["mode_p0"], fx["mode_ph"], fx["can_grid"], 24 * N_cc,
                fx["M_bf"], fx["K_bf"], fx["bf_present"], fx["bf_grid"],
                act_np, cap_col_lo=cap_col, return_E_poly=False,
                S_KA=S_KA, cap_SA_lo=cap_SA, frob_SA_far_sq=frob_SA2,
                S_KW=S_KW, cap_SW_lo=cap_SW, frob_SW_far_sq=frob_SW2,
            )
            if not (np.all(np.isfinite(M_far1)) and np.all(M_far1 >= 0.0) and np.all(frob_SA2 >= 0.0) and np.all(frob_SW2 >= 0.0)):
                clean_viols += 1

            # ENV mutant check
            env_total += 1
            try:
                _, E_ev = lib_env.fartail_eval_sector(
                    mr, kr, adj, N_cc, M_g, alpha_f, Re_P_f, 0.0, is_regB,
                    T_pm_m, T_pm_r, T_z_m, T_z_r,
                    Q_up_m if is_regB else None, Q_up_r if is_regB else None,
                    None if is_regB else G_pm_m, None if is_regB else G_pm_r,
                    None if is_regB else G_z_m, None if is_regB else G_z_r,
                    inv_lam_hi,
                    fx["can_m"], fx["can_k"], fx["can_s_ref"],
                    fx["mode_p0"], fx["mode_ph"], fx["can_grid"], 24 * N_cc,
                    fx["M_bf"], fx["K_bf"], fx["bf_present"], fx["bf_grid"],
                    act_np, cap_col_lo=None, return_E_poly=True,
                )
                for c in act_cols:
                    if E_ev[c] < E_poly0[c]:
                        env_caught += 1
                        break
            except RuntimeError:
                env_caught += 1

            # RO mutant check on zero-radius 1-mode fixture where sqrt_up(E) + 1.0 flips 1 ULP under RO
            if adj == 0:
                ro_total += 1
                n_ro_cc, m_ro_g = 2, 1
                M_bf_r, K_bf_r = 6, 2
                n_lm_r, n_lk_r = 2 * (M_bf_r // 3) + 1, 2 * K_bf_r + 1
                can_m_r = np.array([0], dtype=np.int32)
                can_k_r = np.array([0], dtype=np.int32)
                can_s_r = np.array([1.0], dtype=np.float64)
                p0_r = np.array([0], dtype=np.int32)
                ph_r = np.array([0], dtype=np.int32)
                cgrid_r = np.zeros((1, 24 * n_ro_cc), dtype=np.float64)
                cgrid_r[0, 2 * 4 * n_ro_cc + 0] = 2.0 ** -54  # uz_re[0] = 2^-54, exact
                bf_pres_r = np.zeros(n_lm_r * n_lk_r, dtype=np.uint8)
                bf_grid_r = np.zeros((n_lm_r * n_lk_r, 48 * n_ro_cc), dtype=np.float64)
                slot_r = ((mr + M_bf_r) // 3) * n_lk_r + (kr + K_bf_r)
                bf_pres_r[slot_r] = 1
                bf_grid_r[slot_r, 11 * 4 * n_ro_cc + 0] = 1.0  # bf[11] -> fz += vz*bf[11] = 2^-54
                Tz_r_pt = np.array([[1.0, 0.0]], dtype=np.float64)
                Qp_r_pt = np.eye(3, dtype=np.float64)
                Gz_r_pt = np.array([[1.0]], dtype=np.float64)
                act_r = np.array([0], dtype=np.int32)
                cap_r = np.array([1.0], dtype=np.float64)
                M_far_cl_r = lib_clean.fartail_eval_sector(
                    mr, kr, 0, n_ro_cc, m_ro_g, 1.0, 1.0, 1.0, is_regB,
                    Tz_r_pt, None, Tz_r_pt, None,
                    Qp_r_pt if is_regB else None, None,
                    None if is_regB else Gz_r_pt, None,
                    None if is_regB else Gz_r_pt, None,
                    1.0, can_m_r, can_k_r, can_s_r, p0_r, ph_r, cgrid_r, 24 * n_ro_cc,
                    M_bf_r, K_bf_r, bf_pres_r, bf_grid_r, act_r, cap_col_lo=cap_r,
                )
                try:
                    M_far_ro_r = lib_ro.fartail_eval_sector(
                        mr, kr, 0, n_ro_cc, m_ro_g, 1.0, 1.0, 1.0, is_regB,
                        Tz_r_pt, None, Tz_r_pt, None,
                        Qp_r_pt if is_regB else None, None,
                        None if is_regB else Gz_r_pt, None,
                        None if is_regB else Gz_r_pt, None,
                        1.0, can_m_r, can_k_r, can_s_r, p0_r, ph_r, cgrid_r, 24 * n_ro_cc,
                        M_bf_r, K_bf_r, bf_pres_r, bf_grid_r, act_r, cap_col_lo=cap_r,
                    )
                    m_true_r = ((arb(1) + (morb_a.sqrt() * (arb(2) ** (-54)))) ** 2 - arb(1)).sqrt()
                    if not bool(arb(float(M_far_cl_r[0])) >= m_true_r.upper()):
                        clean_viols += 1
                    if not bool(arb(float(M_far_ro_r[0])) >= m_true_r.lower()):
                        ro_caught += 1
                except RuntimeError:
                    ro_caught += 1

    # Negative control: enclosure contradiction (cap_col_lo > bess_sq) MUST return error (-32)
    cap_too_big = np.full(n_vel, 1e12, dtype=np.float64)
    contradiction_rejected = False
    try:
        lib_clean.fartail_eval_sector(
            3, 0, 0, N_cc, M_g, alpha_f, Re_P_f, 0.0, True,
            T_ev_m, T_ev_r, T_od_m, T_od_r,
            Q_up_m, Q_up_r, None, None, None, None, 1.0,
            fx["can_m"], fx["can_k"], fx["can_s_ref"],
            fx["mode_p0"], fx["mode_ph"], fx["can_grid"], 24 * N_cc,
            fx["M_bf"], fx["K_bf"], fx["bf_present"], fx["bf_grid"],
            np.array([0], dtype=np.int32), cap_col_lo=cap_too_big,
        )
    except RuntimeError as exc:
        if "-32" in str(exc):
            contradiction_rejected = True

    return {
        "clean_viols": clean_viols,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": ro_total,
        "env_mutants_caught": env_caught,
        "env_mutants_total": env_total,
        "contradiction_rejected": contradiction_rejected,
    }


def run_c_smoke_only():
    """Lightweight local smoke verification without python-flint (does NOT emit Gate G0 pass)."""
    getcontext().prec = 100
    clean_so = os.path.join(ROOT, "build", "libpipe_rump_core.so")
    ro_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_ro.so")
    env_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_env.so")
    fma_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_fma.so")
    hg_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_halfgamma.so")

    n_fma, _, dec = audit_objdump_zero_fma(clean_so)
    n_fma_mut, _, dec_mut = audit_objdump_zero_fma(fma_so)
    lib_clean = PipeRumpLib(clean_so)
    lib_ro = PipeRumpLib(ro_so)
    lib_env = PipeRumpLib(env_so)
    lib_fma = PipeRumpLib(fma_so)
    lib_hg = PipeRumpLib(hg_so)
    env_res = check_ieee754_and_ftz_suite(lib_clean, lib_ro, lib_env, lib_fma, lib_hg)

    # Decimal 100-digit DGEMM + subnormal + HALF_GAMMA check
    A_adv = np.ones((16, 128), dtype=np.float64)
    B_adv = np.full((128, 16), (2.0 ** -53) * (1.0 - 2.0 ** -10), dtype=np.float64)
    B_adv[0, :] = 1.0
    cm, cr = lib_clean.dgemm_mr(A_adv, B_adv)
    hm, hr = lib_hg.dgemm_mr(A_adv, B_adv)
    exact_d = Decimal("1") + Decimal(127) * Decimal.from_float(float(B_adv[1, 0]))
    err_c = abs(Decimal.from_float(float(cm[0, 0])) - exact_d)
    err_h = abs(Decimal.from_float(float(hm[0, 0])) - exact_d)
    ok = (
        n_fma == 0 and dec >= 100 and n_fma_mut >= 1 and dec_mut >= 100
        and env_res["mutant_codes_ok"] and env_res["ftz_env_rejected"]
        and env_res["ftz_dgemm_rejected"] and env_res["ftz_frob_rejected"] and env_res["restored_ok"]
        and err_c <= Decimal.from_float(float(cr[0, 0]))
        and err_h > Decimal.from_float(float(hr[0, 0]))
    )
    print(f"[SMOKE ONLY - NOT GATE G0] objdump_fma={n_fma} mut_fma={n_fma_mut} env_ftz={env_res} halfgamma_caught={err_h > Decimal.from_float(float(hr[0, 0]))} OK={ok}")
    if not ok:
        sys.exit(1)


def check_production_blas_subnormal_and_omp_suite(lib_clean, lib_omp_ro, lib_env, lib_abs_dgemm_ftz, lib_abs_dsyrk_ftz):
    """G0.3b + G0.8:
    1. Production-tile subnormal-input x large-normal BLAS probe (2^-1074 * 2^1023 == 2^-51)
       across all 4 dgemm transpose modes (NN/NT/TN/TT) at odd tile-boundary sizes (260x262x17)
       and genuine diagonal DSYRK tiles (both tile (0,0) rows (0,1) AND odd tail tile (2,2)
       rows (256,258) in BOTH use_AtA=False and use_AtA=True orientations -> exact 2^-574,
       plus a genuine diagonal-tile DSYRK envelope-sign negative control on lib_env),
       verifying single-threaded OpenBLAS execution (proof_blas_threads == 1).
    2. Exact-Fraction non-exact subnormal-product enclosure tests exercising the |A|*|B| and
       |A|*|A|^T radius products directly (x = 3*2^-1074, y = (1+2^-52)*2^e, e=500 for diagonal
       DSYRK tiles in both orientations and e=1023 for DGEMM in all 4 transpose combinations):
       requires 8/8 exact Fraction enclosures on lib_clean AND 4/4 rejection on BOTH targeted
       radius-only subnormal-flush mutants (MUTANT_ABS_DGEMM_FTZ and MUTANT_ABS_DSYRK_FTZ).
    3. Multi-threaded OpenMP worker rounding-mode audit on 256x256 (65,536 elements,
       strictly above every 16,384/32,768 OpenMP threshold) with omp_threads=4, checking 192
       sampled entries across all 64 row bands plus full-65,536-element frob_norm_ub vs
       266-bit Arb AND catching MUTANT_OMP_WORKER_SKIP_ROUND."""
    lib_clean.set_threads(4, 4)
    lib_omp_ro.set_threads(4, 4)
    lib_env.set_threads(4, 4)
    lib_abs_dgemm_ftz.set_threads(4, 4)
    lib_abs_dsyrk_ftz.set_threads(4, 4)

    prov = collect_build_and_blas_provenance(lib_clean)
    single_thread_blas_ok = (prov["proof_blas_threads"] == 1)

    sub_min = math.ldexp(1.0, -1074)
    big_nrm = math.ldexp(1.0, 1023)
    expected_prod = math.ldexp(1.0, -51)

    dgemm_subnormal_ok = True
    dgemm_modes_checked = 0
    for transA in (False, True):
        for transB in (False, True):
            m, n, k = 260, 262, 17
            A = np.zeros((k, m) if transA else (m, k), dtype=np.float64)
            B = np.zeros((n, k) if transB else (k, n), dtype=np.float64)
            # Place subnormal inputs at tile interior & boundary tail indices
            for idx_r in (0, 63, 128, 255, 259):
                for idx_c in (0, 63, 128, 255, 261):
                    if transA:
                        A[3, idx_r] = sub_min
                    else:
                        A[idx_r, 3] = sub_min
                    if transB:
                        B[idx_c, 3] = big_nrm
                    else:
                        B[3, idx_c] = big_nrm
            cm, cr = lib_clean.dgemm_mr(A, B, transA=transA, transB=transB)
            for idx_r in (0, 63, 128, 255, 259):
                for idx_c in (0, 63, 128, 255, 261):
                    lo = cm[idx_r, idx_c] - cr[idx_r, idx_c]
                    hi = cm[idx_r, idx_c] + cr[idx_r, idx_c]
                    if not (cm[idx_r, idx_c] == expected_prod and lo <= expected_prod <= hi and cr[idx_r, idx_c] >= 0.0):
                        dgemm_subnormal_ok = False
            dgemm_modes_checked += 1

    # Production-tile genuine diagonal DSYRK subnormal-input probe (259x259, tile=128):
    # Test BOTH diagonal tile (0,0) entries (1,0)/(0,1) AND odd-tail diagonal tile (2,2)
    # entries (258,256)/(256,258) in BOTH orientations (use_AtA=False and use_AtA=True),
    # verifying exact 2^-574 in both midpoint AND bound product (zeroed if DAZ=1).
    big_sym = math.ldexp(1.0, 500)
    expected_sym = math.ldexp(1.0, -574)
    ms, ks = 259, 17
    dsyrk_subnormal_ok = True
    dsyrk_orientations_checked = 0
    for use_ata in (False, True):
        As = np.zeros((ks, ms) if use_ata else (ms, ks), dtype=np.float64)
        for r_sub, r_big, col_k in ((0, 1, 2), (256, 258, 5)):
            if use_ata:
                As[col_k, r_sub] = sub_min
                As[col_k, r_big] = big_sym
            else:
                As[r_sub, col_k] = sub_min
                As[r_big, col_k] = big_sym
        Gm, Gr = lib_clean.sym_gram_exact(As, use_AtA=use_ata)
        for r_sub, r_big in ((0, 1), (256, 258)):
            for i_chk, j_chk in ((r_big, r_sub), (r_sub, r_big)):
                lo = Gm[i_chk, j_chk] - Gr[i_chk, j_chk]
                hi = Gm[i_chk, j_chk] + Gr[i_chk, j_chk]
                if not (Gm[i_chk, j_chk] == expected_sym and lo <= expected_sym <= hi and Gr[i_chk, j_chk] > 0.0):
                    dsyrk_subnormal_ok = False
        dsyrk_orientations_checked += 1

    # DSYRK diagonal-tile negative control (lib_env flips envelope sign -> fails Arb containment on tile (2,2))
    rng_s = np.random.default_rng(20261218)
    A_neg = np.zeros((ms, ks), dtype=np.float64)
    A_neg[256:259, :] = rng_s.standard_normal((3, ks))
    G_cm, G_cr = lib_clean.sym_gram_exact(A_neg, use_AtA=False)
    G_em, G_er = lib_env.sym_gram_exact(A_neg, use_AtA=False)
    exact_258_256 = arb(0)
    for k_i in range(ks):
        exact_258_256 = exact_258_256 + arb(float(A_neg[258, k_i])) * arb(float(A_neg[256, k_i]))
    clean_diag_ok = bool(
        (arb(float(G_cm[258, 256])) - arb(float(G_cr[258, 256])) <= exact_258_256)
        and (arb(float(G_cm[258, 256])) + arb(float(G_cr[258, 256])) >= exact_258_256)
    )
    dsyrk_diag_mutant_caught = bool(
        clean_diag_ok
        and (
            float(G_er[258, 256]) < 0.0
            or not (
                (arb(float(G_em[258, 256])) - arb(float(G_er[258, 256])) <= exact_258_256)
                and (arb(float(G_em[258, 256])) + arb(float(G_er[258, 256])) >= exact_258_256)
            )
        )
    )

    # Exact-Fraction non-exact subnormal product checks exercising |A|*|A|^T and |A|*|B| radius paths:
    # x = 3 * 2^-1074, y = (1 + 2^-52) * 2^e has nonzero rounding error in mid (3*(1+2^-52) needs 54 bits),
    # so discarding subnormal inputs ONLY in the |A|*|B| / |A|*|A|^T radius product collapses rad to ~4.2e-307
    # and misses |Fraction(mid) - Fraction(x)*Fraction(y)| <= Fraction(rad) on 4/4 DSYRK and 4/4 DGEMM!
    x_ne = 3.0 * math.ldexp(1.0, -1074)
    fx_ne = Fraction.from_float(x_ne)

    def _run_abs_dsyrk_probe(lib_obj):
        y_s = (1.0 + math.ldexp(1.0, -52)) * math.ldexp(1.0, 500)
        fy_s = Fraction.from_float(y_s)
        exact_p = fx_ne * fy_s
        a_s = np.zeros((259, 17), dtype=np.float64)
        a_s[0, 2] = x_ne
        a_s[256, 5] = x_ne
        a_s[1, 2] = y_s
        a_s[258, 5] = y_s
        enclosed = 0
        for ta in (False, True):
            m_out, r_out = lib_obj.sym_gram_exact(a_s.T.copy() if ta else a_s, use_AtA=ta)
            for i_e, j_e in ((1, 0), (258, 256)):
                err_f = abs(Fraction.from_float(float(m_out[i_e, j_e])) - exact_p)
                rad_f = Fraction.from_float(float(r_out[i_e, j_e]))
                if rad_f >= 0 and err_f <= rad_f:
                    enclosed += 1
        return enclosed

    def _run_abs_dgemm_probe(lib_obj):
        y_g = (1.0 + math.ldexp(1.0, -52)) * math.ldexp(1.0, 1023)
        fy_g = Fraction.from_float(y_g)
        exact_p = fx_ne * fy_g
        a_g = np.zeros((260, 17), dtype=np.float64)
        b_g = np.zeros((17, 262), dtype=np.float64)
        a_g[259, 3] = x_ne
        b_g[3, 261] = y_g
        enclosed = 0
        for ta in (False, True):
            for tb in (False, True):
                m_out, r_out = lib_obj.dgemm_mr(
                    a_g.T.copy() if ta else a_g,
                    b_g.T.copy() if tb else b_g,
                    transA=ta,
                    transB=tb,
                )
                err_f = abs(Fraction.from_float(float(m_out[259, 261])) - exact_p)
                rad_f = Fraction.from_float(float(r_out[259, 261]))
                if rad_f >= 0 and err_f <= rad_f:
                    enclosed += 1
        return enclosed

    clean_abs_dsyrk_ok = _run_abs_dsyrk_probe(lib_clean)
    clean_abs_dgemm_ok = _run_abs_dgemm_probe(lib_clean)
    mut_abs_dsyrk_enc = _run_abs_dsyrk_probe(lib_abs_dsyrk_ftz)
    mut_abs_dgemm_enc = _run_abs_dgemm_probe(lib_abs_dgemm_ftz)
    abs_product_exact_enclosure_ok = bool(clean_abs_dsyrk_ok == 4 and clean_abs_dgemm_ok == 4)
    abs_dsyrk_ftz_mutant_caught = bool(clean_abs_dsyrk_ok == 4 and mut_abs_dsyrk_enc == 0)
    abs_dgemm_ftz_mutant_caught = bool(clean_abs_dgemm_ok == 4 and mut_abs_dgemm_enc == 0)

    # Multi-threaded OpenMP worker rounding-mode audit (256x256 = 65,536 >= 32,768 threshold)
    # Construct values where FE_TONEAREST rounds DOWN every sum while FE_UPWARD rounds UP
    # (1.0 + 2^-54 = 1.0 in RN, > 1.0 in RU), so worker threads skipping set_ru() under-enclose!
    n_big = 256
    base_val = 1.0
    tiny_eps = math.ldexp(1.0, -54)
    A_big = np.full((n_big, n_big), base_val, dtype=np.float64)
    B_big = np.full((n_big, n_big), tiny_eps, dtype=np.float64)
    # Exact elementwise sum A_big + B_big = 1.0 + 2^-54; in RN hi=lo=1.0 -> cr=0.0 (MISSING 2^-54!),
    # whereas in clean RU hi=1+2^-52, lo=1.0 -> cr >= 2^-53 > 2^-54!
    cm_add, cr_add = lib_clean.mr_mat_add_c(A_big, None, B_big, None)
    mm_add, mr_add = lib_omp_ro.mr_mat_add_c(A_big, None, B_big, None)

    exact_sum = arb(1) + arb(2) ** (-54)
    clean_omp_viols = 0
    mut_omp_viols = 0
    for i in range(0, n_big, 4):
        for j in (0, 127, 255):
            c_lo = arb(float(cm_add[i, j])) - arb(float(cr_add[i, j]))
            c_hi = arb(float(cm_add[i, j])) + arb(float(cr_add[i, j]))
            if not (bool(c_lo <= exact_sum) and bool(c_hi >= exact_sum)):
                clean_omp_viols += 1
            m_lo = arb(float(mm_add[i, j])) - arb(float(mr_add[i, j]))
            m_hi = arb(float(mm_add[i, j])) + arb(float(mr_add[i, j]))
            if not (bool(m_lo <= exact_sum) and bool(m_hi >= exact_sum)):
                mut_omp_viols += 1

    # Also test large 256x256 frob_norm_ub (65,536 > 4096 threshold)
    v_frob = np.full(n_big * n_big, 1.0 + math.ldexp(1.0, -52), dtype=np.float64)
    f_clean = lib_clean.frob_norm_ub(v_frob)
    f_mut = lib_omp_ro.frob_norm_ub(v_frob)
    exact_frob = (arb(n_big * n_big) * (arb(1) + arb(2) ** (-52)) ** 2).sqrt()
    clean_frob_ok = bool(arb(float(f_clean)) >= exact_frob)
    mut_omp_caught = bool(mut_omp_viols >= 1 or (arb(float(f_mut)) < exact_frob))

    # Restore 1-thread default after test
    lib_clean.set_threads(1, 1)
    return {
        "blas_provenance": prov,
        "single_thread_blas_ok": bool(single_thread_blas_ok),
        "dgemm_modes_checked": dgemm_modes_checked,
        "dgemm_subnormal_input_ok": bool(dgemm_subnormal_ok),
        "dsyrk_orientations_checked": dsyrk_orientations_checked,
        "dsyrk_subnormal_input_ok": bool(dsyrk_subnormal_ok),
        "dsyrk_diag_mutant_caught": bool(dsyrk_diag_mutant_caught),
        "abs_product_exact_enclosure_ok": bool(abs_product_exact_enclosure_ok),
        "abs_dsyrk_clean_enclosed": int(clean_abs_dsyrk_ok),
        "abs_dgemm_clean_enclosed": int(clean_abs_dgemm_ok),
        "abs_dsyrk_ftz_mutant_enclosed": int(mut_abs_dsyrk_enc),
        "abs_dgemm_ftz_mutant_enclosed": int(mut_abs_dgemm_enc),
        "abs_dsyrk_ftz_mutant_caught": bool(abs_dsyrk_ftz_mutant_caught),
        "abs_dgemm_ftz_mutant_caught": bool(abs_dgemm_ftz_mutant_caught),
        "omp_large_clean_viols": clean_omp_viols,
        "omp_large_frob_ok": bool(clean_frob_ok),
        "omp_worker_skip_mutant_viols": mut_omp_viols,
        "omp_worker_skip_mutant_caught": bool(mut_omp_caught),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "g0_pipe_audit_x86_64.json"))
    ap.add_argument("--c-smoke-only", action="store_true",
                    help="Run local C/ctypes/Decimal smoke checks when python-flint is absent (does not certify Gate G0).")
    args = ap.parse_args()

    if args.c_smoke_only:
        run_c_smoke_only()
        return

    if not HAS_FLINT:
        print(
            "ERROR: python-flint (Arb >= 266-bit) is required for full Gate G0 audit.\n"
            "Install python-flint on your Linux verification node, or pass --c-smoke-only for local C smoke tests.",
            file=sys.stderr,
        )
        sys.exit(2)

    t0 = time.perf_counter()
    clean_so = os.path.join(ROOT, "build", "libpipe_rump_core.so")
    ro_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_ro.so")
    env_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_env.so")
    fma_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_fma.so")
    hg_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_halfgamma.so")
    omp_ro_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_omp_round.so")
    abs_dgemm_ftz_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_abs_dgemm_ftz.so")
    abs_dsyrk_ftz_so = os.path.join(ROOT, "build", "libpipe_rump_core_mut_abs_dsyrk_ftz.so")

    n_fma, fma_hits, decoded_insns = audit_objdump_zero_fma(clean_so)
    n_fma_mut, fma_mut_hits, decoded_mut = audit_objdump_zero_fma(fma_so)
    fma_pos_ctrl_caught = bool(n_fma_mut >= 1 and decoded_mut >= 100)
    print(
        f"[G0.1 objdump Zero-FMA Audit] libpipe_rump_core.so: unguarded_fma={n_fma} (decoded={decoded_insns}) | "
        f"mut_fma objdump visibility control: hits={n_fma_mut} caught={fma_pos_ctrl_caught}",
        flush=True,
    )

    lib_clean = PipeRumpLib(clean_so)
    lib_ro = PipeRumpLib(ro_so)
    lib_env = PipeRumpLib(env_so)
    lib_fma = PipeRumpLib(fma_so)
    lib_hg = PipeRumpLib(hg_so)
    lib_omp_ro = PipeRumpLib(omp_ro_so)
    lib_abs_dgemm_ftz = PipeRumpLib(abs_dgemm_ftz_so)
    lib_abs_dsyrk_ftz = PipeRumpLib(abs_dsyrk_ftz_so)

    env_res = check_ieee754_and_ftz_suite(
        lib_clean, lib_ro, lib_env, lib_fma, lib_hg, lib_omp_ro, lib_abs_dgemm_ftz, lib_abs_dsyrk_ftz
    )
    print(f"[G0.2 IEEE-754 Env & FTZ/DAZ Shim] {env_res}", flush=True)

    dg = check_dgemm_and_residual_suite(lib_clean, lib_ro, lib_env, lib_hg)
    print(f"[G0.3 Jeannerod-Rump DGEMM, Subnormal 1e-320 & Half-Gamma] {dg}", flush=True)

    blas_omp = check_production_blas_subnormal_and_omp_suite(
        lib_clean, lib_omp_ro, lib_env, lib_abs_dgemm_ftz, lib_abs_dsyrk_ftz
    )
    print(f"[G0.3b+G0.8 Production-Tile Subnormal BLAS & Multi-Thread OpenMP Rounding] {blas_omp}", flush=True)

    ch = check_cholesky_spec_gram_svd_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.4 Rump-Cholesky, Gram, SpecNorm & SVDSplit] {ch}", flush=True)

    hp = check_helpers_and_capture_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.5 Directed-Rounding Helpers & Capture] {hp}", flush=True)

    jac = check_pipe_jac_assembly_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.6 Pipe-3D C Jacobian Block Assembly] {jac}", flush=True)

    ft = check_fartail_sector_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.7 Pipe-3D Far-Tail Sector (Region B & Region A + SVD)] {ft}", flush=True)

    g0_pass = bool(
        n_fma == 0
        and decoded_insns >= 100
        and fma_pos_ctrl_caught
        and env_res["mutant_codes_ok"]
        and env_res["ftz_env_rejected"]
        and env_res["ftz_dgemm_rejected"]
        and env_res["ftz_frob_rejected"]
        and env_res["restored_ok"]
        and dg["clean_viols"] == 0
        and dg["subnormal_1e320_viols"] == 0
        and dg["env_mutants_caught"] == dg["env_mutants_total"]
        and dg["ro_mutants_caught"] == dg["ro_mutants_total"]
        and dg["halfgamma_mutants_caught"] == dg["halfgamma_mutants_total"]
        and blas_omp["single_thread_blas_ok"]
        and blas_omp["dgemm_subnormal_input_ok"]
        and blas_omp["dsyrk_subnormal_input_ok"]
        and blas_omp["dsyrk_diag_mutant_caught"]
        and blas_omp["abs_product_exact_enclosure_ok"]
        and blas_omp["abs_dsyrk_ftz_mutant_caught"]
        and blas_omp["abs_dgemm_ftz_mutant_caught"]
        and blas_omp["omp_large_clean_viols"] == 0
        and blas_omp["omp_large_frob_ok"]
        and blas_omp["omp_worker_skip_mutant_caught"]
        and ch["clean_viols"] == 0
        and ch["neg_ctrl_caught"] == ch["neg_ctrl_total"]
        and ch["nonsym_rejected"]
        and ch["env_gram_caught"]
        and ch["ro_frob_caught"]
        and hp["clean_viols"] == 0
        and hp["ro_mutants_caught"] == hp["ro_mutants_total"]
        and hp["env_mutants_caught"] == hp["env_mutants_total"]
        and hp["neg_sqrt_rejected"]
        and hp["nan_dgemm_rejected"]
        and jac["clean_viols"] == 0
        and jac["ro_mutants_caught"] == jac["ro_mutants_total"]
        and jac["env_mutants_caught"] == jac["env_mutants_total"]
        and ft["clean_viols"] == 0
        and ft["ro_mutants_caught"] == ft["ro_mutants_total"]
        and ft["env_mutants_caught"] == ft["env_mutants_total"]
        and ft["contradiction_rejected"]
    )
    out = {
        "gate": "G0_pipe_core_soundness_and_mutants",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "arb_prec_bits_std": int(ctx.prec),
        "objdump_unguarded_fma": n_fma,
        "objdump_decoded_insns": decoded_insns,
        "fma_positive_control_hits": n_fma_mut,
        "fma_positive_control_caught": fma_pos_ctrl_caught,
        "fma_hits_sample": fma_hits,
        "fma_pos_ctrl_sample": fma_mut_hits[:3],
        "ieee754_and_ftz": env_res,
        "dgemm_and_subnormal": dg,
        "production_blas_and_omp": blas_omp,
        "blas_provenance": blas_omp["blas_provenance"],
        "cholesky_spec_gram_svd": ch,
        "helpers_and_capture": hp,
        "pipe_jac_assembly": jac,
        "pipe_fartail_sector": ft,
        "elapsed_s": time.perf_counter() - t0,
        "G0_PASS": g0_pass,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n==> Gate G0 Verdict: G0_PASS={g0_pass} ({out['elapsed_s']:.2f}s) -> {os.path.basename(args.out)}", flush=True)
    if not g0_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
