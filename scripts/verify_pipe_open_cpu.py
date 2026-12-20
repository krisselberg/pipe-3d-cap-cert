#!/usr/bin/env python3
"""
End-to-End 100% Open-Source CPU Proof Driver for the
3D Circular Hagen-Poiseuille Pipe Navier-Stokes Traveling-Wave CAP
(G = <R_3, S> ~= D_3, alpha = 39/16, gamma_c = 1/2, Re_P in {2048..2304}).

Modes:
  --mode full    Full cold proof from data/*.npz and results/pipe_mode_catalog_R128.npz
                 across one (--re-p) or all five Reynolds numbers (--out-dir).
  --mode smoke   Lightweight end-to-end preflight test (< 3 min, tiny synthetic shells)
                 exercising all C99 Rump-BLAS, Cholesky, SVD, far-tail, 3D PDE residual,
                 Burnside D_3 strain, and scalar theorem kernels before full runs.
  --fast-verify  Fast verification against locked Open-CPU JSON certificates (recomputes
                 all exact Arb norms, V_G checks, complete 3D PDE residual, and full
                 134,250,496-orbit 6x Burnside D_3 strain check).

Zero `assert` statements (runs identically under `python3` and `python3 -OO`).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
import numpy as np
from flint import arb, acb, arb_mat, ctx

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pipe_poly_basis import (
    acb_to_f64_iv,
    arb_to_f64_iv,
    arb_upper_max,
    build_cyl_stokes_trial_and_Q_up,
    build_gauss_legendre_01_arb,
    build_gauss_legendre_arb,
    build_jacobi_arb_mat_cache,
    build_weighted_cheb_gram_arb,
    certify_residual_orbit_arb_witness,
    compute_bessel_j_first_zero_arb,
    compute_bessel_mode_l2_sq_lommel_arb,
    compute_cylindrical_C4_sq_arb,
    enforce_poly_degree_caps,
    eval_exact_poly_field_mk_arb,
    eval_exact_poly_field_mk_arb_fast,
    exact_m_orb,
    exact_s_ref,
    require_cond,
    validate_poly_field_npz,
    validate_stokes_catalog_npz,
)
from pipe_rump_py import PipeRumpLib, collect_build_and_blas_provenance, get_arb_fft_twiddles, iv_to_mr_arrays

DEFAULT_RE_LIST = (2048, 2112, 2176, 2240, 2304)
DEFAULT_TAU = {
    2048: 0.11452,
    2112: 0.10807,
    2176: 0.10312,
    2240: 0.09863,
    2304: 0.09418,
}
DEFAULT_PIN_C_LOC = 1238
KIND_NAMES = {0: "ax_00", 1: "ax_m0", 2: "roll_m0", 3: "sw_0k", 4: "pol_0k", 5: "mk"}

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)


def _as_f64_p(arr):
    return None if arr is None else np.ascontiguousarray(arr, dtype=np.float64).ctypes.data_as(_C_DBL_P)


def _as_i32_p(arr):
    return None if arr is None else np.ascontiguousarray(arr, dtype=np.int32).ctypes.data_as(_C_I32_P)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_load(path):
    def _no_const(tok):
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_no_const)


def _acb_to_mr_scalar(z):
    rl, rh, il, ih = acb_to_f64_iv(z)
    mr = 0.5 * (rl + rh)
    mi = 0.5 * (il + ih)
    rr = 0.0 if rl == rh else max(math.nextafter(abs(rh - mr), math.inf), math.nextafter(abs(mr - rl), math.inf))
    ri = 0.0 if il == ih else max(math.nextafter(abs(ih - mi), math.inf), math.nextafter(abs(mi - il), math.inf))
    return mr, rr, mi, ri


def _arb_to_mr_scalar(x):
    lo, hi = arb_to_f64_iv(x)
    mid = 0.5 * (lo + hi)
    rad = 0.0 if lo == hi else max(math.nextafter(abs(hi - mid), math.inf), math.nextafter(abs(mid - lo), math.inf))
    return mid, rad


def _ru_add(a, b):
    return float(arb_to_f64_iv(arb(float(a)) + arb(float(b)))[1])


def _ru_hypot2(a, b):
    return float(arb_to_f64_iv((arb(float(a)) ** 2 + arb(float(b)) ** 2).sqrt())[1])


def _ru_hypot3(a, b, c):
    return float(arb_to_f64_iv((arb(float(a)) ** 2 + arb(float(b)) ** 2 + arb(float(c)) ** 2).sqrt())[1])


def bind_pipe_rs_lib(so_path, threads=0):
    lib = ctypes.CDLL(os.path.abspath(so_path))
    lib.pipe_rs_is_mutant_build.argtypes = []
    lib.pipe_rs_is_mutant_build.restype = ctypes.c_int
    lib.pipe_rs_set_threads.argtypes = [ctypes.c_int]
    lib.pipe_rs_set_threads.restype = None
    lib.pipe_rs_check_ieee754_env.argtypes = []
    lib.pipe_rs_check_ieee754_env.restype = ctypes.c_int
    lib.pipe_rs_residual_3d_mr.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
    ]
    lib.pipe_rs_residual_3d_mr.restype = ctypes.c_int
    lib.pipe_rs_strain_d3_sylvester.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_I32_P, _C_I32_P, ctypes.c_double,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P,
    ]
    lib.pipe_rs_strain_d3_sylvester.restype = ctypes.c_int64
    require_cond(lib.pipe_rs_is_mutant_build() == 0, "Refusing mutant build in libpipe_rump_core.so!")
    require_cond(lib.pipe_rs_check_ieee754_env() == 0, "pipe_rs_check_ieee754_env failed!")
    if threads > 0:
        lib.pipe_rs_set_threads(int(threads))
    return lib


def build_half_cheb_dct_arb(N_half_cc, M_g):
    old_dps = ctx.dps
    ctx.dps = 80
    try:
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
        Tev = arb_mat(M_g, N_cc)
        Tod = arb_mat(M_g, N_cc)
        fac_base = arb(4) / arb(M)
        half = arb(1) / arb(2)
        for i in range(M_g):
            nev = 2 * i
            nod = 2 * i + 1
            dev = half if nev == 0 else arb(1)
            for j in range(N_cc):
                eta = half if j == 0 else arb(1)
                Tev[i, j] = fac_base * dev * eta * (arb(nev) * th_a[j]).cos()
                Tod[i, j] = fac_base * eta * (arb(nod) * th_a[j]).cos()
        return r_a, w_a, Tev, Tod
    finally:
        ctx.dps = max(old_dps, 80)


def _arb_mat_to_mr(mat):
    r, c = mat.nrows(), mat.ncols()
    lo = np.empty((r, c), dtype=np.float64)
    hi = np.empty((r, c), dtype=np.float64)
    for i in range(r):
        for j in range(c):
            lo[i, j], hi[i, j] = arb_to_f64_iv(mat[i, j])
    return iv_to_mr_arrays(lo, hi)


def audit_vg_and_compute_norms_arb(sol_npz, u0_npz, re_p, c_bar, c4_a, j01_a, M_g=124, N_q=128, R_c=78.0):
    ctx.dps = 100
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)

    with np.load(sol_npz, allow_pickle=False) as sol, np.load(u0_npz, allow_pickle=False) as u0:
        require_cond(float(sol["Re_P"]) == float(re_p) and float(u0["Re_P"]) == float(re_p), "Re_P NPZ mismatch")
        require_cond(float(sol["c_bar"]) == float(c_bar) and float(u0["c_bar"]) == float(c_bar), "c_bar NPZ mismatch")
        pf_sol = validate_poly_field_npz(sol, tag=os.path.basename(sol_npz))
        pf_u0 = validate_poly_field_npz(u0, tag=os.path.basename(u0_npz))
    enforce_poly_degree_caps(pf_sol, pf_u0, n_q_res=176, max_deg_sol=171, max_deg_u0=133)

    # 1. V_G exact boundary & divergence check on ALL canonical orbits
    r_test = [arb(1), arb(1) / arb(3), arb(2) / arb(3), arb(1) / arb(100), arb(0)]
    r2_test = [r * r for r in r_test]
    x_test = [arb(2) * r2 - arb(1) for r2 in r2_test]
    max_bc, max_div = 0.0, 0.0
    for pf, tag in ((pf_sol, "u_bar"), (pf_u0, "u_0")):
        m_a, k_a, nb_a = pf["mk_m"], pf["mk_k"], pf["mk_nb"]
        cr_f, ci_f = pf["coeffs_re"], pf["coeffs_im"]
        require_cond(bool(np.all(m_a % 3 == 0)), f"Non-G azimuthal harmonic in {tag}")
        if np.any(k_a == 0):
            require_cond(float(np.max(np.abs(ci_f[k_a == 0]))) == 0.0, f"Nonzero imag coeff on k=0 in {tag}")
        max_b = {}
        for oi in range(len(m_a)):
            m_i, k_i, nb_i = int(m_a[oi]), int(k_a[oi]), int(nb_a[oi])
            nr_i = nb_i if m_i == 0 else (nb_i // 2 if k_i == 0 else (nb_i + 1) // 2)
            b_i = max(0, m_i - 1)
            max_b[b_i] = max(max_b.get(b_i, 0), nr_i + 2)
        jm = build_jacobi_arb_mat_cache(x_test, max_b)
        for oi in range(len(m_a)):
            m_i, k_i, nb_i = int(m_a[oi]), int(k_a[oi]), int(nb_a[oi])
            ev = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, cr_f[oi, :nb_i], ci_f[oi, :nb_i], r_test, r2_test, jm)
            max_bc = max(max_bc, float(abs(ev["up"][0]).upper()), float(abs(ev["um"][0]).upper()), float(abs(ev["uz"][0]).upper()))
            kap = arb(k_i) * alpha_a
            for q in (1, 2, 3):
                dv = (
                    half * (ev["dup"][q] + acb(arb(m_i + 1)) * ev["up_over_r"][q])
                    + half * (ev["dum"][q] - acb(arb(m_i - 1)) * ev["um_over_r"][q])
                    + acb(arb(0), kap) * ev["uz"][q]
                )
                max_div = max(max_div, float(abs(dv).upper()))
    require_cond(max_bc < 1e-50 and max_div < 1e-50, f"V_G check failed: bc={max_bc}, div={max_div}")

    # 2. Exact GL-176 zero-quadrature-error norms, eps_dL_aug, c_far_ub, U_bulk
    N_q_norm = 176
    x_a, w_a = build_gauss_legendre_arb(N_q_norm)
    w_mu_a = [wq * half for wq in w_a]
    r2_a = [(xq + arb(1)) * half for xq in x_a]
    r_a = [r2q.sqrt() for r2q in r2_a]
    bar_map = {(int(pf_sol["mk_m"][i]), int(pf_sol["mk_k"][i])): (pf_sol["coeffs_re"][i, : int(pf_sol["mk_nb"][i])], pf_sol["coeffs_im"][i, : int(pf_sol["mk_nb"][i])]) for i in range(len(pf_sol["mk_m"]))}
    u0_map = {(int(pf_u0["mk_m"][i]), int(pf_u0["mk_k"][i])): (pf_u0["coeffs_re"][i, : int(pf_u0["mk_nb"][i])], pf_u0["coeffs_im"][i, : int(pf_u0["mk_nb"][i])]) for i in range(len(pf_u0["mk_m"]))}
    all_mks = sorted(set(bar_map.keys()) | set(u0_map.keys()))
    max_b_nr = {}
    for m_i, k_i in all_mks:
        b = max(0, m_i - 1)
        for mp in (bar_map, u0_map):
            if (m_i, k_i) in mp:
                nb = len(mp[(m_i, k_i)][0])
                nr = nb if m_i == 0 else (nb // 2 if k_i == 0 else (nb + 1) // 2)
                max_b_nr[b] = max(max_b_nr.get(b, 0), nr + 2)
    jac_mats = build_jacobi_arb_mat_cache(x_a, max_b_nr)

    u_v2 = arb(0)
    u_ax2 = arb(0)
    u_az2 = arb(0)
    u01_v2 = arb(0)
    u30_v2 = arb(0)
    diff_v2 = arb(0)
    lap_dz_u0_sq = arb(0)
    mean_uz_00 = arb(0)
    for m_i, k_i in all_mks:
        ev_b = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, *bar_map[(m_i, k_i)], r_a, r2_a, jac_mats) if (m_i, k_i) in bar_map else None
        ev_0 = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, *u0_map[(m_i, k_i)], r_a, r2_a, jac_mats) if (m_i, k_i) in u0_map else None
        morb = arb(1 if (m_i == 0 and k_i == 0) else (2 if (m_i == 0 or k_i == 0) else 4))
        sb = arb(0)
        sd = arb(0)
        sl0 = arb(0)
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
        vb = morb * sb
        u_v2 = u_v2 + vb
        if k_i >= 1:
            u_ax2 = u_ax2 + vb
        if m_i >= 1:
            u_az2 = u_az2 + vb
        if m_i == 0 and k_i == 1:
            u01_v2 = u01_v2 + vb
        if m_i == 3 and k_i == 0:
            u30_v2 = u30_v2 + vb
        diff_v2 = diff_v2 + morb * sd
        if ev_0 is not None and k_i >= 1:
            lap_dz_u0_sq = lap_dz_u0_sq + morb * ((arb(k_i) * alpha_a) ** 2) * sl0

    gc_a = arb(1) / arb(2)
    aug_c_a = ((arb(2) * c4_a) ** 2 + (arb(1) / (gc_a * j01_a)) ** 2).sqrt()
    diff_v_a = diff_v2.sqrt()
    eps_dL_aug_a = arb(re_p) * aug_c_a * diff_v_a
    c_far_ub_a = (arb(re_p) / (gc_a * (arb(96) ** 3))) * lap_dz_u0_sq.sqrt()
    u_bulk_bar_a = half + mean_uz_00

    # 3. Pre-certification Bernstein ellipse bounds (Lemma 4.2 quad_err & Lemma 5.2 delta_bessel_V)
    N_ch = 136
    M_half = N_ch // 2
    pi_a = arb.pi()
    r_pos = [arb(1) if q == 0 else (arb(0) if q == M_half else (pi_a * arb(q) / arb(N_ch)).cos()) for q in range(M_half + 1)]
    r2_pos = [r * r for r in r_pos]
    x_pos = [arb(2) * r2 - arb(1) for r2 in r2_pos]
    C_mat = {}
    C_ns = {}
    for parity in (0, 1):
        ns = list(range(parity, N_ch + 1, 2))
        C_ns[parity] = ns
        Mp = arb_mat(len(ns), M_half + 1)
        for ri, n in enumerate(ns):
            fac = (arb(1) if (n == 0 or n == N_ch) else arb(2)) / arb(N_ch)
            for q in range(M_half + 1):
                wq = half if (q == 0 or q == M_half) else arb(1)
                Mp[ri, q] = fac * arb(2) * wq * (pi_a * arb(n * q) / arb(N_ch)).cos()
        C_mat[parity] = Mp
    max_b_ch = {}
    for oi in range(len(pf_u0["mk_m"])):
        m_i, k_i, nb_i = int(pf_u0["mk_m"][oi]), int(pf_u0["mk_k"][oi]), int(pf_u0["mk_nb"][oi])
        nr_i = nb_i if m_i == 0 else (nb_i // 2 if k_i == 0 else (nb_i + 1) // 2)
        b_i = max(0, m_i - 1)
        max_b_ch[b_i] = max(max_b_ch.get(b_i, 0), nr_i + 2)
    jm_ch = build_jacobi_arb_mat_cache(x_pos, max_b_ch)
    c_vel = [arb(0)] * (N_ch + 1)
    c_grd = [arb(0)] * (N_ch + 1)
    c_vel[0] = c_vel[0] + abs(half - arb(c_bar))
    c_vel[2] = c_vel[2] + half
    c_grd[1] = c_grd[1] + arb(2)

    def _add_cheb_l1(vals_pos, parity, dst, w_mult):
        vr = arb_mat([[v.real] for v in vals_pos])
        vi = arb_mat([[v.imag] for v in vals_pos])
        sr = C_mat[parity] * vr
        si = C_mat[parity] * vi
        for ri, n in enumerate(C_ns[parity]):
            dst[n] = dst[n] + w_mult * abs(acb(sr[ri, 0], si[ri, 0]))

    i_u = acb(arb(0), arb(1))
    for oi in range(len(pf_u0["mk_m"])):
        m_i, k_i, nb_i = int(pf_u0["mk_m"][oi]), int(pf_u0["mk_k"][oi]), int(pf_u0["mk_nb"][oi])
        ev = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, pf_u0["coeffs_re"][oi, :nb_i], pf_u0["coeffs_im"][oi, :nb_i], r_pos, r2_pos, jm_ch)
        morb = arb(1 if (m_i == 0 and k_i == 0) else (2 if (m_i == 0 or k_i == 0) else 4))
        p_pm, p_z = (abs(m_i) + 1) % 2, abs(m_i) % 2
        p_dpm, p_dz = abs(m_i) % 2, (abs(m_i) + 1) % 2
        _add_cheb_l1(ev["up"], p_pm, c_vel, morb)
        _add_cheb_l1(ev["um"], p_pm, c_vel, morb)
        _add_cheb_l1(ev["uz"], p_z, c_vel, morb)
        kap_a = arb(k_i) * alpha_a
        _add_cheb_l1(ev["dup"], p_dpm, c_grd, morb)
        _add_cheb_l1([i_u * acb(arb(m_i + 1)) * v for v in ev["up_over_r"]], p_dpm, c_grd, morb)
        _add_cheb_l1([i_u * acb(kap_a) * v for v in ev["up"]], p_pm, c_grd, morb)
        _add_cheb_l1(ev["dum"], p_dpm, c_grd, morb)
        _add_cheb_l1([i_u * acb(arb(m_i - 1)) * v for v in ev["um_over_r"]], p_dpm, c_grd, morb)
        _add_cheb_l1([i_u * acb(kap_a) * v for v in ev["um"]], p_pm, c_grd, morb)
        _add_cheb_l1(ev["duz"], p_dz, c_grd, morb)
        _add_cheb_l1([i_u * acb(arb(m_i)) * v for v in ev["uz_over_r"]], p_dz, c_grd, morb)
        _add_cheb_l1([i_u * acb(kap_a) * v for v in ev["uz"]], p_z, c_grd, morb)

    A_c = arb("0.801")
    R_c_a = arb(R_c)
    R_ext_a = arb(128)
    best_q = None
    for r10 in range(21, 28):
        rho_gl = arb(r10) / arb(10)
        a_el = (rho_gl + arb(1)) ** 2 / (arb(4) * rho_gl)
        rho_r = a_el + (a_el * a_el - arb(1)).sqrt()
        im_m = (rho_gl - arb(1) / rho_gl) / arb(4)
        require_cond(bool((a_el.log() ** 2 + (a_el - arb(1)) ** 2).sqrt() < im_m), "quad ellipse cond failed")
        mv = sum(c_vel[n] * (rho_r ** n) for n in range(len(c_vel)))
        mg = sum(c_grd[n] * (rho_r ** n) for n in range(len(c_grd)))
        pref = arb(64) / (arb(15) * (arb(1) - rho_gl ** (-2)) * (rho_gl ** (2 * N_q)))
        qb = pref * arb(16) * arb(re_p) * (arb(2) * a_el) * (a_el * a_el * A_c * A_c) * (R_c_a * mv + mg) * (im_m * (R_c_a + R_ext_a)).exp()
        if best_q is None or bool(qb.upper() < best_q.upper()):
            best_q = qb

    best_db = None
    for r100 in range(155, 195, 5):
        rho_b = arb(r100) / arb(100)
        a_b = (rho_b + arb(1) / rho_b) / arb(2)
        im_b = (rho_b - arb(1) / rho_b) / arb(2)
        require_cond(bool((a_b.log() ** 2 + (a_b - arb(1)) ** 2).sqrt() < im_b), "bessel ellipse cond failed")
        mv = sum(c_vel[n] * (rho_b ** n) for n in range(len(c_vel)))
        mg = sum(c_grd[n] * (rho_b ** n) for n in range(len(c_grd)))
        mf = arb(6) * arb(re_p) * a_b * A_c * (R_c_a * mv + mg) * (im_b * R_c_a).exp()
        tail_sup = (arb(2) * mf * (arb(1) + rho_b ** (-7))) / ((rho_b - arb(1)) * (rho_b ** (2 * M_g - 1)))
        dbb = arb(2) * arb(3).sqrt() * tail_sup / j01_a
        if best_db is None or bool(dbb.upper() < best_db.upper()):
            best_db = dbb

    return {
        "max_bc_r1_arb": max_bc,
        "max_div_arb": max_div,
        "u_V_lo": arb_to_f64_iv(u_v2.sqrt())[0],
        "u_ax_lo": arb_to_f64_iv(u_ax2.sqrt())[0],
        "u_az_lo": arb_to_f64_iv(u_az2.sqrt())[0],
        "u_01_V_lo": arb_to_f64_iv(u01_v2.sqrt())[0],
        "u_30_V_lo": arb_to_f64_iv(u30_v2.sqrt())[0],
        "diff_V_hi": arb_to_f64_iv(diff_v_a)[1],
        "eps_dL_aug_a": eps_dL_aug_a,
        "eps_dL_aug_hi": arb_to_f64_iv(eps_dL_aug_a)[1],
        "c_far_ub_a": c_far_ub_a,
        "c_far_ub_hi": arb_to_f64_iv(c_far_ub_a)[1],
        "U_bulk_bar_a": u_bulk_bar_a,
        "quad_err_entry_a": best_q,
        "quad_err_entry_hi": arb_to_f64_iv(best_q)[1],
        "delta_bessel_V_a": best_db,
        "delta_bessel_V_hi": arb_to_f64_iv(best_db)[1],
    }


def _eval_res_orbit_chunk(args_chunk):
    (items, cr_all, ci_all, m_all, k_all, nb_all, N_q_res, c_bar) = args_chunk
    ctx.dps = 80
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)
    x_a, _ = build_gauss_legendre_arb(N_q_res)
    r2_a = [(xq + arb(1)) * half for xq in x_a]
    r_a = [r2q.sqrt() for r2q in r2_a]
    max_b = {}
    for oi in items:
        m_i, k_i, nb_i = int(m_all[oi]), int(k_all[oi]), int(nb_all[oi])
        nr = nb_i if m_i == 0 else (nb_i // 2 if k_i == 0 else (nb_i + 1) // 2)
        b = max(0, m_i - 1)
        max_b[b] = max(max_b.get(b, 0), nr + 2)
    jm = build_jacobi_arb_mat_cache(x_a, max_b)

    out_entries = []
    for oi in items:
        m_i, k_i, nb_i = int(m_all[oi]), int(k_all[oi]), int(nb_all[oi])
        ev = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, cr_all[oi, :nb_i], ci_all[oi, :nb_i], r_a, r2_a, jm)
        s_ref = arb(1 if (k_i % 2 == 0) else -1)
        orbs = [(m_i, k_i, False, False, arb(1))]
        if m_i > 0:
            orbs.append((-m_i, k_i, True, False, s_ref))
        if k_i > 0:
            orbs.append((-m_i, -k_i, True, True, arb(1)))
        if m_i > 0 and k_i > 0:
            orbs.append((m_i, -k_i, False, True, s_ref))
        for sm, sk, swp, dc, sg in orbs:
            kap_s = arb(sk) * alpha_a
            packed = np.zeros((12, 4, N_q_res), dtype=np.float64)
            for q in range(N_q_res):
                def xf(a):
                    return (a.conjugate() if dc else a) * acb(sg)

                vp = xf(ev["um"][q] if swp else ev["up"][q])
                vm = xf(ev["up"][q] if swp else ev["um"][q])
                vz = xf(ev["uz"][q])
                dvp = xf(ev["dum"][q] if swp else ev["dup"][q])
                dvz = xf(ev["duz"][q])
                vpor = xf(ev["um_over_r"][q] if swp else ev["up_over_r"][q])
                vzor = xf(ev["uz_over_r"][q])
                lp = xf(ev["lap_m"][q] if swp else ev["lap_p"][q])
                lm = xf(ev["lap_p"][q] if swp else ev["lap_m"][q])
                lz = xf(ev["lap_z"][q])
                rq = r_a[q]
                vr = (vp + vm) * acb(half)
                vth = (vp - vm) * acb(arb(0), -half)
                ueff = vz + (acb(arb(1) - rq * rq - arb(c_bar)) if (sm == 0 and sk == 0) else acb(0))
                druz = dvz + (acb(arb(-2) * rq) if (sm == 0 and sk == 0) else acb(0))
                vals = [
                    vr, vth, ueff,
                    dvp, acb(arb(0), arb(sm + 1)) * vpor, acb(arb(0), kap_s) * vp,
                    druz, acb(arb(0), arb(sm)) * vzor, acb(arb(0), kap_s) * vz,
                    -lp, -lm, -lz,
                ]
                for fi, zv in enumerate(vals):
                    mr, rr, mi, ri = _acb_to_mr_scalar(zv)
                    packed[fi, 0, q] = mr
                    packed[fi, 1, q] = rr
                    packed[fi, 2, q] = mi
                    packed[fi, 3, q] = ri
            out_entries.append((sm, sk, packed))
    return out_entries


def _witness_orbit_chunk(args_chunk):
    (wit_tasks, j01_lo_f, N_q_res) = args_chunk
    ctx.dps = 80
    x_a, w_a = build_gauss_legendre_arb(N_q_res)
    half = arb(1) / arb(2)
    r_fp = np.array([float(((xq + arb(1)) * half).sqrt().mid()) for xq in x_a], dtype=np.float64)
    w_mu_fp = np.array([float((wq * half).mid()) for wq in w_a], dtype=np.float64)
    res = []
    for idx_o, m, k, n_tr, p_rl, p_rh, p_il, p_ih, m_rl, m_rh, m_il, m_ih, z_rl, z_rh, z_il, z_ih in wit_tasks:
        ew, _ = certify_residual_orbit_arb_witness(
            m, k, 39, 16, j01_lo_f, n_tr, x_a, w_a, r_fp, w_mu_fp,
            p_rl, p_rh, p_il, p_ih, m_rl, m_rh, m_il, m_ih, z_rl, z_rh, z_il, z_ih, witness=None,
        )
        res.append((idx_o, ew))
    return res


def compute_full_pde_residual_open_cpu(lib_rs, sol_npz_path, re_p, c_bar, j01_a, workers=4, N_q_res=176, witness_thresh=1e-22, max_witness_orbits=None, ntr_cap=92):
    t0 = time.perf_counter()
    ctx.dps = 80
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)
    with np.load(sol_npz_path, allow_pickle=False) as sol:
        pf = validate_poly_field_npz(sol, tag=os.path.basename(sol_npz_path))
    mk_m, mk_k, mk_nb = pf["mk_m"], pf["mk_k"], pf["mk_nb"]
    cr, ci = pf["coeffs_re"], pf["coeffs_im"]
    res_sq_deg_s = max(pf["max_deg_r_lap"], max(pf["max_deg_r_u"], 2) + max(pf["max_deg_r_grad"], 1))
    require_cond(res_sq_deg_s <= 2 * N_q_res - 1, f"Residual degree {res_sq_deg_s} > {2 * N_q_res - 1}")

    m_max = int(np.max(mk_m))
    k_max = int(np.max(mk_k))
    Nth_r = 1 << int(math.ceil(math.log2(max(32, 2 * (2 * m_max // 3) + 4))))
    Nz_r = 1 << int(math.ceil(math.log2(max(32, 2 * (2 * k_max) + 4))))
    nth_half = min(Nth_r // 2, 2 * (m_max // 3) + 1)
    nz_half = min(Nz_r // 2, 2 * k_max + 1)

    n_w = max(1, min(int(workers), len(mk_m)))
    idxs = list(range(len(mk_m)))
    csz = (len(idxs) + n_w - 1) // n_w
    tasks = [(idxs[j : j + csz], cr, ci, mk_m, mk_k, mk_nb, N_q_res, c_bar) for j in range(0, len(idxs), csz)]
    if n_w > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            orb_chunks = list(ex.map(_eval_res_orbit_chunk, tasks))
    else:
        orb_chunks = [_eval_res_orbit_chunk(tasks[0])]

    sp_mr = np.zeros((12, Nth_r, Nz_r, N_q_res), dtype=np.float64)
    sp_rr = np.zeros_like(sp_mr)
    sp_mi = np.zeros_like(sp_mr)
    sp_ri = np.zeros_like(sp_mr)
    for chunk in orb_chunks:
        for sm, sk, packed in chunk:
            im = (sm // 3) % Nth_r
            ik = sk % Nz_r
            sp_mr[:, im, ik, :] = packed[:, 0, :]
            sp_rr[:, im, ik, :] = packed[:, 1, :]
            sp_mi[:, im, ik, :] = packed[:, 2, :]
            sp_ri[:, im, ik, :] = packed[:, 3, :]

    _, w_gl_a = build_gauss_legendre_arb(N_q_res)
    w_mu_hi = np.array([arb_to_f64_iv(wq * half)[1] for wq in w_gl_a], dtype=np.float64)
    j01_lo_f = arb_to_f64_iv(j01_a)[0]

    orb_m, orb_k, orb_im, orb_ik, orb_morb, orb_invlam = [], [], [], [], [], []
    for mt in range(nth_half):
        m = 3 * mt
        for k in range(nz_half):
            orb_m.append(m)
            orb_k.append(k)
            orb_im.append(mt)
            orb_ik.append(k)
            orb_morb.append(1.0 if (m == 0 and k == 0) else (2.0 if (m == 0 or k == 0) else 4.0))
            j_lb = j01_a if m <= 1 else arb(m - 1)
            lam_lb = (arb(k) * alpha_a) ** 2 + j_lb * j_lb
            orb_invlam.append(arb_to_f64_iv(arb(1) / lam_lb)[1])
    n_orbs = len(orb_m)
    orb_im_a = np.array(orb_im, dtype=np.int32)
    orb_ik_a = np.array(orb_ik, dtype=np.int32)
    orb_morb_a = np.array(orb_morb, dtype=np.float64)
    orb_invlam_a = np.array(orb_invlam, dtype=np.float64)

    twth = get_arb_fft_twiddles(Nth_r, +1)
    twz = get_arb_fft_twiddles(Nz_r, +1)
    res_mr = np.empty((3, Nth_r, Nz_r, N_q_res), dtype=np.float64)
    res_rr = np.empty_like(res_mr)
    res_mi = np.empty_like(res_mr)
    res_ri = np.empty_like(res_mr)
    E_orb = np.empty(n_orbs, dtype=np.float64)

    rc = lib_rs.pipe_rs_residual_3d_mr(
        Nth_r, Nz_r, N_q_res, float(re_p), nth_half, nz_half,
        _as_f64_p(twth[0]), _as_f64_p(twth[1]), _as_f64_p(twth[2]), _as_f64_p(twth[3]),
        _as_f64_p(twz[0]), _as_f64_p(twz[1]), _as_f64_p(twz[2]), _as_f64_p(twz[3]),
        _as_f64_p(sp_mr), _as_f64_p(sp_rr), _as_f64_p(sp_mi), _as_f64_p(sp_ri),
        _as_f64_p(w_mu_hi), n_orbs,
        _as_i32_p(orb_im_a), _as_i32_p(orb_ik_a), _as_f64_p(orb_morb_a), _as_f64_p(orb_invlam_a),
        _as_f64_p(res_mr), _as_f64_p(res_rr), _as_f64_p(res_mi), _as_f64_p(res_ri),
        _as_f64_p(E_orb),
    )
    require_cond(rc == 0, f"pipe_rs_residual_3d_mr failed rc={rc}")
    del sp_mr, sp_rr, sp_mi, sp_ri

    def _mr_iv(m_arr, r_arr):
        return np.nextafter(m_arr - r_arr, -np.inf), np.nextafter(m_arr + r_arr, np.inf)

    wit_list = []
    for idx_o in range(n_orbs):
        if float(E_orb[idx_o]) > float(witness_thresh):
            m_o, k_o = orb_m[idx_o], orb_k[idx_o]
            im_o, ik_o = orb_im[idx_o], orb_ik[idx_o]
            n_tr = max(20, min(int(ntr_cap), (184 - m_o) // 2))
            p_rl, p_rh = _mr_iv(res_mr[0, im_o, ik_o], res_rr[0, im_o, ik_o])
            p_il, p_ih = _mr_iv(res_mi[0, im_o, ik_o], res_ri[0, im_o, ik_o])
            m_rl, m_rh = _mr_iv(res_mr[1, im_o, ik_o], res_rr[1, im_o, ik_o])
            m_il, m_ih = _mr_iv(res_mi[1, im_o, ik_o], res_ri[1, im_o, ik_o])
            z_rl, z_rh = _mr_iv(res_mr[2, im_o, ik_o], res_rr[2, im_o, ik_o])
            z_il, z_ih = _mr_iv(res_mi[2, im_o, ik_o], res_ri[2, im_o, ik_o])
            wit_list.append((idx_o, m_o, k_o, n_tr, p_rl, p_rh, p_il, p_ih, m_rl, m_rh, m_il, m_ih, z_rl, z_rh, z_il, z_ih))
    if max_witness_orbits is not None and len(wit_list) > int(max_witness_orbits):
        wit_list.sort(key=lambda t: float(E_orb[t[0]]), reverse=True)
        wit_list = wit_list[: int(max_witness_orbits)]

    n_wit_used = 0
    if wit_list:
        nw_w = max(1, min(int(workers), len(wit_list)))
        wsz = (len(wit_list) + nw_w - 1) // nw_w
        wchunks = [(wit_list[j : j + wsz], j01_lo_f, N_q_res) for j in range(0, len(wit_list), wsz)]
        if nw_w > 1 and len(wchunks) > 1:
            with ProcessPoolExecutor(max_workers=nw_w) as ex:
                wres_all = list(ex.map(_witness_orbit_chunk, wchunks))
        else:
            wres_all = [_witness_orbit_chunk(wchunks[0])]
        for chunk_r in wres_all:
            for idx_o, ew in chunk_r:
                if ew < E_orb[idx_o]:
                    E_orb[idx_o] = ew
                    n_wit_used += 1

    tot_sq = arb(0)
    for ev_v in E_orb:
        tot_sq = tot_sq + arb(float(ev_v))
    res_a = tot_sq.sqrt()
    res_hi = arb_to_f64_iv(res_a)[1]
    return {
        "res_Vstar_a": res_a,
        "res_Vstar_hi": res_hi,
        "total_orbits": n_orbs,
        "witness_orbits": n_wit_used,
        "poincare_orbits": n_orbs - n_wit_used,
        "grid": [Nth_r, Nz_r, N_q_res],
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def compute_peano_eps_s_lip_arb(u0_npz_path, N_r=4096, N_phi=256, N_z=256):
    ctx.dps = 100
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)
    N_ch = 136
    M_half = N_ch // 2
    pi_a = arb.pi()
    r_pos = [arb(1) if q == 0 else (arb(0) if q == M_half else (pi_a * arb(q) / arb(N_ch)).cos()) for q in range(M_half + 1)]
    r2_pos = [r * r for r in r_pos]
    x_pos = [arb(2) * r2 - arb(1) for r2 in r2_pos]

    with np.load(u0_npz_path, allow_pickle=False) as u0:
        pf = validate_poly_field_npz(u0, tag=os.path.basename(u0_npz_path))
    mk_m, mk_k, mk_nb = pf["mk_m"], pf["mk_k"], pf["mk_nb"]
    cr, ci = pf["coeffs_re"], pf["coeffs_im"]

    C_mat = {}
    C_ns = {}
    for parity in (0, 1):
        ns = list(range(parity, N_ch + 1, 2))
        C_ns[parity] = ns
        Mp = arb_mat(len(ns), M_half + 1)
        for ri, n in enumerate(ns):
            fac = (arb(1) if (n == 0 or n == N_ch) else arb(2)) / arb(N_ch)
            for q in range(M_half + 1):
                wq = half if (q == 0 or q == M_half) else arb(1)
                Mp[ri, q] = fac * arb(2) * wq * (pi_a * arb(n * q) / arb(N_ch)).cos()
        C_mat[parity] = Mp

    max_b = {}
    for oi in range(len(mk_m)):
        m_i, k_i, nb_i = int(mk_m[oi]), int(mk_k[oi]), int(mk_nb[oi])
        nr = nb_i if m_i == 0 else (nb_i // 2 if k_i == 0 else (nb_i + 1) // 2)
        b_i = max(0, m_i - 1)
        max_b[b_i] = max(max_b.get(b_i, 0), nr + 2)
    jm = build_jacobi_arb_mat_cache(x_pos, max_b)

    dr_arr = [arb(0)] * 6
    dth_arr = [arb(0)] * 6
    dz_arr = [arb(0)] * 6
    i_u = acb(arb(0), arb(1))

    for oi in range(len(mk_m)):
        m_i, k_i, nb_i = int(mk_m[oi]), int(mk_k[oi]), int(mk_nb[oi])
        ev = eval_exact_poly_field_mk_arb_fast(m_i, k_i, alpha_a, cr[oi, :nb_i], ci[oi, :nb_i], r_pos, r2_pos, jm)
        s_ref = arb(1 if (k_i % 2 == 0) else -1)
        orbs = [(m_i, k_i, False, False, arb(1))]
        if m_i > 0:
            orbs.append((-m_i, k_i, True, False, s_ref))
        if k_i > 0:
            orbs.append((-m_i, -k_i, True, True, arb(1)))
        if m_i > 0 and k_i > 0:
            orbs.append((m_i, -k_i, False, True, s_ref))

        p_pm = (abs(m_i) + 1) % 2
        p_z = abs(m_i) % 2
        p_dpm = abs(m_i) % 2
        p_dz = (abs(m_i) + 1) % 2
        parities = [p_dpm, p_dpm, p_pm, p_dz, p_dz, p_z]

        for sm, sk, swp, dc, sg in orbs:
            kap_s = arb(sk) * alpha_a
            sm2 = arb(sm * sm)
            kz2 = kap_s * kap_s
            def xf(a):
                return (a.conjugate() if dc else a) * acb(sg)
            b_lists = [
                [xf(ev["dum"][q] if swp else ev["dup"][q]) for q in range(M_half + 1)],
                [i_u * acb(arb(sm + 1)) * xf(ev["um_over_r"][q] if swp else ev["up_over_r"][q]) for q in range(M_half + 1)],
                [i_u * acb(kap_s) * xf(ev["um"][q] if swp else ev["up"][q]) for q in range(M_half + 1)],
                [xf(ev["duz"][q]) for q in range(M_half + 1)],
                [i_u * acb(arb(sm)) * xf(ev["uz_over_r"][q]) for q in range(M_half + 1)],
                [i_u * acb(kap_s) * xf(ev["uz"][q]) for q in range(M_half + 1)],
            ]
            for bi in range(6):
                par = parities[bi]
                vals = b_lists[bi]
                vr = arb_mat([[v.real] for v in vals])
                vi = arb_mat([[v.imag] for v in vals])
                sr = C_mat[par] * vr
                si = C_mat[par] * vi
                for ri, n in enumerate(C_ns[par]):
                    mag = abs(acb(sr[ri, 0], si[ri, 0]))
                    n2 = arb(n * n)
                    dr_arr[bi] = dr_arr[bi] + mag * (n2 * (n2 - arb(1)) / arb(3))
                    dth_arr[bi] = dth_arr[bi] + mag * sm2
                    dz_arr[bi] = dz_arr[bi] + mag * kz2

    nr2 = sum(v * v for v in dr_arr).sqrt()
    nt2 = sum(v * v for v in dth_arr).sqrt()
    nz2 = sum(v * v for v in dz_arr).sqrt()
    h_r = arb(1) / arb(N_r)
    h_th = (arb(2) * pi_a) / arb(3 * N_phi)
    Lz_a = (arb(2) * pi_a) / alpha_a
    h_z = Lz_a / arb(N_z)
    eps_lip_a = (h_r * h_r * nr2 + h_th * h_th * nt2 + h_z * h_z * nz2) / arb(8)
    return eps_lip_a, arb_to_f64_iv(eps_lip_a)[1]


def _eval_strain_b_chunk(args_chunk):
    (r_vals, cr, ci, mk_m, mk_k, mk_nb) = args_chunk
    ctx.dps = 80
    alpha_a = arb(39) / arb(16)
    r_a = [arb(rv) for rv in r_vals]
    r_cnt = len(r_a)

    mode_pairs = []
    b_rm_cols, b_rr_cols, b_im_cols, b_ir_cols = [], [], [], []
    for oi in range(len(mk_m)):
        m_i, k_i, nb_i = int(mk_m[oi]), int(mk_k[oi]), int(mk_nb[oi])
        ev = eval_exact_poly_field_mk_arb(m_i, k_i, alpha_a, cr[oi, :nb_i], ci[oi, :nb_i], r_a)
        s_ref = arb(1 if (k_i % 2 == 0) else -1)
        orbs = [(m_i, k_i, False, False, arb(1))]
        if m_i > 0:
            orbs.append((-m_i, k_i, True, False, s_ref))
        if k_i > 0:
            orbs.append((-m_i, -k_i, True, True, arb(1)))
        if m_i > 0 and k_i > 0:
            orbs.append((m_i, -k_i, False, True, s_ref))
        for sm, sk, swp, dc, sg in orbs:
            mode_pairs.append((sm, sk))
            kap_s = arb(sk) * alpha_a
            cm = np.empty((r_cnt, 6), dtype=np.float64)
            crr = np.empty((r_cnt, 6), dtype=np.float64)
            cim = np.empty((r_cnt, 6), dtype=np.float64)
            cir = np.empty((r_cnt, 6), dtype=np.float64)
            for q in range(r_cnt):
                def xf(a):
                    return (a.conjugate() if dc else a) * acb(sg)
                vp = xf(ev["um"][q] if swp else ev["up"][q])
                vz = xf(ev["uz"][q])
                dvp = xf(ev["dum"][q] if swp else ev["dup"][q])
                dvz = xf(ev["duz"][q])
                vpor = xf(ev["um_over_r"][q] if swp else ev["up_over_r"][q])
                vzor = xf(ev["uz_over_r"][q])
                druz = dvz + (acb(arb(-2) * r_a[q]) if (sm == 0 and sk == 0) else acb(0))
                b6 = [
                    dvp,
                    acb(arb(0), arb(sm + 1)) * vpor,
                    acb(arb(0), kap_s) * vp,
                    druz,
                    acb(arb(0), arb(sm)) * vzor,
                    acb(arb(0), kap_s) * vz,
                ]
                for ci_b in range(6):
                    mr, rr, mi, ri = _acb_to_mr_scalar(b6[ci_b])
                    cm[q, ci_b] = mr
                    crr[q, ci_b] = rr
                    cim[q, ci_b] = mi
                    cir[q, ci_b] = ri
            b_rm_cols.append(cm)
            b_rr_cols.append(crr)
            b_im_cols.append(cim)
            b_ir_cols.append(cir)

    b_rm = np.ascontiguousarray(np.stack(b_rm_cols, axis=2), dtype=np.float64)
    b_rr = np.ascontiguousarray(np.stack(b_rr_cols, axis=2), dtype=np.float64)
    b_im = np.ascontiguousarray(np.stack(b_im_cols, axis=2), dtype=np.float64)
    b_ir = np.ascontiguousarray(np.stack(b_ir_cols, axis=2), dtype=np.float64)
    mode_im = np.array([sm // 3 for (sm, _) in mode_pairs], dtype=np.int32)
    mode_ik = np.array([sk for (_, sk) in mode_pairs], dtype=np.int32)
    return mode_im, mode_ik, b_rm, b_rr, b_im, b_ir


def _estimate_strain_peak_fp64(batches, mode_im, mode_ik, N_phi, N_z):
    im_w = mode_im % N_phi
    ik_w = mode_ik % N_z
    n_modes = len(mode_im)
    s_peak = 0.0
    half_nz = N_z // 2
    for _im, _ik, b_rm, _brr, b_im, _bir in batches:
        rc = b_rm.shape[0]
        spec = np.zeros((rc, 6, N_phi, N_z), dtype=np.complex128)
        for q in range(rc):
            spec[q, :, im_w, ik_w] = (b_rm[q] + 1j * b_im[q]).T
        phys = np.fft.ifft2(spec, axes=(-2, -1)) * float(N_phi * N_z)
        ph = phys[:, :, :, :half_nz]
        s00 = ph[:, 0].real
        s11 = ph[:, 1].imag
        s22 = ph[:, 5].real
        s01 = 0.5 * (ph[:, 0].imag + ph[:, 1].real)
        s02 = 0.5 * (ph[:, 3].real + ph[:, 2].real)
        s12 = 0.5 * (ph[:, 4].real + ph[:, 2].imag)
        M = np.empty((rc, N_phi, half_nz, 3, 3), dtype=np.float64)
        M[..., 0, 0] = s00
        M[..., 1, 1] = s11
        M[..., 2, 2] = s22
        M[..., 0, 1] = M[..., 1, 0] = s01
        M[..., 0, 2] = M[..., 2, 0] = s02
        M[..., 1, 2] = M[..., 2, 1] = s12
        eigs = np.linalg.eigvalsh(M)
        s_peak = max(s_peak, float(-np.min(eigs[..., 0])))
    return s_peak


def certify_burnside_strain_open_cpu(lib_rs, u0_npz_path, workers=4, N_r=4096, N_phi=256, N_z=256, known_s_grid=None):
    t0 = time.perf_counter()
    with np.load(u0_npz_path, allow_pickle=False) as u0:
        pf = validate_poly_field_npz(u0, tag=os.path.basename(u0_npz_path))
    mk_m, mk_k, mk_nb = pf["mk_m"], pf["mk_k"], pf["mk_nb"]
    cr, ci = pf["coeffs_re"], pf["coeffs_im"]

    eps_s_lip_a, eps_s_lip_hi = compute_peano_eps_s_lip_arb(u0_npz_path, N_r=N_r, N_phi=N_phi, N_z=N_z)
    r_grid = [i / float(N_r) for i in range(N_r + 1)]
    r_batch_sz = 256 if N_r >= 512 else len(r_grid)
    r_chunks = [r_grid[j : j + r_batch_sz] for j in range(0, len(r_grid), r_batch_sz)]

    n_w = max(1, min(int(workers), len(r_chunks)))
    tasks = [(rc_list, cr, ci, mk_m, mk_k, mk_nb) for rc_list in r_chunks]
    if n_w > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            batches = list(ex.map(_eval_strain_b_chunk, tasks))
    else:
        batches = [_eval_strain_b_chunk(t) for t in tasks]

    mode_im = batches[0][0]
    mode_ik = batches[0][1]
    n_modes = len(mode_im)
    twp = get_arb_fft_twiddles(N_phi, +1)
    twz = get_arb_fft_twiddles(N_z, +1)

    def _run_c_pass(cand_s):
        min_m3 = math.inf
        min_eig = math.inf
        for _im, _ik, b_rm, b_rr, b_im, b_ir in batches:
            m3_out = ctypes.c_double(0.0)
            eig_out = ctypes.c_double(0.0)
            rc = lib_rs.pipe_rs_strain_d3_sylvester(
                b_rm.shape[0], N_phi, N_z, n_modes,
                _as_i32_p(mode_im), _as_i32_p(mode_ik), float(cand_s),
                _as_f64_p(b_rm), _as_f64_p(b_rr), _as_f64_p(b_im), _as_f64_p(b_ir),
                _as_f64_p(twp[0]), _as_f64_p(twp[1]), _as_f64_p(twp[2]), _as_f64_p(twp[3]),
                _as_f64_p(twz[0]), _as_f64_p(twz[1]), _as_f64_p(twz[2]), _as_f64_p(twz[3]),
                ctypes.byref(m3_out), ctypes.byref(eig_out),
            )
            require_cond(rc >= 0, f"pipe_rs_strain_d3_sylvester fatal rc={rc}")
            if rc > 0:
                return rc, float(m3_out.value), float(eig_out.value)
            min_m3 = min(min_m3, float(m3_out.value))
            min_eig = min(min_eig, float(eig_out.value))
        return 0, min_m3, min_eig

    if known_s_grid is not None:
        fails, min_m3_lo, min_eig_lo = _run_c_pass(known_s_grid)
        require_cond(fails == 0, f"Strain Sylvester check failed at known S_grid={known_s_grid}: fails={fails}")
        s_grid_cert = float(known_s_grid)
    else:
        s_peak = _estimate_strain_peak_fp64(batches, mode_im, mode_ik, N_phi, N_z)
        cand_hi = None
        for pad in (1e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3, 1e-2):
            c_try = math.nextafter(s_peak + pad, math.inf)
            fails, _, _ = _run_c_pass(c_try)
            if fails == 0:
                cand_hi = c_try
                break
        require_cond(cand_hi is not None, f"Failed to find passing S_grid above s_peak={s_peak}")
        lo_b = s_peak
        hi_b = cand_hi
        for _ in range(5):
            mid_b = 0.5 * (lo_b + hi_b)
            if mid_b <= lo_b or mid_b >= hi_b:
                break
            fails, _, _ = _run_c_pass(mid_b)
            if fails == 0:
                hi_b = mid_b
            else:
                lo_b = mid_b
        s_grid_cert = math.nextafter(hi_b, math.inf)
        fails, min_m3_lo, min_eig_lo = _run_c_pass(s_grid_cert)
        require_cond(fails == 0, f"Final strain pass failed at S_grid_cert={s_grid_cert}: fails={fails}")

    s_max_a = arb(s_grid_cert) + eps_s_lip_a
    s_max_hi = arb_to_f64_iv(s_max_a)[1]
    burn_orbs = (N_r + 1) * N_phi * (N_z // 2)
    return {
        "S_grid_cert": s_grid_cert,
        "eps_S_lip_a": eps_s_lip_a,
        "eps_S_lip_hi": eps_s_lip_hi,
        "S_max_a": s_max_a,
        "S_max_hi": s_max_hi,
        "burnside_D3_orbits": burn_orbs,
        "sylvester_fail_count": 0,
        "min_m3_lo": min_m3_lo,
        "min_eig_lo": min_eig_lo,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _eval_stokes_modes_chunk(args_chunk):
    (p0_indices, m_arr, k_arr, kc_arr, glo_arr, ghi_arr, llo_arr, lhi_arr, morb_arr, sref_arr, is_core_flags, N_q, N_cc) = args_chunk
    ctx.dps = 80
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)
    i_u = acb(arb(0), arb(1))

    r_q_a, _ = build_gauss_legendre_01_arb(N_q)
    r_cc_a = [(arb.pi() * arb(j) / arb(2 * N_cc - 1)).cos() for j in range(N_cc)] if N_cc > 0 else []
    I_cache = {}

    def _get_I(m, k, r_a, tag):
        key = (m, k, tag)
        if key in I_cache:
            return I_cache[key]
        kap_a = arb(k) * alpha_a
        n = len(r_a)
        if m == 0:
            I0k = kap_a.bessel_i(arb(0))
            I1k = kap_a.bessel_i(arb(1))
            rho1 = I1k / I0k
            I0r = [(kap_a * rq).bessel_i(arb(0)) / I0k for rq in r_a]
            I1r = [(kap_a * rq).bessel_i(arb(1)) / I0k for rq in r_a]
            dI0r = [kap_a * I1r[q] for q in range(n)]
            dI1r = [kap_a * I0r[q] - I1r[q] / r_a[q] if bool(r_a[q] != 0) else half * kap_a for q in range(n)]
            res = (rho1, I0r, I1r, dI0r, dI1r)
        else:
            Im1k = kap_a.bessel_i(arb(m - 1))
            Im0k = kap_a.bessel_i(arb(m))
            Imp1k = kap_a.bessel_i(arb(m + 1))
            rho_0 = Im0k / Im1k
            rho_p = Imp1k / Im1k
            Imm_r = [(kap_a * rq).bessel_i(arb(m - 1)) / Im1k for rq in r_a]
            Im_r = [(kap_a * rq).bessel_i(arb(m)) / Im1k for rq in r_a]
            Imp_r = [(kap_a * rq).bessel_i(arb(m + 1)) / Im1k for rq in r_a]
            dImm_r = [kap_a * Im_r[q] + (arb(m - 1) / r_a[q]) * Imm_r[q] for q in range(n)]
            dIm_r = [half * kap_a * (Imm_r[q] + Imp_r[q]) for q in range(n)]
            dImp_r = [kap_a * Im_r[q] - (arb(m + 1) / r_a[q]) * Imp_r[q] for q in range(n)]
            res = (rho_0, rho_p, Imm_r, Im_r, Imp_r, dImm_r, dIm_r, dImp_r)
        I_cache[key] = res
        return res

    results = []
    for p0_i, is_core in zip(p0_indices, is_core_flags):
        m = int(m_arr[p0_i])
        k = int(k_arr[p0_i])
        kc = int(kc_arr[p0_i])
        kind = KIND_NAMES[kc]
        morb_val = float(morb_arr[p0_i])
        require_cond(morb_val == float(exact_m_orb(m, k)), f"M_orb mismatch p0={p0_i}")
        require_cond(float(sref_arr[p0_i]) == exact_s_ref(k), f"s_ref mismatch p0={p0_i}")
        kap_a = arb(k) * alpha_a
        g_lo = arb(float(glo_arr[p0_i]))
        g_hi = arb(float(ghi_arr[p0_i]))

        if kind == "ax_00":
            fn = lambda g: g.bessel_j(arb(0))
        elif kind == "ax_m0":
            fn = lambda g: g.bessel_j(arb(m))
        elif kind == "roll_m0":
            fn = lambda g: g.bessel_j(arb(m + 1))
        elif kind == "sw_0k":
            fn = lambda g: g.bessel_j(arb(1))
        elif kind == "pol_0k":
            rho1 = _get_I(0, k, r_q_a, "q")[0]
            fn = lambda g: g.bessel_j(arb(1)) - (g / kap_a) * g.bessel_j(arb(0)) * rho1
        else:
            rho_0, rho_p = _get_I(m, k, r_q_a, "q")[:2]
            fn = lambda g: (arb(2) * kap_a / g) * g.bessel_j(arb(m + 1)) * g.bessel_j(arb(m - 1)) * rho_0 - g.bessel_j(arb(m)) * (rho_p * g.bessel_j(arb(m - 1)) - g.bessel_j(arb(m + 1)))

        require_cond(bool(fn(g_lo) * fn(g_hi) < 0), f"IVT bracket failed at p0={p0_i}")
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
        a_b, b_b = gm - eps, gm + eps
        require_cond(bool(a_b >= g_lo) and bool(b_b <= g_hi) and bool(fn(a_b) * fn(b_b) < 0), f"Tightened IVT failed p0={p0_i}")
        g_a = a_b.union(b_b)
        lam_a = g_a * g_a + kap_a * kap_a
        require_cond(bool(arb(float(llo_arr[p0_i])) <= lam_a) and bool(arb(float(lhi_arr[p0_i])) >= lam_a), f"lam mismatch p0={p0_i}")

        def _eval_grid(r_a, tag, need_deriv):
            n = len(r_a)
            m_a, mp1_a, mm1_a = arb(m), arb(m + 1), arb(m - 1)
            jm1, jm, jp1 = [None] * n, [None] * n, [None] * n
            djm1 = [None] * n if need_deriv else None
            djm = [None] * n if need_deriv else None
            djp1 = [None] * n if need_deriv else None
            for q in range(n):
                rq = r_a[q]
                gr = g_a * rq
                vm = gr.bessel_j(m_a)
                vp = gr.bessel_j(mp1_a)
                vmm = -vp if m == 0 else gr.bessel_j(mm1_a)
                jm1[q], jm[q], jp1[q] = vmm, vm, vp
                if need_deriv:
                    djm1[q] = -g_a * vm + (mm1_a / rq) * vmm
                    djm[q] = half * g_a * (vmm - vp)
                    djp1[q] = g_a * vm - (mp1_a / rq) * vp
            z0 = [acb(0)] * n
            if kind in ("ax_00", "ax_m0"):
                up, um, uz = z0, z0, [acb(v) for v in jm]
                dup, dum, duz = (z0, z0, [acb(v) for v in djm]) if need_deriv else (None, None, None)
                l2_sq = compute_bessel_mode_l2_sq_lommel_arb(kind, m, g_a)
            elif kind == "roll_m0":
                jmm1 = g_a.bessel_j(arb(m - 1))
                up = [acb(v) for v in jp1]
                um = [acb(jm1[q] - jmm1 * (r_a[q] ** (m - 1))) for q in range(n)]
                uz = z0
                dup = [acb(v) for v in djp1] if need_deriv else None
                dum = [acb(djm1[q] - jmm1 * arb(m - 1) * (r_a[q] ** (m - 2))) for q in range(n)] if need_deriv else None
                duz = z0 if need_deriv else None
                l2_sq = compute_bessel_mode_l2_sq_lommel_arb("roll_m0", m, g_a, jmm1=jmm1)
            elif kind == "sw_0k":
                up = [i_u * acb(v) for v in jp1]
                um = [(-i_u) * acb(v) for v in jp1]
                uz = z0
                dup = [i_u * acb(v) for v in djp1] if need_deriv else None
                dum = [(-i_u) * acb(v) for v in djp1] if need_deriv else None
                duz = z0 if need_deriv else None
                l2_sq = compute_bessel_mode_l2_sq_lommel_arb("sw_0k", 0, g_a)
            elif kind == "pol_0k":
                rho1, I0r, I1r, dI0r, dI1r = _get_I(0, k, r_a, tag)
                j1g = g_a.bessel_j(arb(1))
                cp = rho1
                p_sc = -j1g
                cz_im = (g_a / kap_a) * cp
                cz = i_u * acb(cz_im)
                up = [acb(cp * jp1[q] + p_sc * I1r[q]) for q in range(n)]
                um = up
                uz = [cz * acb(jm[q]) + i_u * acb(p_sc * I0r[q]) for q in range(n)]
                dup = [acb(cp * djp1[q] + p_sc * dI1r[q]) for q in range(n)] if need_deriv else None
                dum = dup
                duz = [cz * acb(djm[q]) + i_u * acb(p_sc * dI0r[q]) for q in range(n)] if need_deriv else None
                l2_sq = compute_bessel_mode_l2_sq_lommel_arb("pol_0k", 0, g_a, kap_a=kap_a, cp=cp, p_sc=p_sc, cz_im=cz_im, denom_I=kap_a.bessel_i(arb(0)))
            else:
                rho_0, rho_p, Imm_r, Im_r, Imp_r, dImm_r, dIm_r, dImp_r = _get_I(m, k, r_a, tag)
                jpg = g_a.bessel_j(arb(m + 1))
                jmmg = g_a.bessel_j(arb(m - 1))
                cp = rho_p * jmmg
                cm = jpg
                p_sc = -(jpg * jmmg)
                mags = [float(abs(cp).mid()), float(abs(cm).mid()), float(abs(p_sc).mid())]
                if [float(cp.mid()), float(cm.mid()), float(p_sc.mid())][int(np.argmax(mags))] < 0:
                    cp, cm, p_sc = -cp, -cm, -p_sc
                cz_im = (half * g_a / kap_a) * (cp - cm)
                cz = i_u * acb(cz_im)
                up = [acb(cp * jp1[q] + p_sc * Imp_r[q]) for q in range(n)]
                um = [acb(cm * jm1[q] + p_sc * Imm_r[q]) for q in range(n)]
                uz = [cz * acb(jm[q]) + i_u * acb(p_sc * Im_r[q]) for q in range(n)]
                dup = [acb(cp * djp1[q] + p_sc * dImp_r[q]) for q in range(n)] if need_deriv else None
                dum = [acb(cm * djm1[q] + p_sc * dImm_r[q]) for q in range(n)] if need_deriv else None
                duz = [cz * acb(djm[q]) + i_u * acb(p_sc * dIm_r[q]) for q in range(n)] if need_deriv else None
                l2_sq = compute_bessel_mode_l2_sq_lommel_arb("mk", m, g_a, kap_a=kap_a, cp=cp, cm=cm, p_sc=p_sc, cz_im=cz_im, denom_I=kap_a.bessel_i(arb(m - 1)))

            scale_a = arb(1) / (lam_a * arb(morb_val) * l2_sq).sqrt()
            fields = (up, um, uz, dup, dum, duz) if need_deriv else (up, um, uz)
            arr = np.empty(len(fields) * 4 * n, dtype=np.float64)
            for fi, flist in enumerate(fields):
                off = fi * 4 * n
                for q in range(n):
                    mr, rr, mi, ri = _acb_to_mr_scalar(flist[q] * scale_a)
                    arr[off + 0 * n + q] = mr
                    arr[off + 1 * n + q] = rr
                    arr[off + 2 * n + q] = mi
                    arr[off + 3 * n + q] = ri
            return arr

        q_arr = _eval_grid(r_q_a, "q", bool(is_core))
        cc_arr = _eval_grid(r_cc_a, "cc", True) if (is_core and N_cc > 0) else None
        results.append((p0_i, q_arr, cc_arr))
    return results


def _compute_qup_sector_chunk(args_chunk):
    (sectors, alpha_num, alpha_den, M_g) = args_chunk
    ctx.dps = 80
    alpha_f = float(alpha_num) / float(alpha_den)
    out = []
    for mr, kr, n_tr in sectors:
        res = build_cyl_stokes_trial_and_Q_up(mr, kr, alpha_f, N_g=M_g, N_tr=n_tr, use_arb=True)
        qm, qr = iv_to_mr_arrays(res["Q_lo"], res["Q_hi"])
        out.append((mr, kr, qm, qr))
    return out


def build_base_field_table_arb(u0_npz_path, c_bar, alpha_a, r_a_list):
    ctx.dps = 80
    half = arb(1) / arb(2)
    N_r = len(r_a_list)
    with np.load(u0_npz_path, allow_pickle=False) as u0:
        pf = validate_poly_field_npz(u0, tag=os.path.basename(u0_npz_path))
    mk_m, mk_k, mk_nb = pf["mk_m"], pf["mk_k"], pf["mk_nb"]
    cr, ci = pf["coeffs_re"], pf["coeffs_im"]
    M_bf = int(np.max(mk_m))
    K_bf = int(np.max(mk_k))
    n_lm = 2 * (M_bf // 3) + 1
    n_lk = 2 * K_bf + 1
    bf_present = np.zeros(n_lm * n_lk, dtype=np.uint8)
    bf_grid = np.zeros(n_lm * n_lk * 48 * N_r, dtype=np.float64)

    for oi in range(len(mk_m)):
        m_i, k_i, nb_i = int(mk_m[oi]), int(mk_k[oi]), int(mk_nb[oi])
        ev = eval_exact_poly_field_mk_arb(m_i, k_i, alpha_a, cr[oi, :nb_i], ci[oi, :nb_i], r_a_list)
        s_ref = arb(1 if (k_i % 2 == 0) else -1)
        orbs = [(m_i, k_i, False, False, arb(1))]
        if m_i > 0:
            orbs.append((-m_i, k_i, True, False, s_ref))
        if k_i > 0:
            orbs.append((-m_i, -k_i, True, True, arb(1)))
        if m_i > 0 and k_i > 0:
            orbs.append((m_i, -k_i, False, True, s_ref))
        for sm, sk, swp, dc, sg in orbs:
            slot = ((sm + M_bf) // 3) * n_lk + (sk + K_bf)
            bf_present[slot] = 1
            kap_s = arb(sk) * alpha_a
            base_off = slot * 48 * N_r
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
                vals12 = [
                    vr, vth_or, ueff,
                    dvp, acb(arb(0), arb(sm + 1)) * vpor, acb(arb(0), kap_s) * vp,
                    dvm, acb(arb(0), arb(sm - 1)) * vmor, acb(arb(0), kap_s) * vm,
                    druz, acb(arb(0), arb(sm)) * vzor, acb(arb(0), kap_s) * vz,
                ]
                for fi, zv in enumerate(vals12):
                    mr, rr, mi, ri = _acb_to_mr_scalar(zv)
                    off = base_off + (4 * fi) * N_r + q
                    bf_grid[off + 0 * N_r] = mr
                    bf_grid[off + 1 * N_r] = rr
                    bf_grid[off + 2 * N_r] = mi
                    bf_grid[off + 3 * N_r] = ri
    return M_bf, K_bf, bf_present, bf_grid


def compute_ws_col_shell_mr(u0_npz_path, re_p, alpha_a, r_q_a, w_q_a, can_m, can_k, can_morb, row_p0_idx, row_ph, row_can_grid_q, N_q, quad_err_entry_hi):
    ctx.dps = 80
    half = arb(1) / arb(2)
    gc_a = arb(1) / arb(2)
    scale_ws = -(arb(re_p) / gc_a)
    with np.load(u0_npz_path, allow_pickle=False) as u0:
        pf = validate_poly_field_npz(u0, tag=os.path.basename(u0_npz_path))
    u0_map = {(int(pf["mk_m"][i]), int(pf["mk_k"][i])): i for i in range(len(pf["mk_m"]))}

    u0_ev_cache = {}
    n_rows = len(row_p0_idx)
    ws_mid = np.zeros(n_rows, dtype=np.float64)
    ws_rad = np.zeros(n_rows, dtype=np.float64)
    pin_scores = {}

    for r in range(n_rows):
        p0 = int(row_p0_idx[r])
        ph = int(row_ph[r])
        mr = int(can_m[p0])
        kr = int(can_k[p0])
        if kr == 0 or (mr, kr) not in u0_map:
            continue
        if (mr, kr) not in u0_ev_cache:
            oi = u0_map[(mr, kr)]
            nb = int(pf["mk_nb"][oi])
            u0_ev_cache[(mr, kr)] = eval_exact_poly_field_mk_arb(
                mr, kr, alpha_a, pf["coeffs_re"][oi, :nb], pf["coeffs_im"][oi, :nb], r_q_a
            )
        ev0 = u0_ev_cache[(mr, kr)]
        i_kap = acb(arb(0), arb(kr) * alpha_a)
        cg = row_can_grid_q[p0]
        acc = arb(0)
        for q in range(N_q):
            def _get_mode_c(comp_off):
                rm = cg[comp_off + 0 * N_q + q]
                rr = cg[comp_off + 1 * N_q + q]
                im = cg[comp_off + 2 * N_q + q]
                ri = cg[comp_off + 3 * N_q + q]
                if ph == 1:
                    rm, rr, im, ri = -im, ri, rm, rr
                return acb(arb(float(rm), float(rr)), arb(float(im), float(ri)))

            up_q = _get_mode_c(0 * N_q)
            um_q = _get_mode_c(4 * N_q)
            uz_q = _get_mode_c(8 * N_q)
            dzp = i_kap * ev0["up"][q]
            dzm = i_kap * ev0["um"][q]
            dzz = i_kap * ev0["uz"][q]
            dot = half * ((dzp * up_q.conjugate()).real + (dzm * um_q.conjugate()).real) + (dzz * uz_q.conjugate()).real
            acc = acc + dot * w_q_a[q]
        ip_dz = arb(can_morb[p0]) * acc
        if kr == 1:
            pin_scores[r] = float(abs(ip_dz).mid())
        val = (scale_ws * ip_dz) + arb(0, float(quad_err_entry_hi))
        ws_mid[r], ws_rad[r] = _arb_to_mr_scalar(val)
    return ws_mid, ws_rad, pin_scores


def sort_shell_real_modes(indices, can_m, can_k, has_p1):
    ordered_can = sorted([int(i) for i in indices], key=lambda p0: (int(can_m[p0]), int(can_k[p0]), p0))
    p0_list, ph_list = [], []
    for p0 in ordered_can:
        p0_list.append(p0)
        ph_list.append(0)
        if int(has_p1[p0]) == 1:
            p0_list.append(p0)
            ph_list.append(1)
    return np.array(p0_list, dtype=np.int32), np.array(ph_list, dtype=np.int32)


def run_open_cpu_point(
    re_p, tau, pin_override, rump, lib_rs, data_dir, catalog_npz_path, out_json,
    workers=4, smoke_mode=False, smoke_receipt_out=None,
):
    t_start = time.perf_counter()
    ctx.dps = 80
    alpha_num, alpha_den = 39, 16
    alpha_f = float(alpha_num) / float(alpha_den)
    alpha_a = arb(alpha_num) / arb(alpha_den)
    half = arb(1) / arb(2)
    gc_a = arb(1) / arb(2)

    sol_npz = os.path.join(data_dir, f"n3_Re{re_p}_exact_poly.npz")
    u0_npz = os.path.join(data_dir, f"u0_Re{re_p}_deg132.npz")
    require_cond(os.path.isfile(sol_npz) and os.path.isfile(u0_npz) and os.path.isfile(catalog_npz_path), "Missing required NPZ inputs")
    with np.load(sol_npz, allow_pickle=False) as s_f:
        c_bar = float(s_f["c_bar"])

    c4_a, j01_a = compute_cylindrical_C4_sq_arb(alpha_num, alpha_den, N_sub=4096)
    c4_sq_hi = arb_to_f64_iv(c4_a)[1]
    j01_lo = arb_to_f64_iv(j01_a)[0]

    # Mode-dependent spectral shell geometry
    if smoke_mode:
        R_c, R_N, R_ext = 14.0, 18.0, 22.0
        N_q, N_cc, M_g, N_q_res = 128, 128, 124, 176
        K_svd_target = 16
        strain_dims = (16, 32, 32)
        witness_thresh = 1e-4
        import tempfile
        _smoke_tmp = tempfile.TemporaryDirectory()
        for src_p, dst_name in ((sol_npz, "sol_smoke.npz"), (u0_npz, "u0_smoke.npz")):
            with np.load(src_p, allow_pickle=False) as d_in:
                m_mask = (d_in["mk_m"] <= 9) & (d_in["mk_k"] <= 4)
                pl = {}
                for k_f in d_in.files:
                    arr = d_in[k_f]
                    if arr.ndim >= 1 and arr.shape[0] == len(d_in["mk_m"]):
                        pl[k_f] = arr[m_mask]
                    else:
                        pl[k_f] = arr
                out_p = os.path.join(_smoke_tmp.name, dst_name)
                np.savez(out_p, **pl)
                if dst_name == "sol_smoke.npz":
                    sol_npz = out_p
                else:
                    u0_npz = out_p
    else:
        R_c, R_N, R_ext = 78.0, 96.0, 128.0
        N_q, N_cc, M_g, N_q_res = 128, 128, 124, 176
        K_svd_target = 512
        strain_dims = (4096, 256, 256)
        witness_thresh = 1e-22
        _smoke_tmp = None

    print(f"\n=== [Open-CPU Pipe-3D CAP | Re_P={re_p} | tau={tau} | mode={'SMOKE' if smoke_mode else 'FULL'}] ===", flush=True)
    norms_d = audit_vg_and_compute_norms_arb(sol_npz, u0_npz, re_p, c_bar, c4_a, j01_a, M_g=M_g, N_q=N_q, R_c=R_c)
    print(f"  [1] V_G + GL176 norms + precert done (eps_dL={norms_d['eps_dL_aug_hi']:.3e}, db={norms_d['delta_bessel_V_hi']:.3e})", flush=True)
    quad_err_entry_hi = norms_d["quad_err_entry_hi"]
    delta_bessel_V_hi = norms_d["delta_bessel_V_hi"]

    res_d = compute_full_pde_residual_open_cpu(
        lib_rs, sol_npz, re_p, c_bar, j01_a, workers=workers, N_q_res=N_q_res,
        witness_thresh=witness_thresh, max_witness_orbits=(3 if smoke_mode else None), ntr_cap=(24 if smoke_mode else 92),
    )
    print(f"  [2] 3D PDE residual done: ||F||_V*={res_d['res_Vstar_hi']:.3e} ({res_d['wall_s']}s)", flush=True)
    strain_d = certify_burnside_strain_open_cpu(lib_rs, u0_npz, workers=workers, N_r=strain_dims[0], N_phi=strain_dims[1], N_z=strain_dims[2])
    print(f"  [3] 6x Burnside D3 strain done: S_max={strain_d['S_max_hi']:.6f} ({strain_d['wall_s']}s)", flush=True)
    s_max_hi = strain_d["S_max_hi"]
    s_max_cert_a = arb(s_max_hi)
    alpha_col_a = arb(1) - arb(re_p) * s_max_cert_a / (arb(R_c) ** 2)
    alpha_inf_a = arb(1) - arb(re_p) * s_max_cert_a / (arb(R_N) ** 2)
    alpha_col_lo = arb_to_f64_iv(alpha_col_a)[0]
    alpha_inf_lo = arb_to_f64_iv(alpha_inf_a)[0]
    r_star_phys_hi = arb_to_f64_iv((arb(re_p) * s_max_cert_a).sqrt())[1]

    with np.load(catalog_npz_path, allow_pickle=False) as cat_d:
        meta, cols = validate_stokes_catalog_npz(cat_d)
    require_cond(meta["alpha_num"] == 39 and meta["alpha_den"] == 16, "Catalog alpha mismatch")
    cat_m = cols["m"]
    cat_k = cols["k"]
    cat_kc = cols["kind_code"]
    cat_hp = cols["has_p1"]
    cat_glo = cols["gamma_lo"]
    cat_ghi = cols["gamma_hi"]
    cat_llo = cols["lam_lo"]
    cat_lhi = cols["lam_hi"]
    cat_morb = cols["M_orb"]
    cat_sref = cols["s_ref"]

    # Partition strictly by lam_hi <= R^2
    core_can_idx = np.flatnonzero(cat_lhi <= R_c * R_c)
    col_can_idx = np.flatnonzero((cat_lhi > R_c * R_c) & (cat_lhi <= R_N * R_N))
    ext_can_idx = np.flatnonzero((cat_lhi > R_N * R_N) & (cat_lhi <= R_ext * R_ext))
    active_can_idx = np.concatenate([core_can_idx, col_can_idx, ext_can_idx])
    remap = {int(old): new for new, old in enumerate(active_can_idx)}
    n_can = len(active_can_idx)

    can_m = cat_m[active_can_idx].astype(np.int32)
    can_k = cat_k[active_can_idx].astype(np.int32)
    can_kc = cat_kc[active_can_idx].astype(np.int32)
    can_hp = cat_hp[active_can_idx].astype(np.int32)
    can_glo = cat_glo[active_can_idx]
    can_ghi = cat_ghi[active_can_idx]
    can_llo = cat_llo[active_can_idx]
    can_lhi = cat_lhi[active_can_idx]
    can_morb = cat_morb[active_can_idx].astype(np.float64)
    can_sref = cat_sref[active_can_idx].astype(np.float64)

    core_p0, core_ph = sort_shell_real_modes([remap[int(i)] for i in core_can_idx], can_m, can_k, can_hp)
    col_p0, col_ph = sort_shell_real_modes([remap[int(i)] for i in col_can_idx], can_m, can_k, can_hp)
    ext_p0, ext_ph = sort_shell_real_modes([remap[int(i)] for i in ext_can_idx], can_m, can_k, can_hp)
    n_c, n_col, n_ext = len(core_p0), len(col_p0), len(ext_p0)
    nc_aug = n_c + 1
    if not smoke_mode:
        require_cond(n_c == 20661 and n_col == 18171 and n_ext == 54114, f"Shell mismatch: {n_c}, {n_col}, {n_ext}")
    require_cond(len(core_can_idx) > 0 and n_c > 0 and n_col > 0 and n_ext > 0, "Empty spectral shell")
    require_cond(bool(np.all(core_p0 < len(core_can_idx))), "Core p0 index non-contiguous")
    core_set = set(remap[int(i)] for i in core_can_idx)

    # Parallel 266-bit Arb Stokes mode evaluation
    nw_m = max(1, min(int(workers), n_can))
    all_p0 = list(range(n_can))
    mcsz = (n_can + nw_m - 1) // nw_m
    mtasks = [
        (all_p0[j : j + mcsz], can_m, can_k, can_kc, can_glo, can_ghi, can_llo, can_lhi, can_morb, can_sref,
         [p0 in core_set for p0 in all_p0[j : j + mcsz]], N_q, N_cc)
        for j in range(0, n_can, mcsz)
    ]
    if nw_m > 1 and len(mtasks) > 1:
        with ProcessPoolExecutor(max_workers=nw_m) as ex:
            mres = list(ex.map(_eval_stokes_modes_chunk, mtasks))
    else:
        mres = [_eval_stokes_modes_chunk(mtasks[0])]
    print(f"  [4] Stokes catalog modes evaluated in Arb ({n_can} can -> {n_c}/{n_col}/{n_ext} real)", flush=True)

    row_can_grid_q = np.empty((n_can, 12 * N_q), dtype=np.float64)
    col_can_grid_q = np.empty((len(core_can_idx), 24 * N_q), dtype=np.float64)
    col_can_grid_cc = np.empty((len(core_can_idx), 24 * N_cc), dtype=np.float64)
    for chunk in mres:
        for p0_i, q_arr, cc_arr in chunk:
            row_can_grid_q[p0_i] = q_arr[: 12 * N_q]
            if cc_arr is not None:
                col_can_grid_q[p0_i] = q_arr
                col_can_grid_cc[p0_i] = cc_arr
    del mres

    r_q_a, w_q_a = build_gauss_legendre_01_arb(N_q)
    wq_mid = np.empty(N_q, dtype=np.float64)
    wq_rad = np.empty(N_q, dtype=np.float64)
    for q in range(N_q):
        wq_mid[q], wq_rad[q] = _arb_to_mr_scalar(w_q_a[q])

    M_bf, K_bf, bf_present_q, bf_grid_q = build_base_field_table_arb(u0_npz, c_bar, alpha_a, r_q_a)

    # Wave-speed columns for core, collar, ext & automatic pin_c_loc verification
    ws_core_m, ws_core_r, pin_scores = compute_ws_col_shell_mr(
        u0_npz, re_p, alpha_a, r_q_a, w_q_a, can_m, can_k, can_morb, core_p0, core_ph, row_can_grid_q, N_q, quad_err_entry_hi
    )
    ws_col_m, ws_col_r, _ = compute_ws_col_shell_mr(
        u0_npz, re_p, alpha_a, r_q_a, w_q_a, can_m, can_k, can_morb, col_p0, col_ph, row_can_grid_q, N_q, quad_err_entry_hi
    )
    ws_ext_m, ws_ext_r, _ = compute_ws_col_shell_mr(
        u0_npz, re_p, alpha_a, r_q_a, w_q_a, can_m, can_k, can_morb, ext_p0, ext_ph, row_can_grid_q, N_q, quad_err_entry_hi
    )
    if pin_override is not None:
        pin_c_loc = int(pin_override)
    else:
        require_cond(len(pin_scores) > 0, "No k=1 mode found for pin selection")
        pin_c_loc = max(pin_scores.items(), key=lambda kv: kv[1])[0]
        if not smoke_mode:
            require_cond(pin_c_loc == DEFAULT_PIN_C_LOC, f"Expected pin_c_loc={DEFAULT_PIN_C_LOC}, got {pin_c_loc}")

    # Harmonic group IDs for Region B captured energy
    regB_mks = sorted(set((int(can_m[p0]), int(can_k[p0])) for p0 in range(n_can)))
    mk_to_gid = {mk: gid for gid, mk in enumerate(regB_mks)}
    n_grps = len(regB_mks)
    core_gids = np.array([mk_to_gid[(int(can_m[p0]), int(can_k[p0]))] for p0 in core_p0] + [-1], dtype=np.int32)
    core_vel_gids = core_gids[:n_c]
    col_gids = np.array([mk_to_gid[(int(can_m[p0]), int(can_k[p0]))] for p0 in col_p0], dtype=np.int32)
    ext_gids = np.array([mk_to_gid[(int(can_m[p0]), int(can_k[p0]))] for p0 in ext_p0], dtype=np.int32)

    cap_adj0 = np.zeros((n_grps, n_c), dtype=np.float64)
    cap_adj1 = np.zeros((n_grps, n_c), dtype=np.float64)
    K_svd = min(K_svd_target, n_c, n_col)
    cap_SA = np.zeros((n_grps, K_svd), dtype=np.float64)
    cap_SW = np.zeros((n_grps, K_svd), dtype=np.float64)

    # Dense L_cc, A_c, E_cc, SVD(A_c)
    L_cc_m, L_cc_r = rump.assemble_jac_block(
        0, N_q, alpha_f, float(re_p), quad_err_entry_hi, wq_mid, wq_rad,
        can_m, can_k, can_morb, can_sref, core_p0, core_ph, row_can_grid_q, 12 * N_q,
        core_p0, core_ph, col_can_grid_q, 24 * N_q, M_bf, K_bf, bf_present_q, bf_grid_q,
        add_diag_flag=1, diag_col_offset=0, has_pin_row=1, pin_c_loc=pin_c_loc,
        has_ws_col=1, ws_col_mid=ws_core_m, ws_col_rad=ws_core_r,
    )
    A_c = rump.lapack_inv(L_cc_m)
    res_frob_mid_hi = rump.residual_frob_ub(A_c, L_cc_m, have_I=True, scale_I=1.0)
    E_cc_hi = rump.residual_frob_ub(A_c, L_cc_m, B_rad=L_cc_r, have_I=True, scale_I=1.0)
    norm_Ac_hi, _ = rump.certify_spec_norm_ub(A_c)
    u_eps_f = 2.0 ** -53
    gamma_k_val = (nc_aug * u_eps_f) / (1.0 - nc_aug * u_eps_f)
    jrad_contrib_hi = max(0.0, arb_to_f64_iv(arb(E_cc_hi) - arb(res_frob_mid_hi))[1])
    A_c_vel = np.ascontiguousarray(A_c[:, :n_c], dtype=np.float64)
    svd_Ac = rump.certify_svd_split(A_c_vel, K_svd=K_svd)
    S_KA = svd_Ac["S_K"]
    del svd_Ac["U_K"]

    # Dense L_{col,c}, L_{c,col}, X, W_{c,col}^T, R_off, Collar Shift-Cholesky mu_col_lo
    L_colc_m, L_colc_r = rump.assemble_jac_block(
        0, N_q, alpha_f, float(re_p), quad_err_entry_hi, wq_mid, wq_rad,
        can_m, can_k, can_morb, can_sref, col_p0, col_ph, row_can_grid_q, 12 * N_q,
        core_p0, core_ph, col_can_grid_q, 24 * N_q, M_bf, K_bf, bf_present_q, bf_grid_q,
        add_diag_flag=0, diag_col_offset=0, has_pin_row=0, has_ws_col=1, ws_col_mid=ws_col_m, ws_col_rad=ws_col_r,
    )
    L_ccol_T_m, L_ccol_T_r = rump.assemble_jac_block(
        1, N_q, alpha_f, float(re_p), quad_err_entry_hi, wq_mid, wq_rad,
        can_m, can_k, can_morb, can_sref, col_p0, col_ph, row_can_grid_q, 12 * N_q,
        core_p0, core_ph, col_can_grid_q, 24 * N_q, M_bf, K_bf, bf_present_q, bf_grid_q,
        add_diag_flag=0, diag_col_offset=0, has_pin_row=0, has_ws_col=0,
    )
    X_m, X_r = rump.dgemm_mr(A_c_vel, L_ccol_T_m, B_rad=L_ccol_T_r, transB=True)
    lcolc_r_frob = rump.frob_norm_ub(L_colc_r)
    x_r_frob = rump.frob_norm_ub(X_r)
    norm_Lcolc_hi, _ = rump.certify_spec_norm_ub(L_colc_m, err_A_frob=lcolc_r_frob)
    norm_X_hi, _ = rump.certify_spec_norm_ub(X_m, err_A_frob=x_r_frob)

    D_off_m, err_doff = rump.form_D_off_with_err(tau, L_colc_m, X_m)
    W_m, _ = rump.dgemm_mr(D_off_m, A_c)
    del A_c
    roff_mid_hi = rump.residual_frob_ub(W_m, L_cc_m, B_rad=L_cc_r, C_mid=D_off_m, have_I=False)
    del D_off_m
    R_off_hi = arb_to_f64_iv(arb(roff_mid_hi) + arb(err_doff) + arb(lcolc_r_frob) + arb(tau) * arb(x_r_frob))[1]
    norm_Wccol_hi, _ = rump.certify_spec_norm_ub(W_m)
    W_vel = np.ascontiguousarray(W_m[:, :n_c], dtype=np.float64)
    del W_m
    svd_Wccol = rump.certify_svd_split(W_vel, K_svd=K_svd)
    S_KW = svd_Wccol["S_K"]
    del svd_Wccol["U_K"]

    def _cap_sq_accum_vel_cols(M_mid, M_rad, row_gids):
        M_mid_c = np.ascontiguousarray(M_mid, dtype=np.float64)
        M_rad_c = np.ascontiguousarray(M_rad, dtype=np.float64) if M_rad is not None else None
        gids_c = np.ascontiguousarray(row_gids, dtype=np.int32)
        n_r, ld_m = M_mid_c.shape
        require_cond(ld_m >= n_c and len(gids_c) == n_r and cap_adj0.shape == (n_grps, n_c), "Bad strided cap_sq dims")
        rc_c = rump.lib.pipe_rump_cap_sq_accum_lo(
            n_r, n_c, 0,
            _as_f64_p(M_mid_c), _as_f64_p(M_rad_c), ld_m,
            _as_i32_p(gids_c), n_grps, _as_f64_p(cap_adj0),
        )
        require_cond(rc_c == 0, f"pipe_rump_cap_sq_accum_lo strided failed rc={rc_c}")

    # Accumulate captured energies from L_{col,c}, L_{c,col}, and L_{cc} (diagonal - 1.0)
    _cap_sq_accum_vel_cols(L_colc_m, L_colc_r, col_gids)
    rump.cap_sq_accum_lo(L_ccol_T_m, L_ccol_T_r, col_gids, n_grps, cap_adj1, trans=False)
    M_col_sa_m, M_col_sa_r = rump.dgemm_exactA_scradB(S_KA, L_ccol_T_m, B_rad=L_ccol_T_r, scale_B_rad=1.0, transB=True)
    rump.cap_sq_accum_lo(M_col_sa_m, M_col_sa_r, col_gids, n_grps, cap_SA, trans=True)
    del M_col_sa_m, M_col_sa_r
    M_col_sw_m, M_col_sw_r = rump.dgemm_exactA_scradB(S_KW, L_ccol_T_m, B_rad=L_ccol_T_r, scale_B_rad=1.0, transB=True)
    rump.cap_sq_accum_lo(M_col_sw_m, M_col_sw_r, col_gids, n_grps, cap_SW, trans=True)
    del M_col_sw_m, M_col_sw_r, L_ccol_T_m, L_ccol_T_r

    err_diag = rump.add_diag_inplace_err(L_cc_m, n_c, -1.0)
    if err_diag > 0.0:
        idx_d = np.arange(n_c)
        L_cc_r[idx_d, idx_d] = np.nextafter(L_cc_r[idx_d, idx_d] + err_diag, np.inf)
    B_cc_m = np.ascontiguousarray(L_cc_m[:n_c, :n_c], dtype=np.float64)
    B_cc_r = np.ascontiguousarray(L_cc_r[:n_c, :n_c], dtype=np.float64)
    del L_cc_m, L_cc_r
    rump.cap_sq_accum_lo(B_cc_m, B_cc_r, core_vel_gids, n_grps, cap_adj0, trans=False)
    rump.cap_sq_accum_lo(B_cc_m, B_cc_r, core_vel_gids, n_grps, cap_adj1, trans=True)
    M_c_sa_m, M_c_sa_r = rump.dgemm_exactA_scradB(S_KA, B_cc_m, B_rad=B_cc_r, scale_B_rad=1.0)
    rump.cap_sq_accum_lo(M_c_sa_m, M_c_sa_r, core_vel_gids, n_grps, cap_SA, trans=True)
    del M_c_sa_m, M_c_sa_r
    M_c_sw_m, M_c_sw_r = rump.dgemm_exactA_scradB(S_KW, B_cc_m, B_rad=B_cc_r, scale_B_rad=1.0)
    rump.cap_sq_accum_lo(M_c_sw_m, M_c_sw_r, core_vel_gids, n_grps, cap_SW, trans=True)
    del M_c_sw_m, M_c_sw_r, B_cc_m, B_cc_r

    # Collar Schur H_0 = alpha_col_lo*I - 0.5*(L_col,c X + X^T L_col,c^T) - tau * X^T X
    P_m, P_r = rump.dgemm_mr(L_colc_m, X_m, A_rad=L_colc_r, B_rad=X_r)
    del L_colc_m, L_colc_r
    P_m *= -1.0
    err_sym = rump.symmetrize_inplace_err(P_m)
    err_prad = rump.frob_norm_ub(P_r)
    del P_r
    G_x_m, G_x_r = rump.sym_gram_mr(X_m, X_r, use_AtA=True)
    del X_m, X_r
    err_grad = rump.frob_norm_ub(G_x_r)
    del G_x_r
    err_sub = rump.sub_scaled_add_diag_inplace_err(P_m, tau, G_x_m, alpha_col_lo)
    del G_x_m
    err_h0 = arb_to_f64_iv(arb(err_sym) + arb(err_prad) + arb(tau) * arb(err_grad) + arb(err_sub))[1]
    mu_col_lo, mu_col_eps_chol, mu_col_shift = rump.certify_sym_min_eig_lo(P_m, err_M_frob=err_h0)
    if not smoke_mode:
        require_cond(mu_col_lo > 0.0, f"Non-positive mu_col_lo={mu_col_lo}")
    del P_m

    def _certify_psd_gram_norm_ub(G_sum_m, G_sum_rad_frob):
        neg_g = -G_sum_m
        lam_neg_lo, _, _ = rump.certify_sym_min_eig_lo(neg_g, err_M_frob=G_sum_rad_frob)
        del neg_g
        return arb_to_f64_iv(arb(max(0.0, -lam_neg_lo)).sqrt())[1]

    # Chunked Extended blocks: L_{ext,c} and L_{c,ext}
    ext_chunk_sz = max(1, min(n_ext, 13529))
    G_ext_m = np.zeros((nc_aug, nc_aug), dtype=np.float64)
    G_ext_r = np.zeros((nc_aug, nc_aug), dtype=np.float64)
    for rs in range(0, n_ext, ext_chunk_sz):
        re_e = min(n_ext, rs + ext_chunk_sz)
        Bm, Br = rump.assemble_jac_block(
            0, N_q, alpha_f, float(re_p), quad_err_entry_hi, wq_mid, wq_rad,
            can_m, can_k, can_morb, can_sref, ext_p0, ext_ph, row_can_grid_q, 12 * N_q,
            core_p0, core_ph, col_can_grid_q, 24 * N_q, M_bf, K_bf, bf_present_q, bf_grid_q,
            add_diag_flag=0, diag_col_offset=0, has_pin_row=0, has_ws_col=1,
            ws_col_mid=ws_ext_m, ws_col_rad=ws_ext_r, row_start=rs, row_end=re_e,
        )
        _cap_sq_accum_vel_cols(Bm, Br, ext_gids[rs:re_e])
        Gm, Gr = rump.sym_gram_mr(Bm, Br, use_AtA=True)
        del Bm, Br
        G_ext_m, G_ext_r = rump.mr_mat_add_c(G_ext_m, G_ext_r, Gm, Gr)
        del Gm, Gr
    d1_ext_hi = _certify_psd_gram_norm_ub(G_ext_m, rump.frob_norm_mr_ub(G_ext_r))
    del G_ext_m, G_ext_r

    G_cext_m = np.zeros((nc_aug, nc_aug), dtype=np.float64)
    G_cext_r = np.zeros((nc_aug, nc_aug), dtype=np.float64)
    G_colext_m = np.zeros((n_col, n_col), dtype=np.float64)
    G_colext_r = np.zeros((n_col, n_col), dtype=np.float64)
    for rs in range(0, n_ext, ext_chunk_sz):
        re_e = min(n_ext, rs + ext_chunk_sz)
        Em, Er = rump.assemble_jac_block(
            1, N_q, alpha_f, float(re_p), quad_err_entry_hi, wq_mid, wq_rad,
            can_m, can_k, can_morb, can_sref, ext_p0, ext_ph, row_can_grid_q, 12 * N_q,
            core_p0, core_ph, col_can_grid_q, 24 * N_q, M_bf, K_bf, bf_present_q, bf_grid_q,
            add_diag_flag=0, diag_col_offset=0, has_pin_row=0, has_ws_col=0, row_start=rs, row_end=re_e,
        )
        rump.cap_sq_accum_lo(Em, Er, ext_gids[rs:re_e], n_grps, cap_adj1, trans=False)
        Ym, Yr = rump.dgemm_mr(Em, A_c_vel, A_rad=Er, transB=True)
        G1m, G1r = rump.sym_gram_mr(Ym, Yr, use_AtA=True)
        del Ym, Yr
        G_cext_m, G_cext_r = rump.mr_mat_add_c(G_cext_m, G_cext_r, G1m, G1r)
        del G1m, G1r
        Zm, Zr = rump.dgemm_mr(Em, W_vel, A_rad=Er, transB=True)
        G2m, G2r = rump.sym_gram_mr(Zm, Zr, use_AtA=True)
        del Zm, Zr
        G_colext_m, G_colext_r = rump.mr_mat_add_c(G_colext_m, G_colext_r, G2m, G2r)
        del G2m, G2r
        Msam, Msar = rump.dgemm_exactA_scradB(S_KA, Em, B_rad=Er, scale_B_rad=1.0, transB=True)
        rump.cap_sq_accum_lo(Msam, Msar, ext_gids[rs:re_e], n_grps, cap_SA, trans=True)
        del Msam, Msar
        Mswm, Mswr = rump.dgemm_exactA_scradB(S_KW, Em, B_rad=Er, scale_B_rad=1.0, transB=True)
        rump.cap_sq_accum_lo(Mswm, Mswr, ext_gids[rs:re_e], n_grps, cap_SW, trans=True)
        del Mswm, Mswr, Em, Er

    d2_c_ext_hi = _certify_psd_gram_norm_ub(G_cext_m, rump.frob_norm_mr_ub(G_cext_r))
    d2_col_ext_hi = _certify_psd_gram_norm_ub(G_colext_m, rump.frob_norm_mr_ub(G_colext_r))
    del G_cext_m, G_cext_r, G_colext_m, G_colext_r, A_c_vel, W_vel, row_can_grid_q, col_can_grid_q, bf_present_q, bf_grid_q
    print(f"  [5] Dense Rump-BLAS blocks done: E_cc={E_cc_hi:.3e}, R_off={R_off_hi:.3e}, mu_col={mu_col_lo:.5f}, d1_ext={d1_ext_hi:.5f}", flush=True)

    # Continuous Far-Tail across ALL reachable canonical harmonics
    core_mks = sorted(set((int(can_m[p0]), int(can_k[p0])) for p0 in core_set))
    with np.load(u0_npz, allow_pickle=False) as u0_f:
        u0_mks = sorted(set(zip(u0_f["mk_m"].tolist(), u0_f["mk_k"].tolist())))
    reach_set = set()
    for mc, kc in core_mks:
        for sm, sk in ((mc, kc), (-mc, kc), (-mc, -kc), (mc, -kc)):
            for m0, k0 in u0_mks:
                for lm, lk in ((m0, k0), (-m0, k0), (-m0, -k0), (m0, -k0)):
                    mr_t, kr_t = sm + lm, sk + lk
                    if mr_t >= 0 and kr_t >= 0:
                        reach_set.add((mr_t, kr_t))
    reach_all = sorted(reach_set)
    regB_reach = [mk for mk in reach_all if mk in mk_to_gid]
    regA_reach = [mk for mk in reach_all if mk not in mk_to_gid]

    r_cc_a, _, Tev_a, Tod_a = build_half_cheb_dct_arb(N_cc - 1, M_g)
    Gev_a, God_a = build_weighted_cheb_gram_arb(M_g)
    Tev_m, Tev_r = _arb_mat_to_mr(Tev_a)
    Tod_m, Tod_r = _arb_mat_to_mr(Tod_a)
    Gev_m, Gev_r = _arb_mat_to_mr(Gev_a)
    God_m, God_r = _arb_mat_to_mr(God_a)
    M_bf_cc, K_bf_cc, bf_present_cc, bf_grid_cc = build_base_field_table_arb(u0_npz, c_bar, alpha_a, r_cc_a)

    # Compute ALL Region B Q_up(mr, kr) 100% cold in >=266-bit Arb (zero external/cross-run cache!).
    expected_q_plan = [(mr, kr, 24 if smoke_mode else max(48, min(80, (168 - mr) // 2))) for (mr, kr) in regB_reach]
    qup_dict = {}
    qup_from_cache = 0
    qup_computed_cold = len(expected_q_plan)
    if expected_q_plan:
        nw_q = max(1, min(int(workers), len(expected_q_plan)))
        qcsz = (len(expected_q_plan) + nw_q - 1) // nw_q
        qtasks = [(expected_q_plan[j : j + qcsz], alpha_num, alpha_den, M_g) for j in range(0, len(expected_q_plan), qcsz)]
        if nw_q > 1 and len(qtasks) > 1:
            with ProcessPoolExecutor(max_workers=nw_q) as ex:
                qres = list(ex.map(_compute_qup_sector_chunk, qtasks))
        else:
            qres = [_compute_qup_sector_chunk(qtasks[0])]
        for qchunk in qres:
            for mr_q, kr_q, qm, qr in qchunk:
                qup_dict[(mr_q, kr_q)] = (qm, qr)
    expected_q_keys = {(mr, kr) for (mr, kr, _) in expected_q_plan}
    require_cond(
        set(qup_dict.keys()) == expected_q_keys and len(qup_dict) == len(expected_q_plan),
        f"Cold Q_up key set mismatch: got {len(qup_dict)} vs expected {len(expected_q_plan)}",
    )
    qup_computed_cold = len(qup_dict)

    n_lk_cc = 2 * K_bf_cc + 1
    core_mk_to_cols = {}
    for c in range(n_c):
        p0 = int(core_p0[c])
        core_mk_to_cols.setdefault((int(can_m[p0]), int(can_k[p0])), []).append(c)
    reach_to_act_cols = {}
    for (mc, kc), cols_c in core_mk_to_cols.items():
        orbs = [(mc, kc)]
        if mc > 0:
            orbs.append((-mc, kc))
        if kc > 0:
            orbs.append((-mc, -kc))
        if mc > 0 and kc > 0:
            orbs.append((mc, -kc))
        cols_arr = np.array(cols_c, dtype=np.int32)
        for sm, sk in orbs:
            for m0, k0 in u0_mks:
                l_orbs = [(m0, k0)]
                if m0 > 0:
                    l_orbs.append((-m0, k0))
                if k0 > 0:
                    l_orbs.append((-m0, -k0))
                if m0 > 0 and k0 > 0:
                    l_orbs.append((m0, -k0))
                for lm, lk in l_orbs:
                    mr_t, kr_t = sm + lm, sk + lk
                    if mr_t >= 0 and kr_t >= 0:
                        if -M_bf_cc <= lm <= M_bf_cc and lm % 3 == 0 and -K_bf_cc <= lk <= K_bf_cc:
                            slot = ((lm + M_bf_cc) // 3) * n_lk_cc + (lk + K_bf_cc)
                            if bf_present_cc[slot]:
                                reach_to_act_cols.setdefault((mr_t, kr_t), []).append(cols_arr)

    M0_far = np.zeros((len(reach_all), n_c), dtype=np.float64)
    M1_far = np.zeros((len(reach_all), n_c), dtype=np.float64)
    frob_SA_far_sq = np.zeros(K_svd, dtype=np.float64)
    frob_SW_far_sq = np.zeros(K_svd, dtype=np.float64)
    delta_bess_regA_hi = arb_to_f64_iv(arb(delta_bessel_V_hi) * arb(3) / arb(96))[1]
    regA_min_lam_lb_lo = float("inf")

    for h_idx, (mr, kr) in enumerate(reach_all):
        parts = reach_to_act_cols.get((mr, kr), [])
        act_cols = np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.empty(0, dtype=np.int32)
        is_regB = (mr, kr) in mk_to_gid
        if is_regB:
            gid = mk_to_gid[(mr, kr)]
            # Verify no unreached column has nonzero captured energy
            if len(act_cols) < n_c:
                act_mask = np.zeros(n_c, dtype=bool)
                if len(act_cols) > 0:
                    act_mask[act_cols] = True
                require_cond(float(np.max(cap_adj0[gid, ~act_mask])) == 0.0 and float(np.max(cap_adj1[gid, ~act_mask])) == 0.0, "Nonzero cap on unreachable col")
            Q_m, Q_r = qup_dict[(mr, kr)]
            G_pm_m = G_pm_r = G_z_m = G_z_r = None
            inv_lam_ub = 0.0
            cap0_row = cap_adj0[gid]
            cap1_row = cap_adj1[gid]
            cap_sa_row = cap_SA[gid]
            cap_sw_row = cap_SW[gid]
            delta_bess_sec = delta_bessel_V_hi
        else:
            Q_m = Q_r = None
            G_pm_m, G_pm_r = (Gev_m, Gev_r) if ((mr + 1) % 2 == 0) else (God_m, God_r)
            G_z_m, G_z_r = (Gev_m, Gev_r) if (mr % 2 == 0) else (God_m, God_r)
            j_lb = j01_a if mr <= 1 else arb(mr - 1)
            lam_lb = (arb(kr) * alpha_a) ** 2 + j_lb * j_lb
            if not smoke_mode:
                require_cond(
                    bool(lam_lb > arb(96) ** 2),
                    f"Region A sector ({mr}, {kr}) violates lam_lb > 96^2: lam_lb={lam_lb}",
                )
            lam_lb_lo = arb_to_f64_iv(lam_lb)[0]
            if lam_lb_lo < regA_min_lam_lb_lo:
                regA_min_lam_lb_lo = lam_lb_lo
            inv_lam_ub = arb_to_f64_iv(arb(1) / lam_lb)[1]
            cap0_row = cap1_row = cap_sa_row = cap_sw_row = None
            # In Region A (lam_lb > 96^2 proved per sector), ||S^-1 Pi_{mr,kr}(g - tilde{g})||_V <= D/96 < (3/96) * delta_bessel_V
            delta_bess_sec = delta_bess_regA_hi

        T_pm_m, T_pm_r = (Tev_m, Tev_r) if ((mr + 1) % 2 == 0) else (Tod_m, Tod_r)
        T_z_m, T_z_r = (Tev_m, Tev_r) if (mr % 2 == 0) else (Tod_m, Tod_r)
        if len(act_cols) == 0:
            continue

        m_f0 = rump.fartail_eval_sector(
            mr, kr, 0, N_cc, M_g, alpha_f, float(re_p), delta_bess_sec, is_regB,
            T_pm_m, T_pm_r, T_z_m, T_z_r, Q_m, Q_r, G_pm_m, G_pm_r, G_z_m, G_z_r, inv_lam_ub,
            can_m, can_k, can_sref, core_p0, core_ph, col_can_grid_cc, 24 * N_cc,
            M_bf_cc, K_bf_cc, bf_present_cc, bf_grid_cc, act_cols, cap_col_lo=cap0_row,
        )
        m_f1 = rump.fartail_eval_sector(
            mr, kr, 1, N_cc, M_g, alpha_f, float(re_p), delta_bess_sec, is_regB,
            T_pm_m, T_pm_r, T_z_m, T_z_r, Q_m, Q_r, G_pm_m, G_pm_r, G_z_m, G_z_r, inv_lam_ub,
            can_m, can_k, can_sref, core_p0, core_ph, col_can_grid_cc, 24 * N_cc,
            M_bf_cc, K_bf_cc, bf_present_cc, bf_grid_cc, act_cols, cap_col_lo=cap1_row,
            S_KA=S_KA, cap_SA_lo=cap_sa_row, frob_SA_far_sq=frob_SA_far_sq,
            S_KW=S_KW, cap_SW_lo=cap_sw_row, frob_SW_far_sq=frob_SW_far_sq,
        )
        M0_far[h_idx, act_cols] = m_f0[act_cols]
        M1_far[h_idx, act_cols] = m_f1[act_cols]

    d1_far_vel_hi, _ = rump.certify_spec_norm_ub(M0_far)
    del M0_far
    d2_far_hi, _ = rump.certify_spec_norm_ub(M1_far)
    del M1_far
    frob_sa_a = sum(arb(float(v)) for v in frob_SA_far_sq).sqrt()
    frob_sw_a = sum(arb(float(v)) for v in frob_SW_far_sq).sqrt()
    svd_Ac_frob_hi = arb_to_f64_iv(frob_sa_a)[1]
    svd_Wccol_frob_hi = arb_to_f64_iv(frob_sw_a)[1]

    c_far_ub_hi = norms_d["c_far_ub_hi"]
    c_far_ub_a = arb(c_far_ub_hi)
    d1_far_a = (arb(d1_far_vel_hi) ** 2 + c_far_ub_a ** 2).sqrt()
    d1_far_hi = arb_to_f64_iv(d1_far_a)[1]
    d1_inf_a = (arb(d1_ext_hi) ** 2 + arb(d1_far_hi) ** 2).sqrt()
    d1_inf_hi = arb_to_f64_iv(d1_inf_a)[1]

    d2_c_far_a = arb(svd_Ac["u_hi"]) * arb(svd_Ac_frob_hi) + arb(svd_Ac["rem_hi"]) * arb(d2_far_hi)
    d2_col_far_a = arb(svd_Wccol["u_hi"]) * arb(svd_Wccol_frob_hi) + arb(svd_Wccol["rem_hi"]) * arb(d2_far_hi)
    d2_c_far_hi = arb_to_f64_iv(d2_c_far_a)[1]
    d2_col_far_hi = arb_to_f64_iv(d2_col_far_a)[1]
    d2_c_inf_a = (arb(d2_c_ext_hi) ** 2 + arb(d2_c_far_hi) ** 2).sqrt()
    d2_col_inf_a = (arb(d2_col_ext_hi) ** 2 + arb(d2_col_far_hi) ** 2).sqrt()
    d2_c_inf_hi = arb_to_f64_iv(d2_c_inf_a)[1]
    d2_col_inf_hi = arb_to_f64_iv(d2_col_inf_a)[1]

    # Scalar 266-bit Arb Theorem Closure (strictly closed over exported binary64 values!)
    tau_a = arb(tau)
    ecc_a = arb(E_cc_hi)
    roff_a = arb(R_off_hi)
    nlc_a = arb(norm_Lcolc_hi)
    nx_a = arb(norm_X_hi)
    q12_a = roff_a / arb(2)
    q13_a = (arb(d1_inf_hi) + tau_a * arb(d2_c_inf_hi)) / arb(2)
    q23_a = arb(d2_col_inf_hi) / arb(2)
    q12_hi, q13_hi, q23_hi = arb_to_f64_iv(q12_a)[1], arb_to_f64_iv(q13_a)[1], arb_to_f64_iv(q23_a)[1]
    q33_lo = arb_to_f64_iv(arb(alpha_inf_lo))[0]

    lam_min_q3_lo = 0.0
    q3_pd = False
    d3_lo_out = 0.0
    lam_a = arb(0)
    if E_cc_hi >= 1.0:
        if not smoke_mode:
            raise RuntimeError(f"E_cc_hi >= 1.0 breaks inverse contraction: E_cc_hi={E_cc_hi}")
        delta_col_hi = 1e300
        q11_lo = 0.0
        q22_lo = min(mu_col_lo, 0.0) - 1e300
    else:
        delta_col_a = roff_a * nx_a + (roff_a + nlc_a + tau_a * nx_a) * (ecc_a / (arb(1) - ecc_a)) * nx_a
        delta_col_hi = arb_to_f64_iv(delta_col_a)[1]
        require_cond(delta_col_hi >= 0.0, f"Unexpected negative delta_col_hi={delta_col_hi}")
        q11_a = tau_a * (arb(1) - ecc_a)
        q22_a = arb(mu_col_lo) - arb(delta_col_hi)
        q11_lo, q22_lo = arb_to_f64_iv(q11_a)[0], arb_to_f64_iv(q22_a)[0]

        Q3_fp = np.array([[q11_lo, -q12_hi, -q13_hi], [-q12_hi, q22_lo, -q23_hi], [-q13_hi, -q23_hi, q33_lo]], dtype=np.float64)
        eig0_fp = float(np.linalg.eigvalsh(Q3_fp)[0])
        for margin in (1e-11, 1e-10, 1e-9, 1e-7):
            cand_l = max(0.0, eig0_fp - margin)
            ca = arb(cand_l)
            s11 = arb(q11_lo) - ca
            s22 = arb(q22_lo) - ca
            s33 = arb(q33_lo) - ca
            d1_c = s11
            d2_c = s11 * s22 - arb(q12_hi) ** 2
            d3_c = s11 * (s22 * s33 - arb(q23_hi) ** 2) - arb(q12_hi) * (arb(q12_hi) * s33 + arb(q23_hi) * arb(q13_hi)) - arb(q13_hi) * (arb(q12_hi) * arb(q23_hi) + s22 * arb(q13_hi))
            if bool(ca > 0) and bool(d1_c > 0) and bool(d2_c > 0) and bool(d3_c > 0):
                lam_min_q3_lo = cand_l
                lam_a = ca
                d3_lo_out = arb_to_f64_iv(d3_c)[0]
                q3_pd = True
                break

    aw_a = tau_a * arb(norm_Ac_hi)
    bw_a = arb(norm_Wccol_hi)
    sw_a = aw_a * aw_a + bw_a * bw_a + arb(1)
    norm_W_a = ((sw_a + (sw_a * sw_a - arb(4) * aw_a * aw_a).sqrt()) / arb(2)).sqrt()
    if bool(norm_W_a.upper() < arb(1)):
        norm_W_a = arb(1)
    norm_W_hi = arb_to_f64_iv(norm_W_a)[1]

    if q3_pd:
        K0_a = arb(norm_W_hi) / lam_a
        K0_hi = arb_to_f64_iv(K0_a)[1]
        Y0_a = arb(K0_hi) * arb(res_d["res_Vstar_hi"])
        Z1_a = arb(K0_hi) * arb(norms_d["eps_dL_aug_hi"])
        kap_c_a = arb(1) / (gc_a * arb(c4_sq_hi) * arb(j01_lo))
        M2_a = arb(re_p) * arb(c4_sq_hi) * (arb(1) + (arb(1) + kap_c_a * kap_c_a).sqrt())
        Z2_a = arb(K0_hi) * M2_a
        Y0_hi = arb_to_f64_iv(Y0_a)[1]
        Z1_hi = arb_to_f64_iv(Z1_a)[1]
        Z2_hi = arb_to_f64_iv(Z2_a)[1]
        omz1_a = arb(1) - arb(Z1_hi)
        disc_a = omz1_a * omz1_a - arb(2) * arb(Y0_hi) * arb(Z2_hi)
        disc_lo = arb_to_f64_iv(disc_a)[0]
    else:
        K0_hi = Y0_hi = Z1_hi = Z2_hi = 0.0
        disc_lo = -1.0
        disc_a = arb(-1)

    thm_ok = False
    r_minus = r_star = r_plus = r_plus_root_lo = p_rstar_hi = p_rplus_hi = contr_hi = 0.0
    c_enc = [c_bar, c_bar]
    c_rad_hi = 0.0
    u_star_v_lo = u_star_ax_lo = u_star_az_lo = u_star_01_lo = u_star_30_lo = 0.0
    nl_ratio = ax_ratio = az_ratio = 0.0
    u_bulk_enc = re_m_enc = c_ub_enc = f_d_enc = [0.0, 0.0]
    g3_ok = False

    if q3_pd and bool(arb(1) - arb(Z1_hi) > 0) and bool(disc_a > 0):
        omz1_a = arb(1) - arb(Z1_hi)
        rm_a = (omz1_a - disc_a.sqrt()) / arb(Z2_hi)
        rp_a = (omz1_a + disc_a.sqrt()) / arb(Z2_hi)
        r_minus = arb_to_f64_iv(rm_a)[1]
        r_star = arb_to_f64_iv(rm_a * arb(15) / arb(10))[1]
        r_plus_root_lo = arb_to_f64_iv(rp_a)[0]
        # Interior uniqueness radius with deliberate 5% slack inside the larger root
        # (robust to cross-platform witness perturbations while staying > 7.2e-7 at all 5 points).
        r_plus = arb_to_f64_iv(rp_a * arb(95) / arb(100))[0]
        for _ in range(8):
            rp_test = (arb(Z2_hi) / arb(2)) * arb(r_plus) ** 2 - omz1_a * arb(r_plus) + arb(Y0_hi)
            if bool(rp_test < 0):
                break
            r_plus = math.nextafter(r_plus, -math.inf)
        rs_a = arb(r_star)
        prs_a = (arb(Z2_hi) / arb(2)) * rs_a ** 2 - omz1_a * rs_a + arb(Y0_hi)
        prp_a = (arb(Z2_hi) / arb(2)) * arb(r_plus) ** 2 - omz1_a * arb(r_plus) + arb(Y0_hi)
        contr_a = arb(Z1_hi) + arb(Z2_hi) * rs_a
        p_rstar_hi = arb_to_f64_iv(prs_a)[1]
        p_rplus_hi = arb_to_f64_iv(prp_a)[1]
        contr_hi = arb_to_f64_iv(contr_a)[1]
        c_iv = (arb(c_bar) - rs_a / gc_a).union(arb(c_bar) + rs_a / gc_a)
        c_enc = list(arb_to_f64_iv(c_iv))
        c_rad_hi = arb_to_f64_iv(rs_a / gc_a)[1]
        thm_ok = bool(0.0 < r_minus < r_star < r_plus < r_plus_root_lo and p_rstar_hi < 0.0 and p_rplus_hi < 0.0 and contr_hi < 1.0)

        u_star_v_a = arb(norms_d["u_V_lo"]) - rs_a
        u_star_ax_a = arb(norms_d["u_ax_lo"]) - rs_a
        u_star_az_a = arb(norms_d["u_az_lo"]) - rs_a
        u_star_01_a = arb(norms_d["u_01_V_lo"]) - rs_a
        u_star_30_a = arb(norms_d["u_30_V_lo"]) - rs_a
        u_star_v_lo = arb_to_f64_iv(u_star_v_a)[0]
        u_star_ax_lo = arb_to_f64_iv(u_star_ax_a)[0]
        u_star_az_lo = arb_to_f64_iv(u_star_az_a)[0]
        u_star_01_lo = arb_to_f64_iv(u_star_01_a)[0]
        u_star_30_lo = arb_to_f64_iv(u_star_30_a)[0]
        nl_ratio = arb_to_f64_iv(u_star_v_a / rs_a)[0]
        ax_ratio = arb_to_f64_iv(u_star_ax_a / rs_a)[0]
        az_ratio = arb_to_f64_iv(u_star_az_a / rs_a)[0]
        g3_ok = bool(thm_ok and nl_ratio > 10000.0 and ax_ratio > 1000.0 and az_ratio > 1000.0 and u_star_01_lo >= 0.0505 and u_star_30_lo >= 0.33)

        ub_rad = rs_a / j01_a
        ub_iv = (norms_d["U_bulk_bar_a"] - ub_rad).union(norms_d["U_bulk_bar_a"] + ub_rad)
        rem_iv = arb(2) * arb(re_p) * ub_iv
        cub_iv = c_iv / ub_iv
        fd_iv = arb(16) / (arb(re_p) * ub_iv * ub_iv)
        u_bulk_enc = list(arb_to_f64_iv(ub_iv))
        re_m_enc = list(arb_to_f64_iv(rem_iv))
        c_ub_enc = list(arb_to_f64_iv(cub_iv))
        f_d_enc = list(arb_to_f64_iv(fd_iv))

    if not smoke_mode:
        require_cond(thm_ok and g3_ok, f"Theorem or G3 closure failed at Re_P={re_p}!")

    mach = platform.machine()
    proof_mode_str = "100pct_open_cpu_x86_64" if mach in ("x86_64", "AMD64") else f"100pct_open_cpu_{mach}"
    out = {
        "verdict": "CERTIFIED_PROVEN" if (thm_ok and g3_ok) else ("SMOKE_PASS" if smoke_mode else "FAILED"),
        "proof_mode": proof_mode_str,
        "host_machine": mach,
        "blas_provenance": collect_build_and_blas_provenance(rump),
        "qup_cache_reused": bool(qup_from_cache > 0),
        "qup_sectors_computed_cold": int(qup_computed_cold),
        "qup_sectors_from_cache": int(qup_from_cache),
        "host_bound_path_ops_outward_rounded": True,
        "Re_P": float(re_p),
        "alpha": alpha_f,
        "alpha_exact": "39/16",
        "symmetry": "G = <R_3, S> (~= D_3, order 6; distinct from PDK2009 N3)",
        "c_bar": c_bar,
        "gamma_c": 0.5,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "sha256_sol_npz": sha256_file(sol_npz),
        "sha256_u0_npz": sha256_file(u0_npz),
        "sha256_catalog_npz": sha256_file(catalog_npz_path),
        "shells": {
            "R_c": R_c, "R_N": R_N, "R_ext": R_ext,
            "n_c": n_c, "n_col": n_col, "n_ext": n_ext,
            "K_svd": K_svd, "M_g": M_g, "N_q": N_q, "N_q_res": N_q_res,
        },
        "constants": {
            "C4_sq_hi": c4_sq_hi,
            "j01_lo": j01_lo,
            "S_grid_cert": strain_d["S_grid_cert"],
            "eps_S_lip_hi": strain_d["eps_S_lip_hi"],
            "S_max_hi": s_max_hi,
            "burnside_D3_orbits": strain_d["burnside_D3_orbits"],
            "sylvester_fail_count": strain_d["sylvester_fail_count"],
            "R_star_hi": r_star_phys_hi,
            "alpha_col_lo": alpha_col_lo,
            "alpha_inf_lo": alpha_inf_lo,
            "eps_dL_hi": norms_d["eps_dL_aug_hi"],
            "eps_dL_aug_hi": norms_d["eps_dL_aug_hi"],
            "c_far_ub_hi": c_far_ub_hi,
            "quad_err_entry_hi": quad_err_entry_hi,
            "delta_bessel_V_hi": delta_bessel_V_hi,
            "pin_c_loc": pin_c_loc,
            "far_tail_inventory": {
                "region_B_sectors": len(regB_reach),
                "region_A_sectors": len(regA_reach),
                "total_reachable_sectors": len(reach_all),
                "regA_min_lam_lb_lo": float(regA_min_lam_lb_lo) if math.isfinite(regA_min_lam_lb_lo) else 0.0,
            },
        },
        "norms_and_coercivity": {
            "E_cc_hi": E_cc_hi,
            "E_cc_audit": {
                "dim": nc_aug,
                "gamma_k_used": gamma_k_val,
                "res_frob_ub_hi": res_frob_mid_hi,
                "jrad_contrib_hi": jrad_contrib_hi,
            },
            "R_off_hi": R_off_hi,
            "norm_Ac_hi": norm_Ac_hi,
            "norm_Wccol_hi": norm_Wccol_hi,
            "norm_W_hi": norm_W_hi,
            "norm_Lcolc_hi": norm_Lcolc_hi,
            "norm_X_hi": norm_X_hi,
            "delta_col_hi": delta_col_hi,
            "tau": tau,
            "mu_col_lo": mu_col_lo,
            "mu_col_audit": {
                "shift": float(mu_col_shift),
                "eps_chol": float(mu_col_eps_chol),
                "err_form": float(err_h0),
                "mu_col_lo": float(mu_col_lo),
            },
            "mu_col_eff_lo": q22_lo,
            "burnside_D3_orbits": strain_d["burnside_D3_orbits"],
            "sylvester_fail_count": strain_d["sylvester_fail_count"],
            "d1_ext_hi": d1_ext_hi,
            "d1_far_vel_hi": d1_far_vel_hi,
            "d1_far_hi": d1_far_hi,
            "d1_inf_hi": d1_inf_hi,
            "c_far_ub_hi": c_far_ub_hi,
            "d2_c_ext_hi": d2_c_ext_hi,
            "d2_c_far_hi": d2_c_far_hi,
            "d2_c_inf_hi": d2_c_inf_hi,
            "d2_col_ext_hi": d2_col_ext_hi,
            "d2_col_far_hi": d2_col_far_hi,
            "d2_col_inf_hi": d2_col_inf_hi,
            "d2_far_hi": d2_far_hi,
            "bessel_trunc_extra_hi": 0.0,
            "svd_Ac": {
                "u_hi": svd_Ac["u_hi"], "frob_far_hi": svd_Ac_frob_hi, "rem_hi": svd_Ac["rem_hi"],
                "rem_only_hi": svd_Ac["rem_only_hi"], "eps_orth": svd_Ac["eps_orth"], "delta_frob_hi": svd_Ac["delta_frob_hi"],
            },
            "svd_Wccol": {
                "u_hi": svd_Wccol["u_hi"], "frob_far_hi": svd_Wccol_frob_hi, "rem_hi": svd_Wccol["rem_hi"],
                "rem_only_hi": svd_Wccol["rem_only_hi"], "eps_orth": svd_Wccol["eps_orth"], "delta_frob_hi": svd_Wccol["delta_frob_hi"],
            },
            "Q3": {
                "q11_lo": q11_lo, "q22_lo": q22_lo, "q33_lo": q33_lo,
                "q12_hi": q12_hi, "q13_hi": q13_hi, "q23_hi": q23_hi,
                "lam_min_Q3_lo": lam_min_q3_lo, "Q3_sylvester_d3_lo": d3_lo_out, "Q3_PD": q3_pd,
            },
            "Q3_sylvester_d3_lo": d3_lo_out,
            "K0_hi": K0_hi,
        },
        "radii_polynomial": {
            "res_Vstar_hi": res_d["res_Vstar_hi"],
            "pin_res_hi": 0.0,
            "Y0_hi": Y0_hi,
            "Z1_hi": Z1_hi,
            "Z2_hi": Z2_hi,
            "disc_lo": disc_lo,
            "r_minus": r_minus,
            "r_star": r_star,
            "r_plus": r_plus,
            "r_plus_root_lo": r_plus_root_lo,
            "p_rstar_hi": p_rstar_hi,
            "p_hi_r_star": p_rstar_hi,
            "p_rplus_hi": p_rplus_hi,
            "contr_rstar_hi": contr_hi,
            "Z1_plus_Z2_r_star": contr_hi,
            "c_enclosure": c_enc,
            "c_radius_hi": c_rad_hi,
            "proof_closed": thm_ok,
            "certified": bool(thm_ok and g3_ok),
        },
        "G3_non_trivial_3d": {
            "u_V_lo": norms_d["u_V_lo"],
            "u_ax_lo": norms_d["u_ax_lo"],
            "u_az_lo": norms_d["u_az_lo"],
            "u_01_V_lo": norms_d["u_01_V_lo"],
            "u_30_V_lo": norms_d["u_30_V_lo"],
            "u_star_V_lo": u_star_v_lo,
            "u_star_ax_lo": u_star_ax_lo,
            "u_star_az_lo": u_star_az_lo,
            "u_star_01_V_lo": u_star_01_lo,
            "u_star_30_V_lo": u_star_30_lo,
            "max_bc_r1_arb": norms_d["max_bc_r1_arb"],
            "max_div_arb": norms_d["max_div_arb"],
            "non_laminar_ratio": nl_ratio,
            "axial_3d_ratio": ax_ratio,
            "azimuthal_3d_ratio": az_ratio,
            "U_bulk_enclosure": u_bulk_enc,
            "Re_m_enclosure": re_m_enc,
            "c_over_U_bulk_enclosure": c_ub_enc,
            "f_D_enclosure": f_d_enc,
            "G3_PASS": g3_ok,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {out_json} ({out['wall_s']}s) | verdict={out['verdict']}", flush=True)
    if smoke_mode and smoke_receipt_out:
        os.makedirs(os.path.dirname(os.path.abspath(smoke_receipt_out)), exist_ok=True)
        with open(smoke_receipt_out, "w", encoding="utf-8") as fh:
            json.dump({"smoke_passed": True, "Re_P": re_p, "wall_s": out["wall_s"], "out_json": out_json}, fh, indent=2)
    if _smoke_tmp is not None:
        _smoke_tmp.cleanup()
    return out


def run_fast_verify(re_list, res_dir, data_dir, catalog_npz_path, out_dir, lib_rs, workers):
    t0 = time.perf_counter()
    c4_a, j01_a = compute_cylindrical_C4_sq_arb(39, 16, N_sub=4096)
    summary = []
    for re_i in re_list:
        cert_p = os.path.join(res_dir, f"pipe_cert_Re{re_i}_open_cpu.json")
        require_cond(os.path.isfile(cert_p), f"Missing locked open-CPU certificate: {cert_p}", FileNotFoundError)
        cert = _strict_json_load(cert_p)
        require_cond(cert.get("proof_mode") == "100pct_open_cpu_x86_64", f"Bad proof_mode in {cert_p}")
        sol_npz = os.path.join(data_dir, f"n3_Re{re_i}_exact_poly.npz")
        u0_npz = os.path.join(data_dir, f"u0_Re{re_i}_deg132.npz")
        c_bar = float(cert["c_bar"])
        norms_d = audit_vg_and_compute_norms_arb(sol_npz, u0_npz, re_i, c_bar, c4_a, j01_a)
        res_d = compute_full_pde_residual_open_cpu(lib_rs, sol_npz, re_i, c_bar, j01_a, workers=workers)
        strain_d = certify_burnside_strain_open_cpu(
            lib_rs, u0_npz, workers=workers, known_s_grid=float(cert["constants"]["S_grid_cert"])
        )
        require_cond(
            strain_d["eps_S_lip_hi"] <= float(cert["constants"]["eps_S_lip_hi"]),
            f"Re={re_i}: recomputed eps_S_lip_hi={strain_d['eps_S_lip_hi']} > locked {cert['constants']['eps_S_lip_hi']}",
        )
        require_cond(
            strain_d["S_max_hi"] <= float(cert["constants"]["S_max_hi"]),
            f"Re={re_i}: recomputed S_max_hi={strain_d['S_max_hi']} > locked {cert['constants']['S_max_hi']}",
        )
        require_cond(
            norms_d["eps_dL_aug_hi"] <= float(cert["constants"]["eps_dL_hi"]),
            f"Re={re_i}: recomputed eps_dL_hi={norms_d['eps_dL_aug_hi']} > locked {cert['constants']['eps_dL_hi']}",
        )
        # Independently bind all 5 raw seed V-norms (zero overshoot tolerance!)
        g3_c = cert["G3_non_trivial_3d"]
        for k_n in ("u_V_lo", "u_ax_lo", "u_az_lo", "u_01_V_lo", "u_30_V_lo"):
            require_cond(k_n in g3_c, f"Re={re_i}: missing {k_n} in G3_non_trivial_3d")
            require_cond(
                norms_d[k_n] >= float(g3_c[k_n]),
                f"Re={re_i}: recomputed {k_n}={norms_d[k_n]} < locked {g3_c[k_n]}",
            )
        # Cross-platform residual witness check: allow tiny witness differences (<= 1e-6 rel)
        # across x86_64/arm64 libm/BLAS while proving in 266-bit Arb that the recomputed residual
        # still strictly closes the theorem at the locked r_star and r_plus!
        rp_c = cert["radii_polynomial"]
        res_locked = float(rp_c["res_Vstar_hi"])
        res_new = float(res_d["res_Vstar_hi"])
        require_cond(
            res_new <= res_locked * (1.0 + 1e-6),
            f"Re={re_i}: recomputed res_Vstar_hi={res_new} exceeds locked {res_locked} by > 1e-6 rel",
        )
        K0_a = arb(float(cert["norms_and_coercivity"]["K0_hi"]))
        Z1_a = arb(float(rp_c["Z1_hi"]))
        Z2_a = arb(float(rp_c["Z2_hi"]))
        Y0_new_a = K0_a * arb(res_new)
        omz1_a = arb(1) - Z1_a
        disc_new_a = omz1_a ** 2 - arb(2) * Y0_new_a * Z2_a
        rs_a = arb(float(rp_c["r_star"]))
        rp_a = arb(float(rp_c["r_plus"]))
        p_rs_new = (Z2_a / arb(2)) * rs_a ** 2 - omz1_a * rs_a + Y0_new_a
        p_rp_new = (Z2_a / arb(2)) * rp_a ** 2 - omz1_a * rp_a + Y0_new_a
        require_cond(
            bool(disc_new_a > 0) and bool(p_rs_new < 0) and bool(p_rp_new < 0),
            f"Re={re_i}: recomputed residual {res_new} failed to close radii polynomial at locked r_star/r_plus!",
        )
        summary.append({
            "Re_P": re_i,
            "res_Vstar_hi": res_new,
            "S_grid_cert": strain_d["S_grid_cert"],
            "eps_S_lip_hi": strain_d["eps_S_lip_hi"],
            "S_max_hi": strain_d["S_max_hi"],
            "eps_dL_aug_hi": norms_d["eps_dL_aug_hi"],
            "disc_recomputed_lo": arb_to_f64_iv(disc_new_a)[0],
            "p_rstar_recomputed_hi": arb_to_f64_iv(p_rs_new)[1],
            "p_rplus_recomputed_hi": arb_to_f64_iv(p_rp_new)[1],
            "FAST_VERIFY_PASS": True,
        })
        print(f"fast-verify Re_P={re_i}: PASS | ||F||_V*={res_d['res_Vstar_hi']:.4e} | S_max={strain_d['S_max_hi']:.6f}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, "fast_verify_open_cpu_summary.json")
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump({"ALL_PASS": True, "points": summary, "wall_s": round(time.perf_counter() - t0, 2)}, fh, indent=2)


def main():
    ap = argparse.ArgumentParser(description="100% Open-Source CPU Pipe-3D CAP Proof Driver")
    ap.add_argument("--re-p", type=int, default=None, choices=[2048, 2112, 2176, 2240, 2304])
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--pin-c-loc", type=int, default=None)
    ap.add_argument("--threads", "--workers", dest="workers", type=int, default=(os.cpu_count() or 4))
    ap.add_argument("--mode", default="full", choices=["full", "smoke"])
    ap.add_argument("--fast-verify", action="store_true")
    ap.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"))
    ap.add_argument("--res-dir", default=os.path.join(ROOT_DIR, "results"))
    ap.add_argument("--catalog-npz", default=os.path.join(ROOT_DIR, "results", "pipe_mode_catalog_R128.npz"))
    ap.add_argument("--g0-json", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results"))
    ap.add_argument("--smoke-receipt-out", default=None)
    args = ap.parse_args()

    so_path = os.path.join(ROOT_DIR, "build", "libpipe_rump_core.so")
    require_cond(os.path.isfile(so_path), f"Missing compiled shared library: {so_path} (run make)", FileNotFoundError)
    rump = PipeRumpLib(so_path, verify_env=True)
    require_cond(rump.is_mutant_build() == 0, "Refusing mutant libpipe_rump_core.so build!")
    rump.set_threads(omp_threads=args.workers, blas_threads=args.workers)
    lib_rs = bind_pipe_rs_lib(so_path, threads=args.workers)

    if args.g0_json:
        g0 = _strict_json_load(args.g0_json)
        require_cond(g0.get("PASS") is True or g0.get("G0_PASS") is True, "Gate G0 audit did not pass!")

    if args.fast_verify:
        re_list = [args.re_p] if args.re_p is not None else list(DEFAULT_RE_LIST)
        run_fast_verify(re_list, args.res_dir, args.data_dir, args.catalog_npz, args.out_dir, lib_rs, args.workers)
        return

    if args.mode == "smoke":
        re_use = args.re_p if args.re_p is not None else 2048
        tau_use = args.tau if args.tau is not None else DEFAULT_TAU[re_use]
        out_j = args.out_json or os.path.join(args.out_dir, f"pipe_cert_Re{re_use}_smoke.json")
        run_open_cpu_point(
            re_use, tau_use, args.pin_c_loc, rump, lib_rs, args.data_dir, args.catalog_npz, out_j,
            workers=args.workers, smoke_mode=True, smoke_receipt_out=args.smoke_receipt_out,
        )
        return

    if args.re_p is not None:
        re_list = [args.re_p]
    else:
        re_list = list(DEFAULT_RE_LIST)

    # Every certifying run is strictly 100% zero-cache cold (zero external or cross-point Q_up cache!).
    for re_i in re_list:
        tau_use = args.tau if (args.re_p is not None and args.tau is not None) else DEFAULT_TAU[re_i]
        out_j = args.out_json if (args.re_p is not None and args.out_json is not None) else os.path.join(args.out_dir, f"pipe_cert_Re{re_i}_open_cpu.json")
        run_open_cpu_point(
            re_i, tau_use, args.pin_c_loc, rump, lib_rs, args.data_dir, args.catalog_npz, out_j,
            workers=args.workers, smoke_mode=False,
        )


if __name__ == "__main__":
    main()
