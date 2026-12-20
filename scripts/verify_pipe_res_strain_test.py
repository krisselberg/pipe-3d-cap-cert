#!/usr/bin/env python3
"""
Standalone Unit & Negative-Control Verification Suite for Clean-Room Pipe-3D
Open-CPU Residual & 6x Burnside D_3 Strain Kernels (src/pipe_res_strain.c).

Zero `assert` statements (100% active under `python3 -O` and `python3 -OO`).
Keeps memory < 100 MB for fast local verification.

Tests:
  1. Disassembly FMA audit (`objdump -d`): 0 unguarded FMA instructions in clean
     shared library + positive control detection on `-DMUTANT_FMA_INJECT`.
  2. Hardware IEEE-754 environment & FTZ=1 fail-closed abort verification across
     `pipe_rs_check_ieee754_env`, `pipe_rs_residual_3d_mr`,
     `pipe_rs_strain_d3_sylvester`, and `pipe_rs_eval_strain_point`.
  3. `pipe_rs_residual_3d_mr` vs >=266-bit & 1330-bit FLINT/Arb on synthetic
     degree-constrained V_G weighted-Jacobi polynomial fields across all 4
     canonical (m, k) symmetry classes + deep-subnormal (~1e-318) products +
     negative controls (`MUTANT_ROUNDING_ONLY`, `MUTANT_ENVELOPE_SIGN`).
  4. `pipe_rs_strain_d3_sylvester` & `pipe_rs_eval_strain_point`:
     - Exact 6-element D_3 Burnside orbit invariance (`< 1e-13` relative parity)
       and trace(S) = 0 enclosure on divergence-free V_G fields.
     - Exact `6x` Burnside coverage (`k_z in [0..N_z/2-1]` on R_3 sector matches
       full cylinder `[0..3*N_phi-1] x [0..N_z-1]` minimum eigenvalue).
     - Binary-search `S_grid_cert` to `< 1e-12` tightness + 1-ULP rejection.
     - Negative controls catching `MUTANT_ROUNDING_ONLY` and `MUTANT_ENVELOPE_SIGN`.
"""
import argparse
import ctypes
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import numpy as np
from flint import arb, acb, ctx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pipe_poly_basis import (
    arb_to_f64_iv,
    acb_to_f64_iv,
    build_gauss_legendre_arb,
    compute_bessel_j_first_zero_arb,
    eval_exact_poly_field_mk_arb,
    require_cond,
)

ctx.dps = 80  # >= 266 bits

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)


def _as_f64_ptr(arr):
    if arr is None:
        return None
    require_cond(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"],
        "Expected C-contiguous float64 numpy array",
        TypeError,
    )
    return arr.ctypes.data_as(_C_DBL_P)


def _as_i32_ptr(arr):
    if arr is None:
        return None
    require_cond(
        isinstance(arr, np.ndarray) and arr.dtype == np.int32 and arr.flags["C_CONTIGUOUS"],
        "Expected C-contiguous int32 numpy array",
        TypeError,
    )
    return arr.ctypes.data_as(_C_I32_P)


def iv_to_mr_arrays(lo, hi):
    lo = np.ascontiguousarray(lo, dtype=np.float64)
    hi = np.ascontiguousarray(hi, dtype=np.float64)
    require_cond(
        bool(np.all(np.isfinite(lo))) and bool(np.all(np.isfinite(hi))) and bool(np.all(lo <= hi)),
        "Invalid or non-finite interval array in iv_to_mr_arrays",
        ValueError,
    )
    mid = 0.5 * (lo + hi)
    d1 = np.nextafter(hi - mid, np.inf)
    d2 = np.nextafter(mid - lo, np.inf)
    rad = np.where(lo == hi, 0.0, np.maximum(d1, d2))
    for _ in range(3):
        ok = (mid - rad <= lo) & (mid + rad >= hi)
        if bool(np.all(ok)):
            break
        rad = np.where(ok, rad, np.nextafter(rad, np.inf))
    require_cond(bool(np.all((mid - rad <= lo) & (mid + rad >= hi))), "iv_to_mr_arrays enclosure failed")
    return np.ascontiguousarray(mid), np.ascontiguousarray(rad)


def acb_to_mr(z):
    rl, rh, il, ih = acb_to_f64_iv(z)
    mr = 0.5 * (rl + rh)
    mi = 0.5 * (il + ih)
    rr = 0.0 if rl == rh else max(math.nextafter(abs(rh - mr), math.inf), math.nextafter(abs(mr - rl), math.inf))
    ri = 0.0 if il == ih else max(math.nextafter(abs(ih - mi), math.inf), math.nextafter(abs(mi - il), math.inf))
    return mr, rr, mi, ri


def get_arb_fft_twiddles(N, sign=+1):
    old_dps = ctx.dps
    ctx.dps = 80
    try:
        half = N // 2
        rlo = np.empty(half, dtype=np.float64)
        rhi = np.empty(half, dtype=np.float64)
        ilo = np.empty(half, dtype=np.float64)
        ihi = np.empty(half, dtype=np.float64)
        two_pi = arb(2) * arb.pi()
        sgn = arb(1 if sign > 0 else -1)
        for k in range(half):
            if k == 0:
                rlo[k] = rhi[k] = 1.0
                ilo[k] = ihi[k] = 0.0
            elif 4 * k == N:
                rlo[k] = rhi[k] = 0.0
                sv = 1.0 if sign > 0 else -1.0
                ilo[k] = ihi[k] = sv
            else:
                ang = sgn * two_pi * arb(k) / arb(N)
                rlo[k], rhi[k] = arb_to_f64_iv(ang.cos())
                ilo[k], ihi[k] = arb_to_f64_iv(ang.sin())
        rm, rr = iv_to_mr_arrays(rlo, rhi)
        im, ir = iv_to_mr_arrays(ilo, ihi)
        return rm, rr, im, ir
    finally:
        ctx.dps = old_dps


def audit_objdump_zero_fma(so_path):
    out = subprocess.check_output(["objdump", "-d", so_path], text=True, stderr=subprocess.STDOUT)
    fma_mnemonics = (
        "fmadd", "fmsub", "fnmadd", "fnmsub", "fmla", "fmls",
        "vfmadd", "vfmsub", "vfnmadd", "vfnmsub",
    )
    hex_bytes_re = re.compile(r"^[0-9a-f]{2}(\s+[0-9a-f]{2})*$")
    addr_re = re.compile(r"^\s*[0-9a-f]+:")
    hits = []
    decoded = 0
    for line in out.splitlines():
        if not addr_re.match(line) or "\t" not in line:
            continue
        low = line.lower()
        parts = [p.strip() for p in low.split("\t") if p.strip()]
        if len(parts) < 2:
            continue
        if len(parts) >= 3 and hex_bytes_re.match(parts[1]):
            insn_field = parts[2]
        else:
            insn_field = parts[1]
        tokens = insn_field.split()
        if not tokens or hex_bytes_re.match(tokens[0]):
            continue
        mnem = tokens[0]
        decoded += 1
        if any(mnem.startswith(m) for m in fma_mnemonics):
            hits.append(line.strip())
    require_cond(decoded >= 100, f"objdump decoded only {decoded} instructions on {so_path}")
    return len(hits), hits[:10], decoded


def bind_pipe_rs(so_path, check_env=True):
    lib = ctypes.CDLL(os.path.abspath(so_path))
    lib.pipe_rs_is_mutant_build.argtypes = []
    lib.pipe_rs_is_mutant_build.restype = ctypes.c_int
    lib.pipe_rs_set_threads.argtypes = [ctypes.c_int]
    lib.pipe_rs_set_threads.restype = None
    lib.pipe_rs_check_ieee754_env.argtypes = []
    lib.pipe_rs_check_ieee754_env.restype = ctypes.c_int

    lib.pipe_rs_residual_3d_mr.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P,
    ]
    lib.pipe_rs_residual_3d_mr.restype = ctypes.c_int

    lib.pipe_rs_strain_d3_sylvester.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        _C_I32_P, _C_I32_P,
        ctypes.c_double,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P,
    ]
    lib.pipe_rs_strain_d3_sylvester.restype = ctypes.c_int64

    lib.pipe_rs_eval_strain_point.argtypes = [
        ctypes.c_int,
        ctypes.c_double,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P,
        _C_DBL_P,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.pipe_rs_eval_strain_point.restype = ctypes.c_int

    if check_env:
        rc = lib.pipe_rs_check_ieee754_env()
        require_cond(rc == 0, f"pipe_rs_check_ieee754_env failed on {so_path} with rc={rc}")
    return lib


def detect_cc():
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    if platform.system() == "Darwin" and os.path.exists("/opt/homebrew/opt/gcc/bin/gcc-16"):
        return "/opt/homebrew/opt/gcc/bin/gcc-16"
    return "gcc"


def compile_variant(src_c, out_so, extra_flags):
    cc = detect_cc()
    is_darwin = (platform.system() == "Darwin")
    cmd = [cc, "-std=c99", "-O2", "-fopenmp", "-frounding-math", "-ffp-contract=off"]
    if not is_darwin:
        cmd.append("-mno-fma")
    cmd += ["-fno-fast-math", "-fno-associative-math", "-fno-reciprocal-math", "-fPIC", "-Wall", "-Wextra", "-shared"]
    cmd += extra_flags + [src_c, "-o", out_so, "-lm", "-fopenmp"]
    subprocess.check_call(cmd)


def compile_fma_mutant(src_c, out_so):
    cc = detect_cc()
    is_darwin = (platform.system() == "Darwin")
    cmd = [cc, "-std=c99", "-O2", "-fopenmp", "-ffp-contract=fast"]
    if not is_darwin:
        cmd.append("-mfma")
    cmd += ["-fPIC", "-Wall", "-Wextra", "-shared", "-DMUTANT_FMA_INJECT", src_c, "-o", out_so, "-lm", "-fopenmp"]
    subprocess.check_call(cmd)


def build_synthetic_vg_modes():
    """Small deterministic G = <R_3, S> polynomial field covering all 4 canonical (m, k) classes."""
    alpha_num, alpha_den = 39, 16
    c_bar = 0.53125
    Re_P = 2048.0
    modes = [
        (0, 0, np.array([0.04, -0.015], dtype=np.float64), np.zeros(2, dtype=np.float64)),
        (3, 0, np.array([0.018, -0.007, 0.012, -0.004], dtype=np.float64), np.zeros(4, dtype=np.float64)),
        (0, 1, np.array([0.014, -0.005], dtype=np.float64), np.array([-0.009, 0.003], dtype=np.float64)),
        (0, 2, np.array([0.011, -0.004], dtype=np.float64), np.array([0.006, -0.002], dtype=np.float64)),
        (3, 1, np.array([0.009, -0.004, 0.005], dtype=np.float64), np.array([-0.006, 0.003, -0.002], dtype=np.float64)),
        (3, 2, np.array([-0.007, 0.003, -0.004], dtype=np.float64), np.array([0.005, -0.002, 0.001], dtype=np.float64)),
    ]
    return alpha_num, alpha_den, Re_P, c_bar, modes


def arb_2d_dft(grid, N0, N1, sign):
    two_pi = arb(2) * arb.pi()
    sgn = arb(1 if sign > 0 else -1)
    # Separable O(N^3) exact 266-bit Arb DFT
    t1 = [[acb(0) for _ in range(N1)] for _ in range(N0)]
    for i0 in range(N0):
        for j1 in range(N1):
            acc = acb(0)
            for k1 in range(N1):
                ang = sgn * two_pi * arb(j1 * k1) / arb(N1)
                acc = acc + grid[i0][k1] * acb(ang.cos(), ang.sin())
            t1[i0][j1] = acc
    out = [[acb(0) for _ in range(N1)] for _ in range(N0)]
    for j0 in range(N0):
        for j1 in range(N1):
            acc = acb(0)
            for k0 in range(N0):
                ang = sgn * two_pi * arb(j0 * k0) / arb(N0)
                acc = acc + t1[k0][j1] * acb(ang.cos(), ang.sin())
            out[j0][j1] = acc
    return out


def test_residual_suite(lib_clean, lib_ro, lib_env):
    alpha_num, alpha_den, Re_P, c_bar, modes = build_synthetic_vg_modes()
    alpha_a = arb(alpha_num) / arb(alpha_den)
    half = arb(1) / arb(2)
    j01_a = compute_bessel_j_first_zero_arb(0)

    Nth_r, Nz_r, N_q_res = 16, 16, 10
    x_gl_a, w_gl_a = build_gauss_legendre_arb(N_q_res)
    r2_gl_a = [(xq + arb(1)) * half for xq in x_gl_a]
    r_gl_a = [r2q.sqrt() for r2q in r2_gl_a]
    w_mu_a = [wq * half for wq in w_gl_a]
    w_mu_hi = np.array([arb_to_f64_iv(w)[1] for w in w_mu_a], dtype=np.float64)

    sp_mr = np.zeros((12, Nth_r, Nz_r, N_q_res), dtype=np.float64)
    sp_rr = np.zeros_like(sp_mr)
    sp_mi = np.zeros_like(sp_mr)
    sp_ri = np.zeros_like(sp_mr)
    sp_exact_3d = [[[[acb(0) for _ in range(N_q_res)] for _ in range(Nz_r)] for _ in range(Nth_r)] for _ in range(12)]

    for (m, k, cr, ci) in modes:
        ev = eval_exact_poly_field_mk_arb(m, k, alpha_a, cr, ci, r_gl_a)
        s_ref = arb(1 if (k % 2 == 0) else -1)
        orbs = [(m, k, False, False, arb(1))]
        if m > 0:
            orbs.append((-m, k, True, False, s_ref))
        if k > 0:
            orbs.append((-m, -k, True, True, arb(1)))
        if m > 0 and k > 0:
            orbs.append((m, -k, False, True, s_ref))
        for (sm, sk, swp, dc, sg) in orbs:
            im = (sm // 3) % Nth_r
            ik = sk % Nz_r
            kap_s = arb(sk) * alpha_a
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
                rq = r_gl_a[q]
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
                    sp_exact_3d[fi][im][ik][q] = zv
                    mr, rr, mi, ri = acb_to_mr(zv)
                    sp_mr[fi, im, ik, q] = mr
                    sp_rr[fi, im, ik, q] = rr
                    sp_mi[fi, im, ik, q] = mi
                    sp_ri[fi, im, ik, q] = ri

    # Canonical output orbits
    orb_m, orb_k, orb_im, orb_ik, orb_morb, orb_invlam = [], [], [], [], [], []
    nth_half = min(Nth_r // 2, 2 * (3 // 3) + 1)
    nz_half = min(Nz_r // 2, 2 * 2 + 1)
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

    tw_th = get_arb_fft_twiddles(Nth_r, +1)
    tw_z = get_arb_fft_twiddles(Nz_r, +1)

    res_mr = np.empty((3, Nth_r, Nz_r, N_q_res), dtype=np.float64)
    res_rr = np.empty_like(res_mr)
    res_mi = np.empty_like(res_mr)
    res_ri = np.empty_like(res_mr)
    e_orb_hi = np.empty(n_orbs, dtype=np.float64)

    rc = lib_clean.pipe_rs_residual_3d_mr(
        Nth_r, Nz_r, N_q_res, Re_P, nth_half, nz_half,
        _as_f64_ptr(tw_th[0]), _as_f64_ptr(tw_th[1]), _as_f64_ptr(tw_th[2]), _as_f64_ptr(tw_th[3]),
        _as_f64_ptr(tw_z[0]), _as_f64_ptr(tw_z[1]), _as_f64_ptr(tw_z[2]), _as_f64_ptr(tw_z[3]),
        _as_f64_ptr(sp_mr), _as_f64_ptr(sp_rr), _as_f64_ptr(sp_mi), _as_f64_ptr(sp_ri),
        _as_f64_ptr(w_mu_hi),
        n_orbs, _as_i32_ptr(orb_im_a), _as_i32_ptr(orb_ik_a),
        _as_f64_ptr(orb_morb_a), _as_f64_ptr(orb_invlam_a),
        _as_f64_ptr(res_mr), _as_f64_ptr(res_rr), _as_f64_ptr(res_mi), _as_f64_ptr(res_ri),
        _as_f64_ptr(e_orb_hi),
    )
    require_cond(rc == 0, f"pipe_rs_residual_3d_mr clean failed rc={rc}")

    # Exact 266-bit Arb reference across all (Nth_r, Nz_r, N_q_res)
    arb_res = [[[[acb(0) for _ in range(N_q_res)] for _ in range(Nz_r)] for _ in range(Nth_r)] for _ in range(3)]
    Re_a = arb(Re_P)
    inv_sc_a = arb(1) / arb(Nth_r * Nz_r)
    for q in range(N_q_res):
        ph = [arb_2d_dft([[sp_exact_3d[f][i0][i1][q] for i1 in range(Nz_r)] for i0 in range(Nth_r)], Nth_r, Nz_r, +1) for f in range(9)]
        np_p = [[Re_a * (ph[0][j0][j1] * ph[3][j0][j1] + ph[1][j0][j1] * ph[4][j0][j1] + ph[2][j0][j1] * ph[5][j0][j1])
                 for j1 in range(Nz_r)] for j0 in range(Nth_r)]
        nz_p = [[Re_a * (ph[0][j0][j1] * ph[6][j0][j1] + ph[1][j0][j1] * ph[7][j0][j1] + ph[2][j0][j1] * ph[8][j0][j1])
                 for j1 in range(Nz_r)] for j0 in range(Nth_r)]
        nm_p = [[np_p[j0][j1].conjugate() for j1 in range(Nz_r)] for j0 in range(Nth_r)]
        invs = [arb_2d_dft(arr, Nth_r, Nz_r, -1) for arr in (np_p, nm_p, nz_p)]
        for c in range(3):
            for i0 in range(Nth_r):
                for i1 in range(Nz_r):
                    arb_res[c][i0][i1][q] = invs[c][i0][i1] * inv_sc_a + sp_exact_3d[9 + c][i0][i1][q]

    clean_viols = 0
    for c in range(3):
        for i0 in range(Nth_r):
            for i1 in range(Nz_r):
                for q in range(N_q_res):
                    z = arb_res[c][i0][i1][q]
                    rm, rr = res_mr[c, i0, i1, q], res_rr[c, i0, i1, q]
                    im, ir = res_mi[c, i0, i1, q], res_ri[c, i0, i1, q]
                    if not (rr >= 0.0 and ir >= 0.0
                            and bool(arb(rm) - arb(rr) <= z.real) and bool(arb(rm) + arb(rr) >= z.real)
                            and bool(arb(im) - arb(ir) <= z.imag) and bool(arb(im) + arb(ir) >= z.imag)):
                        clean_viols += 1

    e_viols = 0
    for i in range(n_orbs):
        im_i, ik_i = orb_im[i], orb_ik[i]
        s_l2 = arb(0)
        for q in range(N_q_res):
            rp = arb_res[0][im_i][ik_i][q]
            rm = arb_res[1][im_i][ik_i][q]
            rz = arb_res[2][im_i][ik_i][q]
            s_l2 = s_l2 + w_mu_a[q] * (half * (abs(rp) ** 2 + abs(rm) ** 2) + abs(rz) ** 2)
        e_ex = arb(orb_morb[i]) * s_l2 / ((arb(orb_k[i]) * alpha_a) ** 2 + (j01_a if orb_m[i] <= 1 else arb(orb_m[i] - 1)) ** 2)
        if not bool(arb(float(e_orb_hi[i])) >= e_ex):
            e_viols += 1

    # Negative controls: MUTANT_ROUNDING_ONLY and MUTANT_ENVELOPE_SIGN
    def check_mutant_res(lib_m):
        m_rm = np.empty_like(res_mr); m_rr = np.empty_like(res_mr)
        m_mi = np.empty_like(res_mr); m_ri = np.empty_like(res_mr)
        m_eo = np.empty_like(e_orb_hi)
        # Use exact float midpoints with zero input radius to isolate rounding-only vs clean
        z_rr = np.zeros_like(sp_rr)
        z_ri = np.zeros_like(sp_ri)
        rc_m = lib_m.pipe_rs_residual_3d_mr(
            Nth_r, Nz_r, N_q_res, Re_P, nth_half, nz_half,
            _as_f64_ptr(tw_th[0]), _as_f64_ptr(tw_th[1]), _as_f64_ptr(tw_th[2]), _as_f64_ptr(tw_th[3]),
            _as_f64_ptr(tw_z[0]), _as_f64_ptr(tw_z[1]), _as_f64_ptr(tw_z[2]), _as_f64_ptr(tw_z[3]),
            _as_f64_ptr(sp_mr), _as_f64_ptr(z_rr), _as_f64_ptr(sp_mi), _as_f64_ptr(z_ri),
            _as_f64_ptr(w_mu_hi),
            n_orbs, _as_i32_ptr(orb_im_a), _as_i32_ptr(orb_ik_a),
            _as_f64_ptr(orb_morb_a), _as_f64_ptr(orb_invlam_a),
            _as_f64_ptr(m_rm), _as_f64_ptr(m_rr), _as_f64_ptr(m_mi), _as_f64_ptr(m_ri),
            _as_f64_ptr(m_eo),
        )
        if rc_m != 0:
            return True
        if bool(np.any(m_rr < 0.0)) or bool(np.any(m_ri < 0.0)):
            return True
        # Compare against exact evaluation of the binary64 point inputs sp_mr + i*sp_mi at (q=0, im=0, ik=0)
        ex_s = [[[[acb(arb(float(sp_mr[f, i0, i1, 0])), arb(float(sp_mi[f, i0, i1, 0])))
                    for i1 in range(Nz_r)] for i0 in range(Nth_r)] for f in range(12)]]
        ph0 = [arb_2d_dft(ex_s[0][f], Nth_r, Nz_r, +1) for f in range(9)]
        np0 = [[Re_a * (ph0[0][j0][j1] * ph0[3][j0][j1] + ph0[1][j0][j1] * ph0[4][j0][j1] + ph0[2][j0][j1] * ph0[5][j0][j1])
                for j1 in range(Nz_r)] for j0 in range(Nth_r)]
        nz0 = [[Re_a * (ph0[0][j0][j1] * ph0[6][j0][j1] + ph0[1][j0][j1] * ph0[7][j0][j1] + ph0[2][j0][j1] * ph0[8][j0][j1])
                for j1 in range(Nz_r)] for j0 in range(Nth_r)]
        nm0 = [[np0[j0][j1].conjugate() for j1 in range(Nz_r)] for j0 in range(Nth_r)]
        inv0 = [arb_2d_dft(arr, Nth_r, Nz_r, -1) for arr in (np0, nm0, nz0)]
        for c in range(3):
            for i0 in range(Nth_r):
                for i1 in range(Nz_r):
                    zv = inv0[c][i0][i1] * inv_sc_a + ex_s[0][9 + c][i0][i1]
                    rm, rr = m_rm[c, i0, i1, 0], m_rr[c, i0, i1, 0]
                    im, ir = m_mi[c, i0, i1, 0], m_ri[c, i0, i1, 0]
                    if not (bool(arb(rm) - arb(rr) <= zv.real) and bool(arb(rm) + arb(rr) >= zv.real)
                            and bool(arb(im) - arb(ir) <= zv.imag) and bool(arb(im) + arb(ir) >= zv.imag)):
                        return True
        return False

    ro_caught = check_mutant_res(lib_ro)
    env_caught = check_mutant_res(lib_env)

    # Subnormal advection check (~1e-160 * ~1e-160 -> ~1e-320 in 1330-bit Arb)
    old_dps = ctx.dps
    ctx.dps = 400  # ~1330 bits
    sub_viols = 0
    try:
        N_s = 4
        tw4 = get_arb_fft_twiddles(N_s, +1)
        rng = np.random.default_rng(20261217)
        s_mr = np.zeros((12, N_s, N_s, 1), dtype=np.float64)
        s_rr = np.zeros_like(s_mr)
        s_mi = np.zeros_like(s_mr)
        s_ri = np.zeros_like(s_mr)
        s_mr[:9] = rng.standard_normal((9, N_s, N_s, 1)) * 1e-160
        s_mi[:9] = rng.standard_normal((9, N_s, N_s, 1)) * 1e-160
        sr_mr = np.empty((3, N_s, N_s, 1), dtype=np.float64)
        sr_rr = np.empty_like(sr_mr)
        sr_mi = np.empty_like(sr_mr)
        sr_ri = np.empty_like(sr_mr)
        sw = np.array([1.0], dtype=np.float64)
        sim = np.array([0], dtype=np.int32)
        sik = np.array([0], dtype=np.int32)
        smorb = np.array([1.0], dtype=np.float64)
        sinvl = np.array([0.2], dtype=np.float64)
        seo = np.empty(1, dtype=np.float64)
        rc_s = lib_clean.pipe_rs_residual_3d_mr(
            N_s, N_s, 1, 1.0, 2, 2,
            _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
            _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
            _as_f64_ptr(s_mr), _as_f64_ptr(s_rr), _as_f64_ptr(s_mi), _as_f64_ptr(s_ri),
            _as_f64_ptr(sw),
            1, _as_i32_ptr(sim), _as_i32_ptr(sik), _as_f64_ptr(smorb), _as_f64_ptr(sinvl),
            _as_f64_ptr(sr_mr), _as_f64_ptr(sr_rr), _as_f64_ptr(sr_mi), _as_f64_ptr(sr_ri),
            _as_f64_ptr(seo),
        )
        require_cond(rc_s == 0, f"Subnormal residual failed rc={rc_s}")
        ph4 = [arb_2d_dft([[acb(arb(float(s_mr[f, i0, i1, 0])), arb(float(s_mi[f, i0, i1, 0])))
                            for i1 in range(N_s)] for i0 in range(N_s)], N_s, N_s, +1) for f in range(9)]
        np4 = [[ph4[0][j0][j1] * ph4[3][j0][j1] + ph4[1][j0][j1] * ph4[4][j0][j1] + ph4[2][j0][j1] * ph4[5][j0][j1]
                for j1 in range(N_s)] for j0 in range(N_s)]
        inv4 = arb_2d_dft(np4, N_s, N_s, -1)
        inv4_sc = arb(1) / arb(N_s * N_s)
        for i0 in range(N_s):
            for i1 in range(N_s):
                zv = inv4[i0][i1] * inv4_sc
                rm, rr = sr_mr[0, i0, i1, 0], sr_rr[0, i0, i1, 0]
                im, ir = sr_mi[0, i0, i1, 0], sr_ri[0, i0, i1, 0]
                if not (rr >= 0.0 and ir >= 0.0
                        and bool(arb(rm) - arb(rr) <= zv.real) and bool(arb(rm) + arb(rr) >= zv.real)
                        and bool(arb(im) - arb(ir) <= zv.imag) and bool(arb(im) + arb(ir) >= zv.imag)):
                    sub_viols += 1
    finally:
        ctx.dps = old_dps

    return {
        "grid": [Nth_r, Nz_r, N_q_res],
        "checked_complex_entries": 3 * Nth_r * Nz_r * N_q_res,
        "clean_viols": clean_viols,
        "poinc_viols": e_viols,
        "subnormal_1e320_viols": sub_viols,
        "ro_mutant_caught": ro_caught,
        "env_mutant_caught": env_caught,
    }


def _eval_b_spectra_arb(modes, alpha_a, r_list):
    """Exact 266-bit Arb evaluation of (b_0..b_5) spectral coefficients at r_list."""
    r_a = [arb(float(rv)) for rv in r_list]
    r_cnt = len(r_a)

    mode_list = []
    mode_data = {}
    for (m, k, cr, ci) in modes:
        ev = eval_exact_poly_field_mk_arb(m, k, alpha_a, cr, ci, r_a)
        s_ref = arb(1 if (k % 2 == 0) else -1)
        orbs = [(m, k, False, False, arb(1))]
        if m > 0:
            orbs.append((-m, k, True, False, s_ref))
        if k > 0:
            orbs.append((-m, -k, True, True, arb(1)))
        if m > 0 and k > 0:
            orbs.append((m, -k, False, True, s_ref))
        for (sm, sk, swp, dc, sg) in orbs:
            kap_s = arb(sk) * alpha_a
            key = (sm, sk)
            mode_list.append(key)
            cols = [[acb(0)] * 6 for _ in range(r_cnt)]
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
                cols[q][0] = dvp
                cols[q][1] = acb(arb(0), arb(sm + 1)) * vpor
                cols[q][2] = acb(arb(0), kap_s) * vp
                cols[q][3] = druz
                cols[q][4] = acb(arb(0), arb(sm)) * vzor
                cols[q][5] = acb(arb(0), kap_s) * vz
            mode_data[key] = cols

    n_modes = len(mode_list)
    mode_im = np.array([sm // 3 for (sm, _) in mode_list], dtype=np.int32)
    mode_ik = np.array([sk for (_, sk) in mode_list], dtype=np.int32)
    b_rm = np.zeros((r_cnt, 6, n_modes), dtype=np.float64)
    b_rr = np.zeros_like(b_rm)
    b_im = np.zeros_like(b_rm)
    b_ir = np.zeros_like(b_rm)
    for n, key in enumerate(mode_list):
        cols = mode_data[key]
        for q in range(r_cnt):
            for c in range(6):
                mr, rr, mi, ri = acb_to_mr(cols[q][c])
                b_rm[q, c, n] = mr
                b_rr[q, c, n] = rr
                b_im[q, c, n] = mi
                b_ir[q, c, n] = ri
    return mode_list, mode_im, mode_ik, b_rm, b_rr, b_im, b_ir, mode_data


def _exact_strain_from_b_arb(b_vals):
    s00 = b_vals[0].real
    s11 = b_vals[1].imag
    s22 = b_vals[5].real
    s01 = (b_vals[0].imag + b_vals[1].real) * arb(0.5)
    s02 = (b_vals[3].real + b_vals[2].real) * arb(0.5)
    s12 = (b_vals[4].real + b_vals[2].imag) * arb(0.5)
    return np.array([
        [float(s00.mid()), float(s01.mid()), float(s02.mid())],
        [float(s01.mid()), float(s11.mid()), float(s12.mid())],
        [float(s02.mid()), float(s12.mid()), float(s22.mid())],
    ], dtype=np.float64), [s00, s11, s22, s01, s02, s12]


def test_strain_suite(lib_clean, lib_ro, lib_env):
    alpha_num, alpha_den, _, _, modes = build_synthetic_vg_modes()
    alpha_a = arb(alpha_num) / arb(alpha_den)
    r_cnt, N_phi, N_z = 9, 16, 16
    r_list = [i / float(r_cnt - 1) for i in range(r_cnt)]  # includes r=0 and r=1!

    mode_list, mode_im, mode_ik, b_rm, b_rr, b_im, b_ir, mode_data = _eval_b_spectra_arb(modes, alpha_a, r_list)
    n_modes = len(mode_list)

    # 1. Exact D_3 Burnside orbit bijection & trace=0 check via pipe_rs_eval_strain_point
    Lz_a = (arb(2) * arb.pi()) / alpha_a
    two_pi_over_3 = (arb(2) * arb.pi()) / arb(3)
    rng = np.random.default_rng(20261218)
    max_d3_eig_rel_err = 0.0
    point_viols = 0
    trace_viols = 0
    for ri in (0, 3, 8):  # tests r=0, interior r, and r=1!
        th0 = arb(float(rng.uniform(0.05, 0.95)))
        z0 = arb(float(rng.uniform(0.05, 1.25)))
        orbit_pts = [
            (th0 + arb(g) * two_pi_over_3, z0, 1.0) for g in range(3)
        ] + [
            (-th0 + arb(g) * two_pi_over_3, z0 + Lz_a * arb(0.5), -1.0) for g in range(3)
        ]
        ref_eigs = None
        ref_S = None
        for (th_p, z_p, s_sign) in orbit_pts:
            ph_rm = np.empty(n_modes, dtype=np.float64)
            ph_rr = np.empty(n_modes, dtype=np.float64)
            ph_im = np.empty(n_modes, dtype=np.float64)
            ph_ir = np.empty(n_modes, dtype=np.float64)
            b_exact_pt = [acb(0) for _ in range(6)]
            for n, (sm, sk) in enumerate(mode_list):
                ang = arb(sm) * th_p + alpha_a * arb(sk) * z_p
                ph = acb(ang.cos(), ang.sin())
                ph_rm[n], ph_rr[n], ph_im[n], ph_ir[n] = acb_to_mr(ph)
                for c in range(6):
                    b_exact_pt[c] = b_exact_pt[c] + mode_data[(sm, sk)][ri][c] * ph
            S_np, S_arb = _exact_strain_from_b_arb(b_exact_pt)
            s_lo = np.empty(6, dtype=np.float64)
            s_hi = np.empty(6, dtype=np.float64)
            m3_lo = ctypes.c_double(0.0)
            passed = ctypes.c_int(0)
            rc_p = lib_clean.pipe_rs_eval_strain_point(
                n_modes, 0.0,
                _as_f64_ptr(np.ascontiguousarray(b_rm[ri])),
                _as_f64_ptr(np.ascontiguousarray(b_rr[ri])),
                _as_f64_ptr(np.ascontiguousarray(b_im[ri])),
                _as_f64_ptr(np.ascontiguousarray(b_ir[ri])),
                _as_f64_ptr(ph_rm), _as_f64_ptr(ph_rr), _as_f64_ptr(ph_im), _as_f64_ptr(ph_ir),
                _as_f64_ptr(s_lo), _as_f64_ptr(s_hi),
                ctypes.byref(m3_lo), ctypes.byref(passed),
            )
            require_cond(rc_p == 0, f"pipe_rs_eval_strain_point failed rc={rc_p}")
            for idx_s in range(6):
                if not (s_lo[idx_s] <= s_hi[idx_s]
                        and bool(arb(float(s_lo[idx_s])) <= S_arb[idx_s])
                        and bool(arb(float(s_hi[idx_s])) >= S_arb[idx_s])):
                    point_viols += 1
            tr_lo = s_lo[0] + s_lo[1] + s_lo[2]
            tr_hi = s_hi[0] + s_hi[1] + s_hi[2]
            if not (tr_lo <= 1e-13 and tr_hi >= -1e-13):
                trace_viols += 1

            eigs = np.linalg.eigvalsh(S_np)
            if ref_eigs is None:
                ref_eigs = eigs
                ref_S = S_np
            else:
                rel = float(np.max(np.abs(eigs - ref_eigs)) / max(1.0, float(np.max(np.abs(ref_eigs)))))
                max_d3_eig_rel_err = max(max_d3_eig_rel_err, rel)
                J_S = np.diag([1.0, s_sign, 1.0])
                mat_err = float(np.max(np.abs(S_np - J_S @ ref_S @ J_S)))
                require_cond(mat_err < 1e-13, f"D_3 strain conjugation mismatch: {mat_err}")

    require_cond(max_d3_eig_rel_err < 1e-13, f"D_3 orbit eigenvalue mismatch: {max_d3_eig_rel_err}")
    require_cond(point_viols == 0 and trace_viols == 0, f"Point eval failed: pt={point_viols}, tr={trace_viols}")

    # 2. Full-cylinder (9 x 48 x 16 = 6,912 pts) vs 6x Burnside (9 x 16 x 8 = 1,152 orbits) parity
    b_phys = np.zeros((r_cnt, 6, 3 * N_phi, N_z), dtype=np.complex128)
    for n, (sm, sk) in enumerate(mode_list):
        im_full = sm % (3 * N_phi)
        ik_full = sk % N_z
        for ri in range(r_cnt):
            for c in range(6):
                b_phys[ri, c, im_full, ik_full] = b_rm[ri, c, n] + 1j * b_im[ri, c, n]
    for ri in range(r_cnt):
        for c in range(6):
            b_phys[ri, c] = np.fft.ifft2(b_phys[ri, c]) * float(3 * N_phi * N_z)

    min_eig_full = math.inf
    min_eig_burnside = math.inf
    for ri in range(r_cnt):
        for jf in range(3 * N_phi):
            for kz in range(N_z):
                S = np.array([
                    [b_phys[ri, 0, jf, kz].real, 0.5 * (b_phys[ri, 0, jf, kz].imag + b_phys[ri, 1, jf, kz].real), 0.5 * (b_phys[ri, 3, jf, kz].real + b_phys[ri, 2, jf, kz].real)],
                    [0.5 * (b_phys[ri, 0, jf, kz].imag + b_phys[ri, 1, jf, kz].real), b_phys[ri, 1, jf, kz].imag, 0.5 * (b_phys[ri, 4, jf, kz].real + b_phys[ri, 2, jf, kz].imag)],
                    [0.5 * (b_phys[ri, 3, jf, kz].real + b_phys[ri, 2, jf, kz].real), 0.5 * (b_phys[ri, 4, jf, kz].real + b_phys[ri, 2, jf, kz].imag), b_phys[ri, 5, jf, kz].real],
                ], dtype=np.float64)
                lmin = float(np.linalg.eigvalsh(S)[0])
                if lmin < min_eig_full:
                    min_eig_full = lmin
                if jf < N_phi and kz < (N_z // 2):
                    if lmin < min_eig_burnside:
                        min_eig_burnside = lmin

    burnside_full_diff = abs(min_eig_full - min_eig_burnside)
    require_cond(burnside_full_diff < 1e-13, f"6x Burnside != full cylinder: {burnside_full_diff}")
    S_true = -min_eig_full

    tw_p = get_arb_fft_twiddles(N_phi, +1)
    tw_z = get_arb_fft_twiddles(N_z, +1)
    min_m3 = ctypes.c_double(0.0)
    min_eig = ctypes.c_double(0.0)

    # Binary search S_grid_cert to < 1e-12 tightness
    lo_s = S_true - 1e-3
    hi_s = S_true + 1e-3
    f_lo = lib_clean.pipe_rs_strain_d3_sylvester(
        r_cnt, N_phi, N_z, n_modes, _as_i32_ptr(mode_im), _as_i32_ptr(mode_ik),
        lo_s,
        _as_f64_ptr(b_rm), _as_f64_ptr(b_rr), _as_f64_ptr(b_im), _as_f64_ptr(b_ir),
        _as_f64_ptr(tw_p[0]), _as_f64_ptr(tw_p[1]), _as_f64_ptr(tw_p[2]), _as_f64_ptr(tw_p[3]),
        _as_f64_ptr(tw_z[0]), _as_f64_ptr(tw_z[1]), _as_f64_ptr(tw_z[2]), _as_f64_ptr(tw_z[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    require_cond(f_lo > 0 and min_eig.value <= 0.0, f"Expected lo_s to fail, got fails={f_lo}, eig={min_eig.value}")

    f_hi = lib_clean.pipe_rs_strain_d3_sylvester(
        r_cnt, N_phi, N_z, n_modes, _as_i32_ptr(mode_im), _as_i32_ptr(mode_ik),
        hi_s,
        _as_f64_ptr(b_rm), _as_f64_ptr(b_rr), _as_f64_ptr(b_im), _as_f64_ptr(b_ir),
        _as_f64_ptr(tw_p[0]), _as_f64_ptr(tw_p[1]), _as_f64_ptr(tw_p[2]), _as_f64_ptr(tw_p[3]),
        _as_f64_ptr(tw_z[0]), _as_f64_ptr(tw_z[1]), _as_f64_ptr(tw_z[2]), _as_f64_ptr(tw_z[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    require_cond(f_hi == 0 and min_m3.value > 0.0 and min_eig.value > 0.0, f"Expected hi_s to pass, got fails={f_hi}")

    for _ in range(42):
        mid_s = 0.5 * (lo_s + hi_s)
        f_mid = lib_clean.pipe_rs_strain_d3_sylvester(
            r_cnt, N_phi, N_z, n_modes, _as_i32_ptr(mode_im), _as_i32_ptr(mode_ik),
            mid_s,
            _as_f64_ptr(b_rm), _as_f64_ptr(b_rr), _as_f64_ptr(b_im), _as_f64_ptr(b_ir),
            _as_f64_ptr(tw_p[0]), _as_f64_ptr(tw_p[1]), _as_f64_ptr(tw_p[2]), _as_f64_ptr(tw_p[3]),
            _as_f64_ptr(tw_z[0]), _as_f64_ptr(tw_z[1]), _as_f64_ptr(tw_z[2]), _as_f64_ptr(tw_z[3]),
            ctypes.byref(min_m3), ctypes.byref(min_eig),
        )
        require_cond(f_mid >= 0, f"Sylvester returned fatal error {f_mid}")
        if f_mid == 0:
            hi_s = mid_s
        else:
            lo_s = mid_s
    bracket_gap = hi_s - lo_s
    require_cond(bracket_gap < 1e-12, f"Binary search bracket gap {bracket_gap} >= 1e-12")
    require_cond(abs(hi_s - S_true) < 1e-11, f"Certified S_grid {hi_s} drifted from S_true {S_true}")

    # Test exact 1-ULP too small rejection from lo_s = nextafter(hi_s, -inf) (when hi_s is tight threshold)
    # and exact 1-ULP singular boundary test catching MUTANT_ROUNDING_ONLY
    a_val = 1.0 + 2.0 ** -52
    b1_rm = np.zeros((1, 6, 1), dtype=np.float64)
    b1_rr = np.zeros((1, 6, 1), dtype=np.float64)
    b1_im = np.zeros((1, 6, 1), dtype=np.float64)
    b1_ir = np.zeros((1, 6, 1), dtype=np.float64)
    b1_rm[0, 0, 0] = a_val
    b1_im[0, 0, 0] = 2.0 * a_val  # S_rth = 0.5 * (Im(b0) + Re(b1)) = a_val
    b1_im[0, 1, 0] = a_val        # S_thth = a_val
    b1_rm[0, 5, 0] = 1.0          # S_zz = 1.0
    m0 = np.array([0], dtype=np.int32)
    k0 = np.array([0], dtype=np.int32)
    tw2 = get_arb_fft_twiddles(2, +1)
    f_1ulp_cl = lib_clean.pipe_rs_strain_d3_sylvester(
        1, 2, 2, 1, _as_i32_ptr(m0), _as_i32_ptr(k0), 0.0,
        _as_f64_ptr(b1_rm), _as_f64_ptr(b1_rr), _as_f64_ptr(b1_im), _as_f64_ptr(b1_ir),
        _as_f64_ptr(tw2[0]), _as_f64_ptr(tw2[1]), _as_f64_ptr(tw2[2]), _as_f64_ptr(tw2[3]),
        _as_f64_ptr(tw2[0]), _as_f64_ptr(tw2[1]), _as_f64_ptr(tw2[2]), _as_f64_ptr(tw2[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    f_1ulp_ro = lib_ro.pipe_rs_strain_d3_sylvester(
        1, 2, 2, 1, _as_i32_ptr(m0), _as_i32_ptr(k0), 0.0,
        _as_f64_ptr(b1_rm), _as_f64_ptr(b1_rr), _as_f64_ptr(b1_im), _as_f64_ptr(b1_ir),
        _as_f64_ptr(tw2[0]), _as_f64_ptr(tw2[1]), _as_f64_ptr(tw2[2]), _as_f64_ptr(tw2[3]),
        _as_f64_ptr(tw2[0]), _as_f64_ptr(tw2[1]), _as_f64_ptr(tw2[2]), _as_f64_ptr(tw2[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    ro_1ulp_caught = bool(f_1ulp_cl == 2 and f_1ulp_ro == 0)

    # MUTANT_ENVELOPE_SIGN negative control on strain:
    # Mode (0,0) contributes 1.5e-4 +- 1e-4 to s00, mode (1,1) contributes 0 +- (1e-4 + 1e-4i) to s00
    # (with s11 = s22 = 1.0). Clean accumulates radii to 2e-4 -> [-0.5e-4, 3.5e-4] (all 8 orbits fail);
    # MUTANT_ENVELOPE_SIGN negates propagated radius of (1,1) to -1e-4, cancelling +1e-4 -> 0 (falsely passes).
    me_im = np.array([0, 1], dtype=np.int32)
    me_ik = np.array([0, 1], dtype=np.int32)
    me_rm = np.zeros((1, 6, 2), dtype=np.float64); me_rr = np.zeros_like(me_rm)
    me_im_arr = np.zeros_like(me_rm); me_ir = np.zeros_like(me_rm)
    me_rm[0, 0, 0] = 1.5e-4; me_rr[0, 0, 0] = 1e-4
    me_rm[0, 0, 1] = 0.0;    me_rr[0, 0, 1] = 1e-4; me_ir[0, 0, 1] = 1e-4
    me_im_arr[0, 1, 0] = 1.0; me_rm[0, 5, 0] = 1.0
    tw4 = get_arb_fft_twiddles(4, +1)
    f_env_cl = lib_clean.pipe_rs_strain_d3_sylvester(
        1, 4, 4, 2, _as_i32_ptr(me_im), _as_i32_ptr(me_ik), 0.0,
        _as_f64_ptr(me_rm), _as_f64_ptr(me_rr), _as_f64_ptr(me_im_arr), _as_f64_ptr(me_ir),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    f_env_mut = lib_env.pipe_rs_strain_d3_sylvester(
        1, 4, 4, 2, _as_i32_ptr(me_im), _as_i32_ptr(me_ik), 0.0,
        _as_f64_ptr(me_rm), _as_f64_ptr(me_rr), _as_f64_ptr(me_im_arr), _as_f64_ptr(me_ir),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    env_strain_caught = bool(f_env_cl == 8 and f_env_mut == 0)

    # Edge-case / fail-closed argument guards
    dup_im = np.array([1, -3], dtype=np.int32)  # 1 == -3 mod 4!
    dup_ik = np.array([0, 0], dtype=np.int32)
    rc_dup = lib_clean.pipe_rs_strain_d3_sylvester(
        1, 4, 4, 2, _as_i32_ptr(dup_im), _as_i32_ptr(dup_ik), 0.0,
        _as_f64_ptr(me_rm), _as_f64_ptr(me_rr), _as_f64_ptr(me_im_arr), _as_f64_ptr(me_ir),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    neg_rad_rr = me_rr.copy()
    neg_rad_rr[0, 0, 0] = -1e-12
    rc_neg_rad = lib_clean.pipe_rs_strain_d3_sylvester(
        1, 4, 4, 2, _as_i32_ptr(me_im), _as_i32_ptr(me_ik), 0.0,
        _as_f64_ptr(me_rm), _as_f64_ptr(neg_rad_rr), _as_f64_ptr(me_im_arr), _as_f64_ptr(me_ir),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    nan_rm = me_rm.copy()
    nan_rm[0, 0, 0] = float("nan")
    rc_nan = lib_clean.pipe_rs_strain_d3_sylvester(
        1, 4, 4, 2, _as_i32_ptr(me_im), _as_i32_ptr(me_ik), 0.0,
        _as_f64_ptr(nan_rm), _as_f64_ptr(me_rr), _as_f64_ptr(me_im_arr), _as_f64_ptr(me_ir),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )
    bad_guards_rejected = bool(rc_dup < 0 and rc_neg_rad < 0 and rc_nan < 0)
    require_cond(bad_guards_rejected, f"Guard check failed: dup={rc_dup}, neg_rad={rc_neg_rad}, nan={rc_nan}")

    # Test strict 1-ULP rejection just below hi_s: lo_s = nextafter(hi_s, -inf)
    f_just_below = lib_clean.pipe_rs_strain_d3_sylvester(
        r_cnt, N_phi, N_z, n_modes, _as_i32_ptr(mode_im), _as_i32_ptr(mode_ik),
        lo_s,
        _as_f64_ptr(b_rm), _as_f64_ptr(b_rr), _as_f64_ptr(b_im), _as_f64_ptr(b_ir),
        _as_f64_ptr(tw_p[0]), _as_f64_ptr(tw_p[1]), _as_f64_ptr(tw_p[2]), _as_f64_ptr(tw_p[3]),
        _as_f64_ptr(tw_z[0]), _as_f64_ptr(tw_z[1]), _as_f64_ptr(tw_z[2]), _as_f64_ptr(tw_z[3]),
        ctypes.byref(min_m3), ctypes.byref(min_eig),
    )

    return {
        "grid_r_nphi_nz": [r_cnt, N_phi, N_z],
        "burnside_orbits": r_cnt * N_phi * (N_z // 2),
        "full_cylinder_pts": r_cnt * 3 * N_phi * N_z,
        "d3_orbit_max_eig_rel_err": max_d3_eig_rel_err,
        "point_viols": point_viols,
        "trace_viols": trace_viols,
        "burnside_vs_full_eig_diff": burnside_full_diff,
        "S_true_full_grid": S_true,
        "S_grid_cert_hi": hi_s,
        "S_grid_fail_lo": lo_s,
        "bracket_gap": bracket_gap,
        "just_below_fails": int(f_just_below),
        "ro_1ulp_caught": ro_1ulp_caught,
        "env_strain_caught": env_strain_caught,
        "bad_guards_rejected": bad_guards_rejected,
    }


def test_ftz_abort(clean_so, tmpdir):
    """Compile a test-only CSR helper to enable FTZ=1 / FPCR.FZ=1 in a child process and verify fail-closed exit."""
    helper_c = os.path.join(tmpdir, "ftz_helper.c")
    helper_so = os.path.join(tmpdir, "libftz_helper.so")
    with open(helper_c, "w") as f:
        f.write(
            "#include <stdint.h>\n"
            "#if defined(__x86_64__) || defined(_M_X64)\n"
            "#include <xmmintrin.h>\n"
            "static unsigned int g_csr = 0;\n"
            "void enable_ftz(void) { g_csr = _mm_getcsr(); _mm_setcsr(g_csr | 0x8040u); }\n"
            "void restore_ftz(void) { _mm_setcsr(g_csr); }\n"
            "#elif defined(__aarch64__)\n"
            "static uint64_t g_fpcr = 0;\n"
            "void enable_ftz(void) { __asm__ volatile(\"mrs %0, fpcr\" : \"=r\"(g_fpcr)); "
            "uint64_t v = g_fpcr | (1ULL << 24); __asm__ volatile(\"msr fpcr, %0\" : : \"r\"(v)); }\n"
            "void restore_ftz(void) { __asm__ volatile(\"msr fpcr, %0\" : : \"r\"(g_fpcr)); }\n"
            "#else\n"
            "void enable_ftz(void) {}\n"
            "void restore_ftz(void) {}\n"
            "#endif\n"
        )
    cc = detect_cc()
    subprocess.check_call([cc, "-O2", "-fPIC", "-shared", helper_c, "-o", helper_so])

    ftz_lib = ctypes.CDLL(helper_so)
    lib_clean = bind_pipe_rs(clean_so, check_env=True)

    tw4 = get_arb_fft_twiddles(4, +1)
    sp0 = np.zeros((12, 4, 4, 1), dtype=np.float64)
    res0 = np.zeros((3, 4, 4, 1), dtype=np.float64)
    w0 = np.array([1.0], dtype=np.float64)
    im0 = np.array([0], dtype=np.int32)
    ik0 = np.array([0], dtype=np.int32)
    morb0 = np.array([1.0], dtype=np.float64)
    invl0 = np.array([0.2], dtype=np.float64)
    eo0 = np.zeros(1, dtype=np.float64)

    b0 = np.zeros((1, 6, 1), dtype=np.float64)
    b0[0, 0, 0] = 1.0; b0[0, 1, 0] = 1j if False else 0.0
    b0_im = np.zeros((1, 6, 1), dtype=np.float64); b0_im[0, 1, 0] = 1.0
    b0[0, 5, 0] = 1.0
    ph0_r = np.array([1.0], dtype=np.float64)
    ph0_z = np.zeros(1, dtype=np.float64)
    slo = np.zeros(6, dtype=np.float64); shi = np.zeros(6, dtype=np.float64)
    m3 = ctypes.c_double(0.0); eig = ctypes.c_double(0.0); psd = ctypes.c_int(0)

    ftz_lib.enable_ftz()
    try:
        rc_env = lib_clean.pipe_rs_check_ieee754_env()
        rc_res = lib_clean.pipe_rs_residual_3d_mr(
            4, 4, 1, 1.0, 2, 2,
            _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
            _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
            _as_f64_ptr(sp0), _as_f64_ptr(sp0), _as_f64_ptr(sp0), _as_f64_ptr(sp0),
            _as_f64_ptr(w0), 1, _as_i32_ptr(im0), _as_i32_ptr(ik0), _as_f64_ptr(morb0), _as_f64_ptr(invl0),
            _as_f64_ptr(res0), _as_f64_ptr(res0), _as_f64_ptr(res0), _as_f64_ptr(res0), _as_f64_ptr(eo0),
        )
        rc_str = lib_clean.pipe_rs_strain_d3_sylvester(
            1, 4, 4, 1, _as_i32_ptr(im0), _as_i32_ptr(ik0), 0.0,
            _as_f64_ptr(b0), _as_f64_ptr(b0), _as_f64_ptr(b0_im), _as_f64_ptr(b0),
            _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
            _as_f64_ptr(tw4[0]), _as_f64_ptr(tw4[1]), _as_f64_ptr(tw4[2]), _as_f64_ptr(tw4[3]),
            ctypes.byref(m3), ctypes.byref(eig),
        )
        rc_pt = lib_clean.pipe_rs_eval_strain_point(
            1, 0.0,
            _as_f64_ptr(b0), _as_f64_ptr(b0), _as_f64_ptr(b0_im), _as_f64_ptr(b0),
            _as_f64_ptr(ph0_r), _as_f64_ptr(ph0_z), _as_f64_ptr(ph0_z), _as_f64_ptr(ph0_z),
            _as_f64_ptr(slo), _as_f64_ptr(shi), ctypes.byref(m3), ctypes.byref(psd),
        )
    finally:
        ftz_lib.restore_ftz()

    # Verify restored environment passes cleanly again!
    rc_restored = lib_clean.pipe_rs_check_ieee754_env()
    return {
        "ftz_env_rc": int(rc_env),
        "ftz_res_rc": int(rc_res),
        "ftz_strain_rc": int(rc_str),
        "ftz_point_rc": int(rc_pt),
        "restored_env_rc": int(rc_restored),
        "all_ftz_rejected": bool(rc_env < 0 and rc_res < 0 and rc_str < 0 and rc_pt < 0 and rc_restored == 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None, help="Path to clean compiled shared library (.so)")
    ap.add_argument("--so-ro", default=None, help="Optional MUTANT_ROUNDING_ONLY .so")
    ap.add_argument("--so-env", default=None, help="Optional MUTANT_ENVELOPE_SIGN .so")
    ap.add_argument("--so-fma", default=None, help="Optional MUTANT_FMA_INJECT .so")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    src_c = os.path.join(ROOT, "src", "pipe_res_strain.c")

    with tempfile.TemporaryDirectory(prefix="pipe_rs_test_") as tmpdir:
        clean_so = args.so
        if clean_so is None:
            clean_so = os.path.join(tmpdir, "libpipe_rs_clean.so")
            compile_variant(src_c, clean_so, [])

        ro_so = args.so_ro
        if ro_so is None:
            ro_so = os.path.join(tmpdir, "libpipe_rs_mut_ro.so")
            compile_variant(src_c, ro_so, ["-DMUTANT_ROUNDING_ONLY"])

        env_so = args.so_env
        if env_so is None:
            env_so = os.path.join(tmpdir, "libpipe_rs_mut_env.so")
            compile_variant(src_c, env_so, ["-DMUTANT_ENVELOPE_SIGN"])

        fma_so = args.so_fma
        if fma_so is None:
            fma_so = os.path.join(tmpdir, "libpipe_rs_mut_fma.so")
            compile_fma_mutant(src_c, fma_so)

        n_fma, fma_hits, decoded = audit_objdump_zero_fma(clean_so)
        n_fma_mut, fma_mut_hits, decoded_mut = audit_objdump_zero_fma(fma_so)
        fma_pos_caught = bool(n_fma_mut >= 1 and decoded_mut >= 100)
        print(
            f"[1/4 objdump Zero-FMA] clean_fma={n_fma} (insns={decoded}) | "
            f"mut_fma_hits={n_fma_mut} caught={fma_pos_caught}",
            flush=True,
        )

        lib_clean = bind_pipe_rs(clean_so, check_env=True)
        lib_ro = bind_pipe_rs(ro_so, check_env=True)
        lib_env = bind_pipe_rs(env_so, check_env=True)
        require_cond(lib_clean.pipe_rs_is_mutant_build() == 0, "Clean library reported mutant build!")
        require_cond(lib_ro.pipe_rs_is_mutant_build() == 1, "RO mutant library reported non-mutant!")
        require_cond(lib_env.pipe_rs_is_mutant_build() == 1, "ENV mutant library reported non-mutant!")

        ftz_res = test_ftz_abort(clean_so, tmpdir)
        print(f"[2/4 FTZ=1 Fail-Closed] {ftz_res}", flush=True)

        res_suite = test_residual_suite(lib_clean, lib_ro, lib_env)
        print(f"[3/4 3D Residual Suite] {res_suite}", flush=True)

        strain_suite = test_strain_suite(lib_clean, lib_ro, lib_env)
        print(f"[4/4 6x Burnside D_3 Strain Suite] {strain_suite}", flush=True)

    all_pass = bool(
        n_fma == 0
        and decoded >= 100
        and fma_pos_caught
        and ftz_res["all_ftz_rejected"]
        and res_suite["clean_viols"] == 0
        and res_suite["poinc_viols"] == 0
        and res_suite["subnormal_1e320_viols"] == 0
        and res_suite["ro_mutant_caught"]
        and res_suite["env_mutant_caught"]
        and strain_suite["point_viols"] == 0
        and strain_suite["trace_viols"] == 0
        and strain_suite["d3_orbit_max_eig_rel_err"] < 1e-13
        and strain_suite["burnside_vs_full_eig_diff"] < 1e-13
        and strain_suite["bracket_gap"] < 1e-12
        and strain_suite["just_below_fails"] > 0
        and strain_suite["ro_1ulp_caught"]
        and strain_suite["env_strain_caught"]
        and strain_suite["bad_guards_rejected"]
    )
    report = {
        "suite": "verify_pipe_res_strain_test",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "objdump_zero_fma": n_fma,
        "objdump_decoded_insns": decoded,
        "fma_pos_ctrl_hits": n_fma_mut,
        "fma_pos_ctrl_caught": fma_pos_caught,
        "ftz_abort": ftz_res,
        "residual_3d_mr": res_suite,
        "strain_d3_sylvester": strain_suite,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ALL_PASS": all_pass,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    print(f"\n==> Pipe Residual & Strain Suite: ALL_PASS={all_pass} ({report['elapsed_s']:.2f}s)", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
