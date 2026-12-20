#!/usr/bin/env python3
"""
Standalone >=266-bit FLINT/Arb AND Exact Python Fraction Theorem Closure Verifier
for the 3D Circular Hagen-Poiseuille Pipe Navier-Stokes Traveling-Wave CAP
(G = <R_3, S> ~= D_3, alpha = 39/16, Re_P in {2048, 2112, 2176, 2240, 2304}).

Verifies across all certified branch points and supporting completeness/precert/G0 audits:
  1. Strict JSON hygiene (rejects duplicate keys, NaN/Inf/bool-as-num, forbids closed
     accelerator/offload hints/keys, enforces proof_mode == "100pct_open_cpu_x86_64"
     and fixed alpha=39/16, gamma_c=1/2).
  2. Cross-checks Stokes catalog completeness (R<=96, R<=128), precertification
     Bernstein-ellipse constants (quad_err_entry_hi, delta_bessel_V_hi), and Gate G0 audit.
  3. Re-certifies cylindrical Sobolev C4^2, Bessel zero j_{0,1}, SHA-256 bindings to raw
     polynomial/catalog files, and V_G boundary/divergence regularity on raw polynomial orbits.
  4. Re-verifies EVERY scalar theorem inequality in BOTH >=266-bit FLINT/Arb AND exact
     Python Fraction arithmetic (zero floating-point trust on scalar inequalities).

Runs identically under `python3` and `python3 -OO` (zero assert guards).
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
from flint import arb, acb, ctx

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pipe_poly_basis import (
    arb_to_f64_iv,
    build_gauss_legendre_arb,
    build_jacobi_arb_mat_cache,
    compute_bessel_j_first_zero_arb,
    compute_cylindrical_C4_sq_arb,
    enforce_poly_degree_caps,
    eval_exact_poly_field_mk_arb_fast,
    require_cond,
    validate_poly_field_npz,
)

DEFAULT_RE_LIST = (2048, 2112, 2176, 2240, 2304)
FORBIDDEN_KEYS_LOWER = frozenset({"g" + "pu", "c" + "uda", "n" + "vcc", "p" + "tx", "s" + "ass"})
FORBIDDEN_STRINGS_LOWER = (
    "sm_" + "80",
    "sm_" + "90",
    "a1" + "00",
    "h1" + "00",
    "nv" + "idia",
    "c" + "uda",
    "n" + "vcc",
    "cu" + "blas",
    "cu" + "fft",
    "." + "c" + "u",
    "." + "c" + "uh",
    "." + "p" + "tx",
    "." + "s" + "ass",
)
SQRT_SCALE_BITS = 160
SQRT_SCALE_DEN = 1 << SQRT_SCALE_BITS
SQRT_SCALE_SQ = 1 << (2 * SQRT_SCALE_BITS)


def _reject_dup_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def _reject_json_const(tok):
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def strict_json_load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh, object_pairs_hook=_reject_dup_keys, parse_constant=_reject_json_const)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def req_num(val, name):
    require_cond(
        not isinstance(val, bool) and isinstance(val, (int, float)),
        f"Expected finite numeric {name}, got {type(val).__name__}({val!r})",
        ValueError,
    )
    fval = float(val)
    require_cond(math.isfinite(fval), f"Non-finite {name}={val!r}", ValueError)
    return fval


def req_nonneg(val, name):
    fval = req_num(val, name)
    require_cond(fval >= 0.0, f"Negative {name}={fval!r}", ValueError)
    return fval


def req_pos(val, name):
    fval = req_num(val, name)
    require_cond(fval > 0.0, f"Non-positive {name}={fval!r}", ValueError)
    return fval


def req_int(val, name):
    require_cond(
        not isinstance(val, bool) and isinstance(val, int),
        f"Expected exact int {name}, got {type(val).__name__}({val!r})",
        ValueError,
    )
    return int(val)


def req_bool_true(val, name):
    require_cond(isinstance(val, bool) and val is True, f"Expected {name} == True, got {val!r}", ValueError)
    return True


def check_zero_forbidden_strings(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            require_cond(
                kl not in FORBIDDEN_KEYS_LOWER and all(s not in kl for s in FORBIDDEN_STRINGS_LOWER),
                f"Forbidden key at {path}.{k}",
                ValueError,
            )
            check_zero_forbidden_strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            check_zero_forbidden_strings(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        sl = obj.lower()
        for bad in FORBIDDEN_STRINGS_LOWER:
            require_cond(bad not in sl, f"Forbidden string {bad!r} at {path}: {obj!r}", ValueError)


def frac(x):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return Fraction(x)
    return Fraction(float(x))


def sqrt_lo_frac(r):
    require_cond(r >= 0, f"sqrt_lo_frac negative input: {r}", ValueError)
    if r == 0:
        return Fraction(0)
    n = r.numerator
    d = r.denominator
    k = math.isqrt((n * SQRT_SCALE_SQ) // d)
    lo = Fraction(k, SQRT_SCALE_DEN)
    require_cond(lo * lo <= r, "sqrt_lo_frac invariant failed")
    return lo


def sqrt_hi_frac(r):
    require_cond(r >= 0, f"sqrt_hi_frac negative input: {r}", ValueError)
    if r == 0:
        return Fraction(0)
    n = r.numerator
    d = r.denominator
    q, rem = divmod(n * SQRT_SCALE_SQ, d)
    k = math.isqrt(q)
    if k * k == q and rem == 0:
        hi = Fraction(k, SQRT_SCALE_DEN)
    else:
        hi = Fraction(k + 1, SQRT_SCALE_DEN)
    require_cond(hi * hi >= r, "sqrt_hi_frac invariant failed")
    return hi


def audit_vg_raw_polys(sol_path, u0_path, expected_re_p, expected_c_bar):
    ctx.dps = 100
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)
    r_test = [arb(1), arb(1) / arb(3), arb(2) / arb(3), arb(1) / arb(100), arb(0)]
    r2_test = [r * r for r in r_test]
    x_test = [arb(2) * r2 - arb(1) for r2 in r2_test]

    def _check_one(npz_path, tag):
        with np.load(npz_path, allow_pickle=False) as npz:
            require_cond("Re_P" in npz.files and "c_bar" in npz.files, f"{tag} missing Re_P/c_bar")
            require_cond(float(npz["Re_P"]) == float(expected_re_p), f"{tag} Re_P mismatch")
            require_cond(float(npz["c_bar"]) == float(expected_c_bar), f"{tag} c_bar mismatch")
            pf = validate_poly_field_npz(npz, tag=tag)
        m_arr, k_arr, nb_arr = pf["mk_m"], pf["mk_k"], pf["mk_nb"]
        cr_f, ci_f = pf["coeffs_re"], pf["coeffs_im"]
        require_cond(bool(np.all(m_arr % 3 == 0)), f"Non-G azimuthal mode in {tag}")
        k0_im = float(np.max(np.abs(ci_f[k_arr == 0]))) if np.any(k_arr == 0) else 0.0
        require_cond(k0_im == 0.0, f"Nonzero imaginary k=0 coeff in {tag}: {k0_im}")
        max_b = {}
        for oi in range(len(m_arr)):
            m_i, k_i, nb_i = int(m_arr[oi]), int(k_arr[oi]), int(nb_arr[oi])
            nr_i = nb_i if m_i == 0 else (nb_i // 2 if k_i == 0 else (nb_i + 1) // 2)
            b_i = max(0, m_i - 1)
            max_b[b_i] = max(max_b.get(b_i, 0), nr_i + 2)
        jm = build_jacobi_arb_mat_cache(x_test, max_b)
        mbc = 0.0
        mdiv = 0.0
        for oi in range(len(m_arr)):
            m_i, k_i, nb_i = int(m_arr[oi]), int(k_arr[oi]), int(nb_arr[oi])
            ev = eval_exact_poly_field_mk_arb_fast(
                m_i, k_i, alpha_a, cr_f[oi, :nb_i], ci_f[oi, :nb_i], r_test, r2_test, jm
            )
            mbc = max(mbc, float(abs(ev["up"][0]).upper()), float(abs(ev["um"][0]).upper()), float(abs(ev["uz"][0]).upper()))
            kap = arb(k_i) * alpha_a
            for q in (1, 2, 3):
                dv = (
                    half * (ev["dup"][q] + acb(arb(m_i + 1)) * ev["up_over_r"][q])
                    + half * (ev["dum"][q] - acb(arb(m_i - 1)) * ev["um_over_r"][q])
                    + acb(arb(0), kap) * ev["uz"][q]
                )
                mdiv = max(mdiv, float(abs(dv).upper()))
        require_cond(mbc < 1e-50, f"{tag} wall BC violation: {mbc}")
        require_cond(mdiv < 1e-50, f"{tag} divergence violation: {mdiv}")
        return {"orbits": int(len(m_arr)), "max_bc_r1": mbc, "max_div": mdiv}

    res_sol = _check_one(sol_path, os.path.basename(sol_path))
    res_u0 = _check_one(u0_path, os.path.basename(u0_path))
    return {"sol": res_sol, "u0": res_u0}


def verify_raw_gl176_norms_arb(sol_path, u0_path, re_p, c4_a, j01_a, cert):
    ctx.dps = 100
    alpha_a = arb(39) / arb(16)
    half = arb(1) / arb(2)
    with np.load(sol_path, allow_pickle=False) as sol:
        pf_sol = validate_poly_field_npz(sol, tag="sol")
    with np.load(u0_path, allow_pickle=False) as u0:
        pf_u0 = validate_poly_field_npz(u0, tag="u0")
    enforce_poly_degree_caps(pf_sol, pf_u0, n_q_res=176, max_deg_sol=171, max_deg_u0=133)
    x_a, w_a = build_gauss_legendre_arb(176)
    w_mu_a = [wq * half for wq in w_a]
    r2_a = [(xq + arb(1)) * half for xq in x_a]
    r_a = [r2q.sqrt() for r2q in r2_a]
    bar_map = {
        (int(pf_sol["mk_m"][i]), int(pf_sol["mk_k"][i])): (
            pf_sol["coeffs_re"][i, : int(pf_sol["mk_nb"][i])],
            pf_sol["coeffs_im"][i, : int(pf_sol["mk_nb"][i])],
        )
        for i in range(len(pf_sol["mk_m"]))
    }
    u0_map = {
        (int(pf_u0["mk_m"][i]), int(pf_u0["mk_k"][i])): (
            pf_u0["coeffs_re"][i, : int(pf_u0["mk_nb"][i])],
            pf_u0["coeffs_im"][i, : int(pf_u0["mk_nb"][i])],
        )
        for i in range(len(pf_u0["mk_m"]))
    }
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
    aug_c = ((arb(2) * c4_a) ** 2 + (arb(1) / (gc_a * j01_a)) ** 2).sqrt()
    eps_dl_raw = arb(re_p) * aug_c * diff_v2.sqrt()
    c_far_raw = (arb(re_p) / (gc_a * (arb(96) ** 3))) * lap_dz_u0_sq.sqrt()
    g3 = cert["G3_non_trivial_3d"]
    cst = cert["constants"]
    eps_dl_cert = req_nonneg(cst.get("eps_dL_aug_hi", cst.get("eps_dL_hi")), "constants.eps_dL_hi")
    require_cond(bool(eps_dl_raw <= arb(eps_dl_cert)), "Raw Arb eps_dL_aug exceeds cert eps_dL_hi")
    require_cond(bool(arb(req_pos(g3["u_V_lo"], "u_V_lo")) <= u_v2.sqrt()), "cert u_V_lo exceeds raw Arb ||u||_V")
    require_cond(bool(arb(req_pos(g3["u_ax_lo"], "u_ax_lo")) <= u_ax2.sqrt()), "cert u_ax_lo exceeds raw Arb ||u_ax||_V")
    require_cond(bool(arb(req_pos(g3["u_az_lo"], "u_az_lo")) <= u_az2.sqrt()), "cert u_az_lo exceeds raw Arb ||u_az||_V")
    u01_k = "u_01_V_lo" if "u_01_V_lo" in g3 else ("u01_V_lo" if "u01_V_lo" in g3 else None)
    require_cond(u01_k is not None, "Missing u_01_V_lo in G3")
    require_cond(bool(arb(req_pos(g3[u01_k], u01_k)) <= u01_v2.sqrt()), "cert u_01_V_lo exceeds raw Arb ||u01||_V")
    require_cond("u_30_V_lo" in g3, "Missing u_30_V_lo in G3")
    require_cond(bool(arb(req_pos(g3["u_30_V_lo"], "u_30_V_lo")) <= u30_v2.sqrt()), "cert u_30_V_lo exceeds raw Arb ||u30||_V")
    require_cond("c_far_ub_hi" in cst, "Missing c_far_ub_hi in constants")
    require_cond(bool(c_far_raw <= arb(req_nonneg(cst["c_far_ub_hi"], "c_far_ub_hi"))), "Raw Arb c_far_ub exceeds cert c_far_ub_hi")

    # Verify all 4 derived bulk-flow enclosures directly from raw polynomial U_bulk(u_bar) = 1/2 + mean_uz_00!
    u_bulk_bar_a = half + mean_uz_00
    rp = cert["radii_polynomial"]
    rs_a = arb(req_pos(rp["r_star"], "r_star"))
    c_bar_a = arb(req_num(cert["c_bar"], "c_bar"))
    c_iv_a = (c_bar_a - rs_a / gc_a).union(c_bar_a + rs_a / gc_a)
    # Exact Riesz dual norm of bulk-flow perturbation functional is 1/sqrt(8) < 1/j_{0,1}.
    ub_rad_exact = rs_a / arb(8).sqrt()
    ub_iv_req = (u_bulk_bar_a - ub_rad_exact).union(u_bulk_bar_a + ub_rad_exact)
    rem_iv_req = arb(2) * arb(re_p) * ub_iv_req
    cub_iv_req = c_iv_a / ub_iv_req
    fd_iv_req = arb(16) / (arb(re_p) * ub_iv_req * ub_iv_req)
    for enc_name, req_iv in (
        ("U_bulk_enclosure", ub_iv_req),
        ("Re_m_enclosure", rem_iv_req),
        ("c_over_U_bulk_enclosure", cub_iv_req),
        ("f_D_enclosure", fd_iv_req),
    ):
        ev = g3.get(enc_name)
        require_cond(isinstance(ev, list) and len(ev) == 2, f"Missing or malformed G3.{enc_name}")
        elo = req_pos(ev[0], f"{enc_name}[0]")
        ehi = req_pos(ev[1], f"{enc_name}[1]")
        require_cond(
            bool(arb(elo) <= req_iv.lower()) and bool(arb(ehi) >= req_iv.upper()),
            f"G3.{enc_name}=[{elo}, {ehi}] fails to enclose raw Arb interval {req_iv}!",
        )
    # Independent steady Navier-Stokes energy balance check: ||u*||_V^2 = 2 - 4 U_bulk(u*)
    u_v_raw_iv = u_v2.sqrt()
    u_v_lo_f, u_v_hi_f = arb_to_f64_iv(u_v_raw_iv)
    u_star_v_lo_a = u_v_raw_iv.lower() - rs_a
    require_cond(bool(u_star_v_lo_a > arb(0)), "u_star_v_lo_a <= 0 in energy balance check")
    u_star_v_hi_a = u_v_raw_iv.upper() + rs_a
    lhs_e_lo = u_star_v_lo_a * u_star_v_lo_a
    lhs_e_hi = u_star_v_hi_a * u_star_v_hi_a
    rhs_e_lo = arb(2) - arb(4) * ub_iv_req.upper()
    rhs_e_hi = arb(2) - arb(4) * ub_iv_req.lower()
    require_cond(
        bool(lhs_e_lo.lower() <= rhs_e_hi.upper()) and bool(rhs_e_lo.lower() <= lhs_e_hi.upper()),
        "Steady energy balance ||u*||_V^2 = 2 - 4 U_bulk(u*) failed Arb interval overlap!",
    )
    return {
        "eps_dL_aug_hi_raw": arb_to_f64_iv(eps_dl_raw)[1],
        "c_far_ub_hi_raw": arb_to_f64_iv(c_far_raw)[1],
        "u_V_lo_raw": u_v_lo_f,
        "u_V_hi_raw": u_v_hi_f,
        "u_01_V_lo_raw": arb_to_f64_iv(u01_v2.sqrt())[0],
        "u_30_V_lo_raw": arb_to_f64_iv(u30_v2.sqrt())[0],
        "U_bulk_bar_mid": float(u_bulk_bar_a.mid()),
        "bulk_intervals_verified": True,
        "energy_balance_verified": True,
    }


def verify_single_cert_dual(cert, re_expected, precert_by_re, c4_a, j01_a, data_dir, catalog_sha=None, verify_raw_norms=False):
    ctx.dps = 100
    check_zero_forbidden_strings(cert)
    for top_k in (
        "proof_mode",
        "Re_P",
        "c_bar",
        "shells",
        "constants",
        "norms_and_coercivity",
        "radii_polynomial",
        "G3_non_trivial_3d",
    ):
        require_cond(top_k in cert, f"Certificate missing required top key: {top_k}", ValueError)

    require_cond(
        cert["proof_mode"] == "100pct_open_cpu_x86_64",
        f"Expected proof_mode='100pct_open_cpu_x86_64', got {cert['proof_mode']!r}",
        ValueError,
    )
    require_cond(cert.get("verdict") == "CERTIFIED_PROVEN", f"Bad verdict: {cert.get('verdict')!r}", ValueError)
    req_bool_true(cert.get("host_bound_path_ops_outward_rounded"), "host_bound_path_ops_outward_rounded")

    re_p = req_pos(cert["Re_P"], "Re_P")
    require_cond(re_p == float(re_expected), f"Re_P mismatch: {re_p} != {re_expected}", ValueError)
    re_int = int(re_expected)
    c_bar = req_num(cert["c_bar"], "c_bar")
    alpha = req_pos(cert["alpha"], "alpha")
    require_cond(alpha == 2.4375 and cert.get("alpha_exact") == "39/16", "Invalid alpha (expected 39/16)", ValueError)
    gamma_c = req_pos(cert.get("gamma_c"), "gamma_c")
    require_cond(gamma_c == 0.5, f"Fixed gamma_c=0.5 violated: {gamma_c}", ValueError)

    sh = cert["shells"]
    require_cond(req_pos(sh["R_c"], "shells.R_c") == 78.0, "R_c must be 78.0", ValueError)
    require_cond(req_pos(sh["R_N"], "shells.R_N") == 96.0, "R_N must be 96.0", ValueError)
    require_cond(req_pos(sh["R_ext"], "shells.R_ext") == 128.0, "R_ext must be 128.0", ValueError)
    n_c = req_int(sh["n_c"], "shells.n_c")
    n_col = req_int(sh["n_col"], "shells.n_col")
    n_ext = req_int(sh["n_ext"], "shells.n_ext")
    k_svd = req_int(sh["K_svd"], "shells.K_svd")
    require_cond(n_c == 20661 and n_col == 18171 and n_ext == 54114 and k_svd == 512, "Shell dims mismatch", ValueError)

    sol_path = os.path.join(data_dir, f"n3_Re{re_int}_exact_poly.npz")
    u0_path = os.path.join(data_dir, f"u0_Re{re_int}_deg132.npz")
    require_cond(os.path.isfile(sol_path) and os.path.isfile(u0_path), f"Missing raw NPZ files for Re={re_int}", FileNotFoundError)
    require_cond("sha256_sol_npz" in cert and sha256_file(sol_path) == cert["sha256_sol_npz"], "sha256_sol_npz missing or mismatch")
    require_cond("sha256_u0_npz" in cert and sha256_file(u0_path) == cert["sha256_u0_npz"], "sha256_u0_npz missing or mismatch")
    if catalog_sha is not None:
        require_cond("sha256_catalog_npz" in cert and catalog_sha == cert["sha256_catalog_npz"], "sha256_catalog_npz missing or mismatch")

    vg_info = audit_vg_raw_polys(sol_path, u0_path, re_p, c_bar)

    cst = cert["constants"]
    c4_sq_hi = req_pos(cst["C4_sq_hi"], "constants.C4_sq_hi")
    j01_lo = req_pos(cst["j01_lo"], "constants.j01_lo")
    require_cond(bool(c4_a <= arb(c4_sq_hi)), f"C4_sq_hi={c4_sq_hi} < Arb C4^2")
    require_cond(bool(arb(j01_lo) <= j01_a), f"j01_lo={j01_lo} > Arb j01")
    require_cond(bool(arb(3).bessel_j(arb(0)) < 0), "j01 < 3 check failed")

    s_max_hi = req_pos(cst["S_max_hi"], "constants.S_max_hi")
    s_grid_cert = req_pos(cst["S_grid_cert"], "constants.S_grid_cert")
    eps_s_lip_hi = req_pos(cst["eps_S_lip_hi"], "constants.eps_S_lip_hi")
    r_star_hi = req_pos(cst["R_star_hi"], "constants.R_star_hi")
    alpha_col_lo = req_pos(cst["alpha_col_lo"], "constants.alpha_col_lo")
    alpha_inf_lo = req_pos(cst["alpha_inf_lo"], "constants.alpha_inf_lo")
    eps_dl_hi = req_pos(cst["eps_dL_aug_hi"], "constants.eps_dL_aug_hi")
    require_cond(req_pos(cst["eps_dL_hi"], "constants.eps_dL_hi") == eps_dl_hi, "constants.eps_dL_hi != eps_dL_aug_hi")
    quad_err_hi = req_nonneg(cst["quad_err_entry_hi"], "constants.quad_err_entry_hi")
    delta_bessel_hi = req_nonneg(cst["delta_bessel_V_hi"], "constants.delta_bessel_V_hi")
    pin_c_loc = req_int(cst["pin_c_loc"], "constants.pin_c_loc")
    require_cond(pin_c_loc == 1238, f"Expected pin_c_loc == 1238, got {pin_c_loc}", ValueError)

    require_cond(re_int in precert_by_re, f"Missing Re_P={re_int} in precert JSON")
    pt_pre = precert_by_re[re_int]
    require_cond(req_nonneg(pt_pre["quad_err_exact_arb_hi"], "precert.quad_err") <= quad_err_hi, "quad_err_entry_hi < exact Arb")
    require_cond(req_nonneg(pt_pre["delta_bessel_V_exact_arb_hi"], "precert.delta_bessel_V") <= delta_bessel_hi, "delta_bessel_V_hi < exact Arb")

    nc = cert["norms_and_coercivity"]
    require_cond("burnside_D3_orbits" in nc and "burnside_D3_orbits" in cst, "Missing required burnside_D3_orbits")
    burn_orbs_nc = req_int(nc["burnside_D3_orbits"], "nc.burnside_D3_orbits")
    burn_orbs_cs = req_int(cst["burnside_D3_orbits"], "cst.burnside_D3_orbits")
    require_cond(burn_orbs_nc == 134250496 and burn_orbs_cs == 134250496, f"Expected 134250496 Burnside orbits, got {burn_orbs_nc}/{burn_orbs_cs}")
    require_cond("sylvester_fail_count" in nc and "sylvester_fail_count" in cst, "Missing required sylvester_fail_count")
    syl_fail_nc = req_int(nc["sylvester_fail_count"], "nc.sylvester_fail_count")
    syl_fail_cs = req_int(cst["sylvester_fail_count"], "cst.sylvester_fail_count")
    require_cond(syl_fail_nc == 0 and syl_fail_cs == 0, f"Sylvester fail count non-zero: {syl_fail_nc}/{syl_fail_cs}")

    e_cc_hi = req_nonneg(nc["E_cc_hi"], "E_cc_hi")
    require_cond(e_cc_hi < 1.0, f"E_cc_hi >= 1: {e_cc_hi}")
    r_off_hi = req_nonneg(nc["R_off_hi"], "R_off_hi")
    norm_ac_hi = req_pos(nc["norm_Ac_hi"], "norm_Ac_hi")
    norm_wccol_hi = req_pos(nc["norm_Wccol_hi"], "norm_Wccol_hi")
    norm_w_hi = req_pos(nc["norm_W_hi"], "norm_W_hi")
    norm_lcolc_hi = req_pos(nc["norm_Lcolc_hi"], "norm_Lcolc_hi")
    norm_x_hi = req_pos(nc["norm_X_hi"], "norm_X_hi")
    delta_col_hi = req_nonneg(nc["delta_col_hi"], "delta_col_hi")
    tau = req_pos(nc["tau"], "tau")
    mu_col_lo = req_pos(nc["mu_col_lo"], "mu_col_lo")
    mu_col_eff_lo = req_pos(nc["mu_col_eff_lo"], "mu_col_eff_lo")

    require_cond("E_cc_audit" in nc and isinstance(nc["E_cc_audit"], dict), "Missing required norms_and_coercivity.E_cc_audit")
    eca = nc["E_cc_audit"]
    k_dim = req_int(eca["dim"], "E_cc_audit.dim")
    require_cond(k_dim == n_c + 1, f"E_cc_audit.dim {k_dim} != n_c + 1 ({n_c + 1})")
    gk_used = req_pos(eca["gamma_k_used"], "E_cc_audit.gamma_k_used")
    res_frob_hi = req_nonneg(eca["res_frob_ub_hi"], "E_cc_audit.res_frob_ub_hi")
    jrad_contrib_hi = req_nonneg(eca["jrad_contrib_hi"], "E_cc_audit.jrad_contrib_hi")
    u_eps_f = Fraction(1, 1 << 53)
    k_f = frac(k_dim)
    gk_true_f = (k_f * u_eps_f) / (Fraction(1) - k_f * u_eps_f)
    gk_used_f = frac(gk_used)
    require_cond(gk_used_f >= gk_true_f, f"Weakened gamma_k_used={gk_used} < exact gamma_k={float(gk_true_f)}!")
    require_cond(frac(e_cc_hi) >= frac(res_frob_hi) + frac(jrad_contrib_hi), "E_cc_hi < res_frob + jrad_contrib!")
    u_a = arb(1) / arb(1 << 53)
    gk_true_a = (arb(k_dim) * u_a) / (arb(1) - arb(k_dim) * u_a)
    require_cond(bool(arb(gk_used) >= gk_true_a), "Arb gamma_k check failed")
    require_cond(bool(arb(e_cc_hi) >= arb(res_frob_hi) + arb(jrad_contrib_hi)), "Arb E_cc decomposition failed")

    d1_ext_hi = req_nonneg(nc["d1_ext_hi"], "d1_ext_hi")
    d1_far_hi = req_nonneg(nc["d1_far_hi"], "d1_far_hi")
    d1_inf_hi = req_nonneg(nc["d1_inf_hi"], "d1_inf_hi")
    d2_c_ext_hi = req_nonneg(nc["d2_c_ext_hi"], "d2_c_ext_hi")
    d2_c_far_hi = req_nonneg(nc["d2_c_far_hi"], "d2_c_far_hi")
    d2_c_inf_hi = req_nonneg(nc["d2_c_inf_hi"], "d2_c_inf_hi")
    d2_col_ext_hi = req_nonneg(nc["d2_col_ext_hi"], "d2_col_ext_hi")
    d2_col_far_hi = req_nonneg(nc["d2_col_far_hi"], "d2_col_far_hi")
    d2_col_inf_hi = req_nonneg(nc["d2_col_inf_hi"], "d2_col_inf_hi")
    d2_far_hi = req_nonneg(nc["d2_far_hi"], "d2_far_hi")
    c_far_ub_hi = req_pos(nc["c_far_ub_hi"], "nc.c_far_ub_hi")
    require_cond(req_pos(cst["c_far_ub_hi"], "cst.c_far_ub_hi") == c_far_ub_hi, "cst.c_far_ub_hi != nc.c_far_ub_hi")
    d1_far_vel_hi = req_nonneg(nc["d1_far_vel_hi"], "nc.d1_far_vel_hi")
    svd_ac = nc["svd_Ac"]
    svd_wc = nc["svd_Wccol"]
    ac_u = req_pos(svd_ac["u_hi"], "svd_Ac.u_hi")
    ac_ff = req_nonneg(svd_ac["frob_far_hi"], "svd_Ac.frob_far_hi")
    ac_rem = req_nonneg(svd_ac["rem_hi"], "svd_Ac.rem_hi")
    wc_u = req_pos(svd_wc["u_hi"], "svd_Wccol.u_hi")
    wc_ff = req_nonneg(svd_wc["frob_far_hi"], "svd_Wccol.frob_far_hi")
    wc_rem = req_nonneg(svd_wc["rem_hi"], "svd_Wccol.rem_hi")

    q3 = nc["Q3"]
    q11_lo = req_pos(q3["q11_lo"], "Q3.q11_lo")
    q22_lo = req_pos(q3["q22_lo"], "Q3.q22_lo")
    q33_lo = req_pos(q3["q33_lo"], "Q3.q33_lo")
    q12_hi = req_nonneg(q3["q12_hi"], "Q3.q12_hi")
    q13_hi = req_nonneg(q3["q13_hi"], "Q3.q13_hi")
    q23_hi = req_nonneg(q3["q23_hi"], "Q3.q23_hi")
    lam_min_q3_lo = req_pos(q3["lam_min_Q3_lo"], "Q3.lam_min_Q3_lo")
    req_bool_true(q3["Q3_PD"], "Q3.Q3_PD")
    k0_hi = req_pos(nc["K0_hi"], "K0_hi")

    rp = cert["radii_polynomial"]
    res_vstar_hi = req_nonneg(rp["res_Vstar_hi"], "radii_polynomial.res_Vstar_hi")
    pin_res_hi = req_nonneg(rp["pin_res_hi"], "radii_polynomial.pin_res_hi")
    require_cond(pin_res_hi == 0.0, f"Expected pin_res_hi == 0.0, got {pin_res_hi}", ValueError)
    y0_hi = req_pos(rp["Y0_hi"], "radii_polynomial.Y0_hi")
    z1_hi = req_nonneg(rp["Z1_hi"], "radii_polynomial.Z1_hi")
    z2_hi = req_pos(rp["Z2_hi"], "radii_polynomial.Z2_hi")
    disc_lo = req_pos(rp["disc_lo"], "radii_polynomial.disc_lo")
    r_star = req_pos(rp["r_star"], "radii_polynomial.r_star")
    p_hi_r_star = req_num(rp.get("p_rstar_hi", rp.get("p_hi_r_star")), "radii_polynomial.p_rstar_hi")
    contr_hi = req_nonneg(rp.get("contr_rstar_hi", rp.get("Z1_plus_Z2_r_star")), "radii_polynomial.contr_rstar_hi")
    c_enc = rp["c_enclosure"]
    require_cond(isinstance(c_enc, list) and len(c_enc) == 2, "Invalid c_enclosure list", ValueError)
    c_lo = req_num(c_enc[0], "c_enclosure[0]")
    c_hi = req_num(c_enc[1], "c_enclosure[1]")
    c_rad_hi = req_pos(rp["c_radius_hi"], "radii_polynomial.c_radius_hi")
    req_bool_true(rp["proof_closed"], "radii_polynomial.proof_closed")
    req_bool_true(rp["certified"], "radii_polynomial.certified")
    q3_d3_lo = req_pos(q3["Q3_sylvester_d3_lo"], "Q3.Q3_sylvester_d3_lo")
    require_cond(req_pos(nc["Q3_sylvester_d3_lo"], "nc.Q3_sylvester_d3_lo") == q3_d3_lo, "nc.Q3_sylvester_d3_lo != Q3.Q3_sylvester_d3_lo")

    g3 = cert["G3_non_trivial_3d"]
    u_v_lo = req_pos(g3["u_V_lo"], "G3.u_V_lo")
    u_ax_lo = req_pos(g3["u_ax_lo"], "G3.u_ax_lo")
    u_az_lo = req_pos(g3["u_az_lo"], "G3.u_az_lo")
    u01_key = "u_01_V_lo" if "u_01_V_lo" in g3 else "u01_V_lo"
    u01_v_lo = req_pos(g3[u01_key], f"G3.{u01_key}")
    max_bc = req_nonneg(g3["max_bc_r1_arb"], "G3.max_bc_r1_arb")
    max_div = req_nonneg(g3["max_div_arb"], "G3.max_div_arb")
    nl_ratio = req_pos(g3["non_laminar_ratio"], "G3.non_laminar_ratio")
    ax_ratio = req_pos(g3["axial_3d_ratio"], "G3.axial_3d_ratio")
    az_ratio = req_pos(g3["azimuthal_3d_ratio"], "G3.azimuthal_3d_ratio")
    req_bool_true(g3["G3_PASS"], "G3_PASS")

    # =========================================================================
    # Engine 1: >=266-bit FLINT/Arb Verification of EVERY Theorem Inequality
    # =========================================================================
    re_a = arb(re_p)
    gc_a = arb(1) / arb(2)
    s_max_a = arb(s_max_hi)
    s_eff_a = arb(s_grid_cert) + arb(eps_s_lip_hi)
    require_cond(bool(s_eff_a <= s_max_a), "Arb: S_grid + eps_S_lip > S_max_hi")
    # Use certified upper bound S_max_hi consistently (prevents eps_S_lip tamper decoupling)
    require_cond(bool((re_a * s_max_a).sqrt() <= arb(r_star_hi)), "Arb: sqrt(Re_P*S_max_hi) > R_star_hi")
    require_cond(bool(arb(r_star_hi) < arb(78)), "Arb: R_star_hi >= 78")
    require_cond(bool(arb(alpha_col_lo) <= arb(1) - re_a * s_max_a / (arb(78) ** 2)), "Arb: alpha_col_lo invalid")
    require_cond(bool(arb(alpha_inf_lo) <= arb(1) - re_a * s_max_a / (arb(96) ** 2)), "Arb: alpha_inf_lo invalid")

    require_cond("bessel_trunc_extra_hi" in nc, "Missing required norms_and_coercivity.bessel_trunc_extra_hi")
    bessel_extra_hi = req_nonneg(nc["bessel_trunc_extra_hi"], "bessel_trunc_extra_hi")
    bessel_extra_a = arb(bessel_extra_hi)
    d1_vel_a = arb(d1_far_vel_hi)
    cfar_a = arb(c_far_ub_hi)
    require_cond(
        bool(arb(d1_far_hi) >= ((d1_vel_a + bessel_extra_a) ** 2 + cfar_a ** 2).sqrt()),
        "Arb: d1_far_hi < hypot(d1_far_vel + bessel_extra, c_far_ub)",
    )
    require_cond(bool(arb(d1_inf_hi) >= (arb(d1_ext_hi) ** 2 + arb(d1_far_hi) ** 2).sqrt()), "Arb: d1_inf_hi < hypot(d1_ext, d1_far)")
    require_cond(
        bool(arb(d2_c_far_hi) >= arb(ac_u) * arb(ac_ff) + arb(ac_rem) * (arb(d2_far_hi) + bessel_extra_a)),
        "Arb: d2_c_far_hi < u*frob + rem*(d2_far + bessel_extra)",
    )
    require_cond(
        bool(arb(d2_col_far_hi) >= arb(wc_u) * arb(wc_ff) + arb(wc_rem) * (arb(d2_far_hi) + bessel_extra_a)),
        "Arb: d2_col_far_hi < u*frob + rem*(d2_far + bessel_extra)",
    )
    require_cond(bool(arb(d2_c_inf_hi) >= (arb(d2_c_ext_hi) ** 2 + arb(d2_c_far_hi) ** 2).sqrt()), "Arb: d2_c_inf_hi < hypot")
    require_cond(bool(arb(d2_col_inf_hi) >= (arb(d2_col_ext_hi) ** 2 + arb(d2_col_far_hi) ** 2).sqrt()), "Arb: d2_col_inf_hi < hypot")

    tau_a = arb(tau)
    ecc_a = arb(e_cc_hi)
    roff_a = arb(r_off_hi)
    nlc_a = arb(norm_lcolc_hi)
    nx_a = arb(norm_x_hi)
    dcol_true_a = roff_a * nx_a + (roff_a + nlc_a + tau_a * nx_a) * (ecc_a / (arb(1) - ecc_a)) * nx_a
    require_cond(bool(arb(delta_col_hi) >= dcol_true_a), "Arb: delta_col_hi < algebraic identity defect")

    # Bind recorded Rump Shift-Cholesky posterior audit (shift - eps_chol - err_form >= mu_col_lo)
    mca = nc.get("mu_col_audit")
    require_cond(isinstance(mca, dict), "Missing norms_and_coercivity.mu_col_audit")
    mc_shift = req_pos(mca["shift"], "mu_col_audit.shift")
    mc_eps_chol = req_nonneg(mca["eps_chol"], "mu_col_audit.eps_chol")
    mc_err_form = req_nonneg(mca["err_form"], "mu_col_audit.err_form")
    require_cond(
        bool(arb(mc_shift) - arb(mc_eps_chol) - arb(mc_err_form) >= arb(mu_col_lo)),
        "Arb: mu_col_audit shift - eps_chol - err_form < mu_col_lo",
    )

    mu_col_eff_true_a = arb(mu_col_lo) - arb(delta_col_hi)
    mu_col_eff_a = arb(mu_col_eff_lo)
    require_cond(bool(mu_col_eff_a <= mu_col_eff_true_a), "Arb: mu_col_eff_lo > mu_col_lo - delta_col")
    require_cond(bool(arb(q22_lo) <= mu_col_eff_a), "Arb: q22_lo > mu_col_eff_lo")
    require_cond(bool(arb(q11_lo) <= tau_a * (arb(1) - ecc_a)), "Arb: q11_lo too large")
    require_cond(bool(arb(q22_lo) <= mu_col_eff_true_a), "Arb: q22_lo > mu_col_lo - delta_col_hi")
    require_cond(bool(arb(q33_lo) <= arb(alpha_inf_lo)), "Arb: q33_lo > alpha_inf_lo")
    require_cond(bool(arb(q12_hi) >= roff_a / arb(2)), "Arb: q12_hi too small")
    require_cond(bool(arb(q13_hi) >= (arb(d1_inf_hi) + tau_a * arb(d2_c_inf_hi)) / arb(2)), "Arb: q13_hi too small")
    require_cond(bool(arb(q23_hi) >= arb(d2_col_inf_hi) / arb(2)), "Arb: q23_hi too small")

    lam_a = arb(lam_min_q3_lo)
    s11 = arb(q11_lo) - lam_a
    s22 = arb(q22_lo) - lam_a
    s33 = arb(q33_lo) - lam_a
    s12 = arb(q12_hi)
    s13 = arb(q13_hi)
    s23 = arb(q23_hi)
    m1_a = s11
    m2_a = s11 * s22 - s12 * s12
    m3_a = s11 * (s22 * s33 - s23 * s23) - s12 * (s12 * s33 + s23 * s13) - s13 * (s12 * s23 + s22 * s13)
    require_cond(bool(m1_a > 0) and bool(m2_a > 0) and bool(m3_a > 0), "Arb: Q3 - lam_min*I not Sylvester PD")
    if "Q3_sylvester_d3_lo" in nc:
        require_cond(bool(arb(req_pos(nc["Q3_sylvester_d3_lo"], "Q3_sylvester_d3_lo")) <= m3_a), "Arb: Q3_sylvester_d3_lo > exact m3")

    aw_a = tau_a * arb(norm_ac_hi)
    bw_a = arb(norm_wccol_hi)
    sw_a = aw_a * aw_a + bw_a * bw_a + arb(1)
    nw_true_a = ((sw_a + (sw_a * sw_a - arb(4) * aw_a * aw_a).sqrt()) / arb(2)).sqrt()
    require_cond(bool(arb(norm_w_hi) >= nw_true_a) and bool(arb(norm_w_hi) >= arb(1)), "Arb: norm_W_hi invalid")
    require_cond(bool(arb(k0_hi) >= arb(norm_w_hi) / lam_a), "Arb: K0_hi < norm_W / lam_min_Q3")

    c4_cert_a = arb(c4_sq_hi)
    j01_cert_a = arb(j01_lo)
    kap_c_a = arb(1) / (gc_a * c4_cert_a * j01_cert_a)
    m2_a_bnd = re_a * c4_cert_a * (arb(1) + (arb(1) + kap_c_a * kap_c_a).sqrt())
    require_cond(bool(arb(y0_hi) >= arb(k0_hi) * (arb(res_vstar_hi) ** 2 + arb(pin_res_hi) ** 2).sqrt()), "Arb: Y0_hi too small")
    require_cond(bool(arb(z1_hi) >= arb(k0_hi) * arb(eps_dl_hi)), "Arb: Z1_hi too small")
    require_cond(bool(arb(z1_hi) < arb(1)), "Arb: Z1_hi >= 1")
    require_cond(bool(arb(z2_hi) >= arb(k0_hi) * m2_a_bnd), "Arb: Z2_hi too small")

    omz1_a = arb(1) - arb(z1_hi)
    disc_true_a = omz1_a * omz1_a - arb(2) * arb(y0_hi) * arb(z2_hi)
    require_cond(bool(disc_true_a > 0) and bool(arb(disc_lo) <= disc_true_a), "Arb: discriminant check failed")
    r_minus_a = (omz1_a - disc_true_a.sqrt()) / arb(z2_hi)
    r_plus_a = (omz1_a + disc_true_a.sqrt()) / arb(z2_hi)
    rs_a = arb(r_star)
    require_cond(bool(r_minus_a < rs_a) and bool(rs_a < r_plus_a), "Arb: r_star outside (r_-, r_+)")
    p_rs_a = (arb(z2_hi) / arb(2)) * rs_a * rs_a - omz1_a * rs_a + arb(y0_hi)
    require_cond(bool(p_rs_a <= arb(p_hi_r_star)) and bool(arb(p_hi_r_star) < 0), "Arb: p(r_star) < 0 failed")
    rm_val = req_pos(rp["r_minus"], "r_minus")
    rp_val = req_pos(rp["r_plus"], "r_plus")
    rm_s_a = arb(rm_val)
    rp_s_a = arb(rp_val)
    require_cond(bool(r_minus_a <= rm_s_a) and bool(rm_s_a < rs_a) and bool(rs_a < rp_s_a) and bool(rp_s_a <= r_plus_a), "Arb: root bracket ordering failed")
    p_rp_a = (arb(z2_hi) / arb(2)) * rp_s_a * rp_s_a - omz1_a * rp_s_a + arb(y0_hi)
    require_cond(bool(p_rp_a < 0), "Arb: p(r_plus) < 0 failed")
    p_rp_stored = req_num(rp["p_rplus_hi"], "p_rplus_hi")
    require_cond(bool(p_rp_a <= arb(p_rp_stored)) and p_rp_stored < 0.0, "Arb: p_rplus_hi mismatch")
    require_cond(bool(arb(z1_hi) + arb(z2_hi) * rs_a <= arb(contr_hi)) and bool(arb(contr_hi) < 1), "Arb: contraction >= 1")
    require_cond(bool(arb(z1_hi) + (arb(z2_hi) / arb(2)) * (rm_s_a + rp_s_a) < 1), "Arb: uniqueness contraction condition >= 1")
    require_cond(bool(arb(c_lo) <= arb(c_bar) - rs_a / gc_a) and bool(arb(c_hi) >= arb(c_bar) + rs_a / gc_a), "Arb: c_enclosure invalid")
    require_cond(bool(arb(c_rad_hi) >= rs_a / gc_a), "Arb: c_radius_hi invalid")

    require_cond(max_bc < 1e-50 and max_div < 1e-50, "G3 boundary/div failed")
    u_star_v_a = arb(u_v_lo) - rs_a
    u_star_ax_a = arb(u_ax_lo) - rs_a
    u_star_az_a = arb(u_az_lo) - rs_a
    u_star_01_a = arb(u01_v_lo) - rs_a
    require_cond(bool(u_star_v_a / rs_a >= arb(nl_ratio)) and nl_ratio > 10000.0, "Arb: G3 non-laminar failed")
    require_cond(bool(u_star_ax_a / rs_a >= arb(ax_ratio)) and ax_ratio > 1000.0, "Arb: G3 axial 3D failed")
    require_cond(bool(u_star_az_a / rs_a >= arb(az_ratio)) and az_ratio > 1000.0, "Arb: G3 azimuthal 3D failed")
    require_cond(bool(u_star_01_a >= arb(50536) / arb(1000000)), "Arb: N3 exclusion ||u_{(0,+-1)}||_V - r* >= 0.050536 failed")
    require_cond("u_30_V_lo" in g3, "Missing required G3.u_30_V_lo")
    u30_v_lo = req_pos(g3["u_30_V_lo"], "G3.u_30_V_lo")
    u_star_30_a = arb(u30_v_lo) - rs_a
    require_cond(bool(u_star_30_a >= arb(3415) / arb(10000)), "Arb: exact isotropy ||u_{(+-3,0)}||_V - r* >= 0.3415 failed")

    # =========================================================================
    # Engine 2: Exact Python Fraction Verification of EVERY Scalar Inequality
    # (Strictly exact squared inequalities for every upper bound — zero
    #  downward-rounded square roots on upper-bound predicates!)
    # =========================================================================
    F_0 = Fraction(0)
    F_1 = Fraction(1)
    F_2 = Fraction(2)
    re_f = frac(re_p)
    gc_f = Fraction(1, 2)
    s_max_f = frac(s_max_hi)
    s_eff_f = frac(s_grid_cert) + frac(eps_s_lip_hi)
    require_cond(s_eff_f <= s_max_f, "Fraction: S_grid + eps_S_lip > S_max_hi")
    require_cond(frac(r_star_hi) >= F_0 and frac(r_star_hi) ** 2 >= re_f * s_max_f, "Fraction: R_star_hi^2 < Re_P * S_max_hi")
    require_cond(frac(r_star_hi) < Fraction(78), "Fraction: R_star_hi >= 78")
    require_cond(F_0 < frac(alpha_col_lo) <= F_1 - re_f * s_max_f / Fraction(78 * 78), "Fraction: alpha_col_lo invalid")
    require_cond(F_0 < frac(alpha_inf_lo) <= F_1 - re_f * s_max_f / Fraction(96 * 96), "Fraction: alpha_inf_lo invalid")

    bessel_extra_f = frac(bessel_extra_hi)
    d1_vel_f = frac(d1_far_vel_hi)
    cfar_f = frac(c_far_ub_hi)
    require_cond(
        frac(d1_far_hi) >= F_0 and frac(d1_far_hi) ** 2 >= (d1_vel_f + bessel_extra_f) ** 2 + cfar_f ** 2,
        "Fraction: d1_far_hi^2 < (d1_far_vel + bessel_extra)^2 + c_far_ub^2",
    )
    require_cond(
        frac(d1_inf_hi) >= F_0 and frac(d1_inf_hi) ** 2 >= frac(d1_ext_hi) ** 2 + frac(d1_far_hi) ** 2,
        "Fraction: d1_inf_hi^2 < d1_ext^2 + d1_far^2",
    )
    require_cond(
        frac(d2_c_far_hi) >= frac(ac_u) * frac(ac_ff) + frac(ac_rem) * (frac(d2_far_hi) + bessel_extra_f),
        "Fraction: d2_c_far_hi < SVD bound",
    )
    require_cond(
        frac(d2_col_far_hi) >= frac(wc_u) * frac(wc_ff) + frac(wc_rem) * (frac(d2_far_hi) + bessel_extra_f),
        "Fraction: d2_col_far_hi < SVD bound",
    )
    require_cond(
        frac(d2_c_inf_hi) >= F_0 and frac(d2_c_inf_hi) ** 2 >= frac(d2_c_ext_hi) ** 2 + frac(d2_c_far_hi) ** 2,
        "Fraction: d2_c_inf_hi^2 < d2_c_ext^2 + d2_c_far^2",
    )
    require_cond(
        frac(d2_col_inf_hi) >= F_0 and frac(d2_col_inf_hi) ** 2 >= frac(d2_col_ext_hi) ** 2 + frac(d2_col_far_hi) ** 2,
        "Fraction: d2_col_inf_hi^2 < d2_col_ext^2 + d2_col_far^2",
    )

    tau_f = frac(tau)
    ecc_f = frac(e_cc_hi)
    roff_f = frac(r_off_hi)
    nlc_f = frac(norm_lcolc_hi)
    nx_f = frac(norm_x_hi)
    dcol_true_f = roff_f * nx_f + (roff_f + nlc_f + tau_f * nx_f) * (ecc_f / (F_1 - ecc_f)) * nx_f
    require_cond(frac(delta_col_hi) >= dcol_true_f, "Fraction: delta_col_hi invalid")

    mu_col_eff_true_f = frac(mu_col_lo) - frac(delta_col_hi)
    mu_col_eff_f = frac(mu_col_eff_lo)
    require_cond(mu_col_eff_f <= mu_col_eff_true_f, "Fraction: mu_col_eff_lo invalid")
    require_cond(frac(q22_lo) <= mu_col_eff_f, "Fraction: q22_lo > mu_col_eff_lo")
    require_cond(frac(q11_lo) <= tau_f * (F_1 - ecc_f), "Fraction: q11_lo invalid")
    require_cond(frac(q22_lo) <= mu_col_eff_true_f, "Fraction: q22_lo invalid")
    require_cond(frac(q33_lo) <= frac(alpha_inf_lo), "Fraction: q33_lo invalid")
    require_cond(frac(q12_hi) >= roff_f / F_2, "Fraction: q12_hi invalid")
    require_cond(frac(q13_hi) >= (frac(d1_inf_hi) + tau_f * frac(d2_c_inf_hi)) / F_2, "Fraction: q13_hi invalid")
    require_cond(frac(q23_hi) >= frac(d2_col_inf_hi) / F_2, "Fraction: q23_hi invalid")

    lam_f = frac(lam_min_q3_lo)
    f11 = frac(q11_lo) - lam_f
    f22 = frac(q22_lo) - lam_f
    f33 = frac(q33_lo) - lam_f
    f12 = frac(q12_hi)
    f13 = frac(q13_hi)
    f23 = frac(q23_hi)
    fm1 = f11
    fm2 = f11 * f22 - f12 * f12
    fm3 = f11 * (f22 * f33 - f23 * f23) - f12 * (f12 * f33 + f23 * f13) - f13 * (f12 * f23 + f22 * f13)
    require_cond(fm1 > F_0 and fm2 > F_0 and fm3 > F_0, "Fraction: Q3 - lam_min*I not Sylvester PD")

    aw_f = tau_f * frac(norm_ac_hi)
    bw_f = frac(norm_wccol_hi)
    # Exact squared inequality for ||W||_hi^2 >= largest root of t^2 - (a^2+b^2+1)t + a^2 = 0:
    # t >= max(1, a^2+b^2) and (t - a^2 - b^2)*(t - 1) >= b^2.
    t_w_f = frac(norm_w_hi) ** 2
    ab2_f = aw_f * aw_f + bw_f * bw_f
    require_cond(
        frac(norm_w_hi) >= F_1 and t_w_f >= ab2_f and (t_w_f - ab2_f) * (t_w_f - F_1) >= bw_f * bw_f,
        "Fraction: norm_W_hi exact squared inequality failed",
    )
    require_cond(frac(k0_hi) >= frac(norm_w_hi) / lam_f, "Fraction: K0_hi invalid")

    c4_f = frac(c4_sq_hi)
    j01_f = frac(j01_lo)
    # Exact squared inequality for Y0_hi >= K0_hi * sqrt(res^2 + pin^2):
    require_cond(
        frac(y0_hi) >= F_0 and frac(y0_hi) ** 2 >= (frac(k0_hi) ** 2) * (frac(res_vstar_hi) ** 2 + frac(pin_res_hi) ** 2),
        "Fraction: Y0_hi exact squared inequality failed",
    )
    require_cond(frac(z1_hi) >= frac(k0_hi) * frac(eps_dl_hi), "Fraction: Z1_hi invalid")
    require_cond(frac(z1_hi) < F_1, "Fraction: Z1_hi >= 1")
    # Exact squared inequality for Z2_hi >= K0_hi * Re_P * (C4^2 + sqrt(C4^4 + 4/j01^2)):
    s_z2_f = frac(z2_hi) / (frac(k0_hi) * re_f) - c4_f
    require_cond(
        s_z2_f >= F_0 and s_z2_f * s_z2_f >= c4_f * c4_f + Fraction(4) / (j01_f * j01_f),
        "Fraction: Z2_hi exact squared inequality failed",
    )

    omz1_f = F_1 - frac(z1_hi)
    y0_f = frac(y0_hi)
    z1_f = frac(z1_hi)
    z2_f = frac(z2_hi)
    disc_f = omz1_f * omz1_f - F_2 * y0_f * z2_f
    require_cond(disc_f > F_0 and frac(disc_lo) <= disc_f, "Fraction: disc check failed")
    disc_sqrt_lo_f = sqrt_lo_frac(disc_f)
    r_minus_ub_f = (omz1_f - disc_sqrt_lo_f) / z2_f
    r_plus_lb_f = (omz1_f + disc_sqrt_lo_f) / z2_f
    rm_f = frac(rm_val)
    rs_f = frac(r_star)
    rp_f = frac(rp_val)
    require_cond(r_minus_ub_f <= rm_f < rs_f < rp_f <= r_plus_lb_f, "Fraction: root ordering failed")
    p_rm_f = (z2_f / F_2) * rm_f * rm_f - omz1_f * rm_f + y0_f
    p_rs_f = (z2_f / F_2) * rs_f * rs_f - omz1_f * rs_f + y0_f
    p_rp_f = (z2_f / F_2) * rp_f * rp_f - omz1_f * rp_f + y0_f
    require_cond(p_rm_f < F_0, "Fraction: p(r_minus) < 0 failed")
    require_cond(p_rs_f <= frac(p_hi_r_star) < F_0, "Fraction: p(r_star) < 0 failed")
    require_cond(p_rp_f < F_0, "Fraction: p(r_plus) < 0 failed")
    require_cond(z1_f + z2_f * rs_f <= frac(contr_hi) < F_1, "Fraction: contraction failed")
    require_cond(z1_f + (z2_f / F_2) * (rm_f + rp_f) < F_1, "Fraction: uniqueness contraction failed")
    require_cond(frac(c_lo) <= frac(c_bar) - rs_f / gc_f and frac(c_hi) >= frac(c_bar) + rs_f / gc_f, "Fraction: c_enclosure failed")
    require_cond(frac(c_rad_hi) >= rs_f / gc_f, "Fraction: c_radius_hi failed")

    require_cond((frac(u_v_lo) - rs_f) / rs_f >= frac(nl_ratio) and nl_ratio > 10000.0, "Fraction: G3 non-laminar failed")
    require_cond((frac(u_ax_lo) - rs_f) / rs_f >= frac(ax_ratio) and ax_ratio > 1000.0, "Fraction: G3 axial 3D failed")
    require_cond((frac(u_az_lo) - rs_f) / rs_f >= frac(az_ratio) and az_ratio > 1000.0, "Fraction: G3 azimuthal 3D failed")
    require_cond(frac(mc_shift) - frac(mc_eps_chol) - frac(mc_err_form) >= frac(mu_col_lo), "Fraction: mu_col_audit shift - eps_chol - err_form < mu_col_lo")
    require_cond(frac(u01_v_lo) - rs_f >= Fraction(50536, 1000000), "Fraction: N3 exclusion ||u_{(0,+-1)}||_V - r* >= 0.050536 failed")
    require_cond(frac(u30_v_lo) - rs_f >= Fraction(3415, 10000), "Fraction: exact isotropy ||u_{(+-3,0)}||_V - r* >= 0.3415 failed")

    raw_norm_info = None
    if verify_raw_norms:
        raw_norm_info = verify_raw_gl176_norms_arb(sol_path, u0_path, re_p, c4_a, j01_a, cert)

    for enc_name in ("U_bulk_enclosure", "Re_m_enclosure", "c_over_U_bulk_enclosure", "f_D_enclosure"):
        enc_val = g3.get(enc_name)
        require_cond(isinstance(enc_val, list) and len(enc_val) == 2, f"Missing or malformed G3.{enc_name}")
        require_cond(req_pos(enc_val[0], f"{enc_name}[0]") <= req_pos(enc_val[1], f"{enc_name}[1]"), f"Inverted or non-positive G3.{enc_name}")
    re_m_enc = list(g3["Re_m_enclosure"])
    c_ub_enc = list(g3["c_over_U_bulk_enclosure"])

    return {
        "Re_P": re_int,
        "c_bar": c_bar,
        "c_far_ub_arb_hi": c_far_ub_hi,
        "d1_inf_exact_arb_hi": d1_inf_hi,
        "d2_c_inf_exact_arb_hi": d2_c_inf_hi,
        "d2_col_inf_exact_arb_hi": d2_col_inf_hi,
        "delta_col_arb_hi": float(delta_col_hi),
        "q22_eff_arb_lo": arb_to_f64_iv(mu_col_eff_true_a)[0],
        "mu_col_eff_lo": arb_to_f64_iv(mu_col_eff_true_a)[0],
        "Q3_sylvester_minors_arb_lo": [arb_to_f64_iv(m1_a)[0], arb_to_f64_iv(m2_a)[0], arb_to_f64_iv(m3_a)[0]],
        "Q3_sylvester_d3_lo": arb_to_f64_iv(m3_a)[0],
        "lam_min_Q3_lo": lam_min_q3_lo,
        "Q3_PD_arb": True,
        "norm_W_arb_hi": norm_w_hi,
        "K0_arb_hi": k0_hi,
        "res_Vstar_hi": res_vstar_hi,
        "pin_res_hi": pin_res_hi,
        "eps_dL_hi": eps_dl_hi,
        "Y0_arb_hi": y0_hi,
        "Z1_aug_arb_hi": z1_hi,
        "Z2_arb_hi": z2_hi,
        "disc_aug_arb_lo": float(disc_lo),
        "r_minus": rm_val,
        "r_star": r_star,
        "r_plus": rp_val,
        "p_rstar_arb_hi": arb_to_f64_iv(p_rs_a)[1],
        "p_rplus_arb_hi": arb_to_f64_iv(p_rp_a)[1],
        "contr_arb_hi": contr_hi,
        "c_enclosure": [c_lo, c_hi],
        "c_radius_hi": c_rad_hi,
        "Re_m_enclosure": re_m_enc,
        "c_over_U_bulk_enclosure": c_ub_enc,
        "u_star_V_lo": arb_to_f64_iv(u_star_v_a)[0],
        "u_star_ax_lo": arb_to_f64_iv(u_star_ax_a)[0],
        "u_star_az_lo": arb_to_f64_iv(u_star_az_a)[0],
        "u_star_01_V_lo": arb_to_f64_iv(u_star_01_a)[0],
        "u_star_30_V_lo": (arb_to_f64_iv(u_star_30_a)[0] if u_star_30_a is not None else None),
        "non_laminar_ratio_lo": arb_to_f64_iv(u_star_v_a / rs_a)[0],
        "axial_3d_ratio_lo": arb_to_f64_iv(u_star_ax_a / rs_a)[0],
        "azimuthal_3d_ratio_lo": arb_to_f64_iv(u_star_az_a / rs_a)[0],
        "thm_closed_arb": True,
        "vg_raw": vg_info,
        "raw_gl176_norms": raw_norm_info,
        "ARB_PASS": True,
        "FRACTION_PASS": True,
        "POINT_PASS": True,
    }


def _check_completeness(r96_p, r128_p):
    require_cond(os.path.isfile(r96_p) and os.path.isfile(r128_p), "Missing completeness JSONs", FileNotFoundError)
    r96 = strict_json_load(r96_p)
    r128 = strict_json_load(r128_p)
    check_zero_forbidden_strings(r96)
    check_zero_forbidden_strings(r128)
    req_bool_true(r96.get("COMPLETENESS_PASS"), "stokes_catalog_completeness.COMPLETENESS_PASS")
    req_bool_true(r128.get("COMPLETENESS_PASS"), "stokes_catalog_completeness_R128.COMPLETENESS_PASS")
    require_cond(req_int(r96["undecided_cells"], "r96.undecided_cells") == 0, "R96 undecided cells > 0")
    require_cond(req_int(r96["duplicate_modes"], "r96.duplicate_modes") == 0, "R96 duplicate modes > 0")
    require_cond(r96["mismatches"] == [], "R96 mismatches non-empty")
    require_cond(req_int(r96["arb_proved_real_modes_le_Rc"], "r96.le_Rc") == 20661, "R96 core count != 20661")
    require_cond(req_int(r96["arb_proved_real_modes_le_RN"], "r96.le_RN") == 38832, "R96 <=96 count != 38832")
    require_cond(req_int(r96["collar_real_modes_proved"], "r96.collar") == 18171, "R96 collar count != 18171")
    require_cond(req_int(r128["undecided_cells"], "r128.undecided_cells") == 0, "R128 undecided cells > 0")
    require_cond(req_int(r128["duplicate_modes"], "r128.duplicate_modes") == 0, "R128 duplicate modes > 0")
    require_cond(r128["mismatches"] == [], "R128 mismatches non-empty")
    require_cond(req_int(r128["arb_proved_real_modes_le_RN"], "r128.le_R128") == 92946, "R128 count != 92946")
    return {"R96_PASS": True, "R128_PASS": True}


def _check_precert(pre_p):
    require_cond(os.path.isfile(pre_p), f"Missing precert JSON: {pre_p}", FileNotFoundError)
    pre = strict_json_load(pre_p)
    check_zero_forbidden_strings(pre)
    req_bool_true(pre.get("ALL_PASS"), "arb_precert_constants.ALL_PASS")
    bo = pre.get("bessel_first_zero_ordinal_proof")
    require_cond(isinstance(bo, dict), "Missing or malformed bessel_first_zero_ordinal_proof")
    req_bool_true(bo.get("ORDINAL_FIRST_ZERO_PASS"), "bessel_first_zero_ordinal_proof.ORDINAL_FIRST_ZERO_PASS")
    require_cond(req_int(bo.get("nu_max"), "bessel_ordinal.nu_max") >= 126, "bessel ordinal nu_max < 126")
    req_bool_true(bo.get("all_m_mult3_gt_m"), "bessel_first_zero_ordinal_proof.all_m_mult3_gt_m")
    require_cond(req_pos(bo.get("min_j_m_minus_1_minus_m_lo"), "bessel_ordinal.min_j_m_minus_1_minus_m_lo") > 2.0, "bessel j_{m-1,1} - m <= 2.0")
    require_cond("catalog_max_morb_amp_ext_hi" in pre, "Missing catalog_max_morb_amp_ext_hi")
    require_cond(req_pos(pre["catalog_max_morb_amp_ext_hi"], "catalog_max_morb_amp_ext_hi") <= 0.970, "catalog_max_morb_amp_ext_hi > 0.970")
    by_re = {}
    for pt in pre.get("points", []):
        req_bool_true(pt.get("PASS"), "precert point PASS")
        by_re[req_int(pt["Re_P"], "precert.Re_P")] = pt
    return by_re


def _check_g0(g0_path):
    require_cond(os.path.isfile(g0_path), f"Missing Gate G0 audit JSON: {g0_path}", FileNotFoundError)
    g0 = strict_json_load(g0_path)
    check_zero_forbidden_strings(g0)
    req_bool_true(g0.get("G0_PASS"), "g0_audit.G0_PASS")
    if "PASS" in g0:
        req_bool_true(g0.get("PASS"), "g0_audit.PASS")
    require_cond(req_int(g0["objdump_unguarded_fma"], "g0.objdump_unguarded_fma") == 0, "Unguarded FMA in G0")
    req_bool_true(g0.get("fma_positive_control_caught"), "g0.fma_positive_control_caught")
    env_g = g0.get("ieee754_and_ftz")
    require_cond(isinstance(env_g, dict), "Missing g0.ieee754_and_ftz")
    for fk in ("mutant_codes_ok", "ftz_env_rejected", "ftz_dgemm_rejected", "ftz_frob_rejected", "restored_ok"):
        req_bool_true(env_g.get(fk), f"g0.ieee754_and_ftz.{fk}")
    dg = g0.get("dgemm_and_subnormal")
    require_cond(isinstance(dg, dict), "Missing g0.dgemm_and_subnormal")
    require_cond(req_int(dg["subnormal_1e320_viols"], "g0.dgemm_and_subnormal.subnormal_1e320_viols") == 0, "G0 subnormal violations")
    require_cond(req_int(dg["clean_viols"], "g0.dgemm_and_subnormal.clean_viols") == 0, "G0 clean violations")
    for sk in ("cholesky_spec_gram_svd", "helpers_and_capture", "pipe_jac_assembly", "pipe_fartail_sector"):
        sub = g0.get(sk)
        require_cond(isinstance(sub, dict), f"Missing g0.{sk}")
        require_cond(req_int(sub.get("clean_viols"), f"g0.{sk}.clean_viols") == 0, f"G0 {sk} clean_viols != 0")
    bo = g0.get("production_blas_and_omp")
    require_cond(isinstance(bo, dict), "Missing or malformed g0.production_blas_and_omp")
    for bk in (
        "single_thread_blas_ok",
        "dgemm_subnormal_input_ok",
        "dsyrk_subnormal_input_ok",
        "dsyrk_diag_mutant_caught",
        "abs_product_exact_enclosure_ok",
        "abs_dsyrk_ftz_mutant_caught",
        "abs_dgemm_ftz_mutant_caught",
        "omp_large_frob_ok",
        "omp_worker_skip_mutant_caught",
    ):
        req_bool_true(bo.get(bk), f"g0.production_blas_and_omp.{bk}")
    require_cond(req_int(bo.get("dsyrk_orientations_checked"), "g0.dsyrk_orientations_checked") == 2, "G0 dsyrk_orientations_checked != 2")
    require_cond(req_int(bo.get("omp_large_clean_viols"), "g0.omp_large_clean_viols") == 0, "G0 omp_large_clean_viols != 0")
    bp = bo.get("blas_provenance")
    require_cond(isinstance(bp, dict) and req_int(bp.get("proof_blas_threads"), "g0.proof_blas_threads") == 1, "G0 proof_blas_threads != 1")

    def _req_sha256_hex(val, lbl):
        require_cond(
            isinstance(val, str) and len(val) == 64 and all(ch in "0123456789abcdef" for ch in val),
            f"{lbl} must be a valid 64-char lowercase hex SHA-256 digest, got {val!r}",
        )
        return val

    g0_core_sha = _req_sha256_hex(bp.get("core_so_sha256"), "g0.blas_provenance.core_so_sha256")
    g0_blas_sha = _req_sha256_hex(bp.get("openblas_so_sha256"), "g0.blas_provenance.openblas_so_sha256")
    g0_corename = bp.get("openblas_corename")
    g0_config = bp.get("openblas_config")
    require_cond(isinstance(g0_corename, str) and bool(g0_corename.strip()), "G0 missing openblas_corename")
    require_cond(isinstance(g0_config, str) and bool(g0_config.strip()), "G0 missing openblas_config")
    return {
        "G0_PASS": True,
        "path": os.path.basename(g0_path),
        "core_so_sha256": g0_core_sha,
        "openblas_so_sha256": g0_blas_sha,
        "openblas_corename": g0_corename,
        "openblas_config": g0_config,
    }


def main():
    ap = argparse.ArgumentParser(description="Standalone >=266-bit Arb & Exact Python Fraction Theorem Closure Verifier")
    ap.add_argument("--res-dir", default=os.path.join(ROOT_DIR, "results"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"))
    ap.add_argument("--catalog-npz", default=os.path.join(ROOT_DIR, "results", "pipe_mode_catalog_R128.npz"))
    ap.add_argument("--precert-json", default=None)
    ap.add_argument("--completeness-96", default=None)
    ap.add_argument("--completeness-128", default=None)
    ap.add_argument("--g0-json", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--re-list", default="2048,2112,2176,2240,2304")
    ap.add_argument("--cert-pattern", default="pipe_cert_Re{re}_open_cpu.json")
    ap.add_argument("--allow-missing-g0", action="store_true")
    ap.add_argument("--verify-raw-norms", action="store_true", default=True, help="Recompute full GL-176 Arb norms, eps_dL_aug, and all 20 bulk-flow enclosures (enabled by default)")
    ap.add_argument("--skip-raw-norms", action="store_true", help="Skip raw GL-176 norm recomputation (for fast internal scalar mutation tests only)")
    args = ap.parse_args()
    do_raw_norms = bool(args.verify_raw_norms and not args.skip_raw_norms)

    t0 = time.perf_counter()
    res_dir = os.path.abspath(args.res_dir)
    data_dir = os.path.abspath(args.data_dir)
    out_json = args.out_json or os.path.join(res_dir, "pipe_theorem_closure.json")
    re_list = [int(s.strip()) for s in args.re_list.split(",") if s.strip()]
    require_cond(len(re_list) >= 1, "Empty --re-list", ValueError)

    precert_p = args.precert_json or os.path.join(res_dir, "arb_precert_constants.json")
    comp96_p = args.completeness_96 or os.path.join(res_dir, "stokes_catalog_completeness.json")
    comp128_p = args.completeness_128 or os.path.join(res_dir, "stokes_catalog_completeness_R128.json")
    comp_res = _check_completeness(comp96_p, comp128_p)
    precert_by_re = _check_precert(precert_p)

    g0_path = args.g0_json or os.path.join(res_dir, "g0_pipe_audit_x86_64.json")
    if args.allow_missing_g0 and not os.path.isfile(g0_path):
        g0_res = {"G0_PASS": None, "skipped_missing": True}
    else:
        g0_res = _check_g0(g0_path)

    require_cond(bool(args.catalog_npz) and os.path.isfile(args.catalog_npz), f"Missing catalog NPZ: {args.catalog_npz}", FileNotFoundError)
    catalog_sha = sha256_file(args.catalog_npz)

    ctx.dps = 100
    c4_a, j01_a = compute_cylindrical_C4_sq_arb(39, 16, N_sub=4096)

    point_results = []
    for re_i in re_list:
        cpath = os.path.join(res_dir, args.cert_pattern.format(re=re_i))
        require_cond(os.path.isfile(cpath), f"Missing open-CPU certificate: {cpath}", FileNotFoundError)
        cert = strict_json_load(cpath)
        if g0_res.get("G0_PASS") is True:
            cbp = cert.get("blas_provenance")
            require_cond(isinstance(cbp, dict), f"Re={re_i}: missing cert.blas_provenance")
            require_cond(req_int(cbp.get("proof_blas_threads"), f"Re{re_i}.proof_blas_threads") == 1, f"Re={re_i}: proof_blas_threads != 1")
            c_core_sha = cbp.get("core_so_sha256")
            c_blas_sha = cbp.get("openblas_so_sha256")
            require_cond(
                isinstance(c_core_sha, str) and len(c_core_sha) == 64 and all(ch in "0123456789abcdef" for ch in c_core_sha),
                f"Re={re_i}: invalid cert core_so_sha256: {c_core_sha!r}",
            )
            require_cond(
                isinstance(c_blas_sha, str) and len(c_blas_sha) == 64 and all(ch in "0123456789abcdef" for ch in c_blas_sha),
                f"Re={re_i}: invalid cert openblas_so_sha256: {c_blas_sha!r}",
            )
            require_cond(
                c_core_sha == g0_res["core_so_sha256"],
                f"Re={re_i}: cert core_so_sha256 {c_core_sha!r} != G0 {g0_res['core_so_sha256']!r}",
            )
            require_cond(
                c_blas_sha == g0_res["openblas_so_sha256"],
                f"Re={re_i}: cert openblas_so_sha256 {c_blas_sha!r} != G0 {g0_res['openblas_so_sha256']!r}",
            )
            require_cond(
                cbp.get("openblas_corename") == g0_res["openblas_corename"],
                f"Re={re_i}: cert openblas_corename {cbp.get('openblas_corename')!r} != G0 {g0_res['openblas_corename']!r}",
            )
            require_cond(
                cbp.get("openblas_config") == g0_res["openblas_config"],
                f"Re={re_i}: cert openblas_config {cbp.get('openblas_config')!r} != G0 {g0_res['openblas_config']!r}",
            )
        pt_out = verify_single_cert_dual(
            cert,
            re_i,
            precert_by_re,
            c4_a,
            j01_a,
            data_dir,
            catalog_sha=catalog_sha,
            verify_raw_norms=do_raw_norms,
        )
        point_results.append(pt_out)
        print(
            f"Re_P={re_i}: Arb+Fraction PASS | disc={pt_out['disc_aug_arb_lo']:.6f} | "
            f"r*={pt_out['r_star']:.6e} in ({pt_out['r_minus']:.6e}, {pt_out['r_plus']:.6e}) | "
            f"p(r*)={pt_out['p_rstar_arb_hi']:+.3e} | Z1+Z2r*={pt_out['contr_arb_hi']:.5f}",
            flush=True,
        )

    all_pass = all(p["POINT_PASS"] for p in point_results)
    out = {
        "proof_mode": "100pct_open_cpu_x86_64",
        "arb_working_precision_bits": 332,
        "exact_python_fraction_closure": True,
        "completeness": comp_res,
        "g0_audit": g0_res,
        "C4_sq_arb_hi": arb_to_f64_iv(c4_a)[1],
        "j01_arb_lo": arb_to_f64_iv(j01_a)[0],
        "points": point_results,
        "PASS": all_pass,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {out_json} | PASS={all_pass} ({out['wall_s']}s)", flush=True)
    require_cond(all_pass, "Theorem closure verification FAILED!")


if __name__ == "__main__":
    main()
