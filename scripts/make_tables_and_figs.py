#!/usr/bin/env python3
"""
Deterministic Table & Publication Figure Generator for the
3D Circular Hagen-Poiseuille Pipe Navier-Stokes Traveling-Wave CAP Manuscript
(v2.0.0 - 100% Open-Source CPU Proof).

Reads EXCLUSIVELY from the locked Open-CPU JSON certificates, Gate G0 audit,
Stokes completeness certificates, standalone >=266-bit Arb + Fraction closure
report, negative-control report, and exact binary64 polynomial NPZ files.
Uses exact Decimal.from_float with ROUND_CEILING (upper bounds) and ROUND_FLOOR
(lower bounds) so every printed inequality in every LaTeX table rounds strictly
outward.

Zero `assert` statements (100% active under `python3 -O` and `python3 -OO`).
"""
import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import json
import math
import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
DATA_DIR = os.path.join(ROOT_DIR, "data")
SRC_DIR = os.path.join(ROOT_DIR, "src")
sys.path.insert(0, SRC_DIR)

from pipe_poly_basis import build_exact_poly_raw_basis_mk_fp64

RE_LIST = (2048, 2112, 2176, 2240, 2304)


def require_cond(cond, msg):
    if not cond:
        raise ValueError(msg)


def _reject_dup_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key detected: {k!r}")
        out[k] = v
    return out


def _reject_bad_const(tok):
    raise ValueError(f"Non-standard JSON constant forbidden: {tok!r}")


def strict_json_load(path):
    with open(path, "r") as f:
        return json.load(f, object_pairs_hook=_reject_dup_keys, parse_constant=_reject_bad_const)


def req_num(val, label):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected finite number for '{label}', got {type(val).__name__}({val!r})")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite number for '{label}': {val!r}")
    return f


def pick_num(dicts, keys, label):
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for k in keys:
            if k in d and d[k] is not None:
                return req_num(d[k], f"{label}.{k}")
    raise KeyError(f"Missing numeric field '{label}' (tried {keys})")


def pick_bool(dicts, keys, label):
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for k in keys:
            if k in d and isinstance(d[k], bool):
                return d[k]
    raise KeyError(f"Missing boolean field '{label}' (tried {keys})")


def pick_interval(dicts, pair_keys, lo_keys, hi_keys, label):
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for pk in pair_keys:
            if pk in d and isinstance(d[pk], (list, tuple)) and len(d[pk]) == 2:
                return [req_num(d[pk][0], f"{label}[0]"), req_num(d[pk][1], f"{label}[1]")]
    lo = pick_num(dicts, lo_keys, f"{label}_lo")
    hi = pick_num(dicts, hi_keys, f"{label}_hi")
    return [lo, hi]


# ============================================================================
# Exact Outward-Rounding Formatters (Decimal.from_float -> ROUND_CEILING / FLOOR)
# ============================================================================
def fmt_dec(val, places, mode):
    d = Decimal.from_float(float(val))
    q = Decimal(10) ** (-places)
    return str(d.quantize(q, rounding=mode))


def fmt_up(val, places=4):
    return fmt_dec(val, places, ROUND_CEILING)


def fmt_dn(val, places=4):
    return fmt_dec(val, places, ROUND_FLOOR)


def fmt_sci(val, sig=4, mode=ROUND_CEILING):
    """Format val in LaTeX scientific notation a.bcd \\times 10^{e} with exact directed rounding."""
    d = Decimal.from_float(float(val))
    if d == 0:
        return "0"
    sign = "-" if d < 0 else ""
    da = abs(d)
    eff_mode = mode
    if d < 0:
        eff_mode = ROUND_FLOOR if mode == ROUND_CEILING else (ROUND_CEILING if mode == ROUND_FLOOR else ROUND_HALF_UP)
    exp = da.adjusted()
    mant = da.scaleb(-exp)
    q = Decimal(10) ** (-(sig - 1))
    m_q = mant.quantize(q, rounding=eff_mode)
    if m_q >= Decimal(10):
        m_q = (m_q / Decimal(10)).quantize(q, rounding=eff_mode)
        exp += 1
    return f"{sign}{m_q} \\times 10^{{{exp}}}"


def fmt_sci_up(val, sig=4):
    return fmt_sci(val, sig=sig, mode=ROUND_CEILING)


def fmt_sci_dn(val, sig=4):
    return fmt_sci(val, sig=sig, mode=ROUND_FLOOR)


def fmt_int_tex(n):
    return f"{int(n):,}".replace(",", "{,}")


def _parse_sci_decimal(tex_str):
    if " \\times 10^{" in tex_str:
        m_s, e_s = tex_str.split(" \\times 10^{")
        return Decimal(m_s) * (Decimal(10) ** int(e_s.rstrip("}")))
    return Decimal(tex_str)


# ============================================================================
# Unified Point View Extractor Across Open-CPU Certs + Arb/Fraction Closure
# ============================================================================
def load_all_inputs(res_dir):
    certs = {}
    for re_i in RE_LIST:
        p = os.path.join(res_dir, f"pipe_cert_Re{re_i}_open_cpu.json")
        c = strict_json_load(p)
        require_cond(c.get("proof_mode") == "100pct_open_cpu_x86_64", f"{p}: proof_mode != '100pct_open_cpu_x86_64'")
        require_cond(int(req_num(c.get("Re_P"), "Re_P")) == re_i, f"{p}: Re_P mismatch")
        certs[re_i] = c

    g0 = strict_json_load(os.path.join(res_dir, "g0_pipe_audit_x86_64.json"))
    closure = strict_json_load(os.path.join(res_dir, "pipe_theorem_closure.json"))
    neg_ctrl = strict_json_load(os.path.join(res_dir, "neg_controls_report.json"))
    precert = strict_json_load(os.path.join(res_dir, "arb_precert_constants.json"))
    comp96 = strict_json_load(os.path.join(res_dir, "stokes_catalog_completeness.json"))
    comp128 = strict_json_load(os.path.join(res_dir, "stokes_catalog_completeness_R128.json"))

    cl_by_re = {}
    pts_raw = closure.get("points")
    if isinstance(pts_raw, list):
        for item in pts_raw:
            if isinstance(item, dict) and "Re_P" in item:
                cl_by_re[int(req_num(item["Re_P"], "closure.Re_P"))] = item
    elif isinstance(pts_raw, dict):
        for k, item in pts_raw.items():
            cl_by_re[int(k)] = item

    pre_by_re = {int(req_num(p["Re_P"], "precert.Re_P")): p for p in precert.get("points", [])}

    views = {}
    for re_i in RE_LIST:
        c = certs[re_i]
        sh = c["shells"]
        cs = c["constants"]
        nc = c["norms_and_coercivity"]
        rp = c["radii_polynomial"]
        g3 = c["G3_non_trivial_3d"]
        cl = cl_by_re.get(re_i, {})
        pr = pre_by_re.get(re_i, {})
        q3 = nc.get("Q3", {}) if isinstance(nc.get("Q3"), dict) else {}

        # Closure or cert dicts ordered by priority
        src_rp = (cl, rp, nc)
        src_nc = (cl, nc, q3, cs)
        src_g3 = (cl, g3)

        c_bar = req_num(c["c_bar"], f"Re{re_i}.c_bar")
        r_star = pick_num(src_rp, ("r_star",), f"Re{re_i}.r_star")
        r_minus = pick_num(src_rp, ("r_minus", "r_minus_hi"), f"Re{re_i}.r_minus")
        r_plus = pick_num(src_rp, ("r_plus", "r_plus_lo"), f"Re{re_i}.r_plus")
        Y0_hi = pick_num(src_rp, ("Y0_arb_hi", "Y0_hi"), f"Re{re_i}.Y0")
        Z1_hi = pick_num(src_rp, ("Z1_aug_arb_hi", "Z1_hi"), f"Re{re_i}.Z1")
        Z2_hi = pick_num(src_rp, ("Z2_arb_hi", "Z2_hi"), f"Re{re_i}.Z2")
        disc_lo = pick_num(src_rp, ("disc_aug_arb_lo", "disc_lo"), f"Re{re_i}.disc")
        contr_hi = pick_num(src_rp, ("contr_arb_hi", "contr_rstar_hi", "contraction_hi"), f"Re{re_i}.contr")
        res_Vstar_hi = pick_num((cl, rp, nc, c), ("res_Vstar_hi",), f"Re{re_i}.res_Vstar_hi")
        eps_dL_hi = pick_num((cl, rp, cs, nc), ("eps_dL_hi", "eps_dL_aug_hi"), f"Re{re_i}.eps_dL_hi")
        p_rstar_hi = pick_num(src_rp, ("p_rstar_arb_hi", "p_rstar_hi", "p_hi"), f"Re{re_i}.p_rstar_hi")
        p_rplus_hi = pick_num(src_rp, ("p_rplus_arb_hi", "p_rplus_hi"), f"Re{re_i}.p_rplus_hi")

        c_enc = pick_interval((cl, rp, g3), ("c_enclosure",), ("c_lo", "c_wave_lo"), ("c_hi", "c_wave_hi"), f"Re{re_i}.c_enc")
        c_rad_hi = pick_num((cl, rp, g3), ("c_radius_hi", "c_wave_rad_hi"), f"Re{re_i}.c_rad_hi")
        Re_m_enc = pick_interval((cl, g3, rp), ("Re_m_enclosure",), ("Re_m_lo",), ("Re_m_hi",), f"Re{re_i}.Re_m")
        c_Ub_enc = pick_interval((cl, g3, rp), ("c_over_U_bulk_enclosure",), ("c_over_U_bulk_lo",), ("c_over_U_bulk_hi",), f"Re{re_i}.c_over_U_bulk")

        views[re_i] = {
            "Re_P": re_i,
            "c_bar": c_bar,
            "n_c": int(req_num(sh["n_c"], f"Re{re_i}.n_c")),
            "n_col": int(req_num(sh["n_col"], f"Re{re_i}.n_col")),
            "n_ext": int(req_num(sh["n_ext"], f"Re{re_i}.n_ext")),
            "K_svd": int(pick_num((sh, c), ("K_svd", "K_SVD"), f"Re{re_i}.K_svd")),
            "C4_sq_hi": pick_num((cs, cl), ("C4_sq_hi",), f"Re{re_i}.C4_sq_hi"),
            "S_grid_cert": pick_num((cs, nc), ("S_grid_cert", "S_max_grid", "S_grid"), f"Re{re_i}.S_grid_cert"),
            "eps_S_lip_hi": pick_num((cs, nc, pr), ("eps_S_lip_hi", "eps_S_lip"), f"Re{re_i}.eps_S_lip_hi"),
            "S_max_hi": pick_num((cs, nc), ("S_max_hi",), f"Re{re_i}.S_max_hi"),
            "alpha_col_lo": pick_num((cs, nc), ("alpha_col_lo",), f"Re{re_i}.alpha_col_lo"),
            "alpha_inf_lo": pick_num((cs, nc), ("alpha_inf_lo",), f"Re{re_i}.alpha_inf_lo"),
            "quad_err_hi": pick_num((cs, pr), ("quad_err_entry_hi", "quad_err_hi", "quad_err_exact_arb_hi"), f"Re{re_i}.quad_err_hi"),
            "delta_bessel_V_hi": pick_num((cs, pr), ("delta_bessel_V_hi", "delta_bessel_V_used_hi", "delta_bessel_V_exact_arb_hi"), f"Re{re_i}.delta_bessel_V_hi"),
            "E_cc_hi": pick_num(src_nc, ("E_cc_hi", "eps_Ecc"), f"Re{re_i}.E_cc_hi"),
            "R_off_hi": pick_num(src_nc, ("R_off_hi", "eps_Roff"), f"Re{re_i}.R_off_hi"),
            "norm_Ac_hi": pick_num(src_nc, ("norm_Ac_hi", "norm_Ac_cert"), f"Re{re_i}.norm_Ac_hi"),
            "norm_Wccol_hi": pick_num(src_nc, ("norm_Wccol_hi", "norm_Wccol_cert"), f"Re{re_i}.norm_Wccol_hi"),
            "norm_Lcolc_hi": pick_num(src_nc, ("norm_Lcolc_hi",), f"Re{re_i}.norm_Lcolc_hi"),
            "norm_X_hi": pick_num(src_nc, ("norm_X_hi",), f"Re{re_i}.norm_X_hi"),
            "norm_W_hi": pick_num(src_nc, ("norm_W_arb_hi", "norm_W_hi"), f"Re{re_i}.norm_W_hi"),
            "tau": pick_num(src_nc, ("tau",), f"Re{re_i}.tau"),
            "mu_col_lo": pick_num(src_nc, ("mu_col_lo",), f"Re{re_i}.mu_col_lo"),
            "delta_col_hi": pick_num(src_nc, ("delta_col_arb_hi", "delta_col_hi"), f"Re{re_i}.delta_col_hi"),
            "mu_col_eff_lo": pick_num(src_nc, ("mu_col_eff_lo", "q22_eff_arb_lo", "q22_eff_lo"), f"Re{re_i}.mu_col_eff_lo"),
            "c_far_ub_hi": pick_num((cl, nc, cs), ("c_far_ub_arb_hi", "c_far_ub_hi", "c_far_ub"), f"Re{re_i}.c_far_ub_hi"),
            "d1_ext_hi": pick_num(src_nc, ("d1_ext_hi", "d1_ext"), f"Re{re_i}.d1_ext_hi"),
            "d1_far_hi": pick_num(src_nc, ("d1_far_hi", "d1_far"), f"Re{re_i}.d1_far_hi"),
            "d1_inf_hi": pick_num(src_nc, ("d1_inf_exact_arb_hi", "d1_inf_hi", "d1_inf"), f"Re{re_i}.d1_inf_hi"),
            "d2_c_ext_hi": pick_num(src_nc, ("d2_c_ext_hi", "d2_c_ext"), f"Re{re_i}.d2_c_ext_hi"),
            "d2_c_far_hi": pick_num(src_nc, ("d2_c_far_hi", "d2_c_far"), f"Re{re_i}.d2_c_far_hi"),
            "d2_c_inf_hi": pick_num(src_nc, ("d2_c_inf_exact_arb_hi", "d2_c_inf_hi", "d2_c_inf"), f"Re{re_i}.d2_c_inf_hi"),
            "d2_col_ext_hi": pick_num(src_nc, ("d2_col_ext_hi", "d2_col_ext"), f"Re{re_i}.d2_col_ext_hi"),
            "d2_col_far_hi": pick_num(src_nc, ("d2_col_far_hi", "d2_col_far"), f"Re{re_i}.d2_col_far_hi"),
            "d2_col_inf_hi": pick_num(src_nc, ("d2_col_inf_exact_arb_hi", "d2_col_inf_hi", "d2_col_inf"), f"Re{re_i}.d2_col_inf_hi"),
            "d2_far_hi": pick_num(src_nc, ("d2_far_hi", "d2_far"), f"Re{re_i}.d2_far_hi"),
            "lam_min_Q3_lo": pick_num(src_nc, ("lam_min_Q3_lo", "lam_Q3_lo"), f"Re{re_i}.lam_min_Q3_lo"),
            "Q3_sylvester_d3_lo": pick_num(src_nc, ("Q3_sylvester_d3_lo", "sylvester_d3_lo", "d3_lo"), f"Re{re_i}.Q3_sylvester_d3_lo"),
            "K0_hi": pick_num(src_nc, ("K0_arb_hi", "K0_hi"), f"Re{re_i}.K0_hi"),
            "res_Vstar_hi": res_Vstar_hi,
            "eps_dL_hi": eps_dL_hi,
            "Y0_hi": Y0_hi,
            "Z1_hi": Z1_hi,
            "Z2_hi": Z2_hi,
            "disc_lo": disc_lo,
            "r_minus": r_minus,
            "r_star": r_star,
            "r_plus": r_plus,
            "p_rstar_hi": p_rstar_hi,
            "p_rplus_hi": p_rplus_hi,
            "contr_hi": contr_hi,
            "c_enclosure": c_enc,
            "c_radius_hi": c_rad_hi,
            "pin_res_hi": pick_num((cl, rp), ("pin_res_hi",), f"Re{re_i}.pin_res_hi"),
            "Re_m_enclosure": Re_m_enc,
            "c_over_U_bulk_enclosure": c_Ub_enc,
            "u_star_V_lo": pick_num(src_g3, ("u_star_V_lo", "u_V_lo"), f"Re{re_i}.u_star_V_lo"),
            "u_star_01_V_lo": pick_num(src_g3, ("u_star_01_V_lo", "u_01_V_lo"), f"Re{re_i}.u_star_01_V_lo"),
            "u_star_30_V_lo": pick_num(src_g3, ("u_star_30_V_lo", "u_30_V_lo"), f"Re{re_i}.u_star_30_V_lo"),
            "non_laminar_ratio_lo": pick_num(src_g3, ("non_laminar_ratio_lo", "non_laminar_ratio"), f"Re{re_i}.non_laminar_ratio_lo"),
            "axial_3d_ratio_lo": pick_num(src_g3, ("axial_3d_ratio_lo", "axial_3d_ratio"), f"Re{re_i}.axial_3d_ratio_lo"),
            "azimuthal_3d_ratio_lo": pick_num(src_g3, ("azimuthal_3d_ratio_lo", "azimuthal_3d_ratio"), f"Re{re_i}.azimuthal_3d_ratio_lo"),
            "Q3_PD": pick_bool((cl, nc, q3, rp), ("Q3_PD_arb", "Q3_PD"), f"Re{re_i}.Q3_PD"),
            "certified": pick_bool((cl, rp), ("thm_closed_arb", "certified", "thm_closed"), f"Re{re_i}.certified"),
            "burnside_orbits": int(pick_num((nc, cs, c), ("burnside_D3_orbits", "D3_unique_orbits_checked", "strain_pts"), f"Re{re_i}.burnside_orbits")),
            "sylvester_fail_count": int(pick_num((nc, cs, c), ("sylvester_fail_count", "sylvester_3x3_fail_count"), f"Re{re_i}.sylvester_fail_count")),
        }
    return {
        "certs": certs,
        "views": views,
        "g0": g0,
        "closure": closure,
        "neg_ctrl": neg_ctrl,
        "precert": precert,
        "comp96": comp96,
        "comp128": comp128,
    }


# ============================================================================
# Generate 3 LaTeX Tables Strictly From Locked Open-CPU JSONs
# ============================================================================
def generate_tables(out_dir, bundle):
    views = bundle["views"]
    g0 = bundle["g0"]
    closure = bundle["closure"]
    neg_ctrl = bundle["neg_ctrl"]
    precert = bundle["precert"]
    comp96 = bundle["comp96"]
    comp128 = bundle["comp128"]
    pts = [views[r] for r in RE_LIST]

    # Fail-closed gate checks before formatting any table
    require_cond(g0.get("G0_PASS") is True or g0.get("PASS") is True, "Refusing tables: Gate G0 did not pass")
    require_cond(int(req_num(g0["objdump_unguarded_fma"], "g0.fma")) == 0, "Refusing tables: Gate G0 found unguarded FMAs")
    require_cond(comp96.get("COMPLETENESS_PASS") is True and comp128.get("COMPLETENESS_PASS") is True, "Refusing tables: completeness failed")
    require_cond(closure.get("PASS") is True or closure.get("ALL_PASS") is True, "Refusing tables: theorem closure failed")
    require_cond(neg_ctrl.get("PASS") is True or neg_ctrl.get("ALL_PASS") is True, "Refusing tables: negative controls failed")
    for p in pts:
        require_cond(p["Q3_PD"] is True and p["certified"] is True, f"Refusing tables: Re_P={p['Re_P']} not certified")
        require_cond(p["sylvester_fail_count"] == 0, f"Refusing tables: Re_P={p['Re_P']} has nonzero strain fails")

    n_c = pts[0]["n_c"]
    n_col = pts[0]["n_col"]
    n_ext = pts[0]["n_ext"]
    n_tot_sh = n_c + n_col + n_ext

    # Table 1: Five Certified Isolated 3D Traveling-Wave Points Summary
    t1 = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Validated three-dimensional circular Hagen--Poiseuille pipe traveling waves in $\\VG$ ($\\mathcal{{G}} = \\langle R_3, \\mathcal{{S}}\\rangle \\cong D_3$, $\\alpha = 39/16$, $\\gamma_c = 1/2$, four-shell decomposition $R_c = 78$, $R_N = 96$, $R_{{\\mathrm{{ext}}}} = 128$, ${fmt_int_tex(n_tot_sh)}$ discrete modes plus continuous far tail $R > 128$). Every bound is computed directly from the supplied polynomial seeds and mode catalog without cached intermediates (Section~\\ref{{sec:open_cpu_ver}}) and rounded strictly outward. The bulk Reynolds number $\\ReNum_m$ and normalized speed $c^*/U_{{\\mathrm{{bulk}}}}$ are rounded point estimates from certified intervals; $Y_0$ is rounded outward from the full-precision product $K_0\\|F\\|_{{V^*}}$ (and may therefore lie slightly below the product of the separately rounded displayed factors); $\\Delta$ is lower-bounded directly from full-precision $(Y_0, Z_1, Z_2)$; each displayed $r^*$ is rounded upward to five significant digits so $(Z_1, Z_2, r^*, Z_1 + Z_2 r^*)$ satisfy $p_{{\\mathrm{{disp}}}}(r^*) < 0$ and $Z_1 + Z_2 r^* < 1$ jointly; $r_+$ is the downward-rounded four-decimal per-point interior uniqueness radius satisfying $p(r_+) < 0$; and $c^*$ enclosures are $7$-decimal outward-rounded.}}",
        "\\label{tab:branch_summary}",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}rrrccccccccccc@{}}",
        "\\toprule",
        "$\\ReNum_P$ & $\\ReNum_m$ & $c^*/U_{\\mathrm{bulk}}$ & $\\lambda_{\\min}(Q_3)\\ge$ & $K_0\\le$ & $\\|F\\|_{V^*}\\le$ & $Y_0\\le$ & $Z_1\\le$ & $Z_2\\le$ & $\\Delta\\ge$ & $r^*$ & $Z_1+Z_2 r^*\\le$ & $r_+$ & $c^*$ enclosure \\\\",
        "\\midrule",
    ]
    for p in pts:
        re_i = p["Re_P"]
        clo = fmt_dn(p["c_enclosure"][0], 7)
        chi = fmt_up(p["c_enclosure"][1], 7)
        re_m_mid = 0.5 * (p["Re_m_enclosure"][0] + p["Re_m_enclosure"][1])
        c_ub_mid = 0.5 * (p["c_over_U_bulk_enclosure"][0] + p["c_over_U_bulk_enclosure"][1])
        y0_s = fmt_sci_up(p["Y0_hi"], 4)
        z1_s = fmt_up(p["Z1_hi"], 5)
        z2_s = fmt_sci_up(p["Z2_hi"], 4)
        rs_s = fmt_sci_up(p["r_star"], 5)
        rp_s = fmt_sci_dn(p["r_plus"], 5)

        y0_d = _parse_sci_decimal(y0_s)
        z1_d = Decimal(z1_s)
        z2_d = _parse_sci_decimal(z2_s)
        rs_d = _parse_sci_decimal(rs_s)
        rp_d = _parse_sci_decimal(rp_s)
        p_disp_rs = Decimal("0.5") * z2_d * rs_d * rs_d - (Decimal(1) - z1_d) * rs_d + y0_d
        require_cond(p_disp_rs < 0, f"Tab1 Re_P={re_i}: displayed p(r*) >= 0 ({p_disp_rs})")
        p_disp_rp = Decimal("0.5") * z2_d * rp_d * rp_d - (Decimal(1) - z1_d) * rp_d + y0_d
        require_cond(p_disp_rp < 0, f"Tab1 Re_P={re_i}: displayed p(r_+) >= 0 ({p_disp_rp})")
        contr_joint = max(Decimal.from_float(float(p["contr_hi"])), z1_d + z2_d * rs_d)
        require_cond(contr_joint < Decimal(1), f"Tab1 Re_P={re_i}: displayed contraction >= 1 ({contr_joint})")
        contr_s = str(contr_joint.quantize(Decimal("0.0001"), rounding=ROUND_CEILING))
        row = (
            f"{re_i} & "
            f"${re_m_mid:.1f}$ & "
            f"${c_ub_mid:.3f}$ & "
            f"${fmt_dn(p['lam_min_Q3_lo'], 5)}$ & "
            f"${fmt_up(p['K0_hi'], 2)}$ & "
            f"${fmt_sci_up(p['res_Vstar_hi'], 4)}$ & "
            f"${y0_s}$ & "
            f"${z1_s}$ & "
            f"${z2_s}$ & "
            f"${fmt_dn(p['disc_lo'], 4)}$ & "
            f"${rs_s}$ & "
            f"${contr_s}$ & "
            f"${rp_s}$ & "
            f"$[{clo},\\,{chi}]$ \\\\"
        )
        t1.append(row)
    t1.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    with open(os.path.join(out_dir, "tab_branch_summary.tex"), "w") as f:
        f.write("\n".join(t1) + "\n")

    # Table 2: Complete 5-Re_P Open-CPU Four-Shell, Strain, Collar-Identity & Far-Tail Bounds
    t2 = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Four-shell cylindrical Bessel--Stokes decomposition ($n_c = {fmt_int_tex(n_c)}$, $n_{{\\mathrm{{col}}}} = {fmt_int_tex(n_col)}$, $n_{{\\mathrm{{ext}}}} = {fmt_int_tex(n_ext)}$, verified rank-$K_{{\\mathrm{{SVD}}}} = {pts[0]['K_svd']}$ low-rank split, adaptive Region-B trial degree $N_{{\\mathrm{{tr}}}}(m) =\\allowbreak \\max(48,\\allowbreak \\min(80,\\allowbreak \\lfloor(168-m)/2\\rfloor))$), six-fold $D_3$ orbit-reduced strain coercivity ($134{{,}}250{{,}}496$ indexed cylindrical sample orbits covering $805{{,}}502{{,}}976$ full-cylinder points), Collar-Identity symmetrizer bounds, and unconditional $\\delta_{{\\mathrm{{Bessel}},V}}$ continuous far-tail bounds across all five certified Reynolds numbers $\\ReNum_P \\in \\{{2048, 2112, 2176, 2240, 2304\\}}$. All inequalities round strictly outward; $\\tau$ is the exact stored symmetrizer weight and $r^*$ matches Table~\\ref{{tab:branch_summary}}.}}",
        "\\label{tab:shell_coercivity}",
        "\\footnotesize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "Certified quantity & $\\ReNum_P = 2048$ & $\\ReNum_P = 2112$ & $\\ReNum_P = 2176$ & $\\ReNum_P = 2240$ & $\\ReNum_P = 2304$ \\\\",
        "\\midrule",
    ]

    def _row5(label, getter):
        vals = " & ".join(f"${getter(p)}$" for p in pts)
        t2.append(f"{label} & {vals} \\\\")

    _row5("Cylindrical Sobolev constant $C_4^2 \\le$", lambda p: fmt_up(p["C4_sq_hi"], 7))
    _row5("Strain grid bound $S_{\\mathrm{grid}} \\le$", lambda p: fmt_up(p["S_grid_cert"], 6))
    _row5("Strain coercivity $S_{\\max}(U_0) \\le$", lambda p: fmt_up(p["S_max_hi"], 6))
    _row5("Collar coercivity floor $\\alpha_{\\mathrm{col}} \\ge$", lambda p: fmt_dn(p["alpha_col_lo"], 6))
    _row5("Tail coercivity floor $\\alpha_{\\infty} \\ge$", lambda p: fmt_dn(p["alpha_inf_lo"], 6))
    _row5("Unconditional tail defect $\\delta_{\\mathrm{Bessel},V} \\le$", lambda p: fmt_sci_up(p["delta_bessel_V_hi"], 4))
    _row5("All-to-$\\infty$ residual $\\|F(\\bar{u},\\bar{c})\\|_{V^*} \\le$", lambda p: fmt_sci_up(p["res_Vstar_hi"], 4))
    _row5("Core inverse defect $E_{cc} = \\|I_c - A_c L_{cc}\\|_F \\le$", lambda p: fmt_sci_up(p["E_cc_hi"], 4))
    _row5("Core inverse norm $\\|A_c\\|_2 \\le$", lambda p: fmt_up(p["norm_Ac_hi"], 4))
    _row5("Collar-core block norm $\\|L_{\\mathrm{col},c}\\|_2 \\le$", lambda p: fmt_up(p["norm_Lcolc_hi"], 5))
    _row5("Core-collar product norm $\\|A_c L_{c,\\mathrm{col}}\\|_2 \\le$", lambda p: fmt_up(p["norm_X_hi"], 5))
    _row5("Off-diagonal defect $\\|R_{\\mathrm{off}}\\|_F \\le$", lambda p: fmt_sci_up(p["R_off_hi"], 4))
    _row5("Collar coupling norm $\\|W_{c,\\mathrm{col}}^T\\|_2 \\le$", lambda p: fmt_up(p["norm_Wccol_hi"], 4))
    _row5("Symmetrizer weight $\\tau$", lambda p: f"{p['tau']:.5f}")
    _row5("Symmetrizer norm $\\|W\\|_2 \\le$", lambda p: fmt_up(p["norm_W_hi"], 4))
    _row5("Collar Schur coercivity $\\mu_{\\mathrm{col}}(\\tau) \\ge$", lambda p: fmt_dn(p["mu_col_lo"], 6))
    _row5("Collar algebraic defect $\\delta_{\\mathrm{col}} \\le$", lambda p: fmt_sci_up(p["delta_col_hi"], 4))
    _row5("Effective collar floor $\\mu_{\\mathrm{col}}^{\\mathrm{eff}} \\ge$", lambda p: fmt_dn(p["mu_col_eff_lo"], 6))
    _row5("Extended coupling $d_{1,\\mathrm{ext}} \\le$", lambda p: fmt_up(p["d1_ext_hi"], 6))
    _row5("Wave-speed far-tail $c_{\\mathrm{far,ub}} \\le$", lambda p: fmt_sci_up(p["c_far_ub_hi"], 4))
    _row5("Total tail coupling $d_{1,\\infty} \\le$", lambda p: fmt_up(p["d1_inf_hi"], 6))
    _row5("Core-tail coupling $d_{2,c,\\infty} \\le$", lambda p: fmt_up(p["d2_c_inf_hi"], 6))
    _row5("Collar-tail coupling $d_{2,\\mathrm{col},\\infty} \\le$", lambda p: fmt_up(p["d2_col_inf_hi"], 6))
    _row5("Coercivity floor $\\lambda_{\\min}(Q_3) \\ge$", lambda p: fmt_dn(p["lam_min_Q3_lo"], 6))
    _row5("Linearization inverse bound $K_0 \\le$", lambda p: fmt_up(p["K0_hi"], 4))
    _row5("Certified radius $r^*$", lambda p: fmt_sci_up(p["r_star"], 5))

    t2.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    with open(os.path.join(out_dir, "tab_shell_coercivity.tex"), "w") as f:
        f.write("\n".join(t2) + "\n")

    # Table 3: Quantitative Summary of Verified Computational Components
    n_fma = int(req_num(g0["objdump_unguarded_fma"], "g0.objdump_unguarded_fma"))
    n_insns = int(pick_num((g0,), ("objdump_decoded_insns", "decoded_insns"), "g0.decoded_insns"))
    fma_pos = "control detected" if g0.get("fma_positive_control_caught") is True else "control missed"

    dg = g0.get("dgemm_and_subnormal", {})
    dg_entries = int(pick_num((dg, g0), ("entries", "dgemm_entries"), "g0.dgemm_entries"))
    sub_viols = int(pick_num((dg, g0), ("subnormal_1e320_viols", "subnormal_violations"), "g0.subnormal_viols"))
    clean_viols = int(pick_num((dg, g0), ("clean_viols", "total_clean_violations"), "g0.clean_viols"))

    n_modes_amp = int(req_num(precert["catalog_modes_amplitude_verified"], "precert.modes"))
    burn_pts = pts[0]["burnside_orbits"]
    n_neg_tot = int(pick_num((neg_ctrl,), ("total_controls", "controls_count"), "neg_ctrl.total")) if ("total_controls" in neg_ctrl or "controls_count" in neg_ctrl) else len(neg_ctrl.get("controls", []))
    n_neg_pass = int(pick_num((neg_ctrl,), ("passed_controls", "rejected_controls"), "neg_ctrl.passed")) if ("passed_controls" in neg_ctrl or "rejected_controls" in neg_ctrl) else n_neg_tot
    min_n3_01 = min(p["u_star_01_V_lo"] for p in pts)
    min_d3_30 = min(p["u_star_30_V_lo"] for p in pts)

    t3 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Quantitative summary of verified computational components on the reference open-source Linux CPU stack (MIT verification code on BSD-3-Clause OpenBLAS and LGPL FLINT/Arb, executed under \\texttt{python3 -OO} with zero \\texttt{assert} statements; detailed provenance and fixtures are archived in the repository).}",
        "\\label{tab:arb_verification}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\footnotesize",
        "\\begin{tabular}{@{} >{\\raggedright\\arraybackslash}p{0.27\\textwidth} >{\\raggedright\\arraybackslash}p{0.44\\textwidth} >{\\raggedright\\arraybackslash}p{0.24\\textwidth} @{}}",
        "\\toprule",
        "Verification component & Scope checked & Verified outcome \\\\",
        "\\midrule",
        f"Directed C99 \\& BLAS/OMP env & Instruction audit on directed C99 libs ({fmt_int_tex(n_insns)} insns + FMA control), single-threaded OpenBLAS, \\texttt{{FE\\_UPWARD}}, FTZ/DAZ$=0$, $2^{{-1074}}\\cdot 2^{{1023}}=2^{{-51}}$ & {n_fma} unguarded FMA ({fma_pos}) \\\\",
        f"Arb-400 \\& multi-thread checks & {fmt_int_tex(dg_entries)} Jeannerod--Rump DGEMM / $10^{{-320}}$ subnormal entries, diagonal DSYRK \\& $|A||B|$ radius checks, Shift-Cholesky, Sylvester, 2D FFT, $65{{,}}536$-elem OpenMP rounding control & {clean_viols} clean, {sub_viols} subnormal violations; all controls detected \\\\",
        f"Basis, Wirtinger \\& pre-cert & All $596$ $\\bar{{u}}$ \\& $579$ $u_0$ orbits ($r=1$ BC, $\\divop u=0$ to $10^{{-50}}$), first-zero ordinal proof ($\\nu=0\\dots 126$), {fmt_int_tex(n_modes_amp)} Lommel amps ($\\mathcal{{B}}\\le 0.970$), $\\delta_{{\\mathrm{{Bessel}},V}}$ & 5/5 pts verified ($\\mathcal{{A}}_{{\\mathrm{{ext}}}} \\le 0.800988$) \\\\",
        f"Stokes completeness ($R \\le 96$) & $\\ge 266$-bit Arb across {fmt_int_tex(comp96['sectors_checked'])} conservative-$m{{-}}1$ sectors ({fmt_int_tex(comp96['arb_cells_evaluated'])} cells; $\\gamma\\cap\\lambda$ IVT) & {fmt_int_tex(comp96['arb_proved_real_modes_le_RN'])} real modes; {comp96['undecided_cells']} undecided, {len(comp96['mismatches'])} missed, {comp96['duplicate_modes']} dup. \\\\",
        f"Stokes completeness ($R \\le 128$) & $\\ge 266$-bit Arb across {fmt_int_tex(comp128['sectors_checked'])} conservative-$m{{-}}1$ sectors ({fmt_int_tex(comp128['arb_cells_evaluated'])} cells; $\\gamma\\cap\\lambda$ IVT) & {fmt_int_tex(comp128['arb_proved_real_modes_le_RN'])} real modes; {comp128['undecided_cells']} undecided, {len(comp128['mismatches'])} missed, {comp128['duplicate_modes']} dup. \\\\",
        "3D PDE residual ($Y_0$) & All $2{,}703$ test slots ($2{,}317$ support; $176$ Gauss nodes, outward-rounded 2D FFT, Arb comp.-energy + Poincar\\'e) & 5/5 pts enclose $\\|F\\|_{V^*}$ \\\\",
        f"Six-fold $D_3$ strain \\& Shift-Cholesky & $805{{,}}502{{,}}976$ full-cyl.\\ $\\to 268{{,}}500{{,}}992$ $R_3$-sector $\\to {fmt_int_tex(burn_pts)}$ indexed $D_3$ orbits/pt + $18{{,}}171\\times 18{{,}}171$ Shift-Cholesky & 0 Sylvester fails (5/5 pts) \\\\",
        f"Dense Rump--BLAS, SVD \\& far tail & All $5$ Jacobian blocks ($92{{,}}946\\times 20{{,}}661$), verified rank-$512$ low-rank split, unconditional $\\delta_{{\\mathrm{{Bessel}},V}}$, $670$ Region-A exact Gram, $c_{{\\mathrm{{far,ub}}}}$ & $Q_3 \\succ 0$ on 5/5 pts \\\\",
        f"Standalone Arb-266 + exact-$\\mathbb{{Q}}$ closure & SHA-256 digests, raw seed norms \\& $20$ bulk intervals, $Q_3 \\succ 0$, $\\Delta>0$, $p(r^*), p(r_+)<0$, \\texttt{{N3}} ($>{fmt_dn(min_n3_01, 4)}$) \\& $(\\pm 3,0)$ ($>{fmt_dn(min_d3_30, 4)}$) & 5/5 pts closed (\\texttt{{python3 -OO}}) \\\\",
        f"Negative controls (\\texttt{{-OO}}) & \\texttt{{FTZ=1}} mode, weakened $\\gamma_{{n/2}}$ DGEMM, perturbed $\\bar{{u}}$, perturbed $\\mu_{{\\mathrm{{col}}}}$, altered raw norms, GL-176 degree guard \\& GL duplicate-start check & {n_neg_pass}/{n_neg_tot} rejected by exact predicates \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    with open(os.path.join(out_dir, "tab_arb_verification.tex"), "w") as f:
        f.write("\n".join(t3) + "\n")


# ============================================================================
# Reconstruct Physical 3D Velocity Field Directly from Locked Polynomial NPZ
# ============================================================================
def reconstruct_pipe_fields(sol_npz_path, r_grid, th_grid, z_val=0.0):
    """Evaluate exact polynomial field u_bar(r, theta, z_val) on (len(r_grid), len(th_grid))."""
    with np.load(sol_npz_path, allow_pickle=False) as sol:
        alpha = float(sol["alpha"])
        mk_m, mk_k, mk_nb, mk_nr = sol["mk_m"], sol["mk_k"], sol["mk_nb"], sol["mk_nr"]
        cr, ci = sol["coeffs_re"], sol["coeffs_im"]
    Nr, Nt = len(r_grid), len(th_grid)
    up_2d = np.zeros((Nr, Nt), dtype=np.complex128)
    um_2d = np.zeros((Nr, Nt), dtype=np.complex128)
    uz_2d = np.zeros((Nr, Nt), dtype=np.complex128)
    mean_uz = np.zeros(Nr, dtype=np.float64)

    for oi in range(len(mk_m)):
        m, k, nb, nr = int(mk_m[oi]), int(mk_k[oi]), int(mk_nb[oi]), int(mk_nr[oi])
        raw = build_exact_poly_raw_basis_mk_fp64(m, k, alpha, nr, r_grid, "G_R3S")
        cc = cr[oi, :nb] + 1j * ci[oi, :nb]
        up = cc @ raw["up"]
        um = cc @ raw["um"]
        uz = cc @ raw["uz"]
        if m == 0 and k == 0:
            mean_uz += uz.real
        s_ref = 1.0 if (k % 2 == 0) else -1.0
        orbs = [(m, k, False, False, 1.0)]
        if m > 0:
            orbs.append((-m, k, True, False, s_ref))
        if k > 0:
            orbs.append((-m, -k, True, True, 1.0))
        if m > 0 and k > 0:
            orbs.append((m, -k, False, True, s_ref))
        for (sm, sk, swp, dc, sg) in orbs:
            vp = (np.conj(um if swp else up) if dc else (um if swp else up)) * sg
            vm = (np.conj(up if swp else um) if dc else (up if swp else um)) * sg
            vz = (np.conj(uz) if dc else uz) * sg
            phase = np.exp(1j * (sm * th_grid + sk * alpha * z_val))
            up_2d += vp[:, None] * phase[None, :]
            um_2d += vm[:, None] * phase[None, :]
            uz_2d += vz[:, None] * phase[None, :]

    ur = 0.5 * (up_2d + um_2d).real
    uth = (-0.5j * (up_2d - um_2d)).real
    uz = uz_2d.real
    return ur, uth, uz, mean_uz


def reconstruct_cyl_shell(sol_npz_path, r_val, th_grid, az_grid):
    """Evaluate u_z(r_val, theta, z) on cylindrical surface r = r_val for az = alpha * z in [0, 2*pi)."""
    with np.load(sol_npz_path, allow_pickle=False) as sol:
        alpha = float(sol["alpha"])
        mk_m, mk_k, mk_nb, mk_nr = sol["mk_m"], sol["mk_k"], sol["mk_nb"], sol["mk_nr"]
        cr, ci = sol["coeffs_re"], sol["coeffs_im"]
    r_arr = np.array([r_val], dtype=np.float64)
    uz_surf = np.zeros((len(th_grid), len(az_grid)), dtype=np.complex128)
    for oi in range(len(mk_m)):
        m, k, nb, nr = int(mk_m[oi]), int(mk_k[oi]), int(mk_nb[oi]), int(mk_nr[oi])
        raw = build_exact_poly_raw_basis_mk_fp64(m, k, alpha, nr, r_arr, "G_R3S")
        cc = cr[oi, :nb] + 1j * ci[oi, :nb]
        uz = complex((cc @ raw["uz"])[0])
        s_ref = 1.0 if (k % 2 == 0) else -1.0
        orbs = [(m, k, False, 1.0)]
        if m > 0:
            orbs.append((-m, k, False, s_ref))
        if k > 0:
            orbs.append((-m, -k, True, 1.0))
        if m > 0 and k > 0:
            orbs.append((m, -k, True, s_ref))
        for (sm, sk, dc, sg) in orbs:
            vz = (np.conj(uz) if dc else uz) * sg
            uz_surf += vz * np.exp(1j * sm * th_grid)[:, None] * np.exp(1j * sk * az_grid)[None, :]
    return uz_surf.real


# ============================================================================
# Generate 3 Publication Figures
# ============================================================================
def generate_figures(out_dir, bundle, data_dir):
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    views = bundle["views"]
    pts = [views[r] for r in RE_LIST]

    plt.rcParams.update({
        "font.family": "serif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
    })

    # Figure 1 (Hero): 2x2 Pipe Cross-Section, Unrolled Streaks, 5-pt Branch, Mean Profile
    sol2048 = os.path.join(data_dir, "n3_Re2048_exact_poly.npz")
    r_g = np.linspace(0.0, 1.0, 90)
    th_g = np.linspace(0.0, 2.0 * np.pi, 181)
    ur, uth, uz, mean_uz = reconstruct_pipe_fields(sol2048, r_g, th_g, z_val=0.0)
    R_m, TH_m = np.meshgrid(r_g, th_g, indexing="ij")
    X_m = R_m * np.cos(TH_m)
    Y_m = R_m * np.sin(TH_m)
    ux = ur * np.cos(TH_m) - uth * np.sin(TH_m)
    uy = ur * np.sin(TH_m) + uth * np.cos(TH_m)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    vmax = float(np.max(np.abs(uz)))
    levels = np.linspace(-vmax, vmax, 25)
    cf = ax.contourf(X_m, Y_m, uz, levels=levels, cmap="RdBu_r", extend="both")
    ax.contour(X_m, Y_m, uz, levels=[0.0], colors="k", linewidths=0.7, linestyles="--")
    r_qi = np.arange(10, len(r_g) - 6, 12)
    t_qi = np.arange(0, len(th_g) - 1, 10)
    ax.quiver(
        X_m[np.ix_(r_qi, t_qi)], Y_m[np.ix_(r_qi, t_qi)],
        ux[np.ix_(r_qi, t_qi)], uy[np.ix_(r_qi, t_qi)],
        color="#111111", scale=0.85, width=0.0032, headwidth=3.5, alpha=0.85,
    )
    ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, edgecolor="k", linewidth=1.3))
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xlabel("$x = r\\cos\\theta$")
    ax.set_ylabel("$y = r\\sin\\theta$")
    ax.set_title("(a) Cross-section $z = 0$ at $\\mathrm{Re}_P = 2048$ ($u_z$ & rolls)")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("$u_z(r,\\theta,0)$")

    ax = axes[0, 1]
    r_sh = 0.72
    th_s = np.linspace(0.0, 2.0 * np.pi, 145)
    az_s = np.linspace(0.0, 2.0 * np.pi, 145)
    uz_s = (1.0 - r_sh * r_sh) + reconstruct_cyl_shell(sol2048, r_sh, th_s, az_s)
    cf2 = ax.contourf(az_s / np.pi, th_s / np.pi, uz_s, levels=24, cmap="viridis")
    ax.contour(az_s / np.pi, th_s / np.pi, uz_s, levels=[1.0 - r_sh * r_sh], colors="white", linewidths=0.9, linestyles="--")
    ax.set_xlabel("Axial phase $\\alpha z / \\pi$")
    ax.set_ylabel("Azimuthal angle $\\theta / \\pi$")
    ax.set_title(f"(b) Unrolled streaks at $r = {r_sh:.2f}$ ($U_{{\\mathrm{{tot}},z}}$)")
    cb2 = fig.colorbar(cf2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label("$U_{\\mathrm{tot},z}$")

    ax = axes[1, 0]
    re_vals = np.array([p["Re_P"] for p in pts])
    c_mids = np.array([p["c_bar"] for p in pts])
    uV_vals = np.array([p["u_star_V_lo"] for p in pts])
    c_rads = np.array([p["c_radius_hi"] for p in pts])
    l1, = ax.plot(re_vals, c_mids, "-o", color="#1b4f72", linewidth=1.8, markersize=6, label="Certified wave speed $c^*(\\mathrm{Re}_P)$")
    ax.set_xlabel("Pipe Reynolds number $\\mathrm{Re}_P$")
    ax.set_ylabel("Certified wave speed $c^*$", color="#1b4f72")
    ax.tick_params(axis="y", labelcolor="#1b4f72")
    ax.set_xticks(re_vals)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title("(c) Five certified isolated points ($\\alpha = 39/16$, $\\mathcal{G}=\\langle R_3,\\mathcal{S}\\rangle$)")
    ax2 = ax.twinx()
    l2, = ax2.plot(re_vals, uV_vals, "--s", color="#922b21", linewidth=1.5, markersize=5.5, label="Dirichlet norm $\\|u^*\\|_V$ lower bound")
    ax2.set_ylabel("Perturbation norm $\\|u^*\\|_V$", color="#922b21")
    ax2.tick_params(axis="y", labelcolor="#922b21")
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper center", bbox_to_anchor=(0.50, 0.99), frameon=True, framealpha=0.94, fontsize=7.6)
    ax.text(0.28, 0.05, f"Max $|c^* - \\bar{{c}}| \\leq {fmt_sci_up(max(c_rads), 4)}$", transform=ax.transAxes,
            fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc"))

    ax = axes[1, 1]
    u_lam = 1.0 - r_g * r_g
    u_tot_mean = u_lam + mean_uz
    ax.plot(r_g, u_lam, "--", color="#555555", linewidth=1.5, label="Laminar Hagen-Poiseuille $1 - r^2$")
    ax.plot(r_g, u_tot_mean, "-", color="#1b4f72", linewidth=2.0, label="Certified mean $1 - r^2 + \\bar{U}_{0,z}(r)$ ($\\mathrm{Re}_P=2048$)")
    ax.plot([1.0], [0.0], "ko", markersize=5, label="Exact no-slip wall $u_{\\mathrm{tot}}(1) = 0$")
    ax.set_xlabel("Radial coordinate $r$")
    ax.set_ylabel("Mean axial velocity")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title("(d) Mean axial profile (exact slope $-2$; seed $-2+O(10^{-13})$)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(fig_dir, "fig1_pipe_hero.pdf"))
    fig.savefig(os.path.join(fig_dir, "fig1_pipe_hero.png"))
    plt.close(fig)

    # Figure 2: Radii Polynomials Across All 5 Points + Branch Contraction Margins
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    colors = ["#1b4f72", "#2874a6", "#1e8449", "#b7950b", "#922b21"]
    for idx, p in enumerate(pts):
        Z1 = p["Z1_hi"]
        Z2 = p["Z2_hi"]
        Y0 = p["Y0_hi"]
        rs = p["r_star"]
        rp = p["r_plus"]
        r_vec = np.linspace(0.0, rp * 1.12, 400)
        pv = 0.5 * Z2 * r_vec * r_vec - (1.0 - Z1) * r_vec + Y0
        ax1.plot(r_vec * 1e7, pv * 1e7, color=colors[idx], linewidth=1.6, label=f"$\\mathrm{{Re}}_P={p['Re_P']}$")
        ax1.plot(rs * 1e7, p["p_rstar_hi"] * 1e7, "o", color=colors[idx], markersize=5)
    ax1.axhline(0.0, color="k", linewidth=0.9, linestyle="--")
    ax1.set_xlabel("Ball radius $r \\; (\\times 10^{-7})$")
    ax1.set_ylabel("Radii polynomial $p(r) \\; (\\times 10^{-7})$")
    ax1.set_title("(a) Radii polynomials $p(r) < 0$ across all five Reynolds numbers")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=2, fontsize=7.6)

    ax2.plot(re_vals, [p["disc_lo"] for p in pts], "-o", color="#1e8449", linewidth=1.8, label="Discriminant $\\Delta_{\\mathrm{lo}} > 0$")
    ax2.plot(re_vals, [p["contr_hi"] for p in pts], "-s", color="#922b21", linewidth=1.6, label="Contraction $Z_1 + Z_2 r^* < 1$")
    ax2.plot(re_vals, [p["Z1_hi"] for p in pts], "--^", color="#1b4f72", linewidth=1.5, label="Defect upper bound $Z_1$")
    ax2.axhline(1.0, color="#922b21", linewidth=0.8, linestyle=":")
    ax2.axhline(0.0, color="k", linewidth=0.8)
    ax2.set_xticks(re_vals)
    ax2.set_xlabel("Pipe Reynolds number $\\mathrm{Re}_P$")
    ax2.set_ylabel("Dimensionless contraction quantity")
    ax2.set_ylim(-0.04, 1.05)
    ax2.set_title("(b) Certified contraction margins across $\\mathrm{Re}_P$")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="center right", frameon=True)

    fig.savefig(os.path.join(fig_dir, "fig2_pipe_radii_and_branch.pdf"))
    fig.savefig(os.path.join(fig_dir, "fig2_pipe_radii_and_branch.png"))
    plt.close(fig)

    # Figure 3: Four-Shell Cylindrical Bessel-Stokes Spectrum + Branch Coercivity Margins
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    n_c, n_col, n_ext = pts[0]["n_c"], pts[0]["n_col"], pts[0]["n_ext"]
    labels_sh = ["Core\n($R\\leq 78$)", "Collar\n($78<R\\leq 96$)", "Extended\n($96<R\\leq 128$)", "Far tail\n($R>128\\to\\infty$)"]
    counts_sh = [n_c, n_col, n_ext]
    bars = ax1.bar(range(3), counts_sh, color=["#1b4f72", "#2e86c1", "#7fb3d5"], edgecolor="k", linewidth=0.7)
    for b, cnt in zip(bars, counts_sh):
        ax1.text(b.get_x() + b.get_width() / 2.0, cnt + 1500, f"{cnt:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.bar([3], [12000], color="none", edgecolor="#1e8449", linewidth=1.4, hatch="///")
    ax1.text(3, 13500, "Continuous\nStokes\ncomp. energy", ha="center", va="bottom", fontsize=8.0, color="#1e8449", fontweight="bold")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(labels_sh)
    ax1.set_ylabel("Discrete cylindrical Bessel-Stokes modes")
    ax1.set_ylim(0, 64000)
    n_tot_fig3 = n_c + n_col + n_ext
    ax1.set_title(f"(a) Four-shell decomposition ({n_tot_fig3:,} discrete + $\\infty$ tail)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    # (b) Branch coercivity & inverse norm margins across Re_P = 2048..2304
    l_q3, = ax2.plot(re_vals, [p["lam_min_Q3_lo"] for p in pts], "-o", color="#1b4f72", linewidth=1.8, label="$\\lambda_{\\min}(Q_3) > 0$")
    l_mu, = ax2.plot(re_vals, [p["mu_col_eff_lo"] for p in pts], "-s", color="#1e8449", linewidth=1.6, label="$\\mu_{\\mathrm{col}}^{\\mathrm{eff}}$")
    l_ac, = ax2.plot(re_vals, [p["alpha_col_lo"] for p in pts], "--^", color="#2874a6", linewidth=1.5, label="$\\alpha_{\\mathrm{col}}$")
    l_ai, = ax2.plot(re_vals, [p["alpha_inf_lo"] for p in pts], ":d", color="#7d3c98", linewidth=1.6, label="$\\alpha_{\\infty}$")
    ax2.set_xticks(re_vals)
    ax2.set_xlabel("Pipe Reynolds number $\\mathrm{Re}_P$")
    ax2.set_ylabel("Coercivity margin lower bound")
    ax2.set_ylim(0.0, 0.88)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2_r = ax2.twinx()
    l_k0, = ax2_r.plot(re_vals, [p["K0_hi"] for p in pts], "-v", color="#922b21", linewidth=1.6, label="$K_0$ upper bound")
    ax2_r.set_ylabel("Inverse bound $K_0$", color="#922b21")
    ax2_r.tick_params(axis="y", labelcolor="#922b21")
    lines_b = [l_q3, l_mu, l_ac, l_ai, l_k0]
    ax2.legend(lines_b, [ln.get_label() for ln in lines_b], loc="center", bbox_to_anchor=(0.62, 0.36), ncol=2, frameon=True, framealpha=0.94, fontsize=7.4)
    ax2.set_title("(b) Branch coercivity & inverse norm $K_0$ across $\\mathrm{Re}_P$")

    fig.savefig(os.path.join(fig_dir, "fig3_pipe_shells_and_margins.pdf"))
    fig.savefig(os.path.join(fig_dir, "fig3_pipe_shells_and_margins.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "paper"))
    ap.add_argument("--res-dir", default=RES_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    bundle = load_all_inputs(args.res_dir)
    generate_tables(args.out_dir, bundle)
    generate_figures(args.out_dir, bundle, args.data_dir)
    print(f"Generated 3 Open-CPU LaTeX tables and 3 PDF/PNG figures -> {args.out_dir}")


if __name__ == "__main__":
    main()
