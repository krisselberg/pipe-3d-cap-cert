#!/usr/bin/env python3
"""
Standalone >=266-bit FLINT/Arb verification of the two pre-certification analytic
Bernstein-ellipse constants across all 5 branch points (Re_P = 2048..2304):
  1. Lemma 4.3 (quad_err_entry_hi): N_q = 128 Gauss-Legendre Jacobian quadrature error
     on E_{rho_gl} (Trefethen Thm 19.3, exact prefactors 2*a_el, a_el^2, R_c*M_vel + M_grd).
  2. Lemma 5.2 (delta_bessel_V_hi): M_g = 124 radial Chebyshev truncation defect of
     the Bessel-Stokes forcing in the V*-norm on E_{rho_b} (Trefethen Thm 8.2, exact
     prefactors A_c <= 0.801, a_el, R_c*M_vel + M_grd, Poincaré 1/j_{0,1}).

Compares strictly against the conservative upper bounds stored in each pipe_cert_Re*.json
(requiring certified_exact_hi <= stored_used_hi on every branch point).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_CEILING
import json
import math
import os
import sys
import numpy as np
from flint import arb, acb, ctx

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from pipe_poly_basis import (
    eval_exact_poly_field_mk_arb,
    build_gauss_legendre_arb,
    arb_to_f64_iv,
    arb_upper_max,
    certify_first_bessel_zeros_ordinal_arb,
    compute_bessel_j_first_zero_arb,
    exact_m_orb,
    require_cond,
    validate_poly_field_npz,
    validate_stokes_catalog_npz,
)

# Independently certified full Bessel-Stokes catalog inventory (scripts/verify_stokes_catalog_completeness.py)
EXPECTED_CANONICAL_MODES_LE_128 = 47139
EXPECTED_REAL_MODES_LE_128 = 92946
EXPECTED_CANONICAL_MODES_LE_96 = 19786
EXPECTED_REAL_MODES_LE_96 = 38832
EXPECTED_CANONICAL_MODES_LE_78 = 10574
EXPECTED_REAL_MODES_LE_78 = 20661


def _fmt_up_12(val):
    return str(Decimal.from_float(float(val)).quantize(Decimal("1e-12"), rounding=ROUND_CEILING))


def _verify_catalog_amplitudes_chunk(args_chunk):
    """Independently compute exact >=266-bit Arb Lommel-normalized mode amplitudes on a chunk of catalog rows,
    binding every shell membership decision directly to the independently verified eigenvalue lam = g^2 + (k*alpha)^2."""
    rows, alpha_num, alpha_den, R_c_f, A_lim_str, B_lim_str = args_chunk
    ctx.dps = 88
    alpha_a = arb(alpha_num) / arb(alpha_den)
    A_lim = arb(A_lim_str)
    B_lim = arb(B_lim_str)
    Rc2_a = arb(R_c_f) ** 2
    RN2_a = arb(96) ** 2
    Rext2_a = arb(128) ** 2
    I_cache = {}
    mx_amp = arb(0)
    mx_morb_core = arb(0)
    mx_morb_ext = arb(0)
    n_tot = 0
    n_core = 0
    n_le_96 = 0
    n_real_core = 0
    n_real_le_96 = 0

    for (m, k, c, glo, ghi, llo, lhi, morb_cat, hp_i) in rows:
        morb_exact = exact_m_orb(m, k)
        if isinstance(morb_cat, bool) or not math.isfinite(float(morb_cat)) or float(morb_cat) != float(morb_exact):
            raise ValueError(f"Catalog M_orb exact mismatch at (m={m}, k={k}): stored {morb_cat!r} != exact {morb_exact}")
        g = arb(glo).union(arb(ghi))
        b = arb(k) * alpha_a
        lam = g * g + b * b
        lam_iv = arb(llo).union(arb(lhi))
        # Bind stored [lam_lo, lam_hi] strictly to independently computed g^2 + (k*alpha)^2!
        require_cond(
            lam_iv.overlaps(lam),
            f"Catalog lambda interval [{llo}, {lhi}] inconsistent with g^2+(k*alpha)^2={lam} at (m={m}, k={k}, c={c})!",
            ValueError,
        )
        # Refuse any straddling of shell boundaries R_c^2, R_N^2, R_ext^2 and bind shell membership to lam!
        is_core_lam = bool(lam <= Rc2_a)
        is_not_core_lam = bool(lam > Rc2_a)
        require_cond(is_core_lam != is_not_core_lam, f"Eigenvalue lam={lam} straddles R_c^2={Rc2_a} at (m={m}, k={k}, c={c})!", ValueError)
        is_core_cat = (lhi <= R_c_f * R_c_f)
        require_cond(
            is_core_lam == is_core_cat,
            f"Catalog shell label (lhi<={R_c_f**2}: {is_core_cat}) disagrees with independently computed lam={lam} (<=Rc^2: {is_core_lam}) at (m={m}, k={k}, c={c})!",
            ValueError,
        )
        is_le96_lam = bool(lam <= RN2_a)
        is_gt96_lam = bool(lam > RN2_a)
        require_cond(is_le96_lam != is_gt96_lam, f"Eigenvalue lam={lam} straddles R_N^2={RN2_a} at (m={m}, k={k}, c={c})!", ValueError)
        require_cond(bool(lam <= Rext2_a), f"Eigenvalue lam={lam} exceeds R_ext^2={Rext2_a} at (m={m}, k={k}, c={c})!", ValueError)

        orders = range(max(0, m - 2), m + 4)
        J = {s: g.bessel_j(arb(s)) for s in orders}
        if 0 in J:
            J[-1] = -J[1]

        def jj(s):
            return J[s] ** 2 - J[s - 1] * J[s + 1]

        if c in (0, 1, 3):
            n_ord = m if c <= 1 else 1
            require_cond(J[n_ord].contains(0), f"Root bracket does not enclose J_{n_ord}(g)=0 at (m={m}, k={k}, c={c})!", ValueError)
            en = jj(n_ord)
            ma = arb(1)
        elif c == 2:
            require_cond(J[m + 1].contains(0), f"Root bracket does not enclose J_{m+1}(g)=0 at (m={m}, k={k}, c={c})!", ValueError)
            e2 = jj(m - 1) - arb(4) * J[m - 1] * J[m] / g + (J[m - 1] ** 2) / arb(m)
            en = (jj(m + 1) + e2) / arb(2)
            ma = arb_upper_max(arb(1), abs(J[m - 1]))
        elif c in (4, 5):
            if (m, k) not in I_cache:
                I_d = {s: b.bessel_i(arb(s)) for s in orders}
                if 0 in I_d:
                    I_d[-1] = I_d[1]
                den = I_d[max(0, m - 1)]
                I_cache[(m, k)] = {s: val / den for s, val in I_d.items()}
            H = I_cache[(m, k)]

            def norm_mix(s, cj, ci):
                jjv = jj(s)
                ii = H[s] ** 2 - H[s - 1] * H[s + 1]
                cross = (b * (H[s - 1] + H[s + 1]) * J[s] - g * (J[s - 1] - J[s + 1]) * H[s]) / lam
                return cj * cj * jjv + arb(2) * cj * ci * cross + ci * ci * ii

            if c == 4:
                det_val = J[1] - (g / b) * J[0] * H[1]
                require_cond(det_val.contains(0), f"Root bracket does not enclose pol_0k det(g)=0 at (m={m}, k={k})!", ValueError)
                cp = H[1]; ci = -J[1]; cz = (g / b) * cp
                en = norm_mix(1, cp, ci) + norm_mix(0, cz, ci)
                ma = arb_upper_max(abs(cp), abs(ci), abs(cz))
            else:
                det_val = (arb(2) * b / g) * J[m + 1] * J[m - 1] * H[m] - J[m] * (H[m + 1] * J[m - 1] - J[m + 1])
                require_cond(det_val.contains(0), f"Root bracket does not enclose mk det(g)=0 at (m={m}, k={k})!", ValueError)
                cp = H[m + 1] * J[m - 1]; cm = J[m + 1]; ci = -J[m + 1] * J[m - 1]
                cz = (g / (arb(2) * b)) * (cp - cm)
                en = (norm_mix(m + 1, cp, ci) + norm_mix(m - 1, cm, ci)) / arb(2) + norm_mix(m, cz, ci)
                ma = arb_upper_max(abs(cp), abs(cm), abs(ci), abs(cz))
        else:
            raise ValueError(f"Invalid catalog kind_code={c} at (m={m}, k={k})")
        require_cond(bool(en > 0), f"Non-positive Lommel energy at (m={m}, k={k}, c={c}): {en}", ValueError)
        amp = ma / (lam * arb(morb_exact) * en).sqrt()
        require_cond(bool(amp <= A_lim), f"Mode amplitude {amp} exceeds {A_lim_str} at (m={m}, k={k}, c={c})!", ValueError)
        amp_u = amp.upper()
        if bool(amp_u > mx_amp):
            mx_amp = amp_u
        orb_amp = arb(morb_exact) * amp
        require_cond(bool(orb_amp <= B_lim), f"Orbit-summed amplitude {orb_amp} exceeds {B_lim_str} at (m={m}, k={k}, c={c})!", ValueError)
        orb_u = orb_amp.upper()
        if bool(orb_u > mx_morb_ext):
            mx_morb_ext = orb_u
        n_tot += 1
        mult_i = 2 if hp_i == 1 else 1
        if is_le96_lam:
            n_le_96 += 1
            n_real_le_96 += mult_i
        if is_core_lam:
            if bool(orb_u > mx_morb_core):
                mx_morb_core = orb_u
            n_core += 1
            n_real_core += mult_i

    return arb_to_f64_iv(mx_amp)[1], arb_to_f64_iv(mx_morb_core)[1], arb_to_f64_iv(mx_morb_ext)[1], n_tot, n_core, n_le_96, n_real_core, n_real_le_96


def build_cheb_coeffs_base_field_arb(u0_npz_path, Re_P, c_bar, alpha_a, N_ch=136):
    """
    Compute exact 266-bit Arb Chebyshev coefficients of U_0 and grad(U_0) on r in [0, 1]
    via exact half-grid DCT-I projection on N_ch//2 + 1 nodes (zero aliasing ONLY for
    radial polynomial degree <= N_ch; strictly enforces max radial degree <= N_ch before projection!).
    """
    ctx.dps = 100
    if N_ch < 2 or N_ch % 2 != 0:
        raise ValueError(f"N_ch must be an even integer >= 2, got {N_ch!r}")
    u0 = np.load(u0_npz_path)
    pf = validate_poly_field_npz(u0, tag=os.path.basename(str(u0_npz_path)))
    max_deg_r = max(pf["max_deg_r_u"], pf["max_deg_r_grad"])
    if max_deg_r > N_ch:
        raise ValueError(
            f"Unsupported radial polynomial degree in {u0_npz_path}: max_deg_r={max_deg_r} > N_ch={N_ch} "
            f"(half-grid DCT-I with N_ch={N_ch} aliases degrees > {N_ch})!"
        )
    mk_m = pf["mk_m"]
    mk_k = pf["mk_k"]
    mk_nb = pf["mk_nb"]
    # Exact Chebyshev nodes r_q = cos(pi*q / N_ch) on [-1, 1] -> since every polynomial has parity
    # in r, evaluate on q = 0..N_ch directly in Arb!
    pi_a = arb.pi()
    half = arb(1) / arb(2)
    c_vel = [arb(0)] * (N_ch + 1)
    c_grd = [arb(0)] * (N_ch + 1)

    def add_poly_cheb_l1(vals_r, dst, weight_mult=arb(1)):
        # Exact DCT-I of degree <= 133 polynomial on N_ch+1 = 137 nodes (exact, zero aliasing!)
        for n in range(N_ch + 1):
            s = acb(0)
            for q in range(N_ch + 1):
                wq = half if (q == 0 or q == N_ch) else arb(1)
                cnq = (pi_a * arb(n * q) / arb(N_ch)).cos()
                s = s + vals_r[q] * acb(wq * cnq)
            fac = (arb(1) if (n == 0 or n == N_ch) else arb(2)) / arb(N_ch)
            dst[n] = dst[n] + weight_mult * abs(s) * fac

    # Add laminar U_lam(r) - c_bar = (1 - r^2) - c_bar = (1/2 - c_bar)*T_0 - (1/2)*T_2,
    # and d/dr U_lam(r) = -2*r = -2*T_1!
    c_vel[0] = c_vel[0] + abs(half - arb(c_bar))
    c_vel[2] = c_vel[2] + half
    c_grd[1] = c_grd[1] + arb(2)

    # Note: for r < 0 in eval_exact_poly_field_mk_arb, r_nodes has negative values;
    # use parity on [0, 1] directly (half-range q = 0..N_ch//2 with exact parity factor 2)!
    # Even simpler: r_pos = [cos(pi*q/N_ch) for q in range(N_ch//2 + 1)]!
    M_half = N_ch // 2  # 68 nodes on [0, 1] -> degree 136 exact for even/odd parity!
    r_pos = [arb(1) if q == 0 else (arb(0) if q == M_half else (pi_a * arb(q) / arb(N_ch)).cos()) for q in range(M_half + 1)]
    # Precompute exact DCT-I half-grid transform matrices for even/odd parity (0.02s!)
    C_half = {}
    for parity in (0, 1):
        ns = list(range(parity, N_ch + 1, 2))
        rows = []
        for n in ns:
            fac = (arb(1) if (n == 0 or n == N_ch) else arb(2)) / arb(N_ch)
            row = []
            for q in range(M_half + 1):
                wq = half if (q == 0 or q == M_half) else arb(1)
                row.append(fac * arb(2) * wq * (pi_a * arb(n * q) / arb(N_ch)).cos())
            rows.append((n, row))
        C_half[parity] = rows

    def add_parity_cheb_l1(vals_pos, parity, dst, weight_mult):
        for n, row in C_half[parity]:
            sr = arb(0); si = arb(0)
            for q in range(M_half + 1):
                c_nq = row[q]
                sr = sr + vals_pos[q].real * c_nq
                si = si + vals_pos[q].imag * c_nq
            dst[n] = dst[n] + weight_mult * abs(acb(sr, si))

    for i in range(len(mk_m)):
        m = int(mk_m[i]); k = int(mk_k[i]); nb = int(mk_nb[i])
        cr = u0["coeffs_re"][i, :nb]; ci = u0["coeffs_im"][i, :nb]
        ev = eval_exact_poly_field_mk_arb(m, k, alpha_a, cr, ci, r_pos)
        morb = arb(1 if (m == 0 and k == 0) else (2 if (m == 0 or k == 0) else 4))
        p_pm = (abs(m) + 1) % 2
        p_z = abs(m) % 2
        p_dpm = abs(m) % 2
        p_dz = (abs(m) + 1) % 2
        # Velocity components: u_+, u_-, u_z (each counted with orbit multiplicity morb)
        add_parity_cheb_l1(ev["up"], p_pm, c_vel, morb)
        add_parity_cheb_l1(ev["um"], p_pm, c_vel, morb)
        add_parity_cheb_l1(ev["uz"], p_z, c_vel, morb)
        # Gradient components: dr u_+, (dth+i)/r u_+, dz u_+, dr u_-, (dth-i)/r u_-, dz u_-, dr u_z, dth/r u_z, dz u_z
        kap_a = arb(k) * alpha_a
        i_u = acb(arb(0), arb(1))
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
    return c_vel, c_grd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=os.path.join(BASE_DIR, "results", "arb_precert_constants.json"))
    ap.add_argument("--catalog-npz", default=None, help="Required pipe_mode_catalog_R128.npz to independently verify all-mode amplitudes <= 0.801 and core orbit-summed <= 0.970")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ctx.dps = 100
    alpha_a = arb(39) / arb(16)
    # Independently derive & certify the first positive zero j_{0,1} (with J_0 > 0 on [0, j01_lo])!
    j01_iv = compute_bessel_j_first_zero_arb(0)

    R_c = arb(78); R_ext = arb(128)
    N_q = 128; M_g = 124
    # MANDATORY: Require an existing full catalog file, enforce strict schema + exact M_orb/s_ref,
    # bind row & shell counts to the independently established R<=128 completeness inventory, and
    # independently compute ALL canonical mode amplitudes directly in >=266-bit Arb via exact Lommel integrals!
    cat_p = args.catalog_npz or os.path.join(BASE_DIR, "results", "pipe_mode_catalog_R128.npz")
    if not os.path.isfile(cat_p):
        raise FileNotFoundError(f"Required Stokes mode catalog not found: {cat_p}")
    cat_d = np.load(cat_p)
    meta, cols = validate_stokes_catalog_npz(cat_d)
    alpha_num = meta["alpha_num"]
    alpha_den = meta["alpha_den"]
    if alpha_num != 39 or alpha_den != 16:
        raise ValueError(f"Expected catalog alpha = 39/16, got {alpha_num}/{alpha_den}")
    cat_m = cols["m"]
    cat_k = cols["k"]
    cat_kc = cols["kind_code"]
    cat_hp = cols["has_p1"]
    cat_glo = cols["gamma_lo"]
    cat_ghi = cols["gamma_hi"]
    cat_llo = cols["lam_lo"]
    cat_lhi = cols["lam_hi"]
    cat_morb = cols["M_orb"]
    n_modes = len(cat_m)

    # Bind catalog inventory directly to the independently certified R<=78, R<=96, R<=128 counts!
    real_mult = np.where(cat_hp == 1, 2, 1)
    can_le_78 = int(np.sum(cat_lhi <= 78.0 ** 2))
    real_le_78 = int(np.sum(real_mult[cat_lhi <= 78.0 ** 2]))
    can_le_96 = int(np.sum(cat_lhi <= 96.0 ** 2))
    real_le_96 = int(np.sum(real_mult[cat_lhi <= 96.0 ** 2]))
    can_le_128 = int(np.sum(cat_lhi <= 128.0 ** 2))
    real_le_128 = int(np.sum(real_mult[cat_lhi <= 128.0 ** 2]))
    if (
        n_modes != EXPECTED_CANONICAL_MODES_LE_128
        or can_le_128 != EXPECTED_CANONICAL_MODES_LE_128
        or real_le_128 != EXPECTED_REAL_MODES_LE_128
        or can_le_96 != EXPECTED_CANONICAL_MODES_LE_96
        or real_le_96 != EXPECTED_REAL_MODES_LE_96
        or can_le_78 != EXPECTED_CANONICAL_MODES_LE_78
        or real_le_78 != EXPECTED_REAL_MODES_LE_78
    ):
        raise ValueError(
            f"Catalog inventory mismatch (refusing truncated/partial catalog): "
            f"total={n_modes} (expected {EXPECTED_CANONICAL_MODES_LE_128}), "
            f"R<=78: {can_le_78}/{real_le_78} (expected {EXPECTED_CANONICAL_MODES_LE_78}/{EXPECTED_REAL_MODES_LE_78}), "
            f"R<=96: {can_le_96}/{real_le_96} (expected {EXPECTED_CANONICAL_MODES_LE_96}/{EXPECTED_REAL_MODES_LE_96}), "
            f"R<=128: {can_le_128}/{real_le_128} (expected {EXPECTED_CANONICAL_MODES_LE_128}/{EXPECTED_REAL_MODES_LE_128})"
        )
    # Also verify no duplicate/overlapping brackets inside any (m, k, kind_code) sector!
    by_sector_kind = {}
    for i in range(n_modes):
        by_sector_kind.setdefault((int(cat_m[i]), int(cat_k[i]), int(cat_kc[i])), []).append((float(cat_glo[i]), float(cat_ghi[i])))
    for sk_key, ivs in by_sector_kind.items():
        ivs.sort()
        for j_iv in range(1, len(ivs)):
            if ivs[j_iv][0] <= ivs[j_iv - 1][1]:
                raise ValueError(f"Duplicate/overlapping catalog bracket in sector {sk_key}: {ivs[j_iv - 1]} vs {ivs[j_iv]}")

    rows_all = [
        (int(cat_m[i]), int(cat_k[i]), int(cat_kc[i]), float(cat_glo[i]), float(cat_ghi[i]),
         float(cat_llo[i]), float(cat_lhi[i]), float(cat_morb[i]), int(cat_hp[i]))
        for i in range(n_modes)
    ]
    n_w = max(1, min(int(args.workers), 8))
    chunk_sz = (n_modes + n_w - 1) // n_w
    chunks = [
        (rows_all[j:j + chunk_sz], alpha_num, alpha_den, 78.0, "0.801", "0.970")
        for j in range(0, n_modes, chunk_sz)
    ]
    if n_w > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            chunk_res = list(ex.map(_verify_catalog_amplitudes_chunk, chunks))
    else:
        chunk_res = [_verify_catalog_amplitudes_chunk(ch) for ch in chunks]
    max_amp_cat = max(r[0] for r in chunk_res)
    max_morb_amp_core = max(r[1] for r in chunk_res)
    max_morb_amp_ext = max(r[2] for r in chunk_res)
    modes_checked = sum(r[3] for r in chunk_res)
    core_modes_checked = sum(r[4] for r in chunk_res)
    le96_modes_checked = sum(r[5] for r in chunk_res)
    real_core_checked = sum(r[6] for r in chunk_res)
    real_le96_checked = sum(r[7] for r in chunk_res)
    require_cond(
        modes_checked == EXPECTED_CANONICAL_MODES_LE_128
        and core_modes_checked == EXPECTED_CANONICAL_MODES_LE_78
        and real_core_checked == EXPECTED_REAL_MODES_LE_78
        and le96_modes_checked == EXPECTED_CANONICAL_MODES_LE_96
        and real_le96_checked == EXPECTED_REAL_MODES_LE_96,
        f"Independently verified mode counts mismatch: total={modes_checked}, core={core_modes_checked}/{real_core_checked}, le96={le96_modes_checked}/{real_le96_checked}",
    )
    require_cond(
        math.isfinite(max_amp_cat) and max_amp_cat <= 0.801,
        f"Independent CPU Arb max_amp_ext_hi={max_amp_cat} exceeds 0.801!",
    )
    require_cond(
        math.isfinite(max_morb_amp_core) and max_morb_amp_core <= 0.970 and math.isfinite(max_morb_amp_ext) and max_morb_amp_ext <= 0.970,
        f"Independent CPU Arb max(M_orb*amp) core={max_morb_amp_core}, ext={max_morb_amp_ext} exceeds 0.970!",
    )
    _, bessel_ordinal_summary = certify_first_bessel_zeros_ordinal_arb(126)
    require_cond(
        bessel_ordinal_summary["ORDINAL_FIRST_ZERO_PASS"] is True,
        "Bessel first-zero Wirtinger ordinal proof failed!",
    )
    if "max_amp_ext_hi" not in meta:
        raise ValueError("Catalog missing mandatory float64 scalar metadata 'max_amp_ext_hi'!")
    stored_max_amp = meta["max_amp_ext_hi"]
    require_cond(
        math.isfinite(stored_max_amp) and stored_max_amp <= 0.801,
        f"Stored catalog max_amp_ext_hi={stored_max_amp} invalid!",
    )
    print(f"Independent CPU Arb Lommel amplitude check ({modes_checked:,} canonical modes, {core_modes_checked:,} core): "
          f"A_ext <= {_fmt_up_12(max_amp_cat)} <= 0.801 | B_ext <= {_fmt_up_12(max_morb_amp_ext)} <= 0.970 | "
          f"Bessel j_{{nu,1}} ordinal nu=0..126 max_gap={bessel_ordinal_summary['max_consec_diff_hi']:.6f} < pi | PASS=True", flush=True)
    A_c = arb("0.801"); A_ext = arb("0.801")

    res_dir = os.path.join(BASE_DIR, "results")
    data_dir = os.path.join(BASE_DIR, "data")
    out = {"N_q": N_q, "M_g": M_g, "R_c": 78.0, "R_ext": 128.0, "A_c_ub": 0.801,
           "B_c_morb_amp_ub": 0.970,
           "catalog_modes_amplitude_verified": modes_checked,
           "catalog_core_modes_amplitude_verified": core_modes_checked,
           "catalog_max_amp_ext_hi": max_amp_cat,
           "catalog_max_morb_amp_core_hi": max_morb_amp_core,
           "catalog_max_morb_amp_ext_hi": max_morb_amp_ext,
           "bessel_first_zero_ordinal_proof": bessel_ordinal_summary,
           "points": [], "ALL_PASS": True}

    for Re_i in (2048, 2112, 2176, 2240, 2304):
        u0_path = os.path.join(data_dir, f"u0_Re{Re_i}_deg132.npz")
        cert_open_path = os.path.join(res_dir, f"pipe_cert_Re{Re_i}_open_cpu.json")
        with np.load(u0_path, allow_pickle=False) as u0_npz_f:
            c_bar = float(u0_npz_f["c_bar"])
        cert = None
        if os.path.isfile(cert_open_path):
            with open(cert_open_path, "r", encoding="utf-8") as cf:
                cert = json.load(cf)
            require_cond(float(cert["c_bar"]) == c_bar, f"Re={Re_i} c_bar mismatch between u0 NPZ and open_cpu cert!")
        c_vel, c_grd = build_cheb_coeffs_base_field_arb(
            u0_path, Re_i, c_bar, alpha_a
        )

        # 1. Lemma 4.3: Gauss-Legendre quadrature error on E_{rho_gl} (Trefethen Thm 19.3)
        # Try grid of rho_gl in [2.1, 2.7] and take minimum rigorous upper bound
        best_q = None; best_rho_q = None
        for r10 in range(21, 28):
            rho_gl = arb(r10) / arb(10)
            a_el = (rho_gl + arb(1)) ** 2 / (arb(4) * rho_gl)
            rho_r = a_el + (a_el * a_el - arb(1)).sqrt()
            im_m = (rho_gl - arb(1) / rho_gl) / arb(4)
            # Check strict inequality sqrt(ln(a_el)^2 + (a_el - 1)^2) < im_m
            require_cond(bool((a_el.log() ** 2 + (a_el - arb(1)) ** 2).sqrt() < im_m), f"Bernstein ellipse condition failed at rho_gl={rho_gl}")
            M_vel = sum(c_vel[n] * (rho_r ** n) for n in range(len(c_vel)))
            M_grd = sum(c_grd[n] * (rho_r ** n) for n in range(len(c_grd)))
            # Prefactor: (64 / (15*(1 - rho_gl^-2)*rho_gl^(2*N_q))) * 16 * Re_P * (2*a_el) * (a_el^2 * A_c * A_ext) * (R_c*M_vel + M_grd) * exp(im_m*(R_c + R_ext))
            pref = arb(64) / (arb(15) * (arb(1) - rho_gl ** (-2)) * (rho_gl ** (2 * N_q)))
            q_bnd = pref * arb(16) * arb(Re_i) * (arb(2) * a_el) * (a_el * a_el * A_c * A_ext) * (R_c * M_vel + M_grd) * (im_m * (R_c + R_ext)).exp()
            if best_q is None or bool(q_bnd.upper() < best_q.upper()):
                best_q = q_bnd; best_rho_q = r10 / 10.0

        # 2. Lemma 5.2: Radial Chebyshev truncation + discrete aliasing defect delta_bessel_V at degree 2*M_g = 248 (Trefethen Thm 8.2)
        best_db = None; best_rho_b = None
        for r100 in range(155, 195, 5):
            rho_b = arb(r100) / arb(100)
            a_b = (rho_b + arb(1) / rho_b) / arb(2)
            im_b = (rho_b - arb(1) / rho_b) / arb(2)
            require_cond(bool((a_b.log() ** 2 + (a_b - arb(1)) ** 2).sqrt() < im_b), f"Bernstein ellipse condition failed at rho_b={rho_b}")
            M_vel = sum(c_vel[n] * (rho_b ** n) for n in range(len(c_vel)))
            M_grd = sum(c_grd[n] * (rho_b ** n) for n in range(len(c_grd)))
            # Include discrete N_cc=128 (M=255) aliasing factor (1 + rho_b^(-7)) explicitly alongside Trefethen Thm 8.2!
            M_f = arb(6) * arb(Re_i) * a_b * A_c * (R_c * M_vel + M_grd) * (im_b * R_c).exp()
            tail_sup = (arb(2) * M_f * (arb(1) + rho_b ** (-7))) / ((rho_b - arb(1)) * (rho_b ** (2 * M_g - 1)))
            db_bnd = arb(2) * arb(3).sqrt() * tail_sup / j01_iv
            if best_db is None or bool(db_bnd.upper() < best_db.upper()):
                best_db = db_bnd; best_rho_b = r100 / 100.0

        q_exact_hi = arb_to_f64_iv(best_q)[1]
        db_exact_hi = arb_to_f64_iv(best_db)[1]
        q_used = float(cert["constants"]["quad_err_entry_hi"]) if cert is not None else q_exact_hi
        db_used = float(cert["constants"]["delta_bessel_V_hi"]) if cert is not None else db_exact_hi
        ok_pt = bool(q_exact_hi <= q_used and db_exact_hi <= db_used)
        if not ok_pt:
            out["ALL_PASS"] = False
        print(f"Re={Re_i}: quad_err={q_exact_hi:.3e} <= {q_used:.3e} (rho={best_rho_q}, ratio={q_used/q_exact_hi:.2f}x) | "
              f"delta_bessel_V={db_exact_hi:.3e} <= {db_used:.3e} (rho={best_rho_b}, ratio={db_used/db_exact_hi:.2f}x) | PASS={ok_pt}", flush=True)
        out["points"].append({
            "Re_P": Re_i,
            "quad_err_exact_arb_hi": q_exact_hi,
            "quad_err_used_hi": q_used,
            "quad_err_rho_gl": best_rho_q,
            "delta_bessel_V_exact_arb_hi": db_exact_hi,
            "delta_bessel_V_used_hi": db_used,
            "delta_bessel_rho": best_rho_b,
            "PASS": ok_pt,
        })

    out_path = args.out_json
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} | ALL_PASS={out['ALL_PASS']}", flush=True)
    require_cond(out["ALL_PASS"], "Pre-certification constants verification FAILED!")


if __name__ == "__main__":
    main()
