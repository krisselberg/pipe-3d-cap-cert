#!/usr/bin/env python3
"""
Exact Mathematical Primitives for the 3D Circular Hagen-Poiseuille Pipe
Navier-Stokes Traveling Wave Computer-Assisted Proof (Pipe-3D CAP).

100% Open-Source CPU mathematical core. Shared cleanly between:
  - Polynomial base-field generation and exact coefficient export
  - >=266-bit FLINT/Arb pre-certification preparation
  - Standalone >=266-bit Open-CPU FLINT/Arb verifier (shared library)

Key exact properties:
  1. Exact V_G polynomial representation of u_bar (and u_0) in x = 2*r^2 - 1:
     - Exact r=0 C^infinity Cartesian regularity (u_+ ~ r^{m+1}, u_- ~ r^{|m-1|}, u_z ~ r^m)
     - Exact r=1 no-slip boundary condition (u_+(1) = u_-(1) = u_z(1) = 0)
     - Exact div u = 0 identically (zero 1/r division anywhere!)
     - Exact G = <R_3, S> (~= D_3) symmetry (m % 3 == 0, s_ref = (-1)^k)
  2. Exact 266-bit Arb cylindrical Sobolev constant C4^2 (4096 subintervals).
  3. Exact 266-bit Arb IVT-bracketed cylindrical Bessel-Stokes eigenmodes (zero underflow!).
  4. Exact Continuous Cylindrical Stokes Complementary-Energy Upper Bound Theorem
     (thm:cyl_stokes_comp_energy): zero discretization error, zero 1/r division,
     exact real symmetric Q_up(m, k) evaluated on exact Gauss-Legendre x = 2r^2 - 1 quadrature.
"""
import math
import sys
import numpy as np

try:
    from flint import arb, acb, arb_mat, ctx
    HAS_FLINT = True
except ImportError:
    HAS_FLINT = False


def require_cond(cond, msg="Verification check failed", exc_cls=RuntimeError):
    """Explicit runtime assertion immune to Python -O / -OO optimization."""
    if not cond:
        raise exc_cls(msg)


def exact_m_orb(m, k):
    """Canonical G = <R_3, S> Fourier orbit multiplicity M_orb(m, k) in {1, 2, 4}."""
    mi = int(m)
    ki = int(k)
    return (1 if mi == 0 else 2) * (1 if ki == 0 else 2)


def exact_s_ref(k):
    """Canonical G = <R_3, S> shift-reflect sign s_ref(k) = (-1)^k in {-1.0, +1.0}."""
    return 1.0 if (int(k) % 2 == 0) else -1.0


def arb_upper_max(*vals):
    """Arb-native maximum of upper bounds (exact zero-radius Arb comparison, never via float64)."""
    require_cond(len(vals) >= 1, "arb_upper_max requires at least one value", ValueError)
    best = vals[0].upper()
    for v in vals[1:]:
        vu = v.upper()
        if bool(vu > best):
            best = vu
    return best


def require_strict_int_scalar(arr, name):
    """Require a rank-0 scalar with strict integer dtype (rejects floats, bools, timedelta64, strings, rank>=1)."""
    a = np.asarray(arr)
    if a.ndim != 0 or a.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"Metadata '{name}' must be a rank-0 strict integer scalar, "
            f"got ndim={a.ndim}, shape={a.shape}, dtype={a.dtype}, value={arr!r}"
        )
    val = a.item()
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"Metadata '{name}' item must be exact Python int, got {type(val).__name__}({val!r})")
    return val


def require_strict_float64_scalar(arr, name):
    """Require a rank-0 scalar with exact np.float64 dtype and finite value (before any cast)."""
    a = np.asarray(arr)
    if a.ndim != 0 or a.dtype != np.float64:
        raise ValueError(
            f"Metadata '{name}' must be a rank-0 float64 scalar, "
            f"got ndim={a.ndim}, shape={a.shape}, dtype={a.dtype}, value={arr!r}"
        )
    val = float(a.item())
    if not math.isfinite(val):
        raise ValueError(f"Metadata '{name}' must be finite float64, got {val!r}")
    return val


def require_strict_int_1d(arr, name):
    """Require a 1-D array with strict integer dtype (rejects floats, bools, timedelta64, strings, objects, ndim!=1)."""
    a = np.asarray(arr)
    if a.ndim != 1 or a.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"Array '{name}' must be a 1-D strict integer array, "
            f"got ndim={a.ndim}, shape={a.shape}, dtype={a.dtype}"
        )
    return a


def require_strict_float64_1d(arr, name):
    """Require a 1-D array with exact np.float64 dtype and finite entries BEFORE any cast."""
    a = np.asarray(arr)
    if a.ndim != 1 or a.dtype != np.float64:
        raise ValueError(
            f"Array '{name}' must be a 1-D float64 array, "
            f"got ndim={a.ndim}, shape={a.shape}, dtype={a.dtype}"
        )
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Array '{name}' contains non-finite values!")
    return a


def validate_stokes_catalog_npz(cat):
    """
    Canonical strict schema & exact-multiplicity validator for pipe_mode_catalog_R128.npz.
    Enforces before any float/int conversion:
      - Exact rank-0 scalar dtypes for metadata (alpha_num, alpha_den, R_c_max, R_ext, j01_lo, j01_hi, etc.)
      - Exact 1-D np.float64 dtype for all floating interval/multiplicity columns (rejects string/object/float32!)
      - Exact equal row lengths across ALL row columns
      - Exact equality M_orb[i] == exact_m_orb(m[i], k[i]) and s_ref[i] == exact_s_ref(k[i]) (no round()!)
      - Finite, ordered, positive intervals and canonical G = <R_3, S> domain.
    """
    required_int_scalars = ("alpha_num", "alpha_den")
    optional_int_scalars = ("N_q", "N_half_cc", "N_cc", "M_g", "N_tr")
    optional_f64_scalars = ("R_ext", "R_c_max", "C4_sq_lo", "C4_sq_hi", "j01_lo", "j01_hi", "max_amp_core_hi", "max_amp_ext_hi")

    meta = {}
    for k_name in required_int_scalars:
        if k_name not in cat.files:
            raise ValueError(f"Catalog missing mandatory scalar metadata '{k_name}'!")
        meta[k_name] = require_strict_int_scalar(cat[k_name], k_name)
    for k_name in optional_int_scalars:
        if k_name in cat.files:
            meta[k_name] = require_strict_int_scalar(cat[k_name], k_name)
    for k_name in optional_f64_scalars:
        if k_name in cat.files:
            meta[k_name] = require_strict_float64_scalar(cat[k_name], k_name)

    req_int_cols = ("m", "k", "kind_code", "has_p1")
    req_f64_cols = ("gamma_lo", "gamma_hi", "lam_lo", "lam_hi", "M_orb", "s_ref")
    for k_name in req_int_cols + req_f64_cols:
        if k_name not in cat.files:
            raise ValueError(f"Catalog missing mandatory row array '{k_name}'!")

    cols = {}
    for k_name in req_int_cols:
        cols[k_name] = require_strict_int_1d(cat[k_name], k_name)
    if "is_core" in cat.files:
        cols["is_core"] = require_strict_int_1d(cat["is_core"], "is_core")
    core_p0_idx_arr = None
    if "core_p0_idx" in cat.files:
        core_p0_idx_arr = require_strict_int_1d(cat["core_p0_idx"], "core_p0_idx")

    for k_name in req_f64_cols:
        cols[k_name] = require_strict_float64_1d(cat[k_name], k_name)
    if "amp_hi" in cat.files:
        cols["amp_hi"] = require_strict_float64_1d(cat["amp_hi"], "amp_hi")

    n_rows = len(cols["m"])
    if n_rows == 0:
        raise ValueError("Catalog contains zero modes!")
    for k_name, arr in cols.items():
        if len(arr) != n_rows:
            raise ValueError(f"Catalog row-length mismatch: '{k_name}' has len={len(arr)} != len(m)={n_rows}")

    cat_m = cols["m"]
    cat_k = cols["k"]
    cat_kc = cols["kind_code"]
    cat_hp = cols["has_p1"]
    cat_glo, cat_ghi = cols["gamma_lo"], cols["gamma_hi"]
    cat_llo, cat_lhi = cols["lam_lo"], cols["lam_hi"]
    cat_morb, cat_sref = cols["M_orb"], cols["s_ref"]

    if not np.all((cat_kc >= 0) & (cat_kc <= 5)):
        raise ValueError("Catalog kind_code must be strictly in {0, 1, 2, 3, 4, 5}!")
    if not (np.all(cat_glo > 0.0) and np.all(cat_glo <= cat_ghi) and np.all(cat_llo > 0.0) and np.all(cat_llo <= cat_lhi)):
        raise ValueError("Catalog contains non-positive or unordered [lo, hi] intervals!")
    if not np.all((cat_hp == 0) | (cat_hp == 1)):
        raise ValueError("Catalog has_p1 must be strictly in {0, 1}!")
    if "is_core" in cols:
        if not np.all((cols["is_core"] == 0) | (cols["is_core"] == 1)):
            raise ValueError("Catalog is_core must be strictly in {0, 1}!")
    if core_p0_idx_arr is not None:
        if len(core_p0_idx_arr) == 0 or not np.all((core_p0_idx_arr >= 0) & (core_p0_idx_arr < n_rows)):
            raise ValueError(f"Catalog core_p0_idx contains empty or out-of-range indices (n_rows={n_rows})!")
        if len(set(int(x) for x in core_p0_idx_arr)) != len(core_p0_idx_arr):
            raise ValueError("Catalog core_p0_idx contains duplicate indices!")
        if "is_core" in cols and not np.array_equal(core_p0_idx_arr, np.flatnonzero(cols["is_core"] == 1)):
            raise ValueError("Catalog core_p0_idx does not match flatnonzero(is_core == 1)!")
    if not (np.all(cat_m >= 0) and np.all(cat_m % 3 == 0) and np.all(cat_k >= 0)):
        raise ValueError("Catalog (m, k) violates canonical G=<R_3,S> domain (m in 3*Z_>=0, k in Z_>=0)!")

    expected_morb = np.where(cat_m == 0, 1.0, 2.0) * np.where(cat_k == 0, 1.0, 2.0)
    if not np.array_equal(cat_morb, expected_morb):
        bad_idx = int(np.flatnonzero(cat_morb != expected_morb)[0])
        raise ValueError(
            f"Catalog M_orb exact mismatch at row {bad_idx} (m={int(cat_m[bad_idx])}, k={int(cat_k[bad_idx])}): "
            f"stored {cat_morb[bad_idx]!r} != exact {expected_morb[bad_idx]!r}"
        )
    expected_sref = np.where((cat_k % 2) == 0, 1.0, -1.0)
    if not np.array_equal(cat_sref, expected_sref):
        bad_idx = int(np.flatnonzero(cat_sref != expected_sref)[0])
        raise ValueError(
            f"Catalog s_ref exact mismatch at row {bad_idx} (m={int(cat_m[bad_idx])}, k={int(cat_k[bad_idx])}): "
            f"stored {cat_sref[bad_idx]!r} != exact {expected_sref[bad_idx]!r}"
        )
    expected_hp = np.where(cat_k > 0, 1, 0)
    if not np.array_equal(cat_hp, expected_hp):
        bad_idx = int(np.flatnonzero(cat_hp != expected_hp)[0])
        raise ValueError(
            f"Catalog has_p1 mismatch at row {bad_idx} (k={int(cat_k[bad_idx])}): "
            f"stored {int(cat_hp[bad_idx])} != expected {int(expected_hp[bad_idx])}"
        )

    return meta, cols


def orbit_poly_max_degrees(m, k, nb):
    """
    Exact conservative upper bounds (deg_u, deg_grad, deg_lap) on the radial polynomial degree in r
    for canonical G=<R_3,S> harmonic (m >= 0, k >= 0) with basis count nb.
    """
    m = int(m); k = int(k); nb = int(nb)
    if nb <= 0:
        raise ValueError(f"Invalid nb={nb} for (m={m}, k={k})")
    if m == 0 and k == 0:
        N_r = nb
        deg_u = 2 * N_r
        deg_grad = max(0, 2 * N_r - 1)
        deg_lap = max(0, 2 * N_r - 2)
    elif k == 0 and m > 0:
        if nb % 2 != 0:
            raise ValueError(f"Expected even nb for (m={m}, k=0), got {nb}")
        N_r = nb // 2
        deg_u = m + 1 + 2 * N_r
        deg_grad = max(0, deg_u - 1)
        deg_lap = max(0, deg_u - 2)
    elif m == 0 and k > 0:
        N_r = nb
        deg_u = (2 * N_r + 1) if (k % 2 == 1) else (2 * N_r + 3)
        deg_grad = deg_u
        deg_lap = deg_u
    else:
        if (nb + 1) % 2 != 0:
            raise ValueError(f"Expected odd nb for (m={m}, k={k}), got {nb}")
        N_r = (nb + 1) // 2
        deg_u = m + 1 + 2 * N_r
        deg_grad = deg_u
        deg_lap = deg_u
    return deg_u, deg_grad, deg_lap


def validate_poly_field_npz(npz_obj, tag="poly_field"):
    """
    Canonical validator for weighted-Jacobi polynomial velocity field NPZ files
    (n3_Re*_exact_poly.npz and u0_Re*_deg132.npz).
    Enforces BEFORE any dictionary, FFT grid, norm, or theorem calculation:
      - Strict integer 1-D dtypes (rejecting bool/float/timedelta64/object) for mk_m, mk_k, mk_nb (and mk_nr if present)
      - Strict finite float64 2-D arrays coeffs_re, coeffs_im with matching shapes and equal row count
      - Canonical G=<R_3,S> domain (m >= 0, m % 3 == 0, k >= 0, 1 <= nb <= n_cols) and exact nb parity
      - STRICTLY UNIQUE canonical (m, k) harmonic keys (rejects both same-shape and retain-all duplicates!)
      - Exact polynomial radial degree bounds (max_deg_r_u, max_deg_r_grad, max_deg_r_lap, max_dirichlet_deg_s).
    Returns dict with validated arrays, unique key list, and exact degree summary.
    """
    for req_k in ("mk_m", "mk_k", "mk_nb", "coeffs_re", "coeffs_im"):
        if req_k not in npz_obj.files:
            raise ValueError(f"Polynomial field '{tag}' missing mandatory array '{req_k}'!")
    mk_m = require_strict_int_1d(npz_obj["mk_m"], f"{tag}.mk_m")
    mk_k = require_strict_int_1d(npz_obj["mk_k"], f"{tag}.mk_k")
    mk_nb = require_strict_int_1d(npz_obj["mk_nb"], f"{tag}.mk_nb")
    n_rows = len(mk_m)
    if n_rows == 0 or len(mk_k) != n_rows or len(mk_nb) != n_rows:
        raise ValueError(f"Polynomial field '{tag}' empty or mismatched index lengths: m={len(mk_m)}, k={len(mk_k)}, nb={len(mk_nb)}")
    if "mk_nr" in npz_obj.files:
        mk_nr = require_strict_int_1d(npz_obj["mk_nr"], f"{tag}.mk_nr")
        if len(mk_nr) != n_rows:
            raise ValueError(f"Polynomial field '{tag}' mk_nr length {len(mk_nr)} != {n_rows}")
    cr = np.asarray(npz_obj["coeffs_re"])
    ci = np.asarray(npz_obj["coeffs_im"])
    if cr.ndim != 2 or ci.ndim != 2 or cr.dtype != np.float64 or ci.dtype != np.float64:
        raise ValueError(f"Polynomial field '{tag}' coeffs_re/coeffs_im must be 2-D float64, got {cr.shape}/{cr.dtype} and {ci.shape}/{ci.dtype}")
    if cr.shape != ci.shape or cr.shape[0] != n_rows:
        raise ValueError(f"Polynomial field '{tag}' coeffs shape mismatch: cr={cr.shape}, ci={ci.shape}, n_rows={n_rows}")
    if not (np.all(np.isfinite(cr)) and np.all(np.isfinite(ci))):
        raise ValueError(f"Polynomial field '{tag}' contains non-finite coefficients!")
    if not (np.all(mk_m >= 0) and np.all(mk_m % 3 == 0) and np.all(mk_k >= 0)):
        raise ValueError(f"Polynomial field '{tag}' violates canonical G=<R_3,S> domain (m in 3*Z_>=0, k in Z_>=0)!")
    if not (np.all(mk_nb >= 1) and np.all(mk_nb <= cr.shape[1])):
        raise ValueError(f"Polynomial field '{tag}' mk_nb out of range [1, {cr.shape[1]}]!")

    keys = [(int(mk_m[i]), int(mk_k[i])) for i in range(n_rows)]
    if len(set(keys)) != n_rows:
        seen = set()
        dups = []
        for k_mk in keys:
            if k_mk in seen:
                dups.append(k_mk)
            seen.add(k_mk)
        raise ValueError(
            f"Duplicate canonical (m, k) harmonic(s) in '{tag}': "
            f"{n_rows} rows vs {len(seen)} distinct keys (first duplicate: {dups[0]})!"
        )

    max_deg_u = 0
    max_deg_grad = 0
    max_deg_lap = 0
    max_dirichlet_deg_s = 0
    per_orbit_deg = {}
    for i in range(n_rows):
        mi, ki, nbi = int(mk_m[i]), int(mk_k[i]), int(mk_nb[i])
        du, dg, dl = orbit_poly_max_degrees(mi, ki, nbi)
        per_orbit_deg[(mi, ki)] = (du, dg, dl)
        if du > max_deg_u:
            max_deg_u = du
        if dg > max_deg_grad:
            max_deg_grad = dg
        if dl > max_deg_lap:
            max_deg_lap = dl
        ds = (du + dl) // 2
        if ds > max_dirichlet_deg_s:
            max_dirichlet_deg_s = ds
    return {
        "mk_m": mk_m,
        "mk_k": mk_k,
        "mk_nb": mk_nb,
        "coeffs_re": cr,
        "coeffs_im": ci,
        "keys": keys,
        "per_orbit_deg": per_orbit_deg,
        "max_deg_r_u": max_deg_u,
        "max_deg_r_grad": max_deg_grad,
        "max_deg_r_lap": max_deg_lap,
        "max_dirichlet_deg_s": max_dirichlet_deg_s,
    }


def enforce_poly_degree_caps(pf_sol, pf_u0, n_q_res=176, max_deg_sol=171, max_deg_u0=133):
    """
    Mandatory radial-degree and Gauss-Legendre exactness guard for BOTH standalone closure
    and full Open-CPU verification BEFORE any GL-n_q_res quadrature executes.
    Prevents high-degree polynomial perturbations vanishing at GL nodes (e.g. (1-s)*P_176(2s-1))
    from slipping past exact Dirichlet/residual quadrature.
    """
    max_s_exact = 2 * int(n_q_res) - 1
    for lbl, pf, cap in (("sol", pf_sol, int(max_deg_sol)), ("u0", pf_u0, int(max_deg_u0))):
        du = int(pf["max_deg_r_u"])
        dg = int(pf["max_deg_r_grad"])
        dl = int(pf["max_deg_r_lap"])
        ds = int(pf["max_dirichlet_deg_s"])
        require_cond(du <= cap, f"Degree cap violated on {lbl}: max_deg_r_u={du} > {cap}")
        require_cond(dg <= cap, f"Degree cap violated on {lbl}: max_deg_r_grad={dg} > {cap}")
        require_cond(dl <= cap, f"Degree cap violated on {lbl}: max_deg_r_lap={dl} > {cap}")
        require_cond(ds <= max_s_exact, f"GL-{n_q_res} Dirichlet degree exceeded on {lbl}: deg_s={ds} > {max_s_exact}")
    # Mixed Dirichlet integrand (-Delta(u_bar - u_0)) . (u_bar - u_0) in s = r^2
    mix_deg_s = (max(int(pf_sol["max_deg_r_u"]), int(pf_u0["max_deg_r_u"])) + max(int(pf_sol["max_deg_r_lap"]), int(pf_u0["max_deg_r_lap"]))) // 2
    require_cond(mix_deg_s <= max_s_exact, f"GL-{n_q_res} mixed Dirichlet degree exceeded: {mix_deg_s} > {max_s_exact}")
    # Squared Laplacian |Delta d_z u_0|^2 in s = r^2
    lap_sq_deg_s = int(pf_u0["max_deg_r_lap"])
    require_cond(lap_sq_deg_s <= max_s_exact, f"GL-{n_q_res} |Delta d_z u_0|^2 degree exceeded: {lap_sq_deg_s} > {max_s_exact}")
    # Squared nonlinear residual |u_bar . grad u_bar|^2 in s = r^2
    res_sq_deg_s = 2 * int(pf_sol["max_deg_r_u"])
    require_cond(res_sq_deg_s <= max_s_exact, f"GL-{n_q_res} squared residual degree exceeded: {res_sq_deg_s} > {max_s_exact}")
    return True


# ============================================================================
# 1. Exact Outward-Rounded Arb -> Binary64 Conversion Helpers
# ============================================================================
def arb_to_f64_iv(x):
    """Strict outward-rounded FP64 interval [lo, hi] enclosing 266-bit Arb ball x in O(1) steps."""
    require_cond(x.is_finite(), f"Non-finite Arb ball in arb_to_f64_iv: {x}")
    if bool(x == 0):
        return 0.0, 0.0
    # Start directly from the individual Arb endpoints x.lower() and x.upper() so near-cancellation
    # (mid - rad ~= 0) never triggers O(2^53) nextafter stepping.
    lo = float(x.lower())
    hi = float(x.upper())
    require_cond(math.isfinite(lo) and math.isfinite(hi), f"FP64 overflow in arb_to_f64_iv: {x}")
    steps_lo = 0
    while not bool(arb(lo) <= x):
        lo = math.nextafter(lo, -math.inf)
        steps_lo += 1
        require_cond(steps_lo <= 8 and math.isfinite(lo), f"Unexpected lo stepping in arb_to_f64_iv: {x}")
    steps_hi = 0
    while not bool(arb(hi) >= x):
        hi = math.nextafter(hi, math.inf)
        steps_hi += 1
        require_cond(steps_hi <= 8 and math.isfinite(hi), f"Unexpected hi stepping in arb_to_f64_iv: {x}")
    if lo == 0.0:
        lo = 0.0
    if hi == 0.0:
        hi = 0.0
    require_cond(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, f"Invalid FP64 interval [{lo}, {hi}]")
    require_cond(bool(arb(lo) <= x) and bool(arb(hi) >= x), f"Outward enclosure check failed in arb_to_f64_iv: [{lo}, {hi}] vs {x}")
    return lo, hi


def _lommel_J2_arb(nu, g_a):
    """Exact continuous 266-bit Arb integral int_0^1 2*r * J_nu(g*r)^2 dr."""
    if nu == 0:
        return g_a.bessel_j(arb(0)) ** 2 + g_a.bessel_j(arb(1)) ** 2
    return g_a.bessel_j(arb(nu)) ** 2 - g_a.bessel_j(arb(nu - 1)) * g_a.bessel_j(arb(nu + 1))


def _lommel_I2_scaled_arb(nu, kap_a, denom_I):
    """Exact continuous 266-bit Arb integral int_0^1 2*r * (I_nu(kap*r) / denom_I)^2 dr."""
    Inu = kap_a.bessel_i(arb(nu)) / denom_I
    if nu == 0:
        I1 = kap_a.bessel_i(arb(1)) / denom_I
        return Inu * Inu - I1 * I1
    Im1 = kap_a.bessel_i(arb(nu - 1)) / denom_I
    Ip1 = kap_a.bessel_i(arb(nu + 1)) / denom_I
    return Inu * Inu - Im1 * Ip1


def _lommel_JI_scaled_arb(nu, g_a, kap_a, denom_I):
    """Exact continuous 266-bit Arb integral int_0^1 2*r * J_nu(g*r) * (I_nu(kap*r) / denom_I) dr."""
    Jnu = g_a.bessel_j(arb(nu))
    Jp1 = g_a.bessel_j(arb(nu + 1))
    Inu = kap_a.bessel_i(arb(nu)) / denom_I
    Ip1 = kap_a.bessel_i(arb(nu + 1)) / denom_I
    return (arb(2) / (g_a * g_a + kap_a * kap_a)) * (kap_a * Jnu * Ip1 + g_a * Jp1 * Inu)


def compute_bessel_mode_l2_sq_lommel_arb(
    kind, m, g_a, kap_a=None, cp=None, cm=None, p_sc=None, cz_im=None, denom_I=None, jmm1=None
):
    """
    Exact continuous 266-bit Arb analytical Lommel/Bessel L2_mu norm squared
      int_0^1 2*r * (0.5*(|u_+(r)|^2 + |u_-(r)|^2) + |u_z(r)|^2) dr
    with LITERAL ZERO quadrature error across all 6 cylindrical Stokes eigenmode families.
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    half = arb(1) / arb(2)
    if kind in ("ax_00", "ax_m0"):
        l2_sq = _lommel_J2_arb(m, g_a)
    elif kind == "roll_m0":
        if jmm1 is None:
            jmm1 = g_a.bessel_j(arb(m - 1))
        up2 = _lommel_J2_arb(m + 1, g_a)
        um2 = (
            _lommel_J2_arb(m - 1, g_a)
            - arb(2) * jmm1 * (arb(2) / g_a) * g_a.bessel_j(arb(m))
            + (jmm1 * jmm1) / arb(m)
        )
        l2_sq = half * (up2 + um2)
    elif kind == "sw_0k":
        l2_sq = _lommel_J2_arb(1, g_a)
    elif kind == "pol_0k":
        ep = (
            cp * cp * _lommel_J2_arb(1, g_a)
            + arb(2) * cp * p_sc * _lommel_JI_scaled_arb(1, g_a, kap_a, denom_I)
            + p_sc * p_sc * _lommel_I2_scaled_arb(1, kap_a, denom_I)
        )
        ez = (
            cz_im * cz_im * _lommel_J2_arb(0, g_a)
            + arb(2) * cz_im * p_sc * _lommel_JI_scaled_arb(0, g_a, kap_a, denom_I)
            + p_sc * p_sc * _lommel_I2_scaled_arb(0, kap_a, denom_I)
        )
        l2_sq = ep + ez
    elif kind == "mk":
        ep = (
            cp * cp * _lommel_J2_arb(m + 1, g_a)
            + arb(2) * cp * p_sc * _lommel_JI_scaled_arb(m + 1, g_a, kap_a, denom_I)
            + p_sc * p_sc * _lommel_I2_scaled_arb(m + 1, kap_a, denom_I)
        )
        em = (
            cm * cm * _lommel_J2_arb(m - 1, g_a)
            + arb(2) * cm * p_sc * _lommel_JI_scaled_arb(m - 1, g_a, kap_a, denom_I)
            + p_sc * p_sc * _lommel_I2_scaled_arb(m - 1, kap_a, denom_I)
        )
        ez = (
            cz_im * cz_im * _lommel_J2_arb(m, g_a)
            + arb(2) * cz_im * p_sc * _lommel_JI_scaled_arb(m, g_a, kap_a, denom_I)
            + p_sc * p_sc * _lommel_I2_scaled_arb(m, kap_a, denom_I)
        )
        l2_sq = half * (ep + em) + ez
    else:
        raise ValueError(f"Unknown Bessel-Stokes eigenmode kind: {kind}")
    require_cond(bool(l2_sq > 0), f"Non-positive Lommel L2^2 for kind={kind}, m={m}, g={g_a}: {l2_sq}")
    return l2_sq


def build_weighted_cheb_gram_arb(M_g):
    """
    Exact 266-bit Arb rational weighted Chebyshev Gram matrices for Region A:
      G_ev[i, j] = int_0^1 2*r * T_{2i}(r) * T_{2j}(r) dr
      G_od[i, j] = int_0^1 2*r * T_{2i+1}(r) * T_{2j+1}(r) dr
    Using T_a T_b = 0.5*(T_{|a-b|} + T_{a+b}) and exact moment
      mu_{2k} = int_0^1 2*r * T_{2k}(r) dr = 1/(1 - k^2) if k even, 0 if k odd.
    Literal zero quadrature error for all radial polynomials of degree <= 2*M_g - 1!
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    ctx.dps = max(ctx.dps, 80)
    half = arb(1) / arb(2)

    def mu_even(p):
        require_cond(p >= 0 and (p % 2 == 0), f"mu_even requires nonnegative even p, got {p}", ValueError)
        k = p // 2
        if k % 2 == 1:
            return arb(0)
        return arb(1) / arb(1 - k * k)

    G_ev = arb_mat(M_g, M_g)
    G_od = arb_mat(M_g, M_g)
    for i in range(M_g):
        ae = 2 * i
        ao = 2 * i + 1
        for j in range(M_g):
            be = 2 * j
            bo = 2 * j + 1
            G_ev[i, j] = half * (mu_even(abs(ae - be)) + mu_even(ae + be))
            G_od[i, j] = half * (mu_even(abs(ao - bo)) + mu_even(ao + bo))
    return G_ev, G_od


def acb_to_f64_iv(z):
    rlo, rhi = arb_to_f64_iv(z.real)
    ilo, ihi = arb_to_f64_iv(z.imag)
    return rlo, rhi, ilo, ihi


# ============================================================================
# 2. Exact 266-bit Arb Cylindrical Constants: C4^2, j_{nu,1}, Gauss-Legendre
# ============================================================================
_BESSEL_FIRST_ZERO_TABLE = None
_BESSEL_FIRST_ZERO_SUMMARY = None


def _bracket_single_bessel_zero_arb(nu):
    """Compute a narrow >=120-digit Arb sign-changing bracket [a, b] with J_nu(a) > 0 > J_nu(b)."""
    nu_a = arb(nu)
    if nu == 0:
        g = 2.4048255576957727
    elif nu == 1:
        g = 3.8317059702075125
    else:
        g = float(nu) + 1.8557571 * (float(nu) ** (1.0 / 3.0)) + 1.033150 * (float(nu) ** (-1.0 / 3.0))
    x = arb(g)
    for _ in range(12):
        xm = arb(x.mid())
        jv = xm.bessel_j(nu_a)
        if nu == 0:
            djv = -xm.bessel_j(arb(1))
        else:
            djv = (xm.bessel_j(arb(nu - 1)) - xm.bessel_j(arb(nu + 1))) * (arb(1) / arb(2))
        x = xm - jv / djv
    xm = arb(x.mid())
    eps = arb(10) ** (-70)
    a, b = xm - eps, xm + eps
    fa, fb = a.bessel_j(nu_a), b.bessel_j(nu_a)
    require_cond(bool(fa > 0) and bool(fb < 0), f"Sign-change IVT failed for j_{{{nu},1}}")
    return a, b


def certify_first_bessel_zeros_ordinal_arb(nu_max=126):
    """
    Rigorous >=266-bit Arb ordinal proof that [a_nu, b_nu] encloses the FIRST positive zero
    j_{nu, 1} of J_nu(x) for every integer order nu = 0, 1, ..., nu_max:
      Base (nu = 0): Direct Arb cell covering proves J_0 > 0 on [0, 1] (8 cells) and
        J_0' = -J_1 < 0 on [1, a_0] (16 cells), with J_0(a_0) > 0 > J_0(b_0).
      Induction (nu >= 1): Verify strict monotonicity b_{nu-1} < a_nu AND gap b_nu - a_{nu-1} < pi.
        By strict first-root monotonicity (j_{nu-1, 1} < j_{nu, 1}) and the Dirichlet Wirtinger
        inequality on y = sqrt(x) J_nu(x) solving y'' + (1 - (nu^2 - 1/4)/x^2) y = 0 (which gives
        j_{nu, k+1} - j_{nu, k} > pi for nu >= 1), no earlier positive zero can lie below a_nu.
        Also verifies j_{nu, 1} > nu directly for every nu >= 1.
    """
    global _BESSEL_FIRST_ZERO_TABLE, _BESSEL_FIRST_ZERO_SUMMARY
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    if not (isinstance(nu_max, int) and not isinstance(nu_max, bool) and 0 <= nu_max <= 126):
        raise ValueError(f"nu_max must be an integer in [0, 126], got {nu_max!r}")
    if _BESSEL_FIRST_ZERO_TABLE is not None and _BESSEL_FIRST_ZERO_SUMMARY["nu_max"] >= nu_max:
        return _BESSEL_FIRST_ZERO_TABLE, _BESSEL_FIRST_ZERO_SUMMARY

    old_dps = ctx.dps
    ctx.dps = max(old_dps, 120)
    try:
        pi_a = arb.pi()
        table = {}
        a0, b0 = _bracket_single_bessel_zero_arb(0)
        for idx_c in range(8):
            x0 = arb(idx_c) / arb(8)
            x1 = arb(idx_c + 1) / arb(8)
            require_cond(bool(x0.union(x1).bessel_j(arb(0)) > 0), f"J_0 positivity failed on [0,1] cell {idx_c}")
        for idx_c in range(16):
            x0 = arb(1) + (a0 - arb(1)) * arb(idx_c) / arb(16)
            x1 = arb(1) + (a0 - arb(1)) * arb(idx_c + 1) / arb(16)
            require_cond(bool(x0.union(x1).bessel_j(arb(1)) > 0), f"J_1 positivity (-J_0' > 0) failed on [1,a_0] cell {idx_c}")
        table[0] = a0.union(b0)
        prev_a, prev_b = a0, b0
        max_diff_a = arb(0)
        min_m_excess_a = None
        for nu in range(1, nu_max + 1):
            a_nu, b_nu = _bracket_single_bessel_zero_arb(nu)
            require_cond(bool(prev_b < a_nu), f"Monotonicity failed at nu={nu}: b_{nu-1} >= a_{nu}")
            diff_a = b_nu - prev_a
            require_cond(bool(diff_a < pi_a), f"Wirtinger gap failed at nu={nu}: b_{nu}-a_{nu-1}={diff_a} >= pi")
            require_cond(bool(a_nu > arb(nu)), f"Lower bound j_{{{nu},1}} > {nu} failed")
            # For every canonical m = 3, 6, ..., 126, nu = m - 1 satisfies j_{m-1, 1} > m directly!
            if (nu + 1) % 3 == 0:
                m_val = nu + 1
                excess_a = a_nu - arb(m_val)
                require_cond(bool(excess_a > 0), f"Lower bound j_{{{nu},1}} > {m_val} failed")
                if min_m_excess_a is None or bool(excess_a.lower() < min_m_excess_a.lower()):
                    min_m_excess_a = excess_a
            if bool(diff_a.upper() > max_diff_a.upper()):
                max_diff_a = diff_a
            table[nu] = a_nu.union(b_nu)
            prev_a, prev_b = a_nu, b_nu

        summary = {
            "nu_max": int(nu_max),
            "orders_verified": int(nu_max + 1),
            "max_consec_diff_hi": arb_to_f64_iv(max_diff_a)[1],
            "wirtinger_pi_lo": arb_to_f64_iv(pi_a)[0],
            "min_j_m_minus_1_minus_m_lo": arb_to_f64_iv(min_m_excess_a)[0] if min_m_excess_a is not None else 0.0,
            "all_strictly_increasing": True,
            "all_gap_lt_pi": True,
            "all_gt_order": True,
            "all_m_mult3_gt_m": (min_m_excess_a is not None),
            "ORDINAL_FIRST_ZERO_PASS": True,
        }
        _BESSEL_FIRST_ZERO_TABLE = table
        _BESSEL_FIRST_ZERO_SUMMARY = summary
        return table, summary
    finally:
        ctx.dps = max(old_dps, 80)


def compute_bessel_j_first_zero_arb(nu):
    """
    Strict >=266-bit Arb enclosure of the provably FIRST positive zero j_{nu, 1} of J_nu(x)
    for integer orders 0 <= nu <= 126, backed by certify_first_bessel_zeros_ordinal_arb(126).
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    if not (isinstance(nu, int) and not isinstance(nu, bool) and 0 <= nu <= 126):
        raise ValueError(f"compute_bessel_j_first_zero_arb supports integer orders 0 <= nu <= 126, got {nu!r}")
    table, _ = certify_first_bessel_zeros_ordinal_arb(126)
    return table[nu]


def compute_cylindrical_C4_sq_arb(alpha_num=39, alpha_den=16, N_sub=4096):
    """
    Rigorous 266-bit Arb upper bound on cylindrical Sobolev constant C4^2
    satisfying ||f||_{L4_mu}^2 <= C4^2 ||f||_V^2 on D_1 x [0, 2*pi/alpha):
      ||f||_{L4_mu}^4 <= (pi/2) * t * (t / j_{0,1}^2 + (L_z / j_{0,1}) * sqrt(t * (1 - t))), t in [0, 1].
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    ctx.dps = 80
    j01 = compute_bessel_j_first_zero_arb(0)
    alpha_a = arb(alpha_num) / arb(alpha_den)
    pi_a = arb.pi()
    Lz = (arb(2) * pi_a) / alpha_a
    c1 = arb(1) / (j01 * j01)
    c2 = Lz / j01
    half_pi = pi_a / arb(2)
    best_hi = arb(0)
    for k in range(N_sub):
        ta = arb(k) / arb(N_sub)
        tb = arb(k + 1) / arb(N_sub)
        val = half_pi * tb * (c1 * tb + c2 * (tb * (arb(1) - ta)).sqrt())
        vu = val.upper()
        if bool(vu > best_hi):
            best_hi = vu
    c4_sq = best_hi.sqrt()
    return c4_sq, j01


def build_gauss_legendre_arb(N_q, initial_guesses=None):
    """
    Exact >=266-bit Arb Gauss-Legendre nodes x_q in (-1, 1) and weights w_q (sum = 2)
    via Newton-polishing + rigorous IVT bracketing + completeness certification:
      1. Sign change P_{N_q}(a_i) * P_{N_q}(b_i) < 0 on every ball [a_i, b_i],
      2. Strict interior containment -1 < [a_i, b_i] < 1,
      3. Derivative P'_{N_q}([a_i, b_i]) excludes zero (simple root) & finite positive weight w_i > 0,
      4. Strict Arb interval disjointness [a_{i-1}, b_{i-1}] < [a_i, b_i] for all i = 1..N_q-1
         (proving all N_q roots of degree-N_q P_{N_q} are strictly distinct and complete,
         independent of the untrusted initial guesses),
      5. Diagnostic weight-sum enclosure 2 in sum_i w_i.
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    N_q = int(N_q)
    require_cond(N_q >= 1, f"Invalid Gauss-Legendre order N_q={N_q}")
    old_dps = ctx.dps
    ctx.dps = max(old_dps, 240 if N_q > 130 else 180)
    if initial_guesses is None:
        x_np, _ = np.polynomial.legendre.leggauss(N_q)
    else:
        x_np = np.asarray(initial_guesses, dtype=np.float64)
        require_cond(x_np.ndim == 1 and len(x_np) == N_q and bool(np.all(np.isfinite(x_np))), "Invalid initial_guesses for Gauss-Legendre")

    def leg_P_dP(n, x):
        p0 = arb(1)
        p1 = x
        for k in range(2, n + 1):
            pk = (arb(2 * k - 1) * x * p1 - arb(k - 1) * p0) / arb(k)
            p0, p1 = p1, pk
        # P_n'(x) = n / (x^2 - 1) * (x P_n(x) - P_{n-1}(x))
        dp = arb(n) * (x * p1 - p0) / (x * x - arb(1))
        return p1, dp

    x_arb = []
    w_arb = []
    eps = arb(10) ** (-140 if N_q > 130 else -100)
    try:
        for i in range(N_q):
            xi = arb(float(x_np[i]))
            for _ in range(10):
                xm = arb(xi.mid())
                p, dp = leg_P_dP(N_q, xm)
                require_cond(not dp.contains(arb(0)), f"Gauss-Legendre Newton zero derivative at i={i}")
                xi = xm - p / dp
            xm = arb(xi.mid())
            a, b = xm - eps, xm + eps
            pa, _ = leg_P_dP(N_q, a)
            pb, _ = leg_P_dP(N_q, b)
            require_cond(bool(pa * pb < 0), f"Gauss-Legendre IVT failed at i={i}")
            xb = a.union(b)
            require_cond(bool(xb > arb(-1)) and bool(xb < arb(1)), f"Gauss-Legendre root not strictly in (-1, 1) at i={i}")
            _, dpb = leg_P_dP(N_q, xb)
            require_cond(dpb.is_finite() and not dpb.contains(arb(0)), f"Gauss-Legendre derivative contains zero at i={i}")
            wb = arb(2) / ((arb(1) - xb * xb) * dpb * dpb)
            require_cond(wb.is_finite() and bool(wb > arb(0)), f"Gauss-Legendre weight not strictly positive/finite at i={i}")
            x_arb.append(xb)
            w_arb.append(wb)
        # Verify strict Arb interval disjointness & ascending order -> completeness of all N_q roots!
        for i in range(1, N_q):
            require_cond(
                bool(x_arb[i - 1] < x_arb[i]),
                f"Gauss-Legendre root completeness failed: intervals not strictly disjoint/ordered at i={i}",
            )
        w_sum = arb(0)
        for wb in w_arb:
            w_sum = w_sum + wb
        require_cond(w_sum.contains(arb(2)), f"Gauss-Legendre weight sum {w_sum} fails to enclose 2")
    finally:
        ctx.dps = max(old_dps, 80)
    return x_arb, w_arb


def build_gauss_legendre_01_arb(N_q):
    """
    266-bit Arb Gauss-Legendre nodes r_q in (0, 1) and pipe-measure weights w_r = w_gl * r_q
    for 2 * int_0^1 f(r) r dr = sum_q w_r[q] f(r_q).
    """
    ctx.dps = max(ctx.dps, 80)
    x_a, w_a = build_gauss_legendre_arb(N_q)
    half = arb(1) / arb(2)
    r_a = [(x + arb(1)) * half for x in x_a]
    wr_a = [w * r for w, r in zip(w_a, r_a)]
    return r_a, wr_a


# ============================================================================
# 3. Exact Algebraic Pole-Regular Polynomial Algebra in x = 2*r^2 - 1 (Cheb T_j(x))
#    ZERO 1/r division! Works identically in FP64 and 266-bit Arb!
# ============================================================================
def poly_cheb_x_eval_derivs_fp64(x, N_x):
    """
    Evaluate T_j(x) (j=0..N_x-1) and 1st, 2nd, 3rd derivatives w.r.t. r^2 = (1+x)/2
    at points x (shape (Nq,)). Exact polynomial recurrences, zero 1/r!
    """
    Nq = len(x)
    Tx = np.zeros((N_x, Nq), dtype=np.float64)
    dTx = np.zeros((N_x, Nq), dtype=np.float64)
    d2Tx = np.zeros((N_x, Nq), dtype=np.float64)
    d3Tx = np.zeros((N_x, Nq), dtype=np.float64)
    Tx[0] = 1.0
    if N_x > 1:
        Tx[1] = x
        dTx[1] = 1.0
    for j in range(2, N_x):
        Tx[j] = 2.0 * x * Tx[j - 1] - Tx[j - 2]
        dTx[j] = 2.0 * Tx[j - 1] + 2.0 * x * dTx[j - 1] - dTx[j - 2]
        d2Tx[j] = 4.0 * dTx[j - 1] + 2.0 * x * d2Tx[j - 1] - d2Tx[j - 2]
        d3Tx[j] = 6.0 * d2Tx[j - 1] + 2.0 * x * d3Tx[j - 1] - d3Tx[j - 2]
    return Tx, 2.0 * dTx, 4.0 * d2Tx, 8.0 * d3Tx


def poly_cheb_x_eval_derivs_arb(x_list, N_x):
    """266-bit Arb version of poly_cheb_x_eval_derivs_fp64."""
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    Nq = len(x_list)
    Tx = [[arb(0)] * Nq for _ in range(N_x)]
    d1 = [[arb(0)] * Nq for _ in range(N_x)]
    d2 = [[arb(0)] * Nq for _ in range(N_x)]
    d3 = [[arb(0)] * Nq for _ in range(N_x)]
    for q in range(Nq):
        xq = x_list[q]
        Tx[0][q] = arb(1)
        if N_x > 1:
            Tx[1][q] = xq
            d1[1][q] = arb(1)
        for j in range(2, N_x):
            Tx[j][q] = arb(2) * xq * Tx[j - 1][q] - Tx[j - 2][q]
            d1[j][q] = arb(2) * Tx[j - 1][q] + arb(2) * xq * d1[j - 1][q] - d1[j - 2][q]
            d2[j][q] = arb(4) * d1[j - 1][q] + arb(2) * xq * d2[j - 1][q] - d2[j - 2][q]
            d3[j][q] = arb(6) * d2[j - 1][q] + arb(2) * xq * d3[j - 1][q] - d3[j - 2][q]
    for j in range(N_x):
        for q in range(Nq):
            d1[j][q] = arb(2) * d1[j][q]
            d2[j][q] = arb(4) * d2[j][q]
            d3[j][q] = arb(8) * d3[j][q]
    return Tx, d1, d2, d3


def poly_jacobi_x_eval_derivs_fp64(x, N_x, b):
    """
    Evaluate Jacobi polynomials P_j^{(0, b)}(x) (j=0..N_x-1, normalized so P_j(1)=1)
    and 1st, 2nd, 3rd derivatives w.r.t. r^2 = (1+x)/2 at points x (shape (Nq,)).
    For azimuthal mode m, b = max(0, m-1) matches weight r^{2(m-1)} -> O(1) condition number!
    """
    Nq = len(x)
    b_f = float(b)
    P = np.zeros((N_x, Nq), dtype=np.float64)
    d1 = np.zeros((N_x, Nq), dtype=np.float64)
    d2 = np.zeros((N_x, Nq), dtype=np.float64)
    d3 = np.zeros((N_x, Nq), dtype=np.float64)
    P[0] = 1.0
    if N_x > 1:
        P[1] = 0.5 * ((2.0 + b_f) * x - b_f)
        d1[1] = 0.5 * (2.0 + b_f)
    for j in range(2, N_x):
        c0 = 2.0 * j * (j + b_f) * (2.0 * j + b_f - 2.0)
        c1 = (2.0 * j + b_f - 1.0) * (2.0 * j + b_f) * (2.0 * j + b_f - 2.0) / c0
        c2 = -(2.0 * j + b_f - 1.0) * (b_f * b_f) / c0
        c3 = -2.0 * (j - 1.0) * (j + b_f - 1.0) * (2.0 * j + b_f) / c0
        ax = c1 * x + c2
        P[j] = ax * P[j - 1] + c3 * P[j - 2]
        d1[j] = ax * d1[j - 1] + c1 * P[j - 1] + c3 * d1[j - 2]
        d2[j] = ax * d2[j - 1] + 2.0 * c1 * d1[j - 1] + c3 * d2[j - 2]
        d3[j] = ax * d3[j - 1] + 3.0 * c1 * d2[j - 1] + c3 * d3[j - 2]
    return P, 2.0 * d1, 4.0 * d2, 8.0 * d3


def poly_jacobi_x_eval_derivs_arb(x_list, N_x, b):
    """266-bit Arb exact rational-recurrence version of poly_jacobi_x_eval_derivs_fp64."""
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    old_dps = ctx.dps
    if N_x > 65:
        ctx.dps = max(old_dps, 165)
    elif N_x > 55:
        ctx.dps = max(old_dps, 155)
    elif N_x > 32:
        ctx.dps = max(old_dps, 125)
    Nq = len(x_list)
    b_a = arb(int(b))
    P = [[arb(0)] * Nq for _ in range(N_x)]
    d1 = [[arb(0)] * Nq for _ in range(N_x)]
    d2 = [[arb(0)] * Nq for _ in range(N_x)]
    d3 = [[arb(0)] * Nq for _ in range(N_x)]
    c1_l, c2_l, c3_l = [None] * N_x, [None] * N_x, [None] * N_x
    try:
        for j in range(2, N_x):
            ja = arb(j)
            c0 = arb(2) * ja * (ja + b_a) * (arb(2 * j - 2) + b_a)
            c1_l[j] = (arb(2 * j - 1) + b_a) * (arb(2 * j) + b_a) * (arb(2 * j - 2) + b_a) / c0
            c2_l[j] = -(arb(2 * j - 1) + b_a) * (b_a * b_a) / c0
            c3_l[j] = -arb(2 * (j - 1)) * (arb(j - 1) + b_a) * (arb(2 * j) + b_a) / c0
        half = arb(1) / arb(2)
        two_p_b = arb(2) + b_a
        for q in range(Nq):
            xq = x_list[q]
            P[0][q] = arb(1)
            if N_x > 1:
                P[1][q] = half * (two_p_b * xq - b_a)
                d1[1][q] = half * two_p_b
            for j in range(2, N_x):
                c1, c2, c3 = c1_l[j], c2_l[j], c3_l[j]
                ax = c1 * xq + c2
                P[j][q] = ax * P[j - 1][q] + c3 * P[j - 2][q]
                d1[j][q] = ax * d1[j - 1][q] + c1 * P[j - 1][q] + c3 * d1[j - 2][q]
                d2[j][q] = ax * d2[j - 1][q] + arb(2) * c1 * d1[j - 1][q] + c3 * d2[j - 2][q]
                d3[j][q] = ax * d3[j - 1][q] + arb(3) * c1 * d2[j - 1][q] + c3 * d3[j - 2][q]
        for j in range(N_x):
            for q in range(Nq):
                d1[j][q] = arb(2) * d1[j][q]
                d2[j][q] = arb(4) * d2[j][q]
                d3[j][q] = arb(8) * d3[j][q]
    finally:
        ctx.dps = max(old_dps, 80)
    return P, d1, d2, d3


def build_exact_poly_raw_basis_mk_fp64(m, k, alpha, N_r, r_pts, symmetry="G_R3S"):
    """
    Build the exact raw pole-regular, div-free, r=1 no-slip polynomial basis vectors
    for unsigned (m >= 0, k >= 0) evaluated at arbitrary r_pts in [0, 1] (zero 1/r!).
    Returns dict with keys:
      'up', 'um', 'uz', 'dup', 'dum', 'duz', 'lap_p', 'lap_m', 'lap_z' (all shape (nb, len(r_pts))),
      'M_orb', 's_ref', 'phases', 'names' (exact canonical basis labels for serialization!).
    Note: u_+(r) = r^{m+1} A_+(r^2), u_-(r) = r^{|m-1|} A_-(r^2), u_z(r) = r^m A_z(r^2),
      d/dr (r^nu A(r^2)) = r^{nu-1} * (nu * A + 2 * r^2 * A')  (0 if nu=0 -> 2*r*A'),
      Delta_nu (r^nu A(r^2)) = 4 * r^nu * ((nu + 1) * A' + r^2 * A''),
      Lap = Delta_nu - kappa^2!
    ZERO 1/r division anywhere — works even at r = 0.0 exactly!
    """
    if symmetry in ("G_R3S", "N3"):
        if m % 3 != 0:
            return None
        s_ref = 1.0 if (k % 2 == 0) else -1.0
    elif symmetry == "N2":
        if m % 2 != 0:
            return None
        s_ref = 1.0 if (k % 2 == 0) else -1.0
    elif symmetry == "M1":
        if (m + k) % 2 != 0:
            return None
        s_ref = 1.0
    else:
        s_ref = 1.0

    r = np.asarray(r_pts, dtype=np.float64)
    r2 = r * r
    x = 2.0 * r2 - 1.0
    Nq = len(r)
    kap = k * alpha
    Tx, d1, d2, d3 = poly_jacobi_x_eval_derivs_fp64(x, N_r + 2, b=max(0, m - 1))

    def dr_rnu(nu, A, A1):
        if nu == 0:
            return 2.0 * r * A1
        return (r ** (nu - 1)) * (nu * A + 2.0 * r2 * A1)

    def lap_rnu(nu, A, A1, A2):
        return (r ** nu) * (4.0 * (nu + 1) * A1 + 4.0 * r2 * A2 - (kap * kap) * A)

    def mul_1mr2(P, P1, P2, P3):
        s = 1.0 - r2
        return s * P, s * P1 - P, s * P2 - 2.0 * P1, s * P3 - 3.0 * P2

    def mul_1mr2_sq(P, P1, P2, P3):
        s = 1.0 - r2
        s2 = s * s
        return (
            s2 * P,
            s2 * P1 - 2.0 * s * P,
            s2 * P2 - 4.0 * s * P1 + 2.0 * P,
            s2 * P3 - 6.0 * s * P2 + 6.0 * P1,
        )

    up_l, um_l, uz_l = [], [], []
    dup_l, dum_l, duz_l = [], [], []
    lp_l, lm_l, lz_l = [], [], []
    z0 = np.zeros(Nq, dtype=np.complex128)
    z0r = np.zeros(Nq, dtype=np.float64)

    M_orb = 1 if (m == 0 and k == 0) else (2 if (m == 0 or k == 0) else 4)
    phases = (0,) if (k == 0) else (0, 1)

    if k == 0 and m == 0:
        for j in range(N_r):
            A, A1, A2, _ = mul_1mr2(Tx[j], d1[j], d2[j], d3[j])
            up_l.append(z0); um_l.append(z0); uz_l.append(A.astype(np.complex128))
            dup_l.append(z0); dum_l.append(z0); duz_l.append(dr_rnu(0, A, A1).astype(np.complex128))
            lp_l.append(z0); lm_l.append(z0); lz_l.append(lap_rnu(0, A, A1, A2).astype(np.complex128))
    elif k == 0 and m > 0:
        rm = r ** m
        rmp = r ** (m + 1)
        rmm = r ** (m - 1)
        # (a) Axial streak: uz = (1-r^2) r^m T_j(x)
        for j in range(N_r):
            A, A1, A2, _ = mul_1mr2(Tx[j], d1[j], d2[j], d3[j])
            up_l.append(z0); um_l.append(z0); uz_l.append((rm * A).astype(np.complex128))
            dup_l.append(z0); dum_l.append(z0); duz_l.append(dr_rnu(m, A, A1).astype(np.complex128))
            lp_l.append(z0); lm_l.append(z0); lz_l.append(lap_rnu(m, A, A1, A2).astype(np.complex128))
        # (b) 2D in-plane roll: phi = r^m (1-r^2)^2 T_j(x)
        #     u_+ = -2 r^{m+1} P'(r^2), u_- = 2 r^{m-1} (m P + r^2 P')
        for j in range(N_r):
            P, P1, P2, P3 = mul_1mr2_sq(Tx[j], d1[j], d2[j], d3[j])
            Ap, Ap1, Ap2 = -2.0 * P1, -2.0 * P2, -2.0 * P3
            Am = 2.0 * (m * P + r2 * P1)
            Am1 = 2.0 * ((m + 1) * P1 + r2 * P2)
            Am2 = 2.0 * ((m + 2) * P2 + r2 * P3)
            up_l.append((rmp * Ap).astype(np.complex128))
            um_l.append((rmm * Am).astype(np.complex128))
            uz_l.append(z0)
            dup_l.append(dr_rnu(m + 1, Ap, Ap1).astype(np.complex128))
            dum_l.append(dr_rnu(m - 1, Am, Am1).astype(np.complex128))
            duz_l.append(z0)
            lp_l.append(lap_rnu(m + 1, Ap, Ap1, Ap2).astype(np.complex128))
            lm_l.append(lap_rnu(m - 1, Am, Am1, Am2).astype(np.complex128))
            lz_l.append(z0)
    elif m == 0 and k > 0:
        if s_ref < 0:
            # Pure swirl: u_+ = i r (1-r^2) T_j, u_- = -u_+
            for j in range(N_r):
                A, A1, A2, _ = mul_1mr2(Tx[j], d1[j], d2[j], d3[j])
                ut = r * A
                dut = dr_rnu(1, A, A1)
                lut = lap_rnu(1, A, A1, A2)
                up_l.append(1j * ut); um_l.append(-1j * ut); uz_l.append(z0)
                dup_l.append(1j * dut); dum_l.append(-1j * dut); duz_l.append(z0)
                lp_l.append(1j * lut); lm_l.append(-1j * lut); lz_l.append(z0)
        else:
            # Pure meridional: u_+ = u_- = r (1-r^2)^2 T_j, uz = (2i/kap)(P + r^2 P')
            for j in range(N_r):
                P, P1, P2, P3 = mul_1mr2_sq(Tx[j], d1[j], d2[j], d3[j])
                Az = P + r2 * P1
                Az1 = 2.0 * P1 + r2 * P2
                Az2 = 3.0 * P2 + r2 * P3
                ur = (r * P).astype(np.complex128)
                dur = dr_rnu(1, P, P1).astype(np.complex128)
                lur = lap_rnu(1, P, P1, P2).astype(np.complex128)
                up_l.append(ur); um_l.append(ur); uz_l.append((2j / kap) * Az)
                dup_l.append(dur); dum_l.append(dur); duz_l.append((2j / kap) * dr_rnu(0, Az, Az1))
                lp_l.append(lur); lm_l.append(lur); lz_l.append((2j / kap) * lap_rnu(0, Az, Az1, Az2))
    else:
        # m > 0, k > 0:
        #   pairs[0]: P_+ = T_0, P_- = -T_0
        #   pairs[2j-1]: P_+ = T_j - T_0, P_- = 0 (j = 1..N_r-1)
        #   pairs[2j]:   P_+ = 0, P_- = T_j - T_0 (j = 1..N_r-1)
        rm = r ** m
        rmp = r ** (m + 1)
        rmm = r ** (m - 1)
        pairs = [(Tx[0], d1[0], d2[0], d3[0], -Tx[0], -d1[0], -d2[0], -d3[0])]
        for j in range(1, N_r):
            pairs.append((Tx[j] - Tx[0], d1[j], d2[j], d3[j], z0r, z0r, z0r, z0r))
            pairs.append((z0r, z0r, z0r, z0r, Tx[j] - Tx[0], d1[j], d2[j], d3[j]))
        for Pp, Pp1, Pp2, Pp3, Pm, Pm1, Pm2, Pm3 in pairs:
            Ap, Ap1, Ap2, Ap3 = mul_1mr2(Pp, Pp1, Pp2, Pp3)
            Am, Am1, Am2, Am3 = mul_1mr2(Pm, Pm1, Pm2, Pm3)
            Az = (m + 1) * Ap + r2 * Ap1 + Am1
            Az1 = (m + 2) * Ap1 + r2 * Ap2 + Am2
            Az2 = (m + 3) * Ap2 + r2 * Ap3 + Am3
            up_l.append((rmp * Ap).astype(np.complex128))
            um_l.append((rmm * Am).astype(np.complex128))
            uz_l.append((1j / kap) * rm * Az)
            dup_l.append(dr_rnu(m + 1, Ap, Ap1).astype(np.complex128))
            dum_l.append(dr_rnu(m - 1, Am, Am1).astype(np.complex128))
            duz_l.append((1j / kap) * dr_rnu(m, Az, Az1))
            lp_l.append(lap_rnu(m + 1, Ap, Ap1, Ap2).astype(np.complex128))
            lm_l.append(lap_rnu(m - 1, Am, Am1, Am2).astype(np.complex128))
            lz_l.append((1j / kap) * lap_rnu(m, Az, Az1, Az2))

    return {
        "m": m, "k": k, "N_r": N_r, "M_orb": M_orb, "s_ref": s_ref, "phases": phases,
        "up": np.stack(up_l, axis=0), "um": np.stack(um_l, axis=0), "uz": np.stack(uz_l, axis=0),
        "dup": np.stack(dup_l, axis=0), "dum": np.stack(dum_l, axis=0), "duz": np.stack(duz_l, axis=0),
        "lap_p": np.stack(lp_l, axis=0), "lap_m": np.stack(lm_l, axis=0), "lap_z": np.stack(lz_l, axis=0),
    }


def eval_exact_poly_field_mk_arb(m, k, alpha_a, coeffs_re, coeffs_im, r_list, s_ref_val=None):
    """
    266-bit Arb exact evaluation of a single canonical (m >= 0, k >= 0) G = <R_3, S> polynomial
    velocity mode defined by raw binary64 coefficients (coeffs_re, coeffs_im) in the
    exact raw polynomial basis of build_exact_poly_raw_basis_mk_fp64!

    Returns dicts of acb lists (length len(r_list)):
      up, um, uz, dup, dum, duz, lap_p, lap_m, lap_z,
      dth_p_up_over_r (= i*(m+1)/r * u_+), dth_m_um_over_r (= i*(m-1)/r * u_-), dth_z_over_r (= i*m/r * u_z)
    — ALL computed with ZERO 1/r division (exact pole-cancelled polynomials in r)!
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    ctx.dps = 80
    s_ref = (1 if (k % 2 == 0) else -1) if s_ref_val is None else s_ref_val
    Nq = len(r_list)
    r2_list = [r * r for r in r_list]
    x_list = [arb(2) * r2 - arb(1) for r2 in r2_list]
    kap = arb(k) * alpha_a

    # Infer N_r from len(coeffs_re)
    nb = len(coeffs_re)
    if k == 0 and m == 0:
        N_r = nb
    elif k == 0 and m > 0:
        require_cond(nb % 2 == 0, f"Expected even nb for (m={m}, k=0), got {nb}", ValueError)
        N_r = nb // 2
    elif m == 0 and k > 0:
        N_r = nb
    else:
        require_cond((nb + 1) % 2 == 0, f"Expected odd nb for (m={m}, k={k}), got {nb}", ValueError)
        N_r = (nb + 1) // 2

    Tx, d1, d2, d3 = poly_jacobi_x_eval_derivs_arb(x_list, N_r + 1, b=max(0, m - 1))
    c_acb = [acb(arb(float(coeffs_re[j])), arb(float(coeffs_im[j]))) for j in range(nb)]

    # Precompute powers r^p needed (for p = max(0, m-2) .. m+1)
    def rpow(p, q):
        if p <= 0:
            return arb(1)
        return r_list[q] ** p

    def accum_scalar_poly(A_q, A1_q, A2_q, nu, coef, q, out_u, out_du, out_lap, out_over_r):
        # f(r) = r^nu * A(r^2)
        rq = r_list[q]; r2q = r2_list[q]
        r_nu = rpow(nu, q)
        out_u[q] = out_u[q] + coef * acb(r_nu * A_q)
        if nu == 0:
            du_val = arb(2) * rq * A1_q
        else:
            du_val = rpow(nu - 1, q) * (arb(nu) * A_q + arb(2) * r2q * A1_q)
        out_du[q] = out_du[q] + coef * acb(du_val)
        lap_val = r_nu * (arb(4 * (nu + 1)) * A1_q + arb(4) * r2q * A2_q - (kap * kap) * A_q)
        out_lap[q] = out_lap[q] + coef * acb(lap_val)
        if out_over_r is not None:
            # f(r)/r = r^{nu-1} * A(r^2) (only called when nu >= 1!)
            require_cond(nu >= 1, f"out_over_r requires nu >= 1, got {nu}", ValueError)
            out_over_r[q] = out_over_r[q] + coef * acb(rpow(nu - 1, q) * A_q)

    up = [acb(0)] * Nq; um = [acb(0)] * Nq; uz = [acb(0)] * Nq
    dup = [acb(0)] * Nq; dum = [acb(0)] * Nq; duz = [acb(0)] * Nq
    lp = [acb(0)] * Nq; lm = [acb(0)] * Nq; lz = [acb(0)] * Nq
    up_or = [acb(0)] * Nq; um_or = [acb(0)] * Nq; uz_or = [acb(0)] * Nq

    def mul1(P, P1, P2, P3, r2q):
        s = arb(1) - r2q
        return s * P, s * P1 - P, s * P2 - arb(2) * P1, s * P3 - arb(3) * P2

    def mul2(P, P1, P2, P3, r2q):
        s = arb(1) - r2q
        s2 = s * s
        return (
            s2 * P,
            s2 * P1 - arb(2) * s * P,
            s2 * P2 - arb(4) * s * P1 + arb(2) * P,
            s2 * P3 - arb(6) * s * P2 + arb(6) * P1,
        )

    i_unit = acb(arb(0), arb(1))

    for q in range(Nq):
        r2q = r2_list[q]
        if k == 0 and m == 0:
            for j in range(N_r):
                if c_acb[j] == 0: continue
                A, A1, A2, _ = mul1(Tx[j][q], d1[j][q], d2[j][q], d3[j][q], r2q)
                accum_scalar_poly(A, A1, A2, 0, c_acb[j], q, uz, duz, lz, None)
        elif k == 0 and m > 0:
            for j in range(N_r):
                if c_acb[j] != 0:
                    A, A1, A2, _ = mul1(Tx[j][q], d1[j][q], d2[j][q], d3[j][q], r2q)
                    accum_scalar_poly(A, A1, A2, m, c_acb[j], q, uz, duz, lz, uz_or)
                if c_acb[N_r + j] != 0:
                    P, P1, P2, P3 = mul2(Tx[j][q], d1[j][q], d2[j][q], d3[j][q], r2q)
                    Ap, Ap1, Ap2 = arb(-2) * P1, arb(-2) * P2, arb(-2) * P3
                    Am = arb(2) * (arb(m) * P + r2q * P1)
                    Am1 = arb(2) * (arb(m + 1) * P1 + r2q * P2)
                    Am2 = arb(2) * (arb(m + 2) * P2 + r2q * P3)
                    accum_scalar_poly(Ap, Ap1, Ap2, m + 1, c_acb[N_r + j], q, up, dup, lp, up_or)
                    accum_scalar_poly(Am, Am1, Am2, m - 1, c_acb[N_r + j], q, um, dum, lm, um_or)
        elif m == 0 and k > 0:
            if s_ref < 0:
                for j in range(N_r):
                    if c_acb[j] == 0: continue
                    A, A1, A2, _ = mul1(Tx[j][q], d1[j][q], d2[j][q], d3[j][q], r2q)
                    accum_scalar_poly(A, A1, A2, 1, i_unit * c_acb[j], q, up, dup, lp, up_or)
                    accum_scalar_poly(A, A1, A2, 1, (-i_unit) * c_acb[j], q, um, dum, lm, um_or)
            else:
                fac_z = acb(arb(0), arb(2) / kap)
                for j in range(N_r):
                    if c_acb[j] == 0: continue
                    P, P1, P2, P3 = mul2(Tx[j][q], d1[j][q], d2[j][q], d3[j][q], r2q)
                    Az = P + r2q * P1
                    Az1 = arb(2) * P1 + r2q * P2
                    Az2 = arb(3) * P2 + r2q * P3
                    accum_scalar_poly(P, P1, P2, 1, c_acb[j], q, up, dup, lp, up_or)
                    accum_scalar_poly(P, P1, P2, 1, c_acb[j], q, um, dum, lm, um_or)
                    accum_scalar_poly(Az, Az1, Az2, 0, fac_z * c_acb[j], q, uz, duz, lz, None)
        else:
            fac_z = acb(arb(0), arb(1) / kap)
            # pair 0: P_+ = 1, P_- = -1
            if c_acb[0] != 0:
                Ap, Ap1, Ap2, Ap3 = mul1(arb(1), arb(0), arb(0), arb(0), r2q)
                Am, Am1, Am2, Am3 = -Ap, -Ap1, -Ap2, -Ap3
                Az = arb(m + 1) * Ap + r2q * Ap1 + Am1
                Az1 = arb(m + 2) * Ap1 + r2q * Ap2 + Am2
                Az2 = arb(m + 3) * Ap2 + r2q * Ap3 + Am3
                accum_scalar_poly(Ap, Ap1, Ap2, m + 1, c_acb[0], q, up, dup, lp, up_or)
                accum_scalar_poly(Am, Am1, Am2, m - 1, c_acb[0], q, um, dum, lm, um_or)
                accum_scalar_poly(Az, Az1, Az2, m, fac_z * c_acb[0], q, uz, duz, lz, uz_or)
            for j in range(1, N_r):
                cp_c = c_acb[2 * j - 1]
                if cp_c != 0:
                    Ap, Ap1, Ap2, Ap3 = mul1(Tx[j][q] - arb(1), d1[j][q], d2[j][q], d3[j][q], r2q)
                    Az = arb(m + 1) * Ap + r2q * Ap1
                    Az1 = arb(m + 2) * Ap1 + r2q * Ap2
                    Az2 = arb(m + 3) * Ap2 + r2q * Ap3
                    accum_scalar_poly(Ap, Ap1, Ap2, m + 1, cp_c, q, up, dup, lp, up_or)
                    accum_scalar_poly(Az, Az1, Az2, m, fac_z * cp_c, q, uz, duz, lz, uz_or)
                cm_c = c_acb[2 * j]
                if cm_c != 0:
                    Am, Am1, Am2, Am3 = mul1(Tx[j][q] - arb(1), d1[j][q], d2[j][q], d3[j][q], r2q)
                    Az = Am1
                    Az1 = Am2
                    Az2 = Am3
                    accum_scalar_poly(Am, Am1, Am2, m - 1, cm_c, q, um, dum, lm, um_or)
                    accum_scalar_poly(Az, Az1, Az2, m, fac_z * cm_c, q, uz, duz, lz, uz_or)

    return {
        "up": up, "um": um, "uz": uz,
        "dup": dup, "dum": dum, "duz": duz,
        "lap_p": lp, "lap_m": lm, "lap_z": lz,
        "up_over_r": up_or, "um_over_r": um_or, "uz_over_r": uz_or,
    }


# ============================================================================
# 4. Exact Continuous Cylindrical Stokes Complementary-Energy Upper Bound
#    (Theorem thm:cyl_stokes_comp_energy)
#    ||S_{m,k}^{-1} P_{m,k} g||_V^2 <= v^T Q_up(m,k) v
#    where v = (c_+, c_-, c_z_real) with g_z_real = -i * g_z (100% REAL SYMMETRIC!).
# ============================================================================
def build_cyl_stokes_trial_and_Q_up(m, k, alpha, N_g, N_tr, use_arb=False):
    """
    Build the exact real-symmetric complementary-energy upper-bound matrix Q_up(m, k)
    of size (3*N_g, 3*N_g) acting on parity-Chebyshev forcing coefficients
      g_+(r) = sum_{j=0}^{N_g-1} c_{+,j} T_{2j + p_pm}(r)
      g_-(r) = sum_{j=0}^{N_g-1} c_{-,j} T_{2j + p_pm}(r)
      (-i)*g_z(r) = sum_{j=0}^{N_g-1} c_{z,j} T_{2j + p_z}(r)
    (with g_z kept real for k=0 and -i*g_z for k>0 so ALL operators are 100% REAL!).

    Step 1 (FP64): Compute optimal trial velocity & pressure polynomial matrices (B_w, B_q)
                   via equilibrated weighted least-squares (exact div=0, exact r=1 BC, exact r=0 pole).
                   Freeze (B_w, B_q) as exact binary64 rationals!
    Step 2: Evaluate exact polynomial complementary-energy quadratic form
            Q_up = (G_rhs^T W + W^T G_rhs) - W^T G_V W + (1 / lam_lb) * R^T G_0 R
            on exact Gauss-Legendre quadrature in x = 2*r^2 - 1 (ZERO quadrature error!).
            If use_arb=True, Step 2 runs in 266-bit FLINT/Arb and returns strict outward-rounded (Q_lo, Q_hi).
    """
    kap = k * alpha
    # Max polynomial degree in r of any product integrand:
    # Forcing g has degree <= 2*N_g - 1. Trial LW / GQ has degree <= m + 1 + 2*(N_tr + 2).
    # Product has degree in r <= 2 * max(2*N_g, m + 2*N_tr + 6), so in r^2 degree <= max(2*N_g, m + 2*N_tr + 6).
    # N_q Gauss-Legendre points in x = 2*r^2 - 1 integrates degree <= 2*N_q - 1 in r^2 EXACTLY!
    max_deg_r = max(2 * N_g + 2, m + 2 * N_tr + 8)
    N_q = max_deg_r // 2 + 4

    x_gl, w_gl = np.polynomial.legendre.leggauss(N_q)
    r2 = 0.5 * (1.0 + x_gl)
    r = np.sqrt(r2)
    w = 0.5 * w_gl  # 2*r dr = 0.5 dx!

    # Parity-Chebyshev forcing basis T_{2j + p}(r) on r_q
    T_r = np.zeros((2 * N_g + 1, N_q), dtype=np.float64)
    T_r[0] = 1.0
    if 2 * N_g >= 1:
        T_r[1] = r
    for n in range(2, 2 * N_g + 1):
        T_r[n] = 2.0 * r * T_r[n - 1] - T_r[n - 2]
    p_pm = (m + 1) % 2
    p_z = m % 2
    Gp = T_r[p_pm : p_pm + 2 * N_g : 2]  # (N_g, N_q)
    Gz = T_r[p_z  : p_z  + 2 * N_g : 2]  # (N_g, N_q)

    # Real trial velocity & pressure bases (O(1)-conditioned weighted Jacobi P_j^{(0, max(0,m-1))}(x), P_j(1)=1!)
    b_jac = max(0, m - 1)
    Tx, d1, d2, d3 = poly_jacobi_x_eval_derivs_fp64(x_gl, N_tr + 4, b=b_jac)

    def neg_L(nu, r_nu, A, A1, A2):
        return r_nu * (-4.0 * (nu + 1) * A1 - 4.0 * r2 * A2 + (kap * kap) * A)

    def mul1(P, P1, P2, P3):
        s = 1.0 - r2
        return s * P, s * P1 - P, s * P2 - 2.0 * P1, s * P3 - 3.0 * P2

    def mul2(P, P1, P2, P3):
        s = 1.0 - r2
        s2 = s * s
        return (
            s2 * P,
            s2 * P1 - 2.0 * s * P,
            s2 * P2 - 4.0 * s * P1 + 2.0 * P,
            s2 * P3 - 6.0 * s * P2 + 6.0 * P1,
        )

    Wp, Wm, Wz = [], [], []
    LWp, LWm, LWz = [], [], []
    GQp, GQm, GQz = [], [], []
    z0 = np.zeros(N_q, dtype=np.float64)

    if m == 0 and k == 0:
        # Axial + Swirl (w_+ = -w_- = u_th, note real!) + radial pressure gradient q(r) = T_j(x) -> (2r d1, 2r d1, 0)
        for j in range(N_tr):
            A, A1, A2, _ = mul1(Tx[j], d1[j], d2[j], d3[j])
            Wp.append(z0); Wm.append(z0); Wz.append(A)
            LWp.append(z0); LWm.append(z0); LWz.append(neg_L(0, 1.0, A, A1, A2))
            ut = r * A; lut = neg_L(1, r, A, A1, A2)
            Wp.append(ut); Wm.append(-ut); Wz.append(z0)
            LWp.append(lut); LWm.append(-lut); LWz.append(z0)
        for j in range(1, N_tr + 3):
            gq = 2.0 * r * d1[j]
            GQp.append(gq); GQm.append(gq); GQz.append(z0)
    elif m == 0 and k > 0:
        # Swirl (w_+ = -w_-) + Meridional (w_+ = w_-, w_z_real = (2/kap)(P + r^2 P')) + pressure q = T_j(x)
        for j in range(N_tr):
            A, A1, A2, _ = mul1(Tx[j], d1[j], d2[j], d3[j])
            ut = r * A; lut = neg_L(1, r, A, A1, A2)
            Wp.append(ut); Wm.append(-ut); Wz.append(z0)
            LWp.append(lut); LWm.append(-lut); LWz.append(z0)
        for j in range(N_tr):
            P, P1, P2, P3 = mul2(Tx[j], d1[j], d2[j], d3[j])
            Az = P + r2 * P1; Az1 = 2.0 * P1 + r2 * P2; Az2 = 3.0 * P2 + r2 * P3
            ur = r * P; lur = neg_L(1, r, P, P1, P2)
            Wp.append(ur); Wm.append(ur); Wz.append((2.0 / kap) * Az)
            LWp.append(lur); LWm.append(lur); LWz.append((2.0 / kap) * neg_L(0, 1.0, Az, Az1, Az2))
        for j in range(N_tr + 2):
            gq = 2.0 * r * d1[j]
            GQp.append(gq); GQm.append(gq); GQz.append(kap * Tx[j])
    elif m > 0 and k == 0:
        rm = r ** m; rmp = r ** (m + 1); rmm = r ** (m - 1)
        for j in range(N_tr):
            A, A1, A2, _ = mul1(Tx[j], d1[j], d2[j], d3[j])
            Wp.append(z0); Wm.append(z0); Wz.append(rm * A)
            LWp.append(z0); LWm.append(z0); LWz.append(neg_L(m, rm, A, A1, A2))
        for j in range(N_tr):
            P, P1, P2, P3 = mul2(Tx[j], d1[j], d2[j], d3[j])
            Ap, Ap1, Ap2 = -2.0 * P1, -2.0 * P2, -2.0 * P3
            Am = 2.0 * (m * P + r2 * P1); Am1 = 2.0 * ((m + 1) * P1 + r2 * P2); Am2 = 2.0 * ((m + 2) * P2 + r2 * P3)
            Wp.append(rmp * Ap); Wm.append(rmm * Am); Wz.append(z0)
            LWp.append(neg_L(m + 1, rmp, Ap, Ap1, Ap2))
            LWm.append(neg_L(m - 1, rmm, Am, Am1, Am2))
            LWz.append(z0)
        for j in range(N_tr + 2):
            GQp.append(2.0 * rmp * d1[j])
            GQm.append(2.0 * rmm * (m * Tx[j] + r2 * d1[j]))
            GQz.append(z0)
    else:
        # m > 0, k > 0 (with -i*uz, -i*gz so ALL operators are REAL!)
        rm = r ** m; rmp = r ** (m + 1); rmm = r ** (m - 1)
        pairs = [(Tx[0], d1[0], d2[0], d3[0], -Tx[0], -d1[0], -d2[0], -d3[0])]
        for j in range(1, N_tr):
            pairs.append((Tx[j] - Tx[0], d1[j], d2[j], d3[j], z0, z0, z0, z0))
            pairs.append((z0, z0, z0, z0, Tx[j] - Tx[0], d1[j], d2[j], d3[j]))
        for Pp, Pp1, Pp2, Pp3, Pm, Pm1, Pm2, Pm3 in pairs:
            Ap, Ap1, Ap2, Ap3 = mul1(Pp, Pp1, Pp2, Pp3)
            Am, Am1, Am2, Am3 = mul1(Pm, Pm1, Pm2, Pm3)
            Az = (m + 1) * Ap + r2 * Ap1 + Am1
            Az1 = (m + 2) * Ap1 + r2 * Ap2 + Am2
            Az2 = (m + 3) * Ap2 + r2 * Ap3 + Am3
            Wp.append(rmp * Ap); Wm.append(rmm * Am); Wz.append((1.0 / kap) * rm * Az)
            LWp.append(neg_L(m + 1, rmp, Ap, Ap1, Ap2))
            LWm.append(neg_L(m - 1, rmm, Am, Am1, Am2))
            LWz.append((1.0 / kap) * neg_L(m, rm, Az, Az1, Az2))
        for j in range(N_tr + 2):
            GQp.append(2.0 * rmp * d1[j])
            GQm.append(2.0 * rmm * (m * Tx[j] + r2 * d1[j]))
            GQz.append(kap * rm * Tx[j])

    nw = len(Wp); nq = len(GQp)
    swp = np.sqrt(0.5 * w); swz = np.sqrt(w)

    # Assemble weighted L2 matrices of shape (3*N_q, ...)
    W_mat = np.zeros((3 * N_q, nw), dtype=np.float64)
    A_ls = np.zeros((3 * N_q, nw + nq), dtype=np.float64)
    for j in range(nw):
        W_mat[:N_q, j] = swp * Wp[j]
        W_mat[N_q:2*N_q, j] = swp * Wm[j]
        W_mat[2*N_q:, j] = swz * Wz[j]
        A_ls[:N_q, j] = swp * LWp[j]
        A_ls[N_q:2*N_q, j] = swp * LWm[j]
        A_ls[2*N_q:, j] = swz * LWz[j]
    for j in range(nq):
        A_ls[:N_q, nw + j] = swp * GQp[j]
        A_ls[N_q:2*N_q, nw + j] = swp * GQm[j]
        A_ls[2*N_q:, nw + j] = swz * GQz[j]

    # RHS matrix Psi_mat of shape (3*N_q, 3*N_g) for ALL 3*N_g forcing basis functions!
    Psi_mat = np.zeros((3 * N_q, 3 * N_g), dtype=np.float64)
    Psi_mat[:N_q, :N_g] = swp[:, None] * Gp.T
    Psi_mat[N_q:2*N_q, N_g:2*N_g] = swp[:, None] * Gp.T
    Psi_mat[2*N_q:, 2*N_g:] = swz[:, None] * Gz.T

    col_n = np.linalg.norm(A_ls, axis=0)
    col_n = np.where(col_n > 1e-300, col_n, 1.0)
    A_eq = A_ls / col_n[None, :]
    Sol_eq, _, _, _ = np.linalg.lstsq(A_eq, Psi_mat, rcond=1e-13)
    Sol = Sol_eq / col_n[:, None]  # (nw + nq, 3*N_g)
    Bw = Sol[:nw, :]  # frozen exact binary64 trial velocity coeffs!
    Bq = Sol[nw:, :]  # frozen exact binary64 trial pressure coeffs!

    # Rigorous Poincare lower bound lam_lb(m, k) = kap^2 + j_{max(0, m-1), 1}^2!
    # Strict analytical lower bound for j_{nu, 1}:
    #   j_{0,1} > 2.404825557695772, j_{1,1} > 3.831705970207512, and for nu >= 2: j_{nu, 1} > nu (exact classical theorem: j_{nu,1} > nu + 1.855*nu^{1/3} > nu!)
    # When use_arb=True we use exact 266-bit Arb j_{max(0, m-1), 1}.lower()!
    if use_arb:
        require_cond(HAS_FLINT, "python-flint (Arb) is required")
        ctx.dps = 80
        j_nu = compute_bessel_j_first_zero_arb(max(0, m - 1))
        lam_lb_a = (arb(k) * arb(alpha)) ** 2 + j_nu * j_nu
        inv_lam_a = arb(1) / lam_lb_a
    else:
        j_lb = 2.404825557695772 if m <= 1 else float(m - 1)
        lam_lb_f = kap * kap + j_lb * j_lb

    if not use_arb:
        W_psi = W_mat @ Bw        # (3*N_q, 3*N_g)
        LW_psi = A_ls[:, :nw] @ Bw
        R_psi = Psi_mat - A_ls @ Sol
        T1 = Psi_mat.T @ W_psi
        Q_up = T1 + T1.T - W_psi.T @ LW_psi + (1.0 / lam_lb_f) * (R_psi.T @ R_psi)
        Q_up = 0.5 * (Q_up + Q_up.T)
        return {
            "Q_up": Q_up, "Bw": Bw, "Bq": Bq, "N_q": N_q, "lam_lb": lam_lb_f,
            "max_res_L2": float(np.max(np.linalg.norm(R_psi, axis=0))),
        }

    # Exact 266-bit Arb evaluation of Q_up from frozen binary64 (Bw, Bq)!
    # Notice: ALL basis polynomials at Gauss-Legendre x_gl are evaluated in 400+ bit Arb,
    # using zero-wrapping Tr_a[n][q] = cos(n * arccos(r_q)) and cached per (N_q, N_g)!
    ctx.dps = 165 if N_tr > 60 else 120
    qcache_key = (N_q, N_g)
    if not hasattr(build_cyl_stokes_trial_and_Q_up, "_arb_cache"):
        build_cyl_stokes_trial_and_Q_up._arb_cache = {}
    if qcache_key not in build_cyl_stokes_trial_and_Q_up._arb_cache:
        x_a, w_gl_a = build_gauss_legendre_arb(N_q)
        half = arb(1) / arb(2)
        r2_a = [(xq + arb(1)) * half for xq in x_a]
        r_a = [r2q.sqrt() for r2q in r2_a]
        w_a = [wq * half for wq in w_gl_a]
        swp_a = [(half * wq).sqrt() for wq in w_a]
        swz_a = [wq.sqrt() for wq in w_a]
        # Zero-wrapping Chebyshev T_n(r) = cos(n * arccos(r)) in Arb!
        Tr_a = [[arb(0)] * N_q for _ in range(2 * N_g + 1)]
        for q in range(N_q):
            th_q = r_a[q].acos()
            Tr_a[0][q] = arb(1)
            for n in range(1, 2 * N_g + 1):
                Tr_a[n][q] = (arb(n) * th_q).cos()
        build_cyl_stokes_trial_and_Q_up._arb_cache[qcache_key] = (
            x_a, w_gl_a, r2_a, r_a, w_a, swp_a, swz_a, Tr_a
        )
    x_a, w_gl_a, r2_a, r_a, w_a, swp_a, swz_a, Tr_a = build_cyl_stokes_trial_and_Q_up._arb_cache[qcache_key]
    Tx_a, d1_a, d2_a, d3_a = poly_jacobi_x_eval_derivs_arb(x_a, N_tr + 4, b=b_jac)
    ctx.dps = 120
    kap_a = arb(k) * arb(alpha)

    def neg_L_a(nu, r_nu, A, A1, A2, r2q):
        return r_nu * (arb(-4 * (nu + 1)) * A1 - arb(4) * r2q * A2 + (kap_a * kap_a) * A)

    def mul1_a(P, P1, P2, P3, r2q):
        s = arb(1) - r2q
        return s * P, s * P1 - P, s * P2 - arb(2) * P1, s * P3 - arb(3) * P2

    def mul2_a(P, P1, P2, P3, r2q):
        s = arb(1) - r2q
        s2 = s * s
        return (
            s2 * P, s2 * P1 - arb(2) * s * P,
            s2 * P2 - arb(4) * s * P1 + arb(2) * P,
            s2 * P3 - arb(6) * s * P2 + arb(6) * P1,
        )

    W_am = arb_mat(3 * N_q, nw)
    A_am = arb_mat(3 * N_q, nw + nq)
    for q in range(N_q):
        rq = r_a[q]; r2q = r2_a[q]; sp = swp_a[q]; sz = swz_a[q]
        col = 0
        if m == 0 and k == 0:
            for j in range(N_tr):
                A, A1, A2, _ = mul1_a(Tx_a[j][q], d1_a[j][q], d2_a[j][q], d3_a[j][q], r2q)
                W_am[2*N_q + q, col] = sz * A
                A_am[2*N_q + q, col] = sz * neg_L_a(0, arb(1), A, A1, A2, r2q)
                col += 1
                ut = rq * A; lut = neg_L_a(1, rq, A, A1, A2, r2q)
                W_am[q, col] = sp * ut; W_am[N_q + q, col] = -sp * ut
                A_am[q, col] = sp * lut; A_am[N_q + q, col] = -sp * lut
                col += 1
            for j in range(1, N_tr + 3):
                gq = arb(2) * rq * d1_a[j][q]
                A_am[q, nw + j - 1] = sp * gq; A_am[N_q + q, nw + j - 1] = sp * gq
        elif m == 0 and k > 0:
            for j in range(N_tr):
                A, A1, A2, _ = mul1_a(Tx_a[j][q], d1_a[j][q], d2_a[j][q], d3_a[j][q], r2q)
                ut = rq * A; lut = neg_L_a(1, rq, A, A1, A2, r2q)
                W_am[q, col] = sp * ut; W_am[N_q + q, col] = -sp * ut
                A_am[q, col] = sp * lut; A_am[N_q + q, col] = -sp * lut
                col += 1
            inv_k = arb(2) / kap_a
            for j in range(N_tr):
                P, P1, P2, P3 = mul2_a(Tx_a[j][q], d1_a[j][q], d2_a[j][q], d3_a[j][q], r2q)
                Az = P + r2q * P1; Az1 = arb(2) * P1 + r2q * P2; Az2 = arb(3) * P2 + r2q * P3
                ur = rq * P; lur = neg_L_a(1, rq, P, P1, P2, r2q)
                W_am[q, col] = sp * ur; W_am[N_q + q, col] = sp * ur; W_am[2*N_q + q, col] = sz * inv_k * Az
                A_am[q, col] = sp * lur; A_am[N_q + q, col] = sp * lur
                A_am[2*N_q + q, col] = sz * inv_k * neg_L_a(0, arb(1), Az, Az1, Az2, r2q)
                col += 1
            for j in range(N_tr + 2):
                gq = arb(2) * rq * d1_a[j][q]
                A_am[q, nw + j] = sp * gq; A_am[N_q + q, nw + j] = sp * gq
                A_am[2*N_q + q, nw + j] = sz * kap_a * Tx_a[j][q]
        elif m > 0 and k == 0:
            rm = rq ** m; rmp = rm * rq; rmm = rq ** (m - 1) if m > 1 else arb(1)
            for j in range(N_tr):
                A, A1, A2, _ = mul1_a(Tx_a[j][q], d1_a[j][q], d2_a[j][q], d3_a[j][q], r2q)
                W_am[2*N_q + q, col] = sz * rm * A
                A_am[2*N_q + q, col] = sz * neg_L_a(m, rm, A, A1, A2, r2q)
                col += 1
            for j in range(N_tr):
                P, P1, P2, P3 = mul2_a(Tx_a[j][q], d1_a[j][q], d2_a[j][q], d3_a[j][q], r2q)
                Ap, Ap1, Ap2 = arb(-2) * P1, arb(-2) * P2, arb(-2) * P3
                Am = arb(2) * (arb(m) * P + r2q * P1)
                Am1 = arb(2) * (arb(m + 1) * P1 + r2q * P2)
                Am2 = arb(2) * (arb(m + 2) * P2 + r2q * P3)
                W_am[q, col] = sp * rmp * Ap; W_am[N_q + q, col] = sp * rmm * Am
                A_am[q, col] = sp * neg_L_a(m + 1, rmp, Ap, Ap1, Ap2, r2q)
                A_am[N_q + q, col] = sp * neg_L_a(m - 1, rmm, Am, Am1, Am2, r2q)
                col += 1
            for j in range(N_tr + 2):
                A_am[q, nw + j] = sp * arb(2) * rmp * d1_a[j][q]
                A_am[N_q + q, nw + j] = sp * arb(2) * rmm * (arb(m) * Tx_a[j][q] + r2q * d1_a[j][q])
        else:
            rm = rq ** m; rmp = rm * rq; rmm = rq ** (m - 1) if m > 1 else arb(1)
            inv_k = arb(1) / kap_a
            # pair 0
            Ap, Ap1, Ap2, Ap3 = mul1_a(arb(1), arb(0), arb(0), arb(0), r2q)
            Am, Am1, Am2, Am3 = -Ap, -Ap1, -Ap2, -Ap3
            Az = arb(m + 1) * Ap + r2q * Ap1 + Am1
            Az1 = arb(m + 2) * Ap1 + r2q * Ap2 + Am2
            Az2 = arb(m + 3) * Ap2 + r2q * Ap3 + Am3
            W_am[q, 0] = sp * rmp * Ap; W_am[N_q + q, 0] = sp * rmm * Am; W_am[2*N_q + q, 0] = sz * inv_k * rm * Az
            A_am[q, 0] = sp * neg_L_a(m + 1, rmp, Ap, Ap1, Ap2, r2q)
            A_am[N_q + q, 0] = sp * neg_L_a(m - 1, rmm, Am, Am1, Am2, r2q)
            A_am[2*N_q + q, 0] = sz * inv_k * neg_L_a(m, rm, Az, Az1, Az2, r2q)
            col = 1
            for j in range(1, N_tr):
                Ap, Ap1, Ap2, Ap3 = mul1_a(Tx_a[j][q] - arb(1), d1_a[j][q], d2_a[j][q], d3_a[j][q], r2q)
                Az = arb(m + 1) * Ap + r2q * Ap1
                Az1 = arb(m + 2) * Ap1 + r2q * Ap2
                Az2 = arb(m + 3) * Ap2 + r2q * Ap3
                W_am[q, col] = sp * rmp * Ap; W_am[2*N_q + q, col] = sz * inv_k * rm * Az
                A_am[q, col] = sp * neg_L_a(m + 1, rmp, Ap, Ap1, Ap2, r2q)
                A_am[2*N_q + q, col] = sz * inv_k * neg_L_a(m, rm, Az, Az1, Az2, r2q)
                col += 1
                Am, Am1, Am2, Am3 = Ap, Ap1, Ap2, Ap3
                Az = Am1; Az1 = Am2; Az2 = Am3
                W_am[N_q + q, col] = sp * rmm * Am; W_am[2*N_q + q, col] = sz * inv_k * rm * Az
                A_am[N_q + q, col] = sp * neg_L_a(m - 1, rmm, Am, Am1, Am2, r2q)
                A_am[2*N_q + q, col] = sz * inv_k * neg_L_a(m, rm, Az, Az1, Az2, r2q)
                col += 1
            for j in range(N_tr + 2):
                A_am[q, nw + j] = sp * arb(2) * rmp * d1_a[j][q]
                A_am[N_q + q, nw + j] = sp * arb(2) * rmm * (arb(m) * Tx_a[j][q] + r2q * d1_a[j][q])
                A_am[2*N_q + q, nw + j] = sz * kap_a * rm * Tx_a[j][q]

    Psi_am = arb_mat(3 * N_q, 3 * N_g)
    for q in range(N_q):
        sp = swp_a[q]; sz = swz_a[q]
        for j in range(N_g):
            Psi_am[q, j] = sp * Tr_a[2 * j + p_pm][q]
            Psi_am[N_q + q, N_g + j] = sp * Tr_a[2 * j + p_pm][q]
            Psi_am[2*N_q + q, 2*N_g + j] = sz * Tr_a[2 * j + p_z][q]

    Bw_am = arb_mat([[arb(float(Bw[i, j])) for j in range(3 * N_g)] for i in range(nw)])
    Sol_am = arb_mat([[arb(float(Sol[i, j])) for j in range(3 * N_g)] for i in range(nw + nq)])
    LW_am = arb_mat([[A_am[i, j] for j in range(nw)] for i in range(3 * N_q)])

    W_psi_a = W_am * Bw_am
    LW_psi_a = LW_am * Bw_am
    R_psi_a = Psi_am - A_am * Sol_am
    T1_a = Psi_am.transpose() * W_psi_a
    Q_a = T1_a + T1_a.transpose() - W_psi_a.transpose() * LW_psi_a + (R_psi_a.transpose() * R_psi_a) * inv_lam_a

    dim_q = 3 * N_g
    Q_lo = np.empty((dim_q, dim_q), dtype=np.float64)
    Q_hi = np.empty((dim_q, dim_q), dtype=np.float64)
    for i in range(dim_q):
        for j in range(dim_q):
            Q_lo[i, j], Q_hi[i, j] = arb_to_f64_iv(Q_a[i, j])
    return {
        "Q_lo": Q_lo, "Q_hi": Q_hi, "Bw": Bw, "Bq": Bq, "N_q": N_q,
        "lam_lb_lo": arb_to_f64_iv(lam_lb_a)[0],
    }


def certify_residual_orbit_arb_witness(
    m, k, alpha_num, alpha_den, j01_lo, N_tr,
    x_gl_a, w_gl_a, r_gl_fp, w_mu_fp,
    rp_rl, rp_rh, rp_il, rp_ih,
    rm_rl, rm_rh, rm_il, rm_ih,
    rz_rl, rz_rh, rz_il, rz_ih,
    witness=None,
):
    """
    EXACT Theorem thm:cyl_stokes_comp_energy per-orbit residual upper bound in 266-bit Arb
    with ZERO Q_up pressure-gradient leakage and ZERO Gauss-Legendre quadrature error!

    Given interval residual r_{m,k}(r_q) = (rp, rm, rz) at N_q Gauss-Legendre nodes in x = 2*r^2 - 1:
      1. If witness is None, solve ONE untrusted FP64 complementary-energy linear system for
         (w_tilde in V_{m,k}, q_tilde) in the O(1)-conditioned Jacobi P_j^{(0, max(0, m-1))} basis (degree N_tr).
      2. Rigorously certify in 266-bit Arb:
           ||S_{m,k}^{-1} P_{m,k} r||_{V_{m,k}}^2
             <= 2 Re<r_mid, w> - ||w||_V^2 + 2 ||r_rad||_{L2} ||w||_{L2}
                + (1 / lam_lb) * (||r_mid - (-Delta w + grad q)||_{L2} + ||r_rad||_{L2})^2
         using exact Gauss-Legendre quadrature in x = 2*r^2 - 1 (exact up to deg 2*(2*N_q-1) in r!).
    Returns (E_up_hi_f64, witness_dict).
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    ctx.dps = 80
    alpha_a = arb(int(alpha_num)) / arb(int(alpha_den))
    alpha_f = float(alpha_num) / float(alpha_den)
    kap_a = arb(int(k)) * alpha_a
    kap_f = float(k) * alpha_f
    M_orb = 1 if (m == 0 and k == 0) else (2 if (m == 0 or k == 0) else 4)
    M_orb_a = arb(M_orb)
    s_ref = 1 if (k % 2 == 0) else -1
    Nq = len(x_gl_a)
    half = arb(1) / arb(2)

    j_lb_a = arb(float(j01_lo)) if m <= 1 else arb(m - 1)
    lam_lb_a = kap_a * kap_a + j_lb_a * j_lb_a
    lam_lb_f = float(lam_lb_a.lower())

    rp_m = 0.5 * (rp_rl + rp_rh) + 0.5j * (rp_il + rp_ih)
    rm_m = 0.5 * (rm_rl + rm_rh) + 0.5j * (rm_il + rm_ih)
    rz_m = 0.5 * (rz_rl + rz_rh) + 0.5j * (rz_il + rz_ih)

    has_q = not (m == 0 and k > 0 and s_ref < 0)
    if witness is None:
        N_tr_eff = max(20, min(int(N_tr), max(20, (184 - m) // 2)))
        nq = (N_tr_eff + 2) if has_q else 0
        raw = build_exact_poly_raw_basis_mk_fp64(m, k, alpha_f, N_tr_eff, r_gl_fp, symmetry="G_R3S")
        nw = raw["up"].shape[0]
        r2_fp = r_gl_fp * r_gl_fp
        x_fp = 2.0 * r2_fp - 1.0
        Pq_fp, d1q_fp, _, _ = poly_jacobi_x_eval_derivs_fp64(x_fp, max(2, nq), b=max(0, m - 1))

        swp = np.sqrt(0.5 * w_mu_fp)
        swz = np.sqrt(w_mu_fp)
        W = np.zeros((3 * Nq, nw), dtype=np.complex128)
        A = np.zeros((3 * Nq, nw + nq), dtype=np.complex128)
        for j in range(nw):
            W[:Nq, j] = swp * raw["up"][j]
            W[Nq:2*Nq, j] = swp * raw["um"][j]
            W[2*Nq:, j] = swz * raw["uz"][j]
            A[:Nq, j] = swp * (-raw["lap_p"][j])
            A[Nq:2*Nq, j] = swp * (-raw["lap_m"][j])
            A[2*Nq:, j] = swz * (-raw["lap_z"][j])
        if has_q:
            rm_fp = r_gl_fp ** m if m > 0 else np.ones(Nq)
            rmp_fp = r_gl_fp ** (m + 1)
            rmm_fp = r_gl_fp ** (m - 1) if m >= 1 else np.ones(Nq)
            for j in range(nq):
                Pj, P1j = Pq_fp[j], d1q_fp[j]
                if m == 0:
                    gp = 2.0 * r_gl_fp * P1j
                    gm = gp
                    gz = (1j * kap_f) * Pj
                else:
                    gp = 2.0 * rmp_fp * P1j
                    gm = 2.0 * rmm_fp * (m * Pj + r2_fp * P1j)
                    gz = (1j * kap_f) * rm_fp * Pj
                col = nw + j
                A[:Nq, col] = swp * gp
                A[Nq:2*Nq, col] = swp * gm
                A[2*Nq:, col] = swz * gz

        r_vec = np.concatenate([swp * rp_m, swp * rm_m, swz * rz_m])
        # Direct column-equilibrated QR/SVD least squares for (-Delta w + grad q) = r!
        # Exact Stokes solution (w*, q*) satisfies ||r - A c|| ~ 1e-13 with ZERO condition-number squaring!
        col_n = np.sqrt(np.maximum(np.sum(np.abs(A) ** 2, axis=0), 1e-300))
        inv_c = 1.0 / col_n
        A_eq = A * inv_c[None, :]
        c_eq, _, _, _ = np.linalg.lstsq(A_eq, r_vec, rcond=1e-13)
        c_full = c_eq * inv_c
        if not np.all(np.isfinite(c_full)):
            c_full = np.zeros_like(c_full)
        cw_re = np.ascontiguousarray(c_full[:nw].real, dtype=np.float64)
        cw_im = np.ascontiguousarray(c_full[:nw].imag if k > 0 else np.zeros(nw), dtype=np.float64)
        cq_re = np.ascontiguousarray(c_full[nw:].real if has_q else np.zeros(0), dtype=np.float64)
        cq_im = np.ascontiguousarray((c_full[nw:].imag if k > 0 else np.zeros(nq)) if has_q else np.zeros(0), dtype=np.float64)
        witness = {"cw_re": cw_re, "cw_im": cw_im, "cq_re": cq_re, "cq_im": cq_im, "N_tr": int(N_tr_eff)}
    else:
        require_cond(isinstance(witness, dict), "witness must be a dict", ValueError)
        for wk in ("cw_re", "cw_im", "cq_re", "cq_im"):
            require_cond(wk in witness, f"witness missing key {wk!r}", ValueError)
        cw_re = np.asarray(witness["cw_re"], dtype=np.float64)
        cw_im = np.asarray(witness["cw_im"], dtype=np.float64)
        cq_re = np.asarray(witness["cq_re"], dtype=np.float64)
        cq_im = np.asarray(witness["cq_im"], dtype=np.float64)
        require_cond(
            cw_re.ndim == 1 and cw_im.ndim == 1 and len(cw_re) == len(cw_im) and len(cw_re) >= 1,
            f"witness velocity coefficient shape mismatch: {cw_re.shape} vs {cw_im.shape}",
            ValueError,
        )
        require_cond(
            cq_re.ndim == 1 and cq_im.ndim == 1 and len(cq_re) == len(cq_im),
            f"witness pressure coefficient shape mismatch: {cq_re.shape} vs {cq_im.shape}",
            ValueError,
        )
        require_cond(
            bool(np.all(np.isfinite(cw_re))) and bool(np.all(np.isfinite(cw_im)))
            and bool(np.all(np.isfinite(cq_re))) and bool(np.all(np.isfinite(cq_im))),
            "Non-finite coefficient in supplied residual witness",
            ValueError,
        )
        if not has_q:
            require_cond(len(cq_re) == 0, f"Sector (m={m}, k={k}) forbids pressure witness terms (got {len(cq_re)})", ValueError)
        if k == 0:
            require_cond(
                bool(np.all(cw_im == 0.0)) and bool(np.all(cq_im == 0.0)),
                f"Sector (m={m}, k=0) requires purely real witness coefficients",
                ValueError,
            )
        nq = len(cq_re)

    # Mandatory Gauss-Legendre exactness degree guard on BOTH generated and supplied witnesses:
    # For parity-definite radial polynomials of degree deg_r in r, squared integrands have
    # degree deg_r in s = r^2, which is integrated exactly by Nq-point GL iff deg_r <= 2*Nq - 1.
    nb_w = len(cw_re)
    if m == 0:
        N_r_w = nb_w
        deg_r_w = 2 * N_r_w if (k == 0) else (2 * N_r_w + 1 if (s_ref < 0) else 2 * N_r_w + 2)
    else:
        if k == 0:
            require_cond(nb_w % 2 == 0, f"m={m}, k=0 requires even velocity witness length, got {nb_w}", ValueError)
            N_r_w = nb_w // 2
            deg_r_w = m + 2 * N_r_w + 1
        else:
            N_r_w = (nb_w + 1) // 2
            deg_r_w = m + 2 * N_r_w + 1
    deg_r_q = (m + 2 * nq - 1) if nq > 0 else 0
    max_gl_deg = 2 * Nq - 1
    require_cond(
        deg_r_w <= max_gl_deg and deg_r_q <= max_gl_deg,
        f"Residual witness degree exceeds GL-{Nq} exactness ceiling {max_gl_deg}: deg_r_w={deg_r_w}, deg_r_q={deg_r_q}",
        ValueError,
    )

    r2_a = [(xq + arb(1)) * half for xq in x_gl_a]
    r_a = [r2q.sqrt() for r2q in r2_a]
    w_mu_a = [wq * half for wq in w_gl_a]

    # Cache 266-bit Arb Jacobi matrices per (Nq, b) for exact C-level arb_mat matvecs (~100x faster!)
    if not hasattr(certify_residual_orbit_arb_witness, "_jac_cache"):
        certify_residual_orbit_arb_witness._jac_cache = {}
    b_jac = max(0, m - 1)
    need_nx = max(N_r_w + 2, nq + 2, 2)
    jkey = (Nq, b_jac)
    cached_m = certify_residual_orbit_arb_witness._jac_cache.get(jkey)
    if cached_m is None or cached_m[0].ncols() < need_nx:
        cached_m = build_jacobi_arb_mat_cache(x_gl_a, {b_jac: need_nx})[b_jac]
        certify_residual_orbit_arb_witness._jac_cache[jkey] = cached_m

    ev_w = eval_exact_poly_field_mk_arb_fast(m, k, alpha_a, cw_re, cw_im, r_a, r2_a, {b_jac: cached_m}, s_ref_val=s_ref)

    gp_a = [acb(0)] * Nq; gm_a = [acb(0)] * Nq; gz_a = [acb(0)] * Nq
    if nq > 0:
        P_m, d1_m, _, _ = cached_m
        nc_m = P_m.ncols()
        crm = arb_mat(nc_m, 1); cim = arb_mat(nc_m, 1)
        has_i = False
        for j in range(nq):
            if cq_re[j] != 0.0: crm[j, 0] = arb(float(cq_re[j]))
            if cq_im[j] != 0.0: cim[j, 0] = arb(float(cq_im[j])); has_i = True
        Pr = P_m * crm; d1r = d1_m * crm
        Pi = (P_m * cim) if has_i else None
        d1i = (d1_m * cim) if has_i else None
        ik_a = acb(arb(0), kap_a)
        for q in range(Nq):
            Pq = acb(Pr[q, 0], Pi[q, 0]) if has_i else acb(Pr[q, 0])
            d1q = acb(d1r[q, 0], d1i[q, 0]) if has_i else acb(d1r[q, 0])
            rq = r_a[q]; r2q = r2_a[q]
            if m == 0:
                g_val = acb(arb(2) * rq) * d1q
                gp_a[q] = g_val; gm_a[q] = g_val; gz_a[q] = ik_a * Pq
            else:
                rm_q = rq ** m
                rmp_q = rm_q * rq
                rmm_q = (rq ** (m - 1)) if m > 1 else arb(1)
                gp_a[q] = acb(arb(2) * rmp_q) * d1q
                gm_a[q] = acb(arb(2) * rmm_q) * (acb(arb(m)) * Pq + acb(r2q) * d1q)
                gz_a[q] = ik_a * acb(rm_q) * Pq

    w_V_sq = arb(0); w_L2_sq = arb(0); ip_mid = arb(0); def_L2_sq = arb(0); rad_L2_sq = arb(0)
    r_L2_sq = arb(0)
    for q in range(Nq):
        wq = w_mu_a[q]
        wp, wm, wz = ev_w["up"][q], ev_w["um"][q], ev_w["uz"][q]
        nlp, nlm, nlz = -ev_w["lap_p"][q], -ev_w["lap_m"][q], -ev_w["lap_z"][q]
        Ap, Am, Az = nlp + gp_a[q], nlm + gm_a[q], nlz + gz_a[q]

        def mid_rad(rl, rh, il, ih):
            r_lo, r_hi = arb(float(rl)), arb(float(rh))
            i_lo, i_hi = arb(float(il)), arb(float(ih))
            zm = acb((r_lo + r_hi) * half, (i_lo + i_hi) * half)
            rr = (r_hi - r_lo) * half
            ri = (i_hi - i_lo) * half
            rb = max(abs(r_lo), abs(r_hi))
            ib = max(abs(i_lo), abs(i_hi))
            return zm, rr * rr + ri * ri, rb * rb + ib * ib

        z_rp, rad2_p, abs2_p = mid_rad(rp_rl[q], rp_rh[q], rp_il[q], rp_ih[q])
        z_rm, rad2_m, abs2_m = mid_rad(rm_rl[q], rm_rh[q], rm_il[q], rm_ih[q])
        z_rz, rad2_z, abs2_z = mid_rad(rz_rl[q], rz_rh[q], rz_il[q], rz_ih[q])

        w_V_sq = w_V_sq + wq * (half * ((nlp * wp.conjugate()).real + (nlm * wm.conjugate()).real) + (nlz * wz.conjugate()).real)
        w_L2_sq = w_L2_sq + wq * (half * (abs(wp)**2 + abs(wm)**2) + abs(wz)**2)
        ip_mid = ip_mid + wq * (half * ((z_rp * wp.conjugate()).real + (z_rm * wm.conjugate()).real) + (z_rz * wz.conjugate()).real)
        dp, dm, dz = z_rp - Ap, z_rm - Am, z_rz - Az
        def_L2_sq = def_L2_sq + wq * (half * (abs(dp)**2 + abs(dm)**2) + abs(dz)**2)
        rad_L2_sq = rad_L2_sq + wq * (half * (rad2_p + rad2_m) + rad2_z)
        r_L2_sq = r_L2_sq + wq * (half * (abs2_p + abs2_m) + abs2_z)

    def safe_sqrt_ub(v):
        # Fail closed on non-finite, negative, or indeterminate Arb balls (never map NaN/indeterminate to 0!)
        require_cond(v.is_finite(), f"Non-finite Arb ball in safe_sqrt_ub: {v}", ValueError)
        u = v.upper()
        require_cond(u.is_finite(), f"Non-finite Arb upper bound in safe_sqrt_ub: {v}", ValueError)
        if bool(u < 0):
            raise ValueError(f"Negative upper bound in safe_sqrt_ub: {v}")
        if bool(u == 0):
            return arb(0)
        if bool(u > 0):
            return u.sqrt()
        raise ValueError(f"Indeterminate upper bound in safe_sqrt_ub: {v}")

    w_V_sq = M_orb_a * w_V_sq
    w_L2 = safe_sqrt_ub(M_orb_a * w_L2_sq)
    ip_mid = M_orb_a * ip_mid
    def_L2 = safe_sqrt_ub(M_orb_a * def_L2_sq)
    rad_L2 = safe_sqrt_ub(M_orb_a * rad_L2_sq)

    tot_def = def_L2 + rad_L2
    E_up_a = arb(2) * ip_mid - w_V_sq + arb(2) * rad_L2 * w_L2 + (tot_def * tot_def) / lam_lb_a
    E_poinc_a = M_orb_a * r_L2_sq / lam_lb_a
    require_cond(E_poinc_a.is_finite() and not bool(E_poinc_a.upper() < 0), f"Invalid Poincare energy bound: {E_poinc_a}", ValueError)
    require_cond(E_up_a.is_finite(), f"Non-finite complementary energy bound: {E_up_a}", ValueError)
    require_cond(not bool(E_up_a.upper() < 0), f"Impossible negative complementary energy upper bound: {E_up_a}", ValueError)
    e_p_hi = arb_to_f64_iv(E_poinc_a)[1]
    e_u_hi = arb_to_f64_iv(E_up_a)[1]
    require_cond(math.isfinite(e_p_hi) and math.isfinite(e_u_hi) and e_u_hi >= 0.0 and e_p_hi >= 0.0,
                 f"Invalid f64 energy upper bounds: e_u_hi={e_u_hi}, e_p_hi={e_p_hi}", ValueError)
    E_hi = min(e_u_hi, e_p_hi)
    return E_hi, witness


def build_jacobi_arb_mat_cache(x_gl_a, max_b_nr):
    """
    Precompute 266-bit Arb Jacobi polynomial matrices (N_q x N_x) for each unique
    weight parameter b = max(0, m - 1). Enables exact C-level arb_mat matvecs.
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    Nq = len(x_gl_a)
    cache = {}
    for b, nx in sorted(max_b_nr.items()):
        P, d1, d2, d3 = poly_jacobi_x_eval_derivs_arb(x_gl_a, nx, b=b)
        def _to_mat(arr):
            M = arb_mat(Nq, nx)
            for j in range(nx):
                col = arr[j]
                for q in range(Nq):
                    M[q, j] = col[q]
            return M
        cache[b] = (_to_mat(P), _to_mat(d1), _to_mat(d2), _to_mat(d3))
    return cache


def eval_exact_poly_field_mk_arb_fast(m, k, alpha_a, coeffs_re, coeffs_im, r_list, r2_list, jac_mats, s_ref_val=None):
    """
    Exact C-level arb_mat vectorized version of eval_exact_poly_field_mk_arb.
    Uses cached Jacobi matrices per b = max(0, m - 1) for ~100x faster exact Arb evaluation.
    """
    require_cond(HAS_FLINT, "python-flint (Arb) is required")
    ctx.dps = 80
    s_ref = (1 if (k % 2 == 0) else -1) if s_ref_val is None else s_ref_val
    Nq = len(r_list)
    kap = arb(k) * alpha_a
    kap2 = kap * kap
    nb = len(coeffs_re)
    if k == 0 and m == 0:
        N_r = nb
    elif k == 0 and m > 0:
        require_cond(nb % 2 == 0, f"Expected even nb for (m={m}, k=0), got {nb}", ValueError)
        N_r = nb // 2
    elif m == 0 and k > 0:
        N_r = nb
    else:
        require_cond((nb + 1) % 2 == 0, f"Expected odd nb for (m={m}, k={k}), got {nb}", ValueError)
        N_r = (nb + 1) // 2

    P_m, d1_m, d2_m, d3_m = jac_mats[max(0, m - 1)]

    def matvec_split(M_full, vr, vi):
        n = len(vr)
        nc = M_full.ncols()
        cr_m = arb_mat(nc, 1)
        ci_m = arb_mat(nc, 1)
        has_i = False
        for j in range(n):
            if vr[j] != 0.0:
                cr_m[j, 0] = arb(float(vr[j]))
            if vi[j] != 0.0:
                ci_m[j, 0] = arb(float(vi[j]))
                has_i = True
        rr = M_full * cr_m
        ri = (M_full * ci_m) if has_i else None
        if has_i:
            return [acb(rr[q, 0], ri[q, 0]) for q in range(Nq)]
        return [acb(rr[q, 0]) for q in range(Nq)]

    def eval_linear_comb(vr, vi):
        return (
            matvec_split(P_m, vr, vi),
            matvec_split(d1_m, vr, vi),
            matvec_split(d2_m, vr, vi),
            matvec_split(d3_m, vr, vi),
        )

    def mul1_v(P, P1, P2, P3):
        A = [None]*Nq; A1 = [None]*Nq; A2 = [None]*Nq; A3 = [None]*Nq
        for q in range(Nq):
            s = acb(arb(1) - r2_list[q])
            A[q] = s * P[q]
            A1[q] = s * P1[q] - P[q]
            A2[q] = s * P2[q] - acb(arb(2)) * P1[q]
            A3[q] = s * P3[q] - acb(arb(3)) * P2[q]
        return A, A1, A2, A3

    def mul2_v(P, P1, P2, P3):
        A = [None]*Nq; A1 = [None]*Nq; A2 = [None]*Nq; A3 = [None]*Nq
        for q in range(Nq):
            s = arb(1) - r2_list[q]
            s_c = acb(s); s2_c = acb(s * s)
            A[q] = s2_c * P[q]
            A1[q] = s2_c * P1[q] - acb(arb(2) * s) * P[q]
            A2[q] = s2_c * P2[q] - acb(arb(4) * s) * P1[q] + acb(arb(2)) * P[q]
            A3[q] = s2_c * P3[q] - acb(arb(6) * s) * P2[q] + acb(arb(6)) * P1[q]
        return A, A1, A2, A3

    def make_field(A, A1, A2, nu, scale_acb=None, need_or=True):
        u = [None]*Nq; du = [None]*Nq; lap = [None]*Nq
        u_or = [None]*Nq if need_or else [acb(0)]*Nq
        for q in range(Nq):
            rq = r_list[q]; r2q = r2_list[q]
            r_nu = arb(1) if nu <= 0 else (rq ** nu)
            r_num1 = arb(1) if nu <= 1 else (rq ** (nu - 1))
            aq, a1q, a2q = A[q], A1[q], A2[q]
            if scale_acb is not None:
                aq = scale_acb * aq; a1q = scale_acb * a1q; a2q = scale_acb * a2q
            u[q] = acb(r_nu) * aq
            if nu == 0:
                du[q] = acb(arb(2) * rq) * a1q
            else:
                du[q] = acb(r_num1) * (acb(arb(nu)) * aq + acb(arb(2) * r2q) * a1q)
            lap[q] = acb(r_nu) * (acb(arb(4 * (nu + 1))) * a1q + acb(arb(4) * r2q) * a2q - acb(kap2) * aq)
            if need_or and nu >= 1:
                u_or[q] = acb(r_num1) * aq
        return u, du, lap, u_or

    z0 = [acb(0)] * Nq
    i_u = acb(arb(0), arb(1))

    if k == 0 and m == 0:
        P, P1, P2, P3 = eval_linear_comb(coeffs_re[:N_r], coeffs_im[:N_r])
        A, A1, A2, _ = mul1_v(P, P1, P2, P3)
        uz, duz, lz, uz_or = make_field(A, A1, A2, 0, need_or=False)
        up = um = dup = dum = lp = lm = up_or = um_or = z0
    elif k == 0 and m > 0:
        P, P1, P2, P3 = eval_linear_comb(coeffs_re[:N_r], coeffs_im[:N_r])
        A, A1, A2, _ = mul1_v(P, P1, P2, P3)
        uz, duz, lz, uz_or = make_field(A, A1, A2, m, need_or=True)
        Q, Q1, Q2, Q3 = eval_linear_comb(coeffs_re[N_r:2*N_r], coeffs_im[N_r:2*N_r])
        B, B1, B2, B3 = mul2_v(Q, Q1, Q2, Q3)
        Ap = [acb(arb(-2)) * B1[q] for q in range(Nq)]
        Ap1 = [acb(arb(-2)) * B2[q] for q in range(Nq)]
        Ap2 = [acb(arb(-2)) * B3[q] for q in range(Nq)]
        Am = [acb(arb(2)) * (acb(arb(m)) * B[q] + acb(r2_list[q]) * B1[q]) for q in range(Nq)]
        Am1 = [acb(arb(2)) * (acb(arb(m + 1)) * B1[q] + acb(r2_list[q]) * B2[q]) for q in range(Nq)]
        Am2 = [acb(arb(2)) * (acb(arb(m + 2)) * B2[q] + acb(r2_list[q]) * B3[q]) for q in range(Nq)]
        up, dup, lp, up_or = make_field(Ap, Ap1, Ap2, m + 1, need_or=True)
        um, dum, lm, um_or = make_field(Am, Am1, Am2, m - 1, need_or=True)
    elif m == 0 and k > 0:
        P, P1, P2, P3 = eval_linear_comb(coeffs_re[:N_r], coeffs_im[:N_r])
        if s_ref < 0:
            A, A1, A2, _ = mul1_v(P, P1, P2, P3)
            up, dup, lp, up_or = make_field(A, A1, A2, 1, scale_acb=i_u, need_or=True)
            um = [-v for v in up]; dum = [-v for v in dup]; lm = [-v for v in lp]; um_or = [-v for v in up_or]
            uz = duz = lz = uz_or = z0
        else:
            B, B1, B2, B3 = mul2_v(P, P1, P2, P3)
            up, dup, lp, up_or = make_field(B, B1, B2, 1, need_or=True)
            um, dum, lm, um_or = up, dup, lp, up_or
            Az = [B[q] + acb(r2_list[q]) * B1[q] for q in range(Nq)]
            Az1 = [acb(arb(2)) * B1[q] + acb(r2_list[q]) * B2[q] for q in range(Nq)]
            Az2 = [acb(arb(3)) * B2[q] + acb(r2_list[q]) * B3[q] for q in range(Nq)]
            fac_z = acb(arb(0), arb(2) / kap)
            uz, duz, lz, uz_or = make_field(Az, Az1, Az2, 0, scale_acb=fac_z, need_or=False)
    else:
        vr_p = np.zeros(N_r); vi_p = np.zeros(N_r)
        vr_m = np.zeros(N_r); vi_m = np.zeros(N_r)
        for j in range(1, N_r):
            vr_p[j] = coeffs_re[2 * j - 1]; vi_p[j] = coeffs_im[2 * j - 1]
            vr_m[j] = coeffs_re[2 * j];     vi_m[j] = coeffs_im[2 * j]
        c0_p_r = arb(float(coeffs_re[0])); c0_p_i = arb(float(coeffs_im[0]))
        c0_m_r = -c0_p_r; c0_m_i = -c0_p_i
        for j in range(1, N_r):
            c0_p_r = c0_p_r - arb(float(coeffs_re[2 * j - 1]))
            c0_p_i = c0_p_i - arb(float(coeffs_im[2 * j - 1]))
            c0_m_r = c0_m_r - arb(float(coeffs_re[2 * j]))
            c0_m_i = c0_m_i - arb(float(coeffs_im[2 * j]))
        nc = P_m.ncols()
        def eval_with_c0(c0r, c0i, vr, vi):
            crm = arb_mat(nc, 1); cim = arb_mat(nc, 1)
            crm[0, 0] = c0r; cim[0, 0] = c0i
            for j in range(1, N_r):
                if vr[j] != 0.0: crm[j, 0] = arb(float(vr[j]))
                if vi[j] != 0.0: cim[j, 0] = arb(float(vi[j]))
            out = []
            for M in (P_m, d1_m, d2_m, d3_m):
                rr = M * crm; ri = M * cim
                out.append([acb(rr[q, 0], ri[q, 0]) for q in range(Nq)])
            return out
        Pp, Pp1, Pp2, Pp3 = eval_with_c0(c0_p_r, c0_p_i, vr_p, vi_p)
        Pm, Pm1, Pm2, Pm3 = eval_with_c0(c0_m_r, c0_m_i, vr_m, vi_m)
        Ap, Ap1, Ap2, Ap3 = mul1_v(Pp, Pp1, Pp2, Pp3)
        Am, Am1, Am2, Am3 = mul1_v(Pm, Pm1, Pm2, Pm3)
        Az = [acb(arb(m + 1)) * Ap[q] + acb(r2_list[q]) * Ap1[q] + Am1[q] for q in range(Nq)]
        Az1 = [acb(arb(m + 2)) * Ap1[q] + acb(r2_list[q]) * Ap2[q] + Am2[q] for q in range(Nq)]
        Az2 = [acb(arb(m + 3)) * Ap2[q] + acb(r2_list[q]) * Ap3[q] + Am3[q] for q in range(Nq)]
        fac_z = acb(arb(0), arb(1) / kap)
        up, dup, lp, up_or = make_field(Ap, Ap1, Ap2, m + 1, need_or=True)
        um, dum, lm, um_or = make_field(Am, Am1, Am2, m - 1, need_or=True)
        uz, duz, lz, uz_or = make_field(Az, Az1, Az2, m, scale_acb=fac_z, need_or=True)

    return {
        "up": up, "um": um, "uz": uz,
        "dup": dup, "dum": dum, "duz": duz,
        "lap_p": lp, "lap_m": lm, "lap_z": lz,
        "up_over_r": up_or, "um_over_r": um_or, "uz_over_r": uz_or,
    }


if __name__ == "__main__":
    print("=== Local Self-Test: pipe_poly_basis.py (266-bit Arb) ===")
    if HAS_FLINT:
        c4_sq, j01 = compute_cylindrical_C4_sq_arb(39, 16, N_sub=4096)
        print(f"  1. 266-bit Arb j_{{0,1}} = [{arb_to_f64_iv(j01)[0]:.16f}, {arb_to_f64_iv(j01)[1]:.16f}]")
        print(f"  2. 266-bit Arb C4^2 (alpha=39/16) = [{arb_to_f64_iv(c4_sq)[0]:.16f}, {arb_to_f64_iv(c4_sq)[1]:.16f}]")

        # Verify EXACT V_G membership (r=1 BC == 0, div == 0, r=0 pole regular) for all 4 (m, k) cases!
        alpha_a = arb(39) / arb(16)
        r_chk = [arb(1), arb(1) / arb(2), arb(1) / arb(100), arb(0)]
        rng = np.random.default_rng(42)
        for (m, k, nb) in [(0, 0, 5), (3, 0, 10), (0, 1, 5), (0, 2, 5), (3, 1, 9)]:
            cr = rng.standard_normal(nb)
            ci = np.zeros(nb) if k == 0 else rng.standard_normal(nb)
            ev = eval_exact_poly_field_mk_arb(m, k, alpha_a, cr, ci, r_chk)
            # Check r=1 BC (q=0)
            bc_err = max(float(abs(ev["up"][0]).upper()), float(abs(ev["um"][0]).upper()), float(abs(ev["uz"][0]).upper()))
            # Check exact div at q=1 (r=1/2) and q=2 (r=1/100)!
            kap = arb(k) * alpha_a
            max_div = 0.0
            for q in (1, 2):
                div_val = (
                    (arb(1) / arb(2)) * (ev["dup"][q] + acb(arb(m + 1)) * ev["up_over_r"][q])
                    + (arb(1) / arb(2)) * (ev["dum"][q] - acb(arb(m - 1)) * ev["um_over_r"][q])
                    + acb(arb(0), kap) * ev["uz"][q]
                )
                max_div = max(max_div, float(abs(div_val).upper()))
            print(f"  3. Exact V_G check (m={m}, k={k}): |u(r=1)| <= {bc_err:.2e}, |div u| <= {max_div:.2e}")
            require_cond(bc_err < 1e-70 and max_div < 1e-70, f"Exact V_G check failed: bc={bc_err}, div={max_div}")

        # Verify 266-bit Arb Q_up(m, k) on (0,0), (3,1)
        for (m, k) in [(0, 0), (3, 1)]:
            res = build_cyl_stokes_trial_and_Q_up(m, k, 2.4375, N_g=16, N_tr=18, use_arb=True)
            max_w = float(np.max(res["Q_hi"] - res["Q_lo"]))
            print(f"  4. 266-bit Arb Q_up(m={m}, k={k}, 48x48): max width = {max_w:.3e}, lam_lb_lo = {res['lam_lb_lo']:.6f}")
            require_cond(max_w < 1e-13, f"Q_up width too large: {max_w}")
        print("ALL pipe_poly_basis.py 266-bit Arb self-tests PASSED!")
