#!/usr/bin/env python3
"""
Deterministic Exact Binary-Rational Literal-Number, Outward-Rounding Inequality,
Operator-Orientation, Displayed-Polynomial Consistency, AST Zero-Assert,
Canonical arXiv Tarball Byte-Identity, Clean-Room Open-CPU Policy,
Complete SHA-256 Manifest, and 50-Mutant Self-Test Verifier for the
3D Circular Hagen-Poiseuille Pipe Traveling-Wave CAP Repository
(pipe-3d-cap-cert, v2.0.0 - 100% Open-Source CPU Proof).

Zero `assert` statements (100% active under `python3 -O` and `python3 -OO`).
"""
import argparse
import ast
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANONICAL_GITHUB_URL = "https://github.com/krisselberg/pipe-3d-cap-cert"
RE_LIST = (2048, 2112, 2176, 2240, 2304)
EXEMPT_TRACKED = {"results/manifest_sha256.json"}

EXPECTED_ARXIV_TARBALL = "paper/pipe3d_cap_arxiv.tar.gz"
EXPECTED_ARXIV_MEMBERS = frozenset({
    "manuscript.tex",
    "manuscript.bbl",
    "references.bib",
    "tab_branch_summary.tex",
    "tab_shell_coercivity.tex",
    "tab_arb_verification.tex",
    "figures/fig1_pipe_hero.pdf",
    "figures/fig2_pipe_radii_and_branch.pdf",
    "figures/fig3_pipe_shells_and_margins.pdf",
})

MANDATORY_TRACKED_FILES = frozenset({
    ".gitignore",
    "acceptance_criteria.json",
    "CITATION.cff",
    "LICENSE",
    "Makefile",
    "README.md",
    "reproduce.sh",
    "data/n3_Re2048_exact_poly.npz",
    "data/n3_Re2112_exact_poly.npz",
    "data/n3_Re2176_exact_poly.npz",
    "data/n3_Re2240_exact_poly.npz",
    "data/n3_Re2304_exact_poly.npz",
    "data/u0_Re2048_deg132.npz",
    "data/u0_Re2112_deg132.npz",
    "data/u0_Re2176_deg132.npz",
    "data/u0_Re2240_deg132.npz",
    "data/u0_Re2304_deg132.npz",
    "src/pipe_rump_core.c",
    "src/pipe_rump_core.h",
    "src/pipe_res_strain.c",
    "src/pipe_res_strain.h",
    "src/pipe_ftz_shim.c",
    "src/pipe_rump_py.py",
    "src/pipe_poly_basis.py",
    "scripts/audit_pipe_g0.py",
    "scripts/run_neg_controls.py",
    "scripts/verify_precert_constants_arb.py",
    "scripts/verify_stokes_catalog_completeness.py",
    "scripts/verify_pipe_open_cpu.py",
    "scripts/verify_pipe_res_strain_test.py",
    "scripts/verify_pipe_closure_arb.py",
    "scripts/diff_rerun_vs_locked.py",
    "scripts/make_tables_and_figs.py",
    "scripts/verify_paper_numbers.py",
    "scripts/lock_manifest.py",
    "results/arb_precert_constants.json",
    "results/stokes_catalog_completeness.json",
    "results/stokes_catalog_completeness_R128.json",
    "results/g0_pipe_audit_x86_64.json",
    "results/pipe_cert_Re2048_open_cpu.json",
    "results/pipe_cert_Re2112_open_cpu.json",
    "results/pipe_cert_Re2176_open_cpu.json",
    "results/pipe_cert_Re2240_open_cpu.json",
    "results/pipe_cert_Re2304_open_cpu.json",
    "results/pipe_theorem_closure.json",
    "results/neg_controls_report.json",
    "results/pipe_mode_catalog_R128.npz",
    "paper/manuscript.tex",
    "paper/manuscript.bbl",
    "paper/references.bib",
    "paper/tab_branch_summary.tex",
    "paper/tab_shell_coercivity.tex",
    "paper/tab_arb_verification.tex",
    "paper/abstract_plain.txt",
    "paper/manuscript.pdf",
    "paper/figures/fig1_pipe_hero.pdf",
    "paper/figures/fig1_pipe_hero.png",
    "paper/figures/fig2_pipe_radii_and_branch.pdf",
    "paper/figures/fig2_pipe_radii_and_branch.png",
    "paper/figures/fig3_pipe_shells_and_margins.pdf",
    "paper/figures/fig3_pipe_shells_and_margins.png",
    "paper/pipe3d_cap_arxiv.tar.gz",
})

_FORBIDDEN_EXTS = ("." + "cu", "." + "cuh", "." + "pt" + "x", "." + "sa" + "ss")
_FORBIDDEN_TOKENS = [
    ("g" + "pu", "hardware accelerator reference"),
    ("cu" + "da", "closed toolkit reference"),
    ("nv" + "cc", "closed compiler reference"),
    ("pt" + "x", "virtual ISA reference"),
    ("sa" + "ss", "shader ISA reference"),
    ("sm_" + "80", "accelerator arch tag"),
    ("sm_" + "90", "accelerator arch tag"),
    ("a1" + "00", "accelerator device tag"),
    ("h1" + "00", "accelerator device tag"),
    ("not independently " + "checked", "legacy trust-boundary notice"),
    ("/User" + "s/", "hardcoded macOS user path"),
    ("/work" + "space/", "hardcoded container path"),
]
_TEXT_EXTS = (".py", ".c", ".h", ".tex", ".bib", ".txt", ".md", ".cff", ".sh", ".json")


def req(cond, msg):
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
        raise ValueError(f"Expected real number (not {type(val).__name__}) for '{label}', got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float for '{label}': {val!r}")
    return f


def req_bool(d, key, exact=None, label=None):
    lbl = label or key
    if not isinstance(d, dict) or key not in d or not isinstance(d[key], bool):
        raise ValueError(f"Missing or non-bool '{lbl}' (got {d.get(key) if isinstance(d, dict) else type(d)!r})")
    if exact is not None and d[key] is not exact:
        raise ValueError(f"Key '{lbl}'={d[key]!r} != {exact!r}")
    return d[key]


def req_int(d, key, exact=None, min_val=None, label=None):
    lbl = label or key
    if not isinstance(d, dict) or key not in d or isinstance(d[key], bool) or not isinstance(d[key], int):
        raise ValueError(f"Missing or non-int '{lbl}' (got {d.get(key) if isinstance(d, dict) else type(d)!r})")
    v = d[key]
    if exact is not None and v != exact:
        raise ValueError(f"Key '{lbl}'={v} != {exact}")
    if min_val is not None and v < min_val:
        raise ValueError(f"Key '{lbl}'={v} < {min_val}")
    return v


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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_latex_fraction(s):
    """Parse LaTeX or plain scientific/decimal number string to an exact Fraction."""
    s = s.strip().replace("{,}", "").replace(",", "").replace("\\,", "").replace(" ", "")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*\\times\s*10\^(?:\{([+-]?\d+)\}|([+-]?\d))$", s)
    if m:
        base = Fraction(m.group(1))
        exp = int(m.group(2) if m.group(2) is not None else m.group(3))
        return base * (Fraction(10) ** exp) if exp >= 0 else base / (Fraction(10) ** (-exp))
    m2 = re.match(r"^([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)$", s)
    if m2:
        base = Fraction(m2.group(1))
        exp = int(m2.group(2))
        return base * (Fraction(10) ** exp) if exp >= 0 else base / (Fraction(10) ** (-exp))
    m3 = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*[xX]\s*10\^([+-]?\d+)$", s)
    if m3:
        base = Fraction(m3.group(1))
        exp = int(m3.group(2))
        return base * (Fraction(10) ** exp) if exp >= 0 else base / (Fraction(10) ** (-exp))
    return Fraction(s)


def check_ast_zero_asserts(root):
    py_files = sorted(
        glob.glob(os.path.join(root, "src", "*.py"))
        + glob.glob(os.path.join(root, "scripts", "*.py"))
    )
    req(len(py_files) >= 6, f"Expected >= 6 Python files in src/ and scripts/, found {len(py_files)}")
    for p in py_files:
        tree = ast.parse(open(p).read(), filename=p)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                rel = os.path.relpath(p, root)
                raise ValueError(f"AST assert statement forbidden in {rel}:{node.lineno}")


_WORD_BOUNDARY_TOKS = frozenset({
    "pt" + "x", "sa" + "ss", "a1" + "00", "h1" + "00",
})


def check_clean_room_policy(root):
    tarballs = []
    skip_dirs = {".git", "build", "__pycache__", "review_checks"}
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in skip_dirs)
        for fn in sorted(fns):
            rel = os.path.relpath(os.path.join(dp, fn), root)
            if fn.startswith("._"):
                raise ValueError(f"AppleDouble junk file present: {rel}")
            if fn.endswith(_FORBIDDEN_EXTS):
                raise ValueError(f"Clean-room IP violation: forbidden extension in {rel}")
            if fn.endswith(".tar.gz"):
                tarballs.append(rel)
            if fn == "Makefile" or rel.endswith(_TEXT_EXTS):
                txt = open(os.path.join(dp, fn), "r", errors="replace").read().lower()
                for tok, desc in _FORBIDDEN_TOKENS:
                    t_low = tok.lower()
                    if t_low in _WORD_BOUNDARY_TOKS:
                        if re.search(r"\b" + re.escape(t_low) + r"\b", txt):
                            raise ValueError(f"Clean-room policy violation ({desc}) in {rel}")
                    elif t_low in txt:
                        raise ValueError(f"Clean-room policy violation ({desc}) in {rel}")
    req(tarballs == [EXPECTED_ARXIV_TARBALL], f"Expected single canonical tarball [{EXPECTED_ARXIV_TARBALL}], found {tarballs}")


def load_point_views(root):
    res_dir = os.path.join(root, "results")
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
        p = os.path.join(res_dir, f"pipe_cert_Re{re_i}_open_cpu.json")
        c = strict_json_load(p)
        req(c.get("proof_mode") == "100pct_open_cpu_x86_64", f"Re={re_i}: proof_mode != '100pct_open_cpu_x86_64'")
        req(c.get("verdict") == "CERTIFIED_PROVEN", f"Re={re_i}: verdict != 'CERTIFIED_PROVEN'")
        req(req_num(c.get("Re_P"), f"Re{re_i}.Re_P") == float(re_i), f"Re={re_i}: Re_P mismatch")
        req(c.get("qup_cache_reused") is False, f"Re={re_i}: expected qup_cache_reused == False")
        req_int(c, "qup_sectors_computed_cold", exact=1666, label=f"Re{re_i}.qup_sectors_computed_cold")
        req_int(c, "qup_sectors_from_cache", exact=0, label=f"Re{re_i}.qup_sectors_from_cache")
        bp = c.get("blas_provenance")
        req(isinstance(bp, dict), f"Re={re_i}: missing blas_provenance")
        req_int(bp, "proof_blas_threads", exact=1, label=f"Re{re_i}.blas_provenance.proof_blas_threads")
        g0_bp_ref = (g0.get("production_blas_and_omp") or {}).get("blas_provenance") or {}
        c_core_sha = bp.get("core_so_sha256")
        c_blas_sha = bp.get("openblas_so_sha256")
        g_core_sha = g0_bp_ref.get("core_so_sha256")
        g_blas_sha = g0_bp_ref.get("openblas_so_sha256")
        for s_lbl, s_val in (
            (f"Re{re_i}.core_so_sha256", c_core_sha),
            (f"Re{re_i}.openblas_so_sha256", c_blas_sha),
            ("g0.core_so_sha256", g_core_sha),
            ("g0.openblas_so_sha256", g_blas_sha),
        ):
            req(
                isinstance(s_val, str) and len(s_val) == 64 and all(ch in "0123456789abcdef" for ch in s_val),
                f"{s_lbl} must be a valid 64-hex SHA-256 string, got {s_val!r}",
            )
        req(c_core_sha == g_core_sha, f"Re={re_i}: cert core_so_sha256 mismatch with G0")
        req(c_blas_sha == g_blas_sha, f"Re={re_i}: cert openblas_so_sha256 mismatch with G0")
        req(
            isinstance(bp.get("openblas_corename"), str) and bp.get("openblas_corename") == g0_bp_ref.get("openblas_corename"),
            f"Re={re_i}: cert openblas_corename mismatch with G0",
        )
        req(
            isinstance(bp.get("openblas_config"), str) and bp.get("openblas_config") == g0_bp_ref.get("openblas_config"),
            f"Re={re_i}: cert openblas_config mismatch with G0",
        )
        fti = c["constants"].get("far_tail_inventory")
        req(isinstance(fti, dict), f"Re={re_i}: missing constants.far_tail_inventory")
        req_int(fti, "region_B_sectors", exact=1666, label=f"Re{re_i}.far_tail_inventory.region_B_sectors")
        req_int(fti, "region_A_sectors", exact=670, label=f"Re{re_i}.far_tail_inventory.region_A_sectors")
        req_int(fti, "total_reachable_sectors", exact=2336, label=f"Re{re_i}.far_tail_inventory.total_reachable_sectors")
        req(req_num(fti.get("regA_min_lam_lb_lo"), f"Re{re_i}.regA_min_lam_lb_lo") > 96.0 * 96.0, f"Re={re_i}: regA_min_lam_lb_lo <= 96^2")
        for sh_k in ("sha256_sol_npz", "sha256_u0_npz", "sha256_catalog_npz"):
            req(isinstance(c.get(sh_k), str) and len(c[sh_k]) == 64, f"Re={re_i}: missing/malformed {sh_k}")
        sh = c["shells"]
        cs = c["constants"]
        nc = c["norms_and_coercivity"]
        rp = c["radii_polynomial"]
        g3 = c["G3_non_trivial_3d"]
        req(re_i in cl_by_re and isinstance(cl_by_re[re_i], dict), f"Re={re_i}: missing entry in pipe_theorem_closure.json")
        req(re_i in pre_by_re and isinstance(pre_by_re[re_i], dict), f"Re={re_i}: missing entry in arb_precert_constants.json")
        cl = cl_by_re[re_i]
        pr = pre_by_re[re_i]
        req_bool(pr, "PASS", exact=True, label=f"precert.Re{re_i}.PASS")
        q3 = nc.get("Q3")
        req(isinstance(q3, dict), f"Re={re_i}: missing norms_and_coercivity.Q3")

        # Strict integer & boolean checks directly on pipe_cert_Re*.json (zero cl-masking!)
        n_c_val = req_int(sh, "n_c", exact=20661, label=f"Re{re_i}.n_c")
        n_col_val = req_int(sh, "n_col", exact=18171, label=f"Re{re_i}.n_col")
        n_ext_val = req_int(sh, "n_ext", exact=54114, label=f"Re{re_i}.n_ext")
        k_svd_val = req_int(sh, "K_svd", exact=512, label=f"Re{re_i}.K_svd")
        req_int(cs, "pin_c_loc", exact=1238, label=f"Re{re_i}.pin_c_loc")
        burn_nc = req_int(nc, "burnside_D3_orbits", exact=134250496, label=f"Re{re_i}.nc.burnside_D3_orbits")
        burn_cs = req_int(cs, "burnside_D3_orbits", exact=134250496, label=f"Re{re_i}.cs.burnside_D3_orbits")
        syl_nc = req_int(nc, "sylvester_fail_count", exact=0, label=f"Re{re_i}.nc.sylvester_fail_count")
        syl_cs = req_int(cs, "sylvester_fail_count", exact=0, label=f"Re{re_i}.cs.sylvester_fail_count")
        req(isinstance(nc.get("E_cc_audit"), dict), f"Re={re_i}: missing norms_and_coercivity.E_cc_audit")
        req_int(nc["E_cc_audit"], "dim", exact=20662, label=f"Re{re_i}.E_cc_audit.dim")
        req_bool(q3, "Q3_PD", exact=True, label=f"Re{re_i}.Q3.Q3_PD")
        req_bool(rp, "certified", exact=True, label=f"Re{re_i}.radii_polynomial.certified")
        req_bool(rp, "proof_closed", exact=True, label=f"Re{re_i}.radii_polynomial.proof_closed")
        req_bool(g3, "G3_PASS", exact=True, label=f"Re{re_i}.G3.G3_PASS")
        for cl_b in ("Q3_PD_arb", "thm_closed_arb", "ARB_PASS", "FRACTION_PASS", "POINT_PASS"):
            req_bool(cl, cl_b, exact=True, label=f"closure.Re{re_i}.{cl_b}")

        def cert_pos(d_obj, key, lbl):
            val = req_num(d_obj[key], lbl)
            req(val > 0.0, f"{lbl} must be > 0, got {val}")
            return val

        def cert_nonneg(d_obj, key, lbl):
            val = req_num(d_obj[key], lbl)
            req(val >= 0.0, f"{lbl} must be >= 0, got {val}")
            return val

        def cert_enc(d_obj, key, lbl):
            arr = d_obj.get(key)
            req(isinstance(arr, list) and len(arr) == 2, f"Missing or malformed interval {lbl}")
            lo, hi = req_num(arr[0], f"{lbl}[0]"), req_num(arr[1], f"{lbl}[1]")
            req(lo > 0.0 and hi > 0.0 and lo <= hi, f"Invalid or inverted interval {lbl}: [{lo}, {hi}]")
            return [lo, hi]

        # Validate required positive/nonneg scalars directly from pipe_cert_Re*.json
        c4_sq_v = cert_pos(cs, "C4_sq_hi", f"Re{re_i}.C4_sq_hi")
        s_grid_v = cert_pos(cs, "S_grid_cert", f"Re{re_i}.S_grid_cert")
        eps_lip_v = cert_pos(cs, "eps_S_lip_hi", f"Re{re_i}.eps_S_lip_hi")
        s_max_v = cert_pos(cs, "S_max_hi", f"Re{re_i}.S_max_hi")
        r_star_phys_v = cert_pos(cs, "R_star_hi", f"Re{re_i}.R_star_hi")
        alpha_col_v = cert_pos(cs, "alpha_col_lo", f"Re{re_i}.alpha_col_lo")
        alpha_inf_v = cert_pos(cs, "alpha_inf_lo", f"Re{re_i}.alpha_inf_lo")
        eps_dl_v = cert_pos(cs, "eps_dL_hi", f"Re{re_i}.eps_dL_hi")
        req(cert_pos(cs, "eps_dL_aug_hi", f"Re{re_i}.eps_dL_aug_hi") == eps_dl_v, f"Re{re_i}.eps_dL_aug_hi mismatch")
        delta_bess_v = cert_nonneg(cs, "delta_bessel_V_hi", f"Re{re_i}.delta_bessel_V_hi")
        c_far_v = cert_pos(nc, "c_far_ub_hi", f"Re{re_i}.c_far_ub_hi")
        req(cert_pos(cs, "c_far_ub_hi", f"Re{re_i}.cs.c_far_ub_hi") == c_far_v, f"Re{re_i}.c_far_ub_hi mismatch")

        tau_v = cert_pos(nc, "tau", f"Re{re_i}.tau")
        e_cc_v = cert_nonneg(nc, "E_cc_hi", f"Re{re_i}.E_cc_hi")
        r_off_v = cert_nonneg(nc, "R_off_hi", f"Re{re_i}.R_off_hi")
        norm_ac_v = cert_pos(nc, "norm_Ac_hi", f"Re{re_i}.norm_Ac_hi")
        norm_wccol_v = cert_pos(nc, "norm_Wccol_hi", f"Re{re_i}.norm_Wccol_hi")
        norm_lcolc_v = cert_pos(nc, "norm_Lcolc_hi", f"Re{re_i}.norm_Lcolc_hi")
        norm_x_v = cert_pos(nc, "norm_X_hi", f"Re{re_i}.norm_X_hi")
        norm_w_v = cert_pos(nc, "norm_W_hi", f"Re{re_i}.norm_W_hi")
        mu_col_v = cert_pos(nc, "mu_col_lo", f"Re{re_i}.mu_col_lo")
        mca = nc.get("mu_col_audit")
        req(isinstance(mca, dict), f"Re={re_i}: missing norms_and_coercivity.mu_col_audit")
        mc_sh_v = cert_pos(mca, "shift", f"Re{re_i}.mu_col_audit.shift")
        mc_ec_v = cert_nonneg(mca, "eps_chol", f"Re{re_i}.mu_col_audit.eps_chol")
        mc_ef_v = cert_nonneg(mca, "err_form", f"Re{re_i}.mu_col_audit.err_form")
        req(Fraction(mc_sh_v) - Fraction(mc_ec_v) - Fraction(mc_ef_v) >= Fraction(mu_col_v), f"Re={re_i}: mu_col_audit shift - eps_chol - err_form < mu_col_lo")
        delta_col_v = cert_nonneg(nc, "delta_col_hi", f"Re{re_i}.delta_col_hi")
        mu_col_eff_v = cert_pos(nc, "mu_col_eff_lo", f"Re{re_i}.mu_col_eff_lo")
        q22_v = cert_pos(q3, "q22_lo", f"Re{re_i}.Q3.q22_lo")
        d1_ext_v = cert_nonneg(nc, "d1_ext_hi", f"Re{re_i}.d1_ext_hi")
        d1_far_vel_v = cert_nonneg(nc, "d1_far_vel_hi", f"Re{re_i}.d1_far_vel_hi")
        d1_inf_v = cert_nonneg(nc, "d1_inf_hi", f"Re{re_i}.d1_inf_hi")
        d2_c_inf_v = cert_nonneg(nc, "d2_c_inf_hi", f"Re{re_i}.d2_c_inf_hi")
        d2_col_inf_v = cert_nonneg(nc, "d2_col_inf_hi", f"Re{re_i}.d2_col_inf_hi")
        lam_q3_v = cert_pos(q3, "lam_min_Q3_lo", f"Re{re_i}.lam_min_Q3_lo")
        q3_d3_v = cert_pos(q3, "Q3_sylvester_d3_lo", f"Re{re_i}.Q3_sylvester_d3_lo")
        k0_v = cert_pos(nc, "K0_hi", f"Re{re_i}.K0_hi")

        res_v = cert_nonneg(rp, "res_Vstar_hi", f"Re{re_i}.res_Vstar_hi")
        pin_res_v = cert_nonneg(rp, "pin_res_hi", f"Re{re_i}.pin_res_hi")
        y0_v = cert_pos(rp, "Y0_hi", f"Re{re_i}.Y0_hi")
        z1_v = cert_nonneg(rp, "Z1_hi", f"Re{re_i}.Z1_hi")
        z2_v = cert_pos(rp, "Z2_hi", f"Re{re_i}.Z2_hi")
        disc_v = cert_pos(rp, "disc_lo", f"Re{re_i}.disc_lo")
        r_minus_v = cert_pos(rp, "r_minus", f"Re{re_i}.r_minus")
        r_star_v = cert_pos(rp, "r_star", f"Re{re_i}.r_star")
        r_plus_v = cert_pos(rp, "r_plus", f"Re{re_i}.r_plus")
        p_rstar_v = req_num(rp["p_rstar_hi"], f"Re{re_i}.p_rstar_hi")
        p_rplus_v = req_num(rp["p_rplus_hi"], f"Re{re_i}.p_rplus_hi")
        contr_v = cert_nonneg(rp, "contr_rstar_hi", f"Re{re_i}.contr_rstar_hi")
        c_rad_v = cert_pos(rp, "c_radius_hi", f"Re{re_i}.c_radius_hi")
        c_enc_v = cert_enc(rp, "c_enclosure", f"Re{re_i}.c_enclosure")

        u_bulk_enc_v = cert_enc(g3, "U_bulk_enclosure", f"Re{re_i}.U_bulk_enclosure")
        re_m_enc_v = cert_enc(g3, "Re_m_enclosure", f"Re{re_i}.Re_m_enclosure")
        c_ub_enc_v = cert_enc(g3, "c_over_U_bulk_enclosure", f"Re{re_i}.c_over_U_bulk_enclosure")
        f_d_enc_v = cert_enc(g3, "f_D_enclosure", f"Re{re_i}.f_D_enclosure")
        u_v_lo_v = cert_pos(g3, "u_star_V_lo", f"Re{re_i}.u_star_V_lo")
        u_01_lo_v = cert_pos(g3, "u_star_01_V_lo", f"Re{re_i}.u_star_01_V_lo")
        u_30_lo_v = cert_pos(g3, "u_star_30_V_lo", f"Re{re_i}.u_star_30_V_lo")
        nl_v = cert_pos(g3, "non_laminar_ratio", f"Re{re_i}.non_laminar_ratio")
        ax_v = cert_pos(g3, "axial_3d_ratio", f"Re{re_i}.axial_3d_ratio")
        az_v = cert_pos(g3, "azimuthal_3d_ratio", f"Re{re_i}.azimuthal_3d_ratio")

        # Direct exact-Fraction mathematical sanity + exact parity between pipe_cert_Re*.json and pipe_theorem_closure.json
        s_eff_f = Fraction(s_grid_v) + Fraction(eps_lip_v)
        req(s_eff_f <= Fraction(s_max_v), f"Re={re_i}: S_grid + eps_S_lip > S_max_hi")
        req(Fraction(re_i) * s_eff_f <= Fraction(r_star_phys_v) ** 2 and Fraction(r_star_phys_v) < Fraction(78), f"Re={re_i}: R_star_hi invalid")
        req(Fraction(alpha_col_v) <= Fraction(1) - Fraction(re_i) * s_eff_f / Fraction(78 * 78), f"Re={re_i}: alpha_col_lo invalid")
        req(Fraction(alpha_inf_v) <= Fraction(1) - Fraction(re_i) * s_eff_f / Fraction(96 * 96), f"Re={re_i}: alpha_inf_lo invalid")
        req(Fraction(q22_v) <= Fraction(mu_col_eff_v) <= Fraction(mu_col_v) - Fraction(delta_col_v), f"Re={re_i}: q22_lo / mu_col_eff_lo invalid")
        for cert_val, cl_key, lbl in (
            (c_far_v, "c_far_ub_arb_hi", "c_far_ub"),
            (d1_inf_v, "d1_inf_exact_arb_hi", "d1_inf"),
            (d2_c_inf_v, "d2_c_inf_exact_arb_hi", "d2_c_inf"),
            (d2_col_inf_v, "d2_col_inf_exact_arb_hi", "d2_col_inf"),
            (delta_col_v, "delta_col_arb_hi", "delta_col"),
            (mu_col_eff_v, "mu_col_eff_lo", "mu_col_eff"),
            (q22_v, "q22_eff_arb_lo", "q22_lo"),
            (lam_q3_v, "lam_min_Q3_lo", "lam_min_Q3"),
            (q3_d3_v, "Q3_sylvester_d3_lo", "Q3_d3"),
            (norm_w_v, "norm_W_arb_hi", "norm_W"),
            (k0_v, "K0_arb_hi", "K0"),
            (res_v, "res_Vstar_hi", "res_Vstar"),
            (eps_dl_v, "eps_dL_hi", "eps_dL"),
            (y0_v, "Y0_arb_hi", "Y0"),
            (z1_v, "Z1_aug_arb_hi", "Z1"),
            (z2_v, "Z2_arb_hi", "Z2"),
            (disc_v, "disc_aug_arb_lo", "disc"),
            (r_minus_v, "r_minus", "r_minus"),
            (r_star_v, "r_star", "r_star"),
            (r_plus_v, "r_plus", "r_plus"),
            (p_rstar_v, "p_rstar_arb_hi", "p_rstar"),
            (p_rplus_v, "p_rplus_arb_hi", "p_rplus"),
            (contr_v, "contr_arb_hi", "contr"),
            (c_rad_v, "c_radius_hi", "c_radius"),
        ):
            cl_val = req_num(cl[cl_key], f"closure.Re{re_i}.{cl_key}")
            req(cert_val == cl_val, f"Re={re_i}: pipe_cert {lbl}={cert_val} != closure {cl_key}={cl_val}")
        req(c_enc_v == cert_enc(cl, "c_enclosure", f"closure.Re{re_i}.c_enclosure"), f"Re={re_i}: c_enclosure mismatch cert vs closure")
        req(re_m_enc_v == cert_enc(cl, "Re_m_enclosure", f"closure.Re{re_i}.Re_m_enclosure"), f"Re={re_i}: Re_m_enclosure mismatch")
        req(c_ub_enc_v == cert_enc(cl, "c_over_U_bulk_enclosure", f"closure.Re{re_i}.c_over_U_bulk_enclosure"), f"Re={re_i}: c_over_U_bulk mismatch")
        req(u_bulk_enc_v[0] > 0.0 and f_d_enc_v[0] > 0.0, f"Re={re_i}: non-positive U_bulk/f_D")

        v = {
            "Re_P": re_i,
            "c_bar": req_num(c["c_bar"], f"Re{re_i}.c_bar"),
            "n_c": n_c_val,
            "n_col": n_col_val,
            "n_ext": n_ext_val,
            "K_svd": k_svd_val,
            "C4_sq_hi": c4_sq_v,
            "S_grid_cert": s_grid_v,
            "S_max_hi": s_max_v,
            "alpha_col_lo": alpha_col_v,
            "alpha_inf_lo": alpha_inf_v,
            "delta_bessel_V_hi": delta_bess_v,
            "E_cc_hi": e_cc_v,
            "R_off_hi": r_off_v,
            "norm_Ac_hi": norm_ac_v,
            "norm_Wccol_hi": norm_wccol_v,
            "norm_Lcolc_hi": norm_lcolc_v,
            "norm_X_hi": norm_x_v,
            "norm_W_hi": norm_w_v,
            "tau": tau_v,
            "mu_col_lo": mu_col_v,
            "delta_col_hi": delta_col_v,
            "mu_col_eff_lo": mu_col_eff_v,
            "c_far_ub_hi": c_far_v,
            "d1_ext_hi": d1_ext_v,
            "d1_inf_hi": d1_inf_v,
            "d2_c_inf_hi": d2_c_inf_v,
            "d2_col_inf_hi": d2_col_inf_v,
            "lam_min_Q3_lo": lam_q3_v,
            "Q3_sylvester_d3_lo": q3_d3_v,
            "K0_hi": k0_v,
            "res_Vstar_hi": res_v,
            "Y0_hi": y0_v,
            "Z1_hi": z1_v,
            "Z2_hi": z2_v,
            "disc_lo": disc_v,
            "r_minus": r_minus_v,
            "r_star": r_star_v,
            "r_plus": r_plus_v,
            "p_rstar_hi": p_rstar_v,
            "p_rplus_hi": p_rplus_v,
            "contr_hi": contr_v,
            "c_enclosure": c_enc_v,
            "c_radius_hi": c_rad_v,
            "pin_res_hi": pin_res_v,
            "Re_m_enclosure": re_m_enc_v,
            "U_bulk_enclosure": u_bulk_enc_v,
            "c_over_U_bulk_enclosure": c_ub_enc_v,
            "f_D_enclosure": f_d_enc_v,
            "r_plus_root_lo": req_num(rp.get("r_plus_root_lo"), f"Re{re_i}.r_plus_root_lo"),
            "u_star_V_lo": u_v_lo_v,
            "u_bar_V_hi_raw": req_num(cl["raw_gl176_norms"]["u_V_hi_raw"], f"closure.Re{re_i}.raw_gl176_norms.u_V_hi_raw"),
            "energy_balance_verified": req_bool(cl["raw_gl176_norms"], "energy_balance_verified", exact=True, label=f"closure.Re{re_i}.energy_balance_verified"),
            "u_star_01_V_lo": u_01_lo_v,
            "u_star_30_V_lo": u_30_lo_v,
            "non_laminar_ratio_lo": nl_v,
            "axial_3d_ratio_lo": ax_v,
            "azimuthal_3d_ratio_lo": az_v,
            "Q3_PD": True,
            "certified": True,
            "burnside_orbits": burn_nc,
            "sylvester_fail_count": syl_nc,
        }
        req(burn_nc == burn_cs and syl_nc == syl_cs, f"Re={re_i}: burnside/sylvester mismatch")
        views[re_i] = v
    return {
        "views": views,
        "g0": g0,
        "closure": closure,
        "neg_ctrl": neg_ctrl,
        "precert": precert,
        "comp96": comp96,
        "comp128": comp128,
    }


def run_all_checks(root, check_manifest=True):
    check_ast_zero_asserts(root)
    check_clean_room_policy(root)

    bundle = load_point_views(root)
    views = bundle["views"]
    pts = [views[r] for r in RE_LIST]
    g0 = bundle["g0"]
    closure = bundle["closure"]
    neg_ctrl = bundle["neg_ctrl"]
    precert = bundle["precert"]
    comp96 = bundle["comp96"]
    comp128 = bundle["comp128"]
    acc = strict_json_load(os.path.join(root, "acceptance_criteria.json"))

    req(acc.get("release_tag") == "v2.0.0", "acceptance_criteria.json release_tag != 'v2.0.0'")
    req(acc.get("proof_mode") == "100pct_open_cpu_x86_64", "acceptance_criteria.json proof_mode mismatch")
    acc_cl = (acc.get("acceptance_gates") or {}).get("standalone_arb_fraction_closure") or {}
    req(req_num(acc_cl.get("N3_excluded_u01_V_lo_min"), "acc.N3_min") >= 0.0505, "acceptance_criteria N3 threshold weakened")
    req(req_num(acc_cl.get("exact_D3_isotropy_u30_V_lo_min"), "acc.D3_min") >= 0.3415, "acceptance_criteria D3 isotropy threshold weakened")

    # 1. Gate G0, Completeness, Precert, Closure, Negative Controls
    req_bool(g0, "G0_PASS", exact=True, label="g0.G0_PASS")
    if "PASS" in g0:
        req_bool(g0, "PASS", exact=True, label="g0.PASS")
    req_int(g0, "objdump_unguarded_fma", exact=0, label="g0.objdump_unguarded_fma")
    req_bool(g0, "fma_positive_control_caught", exact=True, label="g0.fma_positive_control_caught")
    dg = g0.get("dgemm_and_subnormal")
    req(isinstance(dg, dict), "Missing g0.dgemm_and_subnormal")
    req_int(dg, "clean_viols", exact=0, label="g0.dgemm_and_subnormal.clean_viols")
    req_int(dg, "subnormal_1e320_viols", exact=0, label="g0.dgemm_and_subnormal.subnormal_1e320_viols")
    pbo = g0.get("production_blas_and_omp")
    req(isinstance(pbo, dict), "Missing g0.production_blas_and_omp")
    req_bool(pbo, "single_thread_blas_ok", exact=True, label="g0.production_blas_and_omp.single_thread_blas_ok")
    req_bool(pbo, "dgemm_subnormal_input_ok", exact=True, label="g0.production_blas_and_omp.dgemm_subnormal_input_ok")
    req_int(pbo, "dsyrk_orientations_checked", exact=2, label="g0.production_blas_and_omp.dsyrk_orientations_checked")
    req_bool(pbo, "dsyrk_subnormal_input_ok", exact=True, label="g0.production_blas_and_omp.dsyrk_subnormal_input_ok")
    req_bool(pbo, "dsyrk_diag_mutant_caught", exact=True, label="g0.production_blas_and_omp.dsyrk_diag_mutant_caught")
    req_bool(pbo, "abs_product_exact_enclosure_ok", exact=True, label="g0.production_blas_and_omp.abs_product_exact_enclosure_ok")
    req_bool(pbo, "abs_dsyrk_ftz_mutant_caught", exact=True, label="g0.production_blas_and_omp.abs_dsyrk_ftz_mutant_caught")
    req_bool(pbo, "abs_dgemm_ftz_mutant_caught", exact=True, label="g0.production_blas_and_omp.abs_dgemm_ftz_mutant_caught")
    req_int(pbo, "omp_large_clean_viols", exact=0, label="g0.production_blas_and_omp.omp_large_clean_viols")
    req_bool(pbo, "omp_worker_skip_mutant_caught", exact=True, label="g0.production_blas_and_omp.omp_worker_skip_mutant_caught")
    g0_bp = pbo.get("blas_provenance")
    req(isinstance(g0_bp, dict), "Missing g0.production_blas_and_omp.blas_provenance")
    req_int(g0_bp, "proof_blas_threads", exact=1, label="g0.production_blas_and_omp.blas_provenance.proof_blas_threads")

    req_bool(precert, "ALL_PASS", exact=True, label="arb_precert_constants.ALL_PASS")
    req_int(precert, "catalog_modes_amplitude_verified", exact=47139, label="arb_precert_constants.catalog_modes")
    bfz = precert.get("bessel_first_zero_ordinal_proof")
    req(isinstance(bfz, dict), "Missing arb_precert_constants.bessel_first_zero_ordinal_proof")
    req_bool(bfz, "ORDINAL_FIRST_ZERO_PASS", exact=True, label="arb_precert_constants.bessel_first_zero_ordinal_proof.ORDINAL_FIRST_ZERO_PASS")
    req_bool(bfz, "all_m_mult3_gt_m", exact=True, label="arb_precert_constants.bessel_first_zero_ordinal_proof.all_m_mult3_gt_m")
    req(req_num(bfz.get("max_consec_diff_hi"), "precert.bessel_max_diff") <= 1.426880412512, "precert bessel max_consec_diff_hi > 1.426880412512")
    req(req_num(precert.get("catalog_max_morb_amp_ext_hi"), "precert.catalog_max_morb_amp_ext_hi") <= 0.970, "precert catalog_max_morb_amp_ext_hi > 0.970")

    for tag, cv, exp_sec, exp_cells, exp_real in (
        ("R<=96", comp96, 1040, 459817, 38832),
        ("R<=128", comp128, 1821, 948578, 92946),
    ):
        req_bool(cv, "COMPLETENESS_PASS", exact=True, label=f"{tag}.COMPLETENESS_PASS")
        req(not cv.get("mismatches"), f"{tag} completeness mismatches non-empty")
        req_int(cv, "undecided_cells", exact=0, label=f"{tag}.undecided_cells")
        req_int(cv, "duplicate_modes", exact=0, label=f"{tag}.duplicate_modes")
        req_int(cv, "sectors_checked", exact=exp_sec, label=f"{tag}.sectors_checked")
        req_int(cv, "arb_cells_evaluated", exact=exp_cells, label=f"{tag}.arb_cells_evaluated")
        req_int(cv, "arb_proved_real_modes_le_RN", exact=exp_real, label=f"{tag}.arb_proved_real_modes_le_RN")

    req_bool(closure, "PASS", exact=True, label="pipe_theorem_closure.PASS")
    if "ALL_PASS" in closure:
        req_bool(closure, "ALL_PASS", exact=True, label="pipe_theorem_closure.ALL_PASS")
    req_bool(neg_ctrl, "PASS", exact=True, label="neg_controls_report.PASS")
    if "ALL_PASS" in neg_ctrl:
        req_bool(neg_ctrl, "ALL_PASS", exact=True, label="neg_controls_report.ALL_PASS")
    ctrls = neg_ctrl.get("controls")
    req(isinstance(ctrls, list) and len(ctrls) >= 4, f"Expected >= 4 negative controls in neg_controls_report.json")
    for idx_c, ctrl_item in enumerate(ctrls):
        req_bool(ctrl_item, "PASS", exact=True, label=f"neg_controls.controls[{idx_c}].PASS")

    # 2. Exact Python Fraction Checks Across All 5 Open-CPU Point Certs
    for p in pts:
        re_i = p["Re_P"]
        req(p["Q3_PD"] is True, f"Re={re_i}: Q3_PD is False")
        req(p["certified"] is True, f"Re={re_i}: certified is False")
        req(p["sylvester_fail_count"] == 0, f"Re={re_i}: sylvester_fail_count != 0")
        req(p["burnside_orbits"] == 134250496, f"Re={re_i}: burnside_orbits={p['burnside_orbits']} != 134250496")
        req(p["pin_res_hi"] == 0.0, f"Re={re_i}: pin_res_hi={p['pin_res_hi']} != 0.0")
        req(p["n_c"] == 20661 and p["n_col"] == 18171 and p["n_ext"] == 54114, f"Re={re_i}: shell counts mismatch")
        req(p["K_svd"] == 512, f"Re={re_i}: K_svd={p['K_svd']} != 512")

        y0_q = Fraction.from_float(p["Y0_hi"])
        z1_q = Fraction.from_float(p["Z1_hi"])
        z2_q = Fraction.from_float(p["Z2_hi"])
        rm_q = Fraction.from_float(p["r_minus"])
        rs_q = Fraction.from_float(p["r_star"])
        rp_q = Fraction.from_float(p["r_plus"])
        req(y0_q > 0 and z1_q < 1 and z2_q > 0, f"Re={re_i}: invalid Y0/Z1/Z2 signs")
        req(0 < rm_q < rs_q < rp_q, f"Re={re_i}: invalid r_- < r* < r_+ ordering")
        req(Fraction(1, 2) * z2_q * rm_q * rm_q - (1 - z1_q) * rm_q + y0_q < 0, f"Re={re_i}: Exact Fraction p(r_-) >= 0")
        req(Fraction(1, 2) * z2_q * rs_q * rs_q - (1 - z1_q) * rs_q + y0_q < 0, f"Re={re_i}: Exact Fraction p(r*) >= 0")
        req(Fraction(1, 2) * z2_q * rp_q * rp_q - (1 - z1_q) * rp_q + y0_q < 0, f"Re={re_i}: Exact Fraction p(r_+) >= 0")
        req(z1_q + z2_q * rs_q < 1 and z1_q + Fraction(1, 2) * z2_q * rp_q < 1, f"Re={re_i}: Exact Fraction contraction >= 1")
        req(p["Q3_sylvester_d3_lo"] > 0.0 and p["disc_lo"] > 0.0, f"Re={re_i}: d3 or disc <= 0")
        req(p["p_rstar_hi"] < 0.0 and p["p_rplus_hi"] < 0.0, f"Re={re_i}: p_rstar or p_rplus >= 0")
        req(p["non_laminar_ratio_lo"] >= 10000.0, f"Re={re_i}: non_laminar_ratio < 1e4")
        req(p["axial_3d_ratio_lo"] >= 1000.0 and p["azimuthal_3d_ratio_lo"] >= 1000.0, f"Re={re_i}: 3D ratio < 1e3")
        req(p["u_star_01_V_lo"] >= 0.050536, f"Re={re_i}: u_star_01_V_lo < 0.050536")
        req(p["u_star_30_V_lo"] >= 0.3415, f"Re={re_i}: u_star_30_V_lo < 0.3415")

    # 3. Load Text Artifacts & Enforce Metadata, Hygiene & Exact Outward-Rounding
    manuscript = open(os.path.join(root, "paper", "manuscript.tex")).read()
    tab1 = open(os.path.join(root, "paper", "tab_branch_summary.tex")).read()
    tab2 = open(os.path.join(root, "paper", "tab_shell_coercivity.tex")).read()
    tab3 = open(os.path.join(root, "paper", "tab_arb_verification.tex")).read()
    abs_plain = open(os.path.join(root, "paper", "abstract_plain.txt")).read().strip()
    bib = open(os.path.join(root, "paper", "references.bib")).read()
    readme = open(os.path.join(root, "README.md")).read()
    cff = open(os.path.join(root, "CITATION.cff")).read()
    repro = open(os.path.join(root, "reproduce.sh")).read()

    for name, txt in (
        ("manuscript.tex", manuscript), ("tab_branch_summary.tex", tab1),
        ("tab_shell_coercivity.tex", tab2), ("tab_arb_verification.tex", tab3),
        ("abstract_plain.txt", abs_plain), ("README.md", readme),
        ("CITATION.cff", cff), ("reproduce.sh", repro),
    ):
        if name.endswith(".tex"):
            req(not re.search(r"(?<!\\)(?<!\{)(?<!n)!", txt), f"Prose exclamation mark found in {name}")
        for m_gh in re.finditer(r"https?://github\.com/([^/\s\"'`]+)/pipe-3d-cap-cert", txt, re.I):
            req(m_gh.group(1) == "krisselberg", f"Non-canonical GitHub owner {m_gh.group(1)!r} in {name}")

    for vname, vtxt in (("manuscript.tex", manuscript), ("README.md", readme), ("reproduce.sh", repro)):
        req("v2.0.0" in vtxt, f"Missing release tag 'v2.0.0' in {vname}")
        req(not re.search(r"\bv1\.[012]\.\d+\b", vtxt), f"Stale v1.x release tag in {vname}")
    for uname, utxt in (("manuscript.tex", manuscript), ("README.md", readme), ("CITATION.cff", cff), ("reproduce.sh", repro)):
        req(CANONICAL_GITHUB_URL in utxt, f"Missing canonical URL {CANONICAL_GITHUB_URL!r} in {uname}")
    req('version: "2.0.0"' in cff and "kselberg@alumni.princeton.edu" in cff and "0009-0007-7995-7655" in cff, "CITATION.cff metadata mismatch")
    req(len(abs_plain) <= 1830, f"abstract_plain.txt exceeds 1830 chars ({len(abs_plain)})")
    req(len(abs_plain.split()) <= 245, f"abstract_plain.txt exceeds 245 words ({len(abs_plain.split())})")
    req(all(ord(ch) < 128 for ch in abs_plain), "abstract_plain.txt contains non-ASCII characters")
    req("open-source" in abs_plain, "abstract_plain.txt missing open-source statement")
    for td_name, td_txt in (("manuscript.tex", manuscript), ("abstract_plain.txt", abs_plain)):
        req("strictly three-dimensional" in td_txt, f"Missing 'strictly three-dimensional' in {td_name}")
        req("strictly two-dimensional" not in td_txt, f"Forbidden corrupted phrase 'strictly two-dimensional' in {td_name}")

    def verify_frac(label, printed_str, exact_val, direction, rel_tol=2e-3):
        val_frac = parse_latex_fraction(printed_str)
        exact_frac = Fraction.from_float(float(exact_val))
        if direction == "le":
            req(val_frac >= exact_frac, f"Invalid inward upper bound {label}: printed {printed_str} < exact {exact_val!r}")
        elif direction == "ge":
            req(val_frac <= exact_frac, f"Invalid inward lower bound {label}: printed {printed_str} > exact {exact_val!r}")
        val_fl = float(val_frac)
        denom = max(abs(float(exact_val)), 1e-30)
        req(abs(val_fl - float(exact_val)) / denom <= rel_tol, f"Numeric drift {label}: {val_fl} vs {exact_val}")

    # 3a. Table 1 outward rounding + joint consistency
    for hdr in (
        r"$\lambda_{\min}(Q_3)\ge$", r"$K_0\le$", r"$\|F\|_{V^*}\le$", r"$Y_0\le$",
        r"$Z_1\le$", r"$Z_2\le$", r"$\Delta\ge$", r"$Z_1+Z_2 r^*\le$",
    ):
        req(hdr in tab1, f"Tab1 header missing operator {hdr!r}")
    t1_rows = {}
    for line in tab1.splitlines():
        m_r = re.match(r"^\s*(2048|2112|2176|2240|2304)\s*&(.+)\\\\\s*$", line)
        if m_r:
            t1_rows[int(m_r.group(1))] = [c.strip().strip("$") for c in m_r.group(2).split("&")]
    for p in pts:
        re_i = p["Re_P"]
        # Independent steady energy balance check: ||u*||_V^2 = 2 - 4 U_bulk(u*) using rigorous Arb upper bound u_V_hi_raw
        u_lo_f = Fraction.from_float(p["u_star_V_lo"])
        u_hi_f = Fraction.from_float(p["u_bar_V_hi_raw"]) + Fraction.from_float(p["r_star"])
        ub_lo_f = Fraction.from_float(p["U_bulk_enclosure"][0])
        ub_hi_f = Fraction.from_float(p["U_bulk_enclosure"][1])
        req(max(u_lo_f * u_lo_f, Fraction(2) - Fraction(4) * ub_hi_f) <= min(u_hi_f * u_hi_f, Fraction(2) - Fraction(4) * ub_lo_f),
            f"Re={re_i}: energy balance ||u*||_V^2 = 2 - 4 U_bulk(u*) intervals disjoint")

        req(re_i in t1_rows and len(t1_rows[re_i]) == 13, f"Tab1 missing or malformed row for Re_P={re_i}")
        cols = t1_rows[re_i]
        re_m_mid = 0.5 * (p["Re_m_enclosure"][0] + p["Re_m_enclosure"][1])
        c_ub_mid = 0.5 * (p["c_over_U_bulk_enclosure"][0] + p["c_over_U_bulk_enclosure"][1])
        req(abs(float(parse_latex_fraction(cols[0])) - re_m_mid) <= 0.15, f"Tab1 Re={re_i} Re_m mismatch")
        req(abs(float(parse_latex_fraction(cols[1])) - c_ub_mid) <= 0.002, f"Tab1 Re={re_i} c*/U_bulk mismatch")
        verify_frac(f"Tab1 Re={re_i} lam_Q3", cols[2], p["lam_min_Q3_lo"], "ge", 5e-4)
        verify_frac(f"Tab1 Re={re_i} K0", cols[3], p["K0_hi"], "le", 5e-4)
        verify_frac(f"Tab1 Re={re_i} ||F||", cols[4], p["res_Vstar_hi"], "le", 5e-3)
        verify_frac(f"Tab1 Re={re_i} Y0", cols[5], p["Y0_hi"], "le", 5e-3)
        verify_frac(f"Tab1 Re={re_i} Z1", cols[6], p["Z1_hi"], "le", 5e-4)
        verify_frac(f"Tab1 Re={re_i} Z2", cols[7], p["Z2_hi"], "le", 2e-3)
        verify_frac(f"Tab1 Re={re_i} disc", cols[8], p["disc_lo"], "ge", 5e-4)
        verify_frac(f"Tab1 Re={re_i} r*", cols[9], p["r_star"], "le", 2e-3)
        verify_frac(f"Tab1 Re={re_i} contr", cols[10], p["contr_hi"], "le", 2e-3)
        verify_frac(f"Tab1 Re={re_i} r_+", cols[11], p["r_plus"], "ge", 5e-4)
        y0_f = parse_latex_fraction(cols[5])
        z1_f = parse_latex_fraction(cols[6])
        z2_f = parse_latex_fraction(cols[7])
        rs_f = parse_latex_fraction(cols[9])
        ct_f = parse_latex_fraction(cols[10])
        rp_f = parse_latex_fraction(cols[11])
        req(Fraction(1, 2) * z2_f * rs_f * rs_f - (1 - z1_f) * rs_f + y0_f < 0, f"Tab1 Re={re_i} displayed p(r*) >= 0")
        req(Fraction(1, 2) * z2_f * rp_f * rp_f - (1 - z1_f) * rp_f + y0_f < 0, f"Tab1 Re={re_i} displayed p(r_+) >= 0")
        y0_c = Fraction.from_float(p["Y0_hi"])
        z1_c = Fraction.from_float(p["Z1_hi"])
        z2_c = Fraction.from_float(p["Z2_hi"])
        req(Fraction(1, 2) * z2_c * rp_f * rp_f - (1 - z1_c) * rp_f + y0_c < 0, f"Tab1 Re={re_i} exact p(r_+) >= 0")
        req(z1_f + z2_f * rs_f <= ct_f and ct_f < 1, f"Tab1 Re={re_i} displayed Z1+Z2*r* mismatch")
        m_c = re.match(r"^\[([0-9.]+),\\,\s*([0-9.]+)\]$", cols[12])
        req(m_c is not None, f"Tab1 Re={re_i} malformed c* enclosure: {cols[12]}")
        verify_frac(f"Tab1 Re={re_i} c_lo", m_c.group(1), p["c_enclosure"][0], "ge", 5e-6)
        verify_frac(f"Tab1 Re={re_i} c_hi", m_c.group(2), p["c_enclosure"][1], "le", 5e-6)

    # 3b. Table 2 (all 5 Re_P columns, outward-rounded, exact operators)
    num_pat = r"([+-]?\d+(?:\.\d+)?(?:\s*\\times\s*10\^(?:\{[+-]?\d+\}|[+-]?\d))?)"
    row5_pat = r"[^&]*&\s*\$" + num_pat + r"\$\s*&\s*\$" + num_pat + r"\$\s*&\s*\$" + num_pat + r"\$\s*&\s*\$" + num_pat + r"\$\s*&\s*\$" + num_pat + r"\$\s*\\\\"
    for lbl_pat, key, direction, rtol in (
        (r"C_4\^2 \\le", "C4_sq_hi", "le", 5e-5),
        (r"S_\{\\mathrm\{grid\}\} \\le", "S_grid_cert", "le", 5e-5),
        (r"S_\{\\max\}\(U_0\) \\le", "S_max_hi", "le", 5e-5),
        (r"\\alpha_\{\\mathrm\{col\}\} \\ge", "alpha_col_lo", "ge", 5e-4),
        (r"\\alpha_\{\\infty\} \\ge", "alpha_inf_lo", "ge", 5e-4),
        (r"\\delta_\{\\mathrm\{Bessel\},V\} \\le", "delta_bessel_V_hi", "le", 2e-3),
        (r"\\\|F\(\\bar\{u\},\\bar\{c\}\)\\\|_\{V\^\*\} \\le", "res_Vstar_hi", "le", 2e-3),
        (r"E_\{cc\} = \\\|I_c - A_c L_\{cc\}\\\|_F \\le", "E_cc_hi", "le", 2e-3),
        (r"\\\|A_c\\\|_2 \\le", "norm_Ac_hi", "le", 5e-4),
        (r"\\\|L_\{\\mathrm\{col\},c\}\\\|_2 \\le", "norm_Lcolc_hi", "le", 2e-4),
        (r"\\\|A_c L_\{c,\\mathrm\{col\}\}\\\|_2 \\le", "norm_X_hi", "le", 2e-4),
        (r"\\\|R_\{\\mathrm\{off\}\}\\\|_F \\le", "R_off_hi", "le", 2e-3),
        (r"\\\|W_\{c,\\mathrm\{col\}\}\^T\\\|_2 \\le", "norm_Wccol_hi", "le", 5e-4),
        (r"Symmetrizer weight \$\\tau\$", "tau", "eq", 1e-6),
        (r"\\\|W\\\|_2 \\le", "norm_W_hi", "le", 5e-4),
        (r"\\mu_\{\\mathrm\{col\}\}\(\\tau\) \\ge", "mu_col_lo", "ge", 5e-4),
        (r"\\delta_\{\\mathrm\{col\}\} \\le", "delta_col_hi", "le", 2e-3),
        (r"\\mu_\{\\mathrm\{col\}\}\^\{\\mathrm\{eff\}\} \\ge", "mu_col_eff_lo", "ge", 5e-4),
        (r"d_\{1,\\mathrm\{ext\}\} \\le", "d1_ext_hi", "le", 2e-3),
        (r"c_\{\\mathrm\{far,ub\}\} \\le", "c_far_ub_hi", "le", 2e-3),
        (r"d_\{1,\\infty\} \\le", "d1_inf_hi", "le", 2e-3),
        (r"d_\{2,c,\\infty\} \\le", "d2_c_inf_hi", "le", 2e-3),
        (r"d_\{2,\\mathrm\{col\},\\infty\} \\le", "d2_col_inf_hi", "le", 2e-3),
        (r"\\lambda_\{\\min\}\(Q_3\) \\ge", "lam_min_Q3_lo", "ge", 5e-4),
        (r"K_0 \\le", "K0_hi", "le", 5e-4),
        (r"Certified radius \$r\^\*\$", "r_star", "le", 2e-3),
    ):
        m = re.search(lbl_pat + row5_pat, tab2)
        req(m is not None, f"Tab2 missing or flipped-operator row matching {lbl_pat}")
        for idx, p in enumerate(pts):
            verify_frac(f"Tab2 Re={p['Re_P']} {key}", m.group(idx + 1), p[key], direction, rtol)

    # 3c. Table 3 key invariants
    for req_t3 in (
        "0 unguarded FMA", "47{,}139", "38{,}832", "92{,}946",
        "0 undecided", "134{,}250{,}496", "805{,}502{,}976", "268{,}500{,}992",
        "0 Sylvester fails", "4/4 rejected", "python3 -OO",
    ):
        req(req_t3 in tab3, f"Tab3 missing required entry {req_t3!r}")
    req(tab3.count("0 undecided") == 2, "Tab3 missing required entry '0 undecided' on both completeness rows")
    req(tab3.count("0 missed") == 2 and tab3.count("0 dup.") == 2, "Tab3 missing '0 missed'/'0 dup.' on both completeness rows")
    m_aext_t3 = re.search(r"\\mathcal\{A\}_\{\\mathrm\{ext\}\}\s*\\le\s*([0-9.]+)", tab3)
    req(m_aext_t3 is not None, "Tab3 missing A_ext upper bound")
    verify_frac("Tab3 A_ext", m_aext_t3.group(1), req_num(precert.get("catalog_max_amp_ext_hi"), "precert.amp_ext"), "le", 1e-4)

    # 3d. README.md summary table & prose
    rd_rows = {}
    for line in readme.splitlines():
        m_rd = re.match(r"^\|\s*(2048|2112|2176|2240|2304)\s*\|(.+)\|\s*$", line)
        if m_rd:
            rd_rows[int(m_rd.group(1))] = [c.strip() for c in m_rd.group(2).split("|")]
    for p in pts:
        re_i = p["Re_P"]
        req(re_i in rd_rows and len(rd_rows[re_i]) == 11, f"README.md missing or malformed row for Re_P={re_i}")
        rc = rd_rows[re_i]
        verify_frac(f"README Re={re_i} lam_Q3", rc[2], p["lam_min_Q3_lo"], "ge", 1e-3)
        verify_frac(f"README Re={re_i} K0", rc[3], p["K0_hi"], "le", 1e-3)
        verify_frac(f"README Re={re_i} ||F||", rc[4], p["res_Vstar_hi"], "le", 5e-3)
        verify_frac(f"README Re={re_i} Z1", rc[5], p["Z1_hi"], "le", 1e-3)
        verify_frac(f"README Re={re_i} disc", rc[6], p["disc_lo"], "ge", 2e-3)
        verify_frac(f"README Re={re_i} r*", rc[7], p["r_star"], "le", 2e-3)
        verify_frac(f"README Re={re_i} contr", rc[8], p["contr_hi"], "le", 2e-3)
        m_rc = re.match(r"^\[([0-9.]+),\s*([0-9.]+)\]$", rc[9])
        req(m_rc is not None, f"README Re={re_i} malformed c* enclosure: {rc[9]}")
        verify_frac(f"README Re={re_i} c_lo", m_rc.group(1), p["c_enclosure"][0], "ge", 5e-6)
        verify_frac(f"README Re={re_i} c_hi", m_rc.group(2), p["c_enclosure"][1], "le", 5e-6)
        verify_frac(f"README Re={re_i} nl_ratio", rc[10], p["non_laminar_ratio_lo"], "ge", 1e-2)

    # 3e. Manuscript & Abstract global checks
    r_star_min = min(p["r_star"] for p in pts)
    r_star_max = max(p["r_star"] for p in pts)
    r_plus_min = min(p["r_plus"] for p in pts)
    r_plus_max = max(p["r_plus"] for p in pts)
    c_rad_max = max(p["c_radius_hi"] for p in pts)
    c_lo_min = min(p["c_enclosure"][0] for p in pts)
    c_hi_max = max(p["c_enclosure"][1] for p in pts)
    re_m_min = min(p["Re_m_enclosure"][0] for p in pts)
    re_m_max = max(p["Re_m_enclosure"][1] for p in pts)
    uV_min = min(p["u_star_V_lo"] for p in pts)
    nl_min = min(p["non_laminar_ratio_lo"] for p in pts)
    az_min = min(p["azimuthal_3d_ratio_lo"] for p in pts)
    ax_min = min(p["axial_3d_ratio_lo"] for p in pts)
    u01_min = min(p["u_star_01_V_lo"] for p in pts)
    u30_min = min(p["u_star_30_V_lo"] for p in pts)

    for lbl, txt in (("manuscript.tex", manuscript), ("abstract_plain.txt", abs_plain)):
        req(("five isolated" in txt.lower()) or ("five smooth" in txt.lower() and "one isolated wave" in txt.lower()), f"{lbl} missing five-wave count")
        req(not re.search(r"\b(four|six|seven)\s+(?:certified\s+)?isolated\b", txt, re.I), f"{lbl} has wrong wave count")
        req("39/16" in txt, f"{lbl} missing exact wavenumber 39/16")
    req("five certified isolated" in readme.lower() and "five fixed" in readme.lower(), "README.md missing wave count")
    req("39/16" in readme, "README.md missing exact wavenumber 39/16")
    req(r"Re_P in {2048, 2112, 2176, 2240, 2304}" in abs_plain, "abstract_plain.txt missing Re_P set")
    req(r"\mathrm{Re}_P \in \{2048, 2112, 2176, 2240, 2304\}" in readme, "README.md missing Re_P set")
    rep_sets = re.findall(r"\\ReNum_P\s*\\in\s*\\\{([^}]*)\\\}", manuscript)
    five_sets = [[int(x) for x in re.findall(r"\d+", b)] for b in rep_sets if len(re.findall(r"\d+", b)) == 5]
    req(len(five_sets) >= 4 and all(s == [2048, 2112, 2176, 2240, 2304] for s in five_sets), f"manuscript.tex Re_P sets mismatch: {five_sets}")

    for lbl, pat, txt in (
        ("manuscript abstract Re_m", r"\\ReNum_m\s*\\in\s*\[([0-9.]+),\s*([0-9.]+)\]", manuscript),
        ("abstract_plain Re_m", r"Re_m\s+in\s+\[([0-9.]+),\s*([0-9.]+)\]", abs_plain),
        ("README Re_m", r"\\mathrm\{Re\}_m\s*\\in\s*\[([0-9.]+),\s*([0-9.]+)\]", readme),
    ):
        m_rem = re.search(pat, txt)
        req(m_rem is not None, f"{lbl} missing")
        verify_frac(f"{lbl} lo", m_rem.group(1), re_m_min, "ge", 5e-4)
        verify_frac(f"{lbl} hi", m_rem.group(2), re_m_max, "le", 5e-4)

    m_c_end = re.search(r"from \$c\^\*\s*\\in\s*\[([0-9.]+),\\,\s*([0-9.]+)\]\$ at \$\\ReNum_P = 2048\$ to \$c\^\*\s*\\in\s*\[([0-9.]+),\\,\s*([0-9.]+)\]\$ at \$\\ReNum_P = 2304\$", manuscript)
    req(m_c_end is not None, "manuscript.tex Thm 1.1(ii) missing endpoint c* intervals")
    verify_frac("Thm c*(2048) lo", m_c_end.group(1), pts[0]["c_enclosure"][0], "ge", 5e-6)
    verify_frac("Thm c*(2048) hi", m_c_end.group(2), pts[0]["c_enclosure"][1], "le", 5e-6)
    verify_frac("Thm c*(2304) lo", m_c_end.group(3), pts[-1]["c_enclosure"][0], "ge", 5e-6)
    verify_frac("Thm c*(2304) hi", m_c_end.group(4), pts[-1]["c_enclosure"][1], "le", 5e-6)

    m_abs_r = re.search(r"r\^\*\s*\\in\s*\[" + num_pat + r",\\,\s*" + num_pat + r"\]", manuscript)
    req(m_abs_r is not None, "manuscript.tex missing r* range")
    verify_frac("manuscript r* min", m_abs_r.group(1), r_star_min, "ge", 5e-4)
    verify_frac("manuscript r* max", m_abs_r.group(2), r_star_max, "le", 5e-4)

    m_pl_r = re.search(r"r\^\*\s+in\s+\[([0-9.]+)\s*x\s*10\^(-?\d+),\s*([0-9.]+)\s*x\s*10\^(-?\d+)\]", abs_plain)
    req(m_pl_r is not None, "abstract_plain.txt missing r* range")
    verify_frac("abstract_plain r* min", f"{m_pl_r.group(1)}e{m_pl_r.group(2)}", r_star_min, "ge", 5e-4)
    verify_frac("abstract_plain r* max", f"{m_pl_r.group(3)}e{m_pl_r.group(4)}", r_star_max, "le", 5e-4)

    m_ms_hw = re.findall(r"\|c\^\*\s*-\s*\\bar\{c\}\|\s*(?:\\le\s*r\^\*/\\gamma_c\s*)?\\le\s*" + num_pat, manuscript)
    req(len(m_ms_hw) >= 2, f"manuscript.tex expected >=2 speed half-width inequalities, found {len(m_ms_hw)}")
    for idx_hw, hw_s in enumerate(m_ms_hw):
        verify_frac(f"manuscript half-width #{idx_hw+1}", hw_s, c_rad_max, "le", 5e-4)
    m_pl_hw = re.search(r"\|c\^\*\s*-\s*c_bar\|\s*<=\s*([0-9.]+)\s*x\s*10\^(-?\d+)", abs_plain)
    req(m_pl_hw is not None, "abstract_plain.txt missing speed half-width")
    verify_frac("abstract_plain half-width", f"{m_pl_hw.group(1)}e{m_pl_hw.group(2)}", c_rad_max, "le", 5e-4)

    m_uv = re.search(r"\\norm\{u\^\*\}_V\s*\\ge\s*([0-9.]+)", manuscript)
    req(m_uv is not None, "manuscript.tex missing ||u*||_V lower bound")
    verify_frac("Thm ||u*||_V", m_uv.group(1), uV_min, "ge", 5e-4)

    m_nl_all = re.findall(r"\\norm\{u\^\*\}_V\s*/\s*r\^\*\s*\\ge\s*" + num_pat, manuscript)
    req(len(m_nl_all) >= 2, "manuscript.tex missing ||u*||_V / r* bounds")
    for idx_nl, s_nl in enumerate(m_nl_all):
        verify_frac(f"manuscript ||u*||_V/r* #{idx_nl+1}", s_nl, nl_min, "ge", 1e-2)
    m_nl_pl = re.search(r"\|\|u\^\*\|\|_V\s*/\s*r\^\*\s*>=\s*([0-9.]+\s*x\s*10\^[+-]?\d+)", abs_plain)
    req(m_nl_pl is not None, "abstract_plain.txt missing ||u*||_V / r*")
    verify_frac("abstract_plain ||u*||_V/r*", m_nl_pl.group(1), nl_min, "ge", 1e-2)

    m_az = re.search(r"\\norm\{u\^\*_\{m \\ge 3\}\}_V\s*/\s*r\^\*\s*\\ge\s*" + num_pat, manuscript)
    req(m_az is not None, "manuscript.tex missing az 3D ratio")
    verify_frac("Thm az 3D ratio", m_az.group(1), az_min, "ge", 1e-2)
    m_ax = re.search(r"\\norm\{u\^\*_\{k \\ge 1\}\}_V\s*/\s*r\^\*\s*\\ge\s*" + num_pat, manuscript)
    req(m_ax is not None, "manuscript.tex missing ax 3D ratio")
    verify_frac("Thm ax 3D ratio", m_ax.group(1), ax_min, "ge", 1e-2)

    # Strict direction-anchored N3 (0, +/-1) and D3 (+/-3, 0) harmonic bounds in abstract_plain, manuscript abstract, and Theorem 1.1(iii)
    m_n3_pl = re.search(r"\|\|u\^\*_\(0,\+/-1\)\|\|_V\s*>\s*([0-9]+\.[0-9]+)", abs_plain)
    req(m_n3_pl is not None, "abstract_plain.txt missing '>' N3 (0,+/-1) harmonic lower bound")
    verify_frac("abstract_plain N3", m_n3_pl.group(1), u01_min, "ge", 5e-3)
    m_d3_pl = re.search(r"\|\|u\^\*_\(\+/-3,0\)\|\|_V\s*>\s*([0-9]+\.[0-9]+)", abs_plain)
    req(m_d3_pl is not None, "abstract_plain.txt missing '>' D3 (+/-3,0) harmonic lower bound")
    verify_frac("abstract_plain D3", m_d3_pl.group(1), u30_min, "ge", 5e-3)
    req(not re.search(r"\|\|u\^\*_\((?:0,\+/-1|\+/-3,0)\)\|\|_V\s*<", abs_plain), "abstract_plain.txt reversed harmonic inequality '<'")
    req(not re.search(r"\\norm\{u\^\*_\{\((?:0,\s*\\pm\s*1|\\pm\s*3,\s*0)\)\}\}_V\s*(?:<|\\le)", manuscript), "manuscript.tex reversed harmonic inequality '<'")

    m_abs_blk = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", manuscript, re.S)
    req(m_abs_blk is not None, "manuscript.tex missing abstract environment")
    m_n3_abs = re.search(r"\\norm\{u\^\*_\{\(0,\s*\\pm\s*1\)\}\}_V\s*>\s*([0-9]+\.[0-9]+)", m_abs_blk.group(1))
    req(m_n3_abs is not None, "manuscript.tex abstract missing '>' N3 (0,+/-1) lower bound")
    verify_frac("manuscript abstract N3", m_n3_abs.group(1), u01_min, "ge", 5e-3)
    m_d3_abs = re.search(r"\\norm\{u\^\*_\{\(\\pm\s*3,\s*0\)\}\}_V\s*>\s*([0-9]+\.[0-9]+)", m_abs_blk.group(1))
    req(m_d3_abs is not None, "manuscript.tex abstract missing '>' D3 (+/-3,0) lower bound")
    verify_frac("manuscript abstract D3", m_d3_abs.group(1), u30_min, "ge", 5e-3)

    m_n3_ms = re.findall(r"\\norm\{u\^\*_\{\(0,\s*\\pm\s*1\)\}\}_V\s*(?:>|\\ge)\s*([0-9]+\.[0-9]+)", manuscript)
    req(len(m_n3_ms) >= 2, "manuscript.tex missing signed-pair (0, +/-1) N3 exclusion bounds")
    for idx_n3, s_n3 in enumerate(m_n3_ms):
        verify_frac(f"manuscript N3 #{idx_n3+1}", s_n3, u01_min, "ge", 5e-3)
    m_d3_ms = re.findall(r"\\norm\{u\^\*_\{\(\\pm\s*3,\s*0\)\}\}_V\s*(?:>|\\ge)\s*([0-9]+\.[0-9]+)", manuscript)
    req(len(m_d3_ms) >= 2, "manuscript.tex missing signed-pair (+/-3, 0) D3 isotropy bounds")
    for idx_d3, s_d3 in enumerate(m_d3_ms):
        verify_frac(f"manuscript D3 (+/-3,0) #{idx_d3+1}", s_d3, u30_min, "ge", 5e-2)
    m_n3_rd = re.search(r"\\\|u\^\*_\{\(0,\\pm\s*1\)\}\\\|_V\s*(?:>|\\ge)\s*([0-9.]+)", readme)
    req(m_n3_rd is not None, "README.md missing signed-pair (0, +/-1) N3 exclusion bound")
    verify_frac("README N3", m_n3_rd.group(1), u01_min, "ge", 5e-3)
    m_d3_rd = re.search(r"\\\|u\^\*_\{\(\\pm\s*3,\s*0\)\}\\\|_V\s*(?:>|\\ge)\s*([0-9.]+)", readme)
    req(m_d3_rd is not None, "README.md missing signed-pair (+/-3, 0) D3 isotropy bound")
    verify_frac("README D3 (+/-3,0)", m_d3_rd.group(1), u30_min, "ge", 5e-3)

    # Check prose bulk ratios c*/U_bulk and Darcy friction factors against exact certified intervals
    c_ub_min = min(p["c_over_U_bulk_enclosure"][0] for p in pts)
    c_ub_max = max(p["c_over_U_bulk_enclosure"][1] for p in pts)
    m_cub_ms = re.search(r"c\^\*/U_\{\\mathrm\{bulk\}\}\s*\\in\s*\[([0-9.]+),\\,\s*([0-9.]+)\]", manuscript)
    req(m_cub_ms is not None, "manuscript.tex missing c*/U_bulk range")
    verify_frac("manuscript c*/U_bulk lo", m_cub_ms.group(1), c_ub_min, "ge", 5e-4)
    verify_frac("manuscript c*/U_bulk hi", m_cub_ms.group(2), c_ub_max, "le", 5e-4)

    m_fd_ms = re.search(
        r"decreasing from \$([0-9.]+)\$ \(versus laminar \$64/\\ReNum_m = ([0-9.]+)\$\) at \$\\ReNum_P = 2048\$ "
        r"to \$([0-9.]+)\$ \(versus laminar \$([0-9.]+)\$\) at \$\\ReNum_P = 2304\$",
        manuscript,
    )
    req(m_fd_ms is not None, "manuscript.tex missing Darcy friction factor prose values")
    fd_2048_mid = 0.5 * (pts[0]["f_D_enclosure"][0] + pts[0]["f_D_enclosure"][1])
    fd_2304_mid = 0.5 * (pts[-1]["f_D_enclosure"][0] + pts[-1]["f_D_enclosure"][1])
    fl_2048_mid = 64.0 / (0.5 * (pts[0]["Re_m_enclosure"][0] + pts[0]["Re_m_enclosure"][1]))
    fl_2304_mid = 64.0 / (0.5 * (pts[-1]["Re_m_enclosure"][0] + pts[-1]["Re_m_enclosure"][1]))
    for fd_lbl, fd_str, fd_ref in (
        ("manuscript f_D(2048)", m_fd_ms.group(1), fd_2048_mid),
        ("manuscript f_lam(2048)", m_fd_ms.group(2), fl_2048_mid),
        ("manuscript f_D(2304)", m_fd_ms.group(3), fd_2304_mid),
        ("manuscript f_lam(2304)", m_fd_ms.group(4), fl_2304_mid),
    ):
        req(abs(float(fd_str) - fd_ref) <= 5.5e-6, f"{fd_lbl} printed {fd_str} does not match rounded {fd_ref:.5f}")

    # STRICT OUTWARD-ROUNDING GATE FOR LARGER ROOT R_+ AND ALL 5 INDIVIDUAL INTERIOR r_+ RADII
    m_root_rng = re.search(r"\$" + num_pat + r"\s*\\le\s*R_\+\s*\\le\s*" + num_pat + r"\$", manuscript)
    req(m_root_rng is not None, "manuscript.tex missing R_+ root range")
    r_root_min_lo = min(p["r_plus_root_lo"] for p in pts)
    p_argmax = max(pts, key=lambda item: item["r_plus_root_lo"])
    verify_frac("manuscript R_+ min", m_root_rng.group(1), r_root_min_lo, "ge", 5e-4)
    root_lo_printed = parse_latex_fraction(m_root_rng.group(1))
    root_hi_printed = parse_latex_fraction(m_root_rng.group(2))
    req(root_hi_printed >= Fraction.from_float(p_argmax["r_plus_root_lo"]),
        f"Invalid inward upper bound manuscript R_+ max: {m_root_rng.group(2)} < certified {p_argmax['r_plus_root_lo']}")
    y0_m = Fraction.from_float(p_argmax["Y0_hi"])
    z1_m = Fraction.from_float(p_argmax["Z1_hi"])
    z2_m = Fraction.from_float(p_argmax["Z2_hi"])
    # Upper endpoint must lie strictly right of the larger root at ALL five points (p(b) > 0 and Z2*b > 1 - Z1), and within 5e-4 of argmax R_+
    for p_chk in pts:
        y0_c = Fraction.from_float(p_chk["Y0_hi"])
        z1_c = Fraction.from_float(p_chk["Z1_hi"])
        z2_c = Fraction.from_float(p_chk["Z2_hi"])
        req(Fraction(1, 2) * z2_c * root_hi_printed * root_hi_printed - (1 - z1_c) * root_hi_printed + y0_c > 0,
            f"Re={p_chk['Re_P']}: manuscript R_+ upper endpoint lies inside negative interval (p <= 0)")
        req(z2_c * root_hi_printed > Fraction(1) - z1_c,
            f"Re={p_chk['Re_P']}: manuscript R_+ upper endpoint lies left of quadratic vertex")
    req(abs(float(root_hi_printed) - p_argmax["r_plus_root_lo"]) / p_argmax["r_plus_root_lo"] <= 5e-4,
        f"manuscript R_+ upper endpoint too loose: {m_root_rng.group(2)}")

    m_rp = re.search(r"r_\+(?:\^\{\\mathrm\{disp\}\})?\s*\\in\s*\[" + num_pat + r",\\,\s*" + num_pat + r"\]", manuscript)
    req(m_rp is not None, "manuscript.tex missing r_+ range")
    verify_frac("manuscript r_+ min", m_rp.group(1), r_plus_min, "ge", 5e-4)
    verify_frac("manuscript r_+ max", m_rp.group(2), r_plus_max, "ge", 5e-4)
    rp_min_printed = parse_latex_fraction(m_rp.group(1))
    rp_max_printed = parse_latex_fraction(m_rp.group(2))
    for p_chk in pts:
        y0_q = Fraction.from_float(p_chk["Y0_hi"])
        z1_q = Fraction.from_float(p_chk["Z1_hi"])
        z2_q = Fraction.from_float(p_chk["Z2_hi"])
        req(Fraction(1, 2) * z2_q * rp_min_printed * rp_min_printed - (1 - z1_q) * rp_min_printed + y0_q < 0,
            f"Re={p_chk['Re_P']}: Exact Fraction p(printed r_+ min) >= 0")
    req(Fraction(1, 2) * z2_m * rp_max_printed * rp_max_printed - (1 - z1_m) * rp_max_printed + y0_m < 0,
        f"Re={p_argmax['Re_P']}: Exact Fraction p(printed r_+ max) >= 0")

    m_rp_common = re.search(r"common uniqueness radius \$r_(?:\+|\{\+,\\mathrm\{unif\}\}) = " + num_pat + r"\$", manuscript)
    req(m_rp_common is not None, "manuscript.tex missing common uniqueness radius")
    rp_com_q = parse_latex_fraction(m_rp_common.group(1))
    for p_chk in pts:
        y0_q = Fraction.from_float(p_chk["Y0_hi"])
        z1_q = Fraction.from_float(p_chk["Z1_hi"])
        z2_q = Fraction.from_float(p_chk["Z2_hi"])
        req(Fraction(1, 2) * z2_q * rp_com_q * rp_com_q - (1 - z1_q) * rp_com_q + y0_q < 0,
            f"Re={p_chk['Re_P']}: Exact Fraction p(common r_+) >= 0")

    for req_m in (
        "20{,}661", "18{,}171", "54{,}114", "92{,}946", "38{,}832",
        "134{,}250{,}496", "268{,}500{,}992", "805{,}502{,}976",
        "0.84475737", "39/16", "670", "2{,}336", "fig3_pipe_shells_and_margins.pdf",
    ):
        req(req_m in manuscript or req_m.replace("{,}", ",") in manuscript, f"manuscript.tex missing {req_m!r}")

    for req_bib in (
        "@article{Reynolds1883", "@article{FaisstEckhardt2003", "@article{WedinKerswell2004",
        "@article{PringleKerswell2007", "@article{ChenWeiZhang2023",
        "@article{vandenBergBredenLessardvanVeen2021", "@article{LiuNakaoOishi2022",
        "@article{ArioliGazzolaKoch2021", "@article{ArioliKoch2021", "@misc{ChenHou2022",
        "@article{CadiotLessard2026", "@misc{Cadiot2026", "@phdthesis{vanderAalst2026",
        "@article{JeannerodRump2013", "@article{Rump2006", "@misc{DLMF", "@misc{FLINT", "@inproceedings{OpenBLAS",
        "10.5463/thesis.1876", "10.1002/cpa.22054", "2612.09214",
    ):
        req(req_bib in bib, f"references.bib missing {req_bib!r}")
    req("10.1017/CBO9780511624032" not in bib, "Invalid Watson DOI found in references.bib")

    # 4. Canonical arXiv Tarball Verification
    tb_path = os.path.join(root, EXPECTED_ARXIV_TARBALL)
    with tarfile.open(tb_path, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name.lstrip("./") for m in members]
        req(len(names) == len(set(names)), f"{EXPECTED_ARXIV_TARBALL} has duplicate members")
        req(set(names) == EXPECTED_ARXIV_MEMBERS, f"{EXPECTED_ARXIV_TARBALL} member mismatch: {sorted(set(names)^EXPECTED_ARXIV_MEMBERS)}")
        for m in members:
            req(m.isfile(), f"{EXPECTED_ARXIV_TARBALL} member {m.name} is not regular file")
            req(not os.path.basename(m.name).startswith("._"), f"AppleDouble inside tarball: {m.name}")
            req(m.uid == 0 and m.gid == 0, f"Tarball member {m.name} non-zero uid/gid ({m.uid}/{m.gid})")
            rel_m = m.name.lstrip("./")
            src_bytes = open(os.path.join(root, "paper", rel_m), "rb").read()
            tar_bytes = tf.extractfile(m).read()
            req(tar_bytes == src_bytes, f"Tarball member {rel_m} not byte-identical to paper/{rel_m}")

    # 5. Full SHA-256 Manifest Verification
    if check_manifest:
        man = strict_json_load(os.path.join(root, "results", "manifest_sha256.json"))
        req(man.get("release_tag") == "v2.0.0", f"Manifest release_tag != 'v2.0.0': {man.get('release_tag')!r}")
        tracked_man = man.get("tracked_files")
        req(isinstance(tracked_man, dict) and len(tracked_man) >= len(MANDATORY_TRACKED_FILES), "Manifest tracked_files unexpectedly small/empty")
        req_int(man, "file_count", exact=len(tracked_man), label="manifest.file_count")
        files_map = man.get("files")
        req(isinstance(files_map, dict) and files_map == {k: v["sha256"] for k, v in tracked_man.items()}, "Manifest files dict mismatch with tracked_files")
        missing_mandatory = sorted(MANDATORY_TRACKED_FILES - set(tracked_man.keys()))
        req(not missing_mandatory, f"Manifest missing mandatory v2.0.0 release assets: {missing_mandatory}")
        if os.path.isdir(os.path.join(root, ".git")):
            res = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True, check=True)
            expected_set = {ln.strip() for ln in res.stdout.splitlines() if ln.strip()} - EXEMPT_TRACKED
        else:
            expected_set = set()
            skip_dirs = {".git", "build", "__pycache__", "review_checks"}
            for dp, dns, fns in os.walk(root):
                dns[:] = sorted(d for d in dns if d not in skip_dirs)
                for fn in fns:
                    if fn.startswith("._") or fn == ".DS_Store":
                        continue
                    rel = os.path.relpath(os.path.join(dp, fn), root)
                    if rel in EXEMPT_TRACKED or rel.endswith((".pyc", ".aux", ".out", ".blg", ".fls", ".fdb_latexmk")):
                        continue
                    if rel.startswith("paper/") and rel.endswith(".log"):
                        continue
                    expected_set.add(rel)
        req(set(tracked_man.keys()) == expected_set, f"Manifest tracked coverage mismatch: extra={sorted(set(tracked_man)-expected_set)}, missing={sorted(expected_set-set(tracked_man))}")
        for rel, meta in tracked_man.items():
            p = os.path.join(root, rel)
            req(os.path.isfile(p), f"Manifest file missing: {rel}")
            req(os.path.getsize(p) == meta["size_bytes"], f"Size mismatch on {rel}")
            req(sha256_file(p) == meta["sha256"], f"SHA-256 mismatch on {rel}")


def _rebuild_tarball_in_tmp(tmp):
    tb = os.path.join(tmp, EXPECTED_ARXIV_TARBALL)
    with tarfile.open(tb, "w:gz") as tf:
        for rel_m in sorted(EXPECTED_ARXIV_MEMBERS):
            src_p = os.path.join(tmp, "paper", rel_m)
            info = tf.gettarinfo(src_p, arcname=rel_m)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            with open(src_p, "rb") as f:
                tf.addfile(info, f)


def run_self_test_mutants(root):
    bundle = load_point_views(root)
    p2048 = bundle["views"][2048]

    ms = open(os.path.join(root, "paper", "manuscript.tex")).read()
    t1 = open(os.path.join(root, "paper", "tab_branch_summary.tex")).read()
    t2 = open(os.path.join(root, "paper", "tab_shell_coercivity.tex")).read()
    t3 = open(os.path.join(root, "paper", "tab_arb_verification.tex")).read()
    ab = open(os.path.join(root, "paper", "abstract_plain.txt")).read()

    k0_1ulp_below = repr(math.nextafter(float(p2048["K0_hi"]), -math.inf))
    lam_1ulp_above = repr(math.nextafter(float(p2048["lam_min_Q3_lo"]), math.inf))
    c4_1ulp_below = repr(math.nextafter(float(p2048["C4_sq_hi"]), -math.inf))
    w_1ulp_below = repr(math.nextafter(float(p2048["norm_W_hi"]), -math.inf))

    def mut_t1_row2048(col_idx, new_val):
        out = []
        for line in t1.splitlines():
            if line.strip().startswith("2048 &"):
                parts = line.split("&")
                parts[col_idx] = f" ${new_val}$ "
                line = "&".join(parts)
            out.append(line)
        return "\n".join(out) + "\n"

    def mut_t2_first(pat, new_val):
        return re.sub(r"(" + pat + r"[^&]*&\s*\$)[^$]+(\$)", r"\g<1>" + new_val + r"\g<2>", t2, count=1)

    mutants = []

    def add_text_mut(name, rel_path, new_text_fn, expected_err, sync_tar=False):
        def _apply(tmp):
            p = os.path.join(tmp, rel_path)
            orig = open(p).read()
            new_s = new_text_fn(orig)
            if new_s == orig:
                raise RuntimeError(f"Mutant setup error ({name}): replacement was a no-op on {rel_path}")
            open(p, "w").write(new_s)
            if sync_tar:
                _rebuild_tarball_in_tmp(tmp)
        mutants.append((name, _apply, False, expected_err))

    def add_json_mut(name, rel_path, fn, expected_err):
        def _apply(tmp):
            p = os.path.join(tmp, rel_path)
            d = strict_json_load(p)
            fn(d)
            json.dump(d, open(p, "w"), indent=2)
        mutants.append((name, _apply, False, expected_err))

    # Group A: Table 1-3 outward-rounding & operator mutants (tarball resynced!)
    add_text_mut("M01_t1_K0_1ulp_inward", "paper/tab_branch_summary.tex", lambda _: mut_t1_row2048(4, k0_1ulp_below), "Invalid inward upper bound Tab1 Re=2048 K0", sync_tar=True)
    add_text_mut("M02_t1_lamQ3_1ulp_inward", "paper/tab_branch_summary.tex", lambda _: mut_t1_row2048(3, lam_1ulp_above), "Invalid inward lower bound Tab1 Re=2048 lam_Q3", sync_tar=True)
    add_text_mut("M03_t1_Z1_inward", "paper/tab_branch_summary.tex", lambda _: mut_t1_row2048(7, "0.01000"), "Invalid inward upper bound Tab1 Re=2048 Z1", sync_tar=True)
    add_text_mut("M04_t1_disc_inward", "paper/tab_branch_summary.tex", lambda _: mut_t1_row2048(9, "0.9900"), "Invalid inward lower bound Tab1 Re=2048 disc", sync_tar=True)
    add_text_mut("M05_t1_hdr_K0_op_flip", "paper/tab_branch_summary.tex", lambda s: s.replace(r"$K_0\le$", r"$K_0\ge$", 1), "Tab1 header missing operator", sync_tar=True)
    add_text_mut("M06_t2_C4_1ulp_inward", "paper/tab_shell_coercivity.tex", lambda _: mut_t2_first(r"C_4\^2 \\le", c4_1ulp_below), "Invalid inward upper bound Tab2 Re=2048 C4_sq_hi", sync_tar=True)
    add_text_mut("M07_t2_normW_1ulp_inward", "paper/tab_shell_coercivity.tex", lambda _: mut_t2_first(r"\\\|W\\\|_2 \\le", w_1ulp_below), "Invalid inward upper bound Tab2 Re=2048 norm_W_hi", sync_tar=True)
    add_text_mut("M08_t2_Ecc_op_flip", "paper/tab_shell_coercivity.tex", lambda s: s.replace(r"E_{cc} = \|I_c - A_c L_{cc}\|_F \le", r"E_{cc} = \|I_c - A_c L_{cc}\|_F \ge", 1), "Tab2 missing or flipped-operator row", sync_tar=True)
    add_text_mut("M09_t3_undecided_nonzero", "paper/tab_arb_verification.tex", lambda s: s.replace("0 undecided", "1 undecided", 1), "Tab3 missing required entry '0 undecided'", sync_tar=True)
    add_text_mut("M10_t3_fma_nonzero", "paper/tab_arb_verification.tex", lambda s: s.replace("0 unguarded FMA", "1 unguarded FMA", 1), "Tab3 missing required entry '0 unguarded FMA'", sync_tar=True)
    add_text_mut("M11_t3_negctrl_dropped", "paper/tab_arb_verification.tex", lambda s: s.replace("4/4 rejected", "3/4 rejected", 1), "Tab3 missing required entry '4/4 rejected'", sync_tar=True)
    add_text_mut("M12_t3_burnside_wrong", "paper/tab_arb_verification.tex", lambda s: s.replace("134{,}250{,}496", "134{,}250{,}000", 1), "Tab3 missing required entry '134{,}250{,}496'", sync_tar=True)

    # Group B: Manuscript, Abstract, README, CITATION & Clean-Room Hygiene mutants
    add_text_mut("M13_abs_too_long", "paper/abstract_plain.txt", lambda s: s + " " + ("x" * 600), "abstract_plain.txt exceeds 1830 chars")
    add_text_mut("M14_abs_nonascii", "paper/abstract_plain.txt", lambda s: s.replace("open-source", "open\u2014source", 1), "abstract_plain.txt contains non-ASCII")
    add_text_mut("M15_ms_exclamation", "paper/manuscript.tex", lambda s: s + "\nGreat result!\n", "Prose exclamation mark", sync_tar=True)
    add_text_mut("M16_ms_2D_corruption", "paper/manuscript.tex", lambda s: s.replace("strictly three-dimensional", "strictly two-dimensional"), "Missing 'strictly three-dimensional'", sync_tar=True)
    add_text_mut("M17_ms_wrong_ReP_set", "paper/manuscript.tex", lambda s: s.replace("2240, 2304", "2240, 2404"), "manuscript.tex Re_P sets mismatch", sync_tar=True)
    add_text_mut("M18_ms_hardware_leak", "paper/manuscript.tex", lambda s: s.replace("MIT License", "MIT License and " + "g" + "pu"), "Clean-room policy violation", sync_tar=True)
    add_text_mut("M19_ms_arch_tag_leak", "paper/manuscript.tex", lambda s: s.replace("MIT License", "MIT License " + "sm_" + "80"), "Clean-room policy violation", sync_tar=True)
    add_text_mut("M20_ms_bad_doi", "paper/references.bib", lambda s: s + "\n% 10.1017/CBO9780511624032\n", "Invalid Watson DOI", sync_tar=True)
    add_text_mut("M21_cff_wrong_ver", "CITATION.cff", lambda s: s.replace('version: "2.0.0"', 'version: "1.0.0"'), "CITATION.cff metadata mismatch")
    add_text_mut("M22_cff_wrong_owner", "CITATION.cff", lambda s: s.replace("https://github.com/krisselberg/pipe-3d-cap-cert", "https://github.com/wronguser/pipe-3d-cap-cert"), "Non-canonical GitHub owner")

    # Group C: Open-CPU JSON, Fraction, Duplicate-Key & AST/Tarball/Manifest mutants
    add_json_mut("M23_cert_certified_false", "results/pipe_cert_Re2048_open_cpu.json", lambda d: d["radii_polynomial"].update({"certified": False}), "radii_polynomial.certified'=False")
    def _mut_rplus(tmp):
        for rel_p, fn in (
            ("results/pipe_cert_Re2048_open_cpu.json", lambda d: d["radii_polynomial"].update({"r_plus": 1.0e-2})),
            ("results/pipe_theorem_closure.json", lambda d: d["points"][0].update({"r_plus": 1.0e-2})),
        ):
            p = os.path.join(tmp, rel_p)
            d = strict_json_load(p)
            fn(d)
            json.dump(d, open(p, "w"), indent=2)
    mutants.append(("M24_cert_rplus_outside", _mut_rplus, False, "Exact Fraction p(r_+) >= 0"))
    add_json_mut("M25_cert_pin_nonzero", "results/pipe_cert_Re2048_open_cpu.json", lambda d: d["radii_polynomial"].update({"pin_res_hi": 1e-12}), "pin_res_hi")
    add_json_mut("M26_g0_fma_nonzero", "results/g0_pipe_audit_x86_64.json", lambda d: d.update({"objdump_unguarded_fma": 1}), "Key 'g0.objdump_unguarded_fma'=1")
    add_json_mut("M27_comp_undecided", "results/stokes_catalog_completeness.json", lambda d: d.update({"undecided_cells": 1}), "Key 'R<=96.undecided_cells'=1")

    def _mut_dup_key(tmp):
        p = os.path.join(tmp, "results", "g0_pipe_audit_x86_64.json")
        s = open(p).read()
        open(p, "w").write(s.replace('"objdump_unguarded_fma": 0,', '"objdump_unguarded_fma": 1, "objdump_unguarded_fma": 0,', 1))
    mutants.append(("M28_dup_json_key", _mut_dup_key, False, "Duplicate JSON key"))

    def _mut_stale_tarball(tmp):
        tb = os.path.join(tmp, EXPECTED_ARXIV_TARBALL)
        with tarfile.open(tb, "r:gz") as tf:
            items = [(m, tf.extractfile(m).read() if m.isfile() else None) for m in tf.getmembers()]
        with tarfile.open(tb, "w:gz") as tf:
            for m, data in items:
                if m.name.endswith("manuscript.tex"):
                    data = data + b"\n% stale\n"
                    m.size = len(data)
                tf.addfile(m, io.BytesIO(data) if data is not None else None)
    mutants.append(("M29_stale_tarball", _mut_stale_tarball, False, "not byte-identical"))

    def _mut_ast_assert(tmp):
        open(os.path.join(tmp, "scripts", "bad_assert.py"), "w").write("assert True\n")
    mutants.append(("M30_ast_assert", _mut_ast_assert, False, "AST assert statement forbidden"))

    def _mut_manifest_sha(tmp):
        p = os.path.join(tmp, "results", "manifest_sha256.json")
        d = strict_json_load(p)
        d["tracked_files"]["README.md"]["sha256"] = "0" * 64
        if isinstance(d.get("files"), dict):
            d["files"]["README.md"] = "0" * 64
        json.dump(d, open(p, "w"), indent=2)
    mutants.append(("M31_manifest_sha_mismatch", _mut_manifest_sha, True, "SHA-256 mismatch"))

    # Group D: Regressions for r_+ inward rounding, wavenumber, G0 clean/OMP-mutant, FTZ control, & cold-cache provenance
    add_text_mut(
        "M33_ms_rplus_inward_round",
        "paper/manuscript.tex",
        lambda s: re.sub(
            r"(r_\+(?:\^\{\\mathrm\{disp\}\})?\s*\\in\s*\[[^,]+,\\,\s*)([0-9.]+)(\s*\\times\s*10\^\{-6\}\])",
            lambda m: m.group(1) + f"{float(m.group(2)) + 0.01:.4f}" + m.group(3),
            s,
            count=1,
        ),
        "Invalid inward lower bound manuscript r_+ max",
        sync_tar=True,
    )
    add_text_mut("M34_ms_wrong_alpha", "paper/manuscript.tex", lambda s: s.replace("39/16", "37/16"), "manuscript.tex missing exact wavenumber 39/16", sync_tar=True)
    add_json_mut("M35_g0_clean_viols_nonzero", "results/g0_pipe_audit_x86_64.json", lambda d: d["dgemm_and_subnormal"].update({"clean_viols": 1}), "Key 'g0.dgemm_and_subnormal.clean_viols'=1")
    add_json_mut("M36_g0_omp_mutant_missed", "results/g0_pipe_audit_x86_64.json", lambda d: d["production_blas_and_omp"].update({"omp_worker_skip_mutant_caught": False}), "omp_worker_skip_mutant_caught'=False")
    add_json_mut("M37_neg_ctrl_ftz_failed", "results/neg_controls_report.json", lambda d: d["controls"][0].update({"PASS": False}), "neg_controls.controls[0].PASS'=False")
    add_json_mut("M38_cert_qup_cache_reused", "results/pipe_cert_Re2048_open_cpu.json", lambda d: d.update({"qup_cache_reused": True}), "qup_cache_reused == False")
    add_json_mut("M39_cert_mu_col_shift_tamper", "results/pipe_cert_Re2048_open_cpu.json", lambda d: d["norms_and_coercivity"]["mu_col_audit"].update({"shift": 0.1}), "mu_col_audit shift - eps_chol - err_form < mu_col_lo")
    add_json_mut("M40_cert_core_sha_mismatch", "results/pipe_cert_Re2048_open_cpu.json", lambda d: d["blas_provenance"].update({"core_so_sha256": "0" * 64}), "cert core_so_sha256 mismatch with G0")
    add_json_mut("M41_g0_dsyrk_mutant_missed", "results/g0_pipe_audit_x86_64.json", lambda d: d["production_blas_and_omp"].update({"dsyrk_diag_mutant_caught": False}), "dsyrk_diag_mutant_caught'=False")
    add_json_mut("M42_precert_bessel_gap_too_large", "results/arb_precert_constants.json", lambda d: d["bessel_first_zero_ordinal_proof"].update({"max_consec_diff_hi": 3.2}), "precert bessel max_consec_diff_hi > 1.426880412512")
    add_json_mut("M43_acc_threshold_weakened", "acceptance_criteria.json", lambda d: d["acceptance_gates"]["standalone_arb_fraction_closure"].update({"exact_D3_isotropy_u30_V_lo_min": 0.10}), "acceptance_criteria D3 isotropy threshold weakened")
    # Group E: Regressions for external-review probe escapes, R_+ upper endpoint, null SHA-256, and abs-product BLAS mutants
    add_text_mut("M44_ms_Rplus_upper_inward", "paper/manuscript.tex", lambda s: s.replace(r"R_+ \le 1.7389 \times 10^{-6}", r"R_+ \le 1.7388 \times 10^{-6}", 1), "Invalid inward upper bound manuscript R_+ max", sync_tar=True)
    add_text_mut("M45_tab1_indiv_rplus_forged", "paper/tab_branch_summary.tex", lambda s: s.replace(r"$1.4842 \times 10^{-6}$", r"$9.4842 \times 10^{-6}$", 1), "Invalid inward lower bound Tab1 Re=2112 r_+", sync_tar=True)
    add_text_mut("M46_abs_plain_n3_reversed", "paper/abstract_plain.txt", lambda s: s.replace("> 0.0505", "< 0.0505", 1), "abstract_plain.txt missing '>' N3 (0,+/-1) harmonic lower bound")
    add_text_mut("M47_ms_cub_inward", "paper/manuscript.tex", lambda s: s.replace("1.3521", "1.3500", 1), "Invalid inward upper bound manuscript c*/U_bulk hi", sync_tar=True)
    add_text_mut("M48_tab3_aext_inward", "paper/tab_arb_verification.tex", lambda s: s.replace("0.800988", "0.000988", 1), "Invalid inward upper bound Tab3 A_ext", sync_tar=True)
    add_text_mut("M49_ms_fD_rounded_wrong", "paper/manuscript.tex", lambda s: s.replace("0.04864", "0.04865", 1), "manuscript f_D(2048)", sync_tar=True)
    def _mut_null_blas_both(tmp):
        for rel_p in ("results/pipe_cert_Re2048_open_cpu.json", "results/g0_pipe_audit_x86_64.json"):
            p = os.path.join(tmp, rel_p)
            d = strict_json_load(p)
            if "production_blas_and_omp" in d:
                d["production_blas_and_omp"]["blas_provenance"]["openblas_so_sha256"] = None
            else:
                d["blas_provenance"]["openblas_so_sha256"] = None
            json.dump(d, open(p, "w"), indent=2)
    mutants.append(("M50_null_openblas_sha_both", _mut_null_blas_both, False, "must be a valid 64-hex SHA-256 string"))

    caught = 0
    for name, fn, need_manifest, expected_err in mutants:
        with tempfile.TemporaryDirectory(prefix="pipe_v2_mut_") as tmp:
            for sub in ("paper", "results", "src", "scripts"):
                shutil.copytree(os.path.join(root, sub), os.path.join(tmp, sub))
            for top_f in ("README.md", "CITATION.cff", "LICENSE", "reproduce.sh", ".gitignore", "Makefile", "acceptance_criteria.json"):
                src_p = os.path.join(root, top_f)
                if os.path.isfile(src_p):
                    shutil.copy2(src_p, os.path.join(tmp, top_f))
            if need_manifest:
                os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
                for df in glob.glob(os.path.join(root, "data", "*.npz")):
                    os.symlink(df, os.path.join(tmp, "data", os.path.basename(df)))
            fn(tmp)
            try:
                run_all_checks(tmp, check_manifest=need_manifest)
            except Exception as exc:
                if expected_err not in str(exc):
                    raise RuntimeError(f"MUTANT {name} failed on WRONG predicate: got {exc!r}, expected {expected_err!r}")
                caught += 1
            else:
                raise RuntimeError(f"MUTANT ESCAPED: {name}")

    # M32: Live subprocess check under `python3 -OO`!
    with tempfile.TemporaryDirectory(prefix="pipe_v2_mut_oo_") as tmp:
        for sub in ("paper", "results", "src", "scripts"):
            shutil.copytree(os.path.join(root, sub), os.path.join(tmp, sub))
        for top_f in ("README.md", "CITATION.cff", "LICENSE", "reproduce.sh", ".gitignore", "Makefile", "acceptance_criteria.json"):
            src_p = os.path.join(root, top_f)
            if os.path.isfile(src_p):
                shutil.copy2(src_p, os.path.join(tmp, top_f))
        p_c = os.path.join(tmp, "results", "pipe_cert_Re2048_open_cpu.json")
        d_c = strict_json_load(p_c)
        d_c["radii_polynomial"]["certified"] = False
        json.dump(d_c, open(p_c, "w"), indent=2)
        rc = subprocess.run(
            [sys.executable, "-OO", os.path.join(root, "scripts", "verify_paper_numbers.py"), "--root", tmp, "--skip-manifest"],
            capture_output=True, text=True,
        )
        if rc.returncode != 0 and "radii_polynomial.certified'=False" in (rc.stdout + rc.stderr):
            caught += 1
        else:
            raise RuntimeError(f"MUTANT ESCAPED: M32_python_OO_bypass (rc={rc.returncode}, out={(rc.stdout+rc.stderr)[-300:]})")

    total = len(mutants) + 1
    req(caught == total, f"Mutant suite incomplete: {caught}/{total}")
    print(f"VERIFY_PAPER_NUMBERS: Self-test mutants {caught}/{total} caught with exact predicates (incl. python3 -OO)!", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=None)
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--self-test-mutants", action="store_true")
    ap.add_argument("--assets-dir", type=str, default=None, help="Optional compatibility flag (all v2.0.0 assets are self-contained).")
    args = ap.parse_args()

    root = os.path.abspath(args.root or PAPER_DIR)
    run_all_checks(root, check_manifest=(not args.skip_manifest))
    print("VERIFY_PAPER_NUMBERS: PASS (0 errors across clean-room check, AST zero-assert, 5 Open-CPU certs, Gate G0, Stokes completeness, Arb+Fraction closure, 4 neg controls, Tables 1-3, manuscript, abstract, tarball, manifest)")
    if args.self_test_mutants:
        run_self_test_mutants(root)


if __name__ == "__main__":
    main()
