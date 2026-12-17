#!/usr/bin/env python3
"""
Deterministic exact binary-rational literal-number, outward-rounding inequality,
operator-orientation, fourth-column parity, canonical arXiv tarball byte-identity,
complete git-tracked SHA-256 provenance, dual-architecture parity, and citation
verifier for the 3D circular Hagen-Poiseuille pipe traveling-wave CAP repository
(pipe-3d-cap-cert, v1.0.0).

Supports --self-test-mutants (51 planted adversarial mutations covering literal
bounds, strict outward rounding, exact binary-rational 1-ULP checks, inequality
operator flips, all 24 Table 2 rows + parity ppm column + units, Table 1 headers,
Table 3 SASS DADD/DMUL counts & distinct Jacobian/Ecc/RO-split counts, headline
counts/Re_P/Re_m/c*/D_mask/d3/p(r_+^arch)/N3 bounds across manuscript/abstract/README,
per-point JSON flags & violation counts, full SASS opcode/role/DFMA reconciliation,
canonical arXiv tarball integrity, manifest completeness, release-asset list integrity,
canonical GitHub URL pinning, zero GPU source files, bibliography integrity, strict 3D
phrasing, and root-count fidelity) and --assets-dir for offline verification.
"""
import argparse
from fractions import Fraction
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")
TEX_DIR = os.path.join(PAPER_DIR, "paper")
sys.path.insert(0, os.path.join(PAPER_DIR, "src"))
from verify_arb_cpu_pipe import validate_sass_audit_record

CANONICAL_GITHUB_URL = "https://github.com/krisselberg/pipe-3d-cap-cert"

EXPECTED_RELEASE_ASSETS = [
    "results/pipe_mode_catalog_R128.npz",
    "results/pipe_sm80_a100_g1_battery.npz",
    "results/pipe_sm90_h100_g1_battery.npz",
    "results/pipe_spotcheck_Re2048.npz",
    "results/pipe_spotcheck_Re2112.npz",
    "results/pipe_spotcheck_Re2176.npz",
    "results/pipe_spotcheck_Re2240.npz",
    "results/pipe_spotcheck_Re2304.npz",
    "results/pipe_spotcheck_Re2048_sm90_h100.npz",
]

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
    "figures/fig3_pipe_shells_and_parity.pdf",
})

EXPECTED_SPOTCHECK_REL = {
    (2048, "sm_80"): "results/pipe_spotcheck_Re2048.npz",
    (2112, "sm_80"): "results/pipe_spotcheck_Re2112.npz",
    (2176, "sm_80"): "results/pipe_spotcheck_Re2176.npz",
    (2240, "sm_80"): "results/pipe_spotcheck_Re2240.npz",
    (2304, "sm_80"): "results/pipe_spotcheck_Re2304.npz",
    (2048, "sm_90"): "results/pipe_spotcheck_Re2048_sm90_h100.npz",
}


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


def run_audit(overrides=None, skip_sha_for_overrides=False, assets_dir=None):
    """Run full deterministic audit. Returns (ok: bool, errors: list[str])."""
    if (not __debug__) or (sys.flags.optimize != 0):
        raise RuntimeError("Refusing to run verifier under Python -O/-OO optimization.")
    overrides = overrides or {}
    errors = []

    def read_text(rel):
        if rel in overrides:
            return overrides[rel]
        with open(os.path.join(PAPER_DIR, rel)) as f:
            return f.read()

    def load_json(rel):
        return json.loads(read_text(rel))

    def _is_strict_zero(v):
        return type(v) is int and v == 0

    # 1. Enforce zero GPU source/binary files and zero duplicate root arXiv tarball
    for root, _, fnames in os.walk(PAPER_DIR):
        if "/.git" in root or "/build" in root:
            continue
        for fn in fnames:
            if fn.endswith((".cu", ".cuh", ".ptx", ".sass")):
                errors.append(f"Policy violation: GPU source/binary found in repo: {os.path.join(root, fn)}")
    if os.path.exists(os.path.join(PAPER_DIR, "pipe3d_cap_arxiv.tar.gz")):
        errors.append("Duplicate root archive 'pipe3d_cap_arxiv.tar.gz' must not exist (only paper/pipe3d_cap_arxiv.tar.gz is canonical)")

    manifest_doc = load_json("results/manifest_sha256.json")
    arb_v = load_json("results/pipe_arb_cpu_verification.json")
    precert = load_json("results/arb_precert_constants.json")
    comp_v = load_json("results/stokes_catalog_completeness.json")
    comp128_v = load_json("results/stokes_catalog_completeness_R128.json")
    sass_a = load_json("results/pipe_sm80_a100_sass_audit.json")
    sass_h = load_json("results/pipe_sm90_h100_sass_audit.json")
    c2048_a = load_json("results/pipe_cert_Re2048.json")
    c2048_h = load_json("results/pipe_cert_Re2048_sm90_h100.json")

    if arb_v.get("OVERALL_ARB_AUDIT_PASS") is not True:
        errors.append("pipe_arb_cpu_verification.json: OVERALL_ARB_AUDIT_PASS is not True")
    if (
        arb_v.get("g1_audited") is not True
        or arb_v.get("h100_parity_audited") is not True
        or arb_v.get("points_verified") != 6
        or arb_v.get("zero_heuristic_tolerances_on_theorem_bounds") is not True
        or arb_v.get("far_tail_zero_energy_mask_allowance_folded") is not True
        or arb_v.get("exact_augmented_eps_dL") is not True
        or arb_v.get("exact_collar_defect_delta_col") is not True
    ):
        errors.append("pipe_arb_cpu_verification.json missing mandatory rigor / coverage flags")
    if precert.get("ALL_PASS") is not True or precert.get("catalog_modes_amplitude_verified") != 47139:
        errors.append("arb_precert_constants.json: ALL_PASS is not True or missing all-47,139 amplitude verification")
    if (
        comp_v.get("COMPLETENESS_PASS") is not True
        or comp_v.get("mismatches")
        or not _is_strict_zero(comp_v.get("undecided_cells"))
        or not _is_strict_zero(comp_v.get("duplicate_modes"))
        or comp_v.get("arb_proved_real_modes_le_RN") != 38832
    ):
        errors.append("stokes_catalog_completeness.json: Arb completeness check failed or has undecided/duplicate modes")
    if (
        comp128_v.get("COMPLETENESS_PASS") is not True
        or comp128_v.get("mismatches")
        or not _is_strict_zero(comp128_v.get("undecided_cells"))
        or not _is_strict_zero(comp128_v.get("duplicate_modes"))
        or comp128_v.get("sectors_checked") != 1821
        or comp128_v.get("arb_cells_evaluated") != 948578
        or comp128_v.get("arb_proved_real_modes_le_RN") != 92946
    ):
        errors.append("stokes_catalog_completeness_R128.json: R<=128 Arb completeness/duplicate check failed")

    # SASS & G1 invariants (full classification map + opcode/role/DFMA reconciliation)
    for tag, s_obj in (("sm_80", sass_a), ("sm_90", sass_h)):
        s_ok, s_reasons = validate_sass_audit_record(s_obj)
        if not s_ok:
            errors.append(f"{tag} SASS audit record validation failed: {'; '.join(s_reasons)}")
    for g_tag, g_obj in (("sm_80", arb_v.get("G1", {})), ("sm_90", arb_v.get("G1_sm90", {}))):
        if (
            not g_obj
            or g_obj.get("G1_PASS") is not True
            or g_obj.get("sass_ok") is not True
            or g_obj.get("inventory_ok") is not True
            or g_obj.get("fft2d_roundtrip_entries_checked") != 12288
            or g_obj.get("ivgemm_verified_subnormal_trials") != 4
            or not _is_strict_zero(g_obj.get("total_clean_violations"))
            or not _is_strict_zero(g_obj.get("subnormal_ivgemm_violations"))
            or g_obj.get("point_ro_all_100pct") is not True
        ):
            errors.append(f"{g_tag} G1 kernel / subnormal / FFT shape / point-input RO mutant audit did not pass 100% with 0 violations")

    # Manifest completeness, exact file_count, exact release assets, canonical tarball, and git-tracked completeness
    manifest = manifest_doc.get("files", {})
    if not manifest:
        errors.append("results/manifest_sha256.json has empty files map")
    if manifest_doc.get("file_count") != len(manifest):
        errors.append(f"manifest file_count={manifest_doc.get('file_count')} != len(files)={len(manifest)}")
    rel_assets_raw = manifest_doc.get("github_release_assets")
    if (
        not isinstance(rel_assets_raw, list)
        or len(rel_assets_raw) != len(EXPECTED_RELEASE_ASSETS)
        or len(set(rel_assets_raw)) != len(EXPECTED_RELEASE_ASSETS)
        or set(rel_assets_raw) != set(EXPECTED_RELEASE_ASSETS)
    ):
        errors.append(f"manifest github_release_assets must match exact {len(EXPECTED_RELEASE_ASSETS)} expected release assets")
    release_asset_set = set(EXPECTED_RELEASE_ASSETS)

    required_manifest_files = [
        ".gitignore",
        "acceptance_criteria.json",
        "CITATION.cff",
        "LICENSE",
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
        "src/pipe_poly_basis.py",
        "src/verify_arb_cpu_pipe.py",
        "scripts/diff_rerun_vs_locked.py",
        "scripts/make_tables_and_figs.py",
        "scripts/verify_precert_constants_arb.py",
        "scripts/verify_stokes_catalog_completeness.py",
        "scripts/verify_paper_numbers.py",
        "scripts/lock_manifest.py",
        "results/arb_precert_constants.json",
        "results/stokes_catalog_completeness.json",
        "results/stokes_catalog_completeness_R128.json",
        "results/pipe_cert_Re2048.json",
        "results/pipe_cert_Re2112.json",
        "results/pipe_cert_Re2176.json",
        "results/pipe_cert_Re2240.json",
        "results/pipe_cert_Re2304.json",
        "results/pipe_cert_Re2048_sm90_h100.json",
        "results/pipe_sm80_a100_sass_audit.json",
        "results/pipe_sm90_h100_sass_audit.json",
        "results/pipe_arb_cpu_verification.json",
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
        "paper/figures/fig3_pipe_shells_and_parity.pdf",
        "paper/figures/fig3_pipe_shells_and_parity.png",
        EXPECTED_ARXIV_TARBALL,
    ] + list(EXPECTED_RELEASE_ASSETS)
    for req_m in required_manifest_files:
        if req_m not in manifest:
            errors.append(f"Missing required entry in manifest_sha256.json: {req_m}")
    # Require EVERY git-tracked file (except results/manifest_sha256.json and .gitignore) to be listed in manifest_sha256.json!
    if os.path.isdir(os.path.join(PAPER_DIR, ".git")):
        r_ls = subprocess.run(["git", "ls-files"], cwd=PAPER_DIR, capture_output=True, text=True)
        if r_ls.returncode == 0:
            tracked_set = {ln.strip() for ln in r_ls.stdout.splitlines() if ln.strip()}
            unmanifested = sorted(tracked_set - set(manifest.keys()) - {"results/manifest_sha256.json", ".gitignore"})
            if unmanifested:
                errors.append(f"Git-tracked file(s) missing from manifest_sha256.json: {unmanifested}")

    for rel, expected_sha in manifest.items():
        if rel in overrides:
            if skip_sha_for_overrides:
                continue
            ov_val = overrides[rel]
            ov_bytes = ov_val if isinstance(ov_val, bytes) else ov_val.encode()
            actual_sha = hashlib.sha256(ov_bytes).hexdigest()
        else:
            p_abs = os.path.join(PAPER_DIR, rel)
            if not os.path.exists(p_abs) and assets_dir and rel in release_asset_set:
                cand = os.path.join(assets_dir, os.path.basename(rel))
                if os.path.exists(cand):
                    p_abs = cand
            if not os.path.exists(p_abs):
                errors.append(f"Missing manifest file on disk: {rel}")
                continue
            actual_sha = sha256_file(p_abs)
        if actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected_sha[:12]} got {actual_sha[:12]}")

    # 1b. Canonical arXiv tarball inspection (exact 9 members, normalized uid/gid, zero ._*, byte-identical to paper/!)
    tar_abs = os.path.join(PAPER_DIR, EXPECTED_ARXIV_TARBALL)
    try:
        if EXPECTED_ARXIV_TARBALL in overrides:
            raw_t = overrides[EXPECTED_ARXIV_TARBALL]
            raw_tb = raw_t if isinstance(raw_t, bytes) else raw_t.encode()
            tf_ctx = tarfile.open(fileobj=io.BytesIO(raw_tb), mode="r:gz")
        else:
            if not os.path.isfile(tar_abs):
                raise FileNotFoundError(f"Missing canonical archive {EXPECTED_ARXIV_TARBALL}")
            tf_ctx = tarfile.open(tar_abs, mode="r:gz")
        with tf_ctx as tf:
            members = tf.getmembers()
            names = [m.name for m in members]
            if len(names) != len(set(names)):
                errors.append(f"{EXPECTED_ARXIV_TARBALL} contains duplicate member names")
            if any(os.path.basename(nm).startswith("._") for nm in names):
                errors.append(f"{EXPECTED_ARXIV_TARBALL} contains AppleDouble ._* member")
            name_set = set(names)
            if name_set != EXPECTED_ARXIV_MEMBERS:
                extra = sorted(name_set - EXPECTED_ARXIV_MEMBERS)
                missing = sorted(EXPECTED_ARXIV_MEMBERS - name_set)
                errors.append(f"{EXPECTED_ARXIV_TARBALL} member mismatch: extra={extra}, missing={missing}")
            for m in members:
                if not m.isfile():
                    errors.append(f"{EXPECTED_ARXIV_TARBALL} member {m.name!r} is not a regular file")
                    continue
                if m.uid != 0 or m.gid != 0:
                    errors.append(f"{EXPECTED_ARXIV_TARBALL} member {m.name!r} non-normalized uid/gid ({m.uid}/{m.gid})")
                if m.name in EXPECTED_ARXIV_MEMBERS:
                    src_disk = os.path.join(TEX_DIR, m.name)
                    if not os.path.isfile(src_disk):
                        errors.append(f"Missing working source paper/{m.name} for tarball comparison")
                    else:
                        tar_bytes = tf.extractfile(m).read()
                        disk_bytes = open(src_disk, "rb").read()
                        if tar_bytes != disk_bytes:
                            errors.append(f"{EXPECTED_ARXIV_TARBALL} member '{m.name}' is NOT byte-identical to paper/{m.name}!")
    except Exception as exc:
        errors.append(f"Canonical arXiv tarball {EXPECTED_ARXIV_TARBALL} failed verification: {type(exc).__name__}: {exc}")

    # 2. Validate ALL 6 per-point JSON records, flags, zero-violation counts, arch/Re_P labels, and spotcheck SHA bindings!
    pts = arb_v.get("branch_points_sm80", [])
    h100_pt = arb_v.get("h100_sm90_parity_Re2048")
    parity_sum = arb_v.get("dual_arch_parity_summary", {})
    if len(pts) != 5:
        errors.append(f"Expected 5 points in branch_points_sm80, got {len(pts)}")
    else:
        got_re = [int(p.get("Re_P", -1)) for p in pts]
        if got_re != [2048, 2112, 2176, 2240, 2304]:
            errors.append(f"branch_points_sm80 Re_P list {got_re} != [2048, 2112, 2176, 2240, 2304]")
        for p in pts:
            if p.get("arch") != "sm_80":
                errors.append(f"branch_points_sm80 Re={p.get('Re_P')} has arch={p.get('arch')!r} != 'sm_80'")
    if not isinstance(h100_pt, dict) or int(h100_pt.get("Re_P", -1)) != 2048 or h100_pt.get("arch") != "sm_90":
        errors.append("Missing or mislabeled h100_sm90_parity_Re2048 (must have Re_P=2048, arch='sm_90')")
    if (
        not isinstance(parity_sum, dict)
        or parity_sum.get("PARITY_PASS") is not True
        or parity_sum.get("sm90_full_closure") is not True
        or parity_sum.get("spotcheck_shas_distinct") is not True
    ):
        errors.append("dual_arch_parity_summary missing PARITY_PASS / sm90_full_closure / spotcheck_shas_distinct")

    all_6_pts = list(pts) + ([h100_pt] if isinstance(h100_pt, dict) else [])
    for p in all_6_pts:
        pt_lbl = f"Re={p.get('Re_P')}({p.get('arch')})"
        for bflag in (
            "POINT_AUDIT_PASS", "vg_ok", "Q3_PD_arb", "thm_closed_arb", "G3_PASS_arb",
            "archived_rp_ok", "cap_sq_lb_audited_for_closure", "cap_sq_lb_has_gt40",
        ):
            if p.get(bflag) is not True:
                errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: {bflag}={p.get(bflag)!r} is not True")
        for vk in (
            "residual_violations", "jacobian_violations", "jacobian_small_reach_violations",
            "ecc_lcc_jac_violations", "ac_rownorm_violations", "fartail_upper_violations",
            "cap_sq_lb_violations", "ecc_jrad_violations",
        ):
            if not _is_strict_zero(p.get(vk)):
                errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: {vk}={p.get(vk)!r} != 0")
        if p.get("pin_res_hi") != 0.0:
            errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: pin_res_hi={p.get('pin_res_hi')!r} != 0.0")
        for pos_k in ("Q3_sylvester_d3_lo", "disc_aug_arb_lo", "r_star", "r_plus_lo", "u_star_01_V_lo"):
            val = p.get(pos_k)
            if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0):
                errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: {pos_k}={val!r} must be finite > 0")
        for neg_k in ("p_archived_v120_r_plus_arb_hi", "p_archived_v120_r_plus_exported_hi", "p_exported_r_plus_lo_arb_hi", "p_rstar_arb_hi"):
            val = p.get(neg_k)
            if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val < 0.0):
                errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: {neg_k}={val!r} must be finite < 0")
        for cnt_k, exp_v in (
            ("residual_spot_unique_orbits", 32),
            ("jacobian_spot_entries", 120),
            ("jacobian_spot_small_reach_entries", 40),
            ("ecc_lcc_jac_checked", 240),
            ("ac_rownorm_checked", 48),
            ("fartail_upper_checked", 32),
            ("fartail_zero_reach_checked", 4),
            ("ecc_jrad_checked", 384),
            ("ecc_unique_coords_checked", 384),
        ):
            if p.get(cnt_k) != exp_v:
                errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: {cnt_k}={p.get(cnt_k)!r} != {exp_v}")
        # Bind spotcheck_sha256 directly to manifest_sha256.json!
        sp_rel = EXPECTED_SPOTCHECK_REL.get((int(p.get("Re_P", -1)), p.get("arch")))
        if sp_rel and sp_rel in manifest:
            if p.get("spotcheck_sha256") != manifest[sp_rel]:
                errors.append(f"pipe_arb_cpu_verification.json {pt_lbl}: spotcheck_sha256 != manifest[{sp_rel}]")

    # 3. Load text documents and enforce canonical URL, release tag, & LaTeX formatting hygiene
    manuscript = read_text("paper/manuscript.tex")
    tab1 = read_text("paper/tab_branch_summary.tex")
    tab2 = read_text("paper/tab_shell_coercivity.tex")
    tab3 = read_text("paper/tab_arb_verification.tex")
    abs_plain = read_text("paper/abstract_plain.txt")
    bib = read_text("paper/references.bib")
    readme = read_text("README.md")
    cff = read_text("CITATION.cff")
    repro = read_text("reproduce.sh")

    for name, txt in [
        ("manuscript.tex", manuscript),
        ("tab_branch_summary.tex", tab1),
        ("tab_shell_coercivity.tex", tab2),
        ("tab_arb_verification.tex", tab3),
        ("abstract_plain.txt", abs_plain),
        ("README.md", readme),
        ("CITATION.cff", cff),
        ("reproduce.sh", repro),
    ]:
        if name.endswith(".tex") and re.search(r"(?<!\\)(?<!\{)(?<!n)!", txt):
            errors.append(f"Prose exclamation mark found in {name}")
        for m_gh in re.finditer(r"https?://github\.com/([^/\s\"'`]+)/pipe-3d-cap-cert", txt, re.I):
            if m_gh.group(1) != "krisselberg":
                errors.append(f"Non-canonical GitHub owner '{m_gh.group(1)}' in {name}")
    for tb_name, tb_txt in [("manuscript.tex", manuscript), ("abstract_plain.txt", abs_plain), ("README.md", readme)]:
        if "not recomputed on CPU" not in tb_txt:
            errors.append(f"Missing explicit trust-boundary statement ('not recomputed on CPU') in {tb_name}")
    for ver_name, ver_txt in [("manuscript.tex", manuscript), ("README.md", readme), ("reproduce.sh", repro)]:
        if "v1.0.0" not in ver_txt:
            errors.append(f"Missing release tag 'v1.0.0' in {ver_name}")
        if re.search(r"\bv1\.1\.[01]\b|\bv1\.2\.[0123]\b", ver_txt):
            errors.append(f"Stale v1.1.x / v1.2.x release tag found in {ver_name}")
    for td_name, td_txt in [("manuscript.tex", manuscript), ("abstract_plain.txt", abs_plain)]:
        if "strictly three-dimensional" not in td_txt:
            errors.append(f"Missing required phrase 'strictly three-dimensional' in {td_name}")
        if "strictly two-dimensional" in td_txt:
            errors.append(f"Forbidden corrupted phrase 'strictly two-dimensional' in {td_name}")
    for url_doc_name, url_doc_txt in [
        ("manuscript.tex", manuscript),
        ("README.md", readme),
        ("CITATION.cff", cff),
        ("reproduce.sh", repro),
    ]:
        if CANONICAL_GITHUB_URL not in url_doc_txt:
            errors.append(f"Missing canonical URL '{CANONICAL_GITHUB_URL}' in {url_doc_name}")

    # Abstract length check (<= 1,830 target, <= 1,920 arXiv limit)
    if len(abs_plain.strip()) > 1830:
        errors.append(f"abstract_plain.txt exceeds 1830 chars ({len(abs_plain.strip())})")

    # 4. Exact binary-rational outward-rounding & operator checks on Tables 1, 2, 3, README, manuscript, and abstract!
    def verify_frac(label, printed_str, exact_val, direction, rel_tol=2e-3):
        val_frac = parse_latex_fraction(printed_str)
        exact_frac = Fraction.from_float(float(exact_val))
        if direction == "le" and val_frac < exact_frac:
            errors.append(f"Invalid inward upper bound {label}: printed {printed_str} < exact binary64 {exact_val!r}")
        elif direction == "ge" and val_frac > exact_frac:
            errors.append(f"Invalid inward lower bound {label}: printed {printed_str} > exact binary64 {exact_val!r}")
        val_fl = float(val_frac)
        denom = max(abs(float(exact_val)), 1e-30)
        if abs(val_fl - float(exact_val)) / denom > rel_tol:
            errors.append(f"Numeric drift {label}: printed {val_fl} vs exact {exact_val}")

    # 4a. Table 1 header operators & all 5 rows
    for req_t1_hdr in (
        r"$\lambda_{\min}(Q_3)\ge$", r"$K_0\le$", r"$\|F\|_{V^*}\le$", r"$Y_0\le$",
        r"$Z_1\le$", r"$Z_2\le$", r"$\Delta\ge$", r"$Z_1+Z_2 r^*\le$",
    ):
        if req_t1_hdr not in tab1:
            errors.append(f"Tab1 header missing exact operator '{req_t1_hdr}'")
    t1_rows = {}
    for line in tab1.splitlines():
        m_r = re.match(r"^\s*(2048|2112|2176|2240|2304)\s*&(.+)\\\\\s*$", line)
        if m_r:
            re_i = int(m_r.group(1))
            cols = [c.strip().strip("$") for c in m_r.group(2).split("&")]
            t1_rows[re_i] = cols
    for p in pts:
        re_i = int(p["Re_P"])
        if re_i not in t1_rows or len(t1_rows[re_i]) != 12:
            errors.append(f"Tab1 missing or malformed row for Re_P={re_i}")
            continue
        cols = t1_rows[re_i]
        re_m_mid = 0.5 * (p["Re_m_enclosure"][0] + p["Re_m_enclosure"][1])
        c_ub_mid = 0.5 * (p["c_over_U_bulk_enclosure"][0] + p["c_over_U_bulk_enclosure"][1])
        if abs(float(parse_latex_fraction(cols[0])) - re_m_mid) > 0.15:
            errors.append(f"Tab1 Re={re_i} Re_m mismatch: {cols[0]} vs {re_m_mid:.2f}")
        if abs(float(parse_latex_fraction(cols[1])) - c_ub_mid) > 0.002:
            errors.append(f"Tab1 Re={re_i} c*/U_b mismatch: {cols[1]} vs {c_ub_mid:.4f}")
        verify_frac(f"Tab1 Re={re_i} lam_Q3", cols[2], p["lam_min_Q3_lo"], "ge", 5e-4)
        verify_frac(f"Tab1 Re={re_i} K0", cols[3], p["K0_arb_hi"], "le", 5e-4)
        verify_frac(f"Tab1 Re={re_i} ||F||", cols[4], p["res_Vstar_hi"], "le", 5e-3)
        verify_frac(f"Tab1 Re={re_i} Y0", cols[5], p["Y0_arb_hi"], "le", 5e-3)
        verify_frac(f"Tab1 Re={re_i} Z1", cols[6], p["Z1_aug_arb_hi"], "le", 5e-4)
        verify_frac(f"Tab1 Re={re_i} Z2", cols[7], p["Z2_arb_hi"], "le", 2e-3)
        verify_frac(f"Tab1 Re={re_i} disc", cols[8], p["disc_aug_arb_lo"], "ge", 5e-4)
        verify_frac(f"Tab1 Re={re_i} r*", cols[9], p["r_star"], "le", 2e-3)
        verify_frac(f"Tab1 Re={re_i} contr", cols[10], p["contr_arb_hi"], "le", 2e-3)
        z1_f = parse_latex_fraction(cols[6]); z2_f = parse_latex_fraction(cols[7])
        rs_f = parse_latex_fraction(cols[9]); ct_f = parse_latex_fraction(cols[10])
        if z1_f + z2_f * rs_f > ct_f:
            errors.append(f"Tab1 Re={re_i} printed Z1+Z2*r* ({float(z1_f + z2_f * rs_f):.6f}) exceeds printed contr ({float(ct_f):.6f})")
        m_c = re.match(r"^\[([0-9.]+),\\,\s*([0-9.]+)\]$", cols[11])
        if not m_c:
            errors.append(f"Tab1 Re={re_i} malformed c* enclosure: {cols[11]}")
        else:
            verify_frac(f"Tab1 Re={re_i} c_lo", m_c.group(1), p["c_enclosure"][0], "ge", 5e-6)
            verify_frac(f"Tab1 Re={re_i} c_hi", m_c.group(2), p["c_enclosure"][1], "le", 5e-6)

    # 4b. README.md summary table (all 5 points, outward-rounded)
    rd_rows = {}
    for line in readme.splitlines():
        m_rd = re.match(r"^\|\s*(2048|2112|2176|2240|2304)\s*\|(.+)\|\s*$", line)
        if m_rd:
            rd_rows[int(m_rd.group(1))] = [c.strip() for c in m_rd.group(2).split("|")]
    for p in pts:
        re_i = int(p["Re_P"])
        if re_i not in rd_rows or len(rd_rows[re_i]) != 11:
            errors.append(f"README.md missing or malformed summary row for Re_P={re_i}")
            continue
        rc = rd_rows[re_i]
        verify_frac(f"README Re={re_i} lam_Q3", rc[2], p["lam_min_Q3_lo"], "ge", 1e-3)
        verify_frac(f"README Re={re_i} K0", rc[3], p["K0_arb_hi"], "le", 1e-3)
        verify_frac(f"README Re={re_i} ||F||", rc[4], p["res_Vstar_hi"], "le", 5e-3)
        verify_frac(f"README Re={re_i} Z1", rc[5], p["Z1_aug_arb_hi"], "le", 1e-3)
        verify_frac(f"README Re={re_i} disc", rc[6], p["disc_aug_arb_lo"], "ge", 2e-3)
        verify_frac(f"README Re={re_i} r*", rc[7], p["r_star"], "le", 2e-3)
        verify_frac(f"README Re={re_i} contr", rc[8], p["contr_arb_hi"], "le", 2e-3)
        m_rc = re.match(r"^\[([0-9.]+),\s*([0-9.]+)\]$", rc[9])
        if not m_rc:
            errors.append(f"README Re={re_i} malformed c* enclosure: {rc[9]}")
        else:
            verify_frac(f"README Re={re_i} c_lo", m_rc.group(1), p["c_enclosure"][0], "ge", 5e-6)
            verify_frac(f"README Re={re_i} c_hi", m_rc.group(2), p["c_enclosure"][1], "le", 5e-6)
        verify_frac(f"README Re={re_i} nl_ratio", rc[10], p["non_laminar_ratio_lo"], "ge", 1e-2)

    # 4c. Table 2: ALL 24 rows, exact inequality operators (\le vs \ge), AND 4th column (Rel. diff. ppm) + units!
    num_pat = r"([+-]?\d+(?:\.\d+)?(?:\s*\\times\s*10\^(?:\{[+-]?\d+\}|[+-]?\d))?)"
    if r"Rel.\ diff.\ (ppm)" not in tab2:
        errors.append("Tab2 header missing exact unit 'Rel.\\ diff.\\ (ppm)'")
    p2048_a = pts[0]
    nc_a = c2048_a["norms_and_coercivity"]; nc_h = c2048_h["norms_and_coercivity"]
    cs_a = c2048_a["constants"]; cs_h = c2048_h["constants"]

    def check_tab2_dual(lbl_pat, ex_a, ex_h, direction, rel_tol=2e-3, is_cpu_identical=False):
        m = re.search(lbl_pat + r"[^&]*&\s*\$" + num_pat + r"\$\s*&\s*\$" + num_pat + r"\$\s*&\s*([^\\]+?)\\\\", tab2)
        if not m:
            errors.append(f"Tab2 missing expected dual-arch row (or flipped operator) matching {lbl_pat}")
            return
        verify_frac(f"Tab2 sm80 {lbl_pat}", m.group(1), ex_a, direction, rel_tol)
        verify_frac(f"Tab2 sm90 {lbl_pat}", m.group(2), ex_h, direction, rel_tol)
        col4 = m.group(3).strip()
        if is_cpu_identical:
            if col4 != "identical by construction (CPU)":
                errors.append(f"Tab2 {lbl_pat} col4 expected 'identical by construction (CPU)', got {col4!r}")
        else:
            m4 = re.match(r"^\$([0-9]+(?:\.[0-9]+)?)\$$", col4)
            if not m4:
                errors.append(f"Tab2 {lbl_pat} col4 malformed ppm cell: {col4!r}")
            else:
                fa = Fraction.from_float(float(ex_a)); fh = Fraction.from_float(float(ex_h))
                exact_ppm = Fraction(0) if (fa == 0 and fh == 0) else abs(fa - fh) * Fraction(1000000) / max(abs(fa), abs(fh))
                printed_ppm = Fraction(m4.group(1))
                if printed_ppm < exact_ppm:
                    errors.append(f"Tab2 {lbl_pat} col4 inward ppm bound: printed {m4.group(1)} < exact {float(exact_ppm):.6f}")
                if float(printed_ppm - exact_ppm) > 0.02:
                    errors.append(f"Tab2 {lbl_pat} col4 ppm drift: printed {m4.group(1)} vs exact {float(exact_ppm):.6f}")

    # Bind ALL 24 rows of Table 2 INCLUDING exact \le / \ge operator on every single row AND exact 4th parity column!
    check_tab2_dual(r"C_4\^2 \\le", cs_a["C4_sq_hi"], cs_h["C4_sq_hi"], "le", 5e-5, is_cpu_identical=True)
    check_tab2_dual(r"S_\{\\max\}\(U_0\) \\le", cs_a["S_max_hi"], cs_h["S_max_hi"], "le", 5e-5)
    check_tab2_dual(r"\\alpha_\{\\mathrm\{col\}\} \\ge", cs_a["alpha_col_lo"], cs_h["alpha_col_lo"], "ge", 5e-5)
    check_tab2_dual(r"\\alpha_\{\\infty\} \\ge", cs_a["alpha_inf_lo"], cs_h["alpha_inf_lo"], "ge", 5e-5)
    check_tab2_dual(r"\\\|F\(\\bar\{u\},\\bar\{c\}\)\\\|_\{V\^\*\} \\le", p2048_a["res_Vstar_hi"], h100_pt["res_Vstar_hi"], "le", 5e-3, is_cpu_identical=True)
    check_tab2_dual(r"E_\{cc\} = \\\|I_c - A_c L_\{cc\}\\\|_F \\le", nc_a["E_cc_hi"], nc_h["E_cc_hi"], "le", 2e-3)
    check_tab2_dual(r"\\\|A_c\\\|_2 \\le", nc_a["norm_Ac_hi"], nc_h["norm_Ac_hi"], "le", 5e-4)
    check_tab2_dual(r"\\\|L_\{\\mathrm\{col\},c\}\\\|_2 \\le", p2048_a["norm_Lcolc_hi"], h100_pt["norm_Lcolc_hi"], "le", 5e-5)
    check_tab2_dual(r"\\\|A_c L_\{c,\\mathrm\{col\}\}\\\|_2 \\le", p2048_a["norm_X_hi"], h100_pt["norm_X_hi"], "le", 5e-5)
    check_tab2_dual(r"d_\{1,\\mathrm\{ext\}\} = \\\|L_\{\\mathrm\{ext\},c\}\\\|_2 \\le", nc_a["d1_ext_hi"], nc_h["d1_ext_hi"], "le", 5e-5)
    check_tab2_dual(r"d_\{2,c,\\mathrm\{ext\}\} = \\\|A_c L_\{c,\\mathrm\{ext\}\}\\\|_2 \\le", nc_a["d2_c_ext_hi"], nc_h["d2_c_ext_hi"], "le", 5e-5)
    check_tab2_dual(r"\\\|R_\{\\mathrm\{off\}\}\\\|_F \\le", nc_a["R_off_hi"], nc_h["R_off_hi"], "le", 2e-3)
    check_tab2_dual(r"\\\|W_\{c,\\mathrm\{col\}\}\^T\\\|_2 \\le", nc_a["norm_Wccol_hi"], nc_h["norm_Wccol_hi"], "le", 5e-4)
    check_tab2_dual(r"\\\|W\\\|_2 \\le", p2048_a["norm_W_arb_hi"], h100_pt["norm_W_arb_hi"], "le", 5e-4)
    check_tab2_dual(r"\\mu_\{\\mathrm\{col\}\}\(\\tau\) \\ge", nc_a["mu_col_lo"], nc_h["mu_col_lo"], "ge", 5e-5)
    check_tab2_dual(r"\\delta_\{\\mathrm\{col\}\} \\le", p2048_a["delta_col_arb_hi"], h100_pt["delta_col_arb_hi"], "le", 2e-3)
    check_tab2_dual(r"\\mu_\{\\mathrm\{col\}\}\^\{\\mathrm\{eff\}\} \\ge", p2048_a["q22_eff_arb_lo"], h100_pt["q22_eff_arb_lo"], "ge", 5e-5)
    check_tab2_dual(r"c_\{\\mathrm\{far,ub\}\} \\le", p2048_a["c_far_ub_arb_hi"], h100_pt["c_far_ub_arb_hi"], "le", 2e-3, is_cpu_identical=True)
    check_tab2_dual(r"d_\{1,\\infty\} \\le", p2048_a["d1_inf_exact_arb_hi"], h100_pt["d1_inf_exact_arb_hi"], "le", 5e-5)
    check_tab2_dual(r"d_\{2,c,\\infty\} \\le", p2048_a["d2_c_inf_exact_arb_hi"], h100_pt["d2_c_inf_exact_arb_hi"], "le", 5e-5)
    check_tab2_dual(r"d_\{2,\\mathrm\{col\},\\infty\} \\le", p2048_a["d2_col_inf_exact_arb_hi"], h100_pt["d2_col_inf_exact_arb_hi"], "le", 5e-5)
    check_tab2_dual(r"\\lambda_\{\\min\}\(Q_3\) \\ge", p2048_a["lam_min_Q3_lo"], h100_pt["lam_min_Q3_lo"], "ge", 5e-5)
    check_tab2_dual(r"K_0 \\le", p2048_a["K0_arb_hi"], h100_pt["K0_arb_hi"], "le", 5e-4)
    check_tab2_dual(r"Certified radius \$r\^\*", p2048_a["r_star"], h100_pt["r_star"], "le", 2e-3)

    # 4d. Comprehensive headline numbers, counts, intervals, operators & units across manuscript.tex, abstract_plain.txt, tab_arb_verification.tex, tab_shell_coercivity.tex, & README.md!
    r_star_min_exact = min(float(p["r_star"]) for p in pts)
    r_star_max_exact = max(float(p["r_star"]) for p in pts)
    r_plus_min_exact = min(float(p["r_plus_lo"]) for p in pts)
    r_plus_max_exact = max(float(p["r_plus_lo"]) for p in pts)
    c_rad_max_exact = max(float(p["c_radius_hi"]) for p in pts)
    c_lo_min_exact = min(float(p["c_enclosure"][0]) for p in pts)
    c_hi_max_exact = max(float(p["c_enclosure"][1]) for p in pts)
    re_m_min_exact = min(float(p["Re_m_enclosure"][0]) for p in pts)
    re_m_max_exact = max(float(p["Re_m_enclosure"][1]) for p in pts)
    uV_min_exact = min(float(p["u_star_V_lo"]) for p in pts)
    nl_ratio_min_exact = min(float(p["non_laminar_ratio_lo"]) for p in pts)
    az_ratio_min_exact = min(float(p["azimuthal_3d_ratio_lo"]) for p in pts)
    ax_ratio_min_exact = min(float(p["axial_3d_ratio_lo"]) for p in pts)
    u01_min_exact = min(float(p["u_star_01_V_lo"]) for p in pts)
    dmask_max_exact = max(float(p["far_mask_charge_D_arb_hi"]) for p in all_6_pts)
    d3_min_exact = min(float(p["Q3_sylvester_d3_lo"]) for p in all_6_pts)
    parch_max_exact = max(float(p["p_archived_v120_r_plus_arb_hi"]) for p in all_6_pts)

    # Count of waves ("five isolated" / "five certified isolated", reject "four/six/seven") & exact Re_P set
    for lbl, txt in (("manuscript.tex", manuscript), ("abstract_plain.txt", abs_plain)):
        if "five isolated" not in txt.lower():
            errors.append(f"{lbl} missing 'five isolated' wave count")
        if re.search(r"\b(four|six|seven)\s+(?:certified\s+)?isolated\b", txt, re.I):
            errors.append(f"{lbl} contains corrupted wave count (four/six/seven isolated)")
    if "five certified isolated" not in readme.lower() or "five fixed" not in readme.lower():
        errors.append("README.md missing 'five certified isolated' / 'five fixed' wave count")
    if re.search(r"\b(four|six|seven)\s+(?:certified\s+isolated|isolated|fixed)\b", readme, re.I):
        errors.append("README.md contains corrupted wave count (four/six/seven)")
    rep_sets = re.findall(r"\\ReNum_P\s*\\in\s*\\\{([^}]*)\\\}", manuscript)
    five_sets = []
    allowed_re = {2048, 2112, 2176, 2240, 2304}
    for idx_rs, body_rs in enumerate(rep_sets):
        nums_rs = [int(x) for x in re.findall(r"\d+", body_rs)]
        if not nums_rs or any(x not in allowed_re for x in nums_rs):
            errors.append(f"manuscript.tex Re_P set #{idx_rs+1} contains unexpected Re_P value: {nums_rs}")
        if len(nums_rs) == 5:
            five_sets.append(nums_rs)
            if nums_rs != [2048, 2112, 2176, 2240, 2304]:
                errors.append(f"manuscript.tex Re_P 5-element set #{idx_rs+1} mismatch: {nums_rs}")
    if len(five_sets) < 4:
        errors.append(f"manuscript.tex expected >=4 full 5-point Re_P sets, found {len(five_sets)}")
    for idx_ri, (a_ri, b_ri) in enumerate(re.findall(r"\\ReNum_P\s*\\in\s*\[(\d+),\s*(\d+)\]", manuscript)):
        if (int(a_ri), int(b_ri)) != (2048, 2304):
            errors.append(f"manuscript.tex Re_P range #{idx_ri+1} mismatch: [{a_ri}, {b_ri}] != [2048, 2304]")
    if "Re_P in {2048, 2112, 2176, 2240, 2304}" not in abs_plain:
        errors.append("abstract_plain.txt missing exact Re_P set {2048, 2112, 2176, 2240, 2304}")
    if r"\mathrm{Re}_P \in \{2048, 2112, 2176, 2240, 2304\}" not in readme:
        errors.append("README.md missing exact Re_P set {2048, 2112, 2176, 2240, 2304}")

    # Re_m global range in manuscript abstract, abstract_plain, and README
    for lbl, pat, txt in (
        ("manuscript abstract Re_m", r"\\ReNum_m\s*\\in\s*\[([0-9.]+),\s*([0-9.]+)\]", manuscript),
        ("abstract_plain Re_m", r"Re_m\s+in\s+\[([0-9.]+),\s*([0-9.]+)\]", abs_plain),
        ("README Re_m", r"\\mathrm\{Re\}_m\s*\\in\s*\[([0-9.]+),\s*([0-9.]+)\]", readme),
    ):
        m_rem = re.search(pat, txt)
        if not m_rem:
            errors.append(f"{lbl} range missing")
        else:
            verify_frac(f"{lbl} lo", m_rem.group(1), re_m_min_exact, "ge", 5e-4)
            verify_frac(f"{lbl} hi", m_rem.group(2), re_m_max_exact, "le", 5e-4)

    # Global c* range in manuscript abstract AND abstract_plain.txt (reject shifted or collapsed intervals!)
    m_cs_tex = re.search(r"c\^\*\s*\\in\s*\[([0-9.]+),\\,\s*([0-9.]+)\]", manuscript)
    if not m_cs_tex:
        errors.append("manuscript.tex abstract missing global c* interval '[lo, hi]'")
    else:
        verify_frac("manuscript abstract c* min", m_cs_tex.group(1), c_lo_min_exact, "ge", 5e-6)
        verify_frac("manuscript abstract c* max", m_cs_tex.group(2), c_hi_max_exact, "le", 5e-6)
    m_cs_pl = re.search(r"c\^\*\s+in\s+\[([0-9.]+),\s*([0-9.]+)\]", abs_plain)
    if not m_cs_pl:
        errors.append("abstract_plain.txt missing global c* interval '[lo, hi]'")
    else:
        verify_frac("abstract_plain c* min", m_cs_pl.group(1), c_lo_min_exact, "ge", 5e-6)
        verify_frac("abstract_plain c* max", m_cs_pl.group(2), c_hi_max_exact, "le", 5e-6)
    # Theorem 1.1(ii) individual endpoint c* intervals at Re=2048 and Re=2304
    m_c2048 = re.search(r"from \$c\^\*\s*\\in\s*\[([0-9.]+),\\,\s*([0-9.]+)\]\$ at \$\\ReNum_P = 2048\$ to \$c\^\*\s*\\in\s*\[([0-9.]+),\\,\s*([0-9.]+)\]\$ at \$\\ReNum_P = 2304\$", manuscript)
    if not m_c2048:
        errors.append("manuscript.tex Theorem 1.1(ii) missing Re=2048 / Re=2304 c* endpoint intervals")
    else:
        verify_frac("Thm 1.1(ii) c*(2048) lo", m_c2048.group(1), pts[0]["c_enclosure"][0], "ge", 5e-6)
        verify_frac("Thm 1.1(ii) c*(2048) hi", m_c2048.group(2), pts[0]["c_enclosure"][1], "le", 5e-6)
        verify_frac("Thm 1.1(ii) c*(2304) lo", m_c2048.group(3), pts[-1]["c_enclosure"][0], "ge", 5e-6)
        verify_frac("Thm 1.1(ii) c*(2304) hi", m_c2048.group(4), pts[-1]["c_enclosure"][1], "le", 5e-6)

    # r* range in manuscript & abstract_plain
    m_abs_r = re.search(r"r\^\*\s*\\in\s*\[" + num_pat + r",\\,\s*" + num_pat + r"\]", manuscript)
    if not m_abs_r:
        errors.append("manuscript.tex missing expected abstract r* range 'r^* \\in [lo, hi]'")
    else:
        verify_frac("manuscript abstract r* min", m_abs_r.group(1), r_star_min_exact, "ge", 5e-4)
        verify_frac("manuscript abstract r* max", m_abs_r.group(2), r_star_max_exact, "le", 5e-4)
    m_pl_r = re.search(r"r\^\*\s+in\s+\[([0-9.]+)\s*x\s*10\^(-?\d+),\s*([0-9.]+)\s*x\s*10\^(-?\d+)\]", abs_plain)
    if not m_pl_r:
        errors.append("abstract_plain.txt missing expected r* range")
    else:
        verify_frac("abstract_plain r* min", f"{m_pl_r.group(1)}e{m_pl_r.group(2)}", r_star_min_exact, "ge", 5e-4)
        verify_frac("abstract_plain r* max", f"{m_pl_r.group(3)}e{m_pl_r.group(4)}", r_star_max_exact, "le", 5e-4)

    # Speed half-width in BOTH LaTeX manuscript (abstract + Thm 1.1(ii)) AND abstract_plain.txt!
    m_ms_hw = re.findall(r"half-width\s*\$[^$]*\\le\s*" + num_pat + r"\$", manuscript)
    if len(m_ms_hw) < 2:
        errors.append(f"manuscript.tex expected >=2 speed half-width inequalities, found {len(m_ms_hw)}")
    else:
        for idx_hw, hw_s in enumerate(m_ms_hw):
            verify_frac(f"manuscript speed half-width #{idx_hw + 1}", hw_s, c_rad_max_exact, "le", 5e-4)
    m_pl_hw = re.search(r"half-width\s*<=\s*([0-9.]+)\s*x\s*10\^(-?\d+)", abs_plain)
    if not m_pl_hw:
        errors.append("abstract_plain.txt missing expected speed half-width inequality")
    else:
        verify_frac("abstract_plain speed half-width", f"{m_pl_hw.group(1)}e{m_pl_hw.group(2)}", c_rad_max_exact, "le", 5e-4)

    # Theorem 1.1(iii) ||u*||_V, ||u*||_V / r*, 3D ratios, and N3 exclusion ||u*_(0,1)||_V
    m_uv = re.search(r"\\norm\{u\^\*\}_V\s*\\ge\s*([0-9.]+)", manuscript)
    if not m_uv:
        errors.append("manuscript.tex missing '\\norm{u^*}_V \\ge ...'")
    else:
        verify_frac("Thm 1.1(iii) ||u*||_V", m_uv.group(1), uV_min_exact, "ge", 5e-4)
    m_nl_all = re.findall(r"\\norm\{u\^\*\}_V\s*/\s*r\^\*\s*\\ge\s*" + num_pat, manuscript)
    if len(m_nl_all) < 2:
        errors.append(f"manuscript.tex expected >=2 '\\norm{{u^*}}_V / r^* \\ge' bounds, found {len(m_nl_all)}")
    else:
        for idx_nl, s_nl in enumerate(m_nl_all):
            verify_frac(f"manuscript ||u*||_V/r* #{idx_nl+1}", s_nl, nl_ratio_min_exact, "ge", 1e-2)
    m_nl_pl = re.search(r"\|\|u\^\*\|\|_V\s*/\s*r\^\*\s*>=\s*([0-9.]+\s*x\s*10\^[+-]?\d+)", abs_plain)
    if not m_nl_pl:
        errors.append("abstract_plain.txt missing '||u^*||_V / r^* >= ...'")
    else:
        verify_frac("abstract_plain ||u*||_V/r*", m_nl_pl.group(1), nl_ratio_min_exact, "ge", 1e-2)
    m_az = re.search(r"\\norm\{u\^\*_\{m \\ge 3\}\}_V\s*/\s*r\^\*\s*\\ge\s*" + num_pat, manuscript)
    if not m_az:
        errors.append("manuscript.tex missing '\\norm{u^*_{m \\ge 3}}_V / r^* \\ge ...'")
    else:
        verify_frac("Thm 1.1(iii) az 3D ratio", m_az.group(1), az_ratio_min_exact, "ge", 1e-2)
    m_ax = re.search(r"\\norm\{u\^\*_\{k \\ge 1\}\}_V\s*/\s*r\^\*\s*\\ge\s*" + num_pat, manuscript)
    if not m_ax:
        errors.append("manuscript.tex missing '\\norm{u^*_{k \\ge 1}}_V / r^* \\ge ...'")
    else:
        verify_frac("Thm 1.1(iii) ax 3D ratio", m_ax.group(1), ax_ratio_min_exact, "ge", 1e-2)
    # N3 exclusion ||u*_(0,1)||_V >= 0.0505 in manuscript (2 occurrences) & README (1 occurrence)
    m_n3_ms = re.findall(r"\\norm\{u\^\*_\{\(0,1\)\}\}_V\s*\\ge\s*([0-9.]+)", manuscript)
    if len(m_n3_ms) < 2:
        errors.append(f"manuscript.tex expected >=2 N3 exclusion bounds '\\norm{{u^*_{{(0,1)}}}}_V \\ge ...', found {len(m_n3_ms)}")
    else:
        for idx_n3, s_n3 in enumerate(m_n3_ms):
            verify_frac(f"manuscript N3 exclusion #{idx_n3+1}", s_n3, u01_min_exact, "ge", 5e-3)
    m_n3_rd = re.search(r"\\\|u\^\*_\{\(0,1\)\}\\\|_V\s*\\ge\s*([0-9.]+)", readme)
    if not m_n3_rd:
        errors.append("README.md missing N3 exclusion bound '\\|u^*_{(0,1)}\\|_V \\ge ...'")
    else:
        verify_frac("README N3 exclusion", m_n3_rd.group(1), u01_min_exact, "ge", 5e-3)

    # Theorem 1.1(iv) r_+ range
    m_rp = re.search(r"r_\+\s*\\in\s*\[" + num_pat + r",\\,\s*" + num_pat + r"\]", manuscript)
    if not m_rp:
        errors.append("manuscript.tex missing expected Theorem 1.1(iv) r_+ range")
    else:
        verify_frac("manuscript Thm 1.1(iv) r_+ min", m_rp.group(1), r_plus_min_exact, "ge", 5e-4)
        verify_frac("manuscript Thm 1.1(iv) r_+ max", m_rp.group(2), r_plus_max_exact, "le", 5e-4)

    # Far-mask D_mask, Sylvester d3, and p(r_+^arch) (both locked Mac and Linux OpenBLAS) in manuscript & README!
    m_dm_ms = re.findall(r"D_\{\\mathrm\{mask\}\}[^$]*\\le\s*" + num_pat, manuscript)
    if len(m_dm_ms) < 2:
        errors.append(f"manuscript.tex expected >=2 D_mask upper bounds, found {len(m_dm_ms)}")
    else:
        for idx_dm, s_dm in enumerate(m_dm_ms):
            verify_frac(f"manuscript D_mask #{idx_dm+1}", s_dm, dmask_max_exact, "le", 5e-3)
    m_dm_rd = re.search(r"D_\{\\mathrm\{mask\}\}\s*\\le\s*" + num_pat, readme)
    if not m_dm_rd:
        errors.append("README.md missing D_mask upper bound")
    else:
        verify_frac("README D_mask", m_dm_rd.group(1), dmask_max_exact, "le", 5e-3)

    m_d3_ms = re.search(r"d_3\s*\\ge\s*" + num_pat, manuscript)
    if not m_d3_ms:
        errors.append("manuscript.tex missing Sylvester d_3 lower bound")
    else:
        verify_frac("manuscript Sylvester d_3", m_d3_ms.group(1), d3_min_exact, "ge", 5e-3)

    m_pa_ms = re.search(r"p\(r_\+\^\{\\mathrm\{arch\}\}\)\s*\\le\s*" + num_pat, manuscript)
    if not m_pa_ms:
        errors.append("manuscript.tex missing p(r_+^arch) upper bound")
    else:
        verify_frac("manuscript p(r_+^arch) locked", m_pa_ms.group(1), parch_max_exact, "le", 5e-3)
        if parse_latex_fraction(m_pa_ms.group(1)) >= 0:
            errors.append(f"manuscript p(r_+^arch) must be strictly negative, got {m_pa_ms.group(1)}")
    m_pa_lin = re.search(r"\\le\s*" + num_pat + r"\s*<\s*0\$\s+under Linux", manuscript)
    if not m_pa_lin:
        errors.append("manuscript.tex missing Linux OpenBLAS p(r_+^arch) upper bound")
    else:
        lin_f = parse_latex_fraction(m_pa_lin.group(1))
        if not (Fraction("-1.016e-14") <= lin_f <= Fraction("-1e-15")):
            errors.append(f"manuscript Linux OpenBLAS p(r_+^arch) out of expected negative O(1e-15) range: {m_pa_lin.group(1)}")
    m_pa_rd = re.search(r"p\(r_\+\^\{\\mathrm\{arch\}\}\)\s*\\le\s*" + num_pat, readme)
    if not m_pa_rd:
        errors.append("README.md missing p(r_+^arch) upper bound")
    else:
        verify_frac("README p(r_+^arch)", m_pa_rd.group(1), parch_max_exact, "le", 5e-3)

    # Verify Table 3 SASS DADD/DMUL counts against locked SASS JSONs!
    exp_sass_t3 = f"{sass_a['DADD_RN_count']}/{sass_a['DMUL_RN_count']} (\\texttt{{sm\\_80}}), {sass_h['DADD_RN_count']}/{sass_h['DMUL_RN_count']} (\\texttt{{sm\\_90}})"
    if exp_sass_t3 not in tab3:
        errors.append(f"Tab3 missing exact SASS DADD/DMUL counts '{exp_sass_t3}'")

    # Verify exact root-verification counts in Table 3 against locked pipe_arb_cpu_verification.json
    dist_ivt_exact = int(arb_v.get("ivt_bessel_distinct_roots_verified", 0))
    tot_ivt_exact = int(arb_v.get("ivt_bessel_roots_verified", 0))
    m_ivt_t3 = re.search(r"([0-9{,}]+)\s+distinct roots\s*\(([0-9{,}]+)\s+evals\)", tab3)
    if not m_ivt_t3:
        errors.append("Tab3 missing expected '<distinct> distinct roots (<evals> evals)' root-verification row")
    else:
        d_pr = int(m_ivt_t3.group(1).replace("{,}", "").replace(",", ""))
        t_pr = int(m_ivt_t3.group(2).replace("{,}", "").replace(",", ""))
        if d_pr != dist_ivt_exact or t_pr != tot_ivt_exact:
            errors.append(f"Tab3 IVT root count mismatch: printed {d_pr} distinct ({t_pr} evals) vs JSON {dist_ivt_exact} ({tot_ivt_exact})")

    # RO mutant counts & 40 point + 8 interval split across manuscript.tex, tab_arb_verification.tex, and README.md!
    m_ro_prose = re.search(r"catching\s*\$(\d+)/(\d+)\$", manuscript)
    if not m_ro_prose:
        errors.append("manuscript.tex missing expected RO mutant catch phrase 'catching $48/48$'")
    elif int(m_ro_prose.group(1)) != 48 or int(m_ro_prose.group(2)) != 48:
        errors.append(f"manuscript.tex RO mutant catch count {m_ro_prose.group(1)}/{m_ro_prose.group(2)} != 48/48")
    m_ro_split_t3 = re.search(r"(\d+)\s+point\s*\+\s*(\d+)\s+interval\s+fixtures", tab3)
    if not m_ro_split_t3 or int(m_ro_split_t3.group(1)) != 40 or int(m_ro_split_t3.group(2)) != 8:
        errors.append("tab_arb_verification.tex missing or corrupted '40 point + 8 interval fixtures'")
    m_ro_split_ms = re.findall(r"\$(\d+)\$\s*point(?:-input)?\s*(?:\+|and)\s*\$(\d+)\$\s*interval(?:-input)?\s*fixtures", manuscript)
    if len(m_ro_split_ms) < 2 or any(int(a) != 40 or int(b) != 8 for a, b in m_ro_split_ms):
        errors.append(f"manuscript.tex missing or corrupted 40 point + 8 interval fixture counts: {m_ro_split_ms}")
    m_ro_split_rd = re.search(r"`(\d+)`\s*point\s*\+\s*`(\d+)`\s*interval\s*fixtures", readme)
    if not m_ro_split_rd or int(m_ro_split_rd.group(1)) != 40 or int(m_ro_split_rd.group(2)) != 8:
        errors.append("README.md missing or corrupted '`40` point + `8` interval fixtures'")

    # Distinct Jacobian counts, expanded Opus M1 counts, & 128 disjoint random Ecc coords!
    dist_jac_triples_exact = int(arb_v.get("jacobian_distinct_triples_across_runs", 0))
    dist_jac_lcc_exact = int(arb_v.get("jacobian_distinct_core_Lcc_rows_across_runs", 0))
    if dist_jac_triples_exact < 500 or dist_jac_lcc_exact < 100:
        errors.append(f"pipe_arb_cpu_verification.json distinct Jacobian counts unexpectedly low: ({dist_jac_triples_exact}, {dist_jac_lcc_exact})")
    m_jac_t3 = re.search(r"([0-9{,}]+)\s+distinct coords,\s*([0-9{,}]+)\s+distinct core", tab3)
    if not m_jac_t3:
        errors.append("tab_arb_verification.tex missing expected '<distinct> distinct coords, <rows> distinct core'")
    else:
        jt_p = int(m_jac_t3.group(1).replace("{,}", "").replace(",", ""))
        jr_p = int(m_jac_t3.group(2).replace("{,}", "").replace(",", ""))
        if jt_p != dist_jac_triples_exact or jr_p != dist_jac_lcc_exact:
            errors.append(f"tab_arb_verification.tex distinct Jacobian counts ({jt_p}, {jr_p}) != ({dist_jac_triples_exact}, {dist_jac_lcc_exact})")
    m_jac_ms = re.search(r"\$([0-9{,}]+)\$\s*distinct block/physical-coordinate triples\s+and\s+\$([0-9{,}]+)\$\s*distinct sampled core", manuscript)
    if not m_jac_ms:
        errors.append("manuscript.tex missing expected distinct Jacobian triple & core row counts")
    else:
        jt_m = int(m_jac_ms.group(1).replace("{,}", "").replace(",", ""))
        jr_m = int(m_jac_ms.group(2).replace("{,}", "").replace(",", ""))
        if jt_m != dist_jac_triples_exact or jr_m != dist_jac_lcc_exact:
            errors.append(f"manuscript.tex distinct Jacobian counts ({jt_m}, {jr_m}) != ({dist_jac_triples_exact}, {dist_jac_lcc_exact})")
    m_jac_rd = re.search(r"`([0-9,]+)`\s*distinct block/physical-coordinate triples\s+and\s+`([0-9,]+)`\s*distinct sampled core", readme)
    if not m_jac_rd:
        errors.append("README.md missing expected distinct Jacobian triple & core row counts")
    else:
        jt_r = int(m_jac_rd.group(1).replace(",", ""))
        jr_r = int(m_jac_rd.group(2).replace(",", ""))
        if jt_r != dist_jac_triples_exact or jr_r != dist_jac_lcc_exact:
            errors.append(f"README.md distinct Jacobian counts ({jt_r}, {jr_r}) != ({dist_jac_triples_exact}, {dist_jac_lcc_exact})")
    tot_ecc_rand_exact = sum(int(p["ecc_rand_samp_checked"]) for p in all_6_pts)
    m_ecc_rand = re.search(r"1\{,\}536\$\s*structured\s*\+\s*\$(\d+)\$\s*random", manuscript)
    if not m_ecc_rand:
        errors.append("manuscript.tex missing expected Ecc random evaluation count '1{,}536$ structured + $768$ random'")
    elif int(m_ecc_rand.group(1)) != tot_ecc_rand_exact:
        errors.append(f"manuscript.tex Ecc random evaluation count {m_ecc_rand.group(1)} != {tot_ecc_rand_exact}")
    m_ecc_128_ms = re.findall(r"\$(\d+)\$\s*pairwise-disjoint\s+random", manuscript)
    if len(m_ecc_128_ms) < 2 or any(int(x) != 128 for x in m_ecc_128_ms):
        errors.append(f"manuscript.tex missing or corrupted '$128$ pairwise-disjoint random' count: {m_ecc_128_ms}")
    m_ecc_128_t3 = re.search(r"256 struct\.\\\s*\+\s*(\d+)\s*disjoint rand\.", tab3)
    if not m_ecc_128_t3 or int(m_ecc_128_t3.group(1)) != 128:
        errors.append("tab_arb_verification.tex missing or corrupted '256 struct. + 128 disjoint rand.'")

    # Exact dual-arch parity count AND explicit ppm units (reject ppt!)
    if r"13 of 16 within $0.02\,\mathrm{ppm}$" not in tab2:
        errors.append("tab_shell_coercivity.tex missing exact '13 of 16 within $0.02\\,\\mathrm{ppm}$' parity count/unit")
    if r"$13$ of $16$ within $0.02\,\mathrm{ppm}$" not in manuscript:
        errors.append("manuscript.tex missing exact '$13$ of $16$ within $0.02\\,\\mathrm{ppm}$' parity count/unit")
    if "`13` of `16` within `0.02 ppm`" not in readme:
        errors.append("README.md missing exact '`13` of `16` within `0.02 ppm`' parity count/unit")

    # Exact counts & verified bibliography entries
    for req_m in ["20{,}661", "18{,}171", "54{,}114", "92{,}946", "38{,}832", "48/48", "52/52", "2{,}304", "1{,}440", "288", "0.84475737", "39/16"]:
        if req_m not in manuscript and req_m.replace("{,}", ",") not in manuscript:
            errors.append(f"Expected exact constant/count '{req_m}' missing from manuscript.tex")
    for req_t3 in ["52/52", "48/48", "2{,}304", "1{,}440", "288", "0 violations", "0 unclassified by kernel/window audit", "0 undecided"]:
        if req_t3 not in tab3:
            errors.append(f"Expected audit entry '{req_t3}' missing from tab_arb_verification.tex")
    for req_bib in [
        "@article{Reynolds1883",
        "@article{FaisstEckhardt2003",
        "@article{WedinKerswell2004",
        "@article{PringleKerswell2007",
        "@article{ChenWeiZhang2023",
        "@article{vandenBergBredenLessardvanVeen2021",
        "@article{LiuNakaoOishi2022",
        "@article{ArioliGazzolaKoch2021",
        "@article{ArioliKoch2021",
        "@misc{ChenHou2022",
        "@article{CadiotLessard2026",
        "@misc{Cadiot2026",
        "@phdthesis{vanderAalst2026",
        "10.5463/thesis.1876",
        "10.1002/cpa.22054",
        "2612.09214",
    ]:
        if req_bib not in bib:
            errors.append(f"Bibliography missing required Crossref/arXiv-verified entry: {req_bib}")
    if "10.1017/CBO9780511624032" in bib:
        errors.append("Invalid Watson DOI 10.1017/CBO9780511624032 found in references.bib")

    # Zero proprietary GPU engine / method-name / mangled-symbol leaks
    banned_ip = [
        ("ozaki", "oz" + "aki"),
        ("tensorcap", "tensor" + "cap"),
        ("u128_pow2_limb", "u128_pow2" + "_limb"),
        ("mangled_cuda_sym", "_Z" + "31"),
    ]
    for label, txt in [
        ("manuscript.tex", manuscript),
        ("references.bib", bib),
        ("tab_shell_coercivity.tex", tab2),
        ("tab_arb_verification.tex", tab3),
        ("README.md", readme),
        ("pipe_sm80_a100_sass_audit.json", json.dumps(sass_a)),
        ("pipe_sm90_h100_sass_audit.json", json.dumps(sass_h)),
    ]:
        low = txt.lower()
        for bname, tok in banned_ip:
            if tok.lower() in low:
                errors.append(f"Proprietary GPU engine string ({bname}) leaked in {label}")

    return (len(errors) == 0), errors


def run_self_test_mutants(assets_dir=None):
    ms = open(os.path.join(TEX_DIR, "manuscript.tex")).read()
    t1 = open(os.path.join(TEX_DIR, "tab_branch_summary.tex")).read()
    t2 = open(os.path.join(TEX_DIR, "tab_shell_coercivity.tex")).read()
    t3 = open(os.path.join(TEX_DIR, "tab_arb_verification.tex")).read()
    ab = open(os.path.join(TEX_DIR, "abstract_plain.txt")).read()
    rd = open(os.path.join(PAPER_DIR, "README.md")).read()
    cf = open(os.path.join(PAPER_DIR, "CITATION.cff")).read()
    bb = open(os.path.join(TEX_DIR, "references.bib")).read()
    cj = open(os.path.join(RES_DIR, "pipe_cert_Re2048.json")).read()
    av = json.load(open(os.path.join(RES_DIR, "pipe_arb_cpu_verification.json")))
    cv = json.load(open(os.path.join(RES_DIR, "stokes_catalog_completeness.json")))
    mj_obj = json.load(open(os.path.join(RES_DIR, "manifest_sha256.json")))

    c2048 = json.loads(cj)
    c4_1ulp_below = repr(math.nextafter(float(c2048["constants"]["C4_sq_hi"]), -math.inf))
    norm_w_1ulp_below = repr(math.nextafter(float(av["branch_points_sm80"][0]["norm_W_arb_hi"]), -math.inf))
    k0_2048_1ulp_below = repr(math.nextafter(float(av["branch_points_sm80"][0]["K0_arb_hi"]), -math.inf))
    lam_2048_1ulp_above = repr(math.nextafter(float(av["branch_points_sm80"][0]["lam_min_Q3_lo"]), math.inf))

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

    mj_trunc = json.loads(json.dumps(mj_obj))
    mj_trunc["files"].pop("paper/manuscript.tex", None)
    mj_trunc["file_count"] = len(mj_trunc["files"])
    mj_bad_cnt = json.loads(json.dumps(mj_obj))
    mj_bad_cnt["file_count"] = mj_obj["file_count"] - 1
    mj_empty_assets = json.loads(json.dumps(mj_obj))
    mj_empty_assets["github_release_assets"] = []
    av_fail = json.loads(json.dumps(av)); av_fail["OVERALL_ARB_AUDIT_PASS"] = False
    av_pt_q3 = json.loads(json.dumps(av)); av_pt_q3["branch_points_sm80"][0]["Q3_PD_arb"] = False
    av_pt_viol = json.loads(json.dumps(av)); av_pt_viol["branch_points_sm80"][0]["jacobian_violations"] = 1
    av_pt_n3 = json.loads(json.dumps(av))
    for _p in av_pt_n3["branch_points_sm80"] + [av_pt_n3["h100_sm90_parity_Re2048"]]:
        _p["u_star_01_V_lo"] = -0.1
    cv_undec = json.loads(json.dumps(cv)); cv_undec["undecided_cells"] = 1
    sass_h = json.load(open(os.path.join(RES_DIR, "pipe_sm90_h100_sass_audit.json")))
    sass_h_rn = json.loads(json.dumps(sass_h)); sass_h_rn["unexplained_rn_in_bound_path_count"] = 1
    sass_a = json.load(open(os.path.join(RES_DIR, "pipe_sm80_a100_sass_audit.json")))
    sass_a_empty = json.loads(json.dumps(sass_a))
    sass_a_empty.update(total_kernels_audited=0, rn_by_kernel={}, rn_kernels_classified_count=0)
    sass_a_dfma = json.loads(json.dumps(sass_a)); sass_a_dfma["total_DFMA_all_kernels"] += 1
    sass_a_role = json.loads(json.dumps(sass_a))
    _k_dmul = next(k for k, v in sass_a_role["rn_by_kernel"].items() if v["DMUL_RN"] > 0 and v["DADD_RN"] == 0)
    sass_a_role["rn_by_kernel"][_k_dmul]["rn_outside_mufu"] = 0
    sass_a_role["rn_by_kernel"][_k_dmul]["rn_in_mufu_window"] = 0
    sass_a_role["rn_by_kernel"][_k_dmul]["rn_exact_neg"] = sass_a_role["rn_by_kernel"][_k_dmul]["DMUL_RN"]
    sass_a_role["rn_by_kernel"][_k_dmul]["classification"] = ["UNCLASSIFIED_BOUND_PATH"]

    dist_jac_tr_str = f"{int(av['jacobian_distinct_triples_across_runs']):,}".replace(",", "{,}")

    mutants = [
        ("Mutant 01: 1-ULP inward upper bound on K0 (Re=2048) in Tab1", {"paper/tab_branch_summary.tex": mut_t1_row2048(4, k0_2048_1ulp_below)}, True),
        ("Mutant 02: 1-ULP inward lower bound on lam_Q3 (Re=2048) in Tab1", {"paper/tab_branch_summary.tex": mut_t1_row2048(3, lam_2048_1ulp_above)}, True),
        ("Mutant 03: Inward upper bound on Z1 (Re=2048) in Tab1", {"paper/tab_branch_summary.tex": mut_t1_row2048(7, "0.01000")}, True),
        ("Mutant 04: Inward lower bound on disc (Re=2048) in Tab1", {"paper/tab_branch_summary.tex": mut_t1_row2048(9, "0.9900")}, True),
        ("Mutant 05: Corrupted Re_m (Re=2048) in Tab1", {"paper/tab_branch_summary.tex": mut_t1_row2048(1, "1999.9")}, True),
        ("Mutant 06: 1-ULP inward upper bound on C4^2 in Tab2", {"paper/tab_shell_coercivity.tex": mut_t2_first(r"C_4\^2 \\le", c4_1ulp_below)}, True),
        ("Mutant 07: 1-ULP inward upper bound on ||W||_2 in Tab2", {"paper/tab_shell_coercivity.tex": mut_t2_first(r"\\\|W\\\|_2 \\le", norm_w_1ulp_below)}, True),
        ("Mutant 08: Dropped 0 undecided from Tab3", {"paper/tab_arb_verification.tex": t3.replace("0 undecided", "1 undecided")}, True),
        ("Mutant 09: Dropped compiled-kernel RN=0 line from Tab3", {"paper/tab_arb_verification.tex": t3.replace("0 unclassified by kernel/window audit", "1 unclassified by kernel/window audit")}, True),
        ("Mutant 10: Abstract over 1830 chars in abstract_plain.txt", {"paper/abstract_plain.txt": ab + " " + ("x" * 600)}, True),
        ("Mutant 11: Prose exclamation mark injected into manuscript.tex", {"paper/manuscript.tex": ms + "\nGreat result!\n"}, True),
        ("Mutant 12: Wrong GitHub owner namespace in CITATION.cff", {"CITATION.cff": cf.replace("https://github.com/krisselberg/pipe-3d-cap-cert", "https://github.com/wronguser/pipe-3d-cap-cert")}, True),
        ("Mutant 13: Canonical URL deleted from manuscript.tex", {"paper/manuscript.tex": ms.replace(CANONICAL_GITHUB_URL, "https://example.org/repo")}, True),
        ("Mutant 14: Bad Watson DOI reinserted into references.bib", {"paper/references.bib": bb + "\n% 10.1017/CBO9780511624032\n"}, True),
        ("Mutant 15: Tampered locked JSON breaking SHA-256 manifest", {"results/pipe_cert_Re2048.json": cj + " "}, False),
        ("Mutant 16: Deleted manuscript.tex from manifest_sha256.json", {"results/manifest_sha256.json": json.dumps(mj_trunc, indent=2)}, True),
        ("Mutant 17: Corrupted file_count in manifest_sha256.json", {"results/manifest_sha256.json": json.dumps(mj_bad_cnt, indent=2)}, True),
        ("Mutant 18: Emptied github_release_assets in manifest_sha256.json", {"results/manifest_sha256.json": json.dumps(mj_empty_assets, indent=2)}, True),
        ("Mutant 19: Nonzero undecided_cells in stokes_catalog_completeness.json", {"results/stokes_catalog_completeness.json": json.dumps(cv_undec, indent=2)}, True),
        ("Mutant 20: Nonzero unexplained_rn_in_bound_path_count in sm_90 SASS", {"results/pipe_sm90_h100_sass_audit.json": json.dumps(sass_h_rn, indent=2)}, True),
        ("Mutant 21: Corrupted 'strictly three-dimensional' -> 'strictly two-dimensional' in manuscript.tex", {"paper/manuscript.tex": ms.replace("strictly three-dimensional", "strictly two-dimensional")}, True),
        ("Mutant 22: Corrupted IVT root-verification count to 9,999 in Tab3", {"paper/tab_arb_verification.tex": re.sub(r"[0-9{,}]+(\s+distinct roots)", r"9{,}999\1", t3)}, True),
        ("Mutant 23: Corrupted abstract minimum raw radius to 8.0000e-8 in manuscript.tex", {"paper/manuscript.tex": ms.replace("4.3443 \\times 10^{-8}", "8.0000 \\times 10^{-8}", 1)}, True),
        ("Mutant 24: Corrupted enlarged-ball upper endpoint r_+ to 9.9999e-6 in manuscript.tex", {"paper/manuscript.tex": ms.replace("1.2590 \\times 10^{-6}", "9.9999 \\times 10^{-6}", 1)}, True),
        ("Mutant 25: Corrupted RO mutant catch count to 88/88 in manuscript.tex", {"paper/manuscript.tex": ms.replace("catching $48/48$", "catching $88/88$", 1)}, True),
        ("Mutant 26: Corrupted random Ecc evaluation count to 999 in manuscript.tex", {"paper/manuscript.tex": ms.replace("$768$ random", "$999$ random", 1)}, True),
        ("Mutant 27: Corrupted Table 2 ||L_col,c||_2 bound from 3.788032 to 0.000001", {"paper/tab_shell_coercivity.tex": t2.replace("3.788032", "0.000001", 1)}, True),
        ("Mutant 28: Corrupted speed half-width to 4.444e-27 in abstract_plain.txt", {"paper/abstract_plain.txt": ab.replace("half-width <= 4.444 x 10^-7", "half-width <= 4.444 x 10^-27", 1)}, True),
        ("Mutant 29: Corrupted speed half-width to 4.444e-27 in manuscript.tex abstract", {"paper/manuscript.tex": ms.replace(r"half-width $\le 4.444 \times 10^{-7}$", r"half-width $\le 4.444 \times 10^{-27}$", 1)}, True),
        ("Mutant 30: Corrupted distinct Jacobian coords to 4,999 in Tab3", {"paper/tab_arb_verification.tex": t3.replace(f"{dist_jac_tr_str} distinct coords", "4{,}999 distinct coords", 1)}, True),
        ("Mutant 31: Corrupted RO fixture split to 48 point + 0 interval in Tab3", {"paper/tab_arb_verification.tex": t3.replace("40 point + 8 interval", "48 point + 0 interval", 1)}, True),
        ("Mutant 32: Emptied sm_80 SASS rn_by_kernel classification map with unexplained_RN=0", {"results/pipe_sm80_a100_sass_audit.json": json.dumps(sass_a_empty, indent=2)}, True),
        # Round-4 Opus M3 + Astra M7/M8/B1 mutants (Mutants 33-50)
        ("Mutant 33: Reversed Table 2 E_cc operator \\le -> \\ge", {"paper/tab_shell_coercivity.tex": t2.replace(r"E_{cc} = \|I_c - A_c L_{cc}\|_F \le", r"E_{cc} = \|I_c - A_c L_{cc}\|_F \ge", 1)}, True),
        ("Mutant 34: Reversed Table 2 d_{1,ext} operator \\le -> \\ge", {"paper/tab_shell_coercivity.tex": t2.replace(r"d_{1,\mathrm{ext}} = \|L_{\mathrm{ext},c}\|_2 \le", r"d_{1,\mathrm{ext}} = \|L_{\mathrm{ext},c}\|_2 \ge", 1)}, True),
        ("Mutant 35: Reversed Table 1 header $K_0\\le$ -> $K_0\\ge$", {"paper/tab_branch_summary.tex": t1.replace(r"$K_0\le$", r"$K_0\ge$", 1)}, True),
        ("Mutant 36: Zeroed Table 2 delta_col parity ppm 0.64 -> 0.00", {"paper/tab_shell_coercivity.tex": t2.replace(r"9.099 \times 10^{-7}$ & $0.64$", r"9.099 \times 10^{-7}$ & $0.00$", 1)}, True),
        ("Mutant 37: Corrupted Table 2 caption parity unit ppm -> ppt", {"paper/tab_shell_coercivity.tex": t2.replace(r"13 of 16 within $0.02\,\mathrm{ppm}$", r"13 of 16 within $0.02\,\mathrm{ppt}$", 1)}, True),
        ("Mutant 38: Corrupted Table 3 SASS DADD count 176 -> 999", {"paper/tab_arb_verification.tex": t3.replace(r"176/239 (\texttt{sm\_80})", r"999/239 (\texttt{sm\_80})", 1)}, True),
        ("Mutant 39: Collapsed c* interval [0.5301792, 0.5301792] in abstract_plain.txt", {"paper/abstract_plain.txt": ab.replace("[0.5301792, 0.5574480]", "[0.5301792, 0.5301792]", 1)}, True),
        ("Mutant 40: Shifted c* endpoint 0.5301792 -> 0.6301792 in manuscript.tex", {"paper/manuscript.tex": ms.replace("0.5301792", "0.6301792", 1)}, True),
        ("Mutant 41: Corrupted wave count 'five isolated' -> 'six isolated' in manuscript.tex", {"paper/manuscript.tex": ms.replace("five isolated", "six isolated", 1)}, True),
        ("Mutant 42: Corrupted Re_P upper value 2304 -> 2404 in manuscript.tex", {"paper/manuscript.tex": ms.replace("2240, 2304", "2240, 2404", 1)}, True),
        ("Mutant 43: Corrupted Sylvester d_3 exponent 10^{-12} -> 10^{12} in manuscript.tex", {"paper/manuscript.tex": ms.replace(r"d_3 \ge 3.14 \times 10^{-12}", r"d_3 \ge 3.14 \times 10^{12}", 1)}, True),
        ("Mutant 44: Corrupted p(r_+^arch) -1.016e-14 -> -9.016e-14 in manuscript.tex", {"paper/manuscript.tex": ms.replace(r"\le -1.016 \times 10^{-14}", r"\le -9.016 \times 10^{-14}", 1)}, True),
        ("Mutant 45: Corrupted N3 exclusion 0.0505 -> 5.0500 in manuscript.tex", {"paper/manuscript.tex": ms.replace(r"\ge 0.0505 \gg", r"\ge 5.0500 \gg", 1)}, True),
        ("Mutant 46: Per-point Q3_PD_arb=False with OVERALL_ARB_AUDIT_PASS=True", {"results/pipe_arb_cpu_verification.json": json.dumps(av_pt_q3, indent=2)}, True),
        ("Mutant 47: Per-point jacobian_violations=1 with OVERALL_ARB_AUDIT_PASS=True", {"results/pipe_arb_cpu_verification.json": json.dumps(av_pt_viol, indent=2)}, True),
        ("Mutant 48: Erased u_star_01_V_lo N3 lower bounds in verification JSON", {"results/pipe_arb_cpu_verification.json": json.dumps(av_pt_n3, indent=2)}, True),
        ("Mutant 49: Incomplete DFMA partition (145 vs 144) in sm_80 SASS", {"results/pipe_sm80_a100_sass_audit.json": json.dumps(sass_a_dfma, indent=2)}, True),
        ("Mutant 50: Junk bytes in canonical arXiv tarball paper/pipe3d_cap_arxiv.tar.gz", {EXPECTED_ARXIV_TARBALL: b"not a gzip archive\n"}, True),
    ]
    # Also test sass_a_role directly as Mutant 51!
    mutants.append(("Mutant 51: Impossible DMUL-only unary negation & unclassified role in sm_80 SASS", {"results/pipe_sm80_a100_sass_audit.json": json.dumps(sass_a_role, indent=2)}, True))

    print(f"=== Running --self-test-mutants ({len(mutants)} planted adversarial mutations) ===")
    caught = 0
    for name, ov, skip_sha in mutants:
        ok, errs = run_audit(overrides=ov, skip_sha_for_overrides=skip_sha, assets_dir=assets_dir)
        if not ok:
            caught += 1
            print(f"  [CAUGHT] {name} -> {errs[0]}")
        else:
            print(f"  [MISSED!] {name}")
    print(f"=== Mutant self-test: {caught}/{len(mutants)} caught ===")
    return caught == len(mutants)


def main():
    if (not __debug__) or (sys.flags.optimize != 0):
        raise RuntimeError("Refusing to run verifier under Python -O/-OO optimization.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-mutants", action="store_true")
    ap.add_argument("--assets-dir", type=str, default=None)
    args = ap.parse_args()

    ok, errs = run_audit(assets_dir=args.assets_dir)
    if ok:
        print("VERIFY_PAPER_NUMBERS: PASS (0 errors across SHA-256 manifest, canonical arXiv tarball, dual-GPU certs, Arb verification, Stokes completeness, Tables 1-3, manuscript, abstract, citations, README, reproduce.sh)")
    else:
        print(f"VERIFY_PAPER_NUMBERS: FAIL ({len(errs)} errors)")
        for e in errs:
            print("  ERROR:", e)
        sys.exit(1)

    if args.self_test_mutants:
        if not run_self_test_mutants(assets_dir=args.assets_dir):
            sys.exit(1)


if __name__ == "__main__":
    main()
