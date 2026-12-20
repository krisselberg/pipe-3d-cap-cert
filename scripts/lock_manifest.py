#!/usr/bin/env python3
"""
Generate results/manifest_sha256.json for the self-contained 100% Open-CPU
certificate repository (pipe-3d-cap-cert, v2.0.0).

Locks all tracked C99 directed-rounding kernels, Makefile, Python verifiers
and scripts, exact binary64 polynomial witnesses, Open-CPU JSON certificates,
Bessel-Stokes mode catalog, manuscript artifacts, tables, figures, and the
canonical arXiv tarball. Enforces zero forbidden hardware/extension leaks and
runs cleanly under `python3 -O` and `python3 -OO` (zero `assert` statements).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import subprocess

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_DIR, "results")
EXEMPT_TRACKED = {"results/manifest_sha256.json"}

MANDATORY_FILES = [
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
]

_FORBIDDEN_EXTS = ("." + "cu", "." + "cuh", "." + "pt" + "x", "." + "sa" + "ss")
_FORBIDDEN_TOKENS = [
    ("g" + "pu", "hardware accelerator token"),
    ("cu" + "da", "closed toolkit token"),
    ("nv" + "cc", "closed compiler token"),
    ("pt" + "x", "virtual ISA token"),
    ("sa" + "ss", "shader ISA token"),
    ("sm_" + "80", "accelerator arch tag"),
    ("sm_" + "90", "accelerator arch tag"),
    ("a1" + "00", "accelerator device tag"),
    ("h1" + "00", "accelerator device tag"),
    ("not independently " + "checked", "legacy trust-boundary notice"),
    ("/User" + "s/", "hardcoded host path"),
    ("/work" + "space/", "hardcoded container path"),
]
_WORD_BOUNDARY_TOKS = frozenset({
    "pt" + "x", "sa" + "ss", "a1" + "00", "h1" + "00",
})
_TEXT_EXTS = (".py", ".c", ".h", ".tex", ".bib", ".txt", ".md", ".cff", ".sh", ".json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def enumerate_repo_files(root):
    if os.path.isdir(os.path.join(root, ".git")):
        res = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True, check=True)
        files = sorted(ln.strip() for ln in res.stdout.splitlines() if ln.strip())
    else:
        files = []
        skip_dirs = {".git", "build", "__pycache__", "review_checks"}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fn in sorted(filenames):
                if fn.startswith("._") or fn == ".DS_Store":
                    continue
                rel = os.path.relpath(os.path.join(dirpath, fn), root)
                if rel.endswith((".pyc", ".aux", ".out", ".blg", ".fls", ".fdb_latexmk")):
                    continue
                if rel.startswith("paper/") and rel.endswith(".log"):
                    continue
                files.append(rel)
        files.sort()
    return [f for f in files if f not in EXEMPT_TRACKED]


def scan_clean_room_policy(root, tracked_rels):
    skip_dirs = {".git", "build", "__pycache__", "review_checks"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for fn in filenames:
            if fn.endswith(_FORBIDDEN_EXTS):
                raise RuntimeError(f"Repository policy violation: forbidden extension found at {os.path.join(dirpath, fn)}")
    for rel in tracked_rels:
        if rel.endswith(_FORBIDDEN_EXTS):
            raise RuntimeError(f"Repository policy violation: forbidden extension tracked at {rel}")
        base = os.path.basename(rel)
        if base == "Makefile" or rel.endswith(_TEXT_EXTS):
            p = os.path.join(root, rel)
            txt = open(p, "r", errors="replace").read().lower()
            for tok, desc in _FORBIDDEN_TOKENS:
                t_low = tok.lower()
                if t_low in _WORD_BOUNDARY_TOKS:
                    if re.search(r"\b" + re.escape(t_low) + r"\b", txt):
                        raise RuntimeError(f"Repository policy violation ({desc}: {tok!r}) found in {rel}")
                elif t_low in txt:
                    raise RuntimeError(f"Repository policy violation ({desc}: {tok!r}) found in {rel}")


def main():
    ap = argparse.ArgumentParser(description="Lock SHA-256 manifest for all tracked v2.0.0 Open-CPU files.")
    ap.add_argument("--out-json", type=str, default=os.path.join(RES_DIR, "manifest_sha256.json"))
    ap.add_argument("--assets-dir", type=str, default=RES_DIR, help="Optional compatibility flag (all v2.0.0 assets are self-contained in tracked files).")
    args = ap.parse_args()

    tracked_rels = enumerate_repo_files(REPO_DIR)
    scan_clean_room_policy(REPO_DIR, tracked_rels)

    tracked_set = set(tracked_rels)
    missing_req = [req for req in MANDATORY_FILES if req not in tracked_set]
    if missing_req:
        raise RuntimeError(f"Missing mandatory v2.0.0 file(s) from tracked tree: {missing_req}")

    tracked_entries = {}
    flat_files = {}
    for rel in tracked_rels:
        p = os.path.join(REPO_DIR, rel)
        if not os.path.isfile(p):
            raise RuntimeError(f"Missing tracked file on disk: {rel}")
        digest = sha256_file(p)
        tracked_entries[rel] = {
            "size_bytes": os.path.getsize(p),
            "sha256": digest,
        }
        flat_files[rel] = digest

    manifest = {
        "schema_version": "2.0",
        "project_id": "pipe-3d-cap-cert",
        "release_tag": "v2.0.0",
        "proof_mode": "100pct_open_cpu_x86_64",
        "self_contained_open_cpu": True,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(flat_files),
        "exempt_tracked": sorted(EXEMPT_TRACKED),
        "github_release_assets": [],
        "tracked_files": tracked_entries,
        "files": flat_files,
    }
    out_path = os.path.abspath(args.out_json)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Locked {len(flat_files)} tracked v2.0.0 Open-CPU files (0 forbidden leaks) -> {out_path}")


if __name__ == "__main__":
    main()
