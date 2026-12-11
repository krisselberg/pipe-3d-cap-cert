#!/usr/bin/env python3
"""
Generate results/manifest_sha256.json for the public certificate repository
(pipe-3d-cap-cert, v1.0.0): locks all tracked CPU verifiers, scripts, exact
binary64 polynomial witnesses, JSON certificates, manuscript artifacts,
figures, and binary release assets (.npz / .log) with zero GPU source code.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_DIR, "results")

RELEASE_ASSET_FILES = [
    "results/pipe_mode_catalog_R128.npz",
    "results/pipe_sm80_a100_g1_battery.npz",
    "results/pipe_sm90_h100_g1_battery.npz",
    "results/pipe_spotcheck_Re2048.npz",
    "results/pipe_spotcheck_Re2112.npz",
    "results/pipe_spotcheck_Re2176.npz",
    "results/pipe_spotcheck_Re2240.npz",
    "results/pipe_spotcheck_Re2304.npz",
    "results/pipe_spotcheck_Re2048_sm90_h100.npz",
    "results/cert_Re2048_final.log",
    "results/cert_Re2112_final.log",
    "results/cert_Re2176_final.log",
    "results/cert_Re2240_final.log",
    "results/cert_Re2304_final.log",
    "results/h100_parity.log",
]

TRACKED_FILES = [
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
    "paper/pipe3d_cap_arxiv.tar.gz",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if (not __debug__) or (sys.flags.optimize != 0):
        raise RuntimeError("Refusing to run under Python -O/-OO optimization.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=str, default=RES_DIR, help="Directory holding the binary release assets.")
    args = ap.parse_args()

    for root, _, fnames in os.walk(REPO_DIR):
        if "/.git" in root:
            continue
        for fn in fnames:
            if fn.endswith((".cu", ".cuh", ".ptx", ".sass")):
                raise RuntimeError(f"Repository policy violation: GPU source/binary found in repo: {os.path.join(root, fn)}")

    files_map = {}
    for rel in TRACKED_FILES:
        p = os.path.join(REPO_DIR, rel)
        if not os.path.exists(p):
            raise RuntimeError(f"Missing tracked file: {rel}")
        files_map[rel] = sha256_file(p)
    for rel in RELEASE_ASSET_FILES:
        fname = os.path.basename(rel)
        p = os.path.join(args.assets_dir, fname)
        if not os.path.exists(p):
            raise RuntimeError(f"Missing release asset: {p}")
        files_map[rel] = sha256_file(p)

    manifest = {
        "project_id": "pipe-3d-cap-cert",
        "release_tag": "v1.0.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files_map),
        "github_release_assets": list(RELEASE_ASSET_FILES),
        "files": files_map,
    }
    out_path = os.path.join(RES_DIR, "manifest_sha256.json")
    os.makedirs(RES_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Locked {len(files_map)} SHA-256 digests ({len(TRACKED_FILES)} tracked + {len(RELEASE_ASSET_FILES)} release assets) -> {out_path}")


if __name__ == "__main__":
    main()
