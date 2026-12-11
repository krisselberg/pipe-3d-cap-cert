#!/usr/bin/env bash
# Single-command CPU verification & manuscript reproduction pipeline for:
#   "A Computer-Assisted Existence Proof of Three-Dimensional Traveling Waves
#    in Circular Hagen-Poiseuille Pipe Flow"
#   (Five isolated points Re_P = 2048..2304, alpha = 39/16, G = <R_3, S> ~= D_3)
#
# Usage:
#   ./reproduce.sh [--cpu-only] [--assets-dir <DIR>] [--release-url <URL>]
#
# Default mode is --cpu-only: verifies all locked certificates, binary assets,
# rigorous >=266-bit CPU FLINT/Arb Stokes catalog completeness (R <= 96 and
# full catalog R <= 128), complete CPU all-orbit PDE residuals feeding Y_0,
# sampled >=266-bit CPU Arb audits (zero heuristic tolerances on theorem bounds;
# 1e-50 spot-check threshold on finite-radius V_G checks), analytic
# Bernstein-ellipse constants & all-mode Lommel amplitudes, regenerated
# tables/figures, PDF build, SHA-256 manifest, AND all three required negative
# tests (with SHA checking OFF) without mutating tracked files.
set -euo pipefail

# Prevent BLAS/OpenMP thread oversubscription across multiprocess Python workers on multi-core Linux servers
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="--cpu-only"
ASSETS_DIR="${ASSETS_DIR:-}"
RELEASE_URL="${RELEASE_URL:-https://github.com/krisselberg/pipe-3d-cap-cert/releases/download/v1.0.0}"
PYTHON="${PYTHON:-python3}"
WORKERS="${WORKERS:-4}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only)
      MODE="--cpu-only"
      shift
      ;;
    --assets-dir)
      ASSETS_DIR="$2"
      shift 2
      ;;
    --assets-dir=*)
      ASSETS_DIR="${1#*=}"
      shift
      ;;
    --release-url)
      RELEASE_URL="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: ./reproduce.sh [--cpu-only] [--assets-dir <DIR>] [--release-url <URL>]" >&2
      exit 2
      ;;
  esac
done

# Auto-detect python binaries for python-flint (Arb) and matplotlib (tables/figures)
PYTHON_ARB="${PYTHON_ARB:-$PYTHON}"
PYTHON_PLOT="${PYTHON_PLOT:-$PYTHON}"
if ! "$PYTHON_ARB" -c "import flint" >/dev/null 2>&1; then
  for cand in "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/../.venv/bin/python"; do
    if [[ -x "$cand" ]] && "$cand" -c "import flint" >/dev/null 2>&1; then
      PYTHON_ARB="$cand"
      break
    fi
  done
fi
if ! "$PYTHON_PLOT" -c "import matplotlib" >/dev/null 2>&1; then
  for cand in python3 python3.12 python3.11; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import matplotlib" >/dev/null 2>&1; then
      PYTHON_PLOT="$cand"
      break
    fi
  done
fi

RELEASE_ASSETS=(
  "pipe_mode_catalog_R128.npz"
  "pipe_sm80_a100_g1_battery.npz"
  "pipe_sm90_h100_g1_battery.npz"
  "pipe_spotcheck_Re2048.npz"
  "pipe_spotcheck_Re2112.npz"
  "pipe_spotcheck_Re2176.npz"
  "pipe_spotcheck_Re2240.npz"
  "pipe_spotcheck_Re2304.npz"
  "pipe_spotcheck_Re2048_sm90_h100.npz"
  "cert_Re2048_final.log"
  "cert_Re2112_final.log"
  "cert_Re2176_final.log"
  "cert_Re2240_final.log"
  "cert_Re2304_final.log"
  "h100_parity.log"
)

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pipe3d_cap_assets.XXXXXX")"
NEG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pipe3d_cap_negtests.XXXXXX")"
trap 'rm -rf "$STAGE_DIR" "$NEG_DIR"' EXIT

stage_release_assets() {
  cp results/*.json "$STAGE_DIR/"
  for fname in "${RELEASE_ASSETS[@]}"; do
    dst="${STAGE_DIR}/${fname}"
    if [[ -f "results/${fname}" ]]; then
      cp "results/${fname}" "$dst"
    elif [[ -n "$ASSETS_DIR" && -f "${ASSETS_DIR}/${fname}" ]]; then
      echo "  [assets-dir] Staging ${fname}"
      cp "${ASSETS_DIR}/${fname}" "$dst"
    else
      echo "  [release] Fetching ${RELEASE_URL}/${fname}"
      if ! curl -fSL "${RELEASE_URL}/${fname}" -o "$dst"; then
        rm -f "$dst"
        echo "ERROR: Could not fetch ${fname} from ${RELEASE_URL}." >&2
        echo "  For offline verification, pass: ./reproduce.sh --cpu-only --assets-dir /path/to/v1.0.0/assets" >&2
        exit 1
      fi
    fi
  done
}

echo "=== [0/7] Host Platform, Python & Concrete BLAS/LAPACK Configuration ==="
uname -a
"$PYTHON_ARB" - <<'PYEOF'
import platform, sys, numpy as np
print(f"  Python: {sys.version.splitlines()[0]} | arch={platform.machine()} | numpy={np.__version__}")
try:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    lapack = cfg.get("Build Dependencies", {}).get("lapack", {})
    print(f"  BLAS:   name={blas.get('name')} version={blas.get('version')} lib_dir={blas.get('lib directory')}")
    print(f"  LAPACK: name={lapack.get('name')} version={lapack.get('version')}")
except Exception:
    np.show_config()
PYEOF

echo "=== [1/7] Staging Binary Certificate Assets (v1.0.0 Release / --assets-dir) ==="
stage_release_assets
echo "  (staged all 15 binary/log release assets cleanly into temporary scratch directory)"

echo "=== [2/7] >=266-bit CPU FLINT/Arb Pre-Certification Constants Audit ==="
mkdir -p build/rerun
"$PYTHON_ARB" scripts/verify_precert_constants_arb.py \
  --catalog-npz "${STAGE_DIR}/pipe_mode_catalog_R128.npz" \
  --workers "$WORKERS" \
  --out-json build/rerun/arb_precert_constants.json
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --exact \
  build/rerun/arb_precert_constants.json \
  results/arb_precert_constants.json

echo "=== [3/7] Rigorous >=266-bit CPU FLINT/Arb Stokes Catalog Completeness Proof (R <= 96 and R <= 128) ==="
"$PYTHON_ARB" scripts/verify_stokes_catalog_completeness.py \
  --catalog-npz "${STAGE_DIR}/pipe_mode_catalog_R128.npz" \
  --R-N 96 --workers "$WORKERS" \
  --out-json build/rerun/stokes_catalog_completeness.json
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --exact \
  build/rerun/stokes_catalog_completeness.json \
  results/stokes_catalog_completeness.json
"$PYTHON_ARB" scripts/verify_stokes_catalog_completeness.py \
  --catalog-npz "${STAGE_DIR}/pipe_mode_catalog_R128.npz" \
  --R-N 128 --workers "$WORKERS" \
  --out-json build/rerun/stokes_catalog_completeness_R128.json
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --exact \
  build/rerun/stokes_catalog_completeness_R128.json \
  results/stokes_catalog_completeness_R128.json

echo "=== [4/7] >=266-bit CPU FLINT/Arb Proof, Full CPU Residual & Kernel Audit (5 sm_80 pts + sm_90 Re_P=2048 full closure) ==="
"$PYTHON_ARB" src/verify_arb_cpu_pipe.py \
  --res_dir "$STAGE_DIR" \
  --sass_json "${STAGE_DIR}/pipe_sm80_a100_sass_audit.json" \
  --battery_npz "${STAGE_DIR}/pipe_sm80_a100_g1_battery.npz" \
  --h100_sass_json "${STAGE_DIR}/pipe_sm90_h100_sass_audit.json" \
  --h100_battery_npz "${STAGE_DIR}/pipe_sm90_h100_g1_battery.npz" \
  --catalog_npz "${STAGE_DIR}/pipe_mode_catalog_R128.npz" \
  --h100_parity --require_point_ro --workers "$WORKERS" \
  --out_json build/rerun/pipe_arb_cpu_verification.json \
  | tee build/rerun/arb_cpu_verify.log
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --rtol 1e-4 \
  build/rerun/pipe_arb_cpu_verification.json \
  results/pipe_arb_cpu_verification.json

echo "=== [5/7] Regenerating Tables/Figures & Building Manuscript PDF From Unpacked Canonical arXiv Tarball ==="
rm -rf build/rerun_paper build/rerun_tarball
mkdir -p build/rerun_paper/figures build/rerun_tarball
"$PYTHON_PLOT" scripts/make_tables_and_figs.py --out-dir build/rerun_paper --res-dir "$STAGE_DIR"
for tabf in tab_branch_summary.tex tab_shell_coercivity.tex tab_arb_verification.tex; do
  diff -u "paper/${tabf}" "build/rerun_paper/${tabf}"
done
tar -xzf paper/pipe3d_cap_arxiv.tar.gz -C build/rerun_tarball
(
  cd build/rerun_tarball
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
  bibtex manuscript >/dev/null
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
  pdflatex -interaction=nonstopmode manuscript.tex > pdflatex_final.log
)
"$PYTHON_ARB" - "build/rerun_tarball/manuscript.log" <<'PYEOF'
import re, sys
log_txt = open(sys.argv[1], errors="replace").read()
warns = [ln for ln in log_txt.splitlines() if ("Warning:" in ln or "Overfull \\hbox" in ln or "Underfull \\hbox" in ln)]
if warns:
    raise RuntimeError(f"LaTeX build from unpacked paper/pipe3d_cap_arxiv.tar.gz had {len(warns)} warnings/box issues: {warns[:5]}")
m_pg = re.search(r"Output written on manuscript\.pdf \((\d+) pages", log_txt)
if not m_pg:
    raise RuntimeError("Could not find page count in manuscript.log")
print(f"  (regenerated tables match paper/tab_*.tex byte-for-byte; unpacked paper/pipe3d_cap_arxiv.tar.gz compiled cleanly to {m_pg.group(1)} pages with 0 warnings/overfulls)")
PYEOF

echo "=== [6/7] Deterministic Number, Outward-Rounding, Canonical Tarball & Full SHA-256 Manifest Verification ==="
"$PYTHON_ARB" scripts/verify_paper_numbers.py --self-test-mutants --assets-dir "$STAGE_DIR"

echo "=== [7/7] Required Negative Tests (SHA Checking OFF) ==="
"$PYTHON_ARB" - "$STAGE_DIR" "$NEG_DIR" "build/rerun/arb_cpu_verify.log" <<'PYEOF'
import os, re, subprocess, sys
import numpy as np

stage_dir, neg_dir, log_path = sys.argv[1], sys.argv[2], sys.argv[3]

# Negative Test 1: Add +0.01 to coeffs_re[i,0] of orbit (m,k)=(45,0) in BOTH u_bar and u_0 at Re=2176!
for fname in ("n3_Re2176_exact_poly.npz", "u0_Re2176_deg132.npz"):
    src_p = os.path.join("data", fname)
    d = {k: v.copy() for k, v in np.load(src_p).items()}
    idx = int(np.where((d["mk_m"] == 45) & (d["mk_k"] == 0))[0][0])
    d["coeffs_re"][idx, 0] += 0.01
    np.savez(os.path.join(neg_dir, fname), **d)

rc1 = subprocess.run([
    sys.executable, "src/verify_arb_cpu_pipe.py",
    "--res_dir", stage_dir, "--data_dir", neg_dir,
    "--catalog_npz", os.path.join(stage_dir, "pipe_mode_catalog_R128.npz"),
    "--re_list", "2176", "--skip_g1", "--workers", "1",
    "--out_json", os.path.join(neg_dir, "neg1_field_mutation.json"),
], capture_output=True, text=True)
combined1 = rc1.stdout + "\n" + rc1.stderr
if rc1.returncode == 0:
    raise RuntimeError("NEGATIVE TEST 1 (field mutation) FAILED TO REJECT!")
if "266-bit Arb Theorem FAILED/INCOMPLETE" not in combined1 or "thm_ok=False" not in combined1 or "Standalone >=266-bit CPU Arb audit FAILED!" not in combined1:
    raise RuntimeError(f"NEGATIVE TEST 1 rejected for unexpected reason! Tail: {combined1[-400:]}")
print(f"  [NegTest 1 — Field mutation (+0.01 on (45,0) at Re=2176, SHA OFF)] REJECTED for expected theorem-closure failure (exit={rc1.returncode})")
for ln in rc1.stdout.splitlines():
    if "COMPLETE CPU All-Orbit" in ln or "FAILED/INCOMPLETE" in ln:
        print("    " + ln.strip())

# Negative Test 2: Delete one catalog mode with R <= 96!
cat = np.load(os.path.join(stage_dir, "pipe_mode_catalog_R128.npz"))
idx_del = int(np.where((cat["lam_hi"] > 78.0**2) & (cat["lam_hi"] <= 96.0**2))[0][0])
d_cat = {}
n_modes = len(cat["m"])
for k in cat.files:
    a = cat[k]
    d_cat[k] = np.delete(a, idx_del) if (a.ndim == 1 and len(a) == n_modes) else a
if "core_p0_idx" in d_cat:
    d_cat["core_p0_idx"] = np.flatnonzero(d_cat["is_core"] == 1).astype(d_cat["core_p0_idx"].dtype)
mut_cat_p = os.path.join(neg_dir, "mut_catalog_R128.npz")
np.savez(mut_cat_p, **d_cat)
rc2 = subprocess.run([
    sys.executable, "scripts/verify_stokes_catalog_completeness.py",
    "--catalog-npz", mut_cat_p, "--workers", os.environ.get("WORKERS", "4"),
    "--out-json", os.path.join(neg_dir, "neg2_catalog_deletion.json"),
], capture_output=True, text=True)
combined2 = rc2.stdout + "\n" + rc2.stderr
if rc2.returncode == 0:
    raise RuntimeError("NEGATIVE TEST 2 (catalog mode deletion) FAILED TO REJECT!")
if "PASS=False" not in combined2 or "Arb Stokes completeness FAILED:" not in combined2 or "mismatches=1" not in combined2:
    raise RuntimeError(f"NEGATIVE TEST 2 rejected for unexpected reason! Tail: {combined2[-400:]}")
print(f"  [NegTest 2 — Deleted 1 catalog mode R<=96 (SHA OFF)] REJECTED for expected completeness mismatch (exit={rc2.returncode})")
for ln in rc2.stdout.splitlines():
    if "RIGOROUS 266-BIT ARB" in ln:
        print("    " + ln.strip())

# Negative Test 3: Verify EVERY ONE of the 6 runs individually prints all 19 closed-engine disclosures
# tagged with [Re_P=<Re> <arch>] (immune to --workers>1 stdout interleaving; per-run counts == [19]*6,
# total == 114; rejects lumped [114, 0, 0, 0, 0, 0]!).
log_lines = open(log_path).read().splitlines()
required_closed_keys = [
    "S_max_hi", "alpha_col_lo", "alpha_inf_lo", "E_cc_hi", "R_off_hi",
    "norm_Ac_hi", "norm_Wccol_hi", "norm_Lcolc_hi", "norm_X_hi", "mu_col_lo",
    "d1_ext_hi", "d1_far_hi", "d2_c_ext_hi", "d2_c_far_hi",
    "d2_col_ext_hi", "d2_col_far_hi", "d2_far_hi", "svd_Ac", "svd_Wccol",
]
expected_runs = [(2048, "sm_80"), (2112, "sm_80"), (2176, "sm_80"), (2240, "sm_80"), (2304, "sm_80"), (2048, "sm_90")]
all_notice_lines = [ln for ln in log_lines if "NOT INDEPENDENTLY CHECKED (closed GPU certificate)" in ln]
if len(all_notice_lines) != 114:
    raise RuntimeError(f"NEGATIVE TEST 3 expected exactly 114 closed-engine notice lines total, found {len(all_notice_lines)}!")
per_run_counts = []
total_notices = 0
for re_i, arch_s in expected_runs:
    rtag = f"[Re_P={re_i} {arch_s}]"
    run_cnt = 0
    for key in required_closed_keys:
        cnt = sum(1 for ln in all_notice_lines if (f"{rtag} {key} =" in ln))
        if cnt != 1:
            raise RuntimeError(f"NEGATIVE TEST 3 expected exactly 1 disclosure for {rtag} {key}, found {cnt}!")
        run_cnt += cnt
    per_run_counts.append(run_cnt)
    total_notices += run_cnt
if per_run_counts != [19, 19, 19, 19, 19, 19] or total_notices != 114:
    raise RuntimeError(f"NEGATIVE TEST 3 expected per-run counts [19]*6 (114 total), got {per_run_counts} ({total_notices})!")
print(f"  [NegTest 3 — Closed-engine trust boundary] VERIFIED: per-run counts {per_run_counts} ({total_notices}/114 total) across all 6 runs {expected_runs}")
PYEOF

echo "=== CPU VERIFICATION, REPRODUCTION & NEGATIVE TESTS COMPLETE ==="
