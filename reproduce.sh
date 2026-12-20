#!/usr/bin/env bash
# Single-command 100% Open-Source CPU verification & reproduction pipeline for:
#   "A Computer-Assisted Existence Proof of Three-Dimensional Traveling Waves
#    in Circular Hagen-Poiseuille Pipe Flow" (v2.0.0)
#   (Five isolated points Re_P = 2048..2304, alpha = 39/16, G = <R_3, S> ~= D_3)
#   Repository: https://github.com/krisselberg/pipe-3d-cap-cert
#
# Usage:
#   ./reproduce.sh [--fast-verify | --full-replay] [--workers N] [--point-jobs K]
#
# Modes:
#   --fast-verify  (default) Compiles directed C99 core, runs Gate G0 (incl.
#                  subnormal DGEMM/DSYRK & multi-threaded OpenMP mutants),
#                  verifies >=266-bit Arb pre-cert constants & Stokes completeness
#                  (R <= 96 & R <= 128), runs fast-verify residual/Burnside/raw-norm
#                  checks against locked Open-CPU certs, runs standalone 266-bit Arb
#                  + exact squared Fraction closure, runs 4 negative controls under
#                  python3 -OO, regenerates tables/figures, compiles unpacked arXiv
#                  tarball PDF (0 warnings), and runs verify_paper_numbers.py --self-test-mutants.
#   --full-replay  Full 5-Re_P 100% zero-cache cold Open-CPU proof recomputation
#                  from data/*.npz and results/pipe_mode_catalog_R128.npz (5 independent
#                  --re-p invocations; optional --point-jobs K runs K points concurrently),
#                  followed by standalone closure on the fresh certs, provenance-separated
#                  numerical regression comparison, negative controls, tables/figures,
#                  tarball PDF, and mutant gates.
set -euo pipefail

export PATH="/Library/TeX/texbin:${PATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="fast"
PYTHON="${PYTHON:-python3}"
WORKERS="${WORKERS:-4}"
POINT_JOBS="${POINT_JOBS:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast-verify|--fast)
      MODE="fast"
      shift
      ;;
    --full-replay|--full-open-cpu)
      MODE="full"
      shift
      ;;
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    --workers=*)
      WORKERS="${1#*=}"
      shift
      ;;
    --point-jobs)
      POINT_JOBS="$2"
      shift 2
      ;;
    --point-jobs=*)
      POINT_JOBS="${1#*=}"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: ./reproduce.sh [--fast-verify | --full-replay] [--workers N] [--point-jobs K]" >&2
      exit 2
      ;;
  esac
done

PYTHON_ARB="${PYTHON_ARB:-$PYTHON}"
PYTHON_PLOT="${PYTHON_PLOT:-$PYTHON}"
if ! "$PYTHON_ARB" -OO -c "import flint, numpy" >/dev/null 2>&1; then
  for cand in "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/venv/bin/python" python3.12 python3.11 /opt/homebrew/bin/python3.11; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -OO -c "import flint, numpy" >/dev/null 2>&1; then
      PYTHON_ARB="$cand"
      break
    fi
  done
fi
if ! "$PYTHON_ARB" -OO -c "import flint, numpy" >/dev/null 2>&1; then
  echo "ERROR: PYTHON_ARB='${PYTHON_ARB}' cannot import 'flint' and 'numpy'." >&2
  echo "  Install with: pip install python-flint numpy" >&2
  exit 1
fi
if ! "$PYTHON_PLOT" -OO -c "import matplotlib, numpy" >/dev/null 2>&1; then
  for cand in "$PYTHON_ARB" python3 python3.12 python3.11 /opt/homebrew/bin/python3.11; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -OO -c "import matplotlib, numpy" >/dev/null 2>&1; then
      PYTHON_PLOT="$cand"
      break
    fi
  done
fi
if ! "$PYTHON_PLOT" -OO -c "import matplotlib, numpy" >/dev/null 2>&1; then
  echo "ERROR: PYTHON_PLOT='${PYTHON_PLOT}' cannot import 'matplotlib' and 'numpy'." >&2
  exit 1
fi

echo "=== [0/9] Host Platform, Python & Concrete BLAS/LAPACK Configuration (mode=${MODE}) ==="
uname -a
"$PYTHON_ARB" -OO - <<'PYEOF'
import platform, sys, numpy as np
print(f"  Python: {sys.version.splitlines()[0]} | optimize={sys.flags.optimize} | arch={platform.machine()} | numpy={np.__version__}")
try:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    lapack = cfg.get("Build Dependencies", {}).get("lapack", {})
    print(f"  BLAS:   name={blas.get('name')} version={blas.get('version')}")
    print(f"  LAPACK: name={lapack.get('name')} version={lapack.get('version')}")
except Exception:
    pass
PYEOF

echo "=== [1/9] Compiling Zero-FMA C99 Core, Running Gate G0 & Residual/Burnside Strain Unit Tests (python3 -OO) ==="
make clean && make
mkdir -p build/rerun
"$PYTHON_ARB" -OO scripts/audit_pipe_g0.py --out build/rerun/g0_pipe_audit_local.json
"$PYTHON_ARB" -OO scripts/verify_pipe_res_strain_test.py

echo "=== [2/9] >=266-bit CPU FLINT/Arb Pre-Certification Constants Audit ==="
"$PYTHON_ARB" -OO scripts/verify_precert_constants_arb.py \
  --catalog-npz results/pipe_mode_catalog_R128.npz \
  --workers "$WORKERS" \
  --out-json build/rerun/arb_precert_constants.json
"$PYTHON_ARB" -OO scripts/diff_rerun_vs_locked.py --exact \
  build/rerun/arb_precert_constants.json \
  results/arb_precert_constants.json

echo "=== [3/9] Rigorous >=266-bit CPU FLINT/Arb Stokes Catalog Completeness (R <= 96 and R <= 128) ==="
"$PYTHON_ARB" -OO scripts/verify_stokes_catalog_completeness.py \
  --catalog-npz results/pipe_mode_catalog_R128.npz \
  --R-N 96 --workers "$WORKERS" \
  --out-json build/rerun/stokes_catalog_completeness.json
"$PYTHON_ARB" -OO scripts/diff_rerun_vs_locked.py --exact \
  build/rerun/stokes_catalog_completeness.json \
  results/stokes_catalog_completeness.json
"$PYTHON_ARB" -OO scripts/verify_stokes_catalog_completeness.py \
  --catalog-npz results/pipe_mode_catalog_R128.npz \
  --R-N 128 --workers "$WORKERS" \
  --out-json build/rerun/stokes_catalog_completeness_R128.json
"$PYTHON_ARB" -OO scripts/diff_rerun_vs_locked.py --exact \
  build/rerun/stokes_catalog_completeness_R128.json \
  results/stokes_catalog_completeness_R128.json

if [[ "$MODE" == "full" ]]; then
  echo "=== [4/9] FULL 5-Re_P 100% Zero-Cache Cold Open-CPU Proof Recomputation (python3 -OO, point_jobs=${POINT_JOBS}) ==="
  if [[ "$POINT_JOBS" -le 1 ]]; then
    for re_i in 2048 2112 2176 2240 2304; do
      "$PYTHON_ARB" -OO scripts/verify_pipe_open_cpu.py \
        --re-p "$re_i" \
        --data-dir data \
        --catalog-npz results/pipe_mode_catalog_R128.npz \
        --g0-json build/rerun/g0_pipe_audit_local.json \
        --workers "$WORKERS" \
        --out-dir build/rerun
    done
  else
    PIDS=()
    for re_i in 2048 2112 2176 2240 2304; do
      "$PYTHON_ARB" -OO scripts/verify_pipe_open_cpu.py \
        --re-p "$re_i" \
        --data-dir data \
        --catalog-npz results/pipe_mode_catalog_R128.npz \
        --g0-json build/rerun/g0_pipe_audit_local.json \
        --workers "$WORKERS" \
        --out-dir build/rerun > "build/rerun/full_replay_Re${re_i}.log" 2>&1 &
      PIDS+=("$!")
      if [[ "${#PIDS[@]}" -ge "$POINT_JOBS" ]]; then
        wait "${PIDS[0]}"
        PIDS=("${PIDS[@]:1}")
      fi
    done
    for pid in "${PIDS[@]}"; do
      wait "$pid"
    done
    for re_i in 2048 2112 2176 2240 2304; do
      echo "--- Full Replay Re_P=${re_i} Summary ---"
      tail -n 3 "build/rerun/full_replay_Re${re_i}.log"
    done
  fi
  CERT_DIR="build/rerun"
  G0_USE="build/rerun/g0_pipe_audit_local.json"
else
  echo "=== [4/9] Fast Open-CPU Verification (Precomputed Certs + All-Orbit CPU Residual & Burnside Strain Check) ==="
  "$PYTHON_ARB" -OO scripts/verify_pipe_open_cpu.py \
    --fast-verify \
    --data-dir data \
    --catalog-npz results/pipe_mode_catalog_R128.npz \
    --res-dir results \
    --workers "$WORKERS" \
    --out-dir build/rerun
  CERT_DIR="results"
  G0_USE="results/g0_pipe_audit_x86_64.json"
fi

echo "=== [5/9] Standalone Dual >=266-bit Arb + Exact Python Fraction Theorem Closure (with Raw GL-176 Norms & Bulk Enclosures, python3 -OO) ==="
"$PYTHON_ARB" -OO scripts/verify_pipe_closure_arb.py \
  --res-dir "$CERT_DIR" \
  --data-dir data \
  --catalog-npz results/pipe_mode_catalog_R128.npz \
  --g0-json "$G0_USE" \
  --precert-json build/rerun/arb_precert_constants.json \
  --completeness-96 build/rerun/stokes_catalog_completeness.json \
  --completeness-128 build/rerun/stokes_catalog_completeness_R128.json \
  --verify-raw-norms \
  --out-json build/rerun/pipe_theorem_closure.json
if [[ "$MODE" == "full" ]]; then
  echo "--- Provenance-Separated Numerical Regression Comparison (Fresh Cold Certs vs Locked Reference) ---"
  for re_i in 2048 2112 2176 2240 2304; do
    "$PYTHON_ARB" -OO scripts/diff_rerun_vs_locked.py --cert-mode --rtol 1e-4 \
      --g0-json build/rerun/g0_pipe_audit_local.json \
      "build/rerun/pipe_cert_Re${re_i}_open_cpu.json" \
      "results/pipe_cert_Re${re_i}_open_cpu.json"
  done
else
  "$PYTHON_ARB" -OO scripts/diff_rerun_vs_locked.py --exact \
    build/rerun/pipe_theorem_closure.json \
    results/pipe_theorem_closure.json
fi

echo "=== [6/9] Executing 4 Mandatory Hostile Negative Controls (python3 -OO) ==="
"$PYTHON_ARB" -OO scripts/run_neg_controls.py \
  --res-dir results \
  --data-dir data \
  --catalog-npz results/pipe_mode_catalog_R128.npz \
  --out-json build/rerun/neg_controls_report.json
"$PYTHON_ARB" -OO scripts/diff_rerun_vs_locked.py --neg-ctrl-mode --rtol 1e-12 \
  build/rerun/neg_controls_report.json \
  results/neg_controls_report.json

echo "=== [7/9] Regenerating Tables & Figures + Compiling PDF From Unpacked Canonical arXiv Tarball ==="
rm -rf build/rerun_paper build/rerun_tarball
mkdir -p build/rerun_paper/figures build/rerun_tarball
"$PYTHON_PLOT" -OO scripts/make_tables_and_figs.py \
  --out-dir build/rerun_paper \
  --res-dir results \
  --data-dir data
for tabf in tab_branch_summary.tex tab_shell_coercivity.tex tab_arb_verification.tex; do
  diff -u "paper/${tabf}" "build/rerun_paper/${tabf}"
done
for figf in fig1_pipe_hero fig2_pipe_radii_and_branch fig3_pipe_shells_and_margins; do
  test -s "build/rerun_paper/figures/${figf}.pdf"
  test -s "build/rerun_paper/figures/${figf}.png"
done
tar -xzf paper/pipe3d_cap_arxiv.tar.gz -C build/rerun_tarball
(
  cd build/rerun_tarball
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
  bibtex manuscript >/dev/null
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
  pdflatex -interaction=nonstopmode manuscript.tex > pdflatex_final.log
)
"$PYTHON_ARB" -OO - "build/rerun_tarball/manuscript.log" <<'PYEOF'
import re, sys
log_txt = open(sys.argv[1], errors="replace").read()
warns = [ln for ln in log_txt.splitlines() if ("Warning:" in ln or "Overfull \\hbox" in ln or "Underfull \\hbox" in ln)]
if warns:
    raise RuntimeError(f"LaTeX build from unpacked paper/pipe3d_cap_arxiv.tar.gz had {len(warns)} warnings/box issues: {warns[:5]}")
m_pg = re.search(r"Output written on manuscript\.pdf \((\d+) pages", log_txt)
if not m_pg:
    raise RuntimeError("Could not find page count in manuscript.log")
print(f"  (tables byte-identical; 3 PDF+PNG figures regenerated; unpacked tarball compiled cleanly to {m_pg.group(1)} pages, 0 warnings)")
PYEOF

echo "=== [8/9] Deterministic Number, Outward-Rounding, Clean-Room, Tarball & Manifest Gate (python3 -OO) ==="
"$PYTHON_ARB" -OO scripts/verify_paper_numbers.py --self-test-mutants

echo "=== [9/9] 100% OPEN-CPU VERIFICATION, REPRODUCTION & NEGATIVE CONTROLS COMPLETE ==="
