# A Computer-Assisted Existence Proof of Three-Dimensional Traveling Waves in Circular Hagen-Poiseuille Pipe Flow (`v2.0.0` - 100% Open-CPU)

This self-contained repository archives the **100% open-source CPU verifier**, locked 100%-cold zero-cache proof certificates, exact binary64 weighted-Jacobi polynomial velocity fields, compact cylindrical Bessel-Stokes mode catalog (`results/pipe_mode_catalog_R128.npz`), zero-FMA C99 / single-threaded OpenBLAS inside checked OpenMP tiles directed-rounding library (`src/pipe_rump_core.c`, `src/pipe_res_strain.c`), Gate G0 machine-instruction, subnormal-input BLAS & multi-threaded OpenMP mutant audit (`results/g0_pipe_audit_x86_64.json`), standalone `>= 266`-bit CPU FLINT/Arb + exact squared rational (`fractions.Fraction`) closure (`results/pipe_theorem_closure.json`), `4` mandatory negative controls under `python3 -OO` (`results/neg_controls_report.json`), deterministic table/figure generators, anchored verification gate, and LaTeX manuscript for:

> **Kristoffer Selberg**, *A Computer-Assisted Existence Proof of Three-Dimensional Traveling Waves in Circular Hagen-Poiseuille Pipe Flow* (2026). (`kselberg@alumni.princeton.edu`, ORCID: [0009-0007-7995-7655](https://orcid.org/0009-0007-7995-7655))

Public archive: `https://github.com/krisselberg/pipe-3d-cap-cert` (release tag `v2.0.0`, MIT-licensed verification code built on BSD-3-Clause OpenBLAS and LGPL FLINT/Arb; **100% self-contained with zero closed binaries on the reference Linux `x86_64` stack and zero external binary downloads**).

![Five certified isolated 3D circular Hagen-Poiseuille pipe traveling waves (Re_P = 2048..2304, alpha = 39/16, G = <R_3, S> symmetry)](paper/figures/fig1_pipe_hero.png)

## Main Theorem Summary

At exact binary-dyadic axial wavenumber $\alpha = 39/16 = 2.4375$ ($L_z = 32\pi/39$) in the unit-radius circular pipe $\Omega = D_1 \times [0, L_z)$ driven by a prescribed constant axial pressure gradient with no body force, inside the order-$6$ three-fold shift-reflect invariant subspace $\mathcal{G} = \langle R_3, \mathcal{S}\rangle \cong D_3$, there exists at each of the five fixed Reynolds numbers $\mathrm{Re}_P \in \{2048, 2112, 2176, 2240, 2304\}$ (bulk $\mathrm{Re}_m \in [1641.6, 1899.9]$) a smooth classical $C^\infty(\overline{\Omega})^3$ traveling-wave solution $u_{\mathrm{tot}}^*(r,\theta,z,t) = (1 - r^2)\hat{e}_z + u^*(r,\theta,z - c^* t)$ inside $\overline{B}_{X_{\mathcal{G}}}((\bar{u}, \bar{c}), r^*)$ that is locally unique within the phase-fixed $\mathcal{G}$-symmetric space $X_{\mathcal{G}} = V_{\mathcal{G}} \times \mathbb{R}$ (modulo axial shift, pinned by the affine phase condition $\Phi_{\mathrm{pin}}(u^*) = 0$) inside strictly interior balls $\overline{B}_{X_{\mathcal{G}}}((\bar{u}, \bar{c}), r_+)$ (common radius $r_+ = 7.0 \times 10^{-7}$ across all five points). Nonzero real signed-pair harmonics $\|u^*_{(0,\pm 1)}\|_V > 0.050536 \gg r^*$ and $\|u^*_{(\pm 3, 0)}\|_V > 0.3415 \gg r^*$ rigorously exclude the shift-and-rotate `N3` symmetry of Pringle, Duguet, and Kerswell (2009), prove exact $D_3$ isotropy inside $O(2) \times S^1_z$, establish minimal axial period $L_z$, and exclude continuous screw symmetry.

All inequality bounds below are computed **100% cold on open CPU** with zero cross-run `Q_up` cache reuse (`results/pipe_cert_Re*_open_cpu.json`, `"proof_mode": "100pct_open_cpu_x86_64"`, `"qup_cache_reused": false`, `"qup_sectors_computed_cold": 1666`) and strictly outward-rounded via `Decimal.from_float` from the standalone `>= 266`-bit FLINT/Arb + exact squared rational (`fractions.Fraction`) closure (`results/pipe_theorem_closure.json`):

| $\mathrm{Re}_P$ | $\mathrm{Re}_m$ | $c^*/U_{\mathrm{b}}$ | $\lambda_{\min}(Q_3) \ge$ | $K_0 \le$ | $\|F\|_{V^*} \le$ | $Z_1 \le$ | $\Delta \ge$ | $r^*$ | $Z_1 + Z_2 r^* \le$ | $c^*$ enclosure | $\|u^*\|_V / r^* \ge$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1641.6 | 1.323 | 0.06050 | 480.10 | 1.592e-10 | 0.13885 | 0.4365 | 1.5064e-7 | 0.4397 | [0.5301793, 0.5301800] | 4.18e6 |
| 2112 | 1711.3 | 1.335 | 0.05500 | 273.03 | 1.021e-10 | 0.06762 | 0.8040 | 4.5701e-8 | 0.1212 | [0.5408550, 0.5408553] | 1.34e7 |
| 2176 | 1775.9 | 1.342 | 0.04786 | 242.37 | 7.978e-11 | 0.05799 | 0.8459 | 3.1156e-8 | 0.0914 | [0.5478202, 0.5478204] | 1.94e7 |
| 2240 | 1838.5 | 1.348 | 0.04052 | 248.54 | 7.354e-11 | 0.06036 | 0.8416 | 2.9526e-8 | 0.0938 | [0.5531288, 0.5531290] | 2.02e7 |
| 2304 | 1899.9 | 1.352 | 0.03278 | 296.03 | 6.813e-11 | 0.07499 | 0.7998 | 3.3252e-8 | 0.1211 | [0.5574477, 0.5574479] | 1.78e7 |

## 100% Open-Source CPU Verification Stack

Every computation from `data/*.npz` and `results/pipe_mode_catalog_R128.npz` to `certified=True` executes inside a 100% open-source CPU verification stack (MIT-licensed verification code on BSD-3-Clause OpenBLAS and LGPL FLINT/Arb; zero closed binaries on the reference Linux `x86_64` stack, zero `assert` statements, identical behavior under `python3 -OO`):

- **Zero-FMA C99 / Single-Threaded OpenBLAS Inside Checked OpenMP Tiles (`src/pipe_rump_core.{c,h}`, `src/pipe_res_strain.{c,h}`, `src/pipe_ftz_shim.c`, `src/pipe_rump_py.py`, `Makefile`):**
  Compiled with `-std=c99 -O2 -fopenmp -frounding-math -ffp-contract=off -fno-fast-math -fno-associative-math -fno-reciprocal-math` (plus `-mno-fma` on Linux `x86_64`). All proof-bearing dense matrix products (`L_cc`, `L_col_c`, `L_ext_c`, `L_c_col`, `L_c_ext`, `A_c`, `W_ccol^T`, `E_cc`, `R_off`, Rump Shift-Cholesky residual, verified rank-`512` low-rank split) tile output blocks across OpenMP threads and invoke **strictly single-threaded** OpenBLAS `dgemm`/`dsyrk` (`openblas_get_num_threads() == 1` asserted on every proof call) inside every OpenMP worker, checking IEEE-754 `FE_TONEAREST`, `FTZ=0`/`DAZ=0`, and the subnormal product `2^{-1074} * 2^{1023} = 2^{-51}` before and after each tile call, paired with Jeannerod-Rump binary64 error enclosures (including explicit additive underflow allowance). Compiler, `.so`, and OpenBLAS runtime provenance (`openblas_get_config`, `openblas_get_corename`, `openblas_get_parallel`, `proof_blas_threads == 1`) are recorded in every certificate and Gate G0 report.
- **Gate G0 Audit, Subnormal-BLAS & Multi-Threaded Mutant Battery (`scripts/audit_pipe_g0.py`, `results/g0_pipe_audit_x86_64.json`):**
  Runs `objdump -d` over the compiled C99 shared libraries (`0` unguarded FMA instructions in directed C kernels, plus an `objdump` FMA visibility positive control), verifies live `FE_TONEAREST`/`FE_UPWARD`/`FE_DOWNWARD`, `FTZ=0/DAZ=0`, subnormal-input `dgemm`/`dsyrk` (`2^{-1074} * 2^{1023} = 2^{-51}` across `NN/NT/TN/TT` and `2^{-1074} * 2^{500} = 2^{-574}` on `dsyrk`), deep-subnormal (`10^{-320}`) DGEMM against `400`-digit Arb, Shift-Cholesky, `3x3` Sylvester strain, 2D mid-rad FFT, NaN/Inf/nonsym controls, and live mutants including `MUTANT_OMP_WORKER_SKIP_ROUND` (a `65,536`-element multi-threaded OpenMP rounding-skip mutant).
- **Full 5-Point Open-CPU Proof Verifier (`scripts/verify_pipe_open_cpu.py`, `results/pipe_cert_Re{2048..2304}_open_cpu.json`):**
  - Verifies exact $V_{\mathcal{G}}$ membership across **all `596`** canonical orbits of $\bar{u}$ and **all `579`** canonical orbits of $u_0$ (exact polynomial $r=1$ no-slip, algebraic $r=0$ pole regularity, and $\nabla\cdot u = 0$, independently spot-checked at 3 interior radii in `>= 266`-bit Arb to `1e-50`).
  - Certifies all `47,139` canonical / `92,946` discrete cylindrical Bessel-Stokes eigenmodes with exact analytical Lommel normalization (`scripts/verify_stokes_catalog_completeness.py` proves `0` undecided, `0` missed, `0` duplicates for $R \le 96$ [`38,832` modes] and $R \le 128$ [`92,946` modes]), plus Wirtinger-induction ordinal first-Bessel-zero certification ($\nu = 0..126$) and uniform orbit-weighted amplitude $\max_j M_{\mathrm{orb}}(j) A_j \le 0.970$ (`scripts/verify_precert_constants_arb.py`).
  - Certifies the **6x Burnside $D_3 = \langle R_3, \mathcal{S}\rangle$ symmetry-reduced cylindrical strain Sylvester grid**: `805,502,976` full-cylinder grid points (`4097 x 768 x 256`) $\to$ `268,500,992` $R_3$-sector points (`4097 x 256 x 256`) $\to$ `134,250,496` unique indexed cylindrical sample orbits (`4097 x 256 x 128`), `0` Sylvester fails across all 5 points.
  - Computes complete all-orbit 3D PDE residuals (`2,703` rectangular test slots covering the `2,317` reachable signed-support orbits/pt, `176` Gauss nodes, zero-FMA 2D mid-rad FFT, `266`-bit Arb complementary-energy witnesses + exact Poincaré bounds) feeding $Y_0$ directly.
  - Assembles all 5 dense Jacobian blocks (`92,946 x 20,661`), computes $A_c$ and $W_{c,\mathrm{col}}^T$ openly on CPU, verifies $E_{cc}$, $R_{\mathrm{off}}$, Rump Shift-Cholesky collar coercivity ($18{,}171 \times 18{,}171$), verified rank-`512` low-rank split, **unconditional** $\delta_{\mathrm{Bessel},V}$ continuous far-tail envelope ($R > 128 \to \infty$; `1,666` Region B + `670` Region A = `2,336` total reachable far-tail harmonics), exact Region-A weighted-Chebyshev Gram, and exact CPU $c_{\mathrm{far,ub}}$. Every certifying run is strictly 100% zero-cache cold (`qup_cache_reused: false`, `qup_sectors_computed_cold: 1666`; zero external or cross-point `Q_up` cache).
- **Standalone Dual `>= 266`-bit Arb + Exact Squared Rational (`Fraction`) Closure & 4 Negative Controls (`scripts/verify_pipe_closure_arb.py`, `scripts/run_neg_controls.py`):**
  Audits SHA-256 input and Gate G0 binary bindings, mandatory radial degree caps before GL-176 quadrature, raw polynomial norms and all 20 derived bulk-flow intervals (`--verify-raw-norms` enabled by default), Shift-Cholesky posterior audit (`shift - eps_chol - err_form >= mu_col_lo`), $Q_3 \succ 0$, $\Delta > 0$, $p(r^*), p(r_+) < 0$, $Z_1 + Z_2 r^* < 1$, non-laminar, 3D, `N3` exclusion (`>= 0.050536`), and exact `D_3` isotropy (`>= 0.3415`) in both `266`-bit Arb and exact squared Python `fractions.Fraction` arithmetic, and verifies `4/4` hostile negative controls under `python3 -OO` (including high-degree GL-176 invisible-perturbation rejection, Gauss-Legendre duplicate-start rejection, and `--cert-mode` provenance validation; dense-matrix and far-tail operator quantities `mu_col_lo`, `E_cc`, `R_off`, `norm_Ac`, `norm_Wccol`, `norm_Lcolc`, `norm_X`, `d1_ext`, `d1_far_vel`, `d2_c_ext`, `d2_col_ext`, `d2_far`, `svd_Ac`, `svd_Wccol` are bound by `--full-replay`).

## Release Layout & Self-Contained Reproduction

- `src/`: `pipe_rump_core.{c,h}`, `pipe_res_strain.{c,h}`, `pipe_ftz_shim.c`, `pipe_rump_py.py`, `pipe_poly_basis.py`.
- `data/`: exact binary64 weighted-Jacobi polynomial fields (`n3_Re*_exact_poly.npz` for $\bar{u}$ and `u0_Re*_deg132.npz` for $u_0$) for $\mathrm{Re}_P \in \{2048, 2112, 2176, 2240, 2304\}$. Note: the `n3_Re*_exact_poly.npz` files retain the legacy `n3_` filename prefix and historical continuation metadata scalars (`symmetry='N3'`, `res_Vstar`) that are ignored by the verifier; the certified symmetry group is strictly $\mathcal{G} = \langle R_3, \mathcal{S}\rangle \cong D_3$ (`N3` rigorously excluded via $\|u^*_{(0,\pm 1)}\|_V > 0.050536 \gg r^*$).
- `results/`: `pipe_cert_Re{2048..2304}_open_cpu.json`, `g0_pipe_audit_x86_64.json`, `pipe_theorem_closure.json`, `neg_controls_report.json`, `arb_precert_constants.json`, `stokes_catalog_completeness.json`, `stokes_catalog_completeness_R128.json`, `pipe_mode_catalog_R128.npz`, and `manifest_sha256.json`.
- `scripts/`: `audit_pipe_g0.py`, `run_neg_controls.py`, `verify_pipe_res_strain_test.py`, `verify_precert_constants_arb.py`, `verify_stokes_catalog_completeness.py`, `verify_pipe_open_cpu.py`, `verify_pipe_closure_arb.py`, `diff_rerun_vs_locked.py`, `make_tables_and_figs.py`, `verify_paper_numbers.py` (`50`-mutant self-test suite), `lock_manifest.py`.
- `paper/`: `manuscript.tex`, `manuscript.bbl`, `references.bib`, `tab_*.tex`, `figures/fig*.{pdf,png}`, `abstract_plain.txt`, `manuscript.pdf`, and `pipe3d_cap_arxiv.tar.gz`.

Requirements: GCC + OpenBLAS + `binutils` (`objdump`), Python 3.10+ with `python-flint`, `numpy`, and `matplotlib`, and TeX Live (`pdflatex`, `bibtex`).

```bash
git clone https://github.com/krisselberg/pipe-3d-cap-cert.git
cd pipe-3d-cap-cert

# Fast laptop / server verification (Linux x86_64 and Apple Silicon arm64): builds zero-FMA C99 core,
# Gate G0 + multi-threaded OpenMP & subnormal-BLAS mutants, miniature FFT/strain suite, Stokes completeness
# R<=96 & R<=128, live residual/Burnside/raw-norm fast-verify with 266-bit Arb radii-polynomial re-closure,
# 266-bit Arb + exact squared Fraction closure, 4 negative controls under -OO, regenerated tables/figures,
# unpacked tarball PDF build, and 50-mutant manifest/number audit:
./reproduce.sh --fast-verify

# Full 5-Re_P 100% zero-cache cold Open-CPU proof recomputation from data/*.npz inputs (x86_64 multi-core Linux server, >=64 GiB RAM; optional --point-jobs 3 on >=128c/256GiB):
./reproduce.sh --full-replay --workers 64
```

## Citation

```bibtex
@misc{Selberg2026Pipe,
  author       = {Selberg, Kristoffer},
  title        = {A Computer-Assisted Existence Proof of Three-Dimensional Traveling Waves in Circular Hagen--Poiseuille Pipe Flow},
  year         = {2026},
  howpublished = {Preprint and 100\% open-CPU verification archive at \url{https://github.com/krisselberg/pipe-3d-cap-cert}},
  note         = {Release tag \texttt{v2.0.0}}
}
```

## License

All verification code, C99 directed-rounding kernels, proof certificates, scripts, and manuscript sources are released under the [MIT License](LICENSE). Runtime dependencies carry their own open-source licenses (OpenBLAS under BSD-3-Clause, FLINT/Arb under LGPL).
