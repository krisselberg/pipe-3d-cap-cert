#!/usr/bin/env python3
"""
4 Mandatory Hostile Planted Negative Controls for the 100% Open-Source CPU
Pipe-3D CAP Verification Stack (designed to run directly under `python3 -OO`).

Controls verified:
  1. FTZ=1 rejected: enables hardware MXCSR FTZ/DAZ (x86_64) or FPCR FZ (aarch64)
     via libpipe_ftz_shim.so and confirms all IEEE-754 guards, Rump DGEMM,
     3D PDE residual, and Burnside D_3 strain kernels fail closed (!= 0),
     then restores hardware state and confirms clean recovery (== 0).
  2. gamma_{n/2} rejected: runs libpipe_rump_core_mut_halfgamma.so (MUTANT_HALF_GAMMA)
     against clean libpipe_rump_core.so on adversarial near-canceling matrix products
     checked in 400-bit FLINT/Arb, plus confirms verify_pipe_closure_arb.py rejects
     weakened gamma_k_used in E_cc_audit.
  3. Mutated u_bar rejected: perturbs a polynomial coefficient of data/n3_Re2048_exact_poly.npz
     by +1e-5, verifies full CPU PDE residual jumps past radii-polynomial closure
     (disc < 0), and confirms verify_pipe_closure_arb.py rejects mutated polynomial / cert.
  4. Mutated mu_col rejected: tests Rump Shift-Cholesky rejection of an inflated shift
     > lambda_min(M) and confirms verify_pipe_closure_arb.py rejects inflated
     mu_col_lo / Q_3 coercivity eigenvalues.

Zero `assert` statements (100% active under `python3 -O` and `python3 -OO`).
"""
import argparse
import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from flint import arb, arb_mat, ctx

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pipe_poly_basis import (
    arb_to_f64_iv,
    compute_bessel_j_first_zero_arb,
    require_cond,
)
from pipe_rump_py import PipeFtzShim, PipeRumpLib, get_arb_fft_twiddles

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)


def _as_f64_p(arr):
    return np.ascontiguousarray(arr, dtype=np.float64).ctypes.data_as(_C_DBL_P)


def _as_i32_p(arr):
    return np.ascontiguousarray(arr, dtype=np.int32).ctypes.data_as(_C_I32_P)


def _bind_pipe_rs(so_path):
    lib = ctypes.CDLL(os.path.abspath(so_path))
    lib.pipe_rs_is_mutant_build.argtypes = []
    lib.pipe_rs_is_mutant_build.restype = ctypes.c_int
    lib.pipe_rs_check_ieee754_env.argtypes = []
    lib.pipe_rs_check_ieee754_env.restype = ctypes.c_int
    lib.pipe_rs_residual_3d_mr.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
    ]
    lib.pipe_rs_residual_3d_mr.restype = ctypes.c_int
    lib.pipe_rs_strain_d3_sylvester.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_I32_P, _C_I32_P, ctypes.c_double,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        _C_DBL_P, _C_DBL_P,
    ]
    lib.pipe_rs_strain_d3_sylvester.restype = ctypes.c_int64
    return lib


def _strict_json_load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _run_closure_subprocess(res_dir, data_dir, catalog_npz, re_p=2048, verify_raw_norms=False):
    closure_script = os.path.join(THIS_DIR, "verify_pipe_closure_arb.py")
    cmd = [
        sys.executable,
        "-OO",
        closure_script,
        "--res-dir", res_dir,
        "--data-dir", data_dir,
        "--catalog-npz", catalog_npz,
        "--re-list", str(re_p),
        "--allow-missing-g0",
        "--out-json", os.path.join(res_dir, "closure_probe.json"),
    ]
    if verify_raw_norms:
        cmd.append("--verify-raw-norms")
    else:
        cmd.append("--skip-raw-norms")
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _stage_closure_dir(tmpdir, base_cert, res_dir):
    sub_res = os.path.join(tmpdir, "res")
    os.makedirs(sub_res, exist_ok=True)
    for fn in ("arb_precert_constants.json", "stokes_catalog_completeness.json", "stokes_catalog_completeness_R128.json"):
        src = os.path.join(res_dir, fn)
        require_cond(os.path.isfile(src), f"Missing supporting file {src}", FileNotFoundError)
        shutil.copy2(src, os.path.join(sub_res, fn))
    cert_p = os.path.join(sub_res, "pipe_cert_Re2048_open_cpu.json")
    with open(cert_p, "w", encoding="utf-8") as fh:
        json.dump(base_cert, fh, indent=2)
    return sub_res, cert_p


def control_1_ftz_rejected(build_dir):
    clean_so = os.path.join(build_dir, "libpipe_rump_core.so")
    ftz_so = os.path.join(build_dir, "libpipe_ftz_shim.so")
    require_cond(os.path.isfile(clean_so) and os.path.isfile(ftz_so), "Missing compiled C libs for Control 1", FileNotFoundError)

    rump = PipeRumpLib(clean_so, verify_env=True)
    lib_rs = _bind_pipe_rs(clean_so)
    ftz_shim = PipeFtzShim(ftz_so)

    A = np.eye(4, dtype=np.float64)
    B = np.eye(4, dtype=np.float64)
    Cm = np.zeros((4, 4), dtype=np.float64)
    Cr = np.zeros((4, 4), dtype=np.float64)

    tw4 = get_arb_fft_twiddles(4, +1)
    sp_mr = np.zeros((12, 4, 4, 1), dtype=np.float64)
    sp_rr = np.zeros_like(sp_mr)
    sp_mi = np.zeros_like(sp_mr)
    sp_ri = np.zeros_like(sp_mr)
    res_mr = np.zeros((3, 4, 4, 1), dtype=np.float64)
    res_rr = np.zeros_like(res_mr)
    res_mi = np.zeros_like(res_mr)
    res_ri = np.zeros_like(res_mr)
    w_mu = np.array([1.0], dtype=np.float64)
    o_im = np.array([0], dtype=np.int32)
    o_ik = np.array([0], dtype=np.int32)
    o_mb = np.array([1.0], dtype=np.float64)
    o_il = np.array([0.2], dtype=np.float64)
    eo = np.zeros(1, dtype=np.float64)

    s_im = np.array([0], dtype=np.int32)
    s_ik = np.array([0], dtype=np.int32)
    b_rm = np.zeros((1, 6, 1), dtype=np.float64)
    b_rr = np.zeros_like(b_rm)
    b_im = np.zeros_like(b_rm)
    b_ir = np.zeros_like(b_rm)
    b_rm[0, 0, 0] = 1.0
    b_rm[0, 1, 0] = 1.0
    b_im[0, 1, 0] = 1.0
    b_rm[0, 5, 0] = 1.0
    m3_out = ctypes.c_double(0.0)
    eig_out = ctypes.c_double(0.0)

    prev = ftz_shim.set_ftz_daz(1)
    try:
        rc_env_rump = rump.check_ieee754_env()
        rc_env_rs = int(lib_rs.pipe_rs_check_ieee754_env())
        rc_dgemm = int(rump.lib.pipe_rump_dgemm_mr(
            0, 0, 4, 4, 4,
            _as_f64_p(A), None, 4, _as_f64_p(B), None, 4, _as_f64_p(Cm), _as_f64_p(Cr), 4,
        ))
        rc_res = int(lib_rs.pipe_rs_residual_3d_mr(
            4, 4, 1, 2048.0, 2, 2,
            _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
            _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
            _as_f64_p(sp_mr), _as_f64_p(sp_rr), _as_f64_p(sp_mi), _as_f64_p(sp_ri),
            _as_f64_p(w_mu), 1, _as_i32_p(o_im), _as_i32_p(o_ik), _as_f64_p(o_mb), _as_f64_p(o_il),
            _as_f64_p(res_mr), _as_f64_p(res_rr), _as_f64_p(res_mi), _as_f64_p(res_ri), _as_f64_p(eo),
        ))
        rc_strain = int(lib_rs.pipe_rs_strain_d3_sylvester(
            1, 4, 4, 1, _as_i32_p(s_im), _as_i32_p(s_ik), 2.0,
            _as_f64_p(b_rm), _as_f64_p(b_rr), _as_f64_p(b_im), _as_f64_p(b_ir),
            _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
            _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
            ctypes.byref(m3_out), ctypes.byref(eig_out),
        ))
    finally:
        ftz_shim.restore_fp_state(prev)

    # Confirm full recovery after restoring MXCSR/FPCR
    rec_env_rump = rump.check_ieee754_env()
    rec_env_rs = int(lib_rs.pipe_rs_check_ieee754_env())
    rec_dgemm = int(rump.lib.pipe_rump_dgemm_mr(
        0, 0, 4, 4, 4,
        _as_f64_p(A), None, 4, _as_f64_p(B), None, 4, _as_f64_p(Cm), _as_f64_p(Cr), 4,
    ))
    rec_res = int(lib_rs.pipe_rs_residual_3d_mr(
        4, 4, 1, 2048.0, 2, 2,
        _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
        _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
        _as_f64_p(sp_mr), _as_f64_p(sp_rr), _as_f64_p(sp_mi), _as_f64_p(sp_ri),
        _as_f64_p(w_mu), 1, _as_i32_p(o_im), _as_i32_p(o_ik), _as_f64_p(o_mb), _as_f64_p(o_il),
        _as_f64_p(res_mr), _as_f64_p(res_rr), _as_f64_p(res_mi), _as_f64_p(res_ri), _as_f64_p(eo),
    ))
    rec_strain = int(lib_rs.pipe_rs_strain_d3_sylvester(
        1, 4, 4, 1, _as_i32_p(s_im), _as_i32_p(s_ik), 2.0,
        _as_f64_p(b_rm), _as_f64_p(b_rr), _as_f64_p(b_im), _as_f64_p(b_ir),
        _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
        _as_f64_p(tw4[0]), _as_f64_p(tw4[1]), _as_f64_p(tw4[2]), _as_f64_p(tw4[3]),
        ctypes.byref(m3_out), ctypes.byref(eig_out),
    ))

    passed = (
        rc_env_rump != 0
        and rc_env_rs != 0
        and rc_dgemm != 0
        and rc_res != 0
        and rc_strain < 0
        and rec_env_rump == 0
        and rec_env_rs == 0
        and rec_dgemm == 0
        and rec_res == 0
        and rec_strain == 0
    )
    require_cond(passed, f"Control 1 FTZ=1 check failed: ftz_rc={(rc_env_rump, rc_env_rs, rc_dgemm, rc_res, rc_strain)}, rec={(rec_env_rump, rec_env_rs, rec_dgemm, rec_res, rec_strain)}")
    return {
        "id": 1,
        "name": "ftz_daz_1_rejected",
        "rejected": True,
        "ftz_return_codes": {
            "rump_env": rc_env_rump,
            "rs_env": rc_env_rs,
            "dgemm": rc_dgemm,
            "residual": rc_res,
            "strain": rc_strain,
        },
        "restored_return_codes": {
            "rump_env": rec_env_rump,
            "rs_env": rec_env_rs,
            "dgemm": rec_dgemm,
            "residual": rec_res,
            "strain": rec_strain,
        },
        "PASS": True,
    }


def control_2_halfgamma_rejected(build_dir, base_cert, res_dir, data_dir, catalog_npz):
    clean_so = os.path.join(build_dir, "libpipe_rump_core.so")
    mut_so = os.path.join(build_dir, "libpipe_rump_core_mut_halfgamma.so")
    require_cond(os.path.isfile(clean_so) and os.path.isfile(mut_so), "Missing half-gamma mutant SO", FileNotFoundError)

    clean = PipeRumpLib(clean_so, verify_env=True)
    mut = PipeRumpLib(mut_so, verify_env=True)
    require_cond(clean.is_mutant_build() == 0 and mut.is_mutant_build() == 4, "Unexpected mutant build codes")

    ctx.dps = 120
    u = 2.0 ** -53
    eps = u + 2.0 ** -60
    clean_viols = 0
    mut_viols = 0
    for m_dim, k_dim, n_dim in ((4, 64, 4), (8, 128, 8)):
        A = np.zeros((m_dim, k_dim), dtype=np.float64)
        B = np.zeros((k_dim, n_dim), dtype=np.float64)
        A[:, 0] = 1.0
        B[0, :] = 1.0
        A[:, 1:] = 1.0
        B[1:, :] = eps
        Cm_c, Cr_c = clean.dgemm_mr(A, B)
        Cm_m, Cr_m = mut.dgemm_mr(A, B)
        Aa = arb_mat([[arb(float(A[i, j])) for j in range(k_dim)] for i in range(m_dim)])
        Ba = arb_mat([[arb(float(B[i, j])) for j in range(n_dim)] for i in range(k_dim)])
        Cab = Aa * Ba
        for i in range(m_dim):
            for j in range(n_dim):
                exact_val = Cab[i, j]
                if not (bool(arb(float(Cm_c[i, j])) - arb(float(Cr_c[i, j])) <= exact_val) and bool(arb(float(Cm_c[i, j])) + arb(float(Cr_c[i, j])) >= exact_val)):
                    clean_viols += 1
                if not (bool(arb(float(Cm_m[i, j])) - arb(float(Cr_m[i, j])) <= exact_val) and bool(arb(float(Cm_m[i, j])) + arb(float(Cr_m[i, j])) >= exact_val)):
                    mut_viols += 1

    # Also test verify_pipe_closure_arb.py rejecting weakened gamma_{n/2} in E_cc_audit
    tampered = json.loads(json.dumps(base_cert))
    nc = tampered["norms_and_coercivity"]
    k_dim = int(tampered["shells"]["n_c"]) + 1
    u_eps = 2.0 ** -53
    gk_half = ((0.5 * k_dim) * u_eps) / (1.0 - (0.5 * k_dim) * u_eps)
    nc["E_cc_audit"] = {
        "dim": k_dim,
        "gamma_k_used": gk_half,
        "res_frob_ub_hi": float(nc["E_cc_hi"]),
        "jrad_contrib_hi": 0.0,
    }
    with tempfile.TemporaryDirectory() as tmpd:
        sub_res, _ = _stage_closure_dir(tmpd, tampered, res_dir)
        proc = _run_closure_subprocess(sub_res, data_dir, catalog_npz, re_p=2048)

    require_cond(clean_viols == 0 and mut_viols > 0 and proc.returncode != 0, f"Control 2 failed: clean_v={clean_viols}, mut_v={mut_viols}, rc={proc.returncode}")
    return {
        "id": 2,
        "name": "gamma_half_n_rejected",
        "rejected": True,
        "clean_dgemm_violations": clean_viols,
        "half_gamma_dgemm_violations": mut_viols,
        "closure_reject_returncode": int(proc.returncode),
        "PASS": True,
    }


def control_3_mutated_ubar_rejected(base_cert, res_dir, data_dir, catalog_npz, workers=4):
    # Perturb data/n3_Re2048_exact_poly.npz coeff[0, 0] by +1e-5 in temp dir
    orig_sol = os.path.join(data_dir, "n3_Re2048_exact_poly.npz")
    orig_u0 = os.path.join(data_dir, "u0_Re2048_deg132.npz")
    require_cond(os.path.isfile(orig_sol) and os.path.isfile(orig_u0), "Missing Re=2048 NPZ files", FileNotFoundError)

    from verify_pipe_open_cpu import bind_pipe_rs_lib, compute_full_pde_residual_open_cpu
    so_path = os.path.join(ROOT_DIR, "build", "libpipe_rump_core.so")
    lib_rs = bind_pipe_rs_lib(so_path, threads=workers)
    ctx.dps = 80
    j01_a = compute_bessel_j_first_zero_arb(0)

    with tempfile.TemporaryDirectory() as tmpd:
        sub_data = os.path.join(tmpd, "data")
        os.makedirs(sub_data, exist_ok=True)
        shutil.copy2(orig_u0, os.path.join(sub_data, "u0_Re2048_deg132.npz"))
        mut_sol = os.path.join(sub_data, "n3_Re2048_exact_poly.npz")
        with np.load(orig_sol, allow_pickle=False) as d_in:
            payload = {k: np.array(d_in[k], copy=True) for k in d_in.files}
        c_bar = float(payload["c_bar"])
        payload["coeffs_re"][0, 0] = float(payload["coeffs_re"][0, 0]) + 1e-5
        np.savez(mut_sol, **payload)

        res_mut = compute_full_pde_residual_open_cpu(
            lib_rs, mut_sol, 2048, c_bar, j01_a, workers=workers,
            witness_thresh=1e-2, max_witness_orbits=4, ntr_cap=48,
        )
        res_mut_hi = float(res_mut["res_Vstar_hi"])
        # Rigorous lower bound on ||F(u_mut)||_V* via witness-tight (0, 0) orbit residual norm
        # (since on (0,0) axial mode, radial residual directly projects onto Stokes basis modes!)
        k0_hi = float(base_cert["norms_and_coercivity"]["K0_hi"])
        z1_hi = float(base_cert["radii_polynomial"]["Z1_hi"])
        z2_hi = float(base_cert["radii_polynomial"]["Z2_hi"])
        y0_mut = k0_hi * res_mut_hi
        disc_mut = (1.0 - z1_hi) ** 2 - 2.0 * y0_mut * z2_hi
        require_cond(res_mut_hi > 1e-5 and disc_mut < 0.0, f"Mutated u_bar did not destroy radii closure: res={res_mut_hi}, disc={disc_mut}")

        # 3a. Closure rejects mutated polynomial file against original cert (SHA-256 / V_G wall BC)
        sub_res_a, _ = _stage_closure_dir(os.path.join(tmpd, "c3a"), base_cert, res_dir)
        proc_raw = _run_closure_subprocess(sub_res_a, sub_data, catalog_npz, re_p=2048)

        # 3b. Closure rejects tampered cert carrying mutated residual against original data
        tampered = json.loads(json.dumps(base_cert))
        tampered["radii_polynomial"]["res_Vstar_hi"] = res_mut_hi
        tampered["radii_polynomial"]["Y0_hi"] = y0_mut
        tampered["radii_polynomial"]["disc_lo"] = disc_mut
        sub_res_b, _ = _stage_closure_dir(os.path.join(tmpd, "c3b"), tampered, res_dir)
        proc_cert = _run_closure_subprocess(sub_res_b, data_dir, catalog_npz, re_p=2048)

    require_cond(proc_raw.returncode != 0 and proc_cert.returncode != 0, f"Control 3 closure failed to reject: rc_raw={proc_raw.returncode}, rc_cert={proc_cert.returncode}")
    return {
        "id": 3,
        "name": "mutated_u_bar_rejected",
        "rejected": True,
        "perturbation": 1e-5,
        "mutated_res_Vstar_hi": res_mut_hi,
        "mutated_Y0_hi": y0_mut,
        "mutated_disc": disc_mut,
        "closure_raw_reject_rc": int(proc_raw.returncode),
        "closure_cert_reject_rc": int(proc_cert.returncode),
        "PASS": True,
    }


def control_4_mutated_mu_col_rejected(build_dir, base_cert, res_dir, data_dir, catalog_npz):
    clean_so = os.path.join(build_dir, "libpipe_rump_core.so")
    rump = PipeRumpLib(clean_so, verify_env=True)

    # Part A: C Shift-Cholesky rejects inflated mu_col > lambda_min(M)
    rng = np.random.default_rng(20261218)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    eigs = np.linspace(0.50, 0.85, 8)
    M = (Q * eigs[None, :]) @ Q.T
    M = np.ascontiguousarray(0.5 * (M + M.T), dtype=np.float64)
    lam_lo, _, _ = rump.certify_sym_min_eig_lo(M)
    require_cond(lam_lo <= 0.50 + 1e-12 and lam_lo > 0.49, f"Unexpected clean lam_lo={lam_lo}")

    inflated_shift = 0.55
    chol_rejected = False
    try:
        rump.lapack_cholesky(M - inflated_shift * np.eye(8), inplace=False)
    except RuntimeError:
        chol_rejected = True
    rc_res, eps_chol = rump.verify_cholesky_residual(M, inflated_shift, np.eye(8))
    require_cond(chol_rejected and (rc_res != 0 or eps_chol > 0.05), "Control 4 C Shift-Cholesky failed to reject inflated mu_col")

    # Part B: Closure rejects tampered certificate with inconsistent mu_col_lo, inflated lam_min_Q3_lo,
    # forged N3 harmonic norm u_01_V_lo=100, and forged bulk Re_m=[42, 42] (note: full dense-matrix
    # provenance of mu_col_lo/E_cc/R_off is bound by --full-replay, not scalar closure alone).
    tampered_a = json.loads(json.dumps(base_cert))
    tampered_a["norms_and_coercivity"]["mu_col_lo"] = float(base_cert["norms_and_coercivity"]["mu_col_lo"]) + 0.5
    tampered_a["norms_and_coercivity"]["Q3"]["q22_lo"] = float(base_cert["norms_and_coercivity"]["Q3"]["q22_lo"]) + 0.5

    tampered_b = json.loads(json.dumps(base_cert))
    tampered_b["norms_and_coercivity"]["Q3"]["lam_min_Q3_lo"] = float(base_cert["norms_and_coercivity"]["Q3"]["lam_min_Q3_lo"]) + 0.25

    tampered_c = json.loads(json.dumps(base_cert))
    tampered_c["G3_non_trivial_3d"]["u_01_V_lo"] = 100.0

    tampered_d = json.loads(json.dumps(base_cert))
    tampered_d["G3_non_trivial_3d"]["Re_m_enclosure"] = [42.0, 42.0]

    with tempfile.TemporaryDirectory() as tmpd:
        res_a, _ = _stage_closure_dir(os.path.join(tmpd, "c4a"), tampered_a, res_dir)
        res_b, _ = _stage_closure_dir(os.path.join(tmpd, "c4b"), tampered_b, res_dir)
        res_c, _ = _stage_closure_dir(os.path.join(tmpd, "c4c"), tampered_c, res_dir)
        res_d, _ = _stage_closure_dir(os.path.join(tmpd, "c4d"), tampered_d, res_dir)
        proc_a = _run_closure_subprocess(res_a, data_dir, catalog_npz, re_p=2048, verify_raw_norms=False)
        proc_b = _run_closure_subprocess(res_b, data_dir, catalog_npz, re_p=2048, verify_raw_norms=False)
        proc_c = _run_closure_subprocess(res_c, data_dir, catalog_npz, re_p=2048, verify_raw_norms=True)
        proc_d = _run_closure_subprocess(res_d, data_dir, catalog_npz, re_p=2048, verify_raw_norms=True)

    require_cond(
        proc_a.returncode != 0 and proc_b.returncode != 0 and proc_c.returncode != 0 and proc_d.returncode != 0,
        f"Control 4 closure failed to reject: rc=({proc_a.returncode},{proc_b.returncode},{proc_c.returncode},{proc_d.returncode})",
    )

    # Part C: Degree-overflow GL-176 invisible-perturbation control (e.g. (1-s)*P_176(2s-1)*e_z
    # with nb=177 -> deg_r=354 > 133), GL duplicate-start completeness control, and --cert-mode diff control.
    import hashlib
    from pipe_poly_basis import build_gauss_legendre_arb

    with tempfile.TemporaryDirectory() as tmpc:
        # 4e. Degree-overflow perturbation with rebound SHA-256 MUST fail on degree cap before quadrature
        sub_data_deg = os.path.join(tmpc, "data_deg")
        os.makedirs(sub_data_deg, exist_ok=True)
        sol_src = os.path.join(data_dir, "n3_Re2048_exact_poly.npz")
        u0_src = os.path.join(data_dir, "u0_Re2048_deg132.npz")
        shutil.copy2(sol_src, os.path.join(sub_data_deg, "n3_Re2048_exact_poly.npz"))
        u0_bad_p = os.path.join(sub_data_deg, "u0_Re2048_deg132.npz")
        with np.load(u0_src, allow_pickle=False) as u0_in:
            pl = {k: np.array(u0_in[k], copy=True) for k in u0_in.files}
        n_rows_u0, n_cols_u0 = pl["coeffs_re"].shape
        new_cols = max(n_cols_u0, 177)
        cr_big = np.zeros((n_rows_u0, new_cols), dtype=np.float64)
        ci_big = np.zeros((n_rows_u0, new_cols), dtype=np.float64)
        cr_big[:, :n_cols_u0] = pl["coeffs_re"]
        ci_big[:, :n_cols_u0] = pl["coeffs_im"]
        idx00 = int(np.where((pl["mk_m"] == 0) & (pl["mk_k"] == 0))[0][0])
        pl["mk_nb"][idx00] = 177
        if "mk_nr" in pl:
            pl["mk_nr"][idx00] = 177
        cr_big[idx00, 176] = 1.0
        pl["coeffs_re"] = cr_big
        pl["coeffs_im"] = ci_big
        np.savez(u0_bad_p, **pl)
        h_u0 = hashlib.sha256(open(u0_bad_p, "rb").read()).hexdigest()
        cert_deg = json.loads(json.dumps(base_cert))
        cert_deg["sha256_u0_npz"] = h_u0
        res_deg, _ = _stage_closure_dir(os.path.join(tmpc, "res_deg"), cert_deg, res_dir)
        proc_deg = _run_closure_subprocess(res_deg, sub_data_deg, catalog_npz, re_p=2048, verify_raw_norms=True)
        deg_msg = (proc_deg.stdout or "") + (proc_deg.stderr or "")
        degree_overflow_rejected = bool(proc_deg.returncode != 0 and "Degree cap violated" in deg_msg)

        # 4f. Gauss-Legendre duplicate & reordered starting guesses MUST fail at ALL 3 production orders (128, 129, 176),
        #     AND optional residual-witness interface MUST reject over-degree (P_176^2), NaN, and Inf witnesses.
        from pipe_poly_basis import certify_residual_orbit_arb_witness
        gl_orders_ok = True
        for nq_t in (128, 129, 176):
            x_base, _ = np.polynomial.legendre.leggauss(nq_t)
            x_dup = x_base.copy()
            x_dup[1] = x_dup[0]
            x_reord = x_base.copy()
            x_reord[0], x_reord[1] = x_reord[1], x_reord[0]
            for guess_t in (x_dup, x_reord):
                rej_t = False
                try:
                    build_gauss_legendre_arb(nq_t, initial_guesses=guess_t)
                except (ValueError, RuntimeError) as exc_gl:
                    rej_t = ("not strictly disjoint" in str(exc_gl))
                if not rej_t:
                    gl_orders_ok = False
        gl_dup_rejected = gl_orders_ok

        # 4f-ii. Residual witness contract guard (unit axial forcing g = e_z, exact energy = 1/8):
        #        rejects over-degree P_176^2 witness, NaN pressure, and Inf pressure.
        x_w, w_w = build_gauss_legendre_arb(176)
        r_w_fp = np.sqrt([(float(j) + 1.0) / 2.0 for j in x_w])
        w_mu_fp = np.array([float(j) / 2.0 for j in w_w], dtype=np.float64)
        ones_w = np.ones(176, dtype=np.float64)
        zeros_w = np.zeros(176, dtype=np.float64)
        w_args = (0, 0, 39, 16, 2.40482555, 92, x_w, w_w, r_w_fp, w_mu_fp,
                  zeros_w, zeros_w, zeros_w, zeros_w, zeros_w, zeros_w, zeros_w, zeros_w,
                  ones_w, ones_w, zeros_w, zeros_w)
        sq_p176 = np.polynomial.legendre.legmul(np.eye(177)[-1], np.eye(177)[-1])
        bad_witnesses = [
            dict(cw_re=-0.0003 * sq_p176, cw_im=np.zeros_like(sq_p176), cq_re=np.zeros(2), cq_im=np.zeros(2)),
            dict(cw_re=np.zeros(92), cw_im=np.zeros(92), cq_re=np.array([0.0, float("nan")]), cq_im=np.zeros(2)),
            dict(cw_re=np.zeros(92), cw_im=np.zeros(92), cq_re=np.array([0.0, float("inf")]), cq_im=np.zeros(2)),
        ]
        witness_guards_ok = True
        for bw in bad_witnesses:
            rej_bw = False
            try:
                certify_residual_orbit_arb_witness(*w_args, witness=bw)
            except (ValueError, RuntimeError):
                rej_bw = True
            if not rej_bw:
                witness_guards_ok = False

        # 4g. diff_rerun_vs_locked.py --cert-mode:
        #     - accepts cross-host compiler/core_so match with local G0 AND realistic 5e-4 cross-CPU
        #       roundoff-witness drift (E_cc_hi, R_off_hi, delta_col_hi, eps_orth, eps_chol);
        #     - rejects >1e-4 drift in non-roundoff cert fields (e.g., K0_hi);
        #     - rejects mismatched core_so_sha256, null/absent openblas_so_sha256 on both sides,
        #       boolean proof_blas_threads=True, missing --g0-json, qup_cache_reused=True, or threads=2.
        diff_sc = os.path.join(ROOT_DIR, "scripts", "diff_rerun_vs_locked.py")
        c_orig_p = os.path.join(tmpc, "c_orig.json")
        c_alt_p = os.path.join(tmpc, "c_alt.json")
        c_bad_k0_p = os.path.join(tmpc, "c_bad_k0.json")
        c_bad_cache_p = os.path.join(tmpc, "c_bad_cache.json")
        c_bad_thr_p = os.path.join(tmpc, "c_bad_thr.json")
        c_bool_thr_p = os.path.join(tmpc, "c_bool_thr.json")
        c_null_sha_p = os.path.join(tmpc, "c_null_sha.json")
        g0_alt_p = os.path.join(tmpc, "g0_alt.json")
        g0_null_p = os.path.join(tmpc, "g0_null.json")
        with open(c_orig_p, "w") as fh:
            json.dump(base_cert, fh)
        g0_src = _strict_json_load(os.path.join(res_dir, "g0_pipe_audit_x86_64.json"))
        alt_sha = "a" * 64
        g0_alt = json.loads(json.dumps(g0_src))
        g0_alt["production_blas_and_omp"]["blas_provenance"]["core_so_sha256"] = alt_sha
        g0_alt["production_blas_and_omp"]["blas_provenance"]["openblas_corename"] = "ZEN4"
        with open(g0_alt_p, "w") as fh:
            json.dump(g0_alt, fh)
        c_alt = json.loads(json.dumps(base_cert))
        c_alt["host_machine"] = "x86_64-epyc-alt"
        c_alt["blas_provenance"]["compiler_version"] = "gcc-alt"
        c_alt["blas_provenance"]["core_so_sha256"] = alt_sha
        c_alt["blas_provenance"]["openblas_corename"] = "ZEN4"
        # Simulate cross-host EPYC vs 5995WX roundoff-witness drift (~5e-4, strictly < 5e-2)
        c_alt["norms_and_coercivity"]["E_cc_hi"] *= 1.0005
        c_alt["norms_and_coercivity"]["R_off_hi"] *= 1.0005
        c_alt["norms_and_coercivity"]["delta_col_hi"] *= 1.0005
        with open(c_alt_p, "w") as fh:
            json.dump(c_alt, fh)
        c_bk0 = json.loads(json.dumps(c_alt))
        c_bk0["norms_and_coercivity"]["K0_hi"] *= 1.0005
        with open(c_bad_k0_p, "w") as fh:
            json.dump(c_bk0, fh)
        c_bc = json.loads(json.dumps(c_alt))
        c_bc["qup_cache_reused"] = True
        with open(c_bad_cache_p, "w") as fh:
            json.dump(c_bc, fh)
        c_bt = json.loads(json.dumps(c_alt))
        c_bt["blas_provenance"]["proof_blas_threads"] = 2
        with open(c_bad_thr_p, "w") as fh:
            json.dump(c_bt, fh)
        c_bool = json.loads(json.dumps(c_alt))
        c_bool["blas_provenance"]["proof_blas_threads"] = True
        with open(c_bool_thr_p, "w") as fh:
            json.dump(c_bool, fh)
        c_null = json.loads(json.dumps(c_alt))
        c_null["blas_provenance"]["openblas_so_sha256"] = None
        with open(c_null_sha_p, "w") as fh:
            json.dump(c_null, fh)
        g0_null = json.loads(json.dumps(g0_alt))
        g0_null["production_blas_and_omp"]["blas_provenance"]["openblas_so_sha256"] = None
        with open(g0_null_p, "w") as fh:
            json.dump(g0_null, fh)

        r_ok = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", g0_alt_p, c_alt_p, c_orig_p], capture_output=True, text=True)
        r_bk0 = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", g0_alt_p, c_bad_k0_p, c_orig_p], capture_output=True, text=True)
        r_mism = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", os.path.join(res_dir, "g0_pipe_audit_x86_64.json"), c_alt_p, c_orig_p], capture_output=True, text=True)
        r_bc = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", g0_alt_p, c_bad_cache_p, c_orig_p], capture_output=True, text=True)
        r_bt = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", g0_alt_p, c_bad_thr_p, c_orig_p], capture_output=True, text=True)
        r_bool = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", g0_alt_p, c_bool_thr_p, c_orig_p], capture_output=True, text=True)
        r_null = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", "--g0-json", g0_null_p, c_null_sha_p, c_orig_p], capture_output=True, text=True)
        r_nog0 = subprocess.run([sys.executable, "-OO", diff_sc, "--cert-mode", "--rtol", "1e-4", c_alt_p, c_orig_p], capture_output=True, text=True)
        # Also verify --neg-ctrl-mode accepts AVX-512 positive count (64 vs 80) and rejects 0 violations
        nc_ref = {
            "PASS": True, "ALL_PASS": True, "total_controls": 4, "passed_controls": 4,
            "controls": [
                {"id": 1, "PASS": True, "rejected": True},
                {"id": 2, "PASS": True, "rejected": True, "clean_dgemm_violations": 0, "half_gamma_dgemm_violations": 80, "closure_reject_returncode": 1},
                {"id": 3, "PASS": True, "rejected": True},
                {"id": 4, "PASS": True, "rejected": True},
            ],
        }
        nc_64 = json.loads(json.dumps(nc_ref))
        nc_64["controls"][1]["half_gamma_dgemm_violations"] = 64
        nc_0 = json.loads(json.dumps(nc_ref))
        nc_0["controls"][1]["half_gamma_dgemm_violations"] = 0
        nc_ref_p = os.path.join(tmpc, "nc_ref.json")
        nc_64_p = os.path.join(tmpc, "nc_64.json")
        nc_0_p = os.path.join(tmpc, "nc_0.json")
        json.dump(nc_ref, open(nc_ref_p, "w"))
        json.dump(nc_64, open(nc_64_p, "w"))
        json.dump(nc_0, open(nc_0_p, "w"))
        r_nc_ok = subprocess.run([sys.executable, "-OO", diff_sc, "--neg-ctrl-mode", "--rtol", "1e-12", nc_64_p, nc_ref_p], capture_output=True, text=True)
        r_nc_bad = subprocess.run([sys.executable, "-OO", diff_sc, "--neg-ctrl-mode", "--rtol", "1e-12", nc_0_p, nc_ref_p], capture_output=True, text=True)
        cert_mode_diff_ok = bool(
            r_ok.returncode == 0
            and r_bk0.returncode != 0
            and r_mism.returncode != 0
            and r_bc.returncode != 0
            and r_bt.returncode != 0
            and r_bool.returncode != 0
            and r_null.returncode != 0
            and r_nog0.returncode != 0
            and r_nc_ok.returncode == 0
            and r_nc_bad.returncode != 0
        )

    require_cond(
        degree_overflow_rejected and gl_dup_rejected and witness_guards_ok and cert_mode_diff_ok,
        f"Control 4 Part C failed: deg={degree_overflow_rejected}, gl={gl_dup_rejected}, wit={witness_guards_ok}, diff={cert_mode_diff_ok}",
    )

    return {
        "id": 4,
        "name": "mutated_mu_col_and_raw_norms_rejected",
        "rejected": True,
        "clean_lam_lo": lam_lo,
        "inflated_shift": inflated_shift,
        "cholesky_non_pd_rejected": chol_rejected,
        "residual_reject_eps": eps_chol,
        "closure_mu_col_reject_rc": int(proc_a.returncode),
        "closure_q3_minor_reject_rc": int(proc_b.returncode),
        "closure_forged_u01_reject_rc": int(proc_c.returncode),
        "closure_forged_rem_reject_rc": int(proc_d.returncode),
        "degree_overflow_gl176_rejected": degree_overflow_rejected,
        "gl128_duplicate_start_rejected": gl_dup_rejected,
        "gl_all_orders_128_129_176_rejected": gl_orders_ok,
        "residual_witness_guards_ok": witness_guards_ok,
        "cert_mode_diff_provenance_ok": cert_mode_diff_ok,
        "PASS": True,
    }


def _load_or_build_baseline_cert(res_dir, data_dir, allow_synthetic=False):
    cert_p = os.path.join(res_dir, "pipe_cert_Re2048_open_cpu.json")
    if os.path.isfile(cert_p):
        return _strict_json_load(cert_p), False
    require_cond(allow_synthetic, f"Missing {cert_p} (pass --allow-synthetic-baseline only for pre-proof unit tests)", FileNotFoundError)
    # Build deterministic self-consistent Re=2048 baseline cert for pre-proof testing
    from verify_pipe_open_cpu import audit_vg_and_compute_norms_arb, sha256_file
    from pipe_poly_basis import compute_cylindrical_C4_sq_arb
    sol_p = os.path.join(data_dir, "n3_Re2048_exact_poly.npz")
    u0_p = os.path.join(data_dir, "u0_Re2048_deg132.npz")
    cat_p = os.path.join(res_dir, "pipe_mode_catalog_R128.npz")
    with np.load(sol_p, allow_pickle=False) as s_f:
        c_bar = float(s_f["c_bar"])
    c4_a, j01_a = compute_cylindrical_C4_sq_arb(39, 16, N_sub=4096)
    nd = audit_vg_and_compute_norms_arb(sol_p, u0_p, 2048, c_bar, c4_a, j01_a)
    ctx.dps = 100
    gc_a = arb(1) / arb(2)
    c4_hi = arb_to_f64_iv(c4_a)[1]
    j01_lo = arb_to_f64_iv(j01_a)[0]
    s_grid, eps_lip, s_max = 1.1615, 0.0125, 1.174021
    alpha_col = arb_to_f64_iv(arb(1) - arb(2048) * arb(s_max) / (arb(78) ** 2))[0]
    alpha_inf = arb_to_f64_iv(arb(1) - arb(2048) * arb(s_max) / (arb(96) ** 2))[0]
    tau, ecc, roff, nlcolc, nx = 0.11452, 1.06e-7, 1.46e-8, 3.7881, 2.067
    dcol = arb_to_f64_iv(arb(roff) * arb(nx) + (arb(roff) + arb(nlcolc) + arb(tau) * arb(nx)) * (arb(ecc) / (arb(1) - arb(ecc))) * arb(nx))[1]
    mu_col = 0.5214
    q11 = arb_to_f64_iv(arb(tau) * (arb(1) - arb(ecc)))[0]
    q22 = arb_to_f64_iv(arb(mu_col) - arb(dcol))[0]
    q33 = alpha_inf
    d1_ext, d1_far_vel, cfar = 0.1533, 0.24, nd["c_far_ub_hi"]
    d1_far = arb_to_f64_iv((arb(d1_far_vel) ** 2 + arb(cfar) ** 2).sqrt())[1]
    d1_inf = arb_to_f64_iv((arb(d1_ext) ** 2 + arb(d1_far) ** 2).sqrt())[1]
    u_a, ff_a, rem_a, d2_far = 1.0003, 0.4714, 1.2866, 0.2478
    d2_c_far = arb_to_f64_iv(arb(u_a) * arb(ff_a) + arb(rem_a) * arb(d2_far))[1]
    d2_c_ext = 0.3864
    d2_c_inf = arb_to_f64_iv((arb(d2_c_ext) ** 2 + arb(d2_c_far) ** 2).sqrt())[1]
    u_w, ff_w, rem_w = 1.0003, 0.2002, 0.9647
    d2_col_far = arb_to_f64_iv(arb(u_w) * arb(ff_w) + arb(rem_w) * arb(d2_far))[1]
    d2_col_ext = 0.0885
    d2_col_inf = arb_to_f64_iv((arb(d2_col_ext) ** 2 + arb(d2_col_far) ** 2).sqrt())[1]
    q12 = arb_to_f64_iv(arb(roff) / arb(2))[1]
    q13 = arb_to_f64_iv((arb(d1_inf) + arb(tau) * arb(d2_c_inf)) / arb(2))[1]
    q23 = arb_to_f64_iv(arb(d2_col_inf) / arb(2))[1]
    Q3 = np.array([[q11, -q12, -q13], [-q12, q22, -q23], [-q13, -q23, q33]])
    lam_q3 = float(np.linalg.eigvalsh(Q3)[0]) - 1e-8
    ca = arb(lam_q3)
    d3_lo = arb_to_f64_iv((arb(q11) - ca) * ((arb(q22) - ca) * (arb(q33) - ca) - arb(q23) ** 2) - arb(q12) * (arb(q12) * (arb(q33) - ca) + arb(q23) * arb(q13)) - arb(q13) * (arb(q12) * arb(q23) + (arb(q22) - ca) * arb(q13)))[0]
    nac, nwcc = 190.28, 19.21
    aw, bw = arb(tau) * arb(nac), arb(nwcc)
    sw = aw * aw + bw * bw + arb(1)
    nw_hi = arb_to_f64_iv(((sw + (sw * sw - arb(4) * aw * aw).sqrt()) / arb(2)).sqrt())[1]
    k0_hi = arb_to_f64_iv(arb(nw_hi) / ca)[1]
    res_hi = 1.75e-10
    y0_hi = arb_to_f64_iv(arb(k0_hi) * arb(res_hi))[1]
    z1_hi = arb_to_f64_iv(arb(k0_hi) * arb(nd["eps_dL_aug_hi"]))[1]
    kap = arb(1) / (gc_a * arb(c4_hi) * arb(j01_lo))
    m2 = arb(2048) * arb(c4_hi) * (arb(1) + (arb(1) + kap * kap).sqrt())
    z2_hi = arb_to_f64_iv(arb(k0_hi) * m2)[1]
    omz1 = arb(1) - arb(z1_hi)
    disc_a = omz1 * omz1 - arb(2) * arb(y0_hi) * arb(z2_hi)
    rm = arb_to_f64_iv((omz1 - disc_a.sqrt()) / arb(z2_hi))[1]
    rs = arb_to_f64_iv(arb(rm) * arb("1.5"))[1]
    rp = arb_to_f64_iv((omz1 + disc_a.sqrt()) / arb(z2_hi))[0]
    for _ in range(8):
        if bool((arb(z2_hi) / arb(2)) * arb(rp) ** 2 - omz1 * arb(rp) + arb(y0_hi) < 0):
            break
        rp = math.nextafter(rp, -math.inf)
    prs = arb_to_f64_iv((arb(z2_hi) / arb(2)) * arb(rs) ** 2 - omz1 * arb(rs) + arb(y0_hi))[1]
    prp = arb_to_f64_iv((arb(z2_hi) / arb(2)) * arb(rp) ** 2 - omz1 * arb(rp) + arb(y0_hi))[1]
    contr = arb_to_f64_iv(arb(z1_hi) + arb(z2_hi) * arb(rs))[1]
    c_enc = list(arb_to_f64_iv((arb(c_bar) - arb(rs) / gc_a).union(arb(c_bar) + arb(rs) / gc_a)))
    c_rad = arb_to_f64_iv(arb(rs) / gc_a)[1]
    u_eps = 2.0 ** -53
    gk = (20662 * u_eps) / (1.0 - 20662 * u_eps)
    cert = {
        "verdict": "CERTIFIED_PROVEN",
        "proof_mode": "100pct_open_cpu_x86_64",
        "host_bound_path_ops_outward_rounded": True,
        "Re_P": 2048.0,
        "alpha": 2.4375,
        "alpha_exact": "39/16",
        "c_bar": c_bar,
        "gamma_c": 0.5,
        "sha256_sol_npz": sha256_file(sol_p),
        "sha256_u0_npz": sha256_file(u0_p),
        "sha256_catalog_npz": sha256_file(cat_p),
        "shells": {"R_c": 78.0, "R_N": 96.0, "R_ext": 128.0, "n_c": 20661, "n_col": 18171, "n_ext": 54114, "K_svd": 512},
        "constants": {
            "C4_sq_hi": c4_hi, "j01_lo": j01_lo, "S_grid_cert": s_grid, "eps_S_lip_hi": eps_lip, "S_max_hi": s_max,
            "R_star_hi": arb_to_f64_iv((arb(2048) * arb(s_max)).sqrt())[1],
            "alpha_col_lo": alpha_col, "alpha_inf_lo": alpha_inf,
            "eps_dL_hi": nd["eps_dL_aug_hi"], "eps_dL_aug_hi": nd["eps_dL_aug_hi"], "c_far_ub_hi": cfar,
            "quad_err_entry_hi": nd["quad_err_entry_hi"], "delta_bessel_V_hi": nd["delta_bessel_V_hi"],
            "bessel_trunc_extra_hi": 0.0, "pin_c_loc": 1238,
        },
        "norms_and_coercivity": {
            "E_cc_hi": ecc, "E_cc_audit": {"dim": 20662, "gamma_k_used": gk, "res_frob_ub_hi": ecc, "jrad_contrib_hi": 0.0},
            "R_off_hi": roff, "norm_Ac_hi": nac, "norm_Wccol_hi": nwcc, "norm_W_hi": nw_hi,
            "norm_Lcolc_hi": nlcolc, "norm_X_hi": nx, "delta_col_hi": dcol, "tau": tau, "mu_col_lo": mu_col,
            "mu_col_eff_lo": q22, "burnside_D3_orbits": 134250496, "sylvester_fail_count": 0,
            "d1_ext_hi": d1_ext, "d1_far_vel_hi": d1_far_vel, "d1_far_hi": d1_far, "d1_inf_hi": d1_inf,
            "c_far_ub_hi": cfar, "d2_c_ext_hi": d2_c_ext, "d2_c_far_hi": d2_c_far, "d2_c_inf_hi": d2_c_inf,
            "d2_col_ext_hi": d2_col_ext, "d2_col_far_hi": d2_col_far, "d2_col_inf_hi": d2_col_inf, "d2_far_hi": d2_far,
            "svd_Ac": {"u_hi": u_a, "frob_far_hi": ff_a, "rem_hi": rem_a},
            "svd_Wccol": {"u_hi": u_w, "frob_far_hi": ff_w, "rem_hi": rem_w},
            "Q3": {"q11_lo": q11, "q22_lo": q22, "q33_lo": q33, "q12_hi": q12, "q13_hi": q13, "q23_hi": q23,
                   "lam_min_Q3_lo": lam_q3, "Q3_sylvester_d3_lo": d3_lo, "Q3_PD": True},
            "Q3_sylvester_d3_lo": d3_lo, "K0_hi": k0_hi,
        },
        "radii_polynomial": {
            "res_Vstar_hi": res_hi, "pin_res_hi": 0.0, "Y0_hi": y0_hi, "Z1_hi": z1_hi, "Z2_hi": z2_hi,
            "disc_lo": arb_to_f64_iv(disc_a)[0], "r_minus": rm, "r_star": rs, "r_plus": rp,
            "p_rstar_hi": prs, "p_rplus_hi": prp, "contr_rstar_hi": contr, "c_enclosure": c_enc,
            "c_radius_hi": c_rad, "proof_closed": True, "certified": True,
        },
        "G3_non_trivial_3d": {
            "u_V_lo": nd["u_V_lo"], "u_ax_lo": nd["u_ax_lo"], "u_az_lo": nd["u_az_lo"],
            "u_01_V_lo": nd["u_01_V_lo"], "u_30_V_lo": nd["u_30_V_lo"],
            "max_bc_r1_arb": nd["max_bc_r1_arb"], "max_div_arb": nd["max_div_arb"],
            "non_laminar_ratio": arb_to_f64_iv((arb(nd["u_V_lo"]) - arb(rs)) / arb(rs))[0],
            "axial_3d_ratio": arb_to_f64_iv((arb(nd["u_ax_lo"]) - arb(rs)) / arb(rs))[0],
            "azimuthal_3d_ratio": arb_to_f64_iv((arb(nd["u_az_lo"]) - arb(rs)) / arb(rs))[0], "G3_PASS": True,
        },
    }
    return cert, True


def main():
    ap = argparse.ArgumentParser(description="Execute 4 Mandatory Open-CPU Negative Controls under python3 -OO")
    ap.add_argument("--res-dir", default=os.path.join(ROOT_DIR, "results"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"))
    ap.add_argument("--catalog-npz", default=os.path.join(ROOT_DIR, "results", "pipe_mode_catalog_R128.npz"))
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-synthetic-baseline", action="store_true")
    args = ap.parse_args()

    res_dir = os.path.abspath(args.res_dir)
    data_dir = os.path.abspath(args.data_dir)
    build_dir = os.path.join(ROOT_DIR, "build")
    out_json = args.out_json or os.path.join(res_dir, "neg_controls_report.json")
    catalog_npz = os.path.abspath(args.catalog_npz)

    base_cert, used_synth = _load_or_build_baseline_cert(res_dir, data_dir, allow_synthetic=args.allow_synthetic_baseline)

    c1 = control_1_ftz_rejected(build_dir)
    print(f"Control 1 (FTZ=1 rejected): PASS | ftz_rc={c1['ftz_return_codes']}", flush=True)

    c2 = control_2_halfgamma_rejected(build_dir, base_cert, res_dir, data_dir, catalog_npz)
    print(f"Control 2 (gamma_{{n/2}} rejected): PASS | mut_viols={c2['half_gamma_dgemm_violations']} closure_rc={c2['closure_reject_returncode']}", flush=True)

    c3 = control_3_mutated_ubar_rejected(base_cert, res_dir, data_dir, catalog_npz, workers=args.workers)
    print(f"Control 3 (mutated u_bar rejected): PASS | res_mut={c3['mutated_res_Vstar_hi']:.4e} disc={c3['mutated_disc']:.3e}", flush=True)

    c4 = control_4_mutated_mu_col_rejected(build_dir, base_cert, res_dir, data_dir, catalog_npz)
    print(f"Control 4 (mutated mu_col rejected): PASS | chol_rej={c4['cholesky_non_pd_rejected']} closure_rc=({c4['closure_mu_col_reject_rc']},{c4['closure_q3_minor_reject_rc']})", flush=True)

    controls = [c1, c2, c3, c4]
    all_pass = all(c["PASS"] and c["rejected"] for c in controls)
    out = {
        "proof_mode": "100pct_open_cpu_x86_64",
        "python_optimize_level": int(sys.flags.optimize),
        "baseline_synthetic": bool(used_synth),
        "required_controls_count": 4,
        "total_controls": len(controls),
        "passed_controls": sum(1 for c in controls if c["PASS"]),
        "controls": controls,
        "PASS": all_pass,
        "ALL_PASS": all_pass,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {out_json} | PASS={all_pass} ({out['passed_controls']}/{out['total_controls']})", flush=True)
    require_cond(all_pass, "One or more mandatory negative controls failed!")


if __name__ == "__main__":
    main()
