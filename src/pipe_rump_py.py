#!/usr/bin/env python3
"""
Python ctypes + >=266-bit FLINT/Arb driver for libpipe_rump_core.so (MIT License).

Provides order-independent Jeannerod-Rump BLAS bounds, Rump-Cholesky SPD /
spectral norm / SVD split certification, directed-rounding matrix helpers, and
Pipe-3D Jacobian block assembly & cylindrical far-tail sector operators.

Zero `assert` statements (100% active under python3 -O / -OO).
"""
import ctypes
import hashlib
import math
import os
import platform
import re
import subprocess
import numpy as np

try:
    from flint import arb, arb_mat, ctx
    HAS_FLINT = True
except ImportError:
    arb = None
    arb_mat = None
    ctx = None
    HAS_FLINT = False

from pipe_poly_basis import arb_to_f64_iv, require_cond

if HAS_FLINT:
    ctx.dps = 80  # >= 266 bits

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)


def _as_f64_ptr(arr):
    if arr is None:
        return None
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]):
        raise TypeError("Expected C-contiguous float64 numpy array")
    return arr.ctypes.data_as(_C_DBL_P)


def _as_i32_ptr(arr):
    if arr is None:
        return None
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.int32 and arr.flags["C_CONTIGUOUS"]):
        raise TypeError("Expected C-contiguous int32 numpy array")
    return arr.ctypes.data_as(_C_I32_P)


def _as_u8_ptr(arr):
    if arr is None:
        return None
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint8 and arr.flags["C_CONTIGUOUS"]):
        raise TypeError("Expected C-contiguous uint8 numpy array")
    return arr.ctypes.data_as(_C_U8_P)


def iv_to_mr_arrays(lo, hi):
    """Convert FP64 interval arrays [lo, hi] to strict enclosing midpoint-radius (mid, rad)
    such that mid - rad <= lo <= hi <= mid + rad holds strictly in IEEE-754."""
    lo = np.ascontiguousarray(lo, dtype=np.float64)
    hi = np.ascontiguousarray(hi, dtype=np.float64)
    if lo.shape != hi.shape:
        raise ValueError(f"Shape mismatch in iv_to_mr_arrays: {lo.shape} vs {hi.shape}")
    if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("Invalid or non-finite interval array in iv_to_mr_arrays")
    mid = 0.5 * (lo + hi)
    d1 = np.nextafter(hi - mid, np.inf)
    d2 = np.nextafter(mid - lo, np.inf)
    rad = np.where(lo == hi, 0.0, np.maximum(d1, d2))
    for _ in range(3):
        ok = (mid - rad <= lo) & (mid + rad >= hi)
        if bool(np.all(ok)):
            break
        rad = np.where(ok, rad, np.nextafter(rad, np.inf))
    if not bool(np.all((mid - rad <= lo) & (mid + rad >= hi))):
        raise RuntimeError("iv_to_mr_arrays enclosure check failed")
    return np.ascontiguousarray(mid), np.ascontiguousarray(rad)


_TWIDDLE_CACHE = {}


def get_arb_fft_twiddles(N, sign=+1):
    """Return >=266-bit Arb certified midpoint-radius twiddles e^{sign * 2*pi*i*k/N} for k=0..N/2-1."""
    require_cond(HAS_FLINT, "python-flint (Arb) is required for get_arb_fft_twiddles")
    key = (int(N), int(sign))
    if key in _TWIDDLE_CACHE:
        return _TWIDDLE_CACHE[key]
    old_dps = ctx.dps
    ctx.dps = 80
    try:
        half = N // 2
        tw_rlo = np.empty(half, dtype=np.float64)
        tw_rhi = np.empty(half, dtype=np.float64)
        tw_ilo = np.empty(half, dtype=np.float64)
        tw_ihi = np.empty(half, dtype=np.float64)
        two_pi = arb(2) * arb.pi()
        sgn = arb(1 if sign > 0 else -1)
        for k in range(half):
            if k == 0:
                tw_rlo[k] = tw_rhi[k] = 1.0
                tw_ilo[k] = tw_ihi[k] = 0.0
            elif 4 * k == N:
                tw_rlo[k] = tw_rhi[k] = 0.0
                s_val = 1.0 if sign > 0 else -1.0
                tw_ilo[k] = tw_ihi[k] = s_val
            else:
                ang = sgn * two_pi * arb(k) / arb(N)
                tw_rlo[k], tw_rhi[k] = arb_to_f64_iv(ang.cos())
                tw_ilo[k], tw_ihi[k] = arb_to_f64_iv(ang.sin())
        rm, rr = iv_to_mr_arrays(tw_rlo, tw_rhi)
        im, ir = iv_to_mr_arrays(tw_ilo, tw_ihi)
        _TWIDDLE_CACHE[key] = (rm, rr, im, ir)
        return _TWIDDLE_CACHE[key]
    finally:
        ctx.dps = old_dps


def audit_objdump_zero_fma(so_path):
    """Inspect compiled shared library via objdump -d across both GNU Linux and Darwin LLVM formats.
    Returns (n_fma, hits_sample, decoded_insn_count). Raises RuntimeError if disassembly is empty."""
    out = subprocess.check_output(["objdump", "-d", so_path], text=True, stderr=subprocess.STDOUT)
    fma_mnemonics = (
        "fmadd", "fmsub", "fnmadd", "fnmsub", "fmla", "fmls",
        "vfmadd", "vfmsub", "vfnmadd", "vfnmsub",
    )
    hex_bytes_re = re.compile(r"^[0-9a-f]{2}(\s+[0-9a-f]{2})*$")
    addr_re = re.compile(r"^\s*[0-9a-f]+:")
    hits = []
    decoded = 0
    for line in out.splitlines():
        if not addr_re.match(line):
            continue
        low = line.lower()
        if "\t" not in low:
            continue
        parts = [p.strip() for p in low.split("\t") if p.strip()]
        if len(parts) < 2:
            continue
        if len(parts) >= 3 and hex_bytes_re.match(parts[1]):
            insn_field = parts[2]
        else:
            insn_field = parts[1]
        tokens = insn_field.split()
        if not tokens:
            continue
        mnem = tokens[0]
        if hex_bytes_re.match(mnem):
            continue
        decoded += 1
        if any(mnem.startswith(m) for m in fma_mnemonics):
            hits.append(line.strip())
    if decoded < 100:
        raise RuntimeError(
            f"objdump -d parser decoded only {decoded} instructions on {so_path}; refusing vacuous 0-FMA pass!"
        )
    return len(hits), hits[:10], decoded


class PipeFtzShim:
    """Test-only wrapper around libpipe_ftz_shim.so for FTZ/DAZ negative-control tests."""

    def __init__(self, so_path=None):
        if so_path is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            so_path = os.path.join(root, "build", "libpipe_ftz_shim.so")
        self.so_path = os.path.abspath(so_path)
        self.lib = ctypes.CDLL(self.so_path)
        self.lib.pipe_test_set_ftz_daz.argtypes = [ctypes.c_int]
        self.lib.pipe_test_set_ftz_daz.restype = ctypes.c_uint64
        self.lib.pipe_test_restore_fp_state.argtypes = [ctypes.c_uint64]
        self.lib.pipe_test_restore_fp_state.restype = None

    def set_ftz_daz(self, enable):
        return int(self.lib.pipe_test_set_ftz_daz(int(bool(enable))))

    def restore_fp_state(self, prev_state):
        self.lib.pipe_test_restore_fp_state(ctypes.c_uint64(int(prev_state)))


class PipeRumpLib:
    """Typed ctypes wrapper around libpipe_rump_core.so."""

    def __init__(self, so_path=None, verify_env=True):
        if so_path is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            so_path = os.path.join(root, "build", "libpipe_rump_core.so")
        self.so_path = os.path.abspath(so_path)
        self.lib = ctypes.CDLL(self.so_path)
        self._bind()
        if verify_env:
            rc = self.lib.pipe_rump_check_ieee754_env()
            if rc != 0:
                raise RuntimeError(f"IEEE-754 hardware environment check failed with rc={rc}!")

    def _bind(self):
        L = self.lib
        L.pipe_rump_is_mutant_build.argtypes = []
        L.pipe_rump_is_mutant_build.restype = ctypes.c_int

        L.pipe_rump_get_blas_provenance.argtypes = [
            ctypes.c_char_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.pipe_rump_get_blas_provenance.restype = ctypes.c_int

        L.pipe_rump_check_ieee754_env.argtypes = []
        L.pipe_rump_check_ieee754_env.restype = ctypes.c_int

        L.pipe_rump_set_threads.argtypes = [ctypes.c_int, ctypes.c_int]
        L.pipe_rump_set_threads.restype = None

        L.pipe_rump_frob_norm_ub.argtypes = [_C_DBL_P, ctypes.c_size_t]
        L.pipe_rump_frob_norm_ub.restype = ctypes.c_double

        L.pipe_rump_frob_norm_mr_ub.argtypes = [_C_DBL_P, _C_DBL_P, ctypes.c_size_t]
        L.pipe_rump_frob_norm_mr_ub.restype = ctypes.c_double

        L.pipe_rump_frob_norm_scrad_ub.argtypes = [
            _C_DBL_P, _C_DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        L.pipe_rump_frob_norm_scrad_ub.restype = ctypes.c_double

        L.pipe_rump_row_l1_ub.argtypes = [_C_DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.pipe_rump_row_l1_ub.restype = ctypes.c_double

        L.pipe_rump_sqrt_ub_array.argtypes = [ctypes.c_size_t, _C_DBL_P, _C_DBL_P]
        L.pipe_rump_sqrt_ub_array.restype = ctypes.c_int

        L.pipe_rump_mr_mat_add.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.pipe_rump_mr_mat_add.restype = ctypes.c_int

        L.pipe_rump_mr_mat_sub.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.pipe_rump_mr_mat_sub.restype = ctypes.c_int

        L.pipe_rump_mr_mat_scale_iv.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, ctypes.c_double, ctypes.c_double, _C_DBL_P, _C_DBL_P,
        ]
        L.pipe_rump_mr_mat_scale_iv.restype = ctypes.c_int

        L.pipe_rump_dgemm_mr.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
        ]
        L.pipe_rump_dgemm_mr.restype = ctypes.c_int

        L.pipe_rump_dgemm_exactA_scradB.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_double, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
        ]
        L.pipe_rump_dgemm_exactA_scradB.restype = ctypes.c_int

        L.pipe_rump_residual_frob_ub.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P,
        ]
        L.pipe_rump_residual_frob_ub.restype = ctypes.c_int

        L.pipe_rump_sym_gram_exact.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_int, _C_DBL_P, _C_DBL_P, ctypes.c_int,
        ]
        L.pipe_rump_sym_gram_exact.restype = ctypes.c_int

        L.pipe_rump_sym_gram_exact_frob.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_int, _C_DBL_P, ctypes.c_int, _C_DBL_P,
        ]
        L.pipe_rump_sym_gram_exact_frob.restype = ctypes.c_int

        L.pipe_rump_sym_gram_mr.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int, _C_DBL_P, _C_DBL_P, ctypes.c_int,
        ]
        L.pipe_rump_sym_gram_mr.restype = ctypes.c_int

        L.pipe_rump_verify_cholesky_residual.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_double, _C_DBL_P, _C_DBL_P,
        ]
        L.pipe_rump_verify_cholesky_residual.restype = ctypes.c_int

        L.pipe_rump_lapack_inv.argtypes = [ctypes.c_int, _C_DBL_P, _C_DBL_P]
        L.pipe_rump_lapack_inv.restype = ctypes.c_int

        L.pipe_rump_lapack_cholesky.argtypes = [ctypes.c_int, _C_DBL_P]
        L.pipe_rump_lapack_cholesky.restype = ctypes.c_int

        L.pipe_rump_lapack_eigh_sym.argtypes = [ctypes.c_int, _C_DBL_P, _C_DBL_P]
        L.pipe_rump_lapack_eigh_sym.restype = ctypes.c_int

        L.pipe_rump_add_diag_inplace_err.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_int, ctypes.c_double, _C_DBL_P,
        ]
        L.pipe_rump_add_diag_inplace_err.restype = ctypes.c_int

        L.pipe_rump_symmetrize_inplace_err.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_int, _C_DBL_P,
        ]
        L.pipe_rump_symmetrize_inplace_err.restype = ctypes.c_int

        L.pipe_rump_sub_scaled_add_diag_inplace_err.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_double, _C_DBL_P, ctypes.c_double, _C_DBL_P,
        ]
        L.pipe_rump_sub_scaled_add_diag_inplace_err.restype = ctypes.c_int

        L.pipe_rump_form_D_off_with_err.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.pipe_rump_form_D_off_with_err.restype = ctypes.c_int

        L.pipe_rump_cap_sq_accum_lo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int, _C_I32_P, ctypes.c_int, _C_DBL_P,
        ]
        L.pipe_rump_cap_sq_accum_lo.restype = ctypes.c_int

        L.pipe_rump_cap_rows_accum_lo.argtypes = [
            ctypes.c_int, ctypes.c_int, _C_DBL_P, _C_DBL_P, ctypes.c_int, _C_DBL_P,
        ]
        L.pipe_rump_cap_rows_accum_lo.restype = ctypes.c_int

        L.pipe_rump_assemble_jac_block.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _C_DBL_P, _C_DBL_P,
            ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P, ctypes.c_int,
            ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, _C_U8_P, _C_DBL_P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, _C_DBL_P, _C_DBL_P,
            ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
        ]
        L.pipe_rump_assemble_jac_block.restype = ctypes.c_int

        L.pipe_rump_fartail_eval_sector.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_double,
            ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P,
            ctypes.c_int, _C_I32_P, _C_I32_P, _C_DBL_P, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, _C_U8_P, _C_DBL_P,
            ctypes.c_int, _C_I32_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_int, _C_DBL_P, ctypes.c_int, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, ctypes.c_int, _C_DBL_P, _C_DBL_P,
        ]
        L.pipe_rump_fartail_eval_sector.restype = ctypes.c_int

    def is_mutant_build(self):
        return int(self.lib.pipe_rump_is_mutant_build())

    def get_blas_provenance(self):
        cfg = ctypes.create_string_buffer(256)
        core = ctypes.create_string_buffer(128)
        par = ctypes.c_int(-1)
        bt = ctypes.c_int(-1)
        omp_t = ctypes.c_int(-1)
        rc = int(self.lib.pipe_rump_get_blas_provenance(
            cfg, 256, core, 128,
            ctypes.byref(par), ctypes.byref(bt), ctypes.byref(omp_t),
        ))
        require_cond(rc == 0, f"pipe_rump_get_blas_provenance failed rc={rc}")
        return {
            "openblas_config": cfg.value.decode("utf-8", errors="replace").strip(),
            "openblas_corename": core.value.decode("utf-8", errors="replace").strip(),
            "openblas_parallel": int(par.value),
            "proof_blas_threads": int(bt.value),
            "omp_max_threads": int(omp_t.value),
            "blas_execution_model": "single_threaded_openblas_inside_checked_openmp_tiles",
        }

    def check_ieee754_env(self):
        return int(self.lib.pipe_rump_check_ieee754_env())

    def set_threads(self, omp_threads=0, blas_threads=0):
        self.lib.pipe_rump_set_threads(int(omp_threads), int(blas_threads))

    def frob_norm_ub(self, M):
        M = np.ascontiguousarray(M, dtype=np.float64)
        val = float(self.lib.pipe_rump_frob_norm_ub(_as_f64_ptr(M), M.size))
        if not math.isfinite(val):
            raise RuntimeError(f"pipe_rump_frob_norm_ub failed (val={val})")
        return val

    def frob_norm_mr_ub(self, M_mid, M_rad=None):
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        if M_rad is not None:
            M_rad = np.ascontiguousarray(M_rad, dtype=np.float64)
            if M_rad.shape != M_mid.shape:
                raise ValueError(f"Shape mismatch: {M_mid.shape} vs {M_rad.shape}")
        val = float(self.lib.pipe_rump_frob_norm_mr_ub(_as_f64_ptr(M_mid), _as_f64_ptr(M_rad), M_mid.size))
        if not math.isfinite(val):
            raise RuntimeError(f"pipe_rump_frob_norm_mr_ub failed (val={val})")
        return val

    def frob_norm_scrad_ub(self, M_mid, col_rad):
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        if M_mid.ndim != 2:
            raise ValueError(f"Expected 2-D matrix, got ndim={M_mid.ndim}")
        rows, cols = M_mid.shape
        if col_rad is not None:
            col_rad = np.ascontiguousarray(col_rad, dtype=np.float64)
            if col_rad.shape != (cols,):
                raise ValueError(f"col_rad shape {col_rad.shape} != ({cols},)")
        val = float(self.lib.pipe_rump_frob_norm_scrad_ub(_as_f64_ptr(M_mid), _as_f64_ptr(col_rad), rows, cols, cols))
        if not math.isfinite(val):
            raise RuntimeError(f"pipe_rump_frob_norm_scrad_ub failed (val={val})")
        return val

    def row_l1_ub(self, M):
        M = np.ascontiguousarray(M, dtype=np.float64)
        if M.ndim != 2:
            raise ValueError(f"Expected 2-D matrix, got ndim={M.ndim}")
        rows, cols = M.shape
        val = float(self.lib.pipe_rump_row_l1_ub(_as_f64_ptr(M), rows, cols, cols))
        if not math.isfinite(val):
            raise RuntimeError(f"pipe_rump_row_l1_ub failed (val={val})")
        return val

    def sqrt_ub_array(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        out = np.empty_like(X)
        rc = self.lib.pipe_rump_sqrt_ub_array(X.size, _as_f64_ptr(X), _as_f64_ptr(out))
        if rc != 0:
            raise RuntimeError(f"pipe_rump_sqrt_ub_array failed rc={rc}")
        return out

    def mr_mat_add_c(self, Am, Ar, Bm, Br):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64) if Ar is not None else None
        Bm = np.ascontiguousarray(Bm, dtype=np.float64)
        Br = np.ascontiguousarray(Br, dtype=np.float64) if Br is not None else None
        if Am.shape != Bm.shape or (Ar is not None and Ar.shape != Am.shape) or (Br is not None and Br.shape != Bm.shape):
            raise ValueError("Shape mismatch in mr_mat_add_c")
        Cm = np.empty_like(Am)
        Cr = np.empty_like(Am)
        rc = self.lib.pipe_rump_mr_mat_add(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            _as_f64_ptr(Bm), _as_f64_ptr(Br), _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_mr_mat_add failed rc={rc}")
        return Cm, Cr

    def mr_mat_sub_c(self, Am, Ar, Bm, Br):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64) if Ar is not None else None
        Bm = np.ascontiguousarray(Bm, dtype=np.float64)
        Br = np.ascontiguousarray(Br, dtype=np.float64) if Br is not None else None
        if Am.shape != Bm.shape or (Ar is not None and Ar.shape != Am.shape) or (Br is not None and Br.shape != Bm.shape):
            raise ValueError("Shape mismatch in mr_mat_sub_c")
        Cm = np.empty_like(Am)
        Cr = np.empty_like(Am)
        rc = self.lib.pipe_rump_mr_mat_sub(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            _as_f64_ptr(Bm), _as_f64_ptr(Br), _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_mr_mat_sub failed rc={rc}")
        return Cm, Cr

    def mr_mat_scale_iv_c(self, Am, Ar, s_lo, s_hi):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64) if Ar is not None else None
        if Ar is not None and Am.shape != Ar.shape:
            raise ValueError("Shape mismatch in mr_mat_scale_iv_c")
        if not (math.isfinite(s_lo) and math.isfinite(s_hi) and s_lo <= s_hi):
            raise ValueError(f"Invalid scale interval [{s_lo}, {s_hi}]")
        Cm = np.empty_like(Am)
        Cr = np.empty_like(Am)
        rc = self.lib.pipe_rump_mr_mat_scale_iv(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            float(s_lo), float(s_hi), _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_mr_mat_scale_iv failed rc={rc}")
        return Cm, Cr

    def dgemm_mr(self, A_mid, B_mid, A_rad=None, B_rad=None, transA=False, transB=False):
        A_mid = np.ascontiguousarray(A_mid, dtype=np.float64)
        B_mid = np.ascontiguousarray(B_mid, dtype=np.float64)
        if A_mid.ndim != 2 or B_mid.ndim != 2:
            raise ValueError("Expected 2-D matrices in dgemm_mr")
        if A_rad is not None:
            A_rad = np.ascontiguousarray(A_rad, dtype=np.float64)
            if A_rad.shape != A_mid.shape:
                raise ValueError("A_rad shape mismatch in dgemm_mr")
        if B_rad is not None:
            B_rad = np.ascontiguousarray(B_rad, dtype=np.float64)
            if B_rad.shape != B_mid.shape:
                raise ValueError("B_rad shape mismatch in dgemm_mr")
        m = A_mid.shape[1] if transA else A_mid.shape[0]
        k = A_mid.shape[0] if transA else A_mid.shape[1]
        k2 = B_mid.shape[1] if transB else B_mid.shape[0]
        n = B_mid.shape[0] if transB else B_mid.shape[1]
        if k != k2:
            raise ValueError(f"Inner dim mismatch: {k} != {k2}")
        C_mid = np.empty((m, n), dtype=np.float64)
        C_rad = np.empty((m, n), dtype=np.float64)
        rc = self.lib.pipe_rump_dgemm_mr(
            int(transA), int(transB), m, n, k,
            _as_f64_ptr(A_mid), _as_f64_ptr(A_rad), A_mid.shape[1],
            _as_f64_ptr(B_mid), _as_f64_ptr(B_rad), B_mid.shape[1],
            _as_f64_ptr(C_mid), _as_f64_ptr(C_rad), n,
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_dgemm_mr failed rc={rc}")
        return C_mid, C_rad

    def certify_dgemm_mr(self, A_mid, B_mid, A_rad=None, B_rad=None, transA=False, transB=False):
        return self.dgemm_mr(A_mid, B_mid, A_rad=A_rad, B_rad=B_rad, transA=transA, transB=transB)

    def dgemm_exactA_scradB(self, A_exact, B_mid, B_rad=None, scale_B_rad=0.0, transA=False, transB=False):
        A_exact = np.ascontiguousarray(A_exact, dtype=np.float64)
        B_mid = np.ascontiguousarray(B_mid, dtype=np.float64)
        if A_exact.ndim != 2 or B_mid.ndim != 2:
            raise ValueError("Expected 2-D matrices in dgemm_exactA_scradB")
        if B_rad is not None:
            B_rad = np.ascontiguousarray(B_rad, dtype=np.float64)
            if B_rad.shape != B_mid.shape:
                raise ValueError("B_rad shape mismatch in dgemm_exactA_scradB")
        m = A_exact.shape[1] if transA else A_exact.shape[0]
        k = A_exact.shape[0] if transA else A_exact.shape[1]
        k2 = B_mid.shape[1] if transB else B_mid.shape[0]
        n = B_mid.shape[0] if transB else B_mid.shape[1]
        if k != k2:
            raise ValueError(f"Inner dim mismatch: {k} != {k2}")
        C_mid = np.empty((m, n), dtype=np.float64)
        C_rad = np.empty((m, n), dtype=np.float64)
        rc = self.lib.pipe_rump_dgemm_exactA_scradB(
            int(transA), int(transB), m, n, k,
            _as_f64_ptr(A_exact), A_exact.shape[1],
            _as_f64_ptr(B_mid), _as_f64_ptr(B_rad), float(scale_B_rad), B_mid.shape[1],
            _as_f64_ptr(C_mid), _as_f64_ptr(C_rad), n,
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_dgemm_exactA_scradB failed rc={rc}")
        return C_mid, C_rad

    def residual_frob_ub(self, A_mid, B_mid, A_rad=None, B_rad=None,
                         C_mid=None, C_rad=None, have_I=False, scale_I=1.0):
        A_mid = np.ascontiguousarray(A_mid, dtype=np.float64)
        B_mid = np.ascontiguousarray(B_mid, dtype=np.float64)
        if A_mid.ndim != 2 or B_mid.ndim != 2:
            raise ValueError("Expected 2-D matrices in residual_frob_ub")
        m, k = A_mid.shape
        k2, n = B_mid.shape
        if k != k2:
            raise ValueError(f"Inner dim mismatch: {k} != {k2}")
        if A_rad is not None:
            A_rad = np.ascontiguousarray(A_rad, dtype=np.float64)
            if A_rad.shape != (m, k):
                raise ValueError("A_rad shape mismatch")
        if B_rad is not None:
            B_rad = np.ascontiguousarray(B_rad, dtype=np.float64)
            if B_rad.shape != (k, n):
                raise ValueError("B_rad shape mismatch")
        if C_mid is not None:
            C_mid = np.ascontiguousarray(C_mid, dtype=np.float64)
            if C_mid.shape != (m, n):
                raise ValueError("C_mid shape mismatch")
        if C_rad is not None:
            C_rad = np.ascontiguousarray(C_rad, dtype=np.float64)
            if C_rad.shape != (m, n):
                raise ValueError("C_rad shape mismatch")
        out_frob = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_residual_frob_ub(
            m, n, k, int(bool(have_I)), float(scale_I),
            _as_f64_ptr(A_mid), _as_f64_ptr(A_rad), k,
            _as_f64_ptr(B_mid), _as_f64_ptr(B_rad), n,
            _as_f64_ptr(C_mid), _as_f64_ptr(C_rad), n if C_mid is not None else 0,
            ctypes.byref(out_frob),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_residual_frob_ub failed rc={rc}")
        val = float(out_frob.value)
        if not math.isfinite(val):
            raise RuntimeError(f"pipe_rump_residual_frob_ub returned nonfinite value: {val}")
        return val

    def certify_residual_frob_ub(self, A_mid, B_mid, A_rad=None, B_rad=None,
                                 C_mid=None, C_rad=None, have_I=False, scale_I=1.0):
        return self.residual_frob_ub(
            A_mid, B_mid, A_rad=A_rad, B_rad=B_rad,
            C_mid=C_mid, C_rad=C_rad, have_I=have_I, scale_I=scale_I,
        )

    def sym_gram_exact(self, A, use_AtA=False):
        A = np.ascontiguousarray(A, dtype=np.float64)
        if A.ndim != 2:
            raise ValueError("Expected 2-D matrix in sym_gram_exact")
        m = A.shape[1] if use_AtA else A.shape[0]
        k = A.shape[0] if use_AtA else A.shape[1]
        G_mid = np.empty((m, m), dtype=np.float64)
        G_rad = np.empty((m, m), dtype=np.float64)
        rc = self.lib.pipe_rump_sym_gram_exact(
            m, k, int(bool(use_AtA)), _as_f64_ptr(A), A.shape[1],
            _as_f64_ptr(G_mid), _as_f64_ptr(G_rad), m,
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_sym_gram_exact failed rc={rc}")
        return G_mid, G_rad

    def sym_gram_exact_frob(self, A, use_AtA=False):
        A = np.ascontiguousarray(A, dtype=np.float64)
        if A.ndim != 2:
            raise ValueError("Expected 2-D matrix in sym_gram_exact_frob")
        m = A.shape[1] if use_AtA else A.shape[0]
        k = A.shape[0] if use_AtA else A.shape[1]
        G_mid = np.empty((m, m), dtype=np.float64)
        rad_frob = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_sym_gram_exact_frob(
            m, k, int(bool(use_AtA)), _as_f64_ptr(A), A.shape[1],
            _as_f64_ptr(G_mid), m, ctypes.byref(rad_frob),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_sym_gram_exact_frob failed rc={rc}")
        val = float(rad_frob.value)
        if not math.isfinite(val):
            raise RuntimeError(f"sym_gram_exact_frob returned nonfinite {val}")
        return G_mid, val

    def sym_gram_mr(self, A_mid, A_rad=None, use_AtA=False):
        A_mid = np.ascontiguousarray(A_mid, dtype=np.float64)
        if A_mid.ndim != 2:
            raise ValueError("Expected 2-D matrix in sym_gram_mr")
        if A_rad is not None:
            A_rad = np.ascontiguousarray(A_rad, dtype=np.float64)
            if A_rad.shape != A_mid.shape:
                raise ValueError("A_rad shape mismatch in sym_gram_mr")
        m = A_mid.shape[1] if use_AtA else A_mid.shape[0]
        k = A_mid.shape[0] if use_AtA else A_mid.shape[1]
        G_mid = np.empty((m, m), dtype=np.float64)
        G_rad = np.empty((m, m), dtype=np.float64)
        rc = self.lib.pipe_rump_sym_gram_mr(
            m, k, int(bool(use_AtA)), _as_f64_ptr(A_mid), _as_f64_ptr(A_rad), A_mid.shape[1],
            _as_f64_ptr(G_mid), _as_f64_ptr(G_rad), m,
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_sym_gram_mr failed rc={rc}")
        return G_mid, G_rad

    def verify_cholesky_residual(self, M_mid, shift, L_lower):
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        L_lower = np.ascontiguousarray(L_lower, dtype=np.float64)
        if M_mid.ndim != 2 or M_mid.shape[0] != M_mid.shape[1] or L_lower.shape != M_mid.shape:
            raise ValueError("Expected matching square 2-D arrays in verify_cholesky_residual")
        n = M_mid.shape[0]
        out = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_verify_cholesky_residual(
            n, _as_f64_ptr(M_mid), float(shift), _as_f64_ptr(L_lower), ctypes.byref(out),
        )
        return int(rc), float(out.value)

    def lapack_inv(self, A_in):
        A_in = np.ascontiguousarray(A_in, dtype=np.float64)
        if A_in.ndim != 2 or A_in.shape[0] != A_in.shape[1]:
            raise ValueError("Expected square 2-D array in lapack_inv")
        A_out = np.empty_like(A_in)
        rc = self.lib.pipe_rump_lapack_inv(A_in.shape[0], _as_f64_ptr(A_in), _as_f64_ptr(A_out))
        if rc != 0:
            raise RuntimeError(f"pipe_rump_lapack_inv failed rc={rc}")
        return A_out

    def lapack_cholesky(self, M_in, inplace=False):
        M = M_in if inplace else np.array(M_in, dtype=np.float64, order="C", copy=True)
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"] and M.ndim == 2 and M.shape[0] == M.shape[1]):
            raise ValueError("Expected square C-contiguous float64 array in lapack_cholesky")
        rc = self.lib.pipe_rump_lapack_cholesky(M.shape[0], _as_f64_ptr(M))
        if rc != 0:
            raise RuntimeError(f"pipe_rump_lapack_cholesky failed rc={rc}")
        return M

    def lapack_eigh_sym(self, M_in):
        M = np.array(M_in, dtype=np.float64, order="C", copy=True)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError("Expected square 2-D array in lapack_eigh_sym")
        evals = np.empty(M.shape[0], dtype=np.float64)
        rc = self.lib.pipe_rump_lapack_eigh_sym(M.shape[0], _as_f64_ptr(M), _as_f64_ptr(evals))
        if rc != 0:
            raise RuntimeError(f"pipe_rump_lapack_eigh_sym failed rc={rc}")
        return evals, M

    def add_diag_inplace_err(self, M, n, add_val):
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"]):
            raise TypeError("Expected C-contiguous float64 array")
        out_err = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_add_diag_inplace_err(
            int(n), _as_f64_ptr(M), int(M.shape[1]), float(add_val), ctypes.byref(out_err)
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_add_diag_inplace_err failed rc={rc}")
        return float(out_err.value)

    def symmetrize_inplace_err(self, M):
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"] and M.ndim == 2 and M.shape[0] == M.shape[1]):
            raise TypeError("Expected square C-contiguous float64 array")
        err = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_symmetrize_inplace_err(M.shape[0], _as_f64_ptr(M), M.shape[1], ctypes.byref(err))
        if rc != 0:
            raise RuntimeError(f"pipe_rump_symmetrize_inplace_err failed rc={rc}")
        return float(err.value)

    def sub_scaled_add_diag_inplace_err(self, M, tau, G, diag_add):
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"] and M.shape == G.shape and M.ndim == 2 and M.shape[0] == M.shape[1]):
            raise TypeError("Expected matching square C-contiguous float64 arrays")
        G = np.ascontiguousarray(G, dtype=np.float64)
        err = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_sub_scaled_add_diag_inplace_err(
            M.shape[0], _as_f64_ptr(M), float(tau), _as_f64_ptr(G), float(diag_add), ctypes.byref(err)
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_sub_scaled_add_diag_inplace_err failed rc={rc}")
        return float(err.value)

    def form_D_off_with_err(self, tau, L_col_c_mid, X_mid):
        L_col_c_mid = np.ascontiguousarray(L_col_c_mid, dtype=np.float64)
        X_mid = np.ascontiguousarray(X_mid, dtype=np.float64)
        n_col, nc_aug = L_col_c_mid.shape
        if X_mid.shape != (nc_aug, n_col):
            raise ValueError(f"X_mid shape {X_mid.shape} incompatible with L_col_c_mid {L_col_c_mid.shape}")
        D_off = np.empty((n_col, nc_aug), dtype=np.float64)
        err = ctypes.c_double(0.0)
        rc = self.lib.pipe_rump_form_D_off_with_err(
            n_col, nc_aug, float(tau),
            _as_f64_ptr(L_col_c_mid), _as_f64_ptr(X_mid),
            _as_f64_ptr(D_off), ctypes.byref(err),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_form_D_off_with_err failed rc={rc}")
        return D_off, float(err.value)

    def cap_sq_accum_lo(self, M_mid, M_rad, row_grp_id, n_grps, cap_sq_lo, trans=False):
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        M_rad = np.ascontiguousarray(M_rad, dtype=np.float64) if M_rad is not None else None
        row_grp_id = np.ascontiguousarray(row_grp_id, dtype=np.int32)
        if M_rad is not None and M_rad.shape != M_mid.shape:
            raise ValueError("M_rad shape mismatch in cap_sq_accum_lo")
        if not (cap_sq_lo.dtype == np.float64 and cap_sq_lo.flags["C_CONTIGUOUS"] and cap_sq_lo.ndim == 2):
            raise TypeError("cap_sq_lo must be 2-D C-contiguous float64")
        n_rows = M_mid.shape[1] if trans else M_mid.shape[0]
        n_cols = M_mid.shape[0] if trans else M_mid.shape[1]
        if len(row_grp_id) != n_rows or cap_sq_lo.shape != (int(n_grps), n_cols):
            raise ValueError("Dimension mismatch in cap_sq_accum_lo")
        rc = self.lib.pipe_rump_cap_sq_accum_lo(
            n_rows, n_cols, int(bool(trans)),
            _as_f64_ptr(M_mid), _as_f64_ptr(M_rad), M_mid.shape[1],
            _as_i32_ptr(row_grp_id), int(n_grps), _as_f64_ptr(cap_sq_lo),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_cap_sq_accum_lo failed rc={rc}")

    def cap_rows_accum_lo(self, Cm, Cr, cap_rows_lo):
        Cm = np.ascontiguousarray(Cm, dtype=np.float64)
        Cr = np.ascontiguousarray(Cr, dtype=np.float64) if Cr is not None else None
        if Cr is not None and Cm.shape != Cr.shape:
            raise ValueError("Cr shape mismatch in cap_rows_accum_lo")
        if not (cap_rows_lo.dtype == np.float64 and cap_rows_lo.flags["C_CONTIGUOUS"]) or len(cap_rows_lo) != Cm.shape[0]:
            raise ValueError("Dimension mismatch in cap_rows_accum_lo")
        rc = self.lib.pipe_rump_cap_rows_accum_lo(
            Cm.shape[0], Cm.shape[1], _as_f64_ptr(Cm), _as_f64_ptr(Cr), Cm.shape[1], _as_f64_ptr(cap_rows_lo)
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_cap_rows_accum_lo failed rc={rc}")

    def certify_sym_min_eig_lo(self, M_mid, err_M_frob=0.0, target_shift=None):
        require_cond(HAS_FLINT, "python-flint (Arb) is required for certify_sym_min_eig_lo")
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        if M_mid.ndim != 2 or M_mid.shape[0] != M_mid.shape[1] or M_mid.shape[0] == 0:
            raise ValueError("Expected non-empty square matrix in certify_sym_min_eig_lo")
        if not (math.isfinite(err_M_frob) and err_M_frob >= 0.0):
            raise ValueError(f"Invalid err_M_frob={err_M_frob}")
        n = M_mid.shape[0]
        if target_shift is None:
            if n <= 512:
                eigs, _ = self.lapack_eigh_sym(M_mid)
                lam_est = float(eigs[0])
            else:
                # Fast untrusted Lanczos estimate of lambda_min(M_mid) (0 extra n x n copies);
                # rigorous lower bound is certified below by Rump-Cholesky + verify_cholesky_residual.
                k_steps = min(40, n)
                rng = np.random.default_rng(20261217 + n)
                q = rng.standard_normal(n)
                q /= max(float(np.linalg.norm(q)), 1e-300)
                q_prev = np.zeros(n, dtype=np.float64)
                alphas = []
                betas = []
                beta = 0.0
                for _ in range(k_steps):
                    w = M_mid @ q
                    if beta > 0.0:
                        w = w - beta * q_prev
                    alpha = float(np.dot(q, w))
                    alphas.append(alpha)
                    w = w - alpha * q
                    beta_next = float(np.linalg.norm(w))
                    if not (math.isfinite(alpha) and math.isfinite(beta_next)) or beta_next < 1e-14:
                        break
                    betas.append(beta_next)
                    q_prev = q
                    q = w / beta_next
                    beta = beta_next
                m_t = len(alphas)
                T = np.diag(alphas)
                if m_t > 1:
                    b_arr = np.array(betas[: m_t - 1], dtype=np.float64)
                    T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
                lam_est = float(np.linalg.eigvalsh(T)[0])
            target_shift = lam_est - max(1e-7, 1e-4 * abs(lam_est))
        shift = float(target_shift)
        if not math.isfinite(shift):
            raise ValueError(f"Invalid target_shift={shift}")
        for attempt in range(8):
            H = M_mid.copy()
            H.flat[:: n + 1] -= shift
            try:
                L = self.lapack_cholesky(H, inplace=True)
            except RuntimeError:
                shift -= max(1e-5, 1e-3 * abs(shift) + 1e-5) * (2.0 ** attempt)
                continue
            rc, eps_chol = self.verify_cholesky_residual(M_mid, shift, L)
            if rc != 0 or not math.isfinite(eps_chol):
                shift -= max(1e-5, 1e-3 * abs(shift) + 1e-5) * (2.0 ** attempt)
                continue
            lam_lo_a = arb(shift) - arb(eps_chol) - arb(float(err_M_frob))
            lam_lo = arb_to_f64_iv(lam_lo_a)[0]
            if not (math.isfinite(lam_lo) and math.isfinite(eps_chol) and math.isfinite(shift)):
                raise RuntimeError("Nonfinite output in certify_sym_min_eig_lo")
            return lam_lo, eps_chol, shift
        raise RuntimeError("Rump-Cholesky failed to certify symmetric min eigenvalue!")

    def certify_spec_norm_ub(self, A_mid, err_A_frob=0.0, rel_pad=1e-4):
        require_cond(HAS_FLINT, "python-flint (Arb) is required for certify_spec_norm_ub")
        A_mid = np.ascontiguousarray(A_mid, dtype=np.float64)
        if A_mid.ndim != 2 or A_mid.shape[0] == 0 or A_mid.shape[1] == 0:
            raise ValueError("Expected non-empty 2-D matrix in certify_spec_norm_ub")
        if not (math.isfinite(err_A_frob) and err_A_frob >= 0.0 and math.isfinite(rel_pad) and rel_pad >= 0.0):
            raise ValueError(f"Invalid tolerances in certify_spec_norm_ub: err_A_frob={err_A_frob}, rel_pad={rel_pad}")
        m, n = A_mid.shape
        use_AtA = (m >= n)
        d = n if use_AtA else m
        G_mid, G_rad_frob = self.sym_gram_exact_frob(A_mid, use_AtA=use_AtA)

        rng = np.random.default_rng(20261217)
        v = rng.standard_normal(d)
        v /= max(float(np.linalg.norm(v)), 1e-300)
        lam_est = 0.0
        for _ in range(28):
            w = G_mid @ v
            nw = float(np.linalg.norm(w))
            if not math.isfinite(nw):
                raise RuntimeError("Nonfinite power iteration in certify_spec_norm_ub")
            if nw == 0.0:
                lam_est = 0.0
                break
            v = w / nw
            lam_est = nw

        neg_G = -G_mid
        del G_mid
        base_g2 = max(lam_est, 1e-30) * (1.0 + max(rel_pad, 1e-6)) + 16.0 * G_rad_frob
        g2 = base_g2
        for attempt in range(10):
            H = neg_G.copy()
            H.flat[:: d + 1] += g2
            try:
                L = self.lapack_cholesky(H, inplace=True)
            except RuntimeError:
                g2 = g2 * (1.0 + 0.005 * (2.0 ** attempt)) + 1e-12
                continue
            rc, eps_chol = self.verify_cholesky_residual(neg_G, -g2, L)
            del L
            if rc != 0 or not math.isfinite(eps_chol):
                g2 = g2 * (1.0 + 0.005 * (2.0 ** attempt)) + 1e-12
                continue
            tot_g2_a = arb(g2) + arb(eps_chol) + arb(G_rad_frob)
            norm_a = tot_g2_a.sqrt() + arb(float(err_A_frob))
            ub = arb_to_f64_iv(norm_a)[1]
            if not (math.isfinite(ub) and ub >= 0.0):
                raise RuntimeError(f"Nonfinite or negative spectral norm bound: {ub}")
            info = {
                "m": m,
                "n": n,
                "gram_dim": d,
                "use_AtA": bool(use_AtA),
                "g2": float(g2),
                "eps_chol": float(eps_chol),
                "gram_rad_frob": float(G_rad_frob),
                "err_A_frob": float(err_A_frob),
                "attempts": attempt + 1,
            }
            return ub, info
        raise RuntimeError("Rump-Cholesky failed to certify spectral norm!")

    def certify_svd_split(self, M, K_svd, n_oversamp=32, n_iter=3):
        require_cond(HAS_FLINT, "python-flint (Arb) is required for certify_svd_split")
        M = np.ascontiguousarray(M, dtype=np.float64)
        if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
            raise ValueError("Expected non-empty 2-D matrix in certify_svd_split")
        m, n = M.shape
        K_eff = min(int(K_svd), m, n)
        if K_eff <= 0:
            raise ValueError(f"K_svd must be >= 1, got {K_svd}")
        rng = np.random.default_rng(20261217 + K_eff)
        l = min(K_eff + n_oversamp, m, n)
        Omega = rng.standard_normal((n, l))
        Y = M @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(n_iter):
            Z = M.T @ Q
            Qz, _ = np.linalg.qr(Z, mode="reduced")
            Y = M @ Qz
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ M
        Ub, sb, Vt = np.linalg.svd(B, full_matrices=False)
        U_K = np.ascontiguousarray(Q @ Ub[:, :K_eff], dtype=np.float64)
        S_K = np.ascontiguousarray((sb[:K_eff, None]) * Vt[:K_eff, :], dtype=np.float64)
        R_K = np.ascontiguousarray(M - U_K @ S_K, dtype=np.float64)

        D_mid, D_rad = self.mr_mat_sub_c(M, None, R_K, None)
        delta_frob_hi = self.residual_frob_ub(U_K, S_K, C_mid=D_mid, C_rad=D_rad, have_I=False)
        del D_mid, D_rad

        u_hi, _ = self.certify_spec_norm_ub(U_K, err_A_frob=0.0, rel_pad=1e-4)
        rem_only_hi, _ = self.certify_spec_norm_ub(R_K, err_A_frob=0.0, rel_pad=1e-4)
        rem_hi = arb_to_f64_iv(arb(rem_only_hi) + arb(delta_frob_hi))[1]
        UtR_mid, UtR_rad = self.dgemm_exactA_scradB(U_K, R_K, B_rad=None, scale_B_rad=0.0, transA=True, transB=False)
        UtR_rad_frob = self.frob_norm_ub(UtR_rad)
        eps_orth, _ = self.certify_spec_norm_ub(UtR_mid, err_A_frob=UtR_rad_frob, rel_pad=1e-4)
        del R_K, UtR_mid, UtR_rad

        for nm, val in (
            ("u_hi", u_hi), ("rem_hi", rem_hi), ("rem_only_hi", rem_only_hi),
            ("eps_orth", eps_orth), ("delta_frob_hi", delta_frob_hi),
        ):
            if not (math.isfinite(val) and val >= 0.0):
                raise RuntimeError(f"Nonfinite or negative {nm}={val} in certify_svd_split")
        return {
            "U_K": U_K,
            "S_K": S_K,
            "u_hi": u_hi,
            "rem_hi": rem_hi,
            "rem_only_hi": rem_only_hi,
            "eps_orth": eps_orth,
            "delta_frob_hi": delta_frob_hi,
        }

    def assemble_jac_block(
        self,
        adj, N_q, alpha, Re_P, quad_err_entry_hi,
        wq_mid, wq_rad,
        can_m, can_k, can_morb, can_s_ref,
        row_p0_idx, row_ph, row_can_grid, row_stride_dbls,
        col_p0_idx, col_ph, col_can_grid, col_stride_dbls,
        M_bf, K_bf, bf_present, bf_grid,
        add_diag_flag=0, diag_col_offset=0,
        has_pin_row=0, pin_c_loc=-1,
        has_ws_col=0, ws_col_mid=None, ws_col_rad=None,
        row_start=0, row_end=None,
    ):
        wq_mid = np.ascontiguousarray(wq_mid, dtype=np.float64)
        wq_rad = np.ascontiguousarray(wq_rad, dtype=np.float64) if wq_rad is not None else None
        can_m = np.ascontiguousarray(can_m, dtype=np.int32)
        can_k = np.ascontiguousarray(can_k, dtype=np.int32)
        can_morb = np.ascontiguousarray(can_morb, dtype=np.float64)
        can_s_ref = np.ascontiguousarray(can_s_ref, dtype=np.float64)
        row_p0_idx = np.ascontiguousarray(row_p0_idx, dtype=np.int32)
        row_ph = np.ascontiguousarray(row_ph, dtype=np.int32)
        row_can_grid = np.ascontiguousarray(row_can_grid, dtype=np.float64)
        col_p0_idx = np.ascontiguousarray(col_p0_idx, dtype=np.int32)
        col_ph = np.ascontiguousarray(col_ph, dtype=np.int32)
        col_can_grid = np.ascontiguousarray(col_can_grid, dtype=np.float64)
        bf_present = np.ascontiguousarray(bf_present, dtype=np.uint8)
        bf_grid = np.ascontiguousarray(bf_grid, dtype=np.float64)
        ws_col_mid = np.ascontiguousarray(ws_col_mid, dtype=np.float64) if ws_col_mid is not None else None
        ws_col_rad = np.ascontiguousarray(ws_col_rad, dtype=np.float64) if ws_col_rad is not None else None

        n_can = len(can_m)
        n_vel_rows = len(row_p0_idx)
        n_vel_cols = len(col_p0_idx)
        total_rows = n_vel_rows + (1 if has_pin_row else 0)
        total_cols = n_vel_cols + (1 if has_ws_col else 0)
        if row_end is None:
            row_end = total_rows
        n_slice = int(row_end) - int(row_start)
        if n_slice <= 0:
            raise ValueError(f"Empty row slice [{row_start}, {row_end})")
        out_mid = np.empty((n_slice, total_cols), dtype=np.float64)
        out_rad = np.empty((n_slice, total_cols), dtype=np.float64)

        rc = self.lib.pipe_rump_assemble_jac_block(
            int(adj), int(N_q), float(alpha), float(Re_P), float(quad_err_entry_hi),
            _as_f64_ptr(wq_mid), _as_f64_ptr(wq_rad),
            n_can, _as_i32_ptr(can_m), _as_i32_ptr(can_k), _as_f64_ptr(can_morb), _as_f64_ptr(can_s_ref),
            n_vel_rows, _as_i32_ptr(row_p0_idx), _as_i32_ptr(row_ph), _as_f64_ptr(row_can_grid), int(row_stride_dbls),
            n_vel_cols, _as_i32_ptr(col_p0_idx), _as_i32_ptr(col_ph), _as_f64_ptr(col_can_grid), int(col_stride_dbls),
            int(M_bf), int(K_bf), _as_u8_ptr(bf_present), _as_f64_ptr(bf_grid),
            int(add_diag_flag), int(diag_col_offset), int(has_pin_row), int(pin_c_loc),
            int(has_ws_col), _as_f64_ptr(ws_col_mid), _as_f64_ptr(ws_col_rad),
            int(row_start), int(row_end),
            _as_f64_ptr(out_mid), _as_f64_ptr(out_rad), total_cols,
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_assemble_jac_block failed rc={rc}")
        return out_mid, out_rad

    def fartail_eval_sector(
        self,
        mr, kr, adj, N_cc, M_g, alpha, Re_P, delta_bess, is_region_B,
        T_pm_mid, T_pm_rad, T_z_mid, T_z_rad,
        Q_up_mid, Q_up_rad, G_pm_mid, G_pm_rad, G_z_mid, G_z_rad, inv_lam_lb_hi,
        can_m, can_k, can_s_ref,
        col_p0_idx, col_ph, col_can_grid, col_stride_dbls,
        M_bf, K_bf, bf_present, bf_grid,
        active_cols, cap_col_lo=None,
        return_E_poly=False,
        S_KA=None, cap_SA_lo=None, frob_SA_far_sq=None,
        S_KW=None, cap_SW_lo=None, frob_SW_far_sq=None,
    ):
        T_pm_mid = np.ascontiguousarray(T_pm_mid, dtype=np.float64)
        T_pm_rad = np.ascontiguousarray(T_pm_rad, dtype=np.float64) if T_pm_rad is not None else None
        T_z_mid = np.ascontiguousarray(T_z_mid, dtype=np.float64)
        T_z_rad = np.ascontiguousarray(T_z_rad, dtype=np.float64) if T_z_rad is not None else None
        Q_up_mid = np.ascontiguousarray(Q_up_mid, dtype=np.float64) if Q_up_mid is not None else None
        Q_up_rad = np.ascontiguousarray(Q_up_rad, dtype=np.float64) if Q_up_rad is not None else None
        G_pm_mid = np.ascontiguousarray(G_pm_mid, dtype=np.float64) if G_pm_mid is not None else None
        G_pm_rad = np.ascontiguousarray(G_pm_rad, dtype=np.float64) if G_pm_rad is not None else None
        G_z_mid = np.ascontiguousarray(G_z_mid, dtype=np.float64) if G_z_mid is not None else None
        G_z_rad = np.ascontiguousarray(G_z_rad, dtype=np.float64) if G_z_rad is not None else None
        can_m = np.ascontiguousarray(can_m, dtype=np.int32)
        can_k = np.ascontiguousarray(can_k, dtype=np.int32)
        can_s_ref = np.ascontiguousarray(can_s_ref, dtype=np.float64)
        col_p0_idx = np.ascontiguousarray(col_p0_idx, dtype=np.int32)
        col_ph = np.ascontiguousarray(col_ph, dtype=np.int32)
        col_can_grid = np.ascontiguousarray(col_can_grid, dtype=np.float64)
        bf_present = np.ascontiguousarray(bf_present, dtype=np.uint8)
        bf_grid = np.ascontiguousarray(bf_grid, dtype=np.float64)
        active_cols = np.ascontiguousarray(active_cols, dtype=np.int32)
        cap_col_lo = np.ascontiguousarray(cap_col_lo, dtype=np.float64) if cap_col_lo is not None else None

        n_vel_cols = len(col_p0_idx)
        out_M_far_col = np.zeros(n_vel_cols, dtype=np.float64)
        out_E_poly_hi = np.zeros(n_vel_cols, dtype=np.float64) if return_E_poly else None

        K_svd = 0
        ld_SKA = 0
        ld_SKW = 0
        if S_KA is not None:
            S_KA = np.ascontiguousarray(S_KA, dtype=np.float64)
            K_svd = S_KA.shape[0]
            ld_SKA = S_KA.shape[1]
            cap_SA_lo = np.ascontiguousarray(cap_SA_lo, dtype=np.float64) if cap_SA_lo is not None else None
            if frob_SA_far_sq is None or not (frob_SA_far_sq.dtype == np.float64 and frob_SA_far_sq.flags["C_CONTIGUOUS"]):
                raise ValueError("frob_SA_far_sq must be a preallocated C-contiguous float64 array")
        if S_KW is not None:
            S_KW = np.ascontiguousarray(S_KW, dtype=np.float64)
            if K_svd == 0:
                K_svd = S_KW.shape[0]
            elif S_KW.shape[0] != K_svd:
                raise ValueError(f"S_KW rows {S_KW.shape[0]} != S_KA rows {K_svd}")
            ld_SKW = S_KW.shape[1]
            cap_SW_lo = np.ascontiguousarray(cap_SW_lo, dtype=np.float64) if cap_SW_lo is not None else None
            if frob_SW_far_sq is None or not (frob_SW_far_sq.dtype == np.float64 and frob_SW_far_sq.flags["C_CONTIGUOUS"]):
                raise ValueError("frob_SW_far_sq must be a preallocated C-contiguous float64 array")

        rc = self.lib.pipe_rump_fartail_eval_sector(
            int(mr), int(kr), int(adj), int(N_cc), int(M_g),
            float(alpha), float(Re_P), float(delta_bess), int(bool(is_region_B)),
            _as_f64_ptr(T_pm_mid), _as_f64_ptr(T_pm_rad), _as_f64_ptr(T_z_mid), _as_f64_ptr(T_z_rad),
            _as_f64_ptr(Q_up_mid), _as_f64_ptr(Q_up_rad),
            _as_f64_ptr(G_pm_mid), _as_f64_ptr(G_pm_rad),
            _as_f64_ptr(G_z_mid), _as_f64_ptr(G_z_rad),
            float(inv_lam_lb_hi),
            len(can_m), _as_i32_ptr(can_m), _as_i32_ptr(can_k), _as_f64_ptr(can_s_ref),
            n_vel_cols, _as_i32_ptr(col_p0_idx), _as_i32_ptr(col_ph), _as_f64_ptr(col_can_grid), int(col_stride_dbls),
            int(M_bf), int(K_bf), _as_u8_ptr(bf_present), _as_f64_ptr(bf_grid),
            len(active_cols), _as_i32_ptr(active_cols), _as_f64_ptr(cap_col_lo),
            _as_f64_ptr(out_M_far_col), _as_f64_ptr(out_E_poly_hi),
            int(K_svd),
            _as_f64_ptr(S_KA), int(ld_SKA), _as_f64_ptr(cap_SA_lo), _as_f64_ptr(frob_SA_far_sq),
            _as_f64_ptr(S_KW), int(ld_SKW), _as_f64_ptr(cap_SW_lo), _as_f64_ptr(frob_SW_far_sq),
        )
        if rc != 0:
            raise RuntimeError(f"pipe_rump_fartail_eval_sector failed rc={rc}")
        if return_E_poly:
            return out_M_far_col, out_E_poly_hi
        return out_M_far_col


def is_valid_sha256_hex(val):
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val)
    )


def _sha256_file_safe(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_build_and_blas_provenance(lib_obj):
    """Collect concrete compiler, dynamic-library SHA-256, and OpenBLAS runtime
    provenance without leaking personal home directory paths. Fails closed if
    either core_so_sha256 or openblas_so_sha256 cannot be resolved to a valid
    64-character lowercase hexadecimal SHA-256 digest."""
    prov = dict(lib_obj.get_blas_provenance())
    so_path = getattr(lib_obj, "so_path", None)
    prov["core_so_name"] = os.path.basename(so_path) if so_path else "unknown"
    core_sha = _sha256_file_safe(so_path)
    if not is_valid_sha256_hex(core_sha):
        raise RuntimeError(f"Failed to compute valid 64-hex SHA-256 for core shared library: {so_path!r}")
    prov["core_so_sha256"] = core_sha

    # Query compiler version
    gcc_ver = "unknown"
    cc_cands = [os.environ.get("CC", "")]
    if platform.system() == "Darwin":
        cc_cands.extend(["/opt/homebrew/opt/gcc/bin/gcc-16", "gcc"])
    else:
        cc_cands.extend(["gcc", "cc"])
    for cc in cc_cands:
        if not cc:
            continue
        try:
            r = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                gcc_ver = r.stdout.strip().splitlines()[0]
                break
        except Exception:
            pass
    prov["compiler_version"] = gcc_ver

    # Query dynamic linkage to locate OpenBLAS shared library
    blas_so_name = "unknown"
    blas_so_sha = None
    if so_path and os.path.isfile(so_path):
        try:
            if platform.system() == "Darwin":
                r = subprocess.run(["otool", "-L", so_path], capture_output=True, text=True, timeout=5)
                for ln in r.stdout.splitlines():
                    tok = ln.strip().split(" ")[0]
                    if "openblas" in tok.lower() or "libblas" in tok.lower():
                        blas_so_name = os.path.basename(tok)
                        real_p = os.path.realpath(tok)
                        blas_so_sha = _sha256_file_safe(real_p)
                        break
            else:
                r = subprocess.run(["ldd", so_path], capture_output=True, text=True, timeout=5)
                for ln in r.stdout.splitlines():
                    if "openblas" in ln.lower() or "libblas" in ln.lower():
                        m = re.search(r"=>\s+(\S+)", ln)
                        if m:
                            real_p = os.path.realpath(m.group(1))
                            blas_so_name = os.path.basename(real_p)
                            blas_so_sha = _sha256_file_safe(real_p)
                            break
        except Exception:
            pass
    if not is_valid_sha256_hex(blas_so_sha):
        raise RuntimeError(
            f"Failed to discover valid 64-hex SHA-256 for linked OpenBLAS shared library of {so_path!r}"
        )
    if type(prov.get("proof_blas_threads")) is not int or prov["proof_blas_threads"] != 1:
        raise RuntimeError(
            f"Invalid proof_blas_threads in BLAS provenance: {prov.get('proof_blas_threads')!r}"
        )
    prov["openblas_so_name"] = blas_so_name
    prov["openblas_so_sha256"] = blas_so_sha
    return prov
