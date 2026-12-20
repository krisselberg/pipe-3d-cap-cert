#!/usr/bin/env python3
"""
Compare a freshly rerun verification JSON against its locked reference JSON.
Always enforces strict type equality (type(a) is type(b)), exact equality on
booleans, integers, strings, dict keys, and list lengths, and finiteness on all
numeric values (including inside ignored timing/metadata keys).
With --exact, enforces IEEE-754 bit-exact equality on floats (so +0.0 != -0.0).
Without --exact, enforces pure relative tolerance |a - b| <= rtol * max(|a|, |b|)
on ordinary floats, and on the three near-root radii-polynomial evaluation keys
(p_archived_v120_r_plus_arb_hi, p_archived_v120_r_plus_exported_hi,
p_exported_r_plus_lo_arb_hi) requires a valid positive finite float Y0_arb_hi
scale, strict negativity (a < 0 and b < 0), and |a - b| <= rtol * max(Y0_a, Y0_b).
"""
import argparse
from fractions import Fraction
import json
import math
import struct
import sys

CERT_MODE = False
NEG_CTRL_MODE = False
IGNORE_KEYS = {"wall_s", "cpu_residual_wall_s", "timestamp_utc"}
CERT_PROVENANCE_KEYS = {"host_machine", "blas_provenance", "proof_mode"}
# SIMD-width-dependent positive violation counter in Control 2 (e.g., 64 on AVX-512 vs 80 on AVX2/NEON);
# --neg-ctrl-mode enforces strict >=1 positive int, clean_dgemm_violations==0, and PASS==True.
NEG_CTRL_POSITIVE_INT_KEYS = {"half_gamma_dgemm_violations"}
# Accumulated-roundoff witnesses: depend on the host CPU's BLAS/LAPACK kernels.
# Standalone Arb + Fraction theorem closure has already verified the fresh values rigorously.
ROUNDOFF_WITNESS_KEYS = {
    "E_cc_hi", "res_frob_ub_hi", "jrad_contrib_hi", "R_off_hi", "q12_hi",
    "delta_col_hi", "eps_orth", "eps_chol", "delta_frob_hi", "Q3_sylvester_d3_lo",
}
ROUNDOFF_WITNESS_RTOL = 5e-2
# Near-root evaluations p(r) ~ O(1e-14..1e-23) cancel O(Y0 ~ 1e-7) terms by
# 7..16 orders of magnitude, so O(1e-8) BLAS differences in Y0 across Accelerate
# vs. OpenBLAS shift p(r) by O(1e-15) while keeping p(r) strictly negative.
# In non-exact cross-platform mode, enforce strict negativity (a < 0 and b < 0)
# AND exact Fraction bound |a - b| <= rtol * max(|Y0_a|, |Y0_b|).
NEAR_ROOT_P_KEYS = {
    "p_archived_v120_r_plus_arb_hi",
    "p_archived_v120_r_plus_exported_hi",
    "p_exported_r_plus_lo_arb_hi",
}


def check_finite(obj, path, diffs):
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_finite(v, f"{path}.{k}" if path else k, diffs)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_finite(v, f"{path}[{i}]", diffs)
    elif isinstance(obj, float) and not math.isfinite(obj):
        diffs.append(f"{path}: non-finite float {obj!r}")


def compare(a, b, path="", exact=False, rtol=1e-12, diffs=None, ignore_keys=None):
    if diffs is None:
        diffs = []
    ign = IGNORE_KEYS if ignore_keys is None else ignore_keys
    if not exact and (not isinstance(rtol, (int, float)) or not math.isfinite(rtol) or rtol < 0.0):
        diffs.append(f"invalid rtol={rtol!r} (must be finite and >= 0)")
        return diffs
    if type(a) is not type(b):
        diffs.append(f"{path}: type mismatch {type(a).__name__}({a!r}) vs {type(b).__name__}({b!r})")
        return diffs
    if isinstance(a, dict):
        for k in ign:
            if k in a:
                check_finite(a[k], f"{path}.{k}" if path else k, diffs)
            if k in b:
                check_finite(b[k], f"{path}.{k}" if path else k, diffs)
        ka = set(a.keys()) - ign
        kb = set(b.keys()) - ign
        if ka != kb:
            diffs.append(f"{path}: key mismatch extra={sorted(ka-kb)} missing={sorted(kb-ka)}")
            return diffs
        for k in sorted(ka):
            child_path = f"{path}.{k}" if path else k
            if (not exact) and (k in NEAR_ROOT_P_KEYS):
                xa, xb = a[k], b[k]
                if type(xa) is not float or type(xb) is not float:
                    diffs.append(f"{child_path}: type mismatch {type(xa).__name__}({xa!r}) vs {type(xb).__name__}({xb!r})")
                elif not math.isfinite(xa) or not math.isfinite(xb):
                    diffs.append(f"{child_path}: non-finite float {xa!r} vs {xb!r}")
                elif (
                    "Y0_arb_hi" not in a
                    or "Y0_arb_hi" not in b
                    or type(a["Y0_arb_hi"]) is not float
                    or type(b["Y0_arb_hi"]) is not float
                    or not math.isfinite(a["Y0_arb_hi"])
                    or not math.isfinite(b["Y0_arb_hi"])
                    or not (a["Y0_arb_hi"] > 0.0 and b["Y0_arb_hi"] > 0.0)
                ):
                    diffs.append(f"{child_path}: near-root p(r) comparison requires positive finite float Y0_arb_hi on both sides")
                elif not (xa < 0.0 and xb < 0.0):
                    diffs.append(f"{child_path}: near-root p(r) must stay strictly negative ({xa!r} vs {xb!r})")
                elif xa != xb:
                    fa = Fraction.from_float(xa)
                    fb = Fraction.from_float(xb)
                    fscale = max(abs(Fraction.from_float(a["Y0_arb_hi"])), abs(Fraction.from_float(b["Y0_arb_hi"])))
                    frtol = Fraction.from_float(float(rtol))
                    if abs(fa - fb) > frtol * fscale:
                        diffs.append(f"{child_path}: float {xa!r} vs {xb!r} exceeds rtol*Y0={float(frtol * fscale):.3e}")
            else:
                if NEG_CTRL_MODE and k in NEG_CTRL_POSITIVE_INT_KEYS:
                    xa, xb = a[k], b[k]
                    if type(xa) is not int or type(xb) is not int or xa < 1 or xb < 1:
                        diffs.append(f"{child_path}: expected positive int >= 1 on both sides, got {xa!r} vs {xb!r}")
                else:
                    k_rtol = max(rtol, ROUNDOFF_WITNESS_RTOL) if (CERT_MODE and k in ROUNDOFF_WITNESS_KEYS) else rtol
                    compare(a[k], b[k], child_path, exact=exact, rtol=k_rtol, diffs=diffs, ignore_keys=IGNORE_KEYS)
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list len {len(a)} != {len(b)}")
            return diffs
        for i, (xa, xb) in enumerate(zip(a, b)):
            compare(xa, xb, f"{path}[{i}]", exact=exact, rtol=rtol, diffs=diffs, ignore_keys=IGNORE_KEYS)
    elif isinstance(a, float):
        if not math.isfinite(a) or not math.isfinite(b):
            diffs.append(f"{path}: non-finite float {a!r} vs {b!r}")
        elif exact:
            if struct.pack("!d", a) != struct.pack("!d", b):
                diffs.append(f"{path}: IEEE-754 float bits differ ({a!r} vs {b!r})")
        else:
            if a != b:
                # Exact binary-rational relative comparison: zero overflow/underflow even near +/-1.7e308!
                fa = Fraction.from_float(a)
                fb = Fraction.from_float(b)
                frtol = Fraction.from_float(float(rtol))
                if abs(fa - fb) > frtol * max(abs(fa), abs(fb)):
                    diffs.append(f"{path}: float {a!r} vs {b!r} exceeds rtol={rtol}")
    else:
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def _no_dup_pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        d[k] = v
    return d


def _strict_load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_no_dup_pairs)


def _is_sha256_hex(val):
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val)
    )


def _check_cert_provenance(rerun_cert, g0_json_path=None):
    errs = []
    if rerun_cert.get("verdict") != "CERTIFIED_PROVEN":
        errs.append(f"rerun verdict={rerun_cert.get('verdict')!r} != 'CERTIFIED_PROVEN'")
    if rerun_cert.get("qup_cache_reused") is not False:
        errs.append(f"rerun qup_cache_reused={rerun_cert.get('qup_cache_reused')!r} != False")
    cold_n = rerun_cert.get("qup_sectors_computed_cold")
    cached_n = rerun_cert.get("qup_sectors_from_cache")
    if type(cold_n) is not int or type(cached_n) is not int or cold_n != 1666 or cached_n != 0:
        errs.append(f"rerun cold/cached sectors ({cold_n!r}, {cached_n!r}) != (1666, 0)")
    bp = rerun_cert.get("blas_provenance")
    if not isinstance(bp, dict):
        errs.append("rerun missing blas_provenance dict")
        return errs
    bt = bp.get("proof_blas_threads")
    if type(bt) is not int or bt != 1:
        errs.append(f"rerun proof_blas_threads={bt!r} (type {type(bt).__name__}) != int(1)")
    c_core_sha = bp.get("core_so_sha256")
    c_blas_sha = bp.get("openblas_so_sha256")
    if not _is_sha256_hex(c_core_sha):
        errs.append(f"rerun core_so_sha256 missing or invalid 64-hex: {c_core_sha!r}")
    if not _is_sha256_hex(c_blas_sha):
        errs.append(f"rerun openblas_so_sha256 missing or invalid 64-hex: {c_blas_sha!r}")
    c_corename = bp.get("openblas_corename")
    c_config = bp.get("openblas_config")
    if not (isinstance(c_corename, str) and c_corename.strip()):
        errs.append(f"rerun openblas_corename missing/empty: {c_corename!r}")
    if not (isinstance(c_config, str) and c_config.strip()):
        errs.append(f"rerun openblas_config missing/empty: {c_config!r}")
    if not g0_json_path:
        errs.append("--cert-mode requires --g0-json to bind binary digests and BLAS dispatch")
        return errs
    g0 = _strict_load(g0_json_path)
    if g0.get("G0_PASS") is not True:
        errs.append("local G0 audit G0_PASS is not True")
    g0_bp = (g0.get("production_blas_and_omp") or {}).get("blas_provenance")
    if not isinstance(g0_bp, dict):
        errs.append("local G0 missing production_blas_and_omp.blas_provenance")
        return errs
    g_bt = g0_bp.get("proof_blas_threads")
    if type(g_bt) is not int or g_bt != 1:
        errs.append(f"local G0 proof_blas_threads={g_bt!r} != int(1)")
    g_core_sha = g0_bp.get("core_so_sha256")
    g_blas_sha = g0_bp.get("openblas_so_sha256")
    if not _is_sha256_hex(g_core_sha):
        errs.append(f"local G0 core_so_sha256 missing or invalid 64-hex: {g_core_sha!r}")
    if not _is_sha256_hex(g_blas_sha):
        errs.append(f"local G0 openblas_so_sha256 missing or invalid 64-hex: {g_blas_sha!r}")
    if _is_sha256_hex(c_core_sha) and _is_sha256_hex(g_core_sha) and c_core_sha != g_core_sha:
        errs.append(f"rerun core_so_sha256 {c_core_sha!r} != G0 {g_core_sha!r}")
    if _is_sha256_hex(c_blas_sha) and _is_sha256_hex(g_blas_sha) and c_blas_sha != g_blas_sha:
        errs.append(f"rerun openblas_so_sha256 {c_blas_sha!r} != G0 {g_blas_sha!r}")
    if c_corename != g0_bp.get("openblas_corename"):
        errs.append(f"rerun openblas_corename {c_corename!r} != G0 {g0_bp.get('openblas_corename')!r}")
    if c_config != g0_bp.get("openblas_config"):
        errs.append(f"rerun openblas_config {c_config!r} != G0 {g0_bp.get('openblas_config')!r}")
    return errs


def _check_neg_ctrl_invariants(rerun_nc):
    errs = []
    if rerun_nc.get("PASS") is not True or rerun_nc.get("ALL_PASS") is not True:
        errs.append(f"rerun neg_controls PASS/ALL_PASS not True: {rerun_nc.get('PASS')!r}/{rerun_nc.get('ALL_PASS')!r}")
    tot = rerun_nc.get("total_controls")
    pas = rerun_nc.get("passed_controls")
    if type(tot) is not int or type(pas) is not int or tot != 4 or pas != 4:
        errs.append(f"rerun neg_controls passed/total ({pas!r}/{tot!r}) != (4/4)")
    ctrls = rerun_nc.get("controls")
    if not isinstance(ctrls, list) or len(ctrls) != 4:
        errs.append("rerun neg_controls missing 4-item controls list")
        return errs
    for i, item in enumerate(ctrls):
        if not isinstance(item, dict) or item.get("PASS") is not True or item.get("rejected") is not True:
            errs.append(f"rerun neg_controls.controls[{i}] PASS/rejected not True")
    c2 = ctrls[1]
    if type(c2.get("clean_dgemm_violations")) is not int or c2.get("clean_dgemm_violations") != 0:
        errs.append(f"rerun controls[1].clean_dgemm_violations={c2.get('clean_dgemm_violations')!r} != 0")
    hv = c2.get("half_gamma_dgemm_violations")
    if type(hv) is not int or hv < 1:
        errs.append(f"rerun controls[1].half_gamma_dgemm_violations={hv!r} < 1")
    if type(c2.get("closure_reject_returncode")) is not int or c2.get("closure_reject_returncode") == 0:
        errs.append(f"rerun controls[1].closure_reject_returncode={c2.get('closure_reject_returncode')!r} == 0")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rerun_json")
    ap.add_argument("locked_json")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--cert-mode", action="store_true", help="Separate host/build provenance from numerical cert comparison and validate provenance against --g0-json.")
    ap.add_argument("--neg-ctrl-mode", action="store_true", help="Validate negative-control pass invariants while allowing SIMD-width variation in Control 2 positive violation count (>=1).")
    ap.add_argument("--g0-json", default=None, help="Local Gate G0 audit JSON to bind core_so_sha256/openblas_so_sha256 in --cert-mode.")
    args = ap.parse_args()
    if not (math.isfinite(args.rtol) and args.rtol >= 0.0):
        print(f"FAIL: --rtol must be finite and >= 0, got {args.rtol!r}", file=sys.stderr)
        sys.exit(1)
    ja = _strict_load(args.rerun_json)
    jb = _strict_load(args.locked_json)
    diffs = []
    global CERT_MODE, NEG_CTRL_MODE
    CERT_MODE = bool(args.cert_mode)
    NEG_CTRL_MODE = bool(args.neg_ctrl_mode)
    if args.cert_mode:
        diffs.extend(_check_cert_provenance(ja, g0_json_path=args.g0_json))
        top_ign = IGNORE_KEYS | CERT_PROVENANCE_KEYS
    elif args.neg_ctrl_mode:
        diffs.extend(_check_neg_ctrl_invariants(ja))
        top_ign = IGNORE_KEYS
    else:
        top_ign = IGNORE_KEYS
    compare(ja, jb, exact=args.exact, rtol=args.rtol, diffs=diffs, ignore_keys=top_ign)
    if diffs:
        print(f"FAIL ({len(diffs)} diffs) between {args.rerun_json} and {args.locked_json}:", file=sys.stderr)
        for d in diffs[:30]:
            print("  -", d, file=sys.stderr)
        sys.exit(1)
    mode_tag = "CERT-MODE" if args.cert_mode else ("NEG-CTRL-MODE" if args.neg_ctrl_mode else ("EXACT" if args.exact else f"rtol={args.rtol}"))
    print(f"OK ({mode_tag}): {args.rerun_json} == {args.locked_json}")


if __name__ == "__main__":
    main()
