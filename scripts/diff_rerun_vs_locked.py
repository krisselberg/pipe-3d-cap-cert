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

IGNORE_KEYS = {"wall_s", "cpu_residual_wall_s", "timestamp_utc"}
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


def compare(a, b, path="", exact=False, rtol=1e-12, diffs=None):
    if diffs is None:
        diffs = []
    if not exact and (not isinstance(rtol, (int, float)) or not math.isfinite(rtol) or rtol < 0.0):
        diffs.append(f"invalid rtol={rtol!r} (must be finite and >= 0)")
        return diffs
    if type(a) is not type(b):
        diffs.append(f"{path}: type mismatch {type(a).__name__}({a!r}) vs {type(b).__name__}({b!r})")
        return diffs
    if isinstance(a, dict):
        for k in IGNORE_KEYS:
            if k in a:
                check_finite(a[k], f"{path}.{k}" if path else k, diffs)
            if k in b:
                check_finite(b[k], f"{path}.{k}" if path else k, diffs)
        ka = set(a.keys()) - IGNORE_KEYS
        kb = set(b.keys()) - IGNORE_KEYS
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
                compare(a[k], b[k], child_path, exact=exact, rtol=rtol, diffs=diffs)
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list len {len(a)} != {len(b)}")
            return diffs
        for i, (xa, xb) in enumerate(zip(a, b)):
            compare(xa, xb, f"{path}[{i}]", exact=exact, rtol=rtol, diffs=diffs)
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


def main():
    if (not __debug__) or (sys.flags.optimize != 0):
        raise RuntimeError("Refusing to run verifier under Python -O/-OO optimization.")
    ap = argparse.ArgumentParser()
    ap.add_argument("rerun_json")
    ap.add_argument("locked_json")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--rtol", type=float, default=1e-12)
    args = ap.parse_args()
    if not (math.isfinite(args.rtol) and args.rtol >= 0.0):
        print(f"FAIL: --rtol must be finite and >= 0, got {args.rtol!r}", file=sys.stderr)
        sys.exit(1)
    with open(args.rerun_json) as f:
        ja = json.load(f)
    with open(args.locked_json) as f:
        jb = json.load(f)
    diffs = compare(ja, jb, exact=args.exact, rtol=args.rtol)
    if diffs:
        print(f"FAIL ({len(diffs)} diffs) between {args.rerun_json} and {args.locked_json}:", file=sys.stderr)
        for d in diffs[:30]:
            print("  -", d, file=sys.stderr)
        sys.exit(1)
    print(f"OK ({'EXACT' if args.exact else f'rtol={args.rtol}'}): {args.rerun_json} == {args.locked_json}")


if __name__ == "__main__":
    main()
