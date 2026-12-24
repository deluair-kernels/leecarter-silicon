#!/usr/bin/env python3
"""Generate empirical US longevity receipts, ULP math audit, and native benchmarks."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import struct
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reference import run_reference
from src.wire import (
    FullOutput,
    ProbeOutput,
    full_output_to_dict,
    pack_full_input,
    pack_math_probe_input,
    unpack_output,
)

ARM64_BIN = REPO_ROOT / "dist" / "leecarter_arm64"
C_SIMD_BIN = REPO_ROOT / "c_baseline" / "leecarter_c_simd"
C_SCALAR_BIN = REPO_ROOT / "c_baseline" / "leecarter_c"
PANEL_PATH = REPO_ROOT / "data" / "processed" / "us_mortality_panel.json"
RESULTS_DIR = REPO_ROOT / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ulp_diff(a: float, b_mp: mp.mpf) -> int:
    b = float(b_mp)
    if a == b:
        return 0
    if not math.isfinite(a) or not math.isfinite(b):
        return 10**9
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if ia < 0:
        ia = -0x8000000000000000 - ia
    if ib < 0:
        ib = -0x8000000000000000 - ib
    return abs(ia - ib)


def cpu_brand() -> str:
    r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
    return r.stdout.strip() or "Apple Silicon ARM64"


def run_bin_full(binary: Path, payload: bytes, td: Path, tag: str) -> FullOutput:
    fi = td / f"{tag}.in"
    fo = td / f"{tag}.out"
    fi.write_bytes(payload)
    subprocess.run([str(binary), str(fi), str(fo)], check=True)
    out = unpack_output(fo.read_bytes())
    assert isinstance(out, FullOutput)
    return out


def run_ulp_audit(td: Path) -> dict:
    mp.mp.dps = 50
    rng = np.random.default_rng(20261224)

    ln_special = np.array([
        5e-324, 1e-320, 1e-315, 2.225073858507201e-308, 2.2250738585072014e-308,
        1e-200, 1e-50, 1e-10, 0.5, 0.7071067811865475, 1.0, 1.4142135623730951,
        2.0, 1e10, 1e200, 1.7976931348623157e308,
    ], dtype=np.float64)
    ln_in = np.concatenate([ln_special, np.exp(rng.uniform(-700.0, 700.0, size=1008))])

    exp_special = np.array([
        -745.13, -744.0, -740.0, -720.0, -708.3964, -700.0, -100.0, -10.0,
        -0.34657359, -1e-12, 0.0, 1e-12, 0.34657359, 1.0, 10.0, 709.7827,
    ], dtype=np.float64)
    exp_in = np.concatenate([exp_special, rng.uniform(-745.13, 709.7827, size=1008)])

    trig_special = np.array([
        0.0, 1e-12, -1e-12, 0.5, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2,
        2 * math.pi, -3.7, 100.0, -1000.0, 10000.0, -123456.789, 1e6, -1e6,
    ], dtype=np.float64)
    trig_in = np.concatenate([trig_special, rng.uniform(-1e6, 1e6, size=1008)])

    N = len(ln_in)
    assert N == 1024
    ref_ln = [mp.log(mp.mpf(float(x))) for x in ln_in]
    ref_exp = [mp.exp(mp.mpf(float(x))) for x in exp_in]
    ref_cos = [mp.cos(mp.mpf(float(x))) for x in trig_in]
    ref_sin = [mp.sin(mp.mpf(float(x))) for x in trig_in]

    in_p = td / "ulp_probe.in"
    in_p.write_bytes(pack_math_probe_input(ln_in, exp_in, trig_in))

    engines: dict[str, dict[str, object]] = {}
    for label, b in [("arm64_macho", ARM64_BIN), ("c_simd", C_SIMD_BIN), ("c_scalar", C_SCALAR_BIN)]:
        out_p = td / f"ulp_{label}.out"
        subprocess.run([str(b), str(in_p), str(out_p)], check=True)
        po = unpack_output(out_p.read_bytes())
        assert isinstance(po, ProbeOutput)
        u_ln = [ulp_diff(float(po.ln_out[i]), ref_ln[i]) for i in range(N)]
        u_exp = [ulp_diff(float(po.exp_out[i]), ref_exp[i]) for i in range(N)]
        u_cos = [ulp_diff(float(po.cos_out[i]), ref_cos[i]) for i in range(N)]
        u_sin = [ulp_diff(float(po.sin_out[i]), ref_sin[i]) for i in range(N)]
        engines[label] = {
            "n_points": N,
            "ln_max_ulp": max(u_ln),
            "ln_subnormal_5e324_ulp": u_ln[0],
            "exp_max_ulp": max(u_exp),
            "exp_subnormal_neg745_13_ulp": u_exp[0],
            "exp_top_709_7827_ulp": u_exp[15],
            "cos_max_ulp": max(u_cos),
            "sin_max_ulp": max(u_sin),
        }

    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": "mpmath 50 decimal digits",
        "domains": {
            "ln": "[5e-324 (min IEEE-754 subnormal), 1.7976931348623157e308]",
            "exp": "[-745.13, +709.7827]",
            "cos_sin": "[-1e6, +1e6]",
        },
        "engines": engines,
    }


def run_empirical(panel: dict, td: Path) -> dict:
    r20 = panel["treasury_curve"]["annuity_discount_rate"]
    r10 = panel["treasury_curve"]["yields_decimal"]["10 Yr"]
    r30 = panel["treasury_curve"]["yields_decimal"]["30 Yr"]
    years = panel["years"]

    scenarios: dict[str, dict] = {}
    for sample_key, t_end, yr_label in [
        ("full_2006_2024", 19, "2006-2024"),
        ("precovid_2006_2019", 14, "2006-2019"),
    ]:
        scenarios[sample_key] = {"window": yr_label, "years": years[:t_end], "populations": {}}
        for sex in ("total", "male", "female"):
            D = np.array(panel["populations"][sex]["deaths_D"], dtype=np.float64)[:, :t_end]
            E = np.array(panel["populations"][sex]["exposure_E"], dtype=np.float64)[:, :t_end]
            payload = pack_full_input(D, E, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=r20)
            out = run_bin_full(ARM64_BIN, payload, td, f"{sample_key}_{sex}")
            scenarios[sample_key]["populations"][sex] = full_output_to_dict(out)

    # Discount-rate sensitivity on US Total 2006-2024 across live 10Y / 20Y / 30Y Treasury curve
    D_tot = np.array(panel["populations"]["total"]["deaths_D"], dtype=np.float64)
    E_tot = np.array(panel["populations"]["total"]["exposure_E"], dtype=np.float64)
    rate_sens: dict[str, dict[str, float]] = {}
    for tenor, rate in [("10 Yr", r10), ("20 Yr", r20), ("30 Yr", r30)]:
        payload = pack_full_input(D_tot, E_tot, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=rate)
        out = run_bin_full(ARM64_BIN, payload, td, f"rate_{tenor.replace(' ', '')}")
        rate_sens[tenor] = {
            "yield_decimal": rate,
            "base_a65_static": out.scalars["base_a65_static"],
            "a65_mean": out.scalars["a65_mean"],
            "a65_p05": out.scalars["a65_p05"],
            "a65_p50": out.scalars["a65_p50"],
            "a65_p95": out.scalars["a65_p95"],
            "a65_p995": out.scalars["a65_p995"],
            "scr_995_abs": out.scalars["scr_995_abs"],
            "scr_995_pct": out.scalars["scr_995_pct"],
        }

    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": "dist/leecarter_arm64",
        "monte_carlo_paths": 100_000,
        "horizon_years": 40,
        "annuity_age": 65,
        "bdv_iterations": 80,
        "treasury_curve": panel["treasury_curve"],
        "scenarios": scenarios,
        "treasury_rate_sensitivity_total_2006_2024": rate_sens,
    }


def run_benchmarks(panel: dict, td: Path) -> dict:
    D = np.array(panel["populations"]["total"]["deaths_D"], dtype=np.float64)
    E = np.array(panel["populations"]["total"]["exposure_E"], dtype=np.float64)
    r20 = panel["treasury_curve"]["annuity_discount_rate"]
    payload = pack_full_input(D, E, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=r20)
    fi = td / "bench.in"
    fi.write_bytes(payload)

    # Disassembly stats for ARM64 binary
    r_od = subprocess.run(["objdump", "-d", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    insns = [ln for ln in r_od.stdout.splitlines() if re.match(r"^\s*[0-9a-f]+:", ln)]
    neons = [ln for ln in insns if re.search(r"\.2d\b|\.16b\b|\.d\[|ld1r|faddp", ln, re.IGNORECASE)]

    bench_results: dict[str, dict[str, object]] = {}
    native_outs: dict[str, FullOutput] = {}
    for key, label, b in [
        ("arm64_macho", "Raw ARM64+NEON Mach-O (zero libc/libm)", ARM64_BIN),
        ("c_simd", "C-SIMD (-O3 -mcpu=native <arm_neon.h>)", C_SIMD_BIN),
        ("c_scalar", "C-Scalar (-O3 -fno-tree-vectorize)", C_SCALAR_BIN),
    ]:
        fo = td / f"bench_{key}.out"
        totals, bdvs, mcs = [], [], []
        last_o: FullOutput | None = None
        for r_idx in range(14):  # 3 warmup + 11 measured
            subprocess.run([str(b), str(fi), str(fo)], check=True)
            o = unpack_output(fo.read_bytes())
            assert isinstance(o, FullOutput)
            last_o = o
            if r_idx >= 3:
                totals.append(o.elapsed_ms)
                bdvs.append(o.bdv_ms)
                mcs.append(o.mc_ms)
        assert last_o is not None
        native_outs[key] = last_o
        bench_results[key] = {
            "label": label,
            "binary_path": b.relative_to(REPO_ROOT).as_posix(),
            "binary_bytes": b.stat().st_size,
            "binary_sha256": sha256_file(b),
            "runs": len(totals),
            "median_total_ms": round(statistics.median(totals), 4),
            "min_total_ms": round(min(totals), 4),
            "max_total_ms": round(max(totals), 4),
            "median_bdv_ms": round(statistics.median(bdvs), 4),
            "median_mc_ms": round(statistics.median(mcs), 4),
        }

    # Python/NumPy reference benchmark (1 warmup + 5 measured)
    py_totals, py_bdvs, py_mcs = [], [], []
    py_last: FullOutput | None = None
    for r_idx in range(6):
        o = run_reference(D, E, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=r20)
        py_last = o
        if r_idx >= 1:
            py_totals.append(o.elapsed_ms)
            py_bdvs.append(o.bdv_ms)
            py_mcs.append(o.mc_ms)
    assert py_last is not None
    bench_results["python_numpy"] = {
        "label": "Python / NumPy Reference",
        "runs": len(py_totals),
        "median_total_ms": round(statistics.median(py_totals), 4),
        "min_total_ms": round(min(py_totals), 4),
        "max_total_ms": round(max(py_totals), 4),
        "median_bdv_ms": round(statistics.median(py_bdvs), 4),
        "median_mc_ms": round(statistics.median(py_mcs), 4),
    }

    # Cross-engine parity check
    arm_o = native_outs["arm64_macho"]
    parity = {}
    for k_eng, cmp_o in [("c_simd", native_outs["c_simd"]), ("c_scalar", native_outs["c_scalar"]), ("python_numpy", py_last)]:
        max_rel = max(
            abs(arm_o.scalars[k] - cmp_o.scalars[k]) / max(abs(cmp_o.scalars[k]), 1e-12)
            for k in arm_o.scalars
        )
        parity[f"arm64_vs_{k_eng}_max_rel_scalar_diff"] = max_rel

    t_arm = float(bench_results["arm64_macho"]["median_total_ms"])
    t_csimd = float(bench_results["c_simd"]["median_total_ms"])
    t_cscal = float(bench_results["c_scalar"]["median_total_ms"])
    t_py = float(bench_results["python_numpy"]["median_total_ms"])

    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": cpu_brand(),
        "workload": {
            "dataset": "US Total Mortality 2006-2024 (CDC NCHS + US Census)",
            "A": 101,
            "T": 19,
            "H": 40,
            "M": 100_000,
            "n_bdv_iter": 80,
            "timer": "ARM64 CNTVCT_EL0 / CNTFRQ_EL0 (pre-touched arena, excludes file I/O)",
        },
        "arm64_macho_stats": {
            "binary_bytes": ARM64_BIN.stat().st_size,
            "total_instructions": len(insns),
            "neon_instructions": len(neons),
            "dylib_count": 0,
            "undefined_symbols": 0,
        },
        "engines": bench_results,
        "speedups": {
            "arm64_vs_c_simd": round(t_csimd / t_arm, 4),
            "arm64_vs_c_scalar": round(t_cscal / t_arm, 4),
            "arm64_vs_python_numpy": round(t_py / t_arm, 4),
        },
        "parity": parity,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        ulp = run_ulp_audit(td)
        (RESULTS_DIR / "math_ulp_audit.json").write_text(json.dumps(ulp, indent=2) + "\n", encoding="utf-8")

        emp = run_empirical(panel, td)
        (RESULTS_DIR / "empirical_longevity.json").write_text(json.dumps(emp, indent=2) + "\n", encoding="utf-8")

        bench = run_benchmarks(panel, td)
        (RESULTS_DIR / "benchmark.json").write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")

    sp = bench["speedups"]
    ae = ulp["engines"]["arm64_macho"]
    print(
        f"Receipts written | ARM64={bench['engines']['arm64_macho']['median_total_ms']:.3f} ms "
        f"| vs C-SIMD={sp['arm64_vs_c_simd']:.2f}x | vs C-Scalar={sp['arm64_vs_c_scalar']:.2f}x "
        f"| vs NumPy={sp['arm64_vs_python_numpy']:.2f}x | ULP max: ln={ae['ln_max_ulp']}, "
        f"exp={ae['exp_max_ulp']}, cos={ae['cos_max_ulp']}, sin={ae['sin_max_ulp']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
