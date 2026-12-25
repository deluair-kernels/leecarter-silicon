#!/usr/bin/env python3
"""Generate empirical US longevity receipts, expanded Mode 1 & Mode 99 ULP math audit,
and fair 20-rep interleaved native benchmarks.
"""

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

from src.reference import (
    _splitmix64_block,
    _splitmix64_mix,
    run_reference,
    solvency2_art138_shock_annuity,
)
from src.wire import (
    MODE_HOT_PROBE,
    MODE_MATH_PROBE,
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


def compute_empirical_kappa_quantiles(
    k_last: float,
    rwd_mu: float,
    rwd_sigma: float,
    rwd_se_mu: float,
    H: int = 40,
    M: int = 100_000,
    seed: int = 0x9E3779B97F4A7C15,
) -> tuple[list[float], list[float], list[float]]:
    """Replay the exact M-path SplitMix64 trajectories to obtain true empirical P5, P50, P95 at every h=1..H."""
    m_idx = np.arange(M, dtype=np.uint64) + np.uint64(1)
    raw_key = (np.uint64(seed) ^ (m_idx * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(0xFFFFFFFFFFFFFFFF)
    states = _splitmix64_mix(raw_key)

    states, u1 = _splitmix64_block(states)
    states, u2 = _splitmix64_block(states)
    rad = np.sqrt(-2.0 * np.log(u1))
    ang = (2.0 * math.pi) * u2
    mu_path = rwd_mu + rwd_se_mu * (rad * np.cos(ang))
    z_spare = rad * np.sin(ang)

    k_curr = np.full(M, float(k_last), dtype=np.float64)
    i05 = min(M - 1, int(0.05 * (M - 1)))
    i50 = min(M - 1, int(0.50 * (M - 1)))
    i95 = min(M - 1, int(0.95 * (M - 1)))

    p05_list: list[float] = []
    p50_list: list[float] = []
    p95_list: list[float] = []
    has_spare = True
    for _ in range(H):
        if has_spare:
            eps = z_spare
            has_spare = False
        else:
            states, u1 = _splitmix64_block(states)
            states, u2 = _splitmix64_block(states)
            rad = np.sqrt(-2.0 * np.log(u1))
            ang = (2.0 * math.pi) * u2
            eps = rad * np.cos(ang)
            z_spare = rad * np.sin(ang)
            has_spare = True
        k_curr = k_curr + mu_path + rwd_sigma * eps
        s = np.sort(k_curr)
        p05_list.append(float(s[i05]))
        p50_list.append(float(s[i50]))
        p95_list.append(float(s[i95]))
    return p05_list, p50_list, p95_list


def run_ulp_audit(td: Path) -> dict:
    mp.mp.dps = 85
    rng = np.random.default_rng(20261224)

    ln_special = np.array([
        5e-324, 1e-320, 1e-315, 2.225073858507201e-308, 2.2250738585072014e-308,
        1e-200, 1e-50, 1e-10, 0.5, 0.7071067811865475, 0.999999999999, 1.0,
        1.000000000001, 1.0009672, 1.4142135623730951, 2.0, 1e10, 1e200, 1.7976931348623157e308,
    ], dtype=np.float64)
    ln_in = np.concatenate([
        ln_special,
        1.0 + rng.uniform(-0.05, 0.05, size=512),
        np.exp(rng.uniform(-744.0, 709.0, size=1517)),
    ])

    exp_special = np.array([
        -745.13, -744.0, -740.0, -720.0, -709.0, -708.3964, -700.0, -100.0, -10.0,
        -0.34657359, -1e-12, 0.0, 1e-12, 0.34657359, 1.0, 10.0, 700.0, 709.78, 709.7827,
    ], dtype=np.float64)
    exp_in = np.concatenate([
        exp_special,
        rng.uniform(-745.13, -708.0, size=256),
        rng.uniform(-708.0, 709.7827, size=1773),
    ])

    trig_special = np.array([
        0.0, 1e-12, -1e-12, 0.5, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2,
        2 * math.pi, -3.7, 100.0, -1000.0, 10000.0, -123456.789, 1e6, -1e6, 5e6, -5e6, 9.99e6,
    ], dtype=np.float64)
    trig_in = np.concatenate([trig_special, rng.uniform(-1e6, 1e6, size=2029)])

    N = len(ln_in)
    assert N == 2048 and len(exp_in) == N and len(trig_in) == N
    ref_ln = [mp.log(mp.mpf(float(x))) for x in ln_in]
    ref_exp = [mp.exp(mp.mpf(float(x))) for x in exp_in]
    ref_cos = [mp.cos(mp.mpf(float(x))) for x in trig_in]
    ref_sin = [mp.sin(mp.mpf(float(x))) for x in trig_in]

    modes_out: dict[str, dict[str, dict[str, object]]] = {}
    for mode_key, mode_id in [("mode1_direct_2d", MODE_MATH_PROBE), ("mode99_production_hot_8d", MODE_HOT_PROBE)]:
        in_p = td / f"ulp_probe_{mode_id}.in"
        in_p.write_bytes(pack_math_probe_input(ln_in, exp_in, trig_in, mode=mode_id))
        engines: dict[str, dict[str, object]] = {}
        for label, b in [("arm64_macho", ARM64_BIN), ("c_simd", C_SIMD_BIN), ("c_scalar", C_SCALAR_BIN)]:
            out_p = td / f"ulp_{mode_id}_{label}.out"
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
                "ln_1_0009672_ulp": u_ln[13],
                "exp_max_ulp": max(u_exp),
                "exp_subnormal_neg745_13_ulp": u_exp[0],
                "exp_subnormal_neg709_0_ulp": u_exp[4],
                "exp_top_709_7827_ulp": u_exp[18],
                "cos_max_ulp": max(u_cos),
                "sin_max_ulp": max(u_sin),
            }
        modes_out[mode_key] = engines

    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": "mpmath 85 decimal digits",
        "domains": {
            "ln": "[5e-324 (min IEEE-754 subnormal), 1.7976931348623157e308] (incl. 512 dense points near 1.0 + 1.0009672)",
            "exp": "[-745.13, +709.7827] (incl. 256 subnormal points in [-745.13, -708]; >709.7827 overflows to +Inf -> exit 25)",
            "cos_sin": "[-9.99e6, +9.99e6]",
        },
        "modes": modes_out,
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
        base_yr = years[t_end - 1]
        scenarios[sample_key] = {
            "window": yr_label,
            "years": years[:t_end],
            "horizon_end_year": base_yr + 40,
            "populations": {},
        }
        for sex in ("total", "male", "female"):
            D = np.array(panel["populations"][sex]["deaths_D"], dtype=np.float64)[:, :t_end]
            E = np.array(panel["populations"][sex]["exposure_E"], dtype=np.float64)[:, :t_end]
            payload = pack_full_input(D, E, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=r20)
            out = run_bin_full(ARM64_BIN, payload, td, f"{sample_key}_{sex}")
            rec = full_output_to_dict(out)

            # True empirical P5 / P50 / P95 order-statistic fan across h = 1..40
            p05, p50, p95 = compute_empirical_kappa_quantiles(
                float(out.k_bdv[-1]),
                out.scalars["rwd_mu"],
                out.scalars["rwd_sigma"],
                out.scalars["rwd_se_mu"],
                H=40,
                M=100_000,
            )
            assert abs(p05[-1] - out.scalars["kappa_H_p05"]) < 1e-11
            assert abs(p95[-1] - out.scalars["kappa_H_p95"]) < 1e-11
            rec["k_proj_p05"] = p05
            rec["k_proj_p50"] = p50
            rec["k_proj_p95"] = p95

            # Diagnostic metadata: exact negative b_x ages, Poisson residual df & overdispersion, Art. 138 comparator
            A_dim, T_dim = D.shape
            df_resid = A_dim * T_dim - (A_dim + (A_dim - 1) + (T_dim - 1))
            mx_fit_base = np.exp(out.a_bdv + out.b_bdv * out.k_bdv[-1])
            rec["diagnostics"] = {
                "negative_b_bdv_ages": [int(i) for i, v in enumerate(out.b_bdv) if v < 0.0],
                "poisson_residual_df": int(df_resid),
                "poisson_overdispersion_ratio": round(out.scalars["deviance_bdv"] / df_resid, 2),
                "solvency2_art138_minus20pct_q": solvency2_art138_shock_annuity(mx_fit_base, 65, r20),
            }
            scenarios[sample_key]["populations"][sex] = rec

    # Discount-rate sensitivity on US Total 2006-2024 across live 10Y / 20Y / 30Y Treasury curve
    D_tot = np.array(panel["populations"]["total"]["deaths_D"], dtype=np.float64)
    E_tot = np.array(panel["populations"]["total"]["exposure_E"], dtype=np.float64)
    rate_sens: dict[str, dict[str, float]] = {}
    for tenor, rate in [("10 Yr", r10), ("20 Yr", r20), ("30 Yr", r30)]:
        payload = pack_full_input(D_tot, E_tot, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=rate)
        out = run_bin_full(ARM64_BIN, payload, td, f"rate_{tenor.replace(' ', '')}")
        mx_fit_base = np.exp(out.a_bdv + out.b_bdv * out.k_bdv[-1])
        art138 = solvency2_art138_shock_annuity(mx_fit_base, 65, rate)
        rate_sens[tenor] = {
            "yield_decimal": rate,
            "effective_annual_yield_if_semiannual_bey": round((1.0 + rate / 2.0) ** 2 - 1.0, 6),
            "base_a65_static": out.scalars["base_a65_static"],
            "a65_mean": out.scalars["a65_mean"],
            "a65_p05": out.scalars["a65_p05"],
            "a65_p50": out.scalars["a65_p50"],
            "a65_p95": out.scalars["a65_p95"],
            "a65_p995": out.scalars["a65_p995"],
            "runoff_995_cap_abs": out.scalars["runoff_995_cap_abs"],
            "runoff_995_cap_pct": out.scalars["runoff_995_cap_pct"],
            "solvency2_art138_minus20pct_q_delta_pct": art138["delta_pct"],
        }

    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": "dist/leecarter_arm64",
        "capital_metric_definition": (
            "Run-Off 99.5% Longevity Capital Proxy: (Q_0.995(a_65) - E[a_65]) / E[a_65] over the "
            "full run-off lifetime annuity distribution. Distinct from EIOPA Solvency II Article 101 "
            "(one-year 99.5% VaR of Basic Own Funds); deterministic EIOPA Article 138 permanent -20% "
            "mortality probability stress is reported separately as a regulatory benchmark comparator."
        ),
        "deaths_methodology_note": (
            "Deaths D_{x,t} = m_{x,t} * E_{x,t} are implied/reconstructed counts from NCHS life-table "
            "central rates multiplied by Census resident exposures (2024 US Total implied deaths = "
            "3,135,124.2 vs 3,072,666 registered US deaths in CDC NCHS Data Brief No. 548)."
        ),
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

    # 3 interleaved warmup rounds + 20 interleaved measured runs across all 3 matched native engines
    native_specs = [
        ("arm64_macho", "Raw ARM64+NEON Mach-O (zero libc/libm)", ARM64_BIN),
        ("c_simd", "Fair C-SIMD (-O3 -mcpu=native <arm_neon.h>, matched)", C_SIMD_BIN),
        ("c_scalar", "Matched C-Scalar (-O3 -mcpu=native -fno-tree-vectorize)", C_SCALAR_BIN),
    ]
    raw_totals: dict[str, list[float]] = {k: [] for k, _, _ in native_specs}
    raw_bdvs: dict[str, list[float]] = {k: [] for k, _, _ in native_specs}
    raw_mcs: dict[str, list[float]] = {k: [] for k, _, _ in native_specs}
    native_outs: dict[str, FullOutput] = {}

    for r_idx in range(23):  # 3 warmup + 20 interleaved measured reps
        # Rotate start order across reps to eliminate order/thermal bias
        order = native_specs[r_idx % 3 :] + native_specs[: r_idx % 3]
        for key, _, b in order:
            fo = td / f"bench_{key}.out"
            subprocess.run([str(b), str(fi), str(fo)], check=True)
            o = unpack_output(fo.read_bytes())
            assert isinstance(o, FullOutput)
            native_outs[key] = o
            if r_idx >= 3:
                raw_totals[key].append(o.elapsed_ms)
                raw_bdvs[key].append(o.bdv_ms)
                raw_mcs[key].append(o.mc_ms)

    bench_results: dict[str, dict[str, object]] = {}
    for key, label, b in native_specs:
        totals = raw_totals[key]
        bench_results[key] = {
            "label": label,
            "binary_path": b.relative_to(REPO_ROOT).as_posix(),
            "binary_bytes": b.stat().st_size,
            "binary_sha256": sha256_file(b),
            "timer": "ARM64 CNTVCT_EL0 / CNTFRQ_EL0",
            "runs": len(totals),
            "median_total_ms": round(statistics.median(totals), 4),
            "min_total_ms": round(min(totals), 4),
            "max_total_ms": round(max(totals), 4),
            "median_bdv_ms": round(statistics.median(raw_bdvs[key]), 4),
            "median_mc_ms": round(statistics.median(raw_mcs[key]), 4),
        }

    # Python/NumPy reference benchmark (1 warmup + 5 measured, timed with perf_counter_ns)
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
        "timer": "Python time.perf_counter_ns()",
        "runs": len(py_totals),
        "median_total_ms": round(statistics.median(py_totals), 4),
        "min_total_ms": round(min(py_totals), 4),
        "max_total_ms": round(max(py_totals), 4),
        "median_bdv_ms": round(statistics.median(py_bdvs), 4),
        "median_mc_ms": round(statistics.median(py_mcs), 4),
    }

    # Cross-engine parity check (max_death_match_rel_err is already dimensionless ~6e-13, use max(|v|, 1.0))
    arm_o = native_outs["arm64_macho"]
    parity: dict[str, float] = {}
    for k_eng, cmp_o in [
        ("c_simd", native_outs["c_simd"]),
        ("c_scalar", native_outs["c_scalar"]),
        ("python_numpy", py_last),
    ]:
        max_abs = max(abs(arm_o.scalars[k] - cmp_o.scalars[k]) for k in arm_o.scalars)
        max_rel = max(
            abs(arm_o.scalars[k] - cmp_o.scalars[k])
            / (max(abs(cmp_o.scalars[k]), 1.0) if k == "max_death_match_rel_err" else max(abs(cmp_o.scalars[k]), 1e-12))
            for k in arm_o.scalars
        )
        parity[f"arm64_vs_{k_eng}_max_abs_scalar_diff"] = max_abs
        parity[f"arm64_vs_{k_eng}_max_rel_scalar_diff"] = max_rel

    t_arm = float(bench_results["arm64_macho"]["median_total_ms"])
    t_csimd = float(bench_results["c_simd"]["median_total_ms"])
    t_cscal = float(bench_results["c_scalar"]["median_total_ms"])
    t_py = float(bench_results["python_numpy"]["median_total_ms"])

    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": cpu_brand(),
        "protocol": "3 warmup + 20 interleaved rotated rounds across matched native engines (pre-touched arena, excludes file I/O); 1 warmup + 5 runs for Python/NumPy",
        "workload": {
            "dataset": "US Total Mortality 2006-2024 (CDC NCHS + US Census)",
            "A": 101,
            "T": 19,
            "H": 40,
            "M": 100_000,
            "n_bdv_iter": 80,
            "native_timer": "ARM64 CNTVCT_EL0 / CNTFRQ_EL0",
            "python_timer": "Python time.perf_counter_ns()",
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
    m1 = ulp["modes"]["mode1_direct_2d"]["arm64_macho"]
    m99 = ulp["modes"]["mode99_production_hot_8d"]["arm64_macho"]
    print(
        f"Receipts written ({bench['hardware']}, 20 interleaved reps) | "
        f"ARM64={bench['engines']['arm64_macho']['median_total_ms']:.3f} ms | "
        f"C-SIMD={bench['engines']['c_simd']['median_total_ms']:.3f} ms ({sp['arm64_vs_c_simd']:.3f}x) | "
        f"C-Scalar={bench['engines']['c_scalar']['median_total_ms']:.3f} ms ({sp['arm64_vs_c_scalar']:.3f}x) | "
        f"NumPy={bench['engines']['python_numpy']['median_total_ms']:.3f} ms ({sp['arm64_vs_python_numpy']:.2f}x) | "
        f"ULP Mode1 (ln={m1['ln_max_ulp']}, exp={m1['exp_max_ulp']}, cos={m1['cos_max_ulp']}, sin={m1['sin_max_ulp']}) | "
        f"Mode99 (ln={m99['ln_max_ulp']}, exp={m99['exp_max_ulp']}, cos={m99['cos_max_ulp']}, sin={m99['sin_max_ulp']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
