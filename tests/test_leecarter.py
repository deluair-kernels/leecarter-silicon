"""Comprehensive hardening, ULP accuracy, parity, and empirical tests for leecarter-silicon."""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

from src.reference import run_reference
from src.wire import (
    EXIT_ALIAS,
    EXIT_BAD_ARGC,
    EXIT_BAD_DIMS,
    EXIT_BAD_DOMAIN,
    EXIT_BAD_HEADER,
    EXIT_INPUT_IO,
    EXIT_OK,
    EXIT_OUTPUT_IO,
    HEADER_FMT,
    MAGIC_IN,
    MODE_FULL,
    MODE_MATH_PROBE,
    WIRE_VERSION,
    FullOutput,
    ProbeOutput,
    pack_full_input,
    pack_math_probe_input,
    unpack_output,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ARM64_BIN = REPO_ROOT / "dist" / "leecarter_arm64"
C_SIMD_BIN = REPO_ROOT / "c_baseline" / "leecarter_c_simd"
C_SCALAR_BIN = REPO_ROOT / "c_baseline" / "leecarter_c"
ALL_BINS = [ARM64_BIN, C_SIMD_BIN, C_SCALAR_BIN]
PANEL_PATH = REPO_ROOT / "data" / "processed" / "us_mortality_panel.json"


def _ulp_diff(a: float, b_mp: mp.mpf) -> int:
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


@pytest.fixture(scope="module")
def us_panel() -> dict:
    return json.loads(PANEL_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Binary & Disassembly Hygiene (Hardening Rules #5 & Mach-O Contract)
# ---------------------------------------------------------------------------
def test_arm64_macho_size_and_signatures() -> None:
    assert ARM64_BIN.is_file()
    sz = ARM64_BIN.stat().st_size
    assert 0 < sz <= 65_536, f"Binary size {sz} exceeds 65,536 B cap"

    r_cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert r_cs.returncode == 0, f"codesign -vvv failed: {r_cs.stderr}"

    r_ot = subprocess.run(["otool", "-L", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert r_ot.returncode == 0
    dylib_lines = [ln.strip() for ln in r_ot.stdout.splitlines()[1:] if ln.strip()]
    assert dylib_lines == [], f"Unexpected dylib imports: {dylib_lines}"

    r_nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert r_nm.returncode == 0
    assert r_nm.stdout.strip() == "", f"Unexpected undefined symbols: {r_nm.stdout}"


def test_arm64_disassembly_clean_and_neon_rich() -> None:
    r = subprocess.run(["objdump", "-d", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    insns = [ln for ln in r.stdout.splitlines() if re.match(r"^\s*[0-9a-f]+:", ln)]
    assert len(insns) > 500
    udfs = [ln for ln in insns if "\tudf" in ln or "<unknown>" in ln]
    x18s = [ln for ln in insns if re.search(r"\b[xw]18\b", ln)]
    neons = [ln for ln in insns if re.search(r"\.2d\b|\.16b\b|\.d\[|ld1r|faddp", ln, re.IGNORECASE)]
    assert udfs == [], f"Found UDF/unknown instructions: {udfs[:5]}"
    assert x18s == [], f"Found forbidden x18 register usage: {x18s[:5]}"
    assert len(neons) >= 1000, f"Expected >= 1000 NEON instructions, got {len(neons)}"


# ---------------------------------------------------------------------------
# 2. Exact Exit-Code Hardening Suite (Rules #1, #2, #3, #7) — ALL 3 BINARIES
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_bad_argc(binary: Path, tmp_path: Path) -> None:
    for args in ([], [str(tmp_path / "a")], [str(tmp_path / "a"), str(tmp_path / "b"), "extra"]):
        r = subprocess.run([str(binary), *args], capture_output=True, check=False)
        assert r.returncode == EXIT_BAD_ARGC


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_io_errors(binary: Path, tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.bin"
    out_ok = tmp_path / "out.bin"
    r1 = subprocess.run([str(binary), str(missing), str(out_ok)], capture_output=True, check=False)
    assert r1.returncode == EXIT_INPUT_IO

    # Valid tiny input, bad output path (nonexistent parent directory)
    in_ok = tmp_path / "in.bin"
    in_ok.write_bytes(pack_math_probe_input(np.array([1.0]), np.array([0.0]), np.array([0.0])))
    bad_out = tmp_path / "no_such_dir" / "out.bin"
    r2 = subprocess.run([str(binary), str(in_ok), str(bad_out)], capture_output=True, check=False)
    assert r2.returncode == EXIT_OUTPUT_IO


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_toctou_free_aliasing_guard_direct_and_symlink(binary: Path, tmp_path: Path) -> None:
    payload = pack_math_probe_input(np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    f = tmp_path / "same.bin"
    f.write_bytes(payload)

    # Direct same path
    r1 = subprocess.run([str(binary), str(f), str(f)], capture_output=True, check=False)
    assert r1.returncode == EXIT_ALIAS
    assert f.read_bytes() == payload, "Aliased input file was truncated or mutated!"

    # Symlink to same inode
    sym = tmp_path / "alias_sym.bin"
    sym.symlink_to(f)
    r2 = subprocess.run([str(binary), str(f), str(sym)], capture_output=True, check=False)
    assert r2.returncode == EXIT_ALIAS
    assert f.read_bytes() == payload, "Symlink-aliased input file was truncated or mutated!"

    # Hard link to same inode
    hl = tmp_path / "alias_hard.bin"
    os.link(f, hl)
    r3 = subprocess.run([str(binary), str(f), str(hl)], capture_output=True, check=False)
    assert r3.returncode == EXIT_ALIAS
    assert f.read_bytes() == payload, "Hardlink-aliased input file was truncated or mutated!"


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_bad_header(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "out.bin"
    cases = [
        struct.pack(HEADER_FMT, b"BADMAGIC", WIRE_VERSION, MODE_FULL, 4, 4, 5, 1, 16, 10, 0.05, 1, 0),
        struct.pack(HEADER_FMT, MAGIC_IN, 99, MODE_FULL, 4, 4, 5, 1, 16, 10, 0.05, 1, 0),
        struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, 7, 4, 4, 5, 1, 16, 10, 0.05, 1, 0),
        struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, MODE_FULL, 4, 4, 5, 1, 16, 10, 0.05, 1, 1),
    ]
    for i, hdr in enumerate(cases):
        in_p = tmp_path / f"hdr_{i}.bin"
        in_p.write_bytes(hdr)
        r = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, check=False)
        assert r.returncode == EXIT_BAD_HEADER, f"case {i} got {r.returncode}"


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_bad_dims_and_size(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "out.bin"
    # Truncated < 64B
    p_short = tmp_path / "short.bin"
    p_short.write_bytes(b"LCRTIN01" + b"\x00" * 10)
    assert subprocess.run([str(binary), str(p_short), str(out_p)], check=False).returncode == EXIT_BAD_DIMS

    # Trailing garbage on valid input
    D = np.full((4, 4), 10.0)
    E = np.full((4, 4), 1000.0)
    valid = pack_full_input(D, E, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=0.04)
    p_trail = tmp_path / "trail.bin"
    p_trail.write_bytes(valid + b"\x00" * 8)
    assert subprocess.run([str(binary), str(p_trail), str(out_p)], check=False).returncode == EXIT_BAD_DIMS

    # Out-of-bounds dimension cases
    bad_hdrs = [
        (MODE_FULL, 1, 4, 5, 0, 16, 5),       # A < 2
        (MODE_FULL, 129, 4, 5, 1, 16, 5),     # A > 128
        (MODE_FULL, 4, 2, 5, 1, 16, 5),       # T < 3
        (MODE_FULL, 4, 4, 0, 1, 16, 5),       # H < 1
        (MODE_FULL, 4, 4, 81, 1, 16, 5),      # H > 80
        (MODE_FULL, 4, 4, 5, 3, 16, 5),       # x_ann >= A - 1
        (MODE_FULL, 4, 4, 5, 1, 0, 5),        # M == 0
        (MODE_FULL, 4, 4, 5, 1, 200001, 5),   # M > 200000
        (MODE_FULL, 4, 4, 5, 1, 16, 0),       # n_bdv == 0
        (MODE_MATH_PROBE, 0, 0, 0, 0, 0, 0),  # N == 0
        (MODE_MATH_PROBE, 2, 1, 0, 0, 0, 0),  # unused T != 0 in probe
    ]
    for i, (mode, A, T, H, xa, M, nb) in enumerate(bad_hdrs):
        hdr = struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, mode, A, T, H, xa, M, nb, 0.04, 1, 0)
        p = tmp_path / f"dim_{i}.bin"
        p.write_bytes(hdr)
        r = subprocess.run([str(binary), str(p), str(out_p)], check=False)
        assert r.returncode == EXIT_BAD_DIMS, f"dim case {i} got {r.returncode}"


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_bad_domain_and_nonfinite(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "out.bin"
    D0 = np.full((4, 4), 10.0)
    E0 = np.full((4, 4), 1000.0)

    def _run_bytes(raw: bytes) -> int:
        p = tmp_path / "dom.bin"
        p.write_bytes(raw)
        return subprocess.run([str(binary), str(p), str(out_p)], check=False).returncode

    # Non-positive & non-finite D / E / discount_rate
    D_nan = D0.copy(); D_nan[0, 1] = float("nan")
    assert _run_bytes(pack_full_input(D_nan, E0, H=5, x_ann=1, M=16, n_bdv_iter=5)) == EXIT_BAD_DOMAIN
    E_inf = E0.copy(); E_inf[2, 2] = float("inf")
    assert _run_bytes(pack_full_input(D0, E_inf, H=5, x_ann=1, M=16, n_bdv_iter=5)) == EXIT_BAD_DOMAIN
    D_zero = D0.copy(); D_zero[1, 0] = 0.0
    assert _run_bytes(pack_full_input(D_zero, E0, H=5, x_ann=1, M=16, n_bdv_iter=5)) == EXIT_BAD_DOMAIN
    D_neg = D0.copy(); D_neg[1, 0] = -1.0
    assert _run_bytes(pack_full_input(D_neg, E0, H=5, x_ann=1, M=16, n_bdv_iter=5)) == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_full_input(D0, E0, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=-0.01)) == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_full_input(D0, E0, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=0.55)) == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_full_input(D0, E0, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=float("nan"))) == EXIT_BAD_DOMAIN

    # Probe mode domain & range guards
    assert _run_bytes(pack_math_probe_input(np.array([0.0]), np.array([0.0]), np.array([0.0]))) == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_math_probe_input(np.array([-1.0]), np.array([0.0]), np.array([0.0]))) == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_math_probe_input(np.array([1.0]), np.array([float("inf")]), np.array([0.0]))) == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_math_probe_input(np.array([1.0]), np.array([0.0]), np.array([2e7]))) == EXIT_BAD_DOMAIN


# ---------------------------------------------------------------------------
# 3. Direct Math Probe ULP Audit vs 50-digit mpmath (Rule #4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_direct_math_probe_ulp_including_subnormals(binary: Path, tmp_path: Path) -> None:
    mp.mp.dps = 50
    rng = np.random.default_rng(20261224)

    # Odd length N = 129 to exercise BOTH 2D NEON pairs AND odd scalar tail!
    ln_special = np.array([
        5e-324, 1e-320, 1e-315, 2.225073858507201e-308, 2.2250738585072014e-308,
        1e-200, 1e-50, 1e-10, 0.5, 0.7071067811865475, 0.999999999999, 1.0,
        1.000000000001, 1.4142135623730951, 2.0, 10.0, 1e10, 1e200, 1.7976931348623157e308,
    ], dtype=np.float64)
    ln_in = np.concatenate([ln_special, np.exp(rng.uniform(-700.0, 700.0, size=110))])

    exp_special = np.array([
        -745.13, -744.0, -740.0, -720.0, -708.3964, -700.0, -100.0, -10.0,
        -0.34657359, -1e-12, 0.0, 1e-12, 0.34657359, 1.0, 10.0, 100.0, 700.0, 709.78, 709.7827,
    ], dtype=np.float64)
    exp_in = np.concatenate([exp_special, rng.uniform(-700.0, 709.0, size=110)])

    trig_special = np.array([
        0.0, 1e-12, -1e-12, 0.5, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2,
        2 * math.pi, -3.7, 10.0, -100.0, 1000.0, -10000.0, 123456.789, -500000.0, 1e6, -1e6, 9.99e6,
    ], dtype=np.float64)
    trig_in = np.concatenate([trig_special, rng.uniform(-1e5, 1e5, size=110)])

    assert len(ln_in) == 129
    in_p = tmp_path / "probe.in"
    out_p = tmp_path / "probe.out"
    in_p.write_bytes(pack_math_probe_input(ln_in, exp_in, trig_in))
    r = subprocess.run([str(binary), str(in_p), str(out_p)], check=False)
    assert r.returncode == EXIT_OK
    po = unpack_output(out_p.read_bytes())
    assert isinstance(po, ProbeOutput) and po.N == 129

    max_ln = max(_ulp_diff(float(po.ln_out[i]), mp.log(mp.mpf(float(ln_in[i])))) for i in range(129))
    max_exp = max(_ulp_diff(float(po.exp_out[i]), mp.exp(mp.mpf(float(exp_in[i])))) for i in range(129))
    max_cos = max(_ulp_diff(float(po.cos_out[i]), mp.cos(mp.mpf(float(trig_in[i])))) for i in range(129))
    max_sin = max(_ulp_diff(float(po.sin_out[i]), mp.sin(mp.mpf(float(trig_in[i])))) for i in range(129))

    assert _ulp_diff(float(po.ln_out[0]), mp.log(mp.mpf(5e-324))) <= 1, "Failed minimum subnormal 5e-324!"
    assert max_ln <= 2, f"{binary.name} ln max ULP = {max_ln}"
    assert max_exp <= 2, f"{binary.name} exp max ULP = {max_exp}"
    assert max_cos <= 2, f"{binary.name} cos max ULP = {max_cos}"
    assert max_sin <= 2, f"{binary.name} sin max ULP = {max_sin}"


# ---------------------------------------------------------------------------
# 4. Full Pipeline Parity, Edge Cases & Empirical Health-Econ Invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("x_ann,M", [(65, 1003), (0, 25), (1, 17)])
def test_full_pipeline_parity_edge_cases(us_panel: dict, tmp_path: Path, x_ann: int, M: int) -> None:
    D = np.array(us_panel["populations"]["total"]["deaths_D"], dtype=np.float64)
    E = np.array(us_panel["populations"]["total"]["exposure_E"], dtype=np.float64)
    r20 = us_panel["treasury_curve"]["annuity_discount_rate"]

    ref = run_reference(D, E, H=40, x_ann=x_ann, M=M, n_bdv_iter=40, discount_rate=r20)
    in_p = tmp_path / f"in_{x_ann}_{M}.bin"
    in_p.write_bytes(pack_full_input(D, E, H=40, x_ann=x_ann, M=M, n_bdv_iter=40, discount_rate=r20))

    for binary in ALL_BINS:
        out_p = tmp_path / f"out_{binary.name}_{x_ann}_{M}.bin"
        res = subprocess.run([str(binary), str(in_p), str(out_p)], check=False)
        assert res.returncode == EXIT_OK
        out = unpack_output(out_p.read_bytes())
        assert isinstance(out, FullOutput)
        for k, rv in ref.scalars.items():
            av = out.scalars[k]
            rel = abs(av - rv) / max(abs(rv), 1e-12)
            assert rel < 1e-12, f"{binary.name} scalar {k} mismatch: got {av}, ref {rv}, rel={rel}"
        assert np.max(np.abs(out.a_bdv - ref.a_bdv)) < 1e-12
        assert np.max(np.abs(out.b_bdv - ref.b_bdv)) < 1e-12
        assert np.max(np.abs(out.k_bdv - ref.k_bdv)) < 1e-11
        assert np.max(np.abs(out.k_proj_mean - ref.k_proj_mean)) < 1e-11
        assert np.max(np.abs(out.k_proj_std - ref.k_proj_std)) < 1e-11


def test_empirical_us_mortality_and_covid_sensitivity(us_panel: dict, tmp_path: Path) -> None:
    r20 = us_panel["treasury_curve"]["annuity_discount_rate"]
    results: dict[str, FullOutput] = {}

    for key, sex, t_end in [
        ("full_total", "total", 19),
        ("full_male", "male", 19),
        ("full_female", "female", 19),
        ("precovid_total", "total", 14),
    ]:
        D = np.array(us_panel["populations"][sex]["deaths_D"], dtype=np.float64)[:, :t_end]
        E = np.array(us_panel["populations"][sex]["exposure_E"], dtype=np.float64)[:, :t_end]
        in_p = tmp_path / f"{key}.in"
        out_p = tmp_path / f"{key}.out"
        in_p.write_bytes(pack_full_input(D, E, H=40, x_ann=65, M=20_000, n_bdv_iter=80, discount_rate=r20))
        r = subprocess.run([str(ARM64_BIN), str(in_p), str(out_p)], check=False)
        assert r.returncode == EXIT_OK
        out = unpack_output(out_p.read_bytes())
        assert isinstance(out, FullOutput)
        results[key] = out

        # Identifiability & exact Stage-2 death matching & BDV Poisson deviance improvement
        assert abs(float(np.sum(out.b_lc2)) - 1.0) < 1e-12
        assert abs(float(np.mean(out.k_lc2))) < 1e-12
        assert abs(float(np.sum(out.b_bdv)) - 1.0) < 1e-12
        assert abs(float(np.mean(out.k_bdv))) < 1e-12
        assert out.scalars["max_death_match_rel_err"] < 1e-11
        assert out.scalars["deviance_bdv"] < out.scalars["deviance_lc2"]
        # Quantile monotonicity & positive Solvency-II SCR
        for prefix in ("e0_H", "e65_H", "e65_coh", "a65", "kappa_H"):
            assert out.scalars[f"{prefix}_p05"] <= out.scalars[f"{prefix}_p50"]
            assert out.scalars[f"{prefix}_p50"] <= out.scalars[f"{prefix}_p95"]
            assert out.scalars[f"{prefix}_p95"] <= out.scalars[f"{prefix}_p995"]
        assert out.scalars["scr_995_pct"] > 0.0

    # Demographic sanity: Female longevity & annuity value strictly exceed Male
    assert results["full_female"].scalars["base_e0_obs"] > results["full_male"].scalars["base_e0_obs"] + 4.0
    assert results["full_female"].scalars["a65_mean"] > results["full_male"].scalars["a65_mean"] + 0.8

    # COVID-19 longevity shock sensitivity: 2006-2024 sigma and Solvency-II SCR far exceed 2006-2019
    assert results["full_total"].scalars["rwd_sigma"] > 5.0 * results["precovid_total"].scalars["rwd_sigma"]
    assert results["full_total"].scalars["scr_995_pct"] > 2.0 * results["precovid_total"].scalars["scr_995_pct"]


# ---------------------------------------------------------------------------
# 5. Fail-Closed Data Manifest Contract (Rule #6)
# ---------------------------------------------------------------------------
def test_fetch_data_verify_and_mutual_exclusion() -> None:
    r_ok = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"], capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0, f"--verify failed: {r_ok.stdout} {r_ok.stderr}"

    r_mut = subprocess.run(
        ["python3", str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--download"],
        capture_output=True, text=True, check=False,
    )
    assert r_mut.returncode != 0, "--verify and --download must be mutually exclusive!"
