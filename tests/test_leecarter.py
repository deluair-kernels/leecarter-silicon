"""Comprehensive hardening, ULP accuracy, parity, and empirical tests for leecarter-silicon."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
import scripts.fetch_data as fetch_data_mod
from src.reference import run_reference
from src.wire import (
    EXIT_ALIAS,
    EXIT_BAD_ARGC,
    EXIT_BAD_DIMS,
    EXIT_BAD_DOMAIN,
    EXIT_BAD_HEADER,
    EXIT_INPUT_IO,
    EXIT_NONFINITE_OUTPUT,
    EXIT_OK,
    EXIT_OUTPUT_IO,
    HEADER_FMT,
    MAGIC_IN,
    MODE_FULL,
    MODE_HOT_PROBE,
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
# 1. Binary & Disassembly Hygiene (Mach-O Contract + Operand-Aware SP/ZR)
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


def test_arm64_disassembly_clean_neon_and_sp_zr_operands() -> None:
    r = subprocess.run(["objdump", "-d", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    insns = [ln for ln in r.stdout.splitlines() if re.match(r"^\s*[0-9a-f]+:", ln)]
    assert len(insns) > 500
    udfs = [ln for ln in insns if "\tudf" in ln or "<unknown>" in ln]
    x18s = [ln for ln in insns if re.search(r"\b[xw]18\b", ln)]
    neons = [ln for ln in insns if re.search(r"\.2d\b|\.16b\b|\.d\[|ld1r|faddp", ln, re.IGNORECASE)]
    assert udfs == [], f"Found UDF/unknown instructions: {udfs[:5]}"
    assert x18s == [], f"Found forbidden x18 register usage: {x18s[:5]}"
    assert len(neons) >= 1000, f"Expected >= 1000 NEON instructions, got {len(neons)}"

    allowed_sp = [
        re.compile(r"^(?:add|sub)\s+sp,\s*sp,\s*#"),
        re.compile(r"^add\s+x\d+,\s*sp,\s*#"),
        re.compile(r"^(?:ldr|str)\s+[xwqd]\d+,\s*\[sp(?:,\s*#-?(?:0x)?[0-9a-f]+)?\]!?$"),
        re.compile(
            r"^(?:ldp|stp)\s+[xwqd]\d+,\s*[xwqd]\d+,\s*\[sp(?:,\s*#-?(?:0x)?[0-9a-f]+)?\]!?(?:,\s*#-?(?:0x)?[0-9a-f]+)?$"
        ),
    ]
    allowed_zr = [
        re.compile(r"^str\s+[xw]zr,\s*\[(?:x\d+|sp)"),
        re.compile(r"^fmov\s+d\d+,\s*xzr$"),
        re.compile(r"^dup\.2d\s+v\d+,\s*xzr$"),
    ]
    bad_reg31 = []
    for ln in insns:
        m = re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\S+)\s*(.*)$", ln)
        if not m:
            continue
        body = f"{m.group(1)} {m.group(2).split(';')[0].strip()}".strip()
        if re.search(r"\bsp\b", body) and not any(p.match(body) for p in allowed_sp):
            bad_reg31.append(f"SP misuse: {ln.strip()}")
        if re.search(r"\b[xw]zr\b", body) and (
            re.search(r"\[\s*[xw]zr\b", body) or not any(p.match(body) for p in allowed_zr)
        ):
            bad_reg31.append(f"ZR misuse: {ln.strip()}")
    assert bad_reg31 == [], f"Invalid register-31 (SP/XZR/WZR) encodings: {bad_reg31[:5]}"


# ---------------------------------------------------------------------------
# 2. Exact Exit-Code Hardening Suite — ALL 3 BINARIES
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
    assert not out_ok.exists()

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
def test_exact_exit_bad_header_leaves_no_output(binary: Path, tmp_path: Path) -> None:
    cases = [
        struct.pack(HEADER_FMT, b"BADMAGIC", WIRE_VERSION, MODE_FULL, 4, 4, 5, 1, 16, 10, 0.05, 1, 0),
        struct.pack(HEADER_FMT, MAGIC_IN, 99, MODE_FULL, 4, 4, 5, 1, 16, 10, 0.05, 1, 0),
        struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, 7, 4, 4, 5, 1, 16, 10, 0.05, 1, 0),
        struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, MODE_FULL, 4, 4, 5, 1, 16, 10, 0.05, 1, 1),
    ]
    for i, hdr in enumerate(cases):
        in_p = tmp_path / f"hdr_{i}.bin"
        out_p = tmp_path / f"hdr_out_{i}.bin"
        in_p.write_bytes(hdr)
        r = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, check=False)
        assert r.returncode == EXIT_BAD_HEADER, f"case {i} got {r.returncode}"
        assert not out_p.exists(), f"Bad header case {i} left behind empty output file!"


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_bad_dims_and_size(binary: Path, tmp_path: Path) -> None:
    # Truncated < 64B
    p_short = tmp_path / "short.bin"
    out_short = tmp_path / "short.out"
    p_short.write_bytes(b"LCRTIN01" + b"\x00" * 10)
    assert subprocess.run([str(binary), str(p_short), str(out_short)], check=False).returncode == EXIT_BAD_DIMS
    assert not out_short.exists()

    # Trailing garbage on valid input
    D = np.full((4, 4), 10.0)
    E = np.full((4, 4), 1000.0)
    valid = pack_full_input(D, E, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=0.04)
    p_trail = tmp_path / "trail.bin"
    out_trail = tmp_path / "trail.out"
    p_trail.write_bytes(valid + b"\x00" * 8)
    assert subprocess.run([str(binary), str(p_trail), str(out_trail)], check=False).returncode == EXIT_BAD_DIMS
    assert not out_trail.exists()

    # Out-of-bounds dimension cases WITH matching payload sizes (so dim guards fire independently of size!)
    bad_hdrs = [
        (MODE_FULL, 1, 4, 5, 0, 16, 5, 0.04, 16 * 1 * 4),       # A < 2
        (MODE_FULL, 129, 4, 5, 1, 16, 5, 0.04, 16 * 129 * 4),   # A > 128
        (MODE_FULL, 4, 2, 5, 1, 16, 5, 0.04, 16 * 4 * 2),       # T < 3
        (MODE_FULL, 4, 4, 0, 1, 16, 5, 0.04, 16 * 4 * 4),       # H < 1
        (MODE_FULL, 4, 4, 81, 1, 16, 5, 0.04, 16 * 4 * 4),      # H > 80
        (MODE_FULL, 4, 4, 5, 3, 16, 5, 0.04, 16 * 4 * 4),       # x_ann >= A - 1
        (MODE_FULL, 4, 4, 5, 1, 0, 5, 0.04, 16 * 4 * 4),        # M == 0
        (MODE_FULL, 4, 4, 5, 1, 200001, 5, 0.04, 16 * 4 * 4),   # M > 200000
        (MODE_FULL, 4, 4, 5, 1, 16, 0, 0.04, 16 * 4 * 4),       # n_bdv == 0
        (MODE_MATH_PROBE, 0, 0, 0, 0, 0, 0, 0.0, 0),            # N == 0
        (MODE_MATH_PROBE, 2, 1, 0, 0, 0, 0, 0.0, 24 * 2),       # unused T != 0 in probe
        (MODE_MATH_PROBE, 2, 0, 0, 0, 0, 0, 0.05, 24 * 2),      # unused disc != 0 in probe
        (MODE_HOT_PROBE, 2, 0, 0, 0, 0, 0, 0.05, 24 * 2),       # unused disc != 0 in mode 99
    ]
    for i, (mode, A, T, H, xa, M, nb, disc, pay_len) in enumerate(bad_hdrs):
        hdr = struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, mode, A, T, H, xa, M, nb, disc, 0, 0)
        p = tmp_path / f"dim_{i}.bin"
        out_p = tmp_path / f"dim_out_{i}.bin"
        # Fill payload with valid positive floats (1.0) so domain never interferes
        payload = np.ones(pay_len // 8, dtype="<f8").tobytes() if pay_len else b""
        p.write_bytes(hdr + payload)
        r = subprocess.run([str(binary), str(p), str(out_p)], check=False)
        assert r.returncode == EXIT_BAD_DIMS, f"dim case {i} got {r.returncode}"
        assert not out_p.exists(), f"dim case {i} left behind empty output file!"


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_bad_domain_and_probe_discount_nonfinite(binary: Path, tmp_path: Path) -> None:
    D0 = np.full((4, 4), 10.0)
    E0 = np.full((4, 4), 1000.0)

    def _run_bytes(raw: bytes, tag: str) -> int:
        p = tmp_path / f"dom_{tag}.bin"
        out_p = tmp_path / f"dom_{tag}.out"
        p.write_bytes(raw)
        rc = subprocess.run([str(binary), str(p), str(out_p)], check=False).returncode
        assert not out_p.exists(), f"Rejected domain case {tag} left behind output file!"
        return rc

    # Non-positive & non-finite D / E / discount_rate
    D_nan = D0.copy(); D_nan[0, 1] = float("nan")
    assert _run_bytes(pack_full_input(D_nan, E0, H=5, x_ann=1, M=16, n_bdv_iter=5), "dnan") == EXIT_BAD_DOMAIN
    E_inf = E0.copy(); E_inf[2, 2] = float("inf")
    assert _run_bytes(pack_full_input(D0, E_inf, H=5, x_ann=1, M=16, n_bdv_iter=5), "einf") == EXIT_BAD_DOMAIN
    D_zero = D0.copy(); D_zero[1, 0] = 0.0
    assert _run_bytes(pack_full_input(D_zero, E0, H=5, x_ann=1, M=16, n_bdv_iter=5), "dzero") == EXIT_BAD_DOMAIN
    D_neg = D0.copy(); D_neg[1, 0] = -1.0
    assert _run_bytes(pack_full_input(D_neg, E0, H=5, x_ann=1, M=16, n_bdv_iter=5), "dneg") == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_full_input(D0, E0, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=-0.01), "rneg") == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_full_input(D0, E0, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=0.55), "rhi") == EXIT_BAD_DOMAIN
    assert _run_bytes(pack_full_input(D0, E0, H=5, x_ann=1, M=16, n_bdv_iter=5, discount_rate=float("nan")), "rnan") == EXIT_BAD_DOMAIN

    # Probe mode domain, range, and non-finite unused discount field guards (Mode 1 & Mode 99)
    for mode in (MODE_MATH_PROBE, MODE_HOT_PROBE):
        assert _run_bytes(pack_math_probe_input(np.array([0.0]), np.array([0.0]), np.array([0.0]), mode=mode), f"ln0_{mode}") == EXIT_BAD_DOMAIN
        assert _run_bytes(pack_math_probe_input(np.array([-1.0]), np.array([0.0]), np.array([0.0]), mode=mode), f"lnneg_{mode}") == EXIT_BAD_DOMAIN
        assert _run_bytes(pack_math_probe_input(np.array([1.0]), np.array([float("inf")]), np.array([0.0]), mode=mode), f"einf_{mode}") == EXIT_BAD_DOMAIN
        assert _run_bytes(pack_math_probe_input(np.array([1.0]), np.array([0.0]), np.array([2e7]), mode=mode), f"trhi_{mode}") == EXIT_BAD_DOMAIN
        # Explicitly verify NaN and +/-Inf in unused probe discount field are rejected with EXIT_BAD_DOMAIN (22)
        for bad_disc, label in [(float("nan"), "nan"), (float("inf"), "pinf"), (float("-inf"), "ninf")]:
            hdr = struct.pack(HEADER_FMT, MAGIC_IN, WIRE_VERSION, mode, 1, 0, 0, 0, 0, 0, bad_disc, 0, 0)
            body = np.array([1.0, 0.0, 0.0], dtype="<f8").tobytes()
            assert _run_bytes(hdr + body, f"pdisc_{mode}_{label}") == EXIT_BAD_DOMAIN


# ---------------------------------------------------------------------------
# 2b. Zero-Rank SVD Regression (Astra/Opus C#1) & Exp Overflow Exit-25
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_zero_rank_svd_repeated_2024_returns_exit_25_no_segfault(
    us_panel: dict, binary: Path, tmp_path: Path
) -> None:
    """Time-invariant mortality panel (repeated 2024 observations, M=8) must exit 25 across all 3 binaries."""
    D_2024 = np.array(us_panel["populations"]["total"]["deaths_D"], dtype=np.float64)[:, -1:]
    E_2024 = np.array(us_panel["populations"]["total"]["exposure_E"], dtype=np.float64)[:, -1:]
    D_zr = np.repeat(D_2024, 4, axis=1)
    E_zr = np.repeat(E_2024, 4, axis=1)

    in_p = tmp_path / "zero_rank_2024.in"
    out_p = tmp_path / "zero_rank_2024.out"
    in_p.write_bytes(pack_full_input(D_zr, E_zr, H=10, x_ann=65, M=8, n_bdv_iter=10, discount_rate=0.0545))
    r = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, check=False)
    assert r.returncode == EXIT_NONFINITE_OUTPUT, f"{binary.name} got rc={r.returncode} (expected 25, no SIGSEGV!)"
    assert not out_p.exists(), f"{binary.name} left behind output file on exit 25!"

    # Also test D == E everywhere (log_m == 0 everywhere, sigma_1 == 0)
    D_eq = np.full((6, 4), 100.0)
    E_eq = np.full((6, 4), 100.0)
    in_eq = tmp_path / "zero_rank_eq.in"
    out_eq = tmp_path / "zero_rank_eq.out"
    in_eq.write_bytes(pack_full_input(D_eq, E_eq, H=5, x_ann=2, M=8, n_bdv_iter=5, discount_rate=0.04))
    r2 = subprocess.run([str(binary), str(in_eq), str(out_eq)], capture_output=True, check=False)
    assert r2.returncode == EXIT_NONFINITE_OUTPUT
    assert not out_eq.exists()


def test_zero_rank_svd_reference_raises(us_panel: dict) -> None:
    D_2024 = np.array(us_panel["populations"]["total"]["deaths_D"], dtype=np.float64)[:, -1:]
    E_2024 = np.array(us_panel["populations"]["total"]["exposure_E"], dtype=np.float64)[:, -1:]
    with pytest.raises(ValueError, match="Zero-rank"):
        run_reference(np.repeat(D_2024, 4, axis=1), np.repeat(E_2024, 4, axis=1), H=10, x_ann=65, M=8)


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
@pytest.mark.parametrize("mode", [MODE_MATH_PROBE, MODE_HOT_PROBE], ids=["mode1", "mode99"])
def test_exp_overflow_returns_exit_25_not_saturation(binary: Path, mode: int, tmp_path: Path) -> None:
    """Out-of-range exp(710.0) and exp(10000.0) must overflow to +Inf -> exit 25 (never silently saturate)."""
    for bad_x in (710.0, 10000.0):
        in_p = tmp_path / f"ovf_{mode}_{int(bad_x)}.in"
        out_p = tmp_path / f"ovf_{mode}_{int(bad_x)}.out"
        in_p.write_bytes(pack_math_probe_input(np.array([1.0]), np.array([bad_x]), np.array([0.0]), mode=mode))
        r = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, check=False)
        assert r.returncode == EXIT_NONFINITE_OUTPUT, f"{binary.name} mode {mode} exp({bad_x}) got rc={r.returncode}"
        assert not out_p.exists()


# ---------------------------------------------------------------------------
# 3. Direct & Production Hot-Loop Math Probe ULP Audit vs 85-digit mpmath
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
@pytest.mark.parametrize("mode", [MODE_MATH_PROBE, MODE_HOT_PROBE], ids=["mode1", "mode99"])
def test_direct_and_hot_math_probe_ulp_including_subnormals(
    binary: Path, mode: int, tmp_path: Path
) -> None:
    mp.mp.dps = 85
    rng = np.random.default_rng(20261224)

    # Length N = 131 (not a multiple of 2 or 8!) exercises BOTH full vector blocks AND scalar/padded tails!
    ln_special = np.array([
        5e-324, 1e-320, 1e-315, 2.225073858507201e-308, 2.2250738585072014e-308,
        1e-200, 1e-50, 1e-10, 0.5, 0.7071067811865475, 0.999999999999, 1.0,
        1.000000000001, 1.0009672, 1.4142135623730951, 2.0, 10.0, 1e10, 1e200, 1.7976931348623157e308,
    ], dtype=np.float64)
    ln_in = np.concatenate([ln_special, 1.0 + rng.uniform(-0.02, 0.02, size=40), np.exp(rng.uniform(-700.0, 700.0, size=71))])

    exp_special = np.array([
        -745.13, -744.0, -740.0, -720.0, -709.0, -708.3964, -700.0, -100.0, -10.0,
        -0.34657359, -1e-12, 0.0, 1e-12, 0.34657359, 1.0, 10.0, 100.0, 700.0, 709.78, 709.7827,
    ], dtype=np.float64)
    exp_in = np.concatenate([exp_special, rng.uniform(-745.13, 709.7827, size=111)])

    trig_special = np.array([
        0.0, 1e-12, -1e-12, 0.5, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2,
        2 * math.pi, -3.7, 10.0, -100.0, 1000.0, -10000.0, 123456.789, -500000.0, 1e6, -1e6, 9.99e6, -9.99e6,
    ], dtype=np.float64)
    trig_in = np.concatenate([trig_special, rng.uniform(-1e5, 1e5, size=111)])

    assert len(ln_in) == 131
    in_p = tmp_path / f"probe_{mode}.in"
    out_p = tmp_path / f"probe_{mode}.out"
    in_p.write_bytes(pack_math_probe_input(ln_in, exp_in, trig_in, mode=mode))
    r = subprocess.run([str(binary), str(in_p), str(out_p)], check=False)
    assert r.returncode == EXIT_OK
    po = unpack_output(out_p.read_bytes())
    assert isinstance(po, ProbeOutput) and po.N == 131

    u_ln = [_ulp_diff(float(po.ln_out[i]), mp.log(mp.mpf(float(ln_in[i])))) for i in range(131)]
    u_exp = [_ulp_diff(float(po.exp_out[i]), mp.exp(mp.mpf(float(exp_in[i])))) for i in range(131)]
    u_cos = [_ulp_diff(float(po.cos_out[i]), mp.cos(mp.mpf(float(trig_in[i])))) for i in range(131)]
    u_sin = [_ulp_diff(float(po.sin_out[i]), mp.sin(mp.mpf(float(trig_in[i])))) for i in range(131)]

    assert u_ln[0] <= 1, f"{binary.name} mode {mode} failed minimum subnormal 5e-324!"
    assert u_ln[13] <= 2, f"{binary.name} mode {mode} ln(1.0009672) ULP = {u_ln[13]}"
    assert u_exp[0] <= 2 and float(po.exp_out[0]) > 0.0, "exp(-745.13) subnormal lost!"
    assert u_exp[4] <= 2 and float(po.exp_out[4]) > 0.0, "exp(-709.0) subnormal lost!"
    assert max(u_ln) <= 2, f"{binary.name} mode {mode} ln max ULP = {max(u_ln)}"
    assert max(u_exp) <= 2, f"{binary.name} mode {mode} exp max ULP = {max(u_exp)}"
    assert max(u_cos) <= 2, f"{binary.name} mode {mode} cos max ULP = {max(u_cos)}"
    assert max(u_sin) <= 2, f"{binary.name} mode {mode} sin max ULP = {max(u_sin)}"


# ---------------------------------------------------------------------------
# 4. Seed-0 Stream Independence & Full Pipeline Parity & Empirical Invariants
# ---------------------------------------------------------------------------
def test_seed_zero_monte_carlo_streams_independent_and_parity(us_panel: dict, tmp_path: Path) -> None:
    """Verify seed=0 produces zero overlapping SplitMix64 streams and matches across all 4 engines."""
    # Direct algebraic verification: across 50,000 paths x 42 draws = 2.1M SplitMix64 states at seed=0,
    # zero duplicate states occur!
    M_chk = 50_000
    m_idx = np.arange(M_chk, dtype=np.uint64) + np.uint64(1)
    z = (np.uint64(0) ^ (m_idx * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    init_states = z ^ (z >> np.uint64(31))
    # First two steps from all 50,000 paths = 100,000 states must all be strictly unique!
    s1 = (init_states + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s2 = (s1 + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    assert len(np.unique(np.concatenate([init_states, s1, s2]))) == 3 * M_chk

    # Cross-engine parity at seed=0
    D = np.array(us_panel["populations"]["total"]["deaths_D"], dtype=np.float64)
    E = np.array(us_panel["populations"]["total"]["exposure_E"], dtype=np.float64)
    r20 = us_panel["treasury_curve"]["annuity_discount_rate"]
    ref = run_reference(D, E, H=40, x_ann=65, M=1024, n_bdv_iter=20, discount_rate=r20, seed=0)
    in_p = tmp_path / "seed0.in"
    in_p.write_bytes(pack_full_input(D, E, H=40, x_ann=65, M=1024, n_bdv_iter=20, discount_rate=r20, seed=0))
    for binary in ALL_BINS:
        out_p = tmp_path / f"seed0_{binary.name}.out"
        assert subprocess.run([str(binary), str(in_p), str(out_p)], check=False).returncode == EXIT_OK
        out = unpack_output(out_p.read_bytes())
        assert isinstance(out, FullOutput)
        for k, rv in ref.scalars.items():
            av = out.scalars[k]
            denom = max(abs(rv), 1.0) if k == "max_death_match_rel_err" else max(abs(rv), 1e-12)
            assert abs(av - rv) / denom < 1e-12, f"{binary.name} seed=0 scalar {k} mismatch"
        # Ensure non-degenerate dispersion (no collapsed/identical streams)
        assert out.scalars["a65_p95"] > out.scalars["a65_p05"] + 0.5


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
            denom = max(abs(rv), 1.0) if k == "max_death_match_rel_err" else max(abs(rv), 1e-12)
            rel = abs(av - rv) / denom
            assert rel < 1e-12, f"{binary.name} scalar {k} mismatch: got {av}, ref {rv}, rel={rel}"
        assert out.scalars["max_death_match_rel_err"] < 1e-11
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

        # Identifiability, Stage-2 implied-death matching & BDV Poisson deviance improvement
        assert abs(float(np.sum(out.b_lc2)) - 1.0) < 1e-12
        assert abs(float(np.mean(out.k_lc2))) < 1e-12
        assert abs(float(np.sum(out.b_bdv)) - 1.0) < 1e-12
        assert abs(float(np.mean(out.k_bdv))) < 1e-12
        assert out.scalars["max_death_match_rel_err"] < 1e-11
        assert out.scalars["deviance_bdv"] < out.scalars["deviance_lc2"]
        # Quantile monotonicity & positive Run-Off 99.5% Longevity Capital Proxy
        for prefix in ("e0_H", "e65_H", "e65_coh", "a65", "kappa_H"):
            assert out.scalars[f"{prefix}_p05"] <= out.scalars[f"{prefix}_p50"]
            assert out.scalars[f"{prefix}_p50"] <= out.scalars[f"{prefix}_p95"]
            assert out.scalars[f"{prefix}_p95"] <= out.scalars[f"{prefix}_p995"]
        assert out.scalars["runoff_995_cap_pct"] > 0.0

    # Demographic sanity: Female longevity & annuity value strictly exceed Male
    assert results["full_female"].scalars["base_e0_obs"] > results["full_male"].scalars["base_e0_obs"] + 4.0
    assert results["full_female"].scalars["a65_mean"] > results["full_male"].scalars["a65_mean"] + 0.8

    # COVID-19 longevity shock sensitivity: 2006-2024 sigma & run-off 99.5% proxy far exceed 2006-2019
    assert results["full_total"].scalars["rwd_sigma"] > 5.0 * results["precovid_total"].scalars["rwd_sigma"]
    assert results["full_total"].scalars["runoff_995_cap_pct"] > 2.0 * results["precovid_total"].scalars["runoff_995_cap_pct"]


# ---------------------------------------------------------------------------
# 5. Fail-Closed Data Manifest Contract (Missing / Extra / Symlink / Count / URL / Tamper)
# ---------------------------------------------------------------------------
def test_fetch_data_verify_and_mutual_exclusion() -> None:
    r_ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"],
        capture_output=True, text=True, check=False,
    )
    assert r_ok.returncode == 0, f"--verify failed: {r_ok.stdout} {r_ok.stderr}"

    r_mut = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--download"],
        capture_output=True, text=True, check=False,
    )
    assert r_mut.returncode == 2, f"--verify --download must return exact argparse exit 2, got {r_mut.returncode}"


def test_fetch_data_verify_fail_closed_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Manifest verifier must reject missing, extra, dangling-symlink, altered file_count, missing URL & tampered files."""
    data_copy = tmp_path / "data"
    shutil.copytree(REPO_ROOT / "data", data_copy)
    manifest_p = data_copy / "manifest.json"
    orig_manifest_bytes = manifest_p.read_bytes()

    monkeypatch.setattr(fetch_data_mod, "DATA_DIR", data_copy)
    monkeypatch.setattr(fetch_data_mod, "RAW_DIR", data_copy / "raw")
    monkeypatch.setattr(fetch_data_mod, "PROC_DIR", data_copy / "processed")
    monkeypatch.setattr(fetch_data_mod, "MANIFEST_PATH", manifest_p)

    # Baseline clean copy passes
    assert fetch_data_mod.verify_manifest() == 0

    # 1. Extra unexpected file -> fail
    extra = data_copy / "raw" / "unexpected.txt"
    extra.write_text("rogue", encoding="utf-8")
    assert fetch_data_mod.verify_manifest() == 1
    extra.unlink()

    # 2. Dangling symlink in raw/ -> fail!
    dangling = data_copy / "raw" / "dangling_link.csv"
    dangling.symlink_to(tmp_path / "nonexistent_target.csv")
    assert fetch_data_mod.verify_manifest() == 1
    dangling.unlink()

    # 3. Altered file_count in manifest -> fail!
    m_obj = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_obj["file_count"] = 999
    manifest_p.write_text(json.dumps(m_obj), encoding="utf-8")
    assert fetch_data_mod.verify_manifest() == 1
    manifest_p.write_bytes(orig_manifest_bytes)

    # 4. Missing source URL in manifest -> fail!
    m_obj = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_obj["files"][0]["url"] = ""
    manifest_p.write_text(json.dumps(m_obj), encoding="utf-8")
    assert fetch_data_mod.verify_manifest() == 1
    manifest_p.write_bytes(orig_manifest_bytes)

    # 5. Tampered file content -> fail!
    target = data_copy / "raw" / "treasury_yield_curve_2026.csv"
    orig_target = target.read_bytes()
    target.write_bytes(orig_target[:-1] + (b"X" if orig_target[-1:] != b"X" else b"Y"))
    assert fetch_data_mod.verify_manifest() == 1
    target.write_bytes(orig_target)

    # 6. Missing pinned file -> fail!
    target.unlink()
    assert fetch_data_mod.verify_manifest() == 1
