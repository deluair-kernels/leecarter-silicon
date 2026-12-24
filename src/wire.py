"""Binary wire protocol (LCRT v1) for leecarter-silicon.

Shared by the raw ARM64+NEON Mach-O binary (dist/leecarter_arm64),
the fair C baselines (c_baseline/leecarter_c, c_baseline/leecarter_c_simd),
and the Python/NumPy reference implementation.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAGIC_IN = b"LCRTIN01"
MAGIC_OUT = b"LCRTOUT1"
WIRE_VERSION = 1

MODE_FULL = 0
MODE_MATH_PROBE = 1
MODE_HOT_PROBE = 99

HEADER_FMT = "<8sIIIIIIII d Q Q"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

OUT_HEADER_FMT = "<8sIIIIIIQQQQ"
OUT_HEADER_SIZE = struct.calcsize(OUT_HEADER_FMT)
assert OUT_HEADER_SIZE == 64

NUM_SCALARS = 48

# Exact documented exit codes (must match dist/leecarter_arm64 and c_baseline/*.c)
EXIT_OK = 0
EXIT_BAD_ARGC = 2
EXIT_INPUT_IO = 3
EXIT_OUTPUT_IO = 4
EXIT_ALIAS = 12
EXIT_BAD_HEADER = 20
EXIT_BAD_DIMS = 21
EXIT_BAD_DOMAIN = 22
EXIT_NONFINITE_OUTPUT = 25

SCALAR_NAMES = [
    "svd_sigma1",
    "svd_r2",
    "deviance_lc2",
    "deviance_bdv",
    "rwd_mu",
    "rwd_sigma",
    "rwd_se_mu",
    "base_e0_obs",
    "base_e65_obs",
    "base_e0_fit",
    "base_e65_fit",
    "base_a65_static",
    "e0_H_mean",
    "e0_H_p05",
    "e0_H_p50",
    "e0_H_p95",
    "e0_H_p995",
    "e65_H_mean",
    "e65_H_p05",
    "e65_H_p50",
    "e65_H_p95",
    "e65_H_p995",
    "e65_coh_mean",
    "e65_coh_p05",
    "e65_coh_p50",
    "e65_coh_p95",
    "e65_coh_p995",
    "a65_mean",
    "a65_p05",
    "a65_p50",
    "a65_p95",
    "a65_p995",
    "runoff_995_cap_abs",
    "runoff_995_cap_pct",
    "kappa_H_mean",
    "kappa_H_p05",
    "kappa_H_p50",
    "kappa_H_p95",
    "kappa_H_p995",
    "max_death_match_rel_err",
]


@dataclass
class FullOutput:
    A: int
    T: int
    H: int
    M: int
    ticks_total: int
    cntfrq: int
    ticks_bdv: int
    ticks_mc: int
    scalars: dict[str, float]
    a_lc2: np.ndarray
    b_lc2: np.ndarray
    k_svd: np.ndarray
    k_lc2: np.ndarray
    a_bdv: np.ndarray
    b_bdv: np.ndarray
    k_bdv: np.ndarray
    k_proj_mean: np.ndarray
    k_proj_std: np.ndarray

    @property
    def elapsed_ms(self) -> float:
        return (self.ticks_total / self.cntfrq) * 1000.0 if self.cntfrq > 0 else 0.0

    @property
    def bdv_ms(self) -> float:
        return (self.ticks_bdv / self.cntfrq) * 1000.0 if self.cntfrq > 0 else 0.0

    @property
    def mc_ms(self) -> float:
        return (self.ticks_mc / self.cntfrq) * 1000.0 if self.cntfrq > 0 else 0.0


@dataclass
class ProbeOutput:
    N: int
    ticks_total: int
    cntfrq: int
    ln_out: np.ndarray
    exp_out: np.ndarray
    cos_out: np.ndarray
    sin_out: np.ndarray


def pack_full_input(
    D: np.ndarray,
    E: np.ndarray,
    H: int = 40,
    x_ann: int = 65,
    M: int = 100_000,
    n_bdv_iter: int = 80,
    discount_rate: float = 0.0545,
    seed: int = 0x9E3779B97F4A7C15,
) -> bytes:
    D_arr = np.ascontiguousarray(D, dtype="<f8")
    E_arr = np.ascontiguousarray(E, dtype="<f8")
    if D_arr.ndim != 2 or E_arr.shape != D_arr.shape:
        raise ValueError(f"D and E must be 2D arrays of matching shape; got {D_arr.shape} vs {E_arr.shape}")
    A, T = D_arr.shape
    hdr = struct.pack(
        HEADER_FMT,
        MAGIC_IN,
        WIRE_VERSION,
        MODE_FULL,
        A,
        T,
        H,
        x_ann,
        M,
        n_bdv_iter,
        float(discount_rate),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        0,
    )
    return hdr + D_arr.tobytes() + E_arr.tobytes()


def pack_math_probe_input(
    ln_in: np.ndarray,
    exp_in: np.ndarray,
    trig_in: np.ndarray,
    *,
    mode: int = MODE_MATH_PROBE,
) -> bytes:
    a_ln = np.ascontiguousarray(ln_in, dtype="<f8").ravel()
    a_exp = np.ascontiguousarray(exp_in, dtype="<f8").ravel()
    a_trig = np.ascontiguousarray(trig_in, dtype="<f8").ravel()
    N = len(a_ln)
    if len(a_exp) != N or len(a_trig) != N:
        raise ValueError("Probe input arrays must have identical length")
    if mode not in (MODE_MATH_PROBE, MODE_HOT_PROBE):
        raise ValueError(f"Unsupported probe mode: {mode}")
    hdr = struct.pack(
        HEADER_FMT,
        MAGIC_IN,
        WIRE_VERSION,
        mode,
        N,
        0,
        0,
        0,
        0,
        0,
        0.0,
        0,
        0,
    )
    return hdr + a_ln.tobytes() + a_exp.tobytes() + a_trig.tobytes()


def unpack_output(raw: bytes) -> FullOutput | ProbeOutput:
    if len(raw) < OUT_HEADER_SIZE:
        raise ValueError(f"Output too short: {len(raw)} bytes")
    magic, ver, mode, A, T, H, M, ticks_total, cntfrq, ticks_bdv, ticks_mc = struct.unpack(
        OUT_HEADER_FMT, raw[:OUT_HEADER_SIZE]
    )
    if magic != MAGIC_OUT or ver != WIRE_VERSION:
        raise ValueError(f"Bad output header: magic={magic!r}, version={ver}")

    if mode in (MODE_MATH_PROBE, MODE_HOT_PROBE):
        N = A
        expected = OUT_HEADER_SIZE + 32 * N
        if len(raw) != expected:
            raise ValueError(f"Probe output size mismatch: expected {expected}, got {len(raw)}")
        arr = np.frombuffer(raw, dtype="<f8", offset=OUT_HEADER_SIZE)
        return ProbeOutput(
            N=N,
            ticks_total=ticks_total,
            cntfrq=cntfrq,
            ln_out=arr[0:N].copy(),
            exp_out=arr[N : 2 * N].copy(),
            cos_out=arr[2 * N : 3 * N].copy(),
            sin_out=arr[3 * N : 4 * N].copy(),
        )

    if mode != MODE_FULL:
        raise ValueError(f"Unknown output mode: {mode}")

    n_floats = NUM_SCALARS + 4 * A + 3 * T + 2 * H
    expected = OUT_HEADER_SIZE + 8 * n_floats
    if len(raw) != expected:
        raise ValueError(f"Full output size mismatch: expected {expected}, got {len(raw)}")

    arr = np.frombuffer(raw, dtype="<f8", offset=OUT_HEADER_SIZE)
    sc_vec = arr[:NUM_SCALARS]
    scalars = {name: float(sc_vec[i]) for i, name in enumerate(SCALAR_NAMES)}

    off = NUM_SCALARS
    a_lc2 = arr[off : off + A].copy(); off += A
    b_lc2 = arr[off : off + A].copy(); off += A
    k_svd = arr[off : off + T].copy(); off += T
    k_lc2 = arr[off : off + T].copy(); off += T
    a_bdv = arr[off : off + A].copy(); off += A
    b_bdv = arr[off : off + A].copy(); off += A
    k_bdv = arr[off : off + T].copy(); off += T
    k_proj_mean = arr[off : off + H].copy(); off += H
    k_proj_std = arr[off : off + H].copy(); off += H

    return FullOutput(
        A=A,
        T=T,
        H=H,
        M=M,
        ticks_total=ticks_total,
        cntfrq=cntfrq,
        ticks_bdv=ticks_bdv,
        ticks_mc=ticks_mc,
        scalars=scalars,
        a_lc2=a_lc2,
        b_lc2=b_lc2,
        k_svd=k_svd,
        k_lc2=k_lc2,
        a_bdv=a_bdv,
        b_bdv=b_bdv,
        k_bdv=k_bdv,
        k_proj_mean=k_proj_mean,
        k_proj_std=k_proj_std,
    )


def write_bytes(path: Path, data: bytes) -> None:
    path.write_bytes(data)


def read_output(path: Path) -> FullOutput | ProbeOutput:
    return unpack_output(path.read_bytes())


def full_output_to_dict(out: FullOutput) -> dict[str, Any]:
    return {
        "dims": {"A": out.A, "T": out.T, "H": out.H, "M": out.M},
        "timing": {
            "ticks_total": out.ticks_total,
            "ticks_bdv": out.ticks_bdv,
            "ticks_mc": out.ticks_mc,
            "cntfrq": out.cntfrq,
            "elapsed_ms": out.elapsed_ms,
            "bdv_ms": out.bdv_ms,
            "mc_ms": out.mc_ms,
        },
        "scalars": out.scalars,
        "a_lc2": out.a_lc2.tolist(),
        "b_lc2": out.b_lc2.tolist(),
        "k_svd": out.k_svd.tolist(),
        "k_lc2": out.k_lc2.tolist(),
        "a_bdv": out.a_bdv.tolist(),
        "b_bdv": out.b_bdv.tolist(),
        "k_bdv": out.k_bdv.tolist(),
        "k_proj_mean": out.k_proj_mean.tolist(),
        "k_proj_std": out.k_proj_std.tolist(),
    }
