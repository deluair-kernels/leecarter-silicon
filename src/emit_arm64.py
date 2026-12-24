#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O binary emitter for leecarter-silicon.

Emits dist/leecarter_arm64 (<= 65,536 bytes, zero libc/libm imports, empty nm -u,
empty otool -L, ad-hoc codesigned) implementing:
  - Mode 0: Lee-Carter (1992) Rank-1 SVD + Stage-2 Death-Count Newton-Raphson
            + Brouhns-Denuit-Vermunt (2002) Poisson Bilinear MLE
            + Random-Walk-with-Drift (with drift parameter uncertainty)
            + 8-path L1-streaming NEON Monte Carlo longevity & life-annuity fan
            + Run-Off 99.5% Longevity Capital Proxy
  - Mode 1: Direct Math Probe auditing _ln_2d, _exp_2d, and _cos_sin_2d in ULP
  - Mode 99: Production Hot-Loop Math Probe auditing _ln_8d, _exp_8d_sub, and _cos_sin_8d
"""

from __future__ import annotations

import math
import os
import stat
import struct
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_PATH = REPO_ROOT / "dist" / "leecarter_arm64"

# macOS ARM64 syscalls (x16 = num, svc #0x80, carry flag set on error)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0x0000
O_WRONLY_CREAT = 0x0201  # O_WRONLY | O_CREAT (NO O_TRUNC - TOCTOU-safe!)
PROT_RW = 0x3
MAP_PRIVATE_ANON = 0x1002
EINTR = 4

# Exact exit codes matching src/wire.py and c_baseline/*.c
EXIT_OK = 0
EXIT_BAD_ARGC = 2
EXIT_INPUT_IO = 3
EXIT_OUTPUT_IO = 4
EXIT_ALIAS = 12
EXIT_BAD_HEADER = 20
EXIT_BAD_DIMS = 21
EXIT_BAD_DOMAIN = 22
EXIT_NONFINITE_OUTPUT = 25

# Exact 106-bit ln(2), 159-bit pi/2, and degree-11 minimax exp(r) coefficients (<= 2 ULP)
LN2_HI = 0x3FE62E42FEFA39EF
LN2_LO = 0x3C7ABC9E3B39803F
INV_LN2 = struct.unpack("<Q", struct.pack("<d", 1.0 / math.log(2.0)))[0]
PI2_HI = 0x3FF921FB54442D18
PI2_MID = 0x3C91A62633145C07
PI2_LO = 0xB91F1976B7ED8FBC
INV_PI2 = struct.unpack("<Q", struct.pack("<d", 2.0 / math.pi))[0]
TWO_PI = struct.unpack("<Q", struct.pack("<d", 2.0 * math.pi))[0]

EXP_COEFFS = [
    0x3FE0000000000002,  # c2
    0x3FC5555555555559,  # c3
    0x3FA5555555553CE4,  # c4
    0x3F8111111110EEC4,  # c5
    0x3F56C16C178BA394,  # c6
    0x3F2A01A01B391122,  # c7
    0x3EFA019B850B88EE,  # c8
    0x3EC71DDEAF704026,  # c9
    0x3E9289272E8FAE0D,  # c10
    0x3E5AF80AC1F14964,  # c11
]


def f64_bits(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def _chk_gpr(r: int, *, allow_zr: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden Apple Silicon platform register x18")
    if 0 <= r <= 30:
        return r
    if allow_zr and r == 31:
        return 31
    raise ValueError(f"Invalid GPR register {r}")


def _chk_base(r: int) -> int:
    if r == 18:
        raise ValueError("Forbidden Apple Silicon platform register x18")
    if 0 <= r <= 31:
        return r
    raise ValueError(f"Invalid base register {r}")


def _chk_v(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid vector register v{v}")
    return v


SP = 31
XZR = 31
WZR = 31

COND = {
    "eq": 0, "ne": 1, "cs": 2, "hs": 2, "cc": 3, "lo": 3,
    "mi": 4, "pl": 5, "vs": 6, "vc": 7,
    "hi": 8, "ls": 9, "ge": 10, "lt": 11, "gt": 12, "le": 13, "al": 14,
}


class ConstPool:
    """16-byte-aligned constant pool for NEON 2D & scalar FP64/int64 constants."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.offsets: dict[str, int] = {}

    def add_u64_pair(self, name: str, lo: int, hi: int | None = None) -> int:
        if name in self.offsets:
            return self.offsets[name]
        if hi is None:
            hi = lo
        off = len(self.buf)
        self.buf.extend(struct.pack("<QQ", lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF))
        self.offsets[name] = off
        return off

    def add_f64_pair(self, name: str, val: float) -> int:
        b = f64_bits(val)
        return self.add_u64_pair(name, b, b)

    def off(self, name: str) -> int:
        return self.offsets[name]


class Asm:
    """Minimal, strictly checked ARM64 + NEON instruction assembler."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []  # (word_idx, kind, label, extra)

    def pc(self) -> int:
        return len(self.words) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = len(self.words)

    def emit(self, w: int) -> None:
        self.words.append(w & 0xFFFFFFFF)

    # --- Control flow ---
    def b(self, lbl: str) -> None:
        self.fixups.append((len(self.words), "b26", lbl, 0))
        self.emit(0x14000000)

    def bl(self, lbl: str) -> None:
        self.fixups.append((len(self.words), "b26", lbl, 0))
        self.emit(0x94000000)

    def b_cond(self, cc: str, lbl: str) -> None:
        self.fixups.append((len(self.words), "b19", lbl, COND[cc]))
        self.emit(0x54000000 | COND[cc])

    def cbz(self, rt: int, lbl: str, *, is64: bool = True) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        sf = 1 if is64 else 0
        self.fixups.append((len(self.words), "b19", lbl, rt))
        self.emit((sf << 31) | 0x34000000 | rt)

    def cbnz(self, rt: int, lbl: str, *, is64: bool = True) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        sf = 1 if is64 else 0
        self.fixups.append((len(self.words), "b19", lbl, rt))
        self.emit((sf << 31) | 0x35000000 | rt)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def adr(self, rd: int, lbl: str) -> None:
        rd = _chk_gpr(rd)
        self.fixups.append((len(self.words), "adr", lbl, rd))
        self.emit(0x10000000 | rd)

    def mrs_cntvct(self, rd: int) -> None:
        self.emit(0xD53BE040 | _chk_gpr(rd))

    def mrs_cntfrq(self, rd: int) -> None:
        self.emit(0xD53BE000 | _chk_gpr(rd))

    # --- Moves & Immediates ---
    def movz(self, rd: int, imm16: int, shift: int = 0, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        hw = shift // 16
        assert hw in (0, 1, 2, 3) and shift % 16 == 0
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x52800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        hw = shift // 16
        assert hw in (0, 1, 2, 3) and shift % 16 == 0
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x72800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        rd = _chk_gpr(rd)
        if val == 0:
            self.movz(rd, 0, 0)
            return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (val >> sh) & 0xFFFF
            if chunk != 0:
                if first:
                    self.movz(rd, chunk, sh)
                    first = False
                else:
                    self.movk(rd, chunk, sh)

    def mov_reg(self, rd: int, rm: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x2A0003E0 | (rm << 16) | rd)

    def mov_from_sp(self, rd: int) -> None:
        # ADD xD, SP, #0
        self.add_imm(rd, SP, 0)

    def mov_to_sp(self, rn: int) -> None:
        # ADD SP, xN, #0
        self.add_imm(SP, rn, 0)

    # --- Integer ALU ---
    def add_imm(self, rd: int, rn: int, imm12: int, *, shift12: bool = False, is64: bool = True) -> None:
        rd = _chk_base(rd)
        rn = _chk_base(rn)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x11000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int, *, shift12: bool = False, is64: bool = True) -> None:
        rd = _chk_base(rd)
        rn = _chk_base(rn)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x51000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def add_sp_big(self, delta: int) -> None:
        assert delta >= 0 and delta % 16 == 0
        hi = delta >> 12
        lo = delta & 0xFFF
        if hi:
            self.add_imm(SP, SP, hi, shift12=True)
        if lo:
            self.add_imm(SP, SP, lo)

    def sub_sp_big(self, delta: int) -> None:
        assert delta >= 0 and delta % 16 == 0
        hi = delta >> 12
        lo = delta & 0xFFF
        if hi:
            self.sub_imm(SP, SP, hi, shift12=True)
        if lo:
            self.sub_imm(SP, SP, lo)

    def cmp_imm(self, rn: int, imm12: int, *, is64: bool = True) -> None:
        rn = _chk_gpr(rn)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x71000000 | (imm12 << 10) | (rn << 5) | 31)

    def add_reg(self, rd: int, rn: int, rm: int, *, lsl: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0B000000 | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int, *, lsl: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x4B000000 | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd)

    def cmp_reg(self, rn: int, rm: int, *, is64: bool = True) -> None:
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x6B000000 | (rm << 16) | (rn << 5) | 31)

    def mul(self, rd: int, rn: int, rm: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd(self, rd: int, rn: int, rm: int, ra: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        ra = _chk_gpr(ra, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def udiv(self, rd: int, rn: int, rm: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1AC00800 | (rm << 16) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x2A000000 | (rm << 16) | (rn << 5) | rd)

    def eor_reg(self, rd: int, rn: int, rm: int, *, lsr: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        sh_type = 1 if lsr > 0 else 0  # 01 = LSR
        self.emit((sf << 31) | 0x4A000000 | (sh_type << 22) | (rm << 16) | ((lsr & 63) << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, shift: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        if is64:
            assert 0 <= shift <= 63
            self.emit(0xD340FC00 | (shift << 16) | (rn << 5) | rd)
        else:
            assert 0 <= shift <= 31
            self.emit(0x53007C00 | (shift << 16) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, shift: int, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        if is64:
            assert 1 <= shift <= 63
            immr = (64 - shift) & 63
            imms = 63 - shift
            self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)
        else:
            assert 1 <= shift <= 31
            immr = (32 - shift) & 31
            imms = 31 - shift
            self.emit(0x53000000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def csel(self, rd: int, rn: int, rm: int, cc: str, *, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1A800000 | (rm << 16) | (COND[cc] << 12) | (rn << 5) | rd)

    # --- Memory (GPR & FP64 & NEON Q) ---
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_base(rn)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        rn = _chk_base(rn)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_base(rn)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        rn = _chk_base(rn)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_x_idx(self, rt: int, rn: int, rm: int, *, lsl3: bool = True) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_base(rn)
        rm = _chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xF8606800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def str_x_idx(self, rt: int, rn: int, rm: int, *, lsl3: bool = True) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        rn = _chk_base(rn)
        rm = _chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xF8206800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        rt1 = _chk_gpr(rt1, allow_zr=True)
        rt2 = _chk_gpr(rt2, allow_zr=True)
        rn = _chk_base(rn)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        rt1 = _chk_gpr(rt1)
        rt2 = _chk_gpr(rt2)
        rn = _chk_base(rn)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def stp_x(self, rt1: int, rt2: int, rn: int, off: int = 0) -> None:
        rt1 = _chk_gpr(rt1, allow_zr=True)
        rt2 = _chk_gpr(rt2, allow_zr=True)
        rn = _chk_base(rn)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x(self, rt1: int, rt2: int, rn: int, off: int = 0) -> None:
        rt1 = _chk_gpr(rt1)
        rt2 = _chk_gpr(rt2)
        rn = _chk_base(rn)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_idx(self, vt: int, rn: int, rm: int, *, lsl3: bool = True) -> None:
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        rm = _chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xFC606800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def str_d_idx(self, vt: int, rn: int, rm: int, *, lsl3: bool = True) -> None:
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        rm = _chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xFC206800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldp_q(self, vt1: int, vt2: int, rn: int, off: int = 0) -> None:
        vt1 = _chk_v(vt1)
        vt2 = _chk_v(vt2)
        rn = _chk_base(rn)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q(self, vt1: int, vt2: int, rn: int, off: int = 0) -> None:
        vt1 = _chk_v(vt1)
        vt2 = _chk_v(vt2)
        rn = _chk_base(rn)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ld1r_2d(self, vt: int, rn: int) -> None:
        # LD1R {vT.2D}, [xN]
        vt = _chk_v(vt)
        rn = _chk_base(rn)
        self.emit(0x4D40CC00 | (rn << 5) | vt)

    # --- Scalar FP64 ---
    def fmov_dx(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_v(vd))

    def fmov_xd(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_chk_v(vn) << 5) | _chk_gpr(rd))

    def fmov_dd(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (_chk_v(vm) << 16) | (_chk_v(va) << 10) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F408000 | (_chk_v(vm) << 16) | (_chk_v(va) << 10) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_chk_v(vn) << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cc: str) -> None:
        self.emit(0x1E600C00 | (_chk_v(vm) << 16) | (COND[cc] << 12) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmin_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E605800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E604800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def scvtf_dx(self, vd: int, rn: int) -> None:
        self.emit(0x9E620000 | (_chk_gpr(rn) << 5) | _chk_v(vd))

    def ucvtf_dx(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_chk_gpr(rn) << 5) | _chk_v(vd))

    def fcvtzs_xd(self, rd: int, vn: int) -> None:
        self.emit(0x9E780000 | (_chk_v(vn) << 5) | _chk_gpr(rd))

    # --- 128-bit NEON 2D & 16B ---
    def mov_16b(self, vd: int, vn: int) -> None:
        # ORR vD.16B, vN.16B, vN.16B
        self.orr_16b(vd, vn, vn)

    def dup_2d_gpr(self, vd: int, rn: int) -> None:
        self.emit(0x4E080C00 | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_v(vd))

    def dup_2d_elem(self, vd: int, vn: int, idx: int = 0) -> None:
        assert idx in (0, 1)
        imm5 = (idx << 4) | 0x8
        self.emit(0x4E000400 | (imm5 << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def ins_d_gpr(self, vd: int, idx: int, rn: int) -> None:
        assert idx in (0, 1)
        imm5 = (idx << 4) | 0x8
        self.emit(0x4E001C00 | (imm5 << 16) | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_v(vd))

    def umov_d(self, rd: int, vn: int, idx: int = 0) -> None:
        assert idx in (0, 1)
        imm5 = (idx << 4) | 0x8
        self.emit(0x4E003C00 | (imm5 << 16) | (_chk_v(vn) << 5) | _chk_gpr(rd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        # vD = vD + vN * vM
        self.emit(0x4E60CC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        # vD = vD - vN * vM
        self.emit(0x4EE0CC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE1F800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def ucvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6E61D800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        # FADDP dD, vN.2D (horizontal sum of 2 lanes!)
        self.emit(0x7E70D800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def shl_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        assert 0 <= shift <= 63
        immh_immb = 64 + shift
        self.emit(0x4F005400 | (immh_immb << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def ushr_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 128 - shift
        self.emit(0x6F000400 | (immh_immb << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def sshr_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 128 - shift
        self.emit(0x4F000400 | (immh_immb << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        # vD = (vD & vN) | (~vD & vM)
        self.emit(0x6E601C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def cmtst_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def resolve(self, extra_labels: dict[str, int] | None = None) -> bytes:
        all_labels = dict(self.labels)
        if extra_labels:
            for k, byte_off in extra_labels.items():
                assert byte_off % 4 == 0
                all_labels[k] = byte_off // 4

        out = list(self.words)
        for idx, kind, lbl, extra in self.fixups:
            if lbl not in all_labels:
                raise KeyError(f"Undefined label: {lbl}")
            delta_words = all_labels[lbl] - idx
            if kind == "b26":
                assert -(1 << 25) <= delta_words < (1 << 25), f"b26 out of range for {lbl}"
                out[idx] |= delta_words & 0x03FFFFFF
            elif kind == "b19":
                assert -(1 << 18) <= delta_words < (1 << 18), f"b19 out of range for {lbl}"
                out[idx] |= (delta_words & 0x7FFFF) << 5
            elif kind == "adr":
                delta_bytes = delta_words * 4
                assert -(1 << 20) <= delta_bytes < (1 << 20), f"adr out of range for {lbl}"
                immlo = delta_bytes & 0x3
                immhi = (delta_bytes >> 2) & 0x7FFFF
                out[idx] |= (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup kind {kind}")
        return b"".join(struct.pack("<I", w) for w in out)


def build_const_pool() -> ConstPool:
    cp = ConstPool()
    # Core _exp_8d constants (first 16 slots so offsets are small and cache-line-aligned!)
    cp.add_u64_pair("inv_ln2", INV_LN2)
    cp.add_u64_pair("ln2_hi", LN2_HI)
    cp.add_u64_pair("ln2_lo", LN2_LO)
    cp.add_f64_pair("one", 1.0)
    for j, hx in enumerate(EXP_COEFFS, start=2):
        cp.add_u64_pair(f"exp_c{j}", hx)
    cp.add_u64_pair("bias_1023", 1023)
    cp.add_f64_pair("exp_lo", -746.0)
    cp.add_f64_pair("exp_hi", 715.0)

    # _ln_2d constants
    cp.add_u64_pair("min_norm_bits", 0x0010000000000000)
    cp.add_u64_pair("two_pow_54", 0x4350000000000000)
    cp.add_u64_pair("neg54_i64", (-54) & 0xFFFFFFFFFFFFFFFF)
    cp.add_u64_pair("mant_mask", 0x000FFFFFFFFFFFFF)
    cp.add_u64_pair("exp_zero_bits", 0x3FF0000000000000)
    cp.add_f64_pair("sqrt2", math.sqrt(2.0))
    cp.add_f64_pair("half", 0.5)
    cp.add_f64_pair("two", 2.0)
    cp.add_u64_pair("one_i64", 1)
    for d in (3, 5, 7, 9, 11, 13, 15, 17, 19):
        cp.add_f64_pair(f"ln_r{d}", 1.0 / d)

    # _cos_sin_2d constants
    cp.add_u64_pair("inv_pi2", INV_PI2)
    cp.add_u64_pair("pi2_hi", PI2_HI)
    cp.add_u64_pair("pi2_mid", PI2_MID)
    cp.add_u64_pair("pi2_lo", PI2_LO)
    cp.add_u64_pair("sign_bit", 0x8000000000000000)
    cp.add_u64_pair("bit0_i64", 1)
    cp.add_u64_pair("bit1_i64", 2)
    for k, sgn in [(3, -1), (5, 1), (7, -1), (9, 1), (11, -1), (13, 1), (15, -1), (17, 1)]:
        cp.add_f64_pair(f"sin_c{k}", sgn / math.factorial(k))
    for k, sgn in [(2, -1), (4, 1), (6, -1), (8, 1), (10, -1), (12, 1), (14, -1), (16, 1)]:
        cp.add_f64_pair(f"cos_c{k}", sgn / math.factorial(k))

    # PRNG & Box-Muller & Model constants
    cp.add_f64_pair("two_pow_neg53", 2.0**-53)
    cp.add_f64_pair("neg_two", -2.0)
    cp.add_u64_pair("two_pi", TWO_PI)
    cp.add_f64_pair("a_sep0", 0.1)
    cp.add_f64_pair("a_sep0_comp", 0.9)
    cp.add_f64_pair("tiny_1e30", 1e-30)
    cp.add_f64_pair("tol_1e12", 1e-12)
    cp.add_f64_pair("clip_50", 50.0)
    cp.add_f64_pair("clip_20", 20.0)
    cp.add_f64_pair("clip_2", 2.0)
    cp.add_f64_pair("clip_05", 0.5)
    cp.add_f64_pair("hundred", 100.0)
    cp.add_f64_pair("max_rate", 0.50)
    cp.add_f64_pair("trig_max", 1e7)
    cp.add_f64_pair("q05", 0.05)
    cp.add_f64_pair("q50", 0.50)
    cp.add_f64_pair("q95", 0.95)
    cp.add_f64_pair("q995", 0.995)
    return cp


def emit_pin_exp_consts(a: Asm, cp: ConstPool) -> None:
    """Pin 16 hot constants in v16..v31 (c10 and c11 load on entry to _exp_8d_sub)."""
    # v16=inv_ln2, v17=ln2_hi, v18=ln2_lo, v19=one, v20..v27=exp_c2..c9,
    # v28=bias_1023, v29=exp_lo (-746.0), v30=exp_hi (+715.0), v31=half (0.5)
    names = [
        "inv_ln2", "ln2_hi", "ln2_lo", "one",
        "exp_c2", "exp_c3", "exp_c4", "exp_c5",
        "exp_c6", "exp_c7", "exp_c8", "exp_c9",
        "bias_1023", "exp_lo", "exp_hi", "half",
    ]
    for idx, nm in enumerate(names):
        a.ldr_q(16 + idx, 28, cp.off(nm))


def emit_exp_8d_body(a: Asm, cp: ConstPool) -> None:
    """4-way interleaved (8 FP64 lanes) full-range split-k Even-Odd Horner exp: v0..v3 -> v0..v3.

    Assumes v16..v30 are pinned via emit_pin_exp_consts(). Clamps to [-746.0, +715.0]:
    - Preserves full IEEE-754 subnormal accuracy down to -745.13 (<= 2 ULP)
    - Underflows x <= -746.0 cleanly to +0.0
    - Overflows x > 709.782712893384 cleanly to +Inf (caught by 0x7FF guard -> exit 25)
    Uses 128B L1D scratch at [SP, #0..127]. Clobbers v4..v15. Preserves v16..v31 and GPRs.
    """
    # 1. Clamp v0..v3 to [-746.0, +715.0]
    for i in range(4):
        a.fmax_2d(i, i, 29)
    for i in range(4):
        a.fmin_2d(i, i, 30)

    # 2. Range reduction: kf = rint(x * inv_ln2) in v4..v7
    for i in range(4):
        a.fmul_2d(4 + i, i, 16)
    for i in range(4):
        a.frintn_2d(4 + i, 4 + i)
    for i in range(4):
        a.fmls_2d(i, 4 + i, 17)
    for i in range(4):
        a.fmls_2d(i, 4 + i, 18)

    # Save k_int (v4..v7) to [SP, #0..63] and r (v0..v3) to [SP, #64..127]
    for i in range(4):
        a.fcvtzs_2d(4 + i, 4 + i)
    a.stp_q(4, 5, SP, 0)
    a.stp_q(6, 7, SP, 32)
    a.stp_q(0, 1, SP, 64)
    a.stp_q(2, 3, SP, 96)

    # v4..v7 = r^2
    for i in range(4):
        a.fmul_2d(4 + i, i, i)

    # First step: pe = c8 + r2 * c10 (into v8..v11), po = c9 + r2 * c11 (into v12..v15)
    a.ldr_q(0, 28, cp.off("exp_c10"))
    a.ldr_q(1, 28, cp.off("exp_c11"))
    for i in range(4):
        a.mov_16b(8 + i, 26)
        a.mov_16b(12 + i, 27)
    for i in range(4):
        a.fmla_2d(8 + i, 4 + i, 0)
        a.fmla_2d(12 + i, 4 + i, 1)

    # Rotating-bank 8-FMA-in-flight Even-Odd Horner
    pe_bank = [8, 9, 10, 11]
    po_bank = [12, 13, 14, 15]
    free_bank = [0, 1, 2, 3]
    for ce, co in [(24, 25), (22, 23), (20, 21), (19, 19)]:
        for i in range(4):
            a.mov_16b(free_bank[i], ce)
        for i in range(4):
            a.fmla_2d(free_bank[i], 4 + i, pe_bank[i])
        for i in range(4):
            a.mov_16b(pe_bank[i], co)
        for i in range(4):
            a.fmla_2d(pe_bank[i], 4 + i, po_bank[i])
        new_free = po_bank
        po_bank = pe_bank
        pe_bank = free_bank
        free_bank = new_free

    # After 4 rounds: pe_bank == [0,1,2,3], po_bank == [8,9,10,11], free_bank == [12,13,14,15]
    assert pe_bank == [0, 1, 2, 3]
    a.ldp_q(free_bank[0], free_bank[1], SP, 64)
    a.ldp_q(free_bank[2], free_bank[3], SP, 96)
    for i in range(4):
        a.fmla_2d(pe_bank[i], free_bank[i], po_bank[i])  # v0..v3 = poly

    # Full-range split-k scaling: k1 = k >> 1, k2 = k - k1; (poly * 2^k1) * 2^k2 -> v0..v3
    a.ldp_q(4, 5, SP, 0)
    a.ldp_q(6, 7, SP, 32)
    for i in range(4):
        a.sshr_2d_imm(8 + i, 4 + i, 1)    # k1 = k >> 1
    for i in range(4):
        a.sub_2d(12 + i, 4 + i, 8 + i)    # k2 = k - k1
    for i in range(4):
        a.add_2d(8 + i, 8 + i, 28)        # k1 + 1023
    for i in range(4):
        a.add_2d(12 + i, 12 + i, 28)      # k2 + 1023
    for i in range(4):
        a.shl_2d_imm(8 + i, 8 + i, 52)    # s1 = 2^k1
    for i in range(4):
        a.shl_2d_imm(12 + i, 12 + i, 52)  # s2 = 2^k2
    for i in range(4):
        a.fmul_2d(i, i, 8 + i)
    for i in range(4):
        a.fmul_2d(i, i, 12 + i)


def emit_subroutines(a: Asm, cp: ConstPool) -> None:
    """Emit all core helper routines (syscalls, finiteness guard, math, quickselect, stats)."""

    # ------------------------------------------------------------------
    # _sys_read_all(x0=fd, x1=buf, x2=len) -> x0=0 on exact len, 1 on err
    # ------------------------------------------------------------------
    a.label("_sys_read_all")
    a.stp_x_pre(19, 20, SP, -32)
    a.stp_x(21, 30, SP, 16)
    a.mov_reg(19, 0)  # fd
    a.mov_reg(20, 1)  # ptr
    a.mov_reg(21, 2)  # rem
    a.label("_sra_loop")
    a.cbz(21, "_sra_ok")
    a.mov_reg(0, 19)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_READ)
    a.svc()
    a.b_cond("cc", "_sra_noerr")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "_sra_loop")
    a.b("_sra_err")
    a.label("_sra_noerr")
    a.cbz(0, "_sra_err")  # unexpected EOF
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("_sra_loop")
    a.label("_sra_ok")
    a.movz(0, 0)
    a.b("_sra_ret")
    a.label("_sra_err")
    a.movz(0, 1)
    a.label("_sra_ret")
    a.ldp_x(21, 30, SP, 16)
    a.ldp_x_post(19, 20, SP, 32)
    a.ret()

    # ------------------------------------------------------------------
    # _sys_write_all(x0=fd, x1=buf, x2=len) -> x0=0 on exact len, 1 on err
    # ------------------------------------------------------------------
    a.label("_sys_write_all")
    a.stp_x_pre(19, 20, SP, -32)
    a.stp_x(21, 30, SP, 16)
    a.mov_reg(19, 0)
    a.mov_reg(20, 1)
    a.mov_reg(21, 2)
    a.label("_swa_loop")
    a.cbz(21, "_swa_ok")
    a.mov_reg(0, 19)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_WRITE)
    a.svc()
    a.b_cond("cc", "_swa_noerr")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "_swa_loop")
    a.b("_swa_err")
    a.label("_swa_noerr")
    a.cbz(0, "_swa_err")
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("_swa_loop")
    a.label("_swa_ok")
    a.movz(0, 0)
    a.b("_swa_ret")
    a.label("_swa_err")
    a.movz(0, 1)
    a.label("_swa_ret")
    a.ldp_x(21, 30, SP, 16)
    a.ldp_x_post(19, 20, SP, 32)
    a.ret()

    # ------------------------------------------------------------------
    # _check_finite_buf(x0=ptr, x1=count) -> x0=1 if ANY NaN/Inf (0x7FF), 0 if all finite
    # ------------------------------------------------------------------
    a.label("_check_finite_buf")
    a.mov_imm64(2, 0x7FF0000000000000)
    a.movz(3, 0)
    a.label("_cfb_loop")
    a.cmp_reg(3, 1)
    a.b_cond("hs", "_cfb_ok")
    a.ldr_x_idx(4, 0, 3)
    a.and_reg(4, 4, 2)
    a.cmp_reg(4, 2)
    a.b_cond("eq", "_cfb_bad")
    a.add_imm(3, 3, 1)
    a.b("_cfb_loop")
    a.label("_cfb_ok")
    a.movz(0, 0)
    a.ret()
    a.label("_cfb_bad")
    a.movz(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # _check_pos_finite_buf(x0=ptr, x1=count) -> x0=1 if ANY NaN/Inf or <= 0, 0 if all >0 finite
    # ------------------------------------------------------------------
    a.label("_check_pos_finite_buf")
    a.mov_imm64(2, 0x7FF0000000000000)
    a.movz(3, 0)
    a.label("_cpfb_loop")
    a.cmp_reg(3, 1)
    a.b_cond("hs", "_cpfb_ok")
    a.ldr_x_idx(4, 0, 3)
    # If bit 63 is set (negative or -0.0) or value == 0 or exponent == 0x7FF -> bad!
    a.cbz(4, "_cpfb_bad")
    a.lsr_imm(5, 4, 63)
    a.cbnz(5, "_cpfb_bad")
    a.and_reg(5, 4, 2)
    a.cmp_reg(5, 2)
    a.b_cond("eq", "_cpfb_bad")
    a.add_imm(3, 3, 1)
    a.b("_cpfb_loop")
    a.label("_cpfb_ok")
    a.movz(0, 0)
    a.ret()
    a.label("_cpfb_bad")
    a.movz(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # _exp_2d(v0) -> v0  (2-wide NEON FP64, split-k, <= 2 ULP on [-745.13, +709.7827])
    # Clamps [-746.0, +715.0]: preserves subnormals to -745.13; overflows >709.7827 to +Inf.
    # Clobbers v1..v7, preserves v8..v31 and all GPRs!
    # ------------------------------------------------------------------
    a.label("_exp_2d")
    a.ldr_q(1, 28, cp.off("exp_lo"))
    a.ldr_q(2, 28, cp.off("exp_hi"))
    a.fmax_2d(0, 0, 1)
    a.fmin_2d(0, 0, 2)

    a.ldr_q(1, 28, cp.off("inv_ln2"))
    a.fmul_2d(2, 0, 1)
    a.frintn_2d(2, 2)  # kf
    a.ldr_q(1, 28, cp.off("ln2_hi"))
    a.fmls_2d(0, 2, 1)
    a.ldr_q(1, 28, cp.off("ln2_lo"))
    a.fmls_2d(0, 2, 1)  # v0 = r
    a.fcvtzs_2d(2, 2)   # v2 = k_int

    a.fmul_2d(1, 0, 0)  # v1 = r^2
    # Even-odd Horner: pe in v3, po in v4
    a.ldr_q(3, 28, cp.off("exp_c10"))
    a.ldr_q(4, 28, cp.off("exp_c11"))
    for ce, co in [
        ("exp_c8", "exp_c9"), ("exp_c6", "exp_c7"),
        ("exp_c4", "exp_c5"), ("exp_c2", "exp_c3"), ("one", "one"),
    ]:
        a.ldr_q(5, 28, cp.off(ce))
        a.ldr_q(6, 28, cp.off(co))
        a.fmla_2d(5, 1, 3)
        a.fmla_2d(6, 1, 4)
        a.mov_16b(3, 5)
        a.mov_16b(4, 6)
    a.fmla_2d(3, 0, 4)  # v3 = poly

    # Split-k scaling: k1 = k >> 1, k2 = k - k1
    a.ldr_q(7, 28, cp.off("bias_1023"))
    a.sshr_2d_imm(4, 2, 1)
    a.sub_2d(5, 2, 4)
    a.add_2d(4, 4, 7)
    a.add_2d(5, 5, 7)
    a.shl_2d_imm(4, 4, 52)
    a.shl_2d_imm(5, 5, 52)
    a.fmul_2d(0, 3, 4)
    a.fmul_2d(0, 0, 5)
    a.ret()

    # ------------------------------------------------------------------
    # _ln_2d(v0) -> v0  (2-wide NEON FP64, branchless 2^54 subnormal-safe, <= 2 ULP)
    # Clobbers v1..v7, preserves v8..v31 and all GPRs!
    # ------------------------------------------------------------------
    a.label("_ln_2d")
    # Branchless subnormal detection: is_sub = (min_norm > x)  [x > 0 guaranteed]
    a.ldr_q(1, 28, cp.off("min_norm_bits"))
    a.fcmgt_2d(2, 1, 0)  # v2 = mask all-1s if x < 2^-1022
    a.ldr_q(3, 28, cp.off("two_pow_54"))
    a.fmul_2d(4, 0, 3)   # v4 = x * 2^54
    a.mov_16b(5, 2)
    a.bsl_16b(5, 4, 0)   # v5 = x_norm
    a.ldr_q(3, 28, cp.off("neg54_i64"))
    a.and_16b(6, 2, 3)   # v6 = e_adj (-54 if subnormal else 0)

    # Extract exponent e = (bits >> 52) - 1023 + e_adj
    a.ushr_2d_imm(1, 5, 52)
    a.ldr_q(3, 28, cp.off("bias_1023"))
    a.sub_2d(1, 1, 3)
    a.add_2d(1, 1, 6)    # v1 = e (int64)

    # Extract mantissa m in [1, 2)
    a.ldr_q(3, 28, cp.off("mant_mask"))
    a.ldr_q(4, 28, cp.off("exp_zero_bits"))
    a.and_16b(5, 5, 3)
    a.orr_16b(5, 5, 4)   # v5 = m in [1, 2)

    # If m > sqrt(2): m *= 0.5, e += 1 (branchless!)
    a.ldr_q(3, 28, cp.off("sqrt2"))
    a.fcmgt_2d(2, 5, 3)  # mask if m > sqrt(2)
    a.ldr_q(4, 28, cp.off("half"))
    a.fmul_2d(6, 5, 4)   # m * 0.5
    a.mov_16b(7, 2)
    a.bsl_16b(7, 6, 5)   # v7 = m in [sqrt(2)/2, sqrt(2)]
    a.ldr_q(3, 28, cp.off("one_i64"))
    a.and_16b(2, 2, 3)
    a.add_2d(1, 1, 2)    # v1 = e adjusted
    a.scvtf_2d(1, 1)     # v1 = (double)e

    # u = (m - 1) / (m + 1), u2 = u * u
    a.ldr_q(3, 28, cp.off("one"))
    a.fsub_2d(4, 7, 3)
    a.fadd_2d(5, 7, 3)
    a.fdiv_2d(0, 4, 5)   # v0 = u
    a.fmul_2d(2, 0, 0)   # v2 = u^2

    # Horner: p = 1/19 -> 1/17 -> ... -> 1/3; ln(m) = fma((2*u)*u^2, p, 2*u) (<= 2 ULP incl. near 1.0!)
    a.ldr_q(4, 28, cp.off("ln_r19"))
    for d in (17, 15, 13, 11, 9, 7, 5, 3):
        a.ldr_q(5, 28, cp.off(f"ln_r{d}"))
        a.fmla_2d(5, 2, 4)
        a.mov_16b(4, 5)
    a.ldr_q(6, 28, cp.off("two"))
    a.fmul_2d(0, 0, 6)   # v0 = 2*u
    a.fmul_2d(2, 0, 2)   # v2 = 2*u * u^2
    a.fmla_2d(0, 2, 4)   # v0 = ln(m) = 2*u + (2*u*u^2)*p

    # ln(x) = fma(e, ln2_hi, fma(e, ln2_lo, ln(m)))
    a.ldr_q(3, 28, cp.off("ln2_lo"))
    a.fmla_2d(0, 1, 3)
    a.ldr_q(3, 28, cp.off("ln2_hi"))
    a.fmla_2d(0, 1, 3)
    a.ret()

    # ------------------------------------------------------------------
    # _cos_sin_2d(v0) -> (v0=cos, v1=sin) (2-wide NEON FP64, 3-part Cody-Waite, <= 1 ULP)
    # Clobbers v2..v7, preserves v8..v31 and all GPRs!
    # ------------------------------------------------------------------
    a.label("_cos_sin_2d")
    a.ldr_q(1, 28, cp.off("inv_pi2"))
    a.fmul_2d(2, 0, 1)
    a.frintn_2d(2, 2)  # qf
    a.ldr_q(1, 28, cp.off("pi2_hi"))
    a.fmls_2d(0, 2, 1)
    a.ldr_q(1, 28, cp.off("pi2_mid"))
    a.fmls_2d(0, 2, 1)
    a.ldr_q(1, 28, cp.off("pi2_lo"))
    a.fmls_2d(0, 2, 1)  # v0 = r
    a.fcvtzs_2d(2, 2)   # v2 = q_int

    a.fmul_2d(3, 0, 0)  # v3 = r^2

    # sin_r in v4: r + r*r^2 * P_sin(r^2)
    a.ldr_q(4, 28, cp.off("sin_c17"))
    for k in (15, 13, 11, 9, 7, 5, 3):
        a.ldr_q(5, 28, cp.off(f"sin_c{k}"))
        a.fmla_2d(5, 3, 4)
        a.mov_16b(4, 5)
    a.fmul_2d(5, 0, 3)  # r^3
    a.mov_16b(6, 0)
    a.fmla_2d(6, 5, 4)  # v6 = sin_r

    # cos_r in v7: 1 + r^2 * P_cos(r^2)
    a.ldr_q(4, 28, cp.off("cos_c16"))
    for k in (14, 12, 10, 8, 6, 4, 2):
        a.ldr_q(5, 28, cp.off(f"cos_c{k}"))
        a.fmla_2d(5, 3, 4)
        a.mov_16b(4, 5)
    a.ldr_q(7, 28, cp.off("one"))
    a.fmla_2d(7, 3, 4)  # v7 = cos_r

    # Quadrant reconstruction from v2 = q_int:
    # swap_mask = ((q & 1) != 0)
    a.ldr_q(3, 28, cp.off("bit0_i64"))
    a.cmtst_2d(4, 2, 3)  # all-1s if q&1 != 0
    # cos_raw = swap ? sin_r : cos_r
    a.mov_16b(0, 4)
    a.bsl_16b(0, 6, 7)
    # sin_raw = swap ? cos_r : sin_r
    a.mov_16b(1, 4)
    a.bsl_16b(1, 7, 6)

    # sin sign flip if (q & 2) != 0
    a.ldr_q(5, 28, cp.off("bit1_i64"))
    a.ldr_q(6, 28, cp.off("sign_bit"))
    a.cmtst_2d(4, 2, 5)
    a.and_16b(4, 4, 6)
    a.eor_16b(1, 1, 4)

    # cos sign flip if ((q + 1) & 2) != 0
    a.add_2d(2, 2, 3)
    a.cmtst_2d(4, 2, 5)
    a.and_16b(4, 4, 6)
    a.eor_16b(0, 0, 4)
    a.ret()

    # ------------------------------------------------------------------
    # _quickselect_range(x0=arr, x1=left, x2=right, x3=k) -> d0 = k-th smallest (in-place!)
    # Iterative Hoare partition with median-of-3 pivot on [left, right].
    # ------------------------------------------------------------------
    a.label("_quickselect")
    # Save args: x3=left, x4=right, x2=k (remap from x1=left, x2=right, x3=k!)
    a.mov_reg(4, 2)  # right
    a.mov_reg(2, 3)  # k
    a.mov_reg(3, 1)  # left
    a.label("_qs_outer")
    a.cmp_reg(3, 4)
    a.b_cond("hs", "_qs_done")

    # Guard 2-element subarray (right == left + 1) so left < mid < right are always 3 distinct indices!
    a.add_imm(5, 3, 1)
    a.cmp_reg(5, 4)
    a.b_cond("ne", "_qs_med3")
    a.ldr_d_idx(0, 0, 3)
    a.ldr_d_idx(1, 0, 4)
    a.fcmp_d(0, 1)
    a.b_cond("le", "_qs_done")
    a.str_d_idx(1, 0, 3)
    a.str_d_idx(0, 0, 4)
    a.b("_qs_done")

    a.label("_qs_med3")
    # mid = (left + right) >> 1 (strictly between left and right!)
    a.add_reg(5, 3, 4)
    a.lsr_imm(5, 5, 1)
    # Median of 3: arr[left], arr[mid], arr[right] -> place median at arr[mid], pivot in d0
    a.ldr_d_idx(0, 0, 3)
    a.ldr_d_idx(1, 0, 5)
    a.ldr_d_idx(2, 0, 4)
    a.fcmp_d(0, 1)
    a.b_cond("le", "_qs_m1")
    a.fmov_dd(3, 0); a.fmov_dd(0, 1); a.fmov_dd(1, 3)
    a.label("_qs_m1")
    a.fcmp_d(1, 2)
    a.b_cond("le", "_qs_m2")
    a.fmov_dd(3, 1); a.fmov_dd(1, 2); a.fmov_dd(2, 3)
    a.label("_qs_m2")
    a.fcmp_d(0, 1)
    a.b_cond("le", "_qs_m3")
    a.fmov_dd(3, 0); a.fmov_dd(0, 1); a.fmov_dd(1, 3)
    a.label("_qs_m3")
    a.str_d_idx(0, 0, 3)
    a.str_d_idx(1, 0, 5)
    a.str_d_idx(2, 0, 4)
    a.fmov_dd(0, 1)  # pivot in d0

    # Hoare partition: i = left, j = right (NaN-safe: b.pl exits on >= OR unordered NaN!)
    a.mov_reg(6, 3)
    a.mov_reg(7, 4)
    a.label("_qs_part")
    a.label("_qs_inc_i")
    a.ldr_d_idx(1, 0, 6)
    a.fcmp_d(1, 0)
    a.b_cond("pl", "_qs_dec_j")
    a.add_imm(6, 6, 1)
    a.b("_qs_inc_i")
    a.label("_qs_dec_j")
    a.ldr_d_idx(2, 0, 7)
    a.fcmp_d(2, 0)
    a.b_cond("le", "_qs_cmp_ij")
    a.sub_imm(7, 7, 1)
    a.b("_qs_dec_j")
    a.label("_qs_cmp_ij")
    a.cmp_reg(6, 7)
    a.b_cond("hi", "_qs_part_done")
    a.str_d_idx(2, 0, 6)
    a.str_d_idx(1, 0, 7)
    a.add_imm(6, 6, 1)
    a.cbz(7, "_qs_part_done")
    a.sub_imm(7, 7, 1)
    a.b("_qs_part")

    a.label("_qs_part_done")
    a.cmp_reg(2, 7)
    a.b_cond("hi", "_qs_chk_right")
    a.mov_reg(4, 7)
    a.b("_qs_outer")
    a.label("_qs_chk_right")
    a.cmp_reg(2, 6)
    a.b_cond("lo", "_qs_done")
    a.mov_reg(3, 6)
    a.b("_qs_outer")

    a.label("_qs_done")
    a.ldr_d_idx(0, 0, 2)
    a.ret()

    # ------------------------------------------------------------------
    # _compute_fan_stats(x0=arr, x1=M, x2=out_5_ptr)
    # Writes [mean, p05, p50, p95, p995] using incremental Quickselect ranges!
    # ------------------------------------------------------------------
    a.label("_compute_fan_stats")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 30, SP, 32)
    a.mov_reg(19, 0)  # arr
    a.mov_reg(20, 1)  # M
    a.mov_reg(21, 2)  # out_5_ptr

    # Vectorized mean using 4 NEON FP64 accumulators (v0..v3)
    a.dup_2d_gpr(0, XZR)
    a.dup_2d_gpr(1, XZR)
    a.dup_2d_gpr(2, XZR)
    a.dup_2d_gpr(3, XZR)
    a.movz(3, 0)
    a.sub_imm(4, 20, 8)
    a.cmp_imm(20, 8)
    a.b_cond("lo", "_cfs_tail")
    a.label("_cfs_vloop")
    a.add_reg(5, 19, 3, lsl=3)
    a.ldp_q(4, 5, 5, 0)
    a.ldp_q(6, 7, 5, 32)
    a.fadd_2d(0, 0, 4)
    a.fadd_2d(1, 1, 5)
    a.fadd_2d(2, 2, 6)
    a.fadd_2d(3, 3, 7)
    a.add_imm(3, 3, 8)
    a.cmp_reg(3, 4)
    a.b_cond("ls", "_cfs_vloop")
    a.fadd_2d(0, 0, 1)
    a.fadd_2d(2, 2, 3)
    a.fadd_2d(0, 0, 2)
    a.faddp_d(0, 0)
    a.label("_cfs_tail")
    a.cmp_reg(3, 20)
    a.b_cond("hs", "_cfs_mean_done")
    a.ldr_d_idx(4, 19, 3)
    a.fadd_d(0, 0, 4)
    a.add_imm(3, 3, 1)
    a.b("_cfs_tail")
    a.label("_cfs_mean_done")
    a.ucvtf_dx(1, 20)
    a.fdiv_d(0, 0, 1)
    a.str_d(0, 21, 0)

    # Incremental Quickselect across sorted quantile indices (p05 -> p50 -> p95 -> p995)!
    # x22 = current left bound (starts at 0), x23 = M - 1
    a.movz(22, 0)
    a.sub_imm(23, 20, 1)
    for slot, qname in [(1, "q05"), (2, "q50"), (3, "q95"), (4, "q995")]:
        a.ucvtf_dx(0, 23)
        a.ldr_d(1, 28, cp.off(qname))
        a.fmul_d(0, 0, 1)
        a.fcvtzs_xd(3, 0)  # k
        # Guard left <= k (possible when M is tiny and two quantile indices coincide!)
        a.cmp_reg(22, 3)
        a.csel(1, 22, 3, "ls")  # left = min(x22, k)
        a.mov_reg(22, 3)        # next left = k (arr[k] is in exact sorted place!)
        a.mov_reg(0, 19)
        a.mov_reg(2, 23)        # right = M - 1
        a.bl("_quickselect")
        a.str_d(0, 21, slot * 8)

    a.ldp_x(23, 30, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 48)
    a.ret()

    # ------------------------------------------------------------------
    # _exp_8d_sub(v0..v3) -> v0..v3  (Production 4-way full-range split-k exp)
    # Shared by Mode 0 Monte Carlo hot loops AND Mode 99 hot-loop ULP probe!
    # Assumes v16..v31 pinned via emit_pin_exp_consts(). Preserves v16..v31 & GPRs.
    # ------------------------------------------------------------------
    a.label("_exp_8d_sub")
    a.sub_imm(SP, SP, 128)
    emit_exp_8d_body(a, cp)
    a.add_imm(SP, SP, 128)
    a.ret()

    # ------------------------------------------------------------------
    # _ln_8d(v0..v3) -> v0..v3  (Production 4-way branchless 2^54 subnormal-safe ln, <= 2 ULP)
    # Shared by _boxmuller_8d AND Mode 99 hot-loop ULP probe!
    # Assumes v17=ln2_hi, v18=ln2_lo, v19=1.0, v28=1023, v31=0.5. Preserves v16..v31 & GPRs.
    # ------------------------------------------------------------------
    a.label("_ln_8d")
    a.sub_imm(SP, SP, 64)
    # 1. Branchless 2^54 subnormal scaling: is_sub = (min_norm > x)
    a.ldr_q(12, 28, cp.off("min_norm_bits"))
    a.ldr_q(13, 28, cp.off("two_pow_54"))
    a.ldr_q(14, 28, cp.off("neg54_i64"))
    for i in range(4):
        a.fcmgt_2d(8 + i, 12, i)         # v8+i = mask if x < 2^-1022
        a.fmul_2d(4 + i, i, 13)          # v4+i = x * 2^54
        a.mov_16b(15, 8 + i)
        a.bsl_16b(15, 4 + i, i)
        a.mov_16b(i, 15)                 # v0..v3 = x_norm
        a.and_16b(8 + i, 8 + i, 14)      # v8..v11 = e_adj (-54 or 0)

    # 2. Extract exponent e into v4..v7, mantissa m in [1, 2) into v0..v3
    a.ldr_q(12, 28, cp.off("mant_mask"))
    a.ldr_q(13, 28, cp.off("exp_zero_bits"))
    for i in range(4):
        a.ushr_2d_imm(4 + i, i, 52)
        a.sub_2d(4 + i, 4 + i, 28)       # v28 == bias_1023
        a.add_2d(4 + i, 4 + i, 8 + i)    # + e_adj
        a.and_16b(i, i, 12)
        a.orr_16b(i, i, 13)

    # 3. If m > sqrt(2): m *= 0.5, e += 1 (v31 == 0.5)
    a.ldr_q(12, 28, cp.off("sqrt2"))
    a.ldr_q(13, 28, cp.off("one_i64"))
    for i in range(4):
        a.fcmgt_2d(8 + i, i, 12)
        a.fmul_2d(14, i, 31)
        a.mov_16b(15, 8 + i)
        a.bsl_16b(15, 14, i)
        a.mov_16b(i, 15)
        a.and_16b(8 + i, 8 + i, 13)
        a.add_2d(4 + i, 4 + i, 8 + i)
        a.scvtf_2d(4 + i, 4 + i)         # (double)e in v4..v7

    # 4. u = (m - 1)/(m + 1) in v0..v3, u^2 in v8..v11
    for i in range(4):
        a.fsub_2d(12, i, 19)
        a.fadd_2d(13, i, 19)
        a.fdiv_2d(i, 12, 13)
        a.fmul_2d(8 + i, i, i)

    # Save e to [SP, #0..63]; 4-way Horner p = 1/19 -> ... -> 1/3
    a.stp_q(4, 5, SP, 0)
    a.stp_q(6, 7, SP, 32)
    a.ldr_q(12, 28, cp.off("ln_r19"))
    a.mov_16b(13, 12); a.mov_16b(14, 12); a.mov_16b(15, 12)
    p_bank = [12, 13, 14, 15]
    t_bank = [4, 5, 6, 7]
    for d in (17, 15, 13, 11, 9, 7, 5, 3):
        a.ldr_q(t_bank[0], 28, cp.off(f"ln_r{d}"))
        for i in (1, 2, 3):
            a.mov_16b(t_bank[i], t_bank[0])
        for i in range(4):
            a.fmla_2d(t_bank[i], 8 + i, p_bank[i])
        p_bank, t_bank = t_bank, p_bank

    # ln_m = fma((2*u)*u^2, p, 2*u) -> <= 2 ULP everywhere (incl. near 1.0!)
    a.ldr_q(4, 28, cp.off("two"))
    for i in range(4):
        a.fmul_2d(i, i, 4)               # 2*u
        a.fmul_2d(8 + i, i, 8 + i)       # 2*u * u^2
        a.fmla_2d(i, 8 + i, p_bank[i])   # ln(m)

    # Reload e into v4..v7; ln(x) = fma(e, ln2_hi, fma(e, ln2_lo, ln_m))
    a.ldp_q(4, 5, SP, 0)
    a.ldp_q(6, 7, SP, 32)
    for i in range(4):
        a.fmla_2d(i, 4 + i, 18)
    for i in range(4):
        a.fmla_2d(i, 4 + i, 17)
    a.add_imm(SP, SP, 64)
    a.ret()

    # ------------------------------------------------------------------
    # _cos_sin_8d(v0..v3) -> (cos in v8..v11, sin in v0..v3)
    # Shared by _boxmuller_8d AND Mode 99 hot-loop ULP probe!
    # Assumes v19 == 1.0. Uses 128B stack. Preserves v16..v31 & GPRs.
    # ------------------------------------------------------------------
    a.label("_cos_sin_8d")
    a.sub_imm(SP, SP, 128)
    a.ldr_q(8, 28, cp.off("inv_pi2"))
    a.ldr_q(9, 28, cp.off("pi2_hi"))
    a.ldr_q(10, 28, cp.off("pi2_mid"))
    a.ldr_q(11, 28, cp.off("pi2_lo"))
    for i in range(4):
        a.fmul_2d(4 + i, i, 8)
    for i in range(4):
        a.frintn_2d(4 + i, 4 + i)
    for i in range(4):
        a.fmls_2d(i, 4 + i, 9)
    for i in range(4):
        a.fmls_2d(i, 4 + i, 10)
    for i in range(4):
        a.fmls_2d(i, 4 + i, 11)          # v0..v3 = r
    for i in range(4):
        a.fcvtzs_2d(4 + i, 4 + i)        # v4..v7 = q_int
    a.stp_q(4, 5, SP, 0)
    a.stp_q(6, 7, SP, 32)                # save q_int

    for i in range(4):
        a.fmul_2d(4 + i, i, i)           # v4..v7 = r^2

    # 4-way sin_r -> v0..v3
    a.ldr_q(8, 28, cp.off("sin_c17"))
    a.mov_16b(9, 8); a.mov_16b(10, 8); a.mov_16b(11, 8)
    sb = [8, 9, 10, 11]; tb = [12, 13, 14, 15]
    for k in (15, 13, 11, 9, 7, 5, 3):
        a.ldr_q(tb[0], 28, cp.off(f"sin_c{k}"))
        for i in (1, 2, 3):
            a.mov_16b(tb[i], tb[0])
        for i in range(4):
            a.fmla_2d(tb[i], 4 + i, sb[i])
        sb, tb = tb, sb
    for i in range(4):
        a.fmul_2d(tb[i], i, 4 + i)       # r^3
    for i in range(4):
        a.fmla_2d(i, tb[i], sb[i])       # v0..v3 = sin_r

    # 4-way cos_r -> v8..v11 (v0..v3 untouched, v4..v7 still holds r^2)
    a.ldr_q(8, 28, cp.off("cos_c16"))
    a.mov_16b(9, 8); a.mov_16b(10, 8); a.mov_16b(11, 8)
    cb = [8, 9, 10, 11]; tb = [12, 13, 14, 15]
    for k in (14, 12, 10, 8, 6, 4, 2):
        a.ldr_q(tb[0], 28, cp.off(f"cos_c{k}"))
        for i in (1, 2, 3):
            a.mov_16b(tb[i], tb[0])
        for i in range(4):
            a.fmla_2d(tb[i], 4 + i, cb[i])
        cb, tb = tb, cb
    for i in range(4):
        a.mov_16b(tb[i], 19)             # v19 == 1.0
    for i in range(4):
        a.fmla_2d(tb[i], 4 + i, cb[i])   # tb = cos_r
    if tb[0] != 8:
        for i in range(4):
            a.mov_16b(8 + i, tb[i])      # v8..v11 = cos_r

    # Quadrant reconstruction: v0..v3 = sin_r, v8..v11 = cos_r, v4..v7 = q_int
    a.ldp_q(4, 5, SP, 0)
    a.ldp_q(6, 7, SP, 32)
    a.ldr_q(12, 28, cp.off("bit0_i64"))
    a.ldr_q(13, 28, cp.off("bit1_i64"))
    a.ldr_q(14, 28, cp.off("sign_bit"))
    for i in range(4):
        a.cmtst_2d(15, 4 + i, 12)        # swap mask (q & 1)
        a.str_q(15, SP, 64)              # save swap mask (reuse 16B slot at [SP, #64])
        a.bsl_16b(15, i, 8 + i)          # v15 = cos_raw
        a.str_q(15, SP, 80)              # save cos_raw
        a.ldr_q(15, SP, 64)              # reload swap mask
        a.bsl_16b(15, 8 + i, i)          # v15 = sin_raw
        # sin sign flip if (q & 2) != 0
        a.cmtst_2d(8 + i, 4 + i, 13)
        a.and_16b(8 + i, 8 + i, 14)
        a.eor_16b(i, 15, 8 + i)          # v0+i = sin_out
        # cos sign flip if ((q + 1) & 2) != 0
        a.add_2d(4 + i, 4 + i, 12)
        a.cmtst_2d(15, 4 + i, 13)
        a.and_16b(15, 15, 14)
        a.ldr_q(8 + i, SP, 80)
        a.eor_16b(8 + i, 8 + i, 15)      # v8+i = cos_out
    a.add_imm(SP, SP, 128)
    a.ret()

    # ------------------------------------------------------------------
    # _boxmuller_8d(x0=states_ptr, x1=dst_cos_ptr, x2=dst_sin_ptr)
    # 4-way interleaved (8 paths!) SplitMix64 + shared _ln_8d + shared _cos_sin_8d!
    # Preserves v16..v31 and x19..x28!
    # ------------------------------------------------------------------
    a.label("_boxmuller_8d")
    a.sub_imm(SP, SP, 160)
    a.stp_x(19, 20, SP, 128)
    a.stp_x(21, 30, SP, 144)
    a.mov_reg(19, 0)  # states_ptr
    a.mov_reg(20, 1)  # dst_cos_ptr
    a.mov_reg(21, 2)  # dst_sin_ptr

    # 1. Advance 8 SplitMix64 states (2 draws each) -> u1 in v0..v3, u2 in [SP, #64..127]
    a.mov_imm64(10, 0x9E3779B97F4A7C15)
    a.mov_imm64(11, 0xBF58476D1CE4E5B9)
    a.mov_imm64(12, 0x94D049BB133111EB)
    a.ldr_q(14, 28, cp.off("two_pow_neg53"))
    for p in range(4):
        a.ldp_x(0, 1, 19, p * 16)
        a.add_reg(0, 0, 10); a.add_reg(1, 1, 10)
        a.mov_reg(2, 0); a.mov_reg(3, 1)
        a.eor_reg(2, 2, 2, lsr=30); a.eor_reg(3, 3, 3, lsr=30)
        a.mul(2, 2, 11); a.mul(3, 3, 11)
        a.eor_reg(2, 2, 2, lsr=27); a.eor_reg(3, 3, 3, lsr=27)
        a.mul(2, 2, 12); a.mul(3, 3, 12)
        a.eor_reg(2, 2, 2, lsr=31); a.eor_reg(3, 3, 3, lsr=31)
        a.lsr_imm(2, 2, 11); a.lsr_imm(3, 3, 11)
        a.ins_d_gpr(p, 0, 2); a.ins_d_gpr(p, 1, 3)
        a.ucvtf_2d(p, p); a.fadd_2d(p, p, 31); a.fmul_2d(p, p, 14)
        a.add_reg(0, 0, 10); a.add_reg(1, 1, 10)
        a.stp_x(0, 1, 19, p * 16)
        a.mov_reg(2, 0); a.mov_reg(3, 1)
        a.eor_reg(2, 2, 2, lsr=30); a.eor_reg(3, 3, 3, lsr=30)
        a.mul(2, 2, 11); a.mul(3, 3, 11)
        a.eor_reg(2, 2, 2, lsr=27); a.eor_reg(3, 3, 3, lsr=27)
        a.mul(2, 2, 12); a.mul(3, 3, 12)
        a.eor_reg(2, 2, 2, lsr=31); a.eor_reg(3, 3, 3, lsr=31)
        a.lsr_imm(2, 2, 11); a.lsr_imm(3, 3, 11)
        a.ins_d_gpr(4 + p, 0, 2); a.ins_d_gpr(4 + p, 1, 3)
        a.ucvtf_2d(4 + p, 4 + p); a.fadd_2d(4 + p, 4 + p, 31); a.fmul_2d(4 + p, 4 + p, 14)
    a.stp_q(4, 5, SP, 64); a.stp_q(6, 7, SP, 96)

    # 2. rad = sqrt(-2.0 * _ln_8d(u1)) -> save rad[0..3] to [SP, #0..63]
    a.bl("_ln_8d")
    a.ldr_q(8, 28, cp.off("neg_two"))
    for i in range(4):
        a.fmul_2d(i, i, 8)
    for i in range(4):
        a.fsqrt_2d(i, i)
    a.stp_q(0, 1, SP, 0); a.stp_q(2, 3, SP, 32)

    # 3. _cos_sin_8d(2*pi*u2) -> cos in v8..v11, sin in v0..v3
    a.ldp_q(0, 1, SP, 64); a.ldp_q(2, 3, SP, 96)
    a.ldr_q(8, 28, cp.off("two_pi"))
    for i in range(4):
        a.fmul_2d(i, i, 8)
    a.bl("_cos_sin_8d")

    # 4. Multiply by rad[0..3] and store z_cos -> [x20], z_sin -> [x21]
    a.ldp_q(4, 5, SP, 0); a.ldp_q(6, 7, SP, 32)
    for i in range(4):
        a.fmul_2d(8 + i, 8 + i, 4 + i)
        a.fmul_2d(i, i, 4 + i)
    a.stp_q(8, 9, 20, 0); a.stp_q(10, 11, 20, 32)
    a.stp_q(0, 1, 21, 0); a.stp_q(2, 3, 21, 32)

    a.ldp_x(21, 30, SP, 144)
    a.ldp_x(19, 20, SP, 128)
    a.add_imm(SP, SP, 160)
    a.ret()

    # ------------------------------------------------------------------
    # _life_expectancy_scalar(x0=mx_ptr, x1=A, x2=x_ann) -> (d0=e0, d1=e_ann)
    # ------------------------------------------------------------------
    a.label("_life_expectancy_scalar")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 30, SP, 16)
    a.stp_q(8, 9, SP, 32)  # wait: only 16 bytes left! Fix stack frame size to 96 bytes!
    # Rewind cleanly: never leave wrong offset — use 96-byte frame below.
    a.words = a.words[:-3]
    a.sub_imm(SP, SP, 96)
    a.stp_x(19, 20, SP, 0)
    a.stp_x(21, 30, SP, 16)
    a.stp_q(8, 9, SP, 32)
    a.stp_q(10, 11, SP, 64)

    a.mov_reg(19, 0)  # mx_ptr
    a.mov_reg(20, 1)  # A
    a.mov_reg(21, 2)  # x_ann

    a.ldr_d(8, 28, cp.off("one"))   # d8 = l_surv = 1.0
    a.fmov_dx(9, XZR)               # d9 = T0 = 0.0
    a.fmov_dx(10, XZR)              # d10 = T_ann = 0.0
    a.fmov_dd(11, 8)                # d11 = l_ann = 1.0

    a.movz(3, 0)
    a.sub_imm(4, 20, 1)  # A - 1
    a.label("_les_loop")
    a.cmp_reg(3, 4)
    a.b_cond("hs", "_les_last")
    a.cmp_reg(3, 21)
    a.b_cond("ne", "_les_not_ann")
    a.fmov_dd(11, 8)  # l_ann = l_surv
    a.label("_les_not_ann")
    a.ldr_d_idx(0, 19, 3)
    a.fneg_d(0, 0)
    a.dup_2d_elem(0, 0, 0)
    a.bl("_exp_2d")      # d0 = p_x = exp(-m_x) (preserves GPRs and v8..v31!)
    a.fmul_d(1, 8, 0)    # d1 = l_next = l_surv * p_x
    a.cbnz(3, "_les_half")
    a.ldr_d(2, 28, cp.off("a_sep0"))
    a.ldr_d(3, 28, cp.off("a_sep0_comp"))
    a.b("_les_lx")
    a.label("_les_half")
    a.ldr_d(2, 28, cp.off("half"))
    a.fmov_dd(3, 2)
    a.label("_les_lx")
    a.fmul_d(4, 8, 2)
    a.fmadd_d(4, 1, 3, 4)  # Lx = l_surv*a + l_next*(1-a)
    a.fadd_d(9, 9, 4)
    a.cmp_reg(3, 21)
    a.b_cond("lo", "_les_next")
    a.fadd_d(10, 10, 4)
    a.label("_les_next")
    a.fmov_dd(8, 1)
    a.add_imm(3, 3, 1)
    a.b("_les_loop")

    a.label("_les_last")
    a.ldr_d_idx(0, 19, 4)   # m_{A-1}
    a.fdiv_d(4, 8, 0)       # L_last = l_{A-1} / m_{A-1}
    a.fadd_d(0, 9, 4)       # e0 = T0 + L_last
    a.fadd_d(1, 10, 4)
    a.fdiv_d(1, 1, 11)      # e_ann = (T_ann + L_last) / l_ann

    a.ldp_q(10, 11, SP, 64)
    a.ldp_q(8, 9, SP, 32)
    a.ldp_x(21, 30, SP, 16)
    a.ldp_x(19, 20, SP, 0)
    a.add_imm(SP, SP, 96)
    a.ret()

    # ------------------------------------------------------------------
    # _static_annuity_scalar(x0=mx_ptr, x1=A, x2=x_ann, d0=v_disc) -> d0=a_static
    # ------------------------------------------------------------------
    a.label("_static_annuity_scalar")
    a.sub_imm(SP, SP, 96)
    a.stp_x(19, 20, SP, 0)
    a.stp_x(21, 30, SP, 16)
    a.stp_q(8, 9, SP, 32)
    a.stp_q(10, 11, SP, 64)

    a.mov_reg(19, 0)  # mx_ptr
    a.mov_reg(20, 1)  # A
    a.mov_reg(21, 2)  # x_ann
    a.fmov_dd(8, 0)   # d8 = v_disc
    a.ldr_d(9, 28, cp.off("one"))   # d9 = S = 1.0
    a.fmov_dd(10, 9)                # d10 = vk = 1.0
    a.fmov_dx(11, XZR)              # d11 = ann = 0.0

    a.mov_reg(3, 21)
    a.sub_imm(4, 20, 1)
    a.label("_sas_loop")
    a.cmp_reg(3, 4)
    a.b_cond("hs", "_sas_tail")
    a.ldr_d_idx(0, 19, 3)
    a.fneg_d(0, 0)
    a.dup_2d_elem(0, 0, 0)
    a.bl("_exp_2d")
    a.fmul_d(9, 9, 0)
    a.fmul_d(10, 10, 8)
    a.fmadd_d(11, 10, 9, 11)
    a.add_imm(3, 3, 1)
    a.b("_sas_loop")

    a.label("_sas_tail")
    a.ldr_d_idx(0, 19, 4)
    a.fneg_d(0, 0)
    a.dup_2d_elem(0, 0, 0)
    a.bl("_exp_2d")      # p_tail
    a.fmul_d(1, 8, 0)    # vp = v * p_tail
    a.ldr_d(2, 28, cp.off("one"))
    a.fsub_d(2, 2, 1)    # 1 - vp
    a.fmul_d(3, 10, 1)   # vk * vp
    a.fmul_d(3, 3, 9)    # S * vk * vp
    a.fdiv_d(3, 3, 2)
    a.fadd_d(0, 11, 3)

    a.ldp_q(10, 11, SP, 64)
    a.ldp_q(8, 9, SP, 32)
    a.ldp_x(21, 30, SP, 16)
    a.ldp_x(19, 20, SP, 0)
    a.add_imm(SP, SP, 96)
    a.ret()

    # ------------------------------------------------------------------
    # _poisson_deviance(x0=D, x1=E, x2=a, x3=b, x4=k, x5=A, x6=T) -> d0=deviance
    # ------------------------------------------------------------------
    a.label("_poisson_deviance")
    a.sub_imm(SP, SP, 96)
    a.stp_x(19, 20, SP, 0)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)
    a.stp_x(25, 30, SP, 48)
    a.stp_q(8, 9, SP, 64)

    a.mov_reg(19, 0)  # D
    a.mov_reg(20, 1)  # E
    a.mov_reg(21, 2)  # a
    a.mov_reg(22, 3)  # b
    a.mov_reg(23, 4)  # k
    a.mov_reg(24, 5)  # A
    a.mov_reg(25, 6)  # T
    a.fmov_dx(8, XZR)  # acc = 0.0

    a.movz(9, 0)  # x = 0
    a.label("_pd_xloop")
    a.cmp_reg(9, 24)
    a.b_cond("hs", "_pd_done")
    a.ldr_d_idx(9, 21, 9)   # d9 = a[x]
    # Use x10 = t = 0..T-1, x11 = x*T
    a.mul(11, 9, 25)
    a.movz(10, 0)
    a.label("_pd_tloop")
    a.cmp_reg(10, 25)
    a.b_cond("hs", "_pd_xnext")
    a.add_reg(12, 11, 10)
    a.ldr_d_idx(1, 22, 9)   # b[x]
    a.ldr_d_idx(2, 23, 10)  # k[t]
    a.fmadd_d(0, 1, 2, 9)   # a[x] + b[x]*k[t]
    a.dup_2d_elem(0, 0, 0)
    a.bl("_exp_2d")
    a.ldr_d_idx(2, 20, 12)  # E[x,t]
    a.fmul_d(10, 2, 0)      # d10 = D_hat  (wait: d10 wasn't saved! Use stack or save d10!)
    # We have v8, v9 saved; save D_hat in [SP, #80] (no, [SP, #64..95] holds v8, v9! Don't touch v10!).
    # Wait: let's just save D_hat in x13 via fmov_xd! GPR x13 is preserved across _ln_2d!
    a.words.pop()
    a.fmul_d(1, 2, 0)       # d1 = D_hat
    a.fmov_xd(13, 1)        # save D_hat bits in x13
    a.ldr_d_idx(2, 19, 12)  # d2 = D[x,t]
    a.fmov_xd(14, 2)        # save D bits in x14
    a.fdiv_d(0, 2, 1)       # D / D_hat
    a.dup_2d_elem(0, 0, 0)
    a.bl("_ln_2d")          # d0 = ln(D / D_hat)
    a.fmov_dx(1, 13)        # D_hat
    a.fmov_dx(2, 14)        # D
    a.fsub_d(3, 2, 1)       # D - D_hat
    a.fmul_d(4, 2, 0)       # D * ln(D/D_hat)
    a.fsub_d(4, 4, 3)
    a.fadd_d(8, 8, 4)
    a.add_imm(10, 10, 1)
    a.b("_pd_tloop")
    a.label("_pd_xnext")
    a.add_imm(9, 9, 1)
    a.b("_pd_xloop")

    a.label("_pd_done")
    a.ldr_d(1, 28, cp.off("two"))
    a.fmul_d(0, 8, 1)
    a.ldp_q(8, 9, SP, 64)
    a.ldp_x(25, 30, SP, 48)
    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x(19, 20, SP, 0)
    a.add_imm(SP, SP, 96)
    a.ret()

    # ------------------------------------------------------------------
    # _splitmix64_next_u(x0=state) -> (x0=new_state, d0=u in (0,1))
    # Pure scalar helper for tail/init; hot 8-path loop runs 4-way unrolled!
    # ------------------------------------------------------------------
    a.label("_sm64_u")
    a.mov_imm64(1, 0x9E3779B97F4A7C15)
    a.add_reg(0, 0, 1)
    a.mov_reg(2, 0)
    a.eor_reg(2, 2, 2, lsr=30)
    a.mov_imm64(1, 0xBF58476D1CE4E5B9)
    a.mul(2, 2, 1)
    a.eor_reg(2, 2, 2, lsr=27)
    a.mov_imm64(1, 0x94D049BB133111EB)
    a.mul(2, 2, 1)
    a.eor_reg(2, 2, 2, lsr=31)
    a.lsr_imm(2, 2, 11)
    a.ucvtf_dx(0, 2)
    a.ldr_d(1, 28, cp.off("half"))
    a.fadd_d(0, 0, 1)
    a.ldr_d(1, 28, cp.off("two_pow_neg53"))
    a.fmul_d(0, 0, 1)
    a.ret()


def emit_main(a: Asm, cp: ConstPool) -> None:
    """Emit _start entry point (x0=argc, x1=argv) with all 8 zero-rework hardening rules."""
    a.label("_start")
    # Reserve main stack frame (4096 bytes, 16B aligned):
    #   [SP +    0 ..  127]: scratch for emit_exp_8d_fast (k_int + r)
    #   [SP +  128 ..  271]: struct stat st_in (144 bytes)
    #   [SP +  288 ..  431]: struct stat st_out (144 bytes)
    #   [SP +  448 ..  639]: state vars & workspace pointers (24 x uint64 slots!)
    #   [SP +  640 ..  703]: 8-path SplitMix64 states (8 x uint64)
    #   [SP +  704 ..  767]: 8-path mu_path (8 x f64)
    #   [SP +  768 ..  831]: 8-path z_spare (8 x f64)
    #   [SP +  832 ..  895]: 8-path k_curr (8 x f64)
    #   [SP +  896 ..  959]: 8-path S_coh / l_p (8 x f64)
    #   [SP +  960 .. 1023]: 8-path e65_coh / T0_p (8 x f64)
    #   [SP + 1024 .. 1087]: 8-path a65 / T65_p (8 x f64)
    #   [SP + 1088 .. 1151]: 8-path l65_p (8 x f64)
    #   [SP + 1152 .. 1215]: 8-path u1 scratch (8 x f64)
    #   [SP + 1216 .. 1279]: 8-path u2 scratch (8 x f64)
    #   [SP + 1280 .. 1343]: 8-path eps scratch (8 x f64)
    #   [SP + 1408 .. 3967]: k_chunk[80][8] = 80 * 64 = 5120 bytes! -> use 8192-byte frame!
    FRAME_SZ = 8192
    a.sub_sp_big(FRAME_SZ)

    # Load constant pool pointer permanently into x28!
    a.adr(28, "__const_pool")

    # Hot 8-path L1-resident scratch buffers (all <= 831 so ldp_q/stp_q fit in [-1024, +1008]!)
    B_STATES = 128
    B_MU = 192
    B_SPARE = 256
    B_KCURR = 320
    B_SURV = 384
    B_ACC1 = 448
    B_ACC2 = 512
    B_L65 = 576
    B_T0AT65 = 640
    B_EPS = 768

    ST_IN_OFF = 1024
    ST_OUT_OFF = 1184

    # Frame scalar & pointer slots (all >= 1344, 8-byte aligned, ldr_x/str_x reach 32,760 B)
    S_IN_FD = 1344
    S_OUT_FD = 1352
    S_IN_BUF = 1360
    S_IN_SZ = 1368
    S_ARENA = 1376
    S_ARENA_SZ = 1384
    S_A = 1392
    S_T = 1400
    S_H = 1408
    S_XANN = 1416
    S_M = 1424
    S_NBDV = 1432
    S_DISC = 1440
    S_SEED = 1448
    S_T0 = 1456
    S_TBDV0 = 1464
    S_TBDV1 = 1472
    S_TMC0 = 1480
    S_TMC1 = 1488
    S_T1 = 1496
    S_OUT_BUF = 1504
    S_OUT_SZ = 1512
    S_RWD_MU = 1520
    S_RWD_SIG = 1528

    P_D = 1536
    P_E = 1544
    P_LOGM = 1552
    P_Z = 1560
    P_G = 1568
    P_ALC = 1576
    P_BLC = 1584
    P_KSVD = 1592
    P_KLC2 = 1600
    P_DTOT = 1608
    P_ABDV = 1616
    P_BBDV = 1624
    P_KBDV = 1632
    P_TMPU = 1640
    P_TMPV = 1648
    P_TMPW = 1656
    P_KPM = 1664
    P_KPSQ = 1672
    P_VPOW = 1680
    P_E0H = 1688
    P_E65H = 1696
    P_E65C = 1704
    P_A65 = 1712
    P_KH = 1720
    S_VDISC = 1728
    S_RWD_SEMU = 1736
    S_SIGMA1 = 1744
    S_SVDR2 = 1752
    S_DEV_LC2 = 1760
    S_DEV_BDV = 1768
    S_MAX_DMERR = 1776
    S_OUT_PATH = 1784
    S_MODE = 1792

    B_KCHUNK = 2048  # 80 * 64 = 5120 bytes -> ends at 7168 < 8192!

    # Helper to exit with code
    def exit_code(code: int) -> None:
        a.movz(0, code)
        a.movz(16, SYS_EXIT)
        a.svc()

    # 1. Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("eq", "_argc_ok")
    exit_code(EXIT_BAD_ARGC)

    a.label("_argc_ok")
    a.ldr_x(19, 1, 8)   # argv[1] = in_path
    a.ldr_x(20, 1, 16)  # argv[2] = out_path
    a.str_x(20, SP, S_OUT_PATH)

    # 2. Open input (O_RDONLY) + fstat64 (Rule #1 + #2). Keep in_fd open until alias check!
    a.mov_reg(0, 19)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cc", "_in_open_ok")
    exit_code(EXIT_INPUT_IO)

    a.label("_in_open_ok")
    a.str_x(0, SP, S_IN_FD)
    a.add_imm(1, SP, ST_IN_OFF)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cc", "_in_stat_ok")
    exit_code(EXIT_INPUT_IO)

    a.label("_in_stat_ok")
    # 3. Private Input Copy: validate st_in.st_size in [64, 64MB], mmap MAP_PRIVATE|MAP_ANON, read() loop
    # Note: output file is NOT opened/created until _write_and_exit (after all validation & finiteness checks!)
    a.ldr_x(21, SP, ST_IN_OFF + 96)  # st_size
    a.cmp_imm(21, 64)
    a.b_cond("ge", "_sz_ge64")
    exit_code(EXIT_BAD_DIMS)
    a.label("_sz_ge64")
    a.mov_imm64(2, 64 * 1024 * 1024)
    a.cmp_reg(21, 2)
    a.b_cond("ls", "_sz_ok")
    exit_code(EXIT_BAD_DIMS)

    a.label("_sz_ok")
    a.str_x(21, SP, S_IN_SZ)
    a.movz(0, 0)
    a.mov_reg(1, 21)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, (-1) & 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cc", "_in_mmap_ok")
    exit_code(EXIT_INPUT_IO)

    a.label("_in_mmap_ok")
    a.mov_reg(22, 0)  # x22 = private input copy buffer!
    a.str_x(22, SP, S_IN_BUF)
    a.ldr_x(0, SP, S_IN_FD)
    a.mov_reg(1, 22)
    a.mov_reg(2, 21)
    a.bl("_sys_read_all")
    a.cbz(0, "_in_read_ok")
    exit_code(EXIT_INPUT_IO)

    a.label("_in_read_ok")
    # Keep in_fd open (pins st_in inode for TOCTOU-free alias check in _write_and_exit; close checked there!)

    # 4. Validate Header: magic == "LCRTIN01", version == 1, reserved == 0, mode in (0, 1, 99)
    a.ldr_x(0, 22, 0)
    a.mov_imm64(1, struct.unpack("<Q", b"LCRTIN01")[0])
    a.cmp_reg(0, 1)
    a.b_cond("eq", "_magic_ok")
    exit_code(EXIT_BAD_HEADER)
    a.label("_magic_ok")
    a.ldr_w(0, 22, 8)  # version
    a.cmp_imm(0, 1, is64=False)
    a.b_cond("eq", "_ver_ok")
    exit_code(EXIT_BAD_HEADER)
    a.label("_ver_ok")
    a.ldr_x(0, 22, 56)  # reserved must be 0
    a.cbz(0, "_res_ok")
    exit_code(EXIT_BAD_HEADER)
    a.label("_res_ok")

    a.ldr_w(0, 22, 12)  # mode
    a.str_x(0, SP, S_MODE)
    a.cbz(0, "_mode_full")
    a.cmp_imm(0, 1, is64=False)
    a.b_cond("eq", "_mode_probe")
    a.cmp_imm(0, 99, is64=False)
    a.b_cond("eq", "_mode_probe")
    exit_code(EXIT_BAD_HEADER)

    # ==================================================================
    # MODE 1 & MODE 99: DIRECT MATH PROBE (2D & PRODUCTION 8D HOT KERNELS)
    # ==================================================================
    a.label("_mode_probe")
    a.ldr_w(19, 22, 16)  # N
    a.cmp_imm(19, 1)
    a.b_cond("hs", "_mp_n_lo")
    exit_code(EXIT_BAD_DIMS)
    a.label("_mp_n_lo")
    a.mov_imm64(2, 65536)
    a.cmp_reg(19, 2)
    a.b_cond("ls", "_mp_n_ok")
    exit_code(EXIT_BAD_DIMS)
    a.label("_mp_n_ok")
    # Unused integer header fields must be 0 in probe modes
    a.ldr_w(0, 22, 20); a.cbnz(0, "_mp_bad_dim")
    a.ldr_w(0, 22, 24); a.cbnz(0, "_mp_bad_dim")
    a.ldr_w(0, 22, 28); a.cbnz(0, "_mp_bad_dim")
    a.ldr_w(0, 22, 32); a.cbnz(0, "_mp_bad_dim")
    a.ldr_w(0, 22, 36); a.cbnz(0, "_mp_bad_dim")
    # Expected file size = 64 + 24 * N
    a.movz(2, 24)
    a.mul(2, 19, 2)
    a.add_imm(2, 2, 64)
    a.cmp_reg(21, 2)
    a.b_cond("eq", "_mp_sz_ok")
    a.label("_mp_bad_dim")
    exit_code(EXIT_BAD_DIMS)

    a.label("_mp_sz_ok")
    # Validate probe discount field (offset 40): reject NaN/Inf (exit 22) and non-zero finite (exit 21)!
    a.add_imm(0, 22, 40); a.movz(1, 1); a.bl("_check_finite_buf")
    a.cbz(0, "_mp_disc_fin")
    exit_code(EXIT_BAD_DOMAIN)
    a.label("_mp_disc_fin")
    a.ldr_d(0, 22, 40)
    a.fcmp_d_zero(0)
    a.b_cond("ne", "_mp_bad_dim")

    # Check domain: ln_in[N] > 0 finite, exp_in[N] finite, trig_in[N] finite & |x| <= 1e7
    a.add_imm(23, 22, 64)            # ln_in
    a.add_reg(24, 23, 19, lsl=3)     # exp_in
    a.add_reg(25, 24, 19, lsl=3)     # trig_in

    a.mov_reg(0, 23); a.mov_reg(1, 19); a.bl("_check_pos_finite_buf")
    a.cbz(0, "_mp_ln_ok")
    exit_code(EXIT_BAD_DOMAIN)
    a.label("_mp_ln_ok")
    a.mov_reg(0, 24); a.mov_reg(1, 19); a.bl("_check_finite_buf")
    a.cbz(0, "_mp_exp_ok")
    exit_code(EXIT_BAD_DOMAIN)
    a.label("_mp_exp_ok")
    a.mov_reg(0, 25); a.mov_reg(1, 19); a.bl("_check_finite_buf")
    a.cbz(0, "_mp_tr_fin")
    exit_code(EXIT_BAD_DOMAIN)
    a.label("_mp_tr_fin")
    # Range guard on trig_in: |x| <= 1e7
    a.ldr_d(1, 28, cp.off("trig_max"))
    a.movz(3, 0)
    a.label("_mp_tr_rng")
    a.cmp_reg(3, 19)
    a.b_cond("hs", "_mp_tr_ok")
    a.ldr_d_idx(0, 25, 3)
    a.fabs_d(0, 0)
    a.fcmp_d(0, 1)
    a.b_cond("le", "_mp_tr_next")
    exit_code(EXIT_BAD_DOMAIN)
    a.label("_mp_tr_next")
    a.add_imm(3, 3, 1)
    a.b("_mp_tr_rng")

    a.label("_mp_tr_ok")
    # Allocate output buffer: 64 + 32 * N
    a.lsl_imm(26, 19, 5)
    a.add_imm(26, 26, 64)
    a.str_x(26, SP, S_OUT_SZ)
    a.movz(0, 0); a.mov_reg(1, 26); a.movz(2, PROT_RW); a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, (-1) & 0xFFFFFFFFFFFFFFFF); a.movz(5, 0)
    a.movz(16, SYS_MMAP); a.svc()
    a.b_cond("cc", "_mp_out_mm")
    exit_code(EXIT_OUTPUT_IO)
    a.label("_mp_out_mm")
    a.mov_reg(27, 0)  # x27 = out_buf
    a.str_x(27, SP, S_OUT_BUF)

    # Output pointers: x9=ln_out, x10=exp_out, x11=cos_out, x12=sin_out
    a.add_imm(9, 27, 64)
    a.add_reg(10, 9, 19, lsl=3)
    a.add_reg(11, 10, 19, lsl=3)
    a.add_reg(12, 11, 19, lsl=3)

    a.mrs_cntvct(13)  # t0
    a.ldr_x(0, SP, S_MODE)
    a.cmp_imm(0, 99)
    a.b_cond("eq", "_mp_hot99")

    # Mode 1: 2-wide NEON _ln_2d / _exp_2d / _cos_sin_2d
    a.movz(14, 0)
    a.label("_mp_loop")
    a.cmp_reg(14, 19)
    a.b_cond("hs", "_mp_done")
    a.add_imm(15, 14, 1)
    a.cmp_reg(15, 19)
    a.b_cond("hs", "_mp_one")
    a.add_reg(0, 23, 14, lsl=3); a.ldr_q(0, 0, 0); a.bl("_ln_2d")
    a.add_reg(1, 9, 14, lsl=3); a.str_q(0, 1, 0)
    a.add_reg(0, 24, 14, lsl=3); a.ldr_q(0, 0, 0); a.bl("_exp_2d")
    a.add_reg(1, 10, 14, lsl=3); a.str_q(0, 1, 0)
    a.add_reg(0, 25, 14, lsl=3); a.ldr_q(0, 0, 0); a.bl("_cos_sin_2d")
    a.add_reg(2, 11, 14, lsl=3); a.str_q(0, 2, 0)
    a.add_reg(3, 12, 14, lsl=3); a.str_q(1, 3, 0)
    a.add_imm(14, 14, 2)
    a.b("_mp_loop")

    a.label("_mp_one")
    a.ldr_d_idx(0, 23, 14); a.dup_2d_elem(0, 0, 0); a.bl("_ln_2d"); a.str_d_idx(0, 9, 14)
    a.ldr_d_idx(0, 24, 14); a.dup_2d_elem(0, 0, 0); a.bl("_exp_2d"); a.str_d_idx(0, 10, 14)
    a.ldr_d_idx(0, 25, 14); a.dup_2d_elem(0, 0, 0); a.bl("_cos_sin_2d")
    a.str_d_idx(0, 11, 14); a.str_d_idx(1, 12, 14)
    a.b("_mp_done")

    # Mode 99: Production 4-way (8-wide) hot-loop _ln_8d / _exp_8d_sub / _cos_sin_8d
    a.label("_mp_hot99")
    emit_pin_exp_consts(a, cp)
    a.movz(14, 0)
    a.label("_mp99_loop")
    a.cmp_reg(14, 19)
    a.b_cond("hs", "_mp_done")
    a.add_imm(15, 14, 8)
    a.cmp_reg(15, 19)
    a.b_cond("hi", "_mp99_tail")
    # Full 8-element block directly via production _ln_8d, _exp_8d_sub, _cos_sin_8d
    a.add_reg(0, 23, 14, lsl=3); a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    a.bl("_ln_8d")
    a.add_reg(1, 9, 14, lsl=3); a.stp_q(0, 1, 1, 0); a.stp_q(2, 3, 1, 32)
    a.add_reg(0, 24, 14, lsl=3); a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    a.bl("_exp_8d_sub")
    a.add_reg(1, 10, 14, lsl=3); a.stp_q(0, 1, 1, 0); a.stp_q(2, 3, 1, 32)
    a.add_reg(0, 25, 14, lsl=3); a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    a.bl("_cos_sin_8d")
    a.add_reg(2, 11, 14, lsl=3); a.stp_q(8, 9, 2, 0); a.stp_q(10, 11, 2, 32)
    a.add_reg(3, 12, 14, lsl=3); a.stp_q(0, 1, 3, 0); a.stp_q(2, 3, 3, 32)
    a.add_imm(14, 14, 8)
    a.b("_mp99_loop")

    # Partial tail (< 8 elements): pad scratch [SP + B_EPS] with safe values (1.0 for ln, 0.0 for exp/trig)
    a.label("_mp99_tail")
    a.sub_reg(15, 19, 14)  # rem in [1..7]
    a.add_imm(4, SP, B_EPS)
    a.add_imm(5, SP, B_ACC1)
    # 1) ln_8d tail (pad with 1.0 == v19)
    a.stp_q(19, 19, SP, B_EPS); a.stp_q(19, 19, SP, B_EPS + 32)
    a.movz(6, 0)
    a.label("_mp99_t_ln_in")
    a.cmp_reg(6, 15); a.b_cond("hs", "_mp99_t_ln_run")
    a.add_reg(7, 14, 6); a.ldr_d_idx(0, 23, 7); a.str_d_idx(0, 4, 6)
    a.add_imm(6, 6, 1); a.b("_mp99_t_ln_in")
    a.label("_mp99_t_ln_run")
    a.ldp_q(0, 1, SP, B_EPS); a.ldp_q(2, 3, SP, B_EPS + 32)
    a.bl("_ln_8d")
    a.stp_q(0, 1, SP, B_EPS); a.stp_q(2, 3, SP, B_EPS + 32)
    a.movz(6, 0)
    a.label("_mp99_t_ln_out")
    a.cmp_reg(6, 15); a.b_cond("hs", "_mp99_t_exp_pad")
    a.add_reg(7, 14, 6); a.ldr_d_idx(0, 4, 6); a.str_d_idx(0, 9, 7)
    a.add_imm(6, 6, 1); a.b("_mp99_t_ln_out")

    # 2) exp_8d_sub tail (pad with 0.0)
    a.label("_mp99_t_exp_pad")
    a.dup_2d_gpr(0, XZR)
    a.stp_q(0, 0, SP, B_EPS); a.stp_q(0, 0, SP, B_EPS + 32)
    a.movz(6, 0)
    a.label("_mp99_t_exp_in")
    a.cmp_reg(6, 15); a.b_cond("hs", "_mp99_t_exp_run")
    a.add_reg(7, 14, 6); a.ldr_d_idx(0, 24, 7); a.str_d_idx(0, 4, 6)
    a.add_imm(6, 6, 1); a.b("_mp99_t_exp_in")
    a.label("_mp99_t_exp_run")
    a.ldp_q(0, 1, SP, B_EPS); a.ldp_q(2, 3, SP, B_EPS + 32)
    a.bl("_exp_8d_sub")
    a.stp_q(0, 1, SP, B_EPS); a.stp_q(2, 3, SP, B_EPS + 32)
    a.movz(6, 0)
    a.label("_mp99_t_exp_out")
    a.cmp_reg(6, 15); a.b_cond("hs", "_mp99_t_tr_pad")
    a.add_reg(7, 14, 6); a.ldr_d_idx(0, 4, 6); a.str_d_idx(0, 10, 7)
    a.add_imm(6, 6, 1); a.b("_mp99_t_exp_out")

    # 3) cos_sin_8d tail (pad with 0.0)
    a.label("_mp99_t_tr_pad")
    a.dup_2d_gpr(0, XZR)
    a.stp_q(0, 0, SP, B_EPS); a.stp_q(0, 0, SP, B_EPS + 32)
    a.movz(6, 0)
    a.label("_mp99_t_tr_in")
    a.cmp_reg(6, 15); a.b_cond("hs", "_mp99_t_tr_run")
    a.add_reg(7, 14, 6); a.ldr_d_idx(0, 25, 7); a.str_d_idx(0, 4, 6)
    a.add_imm(6, 6, 1); a.b("_mp99_t_tr_in")
    a.label("_mp99_t_tr_run")
    a.ldp_q(0, 1, SP, B_EPS); a.ldp_q(2, 3, SP, B_EPS + 32)
    a.bl("_cos_sin_8d")
    a.stp_q(8, 9, SP, B_ACC1); a.stp_q(10, 11, SP, B_ACC1 + 32)
    a.stp_q(0, 1, SP, B_EPS); a.stp_q(2, 3, SP, B_EPS + 32)
    a.movz(6, 0)
    a.label("_mp99_t_tr_out")
    a.cmp_reg(6, 15); a.b_cond("hs", "_mp_done")
    a.add_reg(7, 14, 6)
    a.ldr_d_idx(0, 5, 6); a.str_d_idx(0, 11, 7)
    a.ldr_d_idx(0, 4, 6); a.str_d_idx(0, 12, 7)
    a.add_imm(6, 6, 1); a.b("_mp99_t_tr_out")

    a.label("_mp_done")
    a.mrs_cntvct(14)  # t1
    a.sub_reg(14, 14, 13)
    a.mrs_cntfrq(15)

    # Post-compute finiteness guard on all 4*N outputs!
    a.add_imm(0, 27, 64)
    a.lsl_imm(1, 19, 2)
    a.bl("_check_finite_buf")
    a.cbz(0, "_mp_fin_ok")
    exit_code(EXIT_NONFINITE_OUTPUT)

    a.label("_mp_fin_ok")
    # Fill 64B output header
    a.mov_imm64(0, struct.unpack("<Q", b"LCRTOUT1")[0]); a.str_x(0, 27, 0)
    a.movz(0, 1); a.str_w(0, 27, 8)    # version
    a.ldr_x(0, SP, S_MODE); a.str_w(0, 27, 12)   # mode=1 or 99
    a.str_w(19, 27, 16)                # A=N
    a.str_w(WZR, 27, 20); a.str_w(WZR, 27, 24); a.str_w(WZR, 27, 28)
    a.str_x(14, 27, 32)                # ticks_total
    a.str_x(15, 27, 40)                # cntfrq
    a.str_x(XZR, 27, 48); a.str_x(XZR, 27, 56)
    a.b("_write_and_exit")

    # ==================================================================
    # MODE 0: FULL LEE-CARTER + BDV + MONTE CARLO ANNUITY ENGINE
    # ==================================================================
    a.label("_mode_full")
    a.ldr_w(0, 22, 16); a.str_x(0, SP, S_A)
    a.ldr_w(1, 22, 20); a.str_x(1, SP, S_T)
    a.ldr_w(2, 22, 24); a.str_x(2, SP, S_H)
    a.ldr_w(3, 22, 28); a.str_x(3, SP, S_XANN)
    a.ldr_w(4, 22, 32); a.str_x(4, SP, S_M)
    a.ldr_w(5, 22, 36); a.str_x(5, SP, S_NBDV)
    a.ldr_x(6, 22, 40); a.str_x(6, SP, S_DISC)
    a.ldr_x(7, 22, 48); a.str_x(7, SP, S_SEED)

    # Dimension & bounds checks (fail-closed EXIT_BAD_DIMS = 21)
    # 2 <= A <= 128, 3 <= T <= 256, 1 <= H <= 80, 0 <= x_ann < A - 1, 1 <= M <= 200000, 1 <= n_bdv <= 500
    a.cmp_imm(0, 2); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(0, 128); a.b_cond("hi", "_bad_dims")
    a.cmp_imm(1, 3); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(1, 256); a.b_cond("hi", "_bad_dims")
    a.cmp_imm(2, 1); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(2, 80); a.b_cond("hi", "_bad_dims")
    a.sub_imm(8, 0, 1)
    a.cmp_reg(3, 8); a.b_cond("hs", "_bad_dims")
    a.cmp_imm(4, 1); a.b_cond("lo", "_bad_dims")
    a.mov_imm64(8, 200000)
    a.cmp_reg(4, 8); a.b_cond("hi", "_bad_dims")
    a.cmp_imm(5, 1); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(5, 500); a.b_cond("hi", "_bad_dims")

    # Exact input file size == 64 + 16 * A * T
    a.mul(8, 0, 1)      # A * T
    a.lsl_imm(9, 8, 4)  # 16 * A * T
    a.add_imm(9, 9, 64)
    a.cmp_reg(21, 9)
    a.b_cond("eq", "_dims_ok")
    a.label("_bad_dims")
    exit_code(EXIT_BAD_DIMS)

    a.label("_dims_ok")
    # Domain checks (fail-closed EXIT_BAD_DOMAIN = 22):
    # discount_rate finite & 0.0 <= r <= 0.50; all D[A*T] > 0 finite; all E[A*T] > 0 finite
    a.add_imm(0, SP, S_DISC); a.movz(1, 1); a.bl("_check_finite_buf")
    a.cbnz(0, "_bad_domain")
    a.ldr_d(0, SP, S_DISC)
    a.fcmp_d_zero(0); a.b_cond("lt", "_bad_domain")
    a.ldr_d(1, 28, cp.off("max_rate"))
    a.fcmp_d(0, 1); a.b_cond("gt", "_bad_domain")

    a.ldr_x(19, SP, S_A)
    a.ldr_x(20, SP, S_T)
    a.mul(23, 19, 20)  # A*T
    a.add_imm(24, 22, 64)            # D ptr
    a.add_reg(25, 24, 23, lsl=3)     # E ptr
    a.str_x(24, SP, P_D)
    a.str_x(25, SP, P_E)

    a.mov_reg(0, 24); a.mov_reg(1, 23); a.bl("_check_pos_finite_buf")
    a.cbnz(0, "_bad_domain")
    a.mov_reg(0, 25); a.mov_reg(1, 23); a.bl("_check_pos_finite_buf")
    a.cbz(0, "_domain_ok")
    a.label("_bad_domain")
    exit_code(EXIT_BAD_DOMAIN)

    a.label("_domain_ok")
    # Allocate single workspace arena via mmap (MAP_PRIVATE | MAP_ANON)
    # Fixed upper bound for small tables: 1 MB + 5 * (M + 16) * 8 bytes + 64 KB output = <= 10 MB!
    a.ldr_x(0, SP, S_M)
    a.add_imm(0, 0, 16)
    a.movz(1, 40)  # 5 arrays * 8 bytes
    a.mul(0, 0, 1)
    a.mov_imm64(1, 2 * 1024 * 1024)
    a.add_reg(26, 0, 1)  # arena size
    a.str_x(26, SP, S_ARENA_SZ)

    a.movz(0, 0); a.mov_reg(1, 26); a.movz(2, PROT_RW); a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, (-1) & 0xFFFFFFFFFFFFFFFF); a.movz(5, 0)
    a.movz(16, SYS_MMAP); a.svc()
    a.b_cond("cc", "_arena_ok")
    exit_code(EXIT_OUTPUT_IO)

    a.label("_arena_ok")
    a.mov_reg(27, 0)
    a.str_x(27, SP, S_ARENA)

    # Pre-touch every 16KB page in arena BEFORE timer starts (identical to C baselines!)
    a.movz(1, 0)
    a.label("_pretouch_loop")
    a.cmp_reg(1, 26)
    a.b_cond("hs", "_pretouch_done")
    a.str_x_idx(XZR, 27, 1, lsl3=False)
    a.add_imm(1, 1, 4, shift12=True)  # +16384 (0x4000)
    a.b("_pretouch_loop")
    a.label("_pretouch_done")

    # Carve 64-byte-aligned pointers out of arena (x0 = cursor)
    a.mov_reg(0, 27)
    def alloc_slot(slot_off: int, n_f64_reg: int | None = None, fixed_bytes: int | None = None) -> None:
        a.str_x(0, SP, slot_off)
        if fixed_bytes is not None:
            nb = (fixed_bytes + 63) & ~63
            a.mov_imm64(1, nb)
            a.add_reg(0, 0, 1)
        else:
            assert n_f64_reg is not None
            a.lsl_imm(1, n_f64_reg, 3)
            a.add_imm(1, 1, 63)
            a.mov_imm64(2, ~63 & 0xFFFFFFFFFFFFFFFF)
            a.and_reg(1, 1, 2)
            a.add_reg(0, 0, 1)

    alloc_slot(P_LOGM, fixed_bytes=128 * 256 * 8)   # 256 KB
    alloc_slot(P_Z, fixed_bytes=128 * 256 * 8)      # 256 KB
    alloc_slot(P_G, fixed_bytes=256 * 256 * 8)      # 512 KB
    alloc_slot(P_ALC, fixed_bytes=128 * 8)
    alloc_slot(P_BLC, fixed_bytes=128 * 8)
    alloc_slot(P_KSVD, fixed_bytes=256 * 8)
    alloc_slot(P_KLC2, fixed_bytes=256 * 8)
    alloc_slot(P_DTOT, fixed_bytes=256 * 8)
    alloc_slot(P_ABDV, fixed_bytes=128 * 8)
    alloc_slot(P_BBDV, fixed_bytes=128 * 8)
    alloc_slot(P_KBDV, fixed_bytes=256 * 8)
    alloc_slot(P_TMPU, fixed_bytes=128 * 8)
    alloc_slot(P_TMPV, fixed_bytes=256 * 8)
    alloc_slot(P_TMPW, fixed_bytes=256 * 8)
    alloc_slot(P_KPM, fixed_bytes=128 * 8)
    alloc_slot(P_KPSQ, fixed_bytes=128 * 8)
    alloc_slot(P_VPOW, fixed_bytes=128 * 8)
    alloc_slot(S_OUT_BUF, fixed_bytes=32768)

    a.ldr_x(3, SP, S_M)
    a.add_imm(3, 3, 16)
    alloc_slot(P_E0H, n_f64_reg=3)
    alloc_slot(P_E65H, n_f64_reg=3)
    alloc_slot(P_E65C, n_f64_reg=3)
    alloc_slot(P_A65, n_f64_reg=3)
    alloc_slot(P_KH, n_f64_reg=3)

    # Exact output size: 64 + 384 + 8*(4*A + 3*T + 2*H)
    a.ldr_x(1, SP, S_A); a.lsl_imm(1, 1, 2)   # 4*A
    a.ldr_x(2, SP, S_T); a.add_reg(1, 1, 2); a.add_reg(1, 1, 2, lsl=1)  # + 3*T
    a.ldr_x(2, SP, S_H); a.add_reg(1, 1, 2, lsl=1)  # + 2*H
    a.lsl_imm(1, 1, 3)
    a.add_imm(1, 1, 64 + 384)
    a.str_x(1, SP, S_OUT_SZ)

    # =================== START COMPUTE TIMER ==========================
    a.mrs_cntvct(0)
    a.str_x(0, SP, S_T0)

    # ------------------------------------------------------------------
    # STAGE 1: Lee-Carter (1992) Rank-1 SVD
    # ------------------------------------------------------------------
    # 1a. log_m[i] = ln(D[i] / E[i]) for i = 0..A*T-1 (2-wide NEON _ln_2d!)
    a.ldr_x(19, SP, S_A)
    a.ldr_x(20, SP, S_T)
    a.mul(21, 19, 20)          # N = A * T
    a.ldr_x(22, SP, P_D)
    a.ldr_x(23, SP, P_E)
    a.ldr_x(24, SP, P_LOGM)

    a.movz(9, 0)
    a.label("_s1_ln_loop")
    a.cmp_reg(9, 21)
    a.b_cond("hs", "_s1_ln_done")
    a.add_imm(10, 9, 1)
    a.cmp_reg(10, 21)
    a.b_cond("hs", "_s1_ln_one")
    a.add_reg(0, 22, 9, lsl=3); a.ldr_q(0, 0, 0)
    a.add_reg(1, 23, 9, lsl=3); a.ldr_q(1, 1, 0)
    a.fdiv_2d(0, 0, 1)
    a.bl("_ln_2d")
    a.add_reg(2, 24, 9, lsl=3); a.str_q(0, 2, 0)
    a.add_imm(9, 9, 2)
    a.b("_s1_ln_loop")
    a.label("_s1_ln_one")
    a.ldr_d_idx(0, 22, 9); a.ldr_d_idx(1, 23, 9); a.fdiv_d(0, 0, 1)
    a.dup_2d_elem(0, 0, 0); a.bl("_ln_2d")
    a.str_d_idx(0, 24, 9)

    a.label("_s1_ln_done")
    # 1b. a_lc[x] = mean_t(log_m[x,t]), Z[x,t] = log_m[x,t] - a_lc[x], frob2 = sum Z^2
    a.ldr_x(25, SP, P_Z)
    a.ldr_x(26, SP, P_ALC)
    a.ucvtf_dx(10, 20)  # d10 = (double)T
    a.fmov_dx(11, XZR)  # d11 = frob2
    a.movz(9, 0)  # x = 0
    a.label("_s1_mean_x")
    a.cmp_reg(9, 19)
    a.b_cond("hs", "_s1_mean_done")
    a.mul(11, 9, 20)  # row offset
    a.fmov_dx(8, XZR)
    a.movz(10, 0)
    a.label("_s1_mean_t1")
    a.cmp_reg(10, 20)
    a.b_cond("hs", "_s1_mean_t1_end")
    a.add_reg(12, 11, 10)
    a.ldr_d_idx(0, 24, 12)
    a.fadd_d(8, 8, 0)
    a.add_imm(10, 10, 1)
    a.b("_s1_mean_t1")
    a.label("_s1_mean_t1_end")
    a.fdiv_d(8, 8, 10)  # a_lc[x]
    a.str_d_idx(8, 26, 9)
    a.movz(10, 0)
    a.label("_s1_mean_t2")
    a.cmp_reg(10, 20)
    a.b_cond("hs", "_s1_mean_xnext")
    a.add_reg(12, 11, 10)
    a.ldr_d_idx(0, 24, 12)
    a.fsub_d(0, 0, 8)
    a.str_d_idx(0, 25, 12)
    a.fmadd_d(11, 0, 0, 11)
    a.add_imm(10, 10, 1)
    a.b("_s1_mean_t2")
    a.label("_s1_mean_xnext")
    a.add_imm(9, 9, 1)
    a.b("_s1_mean_x")

    a.label("_s1_mean_done")
    # Save frob2 in d15 -> spill to S_SVDR2 temporarily
    a.str_d(11, SP, S_SVDR2)

    # 1c. G = Z^T Z (T x T)
    a.ldr_x(27, SP, P_G)
    a.movz(9, 0)  # i = 0..T-1
    a.label("_s1_g_i")
    a.cmp_reg(9, 20)
    a.b_cond("hs", "_s1_g_done")
    a.mov_reg(10, 9)  # j = i..T-1 (symmetric!)
    a.label("_s1_g_j")
    a.cmp_reg(10, 20)
    a.b_cond("hs", "_s1_g_inext")
    a.fmov_dx(8, XZR)
    a.movz(11, 0)  # x = 0..A-1
    a.label("_s1_g_x")
    a.cmp_reg(11, 19)
    a.b_cond("hs", "_s1_g_xend")
    a.mul(12, 11, 20)
    a.add_reg(13, 12, 9)
    a.add_reg(14, 12, 10)
    a.ldr_d_idx(0, 25, 13)
    a.ldr_d_idx(1, 25, 14)
    a.fmadd_d(8, 0, 1, 8)
    a.add_imm(11, 11, 1)
    a.b("_s1_g_x")
    a.label("_s1_g_xend")
    a.mul(12, 9, 20); a.add_reg(12, 12, 10); a.str_d_idx(8, 27, 12)
    a.mul(12, 10, 20); a.add_reg(12, 12, 9); a.str_d_idx(8, 27, 12)
    a.add_imm(10, 10, 1)
    a.b("_s1_g_j")
    a.label("_s1_g_inext")
    a.add_imm(9, 9, 1)
    a.b("_s1_g_i")

    a.label("_s1_g_done")
    # 1d. Power iteration on G (64 iterations), init v[t] = t - 0.5*(T-1)
    a.ldr_x(22, SP, P_TMPV)
    a.ldr_x(23, SP, P_TMPW)
    a.sub_imm(0, 20, 1); a.ucvtf_dx(1, 0)
    a.ldr_d(2, 28, cp.off("half")); a.fmul_d(1, 1, 2)  # 0.5*(T-1)
    a.fmov_dx(8, XZR)  # norm^2
    a.movz(9, 0)
    a.label("_s1_vinit")
    a.cmp_reg(9, 20)
    a.b_cond("hs", "_s1_vnorm")
    a.ucvtf_dx(0, 9); a.fsub_d(0, 0, 1)
    a.str_d_idx(0, 22, 9)
    a.fmadd_d(8, 0, 0, 8)
    a.add_imm(9, 9, 1)
    a.b("_s1_vinit")
    a.label("_s1_vnorm")
    a.fsqrt_d(8, 8)
    a.movz(9, 0)
    a.label("_s1_vdiv")
    a.cmp_reg(9, 20)
    a.b_cond("hs", "_s1_pi_start")
    a.ldr_d_idx(0, 22, 9); a.fdiv_d(0, 0, 8); a.str_d_idx(0, 22, 9)
    a.add_imm(9, 9, 1)
    a.b("_s1_vdiv")

    a.label("_s1_pi_start")
    a.movz(15, 0)  # iter = 0..63
    a.label("_s1_pi_iter")
    a.cmp_imm(15, 64)
    a.b_cond("hs", "_s1_pi_done")
    a.fmov_dx(8, XZR)  # ||w||^2
    a.movz(9, 0)
    a.label("_s1_pi_i")
    a.cmp_reg(9, 20)
    a.b_cond("hs", "_s1_pi_norm")
    a.mul(11, 9, 20)
    a.fmov_dx(9, XZR)
    a.movz(10, 0)
    a.label("_s1_pi_j")
    a.cmp_reg(10, 20)
    a.b_cond("hs", "_s1_pi_jend")
    a.add_reg(12, 11, 10)
    a.ldr_d_idx(0, 27, 12)
    a.ldr_d_idx(1, 22, 10)
    a.fmadd_d(9, 0, 1, 9)
    a.add_imm(10, 10, 1)
    a.b("_s1_pi_j")
    a.label("_s1_pi_jend")
    a.str_d_idx(9, 23, 9)
    a.fmadd_d(8, 9, 9, 8)
    a.add_imm(9, 9, 1)
    a.b("_s1_pi_i")
    a.label("_s1_pi_norm")
    a.fsqrt_d(8, 8)
    a.fcmp_d_zero(8)
    a.b_cond("le", "_s1_pi_done")
    a.movz(9, 0)
    a.label("_s1_pi_upd")
    a.cmp_reg(9, 20)
    a.b_cond("hs", "_s1_pi_next")
    a.ldr_d_idx(0, 23, 9); a.fdiv_d(0, 0, 8); a.str_d_idx(0, 22, 9)
    a.add_imm(9, 9, 1)
    a.b("_s1_pi_upd")
    a.label("_s1_pi_next")
    a.add_imm(15, 15, 1)
    a.b("_s1_pi_iter")

    a.label("_s1_pi_done")
    # 1e. u = Z v (into P_TMPU), sigma1 = ||u||, normalize u, S_b = sum(u)
    a.ldr_x(24, SP, P_TMPU)
    a.fmov_dx(8, XZR)  # ||u||^2
    a.movz(9, 0)
    a.label("_s1_u_x")
    a.cmp_reg(9, 19)
    a.b_cond("hs", "_s1_u_norm")
    a.mul(11, 9, 20)
    a.fmov_dx(9, XZR)
    a.movz(10, 0)
    a.label("_s1_u_t")
    a.cmp_reg(10, 20)
    a.b_cond("hs", "_s1_u_tend")
    a.add_reg(12, 11, 10)
    a.ldr_d_idx(0, 25, 12)
    a.ldr_d_idx(1, 22, 10)
    a.fmadd_d(9, 0, 1, 9)
    a.add_imm(10, 10, 1)
    a.b("_s1_u_t")
    a.label("_s1_u_tend")
    a.str_d_idx(9, 24, 9)
    a.fmadd_d(8, 9, 9, 8)
    a.add_imm(9, 9, 1)
    a.b("_s1_u_x")

    a.label("_s1_u_norm")
    a.fsqrt_d(10, 8)  # d10 = sigma1
    # Reject zero-rank (time-invariant) mortality panel early with deterministic EXIT_NONFINITE_OUTPUT (25)!
    a.fcmp_d_zero(10)
    a.b_cond("gt", "_s1_sig_ok")
    exit_code(EXIT_NONFINITE_OUTPUT)
    a.label("_s1_sig_ok")
    a.str_d(10, SP, S_SIGMA1)
    # svd_r2 = sigma1^2 / frob2
    a.ldr_d(11, SP, S_SVDR2)
    a.fcmp_d_zero(11)
    a.b_cond("gt", "_s1_r2_div")
    a.ldr_d(11, 28, cp.off("one"))
    a.b("_s1_r2_st")
    a.label("_s1_r2_div")
    a.fdiv_d(11, 8, 11)
    a.label("_s1_r2_st")
    a.str_d(11, SP, S_SVDR2)

    # Normalize u /= sigma1 and sum S_b
    a.fmov_dx(9, XZR)  # S_b
    a.movz(11, 0)
    a.label("_s1_un_loop")
    a.cmp_reg(11, 19)
    a.b_cond("hs", "_s1_un_done")
    a.ldr_d_idx(0, 24, 11); a.fdiv_d(0, 0, 10); a.str_d_idx(0, 24, 11)
    a.fadd_d(9, 9, 0)
    a.add_imm(11, 11, 1)
    a.b("_s1_un_loop")

    a.label("_s1_un_done")
    # Reject degenerate S_b == 0 early with deterministic EXIT_NONFINITE_OUTPUT (25)!
    a.fabs_d(0, 9)
    a.fcmp_d_zero(0)
    a.b_cond("gt", "_s1_sb_ok")
    exit_code(EXIT_NONFINITE_OUTPUT)
    a.label("_s1_sb_ok")
    # Canonical sign: if S_b < 0, negate u, v, S_b
    a.fcmp_d_zero(9)
    a.b_cond("ge", "_s1_sign_ok")
    a.fneg_d(9, 9)
    a.movz(11, 0)
    a.label("_s1_negu")
    a.cmp_reg(11, 19); a.b_cond("hs", "_s1_negv_init")
    a.ldr_d_idx(0, 24, 11); a.fneg_d(0, 0); a.str_d_idx(0, 24, 11)
    a.add_imm(11, 11, 1); a.b("_s1_negu")
    a.label("_s1_negv_init")
    a.movz(11, 0)
    a.label("_s1_negv")
    a.cmp_reg(11, 20); a.b_cond("hs", "_s1_sign_ok")
    a.ldr_d_idx(0, 22, 11); a.fneg_d(0, 0); a.str_d_idx(0, 22, 11)
    a.add_imm(11, 11, 1); a.b("_s1_negv")

    a.label("_s1_sign_ok")
    # b_lc[x] = u[x] / S_b; k_svd[t] = sigma1 * S_b * v[t], centered
    a.ldr_x(25, SP, P_BLC)
    a.ldr_x(26, SP, P_KSVD)
    a.movz(11, 0)
    a.label("_s1_blc")
    a.cmp_reg(11, 19); a.b_cond("hs", "_s1_ksvd_init")
    a.ldr_d_idx(0, 24, 11); a.fdiv_d(0, 0, 9); a.str_d_idx(0, 25, 11)
    a.add_imm(11, 11, 1); a.b("_s1_blc")

    a.label("_s1_ksvd_init")
    a.fmul_d(12, 10, 9)  # sigma1 * S_b
    a.fmov_dx(13, XZR)   # sum k_svd
    a.movz(11, 0)
    a.label("_s1_ksvd")
    a.cmp_reg(11, 20); a.b_cond("hs", "_s1_ksvd_cen")
    a.ldr_d_idx(0, 22, 11); a.fmul_d(0, 0, 12); a.str_d_idx(0, 26, 11)
    a.fadd_d(13, 13, 0)
    a.add_imm(11, 11, 1); a.b("_s1_ksvd")
    a.label("_s1_ksvd_cen")
    a.ucvtf_dx(14, 20); a.fdiv_d(13, 13, 14)
    a.ldr_x(27, SP, P_KLC2)
    a.movz(11, 0)
    a.label("_s1_ksvd_sub")
    a.cmp_reg(11, 20); a.b_cond("hs", "_stage2")
    a.ldr_d_idx(0, 26, 11); a.fsub_d(0, 0, 13)
    a.str_d_idx(0, 26, 11)
    a.str_d_idx(0, 27, 11)  # init k_lc2 = k_svd
    a.add_imm(11, 11, 1); a.b("_s1_ksvd_sub")

    # ------------------------------------------------------------------
    # STAGE 2: Lee-Carter (1992) Stage-2 Exact Death-Count NR
    # ------------------------------------------------------------------
    a.label("_stage2")
    a.ldr_x(22, SP, P_D)
    a.ldr_x(23, SP, P_E)
    a.ldr_x(24, SP, P_ALC)
    a.ldr_x(25, SP, P_BLC)
    a.ldr_x(26, SP, P_DTOT)
    a.ldr_x(27, SP, P_KLC2)

    # Compute D_tot[t] = sum_x D[x, t]
    a.movz(10, 0)
    a.label("_s2_dtot_t")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s2_nr_start")
    a.fmov_dx(8, XZR)
    a.movz(9, 0)
    a.label("_s2_dtot_x")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s2_dtot_st")
    a.mul(11, 9, 20); a.add_reg(11, 11, 10)
    a.ldr_d_idx(0, 22, 11); a.fadd_d(8, 8, 0)
    a.add_imm(9, 9, 1); a.b("_s2_dtot_x")
    a.label("_s2_dtot_st")
    a.str_d_idx(8, 26, 10)
    a.add_imm(10, 10, 1); a.b("_s2_dtot_t")

    a.label("_s2_nr_start")
    a.movz(10, 0)  # t = 0..T-1
    a.label("_s2_tloop")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s2_recenter")
    a.ldr_d_idx(8, 27, 10)   # d8 = kt
    a.ldr_d_idx(9, 26, 10)   # d9 = D_tot[t]
    a.movz(15, 0)  # iter = 0..29
    a.label("_s2_iter")
    a.cmp_imm(15, 30); a.b_cond("hs", "_s2_tst")
    a.fmov_dx(10, XZR)  # d10 = sum_dh
    a.fmov_dx(11, XZR)  # d11 = sum_b_dh
    a.movz(9, 0)
    a.label("_s2_xloop")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s2_upd")
    a.ldr_d_idx(1, 24, 9)   # a[x]
    a.ldr_d_idx(2, 25, 9)   # b[x]
    a.fmadd_d(0, 2, 8, 1)   # a + b*kt
    a.dup_2d_elem(0, 0, 0)
    a.bl("_exp_2d")         # d0 = exp(a + b*kt)
    a.mul(11, 9, 20); a.add_reg(11, 11, 10)
    a.ldr_d_idx(1, 23, 11)  # E[x,t]
    a.fmul_d(0, 0, 1)       # dh
    a.fadd_d(10, 10, 0)
    a.ldr_d_idx(2, 25, 9)   # b[x]
    a.fmadd_d(11, 2, 0, 11)
    a.add_imm(9, 9, 1); a.b("_s2_xloop")

    a.label("_s2_upd")
    a.fsub_d(0, 10, 9)      # f_val = sum_dh - D_tot
    a.fabs_d(1, 0)
    a.ldr_d(2, 28, cp.off("tol_1e12"))
    a.fmul_d(2, 2, 9)
    a.fcmp_d(1, 2); a.b_cond("le", "_s2_tst")
    a.fabs_d(1, 11)
    a.ldr_d(2, 28, cp.off("tiny_1e30"))
    a.fcmp_d(1, 2); a.b_cond("lt", "_s2_tst")
    a.fdiv_d(0, 0, 11)      # step = f / fp
    a.ldr_d(2, 28, cp.off("clip_50"))
    a.fmin_d(0, 0, 2)
    a.fneg_d(2, 2)
    a.fmax_d(0, 0, 2)
    a.fsub_d(8, 8, 0)       # kt -= step
    a.add_imm(15, 15, 1); a.b("_s2_iter")

    a.label("_s2_tst")
    a.str_d_idx(8, 27, 10)
    a.add_imm(10, 10, 1); a.b("_s2_tloop")

    a.label("_s2_recenter")
    # k_bar = mean(k_lc2), a_lc += b_lc * k_bar, k_lc2 -= k_bar
    a.fmov_dx(8, XZR)
    a.movz(10, 0)
    a.label("_s2_kbar")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s2_kbar_div")
    a.ldr_d_idx(0, 27, 10); a.fadd_d(8, 8, 0)
    a.add_imm(10, 10, 1); a.b("_s2_kbar")
    a.label("_s2_kbar_div")
    a.ucvtf_dx(1, 20); a.fdiv_d(8, 8, 1)  # k_bar
    a.movz(9, 0)
    a.label("_s2_ashift")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s2_kshift_init")
    a.ldr_d_idx(0, 24, 9); a.ldr_d_idx(1, 25, 9)
    a.fmadd_d(0, 1, 8, 0); a.str_d_idx(0, 24, 9)
    a.add_imm(9, 9, 1); a.b("_s2_ashift")
    a.label("_s2_kshift_init")
    a.movz(10, 0)
    a.label("_s2_kshift")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s2_metrics")
    a.ldr_d_idx(0, 27, 10); a.fsub_d(0, 0, 8); a.str_d_idx(0, 27, 10)
    a.add_imm(10, 10, 1); a.b("_s2_kshift")

    a.label("_s2_metrics")
    # Compute max_death_match_rel_err across t = 0..T-1
    a.fmov_dx(12, XZR)  # max_err
    a.movz(10, 0)
    a.label("_s2_m_t")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s2_m_done")
    a.ldr_d_idx(8, 27, 10)
    a.fmov_dx(9, XZR)
    a.movz(9, 0)
    a.label("_s2_m_x")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s2_m_tend")
    a.ldr_d_idx(1, 24, 9); a.ldr_d_idx(2, 25, 9)
    a.fmadd_d(0, 2, 8, 1); a.dup_2d_elem(0, 0, 0); a.bl("_exp_2d")
    a.mul(11, 9, 20); a.add_reg(11, 11, 10)
    a.ldr_d_idx(1, 23, 11); a.fmadd_d(9, 0, 1, 9)
    a.add_imm(9, 9, 1); a.b("_s2_m_x")
    a.label("_s2_m_tend")
    a.ldr_d_idx(1, 26, 10)
    a.fsub_d(0, 9, 1); a.fabs_d(0, 0); a.fdiv_d(0, 0, 1)
    a.fmax_d(12, 12, 0)
    a.add_imm(10, 10, 1); a.b("_s2_m_t")
    a.label("_s2_m_done")
    a.str_d(12, SP, S_MAX_DMERR)

    # Deviance LC2
    a.mov_reg(0, 22); a.mov_reg(1, 23); a.mov_reg(2, 24); a.mov_reg(3, 25)
    a.mov_reg(4, 27); a.mov_reg(5, 19); a.mov_reg(6, 20)
    a.bl("_poisson_deviance")
    a.str_d(0, SP, S_DEV_LC2)

    # ------------------------------------------------------------------
    # STAGE 3: Brouhns-Denuit-Vermunt (2002) Poisson Bilinear MLE (NEON!)
    # ------------------------------------------------------------------
    a.mrs_cntvct(0); a.str_x(0, SP, S_TBDV0)

    # Copy a_lc2 -> a_bdv, b_lc2 -> b_bdv, k_lc2 -> k_bdv
    a.ldr_x(24, SP, P_ABDV)
    a.ldr_x(25, SP, P_BBDV)
    a.ldr_x(26, SP, P_KBDV)
    a.ldr_x(0, SP, P_ALC); a.ldr_x(1, SP, P_BLC); a.ldr_x(2, SP, P_KLC2)
    a.movz(9, 0)
    a.label("_s3_cp_a")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s3_cp_k_init")
    a.ldr_d_idx(0, 0, 9); a.str_d_idx(0, 24, 9)
    a.ldr_d_idx(0, 1, 9); a.str_d_idx(0, 25, 9)
    a.add_imm(9, 9, 1); a.b("_s3_cp_a")
    a.label("_s3_cp_k_init")
    a.movz(9, 0)
    a.label("_s3_cp_k")
    a.cmp_reg(9, 20); a.b_cond("hs", "_s3_main")
    a.ldr_d_idx(0, 2, 9); a.str_d_idx(0, 26, 9)
    a.add_imm(9, 9, 1); a.b("_s3_cp_k")

    a.label("_s3_main")
    # Pin exp constants in v16..v31 so BDV uses fast NEON 2-wide/8-wide _exp!
    # Wait: we can process 2 columns t, t+1 at a time in step 1 & 3 (2D NEON _exp_2d)
    # and 2 ages x, x+1 at a time in step 2 (2D NEON _exp_2d) — super clean & fast!
    a.ldr_x(21, SP, S_NBDV)
    a.movz(15, 0)  # iter = 0..n_bdv_iter-1
    a.label("_s3_iter")
    a.cmp_reg(15, 21); a.b_cond("hs", "_s3_done")

    # 3.1 Update a_bdv[x] for x = 0..A-1 (vectorized 2-wide across t!)
    a.movz(9, 0)
    a.label("_s3_a_x")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s3_k_start")
    a.ldr_d_idx(8, 24, 9); a.dup_2d_elem(8, 8, 0)   # v8 = {a[x], a[x]}
    a.ldr_d_idx(9, 25, 9); a.dup_2d_elem(9, 9, 0)   # v9 = {b[x], b[x]}
    a.dup_2d_gpr(10, XZR)  # num_a
    a.dup_2d_gpr(11, XZR)  # den_a
    a.mul(11, 9, 20)       # row base = x * T
    a.movz(10, 0)
    a.label("_s3_a_t")
    a.add_imm(12, 10, 1)
    a.cmp_reg(12, 20); a.b_cond("hs", "_s3_a_tail")
    a.add_reg(0, 26, 10, lsl=3); a.ldr_q(1, 0, 0)    # k[t..t+1]
    a.mov_16b(0, 8); a.fmla_2d(0, 9, 1)              # a + b*k
    a.bl("_exp_2d")
    a.add_reg(13, 11, 10)
    a.add_reg(1, 23, 13, lsl=3); a.ldr_q(1, 1, 0)    # E[x, t..t+1]
    a.add_reg(2, 22, 13, lsl=3); a.ldr_q(2, 2, 0)    # D[x, t..t+1]
    a.fmul_2d(0, 0, 1)                                # D_hat
    a.fsub_2d(2, 2, 0)                                # D - D_hat
    a.fadd_2d(10, 10, 2)
    a.fadd_2d(11, 11, 0)
    a.add_imm(10, 10, 2); a.b("_s3_a_t")

    a.label("_s3_a_tail")
    a.faddp_d(10, 10)
    a.faddp_d(11, 11)
    a.cmp_reg(10, 20); a.b_cond("hs", "_s3_a_upd")
    a.ldr_d_idx(1, 26, 10)
    a.fmadd_d(0, 9, 1, 8); a.dup_2d_elem(0, 0, 0); a.bl("_exp_2d")
    a.add_reg(13, 11, 10)
    a.ldr_d_idx(1, 23, 13); a.ldr_d_idx(2, 22, 13)
    a.fmul_d(0, 0, 1); a.fsub_d(2, 2, 0)
    a.fadd_d(10, 10, 2); a.fadd_d(11, 11, 0)

    a.label("_s3_a_upd")
    a.ldr_d(1, 28, cp.off("tiny_1e30")); a.fmax_d(11, 11, 1)
    a.fdiv_d(0, 10, 11)
    a.ldr_d(1, 28, cp.off("clip_2")); a.fmin_d(0, 0, 1); a.fneg_d(1, 1); a.fmax_d(0, 0, 1)
    a.fadd_d(8, 8, 0); a.str_d_idx(8, 24, 9)
    a.add_imm(9, 9, 1); a.b("_s3_a_x")

    # 3.2 Update k_bdv[t] for t = 0..T-1 (vectorized 2-wide across x!) + recenter
    a.label("_s3_k_start")
    a.fmov_dx(12, XZR)  # sum k_bdv
    a.movz(10, 0)
    a.label("_s3_k_t")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s3_k_recenter")
    a.ldr_d_idx(8, 26, 10); a.dup_2d_elem(8, 8, 0)   # v8 = {k[t], k[t]}
    a.dup_2d_gpr(10, XZR)  # num_k
    a.dup_2d_gpr(11, XZR)  # den_k
    a.movz(9, 0)
    a.label("_s3_k_x")
    a.add_imm(12, 9, 1)
    a.cmp_reg(12, 19); a.b_cond("hs", "_s3_k_tail")
    a.add_reg(0, 24, 9, lsl=3); a.ldr_q(0, 0, 0)     # a[x..x+1]
    a.add_reg(1, 25, 9, lsl=3); a.ldr_q(9, 1, 0)     # v9 = b[x..x+1]
    a.fmla_2d(0, 9, 8)
    a.bl("_exp_2d")
    # Gather E[x,t], E[x+1,t] and D[x,t], D[x+1,t]
    a.mul(13, 9, 20); a.add_reg(13, 13, 10)
    a.add_reg(14, 13, 20)
    a.ldr_x_idx(1, 23, 13); a.ldr_x_idx(2, 23, 14)
    a.ins_d_gpr(1, 0, 1); a.ins_d_gpr(1, 1, 2)       # v1 = E
    a.ldr_x_idx(3, 22, 13); a.ldr_x_idx(4, 22, 14)
    a.ins_d_gpr(2, 0, 3); a.ins_d_gpr(2, 1, 4)       # v2 = D
    a.fmul_2d(0, 0, 1)                                # D_hat
    a.fsub_2d(2, 2, 0)                                # D - D_hat
    a.fmla_2d(10, 9, 2)                               # num += b*(D - D_hat)
    a.fmul_2d(3, 9, 9)                                # b^2
    a.fmla_2d(11, 3, 0)                               # den += b^2 * D_hat
    a.add_imm(9, 9, 2); a.b("_s3_k_x")

    a.label("_s3_k_tail")
    a.faddp_d(10, 10)
    a.faddp_d(11, 11)
    a.cmp_reg(9, 19); a.b_cond("hs", "_s3_k_upd")
    a.ldr_d_idx(0, 24, 9); a.ldr_d_idx(9, 25, 9)
    a.fmadd_d(0, 9, 8, 0); a.dup_2d_elem(0, 0, 0); a.bl("_exp_2d")
    a.mul(13, 9, 20); a.add_reg(13, 13, 10)
    a.ldr_d_idx(1, 23, 13); a.ldr_d_idx(2, 22, 13)
    a.fmul_d(0, 0, 1); a.fsub_d(2, 2, 0)
    a.fmadd_d(10, 9, 2, 10)
    a.fmul_d(3, 9, 9); a.fmadd_d(11, 3, 0, 11)

    a.label("_s3_k_upd")
    a.ldr_d(1, 28, cp.off("tiny_1e30")); a.fmax_d(11, 11, 1)
    a.fdiv_d(0, 10, 11)
    a.ldr_d(1, 28, cp.off("clip_20")); a.fmin_d(0, 0, 1); a.fneg_d(1, 1); a.fmax_d(0, 0, 1)
    a.fadd_d(8, 8, 0); a.str_d_idx(8, 26, 10)
    a.fadd_d(12, 12, 8)
    a.add_imm(10, 10, 1); a.b("_s3_k_t")

    a.label("_s3_k_recenter")
    a.ucvtf_dx(1, 20); a.fdiv_d(12, 12, 1)  # k_bar
    a.movz(9, 0)
    a.label("_s3_kr_a")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s3_kr_k_init")
    a.ldr_d_idx(0, 24, 9); a.ldr_d_idx(1, 25, 9)
    a.fmadd_d(0, 1, 12, 0); a.str_d_idx(0, 24, 9)
    a.add_imm(9, 9, 1); a.b("_s3_kr_a")
    a.label("_s3_kr_k_init")
    a.movz(10, 0)
    a.label("_s3_kr_k")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s3_b_start")
    a.ldr_d_idx(0, 26, 10); a.fsub_d(0, 0, 12); a.str_d_idx(0, 26, 10)
    a.add_imm(10, 10, 1); a.b("_s3_kr_k")

    # 3.3 Update b_bdv[x] for x = 0..A-1 (vectorized 2-wide across t!) + renormalize sum(b) = 1
    a.label("_s3_b_start")
    a.fmov_dx(12, XZR)  # sum b_bdv
    a.movz(9, 0)
    a.label("_s3_b_x")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s3_b_renorm")
    a.ldr_d_idx(8, 24, 9); a.dup_2d_elem(8, 8, 0)
    a.ldr_d_idx(9, 25, 9); a.dup_2d_elem(9, 9, 0)
    a.dup_2d_gpr(10, XZR)  # num_b
    a.dup_2d_gpr(11, XZR)  # den_b
    a.mul(11, 9, 20)
    a.movz(10, 0)
    a.label("_s3_b_t")
    a.add_imm(12, 10, 1)
    a.cmp_reg(12, 20); a.b_cond("hs", "_s3_b_tail")
    a.add_reg(0, 26, 10, lsl=3); a.ldr_q(13, 0, 0)   # v13 = k[t..t+1]
    a.mov_16b(0, 8); a.fmla_2d(0, 9, 13)
    a.bl("_exp_2d")
    a.add_reg(13, 11, 10)
    a.add_reg(1, 23, 13, lsl=3); a.ldr_q(1, 1, 0)    # E
    a.add_reg(2, 22, 13, lsl=3); a.ldr_q(2, 2, 0)    # D
    a.fmul_2d(0, 0, 1)                                # D_hat
    a.fsub_2d(2, 2, 0)                                # D - D_hat
    a.fmla_2d(10, 13, 2)                              # num += k*(D - D_hat)
    a.fmul_2d(3, 13, 13)                              # k^2
    a.fmla_2d(11, 3, 0)                               # den += k^2 * D_hat
    a.add_imm(10, 10, 2); a.b("_s3_b_t")

    a.label("_s3_b_tail")
    a.faddp_d(10, 10)
    a.faddp_d(11, 11)
    a.cmp_reg(10, 20); a.b_cond("hs", "_s3_b_upd")
    a.ldr_d_idx(13, 26, 10)
    a.fmadd_d(0, 9, 13, 8); a.dup_2d_elem(0, 0, 0); a.bl("_exp_2d")
    a.add_reg(13, 11, 10)
    a.ldr_d_idx(1, 23, 13); a.ldr_d_idx(2, 22, 13)
    a.fmul_d(0, 0, 1); a.fsub_d(2, 2, 0)
    a.fmadd_d(10, 13, 2, 10)
    a.fmul_d(3, 13, 13); a.fmadd_d(11, 3, 0, 11)

    a.label("_s3_b_upd")
    a.ldr_d(1, 28, cp.off("tiny_1e30")); a.fmax_d(11, 11, 1)
    a.fdiv_d(0, 10, 11)
    a.ldr_d(1, 28, cp.off("clip_05")); a.fmin_d(0, 0, 1); a.fneg_d(1, 1); a.fmax_d(0, 0, 1)
    a.fadd_d(9, 9, 0); a.str_d_idx(9, 25, 9)
    a.fadd_d(12, 12, 9)
    a.add_imm(9, 9, 1); a.b("_s3_b_x")

    a.label("_s3_b_renorm")
    a.fabs_d(0, 12)
    a.fcmp_d_zero(0)
    a.b_cond("gt", "_s3_bsum_ok")
    exit_code(EXIT_NONFINITE_OUTPUT)
    a.label("_s3_bsum_ok")
    a.movz(9, 0)
    a.label("_s3_br_b")
    a.cmp_reg(9, 19); a.b_cond("hs", "_s3_br_k_init")
    a.ldr_d_idx(0, 25, 9); a.fdiv_d(0, 0, 12); a.str_d_idx(0, 25, 9)
    a.add_imm(9, 9, 1); a.b("_s3_br_b")
    a.label("_s3_br_k_init")
    a.movz(10, 0)
    a.label("_s3_br_k")
    a.cmp_reg(10, 20); a.b_cond("hs", "_s3_iter_next")
    a.ldr_d_idx(0, 26, 10); a.fmul_d(0, 0, 12); a.str_d_idx(0, 26, 10)
    a.add_imm(10, 10, 1); a.b("_s3_br_k")

    a.label("_s3_iter_next")
    a.add_imm(15, 15, 1); a.b("_s3_iter")

    a.label("_s3_done")
    a.mrs_cntvct(0); a.str_x(0, SP, S_TBDV1)

    # Deviance BDV
    a.mov_reg(0, 22); a.mov_reg(1, 23); a.mov_reg(2, 24); a.mov_reg(3, 25)
    a.mov_reg(4, 26); a.mov_reg(5, 19); a.mov_reg(6, 20)
    a.bl("_poisson_deviance")
    a.str_d(0, SP, S_DEV_BDV)

    # Base-year (T-1) observed & fitted life expectancy + static annuity (use P_TMPU for mx vec)
    a.ldr_x(27, SP, P_TMPU)
    a.sub_imm(10, 20, 1)  # T - 1
    a.movz(9, 0)
    a.label("_base_obs_mx")
    a.cmp_reg(9, 19); a.b_cond("hs", "_base_obs_call")
    a.mul(11, 9, 20); a.add_reg(11, 11, 10)
    a.ldr_d_idx(0, 22, 11); a.ldr_d_idx(1, 23, 11); a.fdiv_d(0, 0, 1)
    a.str_d_idx(0, 27, 9)
    a.add_imm(9, 9, 1); a.b("_base_obs_mx")
    a.label("_base_obs_call")
    a.mov_reg(0, 27); a.mov_reg(1, 19); a.ldr_x(2, SP, S_XANN)
    a.bl("_life_expectancy_scalar")
    a.ldr_x(12, SP, S_OUT_BUF)
    a.str_d(0, 12, 64 + 7 * 8)   # base_e0_obs
    a.str_d(1, 12, 64 + 8 * 8)   # base_e65_obs

    # Base-year fitted mx_fit[x] = exp(a_bdv[x] + b_bdv[x] * k_bdv[T-1])
    a.ldr_d_idx(8, 26, 10)
    a.movz(9, 0)
    a.label("_base_fit_mx")
    a.cmp_reg(9, 19); a.b_cond("hs", "_base_fit_call")
    a.ldr_d_idx(1, 24, 9); a.ldr_d_idx(2, 25, 9)
    a.fmadd_d(0, 2, 8, 1); a.dup_2d_elem(0, 0, 0); a.bl("_exp_2d")
    a.str_d_idx(0, 27, 9)
    a.add_imm(9, 9, 1); a.b("_base_fit_mx")
    a.label("_base_fit_call")
    a.mov_reg(0, 27); a.mov_reg(1, 19); a.ldr_x(2, SP, S_XANN)
    a.bl("_life_expectancy_scalar")
    a.ldr_x(12, SP, S_OUT_BUF)
    a.str_d(0, 12, 64 + 9 * 8)   # base_e0_fit
    a.str_d(1, 12, 64 + 10 * 8)  # base_e65_fit

    # v_disc = 1 / (1 + r), precompute v_pow[0..A-1] = v^{k+1}, compute base_a65_static
    a.ldr_d(0, 28, cp.off("one"))
    a.ldr_d(1, SP, S_DISC)
    a.fadd_d(1, 0, 1)
    a.fdiv_d(0, 0, 1)            # v_disc
    a.str_d(0, SP, S_VDISC)
    a.ldr_x(13, SP, P_VPOW)
    a.fmov_dd(1, 0)              # vk = v^1
    a.movz(9, 0)
    a.label("_vpow_loop")
    a.cmp_reg(9, 19); a.b_cond("hs", "_vpow_done")
    a.str_d_idx(1, 13, 9)
    a.fmul_d(1, 1, 0)
    a.add_imm(9, 9, 1); a.b("_vpow_loop")
    a.label("_vpow_done")

    a.mov_reg(0, 27); a.mov_reg(1, 19); a.ldr_x(2, SP, S_XANN); a.ldr_d(0, SP, S_VDISC)
    a.bl("_static_annuity_scalar")
    a.ldr_x(12, SP, S_OUT_BUF)
    a.str_d(0, 12, 64 + 11 * 8)  # base_a65_static

    # ------------------------------------------------------------------
    # STAGE 4: RWD + 8-Path L1-Streaming NEON Monte Carlo Longevity Fan
    # ------------------------------------------------------------------
    a.mrs_cntvct(0); a.str_x(0, SP, S_TMC0)

    # Fit RWD: mu = (k[T-1] - k[0]) / (T-1), var = sum((dk - mu)^2)/(T-2), se_mu = sigma / sqrt(T-1)
    a.sub_imm(10, 20, 1)  # T - 1
    a.ldr_d_idx(0, 26, 10)
    a.ldr_d(1, 26, 0)
    a.fsub_d(0, 0, 1)
    a.ucvtf_dx(2, 10)
    a.fdiv_d(8, 0, 2)  # d8 = rwd_mu
    a.str_d(8, SP, S_RWD_MU)

    a.fmov_dx(9, XZR)  # sum_sq
    a.movz(11, 1)
    a.label("_rwd_var")
    a.cmp_reg(11, 20); a.b_cond("hs", "_rwd_sig")
    a.sub_imm(12, 11, 1)
    a.ldr_d_idx(0, 26, 11); a.ldr_d_idx(1, 26, 12)
    a.fsub_d(0, 0, 1); a.fsub_d(0, 0, 8)
    a.fmadd_d(9, 0, 0, 9)
    a.add_imm(11, 11, 1); a.b("_rwd_var")

    a.label("_rwd_sig")
    a.sub_imm(11, 20, 2)  # T - 2 (>= 1 since T >= 3)
    a.ucvtf_dx(1, 11)
    a.fdiv_d(9, 9, 1)
    a.fmov_dx(0, XZR); a.fmax_d(9, 9, 0)
    a.fsqrt_d(9, 9)       # d9 = rwd_sigma
    a.str_d(9, SP, S_RWD_SIG)
    a.fsqrt_d(2, 2)       # sqrt(T - 1)
    a.fdiv_d(10, 9, 2)    # rwd_se_mu
    a.str_d(10, SP, S_RWD_SEMU)

    # Zero k_proj_mean[0..H-1] and k_proj_sumsq[0..H-1]
    a.ldr_x(11, SP, P_KPM)
    a.ldr_x(12, SP, P_KPSQ)
    a.ldr_x(13, SP, S_H)
    a.movz(9, 0)
    a.label("_mc_zk")
    a.cmp_reg(9, 13); a.b_cond("hs", "_mc_loop_init")
    a.str_x_idx(XZR, 11, 9); a.str_x_idx(XZR, 12, 9)
    a.add_imm(9, 9, 1); a.b("_mc_zk")

    # Main 8-path streaming chunk loop: x19 = m = 0, 8, 16, ... < M
    a.label("_mc_loop_init")
    # Pre-pin all 16 exp constants into v16..v31 BEFORE the chunk loop?
    # Note: _ln_2d and _cos_sin_2d only clobber v0..v7, NEVER v8..v31!
    # So pinning v16..v31 ONCE right here keeps them pinned across ALL 100,000 PATHS!!
    emit_pin_exp_consts(a, cp)

    a.movz(19, 0)  # m = 0
    a.label("_mc_chunk")
    a.ldr_x(20, SP, S_M)
    a.cmp_reg(19, 20); a.b_cond("hs", "_mc_quantiles")

    # Active lane count in this chunk: x21 = min(8, M - m)
    a.sub_reg(21, 20, 19)
    a.cmp_imm(21, 8)
    a.b_cond("ls", "_mc_act_ok")
    a.movz(21, 8)
    a.label("_mc_act_ok")

    # 4a. Initialize 8 SplitMix64 states via bijective SplitMix64 finalizer (zero stream overlap at seed=0!)
    a.ldr_x(0, SP, S_SEED)
    a.mov_imm64(1, 0x9E3779B97F4A7C15)
    a.mov_imm64(6, 0xBF58476D1CE4E5B9)
    a.mov_imm64(7, 0x94D049BB133111EB)
    a.add_imm(2, 19, 1)  # m + 1
    a.add_imm(5, SP, B_STATES)
    a.movz(3, 0)
    a.label("_mc_sinit")
    a.cmp_imm(3, 8); a.b_cond("hs", "_mc_draw_mu")
    a.mul(4, 2, 1)
    a.eor_reg(4, 0, 4)
    a.eor_reg(4, 4, 4, lsr=30)
    a.mul(4, 4, 6)
    a.eor_reg(4, 4, 4, lsr=27)
    a.mul(4, 4, 7)
    a.eor_reg(4, 4, 4, lsr=31)
    a.str_x_idx(4, 5, 3)
    a.add_imm(2, 2, 1)
    a.add_imm(3, 3, 1)
    a.b("_mc_sinit")

    # Call blazing 4-way interleaved NEON _boxmuller_8d(states, dst_cos, dst_sin)
    def emit_boxmuller_8(dst_cos_off: int, dst_sin_off: int, tag: str) -> None:
        _ = tag
        a.add_imm(0, SP, B_STATES)
        a.add_imm(1, SP, dst_cos_off)
        a.add_imm(2, SP, dst_sin_off)
        a.bl("_boxmuller_8d")

    # 4b. Draw z_mu (into B_MU) and z_spare (into B_SPARE), compute mu_path = rwd_mu + se_mu * z_mu
    a.label("_mc_draw_mu")
    emit_boxmuller_8(B_MU, B_SPARE, "mu")
    a.add_imm(0, SP, S_RWD_MU); a.ld1r_2d(8, 0)
    a.add_imm(0, SP, S_RWD_SEMU); a.ld1r_2d(9, 0)
    for p in range(4):
        a.ldr_q(0, SP, B_MU + p * 16)
        a.mov_16b(1, 8)
        a.fmla_2d(1, 9, 0)
        a.str_q(1, SP, B_MU + p * 16)

    # Init k_curr[0..7] = k_bdv[T-1]
    a.ldr_x(0, SP, P_KBDV)
    a.ldr_x(1, SP, S_T); a.sub_imm(1, 1, 1)
    a.add_reg(0, 0, 1, lsl=3)
    a.ld1r_2d(8, 0)
    for p in range(4):
        a.str_q(8, SP, B_KCURR + p * 16)

    # 4c. Simulate kappa trajectories h = 0..H-1 into L1-resident B_KCHUNK[h][0..7]
    # Note: has_spare starts True (h=0 uses B_SPARE, odd h draws new pair, even h uses B_SPARE!)
    a.ldr_x(22, SP, S_H)
    a.ldr_x(23, SP, P_KPM)
    a.ldr_x(24, SP, P_KPSQ)
    a.movz(25, 0)  # h = 0
    a.label("_mc_hloop")
    a.cmp_reg(25, 22); a.b_cond("hs", "_mc_cohort")
    # If (h & 1) == 0: eps is in B_SPARE; else draw pair (eps -> B_EPS, spare -> B_SPARE)
    a.movz(0, 1); a.and_reg(0, 25, 0)
    a.cbz(0, "_mc_use_spare")
    emit_boxmuller_8(B_EPS, B_SPARE, "step")
    a.add_imm(26, SP, B_EPS)
    a.b("_mc_step_k")
    a.label("_mc_use_spare")
    a.add_imm(26, SP, B_SPARE)

    a.label("_mc_step_k")
    a.add_imm(0, SP, S_RWD_SIG); a.ld1r_2d(10, 0)
    # dst = SP + B_KCHUNK + h*64
    a.lsl_imm(0, 25, 6)
    a.add_imm(1, SP, B_KCHUNK)
    a.add_reg(27, 1, 0)  # dst ptr for k_chunk[h]

    a.ldp_q(0, 1, SP, B_KCURR)
    a.ldp_q(2, 3, SP, B_KCURR + 32)
    a.ldp_q(4, 5, SP, B_MU)
    a.ldp_q(6, 7, SP, B_MU + 32)
    a.fadd_2d(0, 0, 4); a.fadd_2d(1, 1, 5); a.fadd_2d(2, 2, 6); a.fadd_2d(3, 3, 7)
    a.ldp_q(4, 5, 26, 0)
    a.ldp_q(6, 7, 26, 32)
    a.fmla_2d(0, 10, 4); a.fmla_2d(1, 10, 5); a.fmla_2d(2, 10, 6); a.fmla_2d(3, 10, 7)
    a.stp_q(0, 1, SP, B_KCURR); a.stp_q(2, 3, SP, B_KCURR + 32)
    a.stp_q(0, 1, 27, 0); a.stp_q(2, 3, 27, 32)

    # Accumulate active lanes (x21) into k_proj_mean[h] and k_proj_sumsq[h]
    a.cmp_imm(21, 8); a.b_cond("ne", "_mc_hacc_part")
    # Fast full-8-lane NEON reduction!
    a.fadd_2d(4, 0, 1); a.fadd_2d(5, 2, 3); a.fadd_2d(4, 4, 5); a.faddp_d(4, 4)
    a.fmul_2d(0, 0, 0); a.fmul_2d(1, 1, 1); a.fmul_2d(2, 2, 2); a.fmul_2d(3, 3, 3)
    a.fadd_2d(0, 0, 1); a.fadd_2d(2, 2, 3); a.fadd_2d(0, 0, 2); a.faddp_d(0, 0)
    a.ldr_d_idx(6, 23, 25); a.fadd_d(6, 6, 4); a.str_d_idx(6, 23, 25)
    a.ldr_d_idx(7, 24, 25); a.fadd_d(7, 7, 0); a.str_d_idx(7, 24, 25)
    a.b("_mc_hnext")

    a.label("_mc_hacc_part")
    a.ldr_d_idx(6, 23, 25)
    a.ldr_d_idx(7, 24, 25)
    a.movz(9, 0)
    a.label("_mc_hp_l")
    a.cmp_reg(9, 21); a.b_cond("hs", "_mc_hp_st")
    a.ldr_d_idx(0, 27, 9)
    a.fadd_d(6, 6, 0)
    a.fmadd_d(7, 0, 0, 7)
    a.add_imm(9, 9, 1); a.b("_mc_hp_l")
    a.label("_mc_hp_st")
    a.str_d_idx(6, 23, 25)
    a.str_d_idx(7, 24, 25)

    a.label("_mc_hnext")
    a.add_imm(25, 25, 1); a.b("_mc_hloop")

    # ------------------------------------------------------------------
    # 4d. HOT KERNEL A: 8-Path Cohort Survival & Life Annuity (Telescoped + Fused Dual _exp_8d!)
    # Algebra: sum_{k=0}^{N-1} 0.5*(S_k + S_{k+1}) = 0.5 + sum_{k=1}^{N} S_k - 0.5*S_N
    # ------------------------------------------------------------------
    a.label("_mc_cohort")
    # Init S_coh = 1.0, e65_coh = 0.5 (v31 == 0.5!), a65 = 0.0
    a.dup_2d_gpr(0, XZR)
    a.stp_q(19, 19, SP, B_SURV); a.stp_q(19, 19, SP, B_SURV + 32)  # v19 == 1.0!
    a.stp_q(31, 31, SP, B_ACC1); a.stp_q(31, 31, SP, B_ACC1 + 32)  # v31 == 0.5!
    a.stp_q(0, 0, SP, B_ACC2); a.stp_q(0, 0, SP, B_ACC2 + 32)

    a.ldr_x(23, SP, P_ABDV)
    a.ldr_x(24, SP, P_BBDV)
    a.ldr_x(25, SP, P_VPOW)
    a.ldr_x(26, SP, S_XANN)   # age = x_ann
    a.ldr_x(27, SP, S_A); a.sub_imm(27, 27, 1)  # A - 1
    a.movz(20, 0)             # k_step = 0

    a.label("_mc_coh_loop")
    a.cmp_reg(26, 27); a.b_cond("hs", "_mc_coh_tail")
    a.sub_imm(0, 22, 1)
    a.cmp_reg(20, 0)
    a.csel(1, 20, 0, "lo")
    a.lsl_imm(1, 1, 6)
    a.add_imm(2, SP, B_KCHUNK); a.add_reg(2, 2, 1)

    a.add_reg(3, 23, 26, lsl=3); a.ld1r_2d(0, 3)
    a.add_reg(4, 24, 26, lsl=3); a.ld1r_2d(8, 4)
    a.mov_16b(1, 0); a.mov_16b(2, 0); a.mov_16b(3, 0)
    a.ldp_q(4, 5, 2, 0); a.ldp_q(6, 7, 2, 32)
    a.fmla_2d(0, 8, 4); a.fmla_2d(1, 8, 5); a.fmla_2d(2, 8, 6); a.fmla_2d(3, 8, 7)

    # FUSED DUAL 4-WAY EXP: m = exp(z), p = exp(-m) via inlined full-range split-k emit_exp_8d_body
    # (identical instruction generator to _exp_8d_sub audited in Mode 99!)
    emit_exp_8d_body(a, cp)
    for i in range(4):
        a.fneg_2d(i, i)
    emit_exp_8d_body(a, cp)

    # S_next = S * p_c; e65_coh += S_next; a65 += v_pow[k_step] * S_next!
    a.ldp_q(4, 5, SP, B_SURV); a.ldp_q(6, 7, SP, B_SURV + 32)
    a.fmul_2d(0, 0, 4); a.fmul_2d(1, 1, 5); a.fmul_2d(2, 2, 6); a.fmul_2d(3, 3, 7)
    a.stp_q(0, 1, SP, B_SURV); a.stp_q(2, 3, SP, B_SURV + 32)

    a.ldp_q(8, 9, SP, B_ACC1); a.ldp_q(10, 11, SP, B_ACC1 + 32)
    a.fadd_2d(8, 8, 0); a.fadd_2d(9, 9, 1); a.fadd_2d(10, 10, 2); a.fadd_2d(11, 11, 3)
    a.stp_q(8, 9, SP, B_ACC1); a.stp_q(10, 11, SP, B_ACC1 + 32)

    a.add_reg(3, 25, 20, lsl=3); a.ld1r_2d(12, 3)
    a.ldp_q(8, 9, SP, B_ACC2); a.ldp_q(10, 11, SP, B_ACC2 + 32)
    a.fmla_2d(8, 12, 0); a.fmla_2d(9, 12, 1); a.fmla_2d(10, 12, 2); a.fmla_2d(11, 12, 3)
    a.stp_q(8, 9, SP, B_ACC2); a.stp_q(10, 11, SP, B_ACC2 + 32)

    a.add_imm(26, 26, 1)
    a.add_imm(20, 20, 1)
    a.b("_mc_coh_loop")

    # Open terminal age A-1 for cohort
    a.label("_mc_coh_tail")
    a.sub_imm(0, 22, 1)
    a.cmp_reg(20, 0); a.csel(1, 20, 0, "lo")
    a.lsl_imm(1, 1, 6)
    a.add_imm(2, SP, B_KCHUNK); a.add_reg(2, 2, 1)
    a.add_reg(3, 23, 27, lsl=3); a.ld1r_2d(0, 3)
    a.add_reg(4, 24, 27, lsl=3); a.ld1r_2d(8, 4)
    a.mov_16b(1, 0); a.mov_16b(2, 0); a.mov_16b(3, 0)
    a.ldp_q(4, 5, 2, 0); a.ldp_q(6, 7, 2, 32)
    a.fmla_2d(0, 8, 4); a.fmla_2d(1, 8, 5); a.fmla_2d(2, 8, 6); a.fmla_2d(3, 8, 7)
    a.bl("_exp_8d_sub")  # v0..v3 = m_tail
    a.stp_q(0, 1, SP, B_EPS); a.stp_q(2, 3, SP, B_EPS + 32)
    for i in range(4):
        a.fneg_2d(i, i)
    a.bl("_exp_8d_sub")  # v0..v3 = p_tail

    # e65_coh += -0.5*S_N + S_N / m_tail (completes exact telescoping sum!)
    a.ldp_q(4, 5, SP, B_SURV); a.ldp_q(6, 7, SP, B_SURV + 32)
    a.ldp_q(8, 9, SP, B_EPS); a.ldp_q(10, 11, SP, B_EPS + 32)
    a.fdiv_2d(8, 4, 8); a.fdiv_2d(9, 5, 9); a.fdiv_2d(10, 6, 10); a.fdiv_2d(11, 7, 11)
    a.ldp_q(12, 13, SP, B_ACC1); a.ldp_q(14, 15, SP, B_ACC1 + 32)
    for i in range(4):
        a.fmls_2d(12 + i, 4 + i, 31)   # -= 0.5 * S_N
        a.fadd_2d(12 + i, 12 + i, 8 + i)
    a.stp_q(12, 13, SP, B_ACC1); a.stp_q(14, 15, SP, B_ACC1 + 32)

    a.add_imm(0, SP, S_VDISC); a.ld1r_2d(12, 0)
    a.add_reg(3, 25, 20, lsl=3); a.ld1r_2d(13, 3)
    for i in range(4):
        a.fmul_2d(8 + i, 0 + i, 12)
        a.fsub_2d(8 + i, 19, 8 + i)
        a.fmul_2d(0 + i, 0 + i, 13)
        a.fmul_2d(0 + i, 0 + i, 4 + i)
        a.fdiv_2d(0 + i, 0 + i, 8 + i)
    a.ldp_q(8, 9, SP, B_ACC2); a.ldp_q(10, 11, SP, B_ACC2 + 32)
    a.fadd_2d(8, 8, 0); a.fadd_2d(9, 9, 1); a.fadd_2d(10, 10, 2); a.fadd_2d(11, 11, 3)
    a.stp_q(8, 9, SP, B_ACC2); a.stp_q(10, 11, SP, B_ACC2 + 32)

    # Store e65_coh and a65 active lanes (reload e65_coh v12..v15 from B_ACC1!)
    a.ldr_x(0, SP, P_E65C); a.ldr_x(1, SP, P_A65)
    a.cmp_imm(21, 8); a.b_cond("ne", "_mc_st_coh_part")
    a.ldp_q(12, 13, SP, B_ACC1); a.ldp_q(14, 15, SP, B_ACC1 + 32)
    a.add_reg(2, 0, 19, lsl=3)
    a.stp_q(12, 13, 2, 0); a.stp_q(14, 15, 2, 32)
    a.add_reg(2, 1, 19, lsl=3)
    a.stp_q(8, 9, 2, 0); a.stp_q(10, 11, 2, 32)
    a.b("_mc_period")
    a.label("_mc_st_coh_part")
    a.add_imm(2, SP, B_ACC1); a.add_imm(3, SP, B_ACC2)
    a.movz(9, 0)
    a.label("_mc_st_cp_l")
    a.cmp_reg(9, 21); a.b_cond("hs", "_mc_period")
    a.add_reg(10, 19, 9)
    a.ldr_d_idx(0, 2, 9); a.str_d_idx(0, 0, 10)
    a.ldr_d_idx(0, 3, 9); a.str_d_idx(0, 1, 10)
    a.add_imm(9, 9, 1); a.b("_mc_st_cp_l")

    # ------------------------------------------------------------------
    # 4e. HOT KERNEL B: 8-Path Period Horizon Life Expectancy (e0_H, e65_H)
    # Telescoped + peeled age 0 + branch-free T65 = T0 - T0_at_xann!
    # ------------------------------------------------------------------
    a.label("_mc_period")
    # Peel age x = 0: l_1 = p_0, L_0 = 0.1 + 0.9 * l_1!
    a.ld1r_2d(0, 23)  # a[0]
    a.ld1r_2d(8, 24)  # b[0]
    a.mov_16b(1, 0); a.mov_16b(2, 0); a.mov_16b(3, 0)
    a.ldp_q(4, 5, SP, B_KCURR); a.ldp_q(6, 7, SP, B_KCURR + 32)
    a.fmla_2d(0, 8, 4); a.fmla_2d(1, 8, 5); a.fmla_2d(2, 8, 6); a.fmla_2d(3, 8, 7)
    a.bl("_exp_8d_sub")
    for i in range(4):
        a.fneg_2d(i, i)
    a.bl("_exp_8d_sub")  # v0..v3 = l_1 = p_0!
    a.stp_q(0, 1, SP, B_SURV); a.stp_q(2, 3, SP, B_SURV + 32)

    # T0_acc starts at L_0 + 0.5*l_1 = 0.1 + 1.4*l_1 (so loop x=1..A-2 just does T0 += l_{x+1}!)
    # Wait: if x_ann == 0, l65 = 1.0 and T0_at_xann = 0.0; if x_ann == 1, l65 = l_1 and T0_at_xann = L_0!
    # Exact check: L_0 = 0.1 + 0.9*l_1; for x >= 1, sum_{x=1}^{k-1} 0.5*(l_x + l_{x+1}) = 0.5*l_1 + sum_{x=2}^{k-1} l_x + 0.5*l_k!
    # So keep running sum S_run = L_0 + 0.5*l_1 + sum_{x=1}^{x_cur-1} l_{x+1}:
    # At ANY age x >= 1, exact T0_before_x = S_run - 0.5 * l_x!
    # Check x = 1: S_run - 0.5*l_1 = L_0! EXACT!
    # Check x = 2: S_run = L_0 + 0.5*l_1 + l_2 -> S_run - 0.5*l_2 = L_0 + 0.5*(l_1 + l_2) = L_0 + L_1! EXACT!
    # Check x = A-1: S_run - 0.5*l_{A-1} = sum_{x=0}^{A-2} L_x! EXACT!
    a.ldr_q(8, 28, cp.off("a_sep0"))       # 0.1
    a.ldr_q(9, 28, cp.off("a_sep0_comp"))  # 0.9
    a.fadd_2d(9, 9, 31)                    # 0.9 + 0.5 = 1.4!
    for i in range(4):
        a.mov_16b(4 + i, 8)
        a.fmla_2d(4 + i, 9, i)             # v4..v7 = 0.1 + 1.4 * l_1
    a.stp_q(4, 5, SP, B_ACC1); a.stp_q(6, 7, SP, B_ACC1 + 32)

    # Handle x_ann == 0 cleanly (l65 = 1.0, T0_at_xann = 0.0)
    a.ldr_x(25, SP, S_XANN)
    a.cbnz(25, "_mc_per_l1_init")
    a.dup_2d_gpr(4, XZR)
    a.stp_q(19, 19, SP, B_L65); a.stp_q(19, 19, SP, B_L65 + 32)
    a.stp_q(4, 4, SP, B_T0AT65); a.stp_q(4, 4, SP, B_T0AT65 + 32)

    a.label("_mc_per_l1_init")
    # Loop 1: x = 1 .. x_ann - 1 (or skipped if x_ann <= 1) — ZERO branch, ONLY l *= p and S_run += l!
    a.movz(26, 1)
    a.label("_mc_per_loop1")
    a.cmp_reg(26, 25); a.b_cond("hs", "_mc_per_snap65")
    a.add_reg(3, 23, 26, lsl=3); a.ld1r_2d(0, 3)
    a.add_reg(4, 24, 26, lsl=3); a.ld1r_2d(8, 4)
    a.mov_16b(1, 0); a.mov_16b(2, 0); a.mov_16b(3, 0)
    a.ldp_q(4, 5, SP, B_KCURR); a.ldp_q(6, 7, SP, B_KCURR + 32)
    a.fmla_2d(0, 8, 4); a.fmla_2d(1, 8, 5); a.fmla_2d(2, 8, 6); a.fmla_2d(3, 8, 7)
    emit_exp_8d_body(a, cp)
    for i in range(4):
        a.fneg_2d(i, i)
    emit_exp_8d_body(a, cp)
    a.ldp_q(4, 5, SP, B_SURV); a.ldp_q(6, 7, SP, B_SURV + 32)
    a.fmul_2d(0, 0, 4); a.fmul_2d(1, 1, 5); a.fmul_2d(2, 2, 6); a.fmul_2d(3, 3, 7)
    a.stp_q(0, 1, SP, B_SURV); a.stp_q(2, 3, SP, B_SURV + 32)
    a.ldp_q(8, 9, SP, B_ACC1); a.ldp_q(10, 11, SP, B_ACC1 + 32)
    a.fadd_2d(8, 8, 0); a.fadd_2d(9, 9, 1); a.fadd_2d(10, 10, 2); a.fadd_2d(11, 11, 3)
    a.stp_q(8, 9, SP, B_ACC1); a.stp_q(10, 11, SP, B_ACC1 + 32)
    a.add_imm(26, 26, 1); a.b("_mc_per_loop1")

    # Snapshot l65 = l_{x_ann} and T0_at_65 = S_run - 0.5 * l_{x_ann} (when x_ann >= 1)
    a.label("_mc_per_snap65")
    a.cbz(25, "_mc_per_loop2")
    a.ldp_q(4, 5, SP, B_SURV); a.ldp_q(6, 7, SP, B_SURV + 32)
    a.stp_q(4, 5, SP, B_L65); a.stp_q(6, 7, SP, B_L65 + 32)
    a.ldp_q(8, 9, SP, B_ACC1); a.ldp_q(10, 11, SP, B_ACC1 + 32)
    for i in range(4):
        a.fmls_2d(8 + i, 4 + i, 31)   # T0_before_xann = S_run - 0.5 * l_{x_ann}
    a.stp_q(8, 9, SP, B_T0AT65); a.stp_q(10, 11, SP, B_T0AT65 + 32)

    # Loop 2: x = max(1, x_ann) .. A - 2 — ZERO branch, ONLY l *= p and S_run += l!
    a.label("_mc_per_loop2")
    a.cmp_reg(26, 27); a.b_cond("hs", "_mc_per_tail")
    a.add_reg(3, 23, 26, lsl=3); a.ld1r_2d(0, 3)
    a.add_reg(4, 24, 26, lsl=3); a.ld1r_2d(8, 4)
    a.mov_16b(1, 0); a.mov_16b(2, 0); a.mov_16b(3, 0)
    a.ldp_q(4, 5, SP, B_KCURR); a.ldp_q(6, 7, SP, B_KCURR + 32)
    a.fmla_2d(0, 8, 4); a.fmla_2d(1, 8, 5); a.fmla_2d(2, 8, 6); a.fmla_2d(3, 8, 7)
    emit_exp_8d_body(a, cp)
    for i in range(4):
        a.fneg_2d(i, i)
    emit_exp_8d_body(a, cp)
    a.ldp_q(4, 5, SP, B_SURV); a.ldp_q(6, 7, SP, B_SURV + 32)
    a.fmul_2d(0, 0, 4); a.fmul_2d(1, 1, 5); a.fmul_2d(2, 2, 6); a.fmul_2d(3, 3, 7)
    a.stp_q(0, 1, SP, B_SURV); a.stp_q(2, 3, SP, B_SURV + 32)
    a.ldp_q(8, 9, SP, B_ACC1); a.ldp_q(10, 11, SP, B_ACC1 + 32)
    a.fadd_2d(8, 8, 0); a.fadd_2d(9, 9, 1); a.fadd_2d(10, 10, 2); a.fadd_2d(11, 11, 3)
    a.stp_q(8, 9, SP, B_ACC1); a.stp_q(10, 11, SP, B_ACC1 + 32)
    a.add_imm(26, 26, 1); a.b("_mc_per_loop2")

    # Open terminal age A-1 for period horizon
    a.label("_mc_per_tail")
    a.add_reg(3, 23, 27, lsl=3); a.ld1r_2d(0, 3)
    a.add_reg(4, 24, 27, lsl=3); a.ld1r_2d(8, 4)
    a.mov_16b(1, 0); a.mov_16b(2, 0); a.mov_16b(3, 0)
    a.ldp_q(4, 5, SP, B_KCURR); a.ldp_q(6, 7, SP, B_KCURR + 32)
    a.fmla_2d(0, 8, 4); a.fmla_2d(1, 8, 5); a.fmla_2d(2, 8, 6); a.fmla_2d(3, 8, 7)
    a.bl("_exp_8d_sub")  # v0..v3 = m_last

    a.ldp_q(4, 5, SP, B_SURV); a.ldp_q(6, 7, SP, B_SURV + 32)
    for i in range(4):
        a.fdiv_2d(0 + i, 4 + i, 0 + i)  # L_last = l_{A-1} / m_last

    # e0_H = S_run - 0.5*l_{A-1} + L_last -> v8..v11
    a.ldp_q(8, 9, SP, B_ACC1); a.ldp_q(10, 11, SP, B_ACC1 + 32)
    for i in range(4):
        a.fmls_2d(8 + i, 4 + i, 31)
        a.fadd_2d(8 + i, 8 + i, 0 + i)

    # e65_H = (e0_H - T0_at_65) / l65_p -> v12..v15!
    a.ldp_q(12, 13, SP, B_T0AT65); a.ldp_q(14, 15, SP, B_T0AT65 + 32)
    a.ldp_q(4, 5, SP, B_L65); a.ldp_q(6, 7, SP, B_L65 + 32)
    for i in range(4):
        a.fsub_2d(12 + i, 8 + i, 12 + i)
        a.fdiv_2d(12 + i, 12 + i, 4 + i)

    # Store active lanes of e0_H, e65_H, k_H
    a.ldr_x(0, SP, P_E0H); a.ldr_x(1, SP, P_E65H); a.ldr_x(2, SP, P_KH)
    a.cmp_imm(21, 8); a.b_cond("ne", "_mc_st_per_part")
    a.add_reg(3, 0, 19, lsl=3); a.stp_q(8, 9, 3, 0); a.stp_q(10, 11, 3, 32)
    a.add_reg(3, 1, 19, lsl=3); a.stp_q(12, 13, 3, 0); a.stp_q(14, 15, 3, 32)
    a.ldp_q(4, 5, SP, B_KCURR); a.ldp_q(6, 7, SP, B_KCURR + 32)
    a.add_reg(3, 2, 19, lsl=3); a.stp_q(4, 5, 3, 0); a.stp_q(6, 7, 3, 32)
    a.b("_mc_chunk_next")

    a.label("_mc_st_per_part")
    a.stp_q(8, 9, SP, B_ACC1); a.stp_q(10, 11, SP, B_ACC1 + 32)
    a.stp_q(12, 13, SP, B_ACC2); a.stp_q(14, 15, SP, B_ACC2 + 32)
    a.add_imm(3, SP, B_ACC1); a.add_imm(4, SP, B_ACC2); a.add_imm(5, SP, B_KCURR)
    a.movz(9, 0)
    a.label("_mc_st_pp_l")
    a.cmp_reg(9, 21); a.b_cond("hs", "_mc_chunk_next")
    a.add_reg(10, 19, 9)
    a.ldr_d_idx(0, 3, 9); a.str_d_idx(0, 0, 10)
    a.ldr_d_idx(0, 4, 9); a.str_d_idx(0, 1, 10)
    a.ldr_d_idx(0, 5, 9); a.str_d_idx(0, 2, 10)
    a.add_imm(9, 9, 1); a.b("_mc_st_pp_l")

    a.label("_mc_chunk_next")
    a.add_imm(19, 19, 8)
    a.b("_mc_chunk")

    # ------------------------------------------------------------------
    # 4f. Finalize k_proj_mean / k_proj_std + Quickselect Quantiles + SCR 99.5%
    # ------------------------------------------------------------------
    a.label("_mc_quantiles")
    a.ldr_x(19, SP, S_M)
    a.ucvtf_dx(8, 19)  # (double)M
    a.ldr_x(20, SP, S_H)
    a.ldr_x(21, SP, P_KPM)
    a.ldr_x(22, SP, P_KPSQ)
    a.movz(9, 0)
    a.label("_mc_kstat")
    a.cmp_reg(9, 20); a.b_cond("hs", "_mc_qcalls")
    a.ldr_d_idx(0, 21, 9); a.fdiv_d(0, 0, 8); a.str_d_idx(0, 21, 9)  # mean
    a.ldr_d_idx(1, 22, 9); a.fdiv_d(1, 1, 8)                         # E[X^2]
    a.fmul_d(2, 0, 0); a.fsub_d(1, 1, 2)                             # Var = E[X^2] - E[X]^2
    a.fmov_dx(3, XZR); a.fmax_d(1, 1, 3); a.fsqrt_d(1, 1)            # std
    a.str_d_idx(1, 22, 9)
    a.add_imm(9, 9, 1); a.b("_mc_kstat")

    a.label("_mc_qcalls")
    a.ldr_x(23, SP, S_OUT_BUF)
    # Write 5-element fan stats directly into scalar slots:
    # e0_H: 12..16, e65_H: 17..21, e65_coh: 22..26, a65: 27..31, kappa_H: 34..38
    for arr_slot, sc_start in [
        (P_E0H, 12), (P_E65H, 17), (P_E65C, 22), (P_A65, 27), (P_KH, 34),
    ]:
        a.ldr_x(0, SP, arr_slot)
        a.ldr_x(1, SP, S_M)
        a.add_imm(2, 23, 64 + sc_start * 8)
        a.bl("_compute_fan_stats")

    # Run-Off 99.5% Longevity Capital Proxy:
    # runoff_995_cap_abs = a65_p995 (slot 31) - a65_mean (slot 27), runoff_995_cap_pct = 100 * abs / a65_mean
    a.ldr_d(0, 23, 64 + 31 * 8)
    a.ldr_d(1, 23, 64 + 27 * 8)
    a.fsub_d(2, 0, 1)
    a.str_d(2, 23, 64 + 32 * 8)
    a.ldr_d(3, 28, cp.off("hundred"))
    a.fmul_d(2, 2, 3)
    a.fdiv_d(2, 2, 1)
    a.str_d(2, 23, 64 + 33 * 8)

    a.mrs_cntvct(0); a.str_x(0, SP, S_TMC1)
    a.mrs_cntvct(0); a.str_x(0, SP, S_T1)
    # =================== END COMPUTE TIMER ============================

    # Populate remaining scalar slots (0..6, 39, 40..47=0)
    a.ldr_x(23, SP, S_OUT_BUF)
    for idx, sl in [
        (0, S_SIGMA1), (1, S_SVDR2), (2, S_DEV_LC2), (3, S_DEV_BDV),
        (4, S_RWD_MU), (5, S_RWD_SIG), (6, S_RWD_SEMU), (39, S_MAX_DMERR),
    ]:
        a.ldr_x(0, SP, sl); a.str_x(0, 23, 64 + idx * 8)
    for idx in range(40, 48):
        a.str_x(XZR, 23, 64 + idx * 8)

    # Copy parameter arrays sequentially after scalar block (offset 64 + 384 = 448)
    a.add_imm(19, 23, 64 + 384)  # dst cursor
    for ptr_slot, len_slot in [
        (P_ALC, S_A), (P_BLC, S_A), (P_KSVD, S_T), (P_KLC2, S_T),
        (P_ABDV, S_A), (P_BBDV, S_A), (P_KBDV, S_T), (P_KPM, S_H), (P_KPSQ, S_H),
    ]:
        a.ldr_x(0, SP, ptr_slot)
        a.ldr_x(1, SP, len_slot)
        a.movz(2, 0)
        lbl = f"_cp_{ptr_slot}_{len_slot}"
        lbl_end = f"_cp_end_{ptr_slot}_{len_slot}"
        a.label(lbl)
        a.cmp_reg(2, 1); a.b_cond("hs", lbl_end)
        a.ldr_x_idx(3, 0, 2); a.str_x_idx(3, 19, 2)
        a.add_imm(2, 2, 1); a.b(lbl)
        a.label(lbl_end)
        a.add_reg(19, 19, 1, lsl=3)

    # Post-Compute Output Finiteness Guard (Rule #3): check EVERY output float64!
    a.add_imm(0, 23, 64)
    a.ldr_x(1, SP, S_OUT_SZ)
    a.sub_imm(1, 1, 64)
    a.lsr_imm(1, 1, 3)  # count of float64s
    a.bl("_check_finite_buf")
    a.cbz(0, "_full_fin_ok")
    exit_code(EXIT_NONFINITE_OUTPUT)

    a.label("_full_fin_ok")
    # Fill 64-byte output header
    a.ldr_x(23, SP, S_OUT_BUF)
    a.mov_imm64(0, struct.unpack("<Q", b"LCRTOUT1")[0]); a.str_x(0, 23, 0)
    a.movz(0, 1); a.str_w(0, 23, 8)    # version=1
    a.str_w(WZR, 23, 12)               # mode=0
    a.ldr_x(0, SP, S_A); a.str_w(0, 23, 16)
    a.ldr_x(0, SP, S_T); a.str_w(0, 23, 20)
    a.ldr_x(0, SP, S_H); a.str_w(0, 23, 24)
    a.ldr_x(0, SP, S_M); a.str_w(0, 23, 28)

    a.ldr_x(0, SP, S_T1); a.ldr_x(1, SP, S_T0); a.sub_reg(0, 0, 1); a.str_x(0, 23, 32)
    a.mrs_cntfrq(0); a.str_x(0, 23, 40)
    a.ldr_x(0, SP, S_TBDV1); a.ldr_x(1, SP, S_TBDV0); a.sub_reg(0, 0, 1); a.str_x(0, 23, 48)
    a.ldr_x(0, SP, S_TMC1); a.ldr_x(1, SP, S_TMC0); a.sub_reg(0, 0, 1); a.str_x(0, 23, 56)

    # ==================================================================
    # COMMON COMMIT & EXIT: Deferred output open (NO empty file on error!)
    # + TOCTOU-free (st_dev, st_ino) aliasing check + checked in_fd/out_fd close!
    # ==================================================================
    a.label("_write_and_exit")
    a.ldr_x(0, SP, S_OUT_PATH)
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cc", "_out_open_ok")
    exit_code(EXIT_OUTPUT_IO)

    a.label("_out_open_ok")
    a.str_x(0, SP, S_OUT_FD)
    a.add_imm(1, SP, ST_OUT_OFF)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cc", "_out_stat_ok")
    exit_code(EXIT_OUTPUT_IO)

    a.label("_out_stat_ok")
    # Compare (st_dev [off 0, 4B], st_ino [off 8, 8B]) BEFORE any truncation!
    a.ldr_w(2, SP, ST_IN_OFF + 0)
    a.ldr_w(3, SP, ST_OUT_OFF + 0)
    a.cmp_reg(2, 3, is64=False)
    a.b_cond("ne", "_no_alias")
    a.ldr_x(2, SP, ST_IN_OFF + 8)
    a.ldr_x(3, SP, ST_OUT_OFF + 8)
    a.cmp_reg(2, 3)
    a.b_cond("ne", "_no_alias")
    # Alias detected! Close both without truncating and exit 12!
    a.ldr_x(0, SP, S_IN_FD)
    a.movz(16, SYS_CLOSE); a.svc()
    a.ldr_x(0, SP, S_OUT_FD)
    a.movz(16, SYS_CLOSE); a.svc()
    exit_code(EXIT_ALIAS)

    a.label("_no_alias")
    # Close input fd and CHECK return status (fail-closed EXIT_INPUT_IO!)
    a.ldr_x(0, SP, S_IN_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cc", "_in_close_ok")
    a.ldr_x(0, SP, S_OUT_FD)
    a.movz(16, SYS_CLOSE); a.svc()
    exit_code(EXIT_INPUT_IO)

    a.label("_in_close_ok")
    a.ldr_x(0, SP, S_OUT_FD)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cc", "_ftrunc_ok")
    exit_code(EXIT_OUTPUT_IO)

    a.label("_ftrunc_ok")
    a.ldr_x(0, SP, S_OUT_FD)
    a.ldr_x(1, SP, S_OUT_BUF)
    a.ldr_x(2, SP, S_OUT_SZ)
    a.bl("_sys_write_all")
    a.cbz(0, "_write_ok")
    exit_code(EXIT_OUTPUT_IO)

    a.label("_write_ok")
    a.ldr_x(0, SP, S_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cc", "_close_ok")
    exit_code(EXIT_OUTPUT_IO)

    a.label("_close_ok")
    exit_code(EXIT_OK)


def build_macho(out_path: Path = DIST_PATH) -> int:
    cp = build_const_pool()
    a = Asm()
    emit_main(a, cp)
    emit_subroutines(a, cp)

    code_len = len(a.words) * 4
    # Place 16-byte-aligned __const right after __text inside __TEXT segment!
    const_rel = (code_len + 15) & ~15
    code_bytes = a.resolve(extra_labels={"__const_pool": const_rel})
    pad_len = const_rel - len(code_bytes)
    const_bytes = bytes(cp.buf)

    PAGE = 0x4000
    VM_BASE = 0x100000000
    CODE_OFF = 0x1000
    CONST_OFF = CODE_OFF + const_rel
    TEXT_END = CONST_OFF + len(const_bytes)
    TEXT_SEG_SZ = (TEXT_END + PAGE - 1) & ~(PAGE - 1)
    assert TEXT_SEG_SZ <= 49152, f"__TEXT too large ({TEXT_SEG_SZ} B); keep total <= 65536 B!"

    def seg64(name: str, vmaddr: int, vmsize: int, fileoff: int, filesize: int, maxprot: int, initprot: int, sects: bytes = b"") -> bytes:
        nsects = len(sects) // 80
        return struct.pack(
            "<II16sQQQQIIII",
            0x19, 72 + len(sects), name.encode(), vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, 0
        ) + sects

    def sect64(sectname: str, segname: str, addr: int, size: int, offset: int, align: int, flags: int) -> bytes:
        return struct.pack(
            "<16s16sQQIIIIIIII",
            sectname.encode(), segname.encode(), addr, size, offset, align, 0, 0, flags, 0, 0, 0
        )

    lc_pagezero = seg64("__PAGEZERO", 0, VM_BASE, 0, 0, 0, 0)
    s_text = sect64("__text", "__TEXT", VM_BASE + CODE_OFF, len(code_bytes), CODE_OFF, 2, 0x80000400)
    s_const = sect64("__const", "__TEXT", VM_BASE + CONST_OFF, len(const_bytes), CONST_OFF, 4, 0)
    lc_text = seg64("__TEXT", VM_BASE, TEXT_SEG_SZ, 0, TEXT_SEG_SZ, 5, 5, s_text + s_const)
    lc_linkedit = seg64("__LINKEDIT", VM_BASE + TEXT_SEG_SZ, PAGE, TEXT_SEG_SZ, 0, 1, 1)
    lc_symtab = struct.pack("<IIIIII", 0x2, 24, TEXT_SEG_SZ, 0, TEXT_SEG_SZ, 0)
    lc_dysymtab = struct.pack("<20I", 0xB, 80, *([0] * 18))
    dylinker_str = b"/usr/lib/dyld\x00"
    dylinker_sz = (12 + len(dylinker_str) + 7) & ~7
    lc_dylinker = struct.pack("<III", 0xE, dylinker_sz, 12) + dylinker_str.ljust(dylinker_sz - 12, b"\x00")
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, CODE_OFF, 0)
    lc_bv = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)

    lcs = lc_pagezero + lc_text + lc_linkedit + lc_symtab + lc_dysymtab + lc_dylinker + lc_main + lc_bv
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 8, len(lcs), 0x00200085, 0)
    assert len(hdr) + len(lcs) <= CODE_OFF

    img = bytearray(TEXT_SEG_SZ)
    img[0 : len(hdr)] = hdr
    img[len(hdr) : len(hdr) + len(lcs)] = lcs
    img[CODE_OFF : CODE_OFF + len(code_bytes)] = code_bytes
    img[CONST_OFF : CONST_OFF + len(const_bytes)] = const_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out_path.write_bytes(img)
    os.chmod(out_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    subprocess.run(["codesign", "-f", "-s", "-", str(out_path)], check=True, capture_output=True)
    final_sz = out_path.stat().st_size
    assert final_sz <= 65536, f"Signed binary exceeds 65,536 B cap: {final_sz} B"
    print(
        f"Emitted {out_path.name}: {final_sz} bytes "
        f"(__text={len(code_bytes)} B / {len(a.words)} insns, __const={len(const_bytes)} B, pad={pad_len} B)"
    )
    return final_sz


if __name__ == "__main__":
    build_macho()
