#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -n "${PYTHON:-}" ]; then
    PY_CMD=("$PYTHON")
elif python3 -c "import numpy, mpmath, pytest" 2>/dev/null; then
    PY_CMD=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run -p 3.14 --with numpy --with mpmath --with pytest --with matplotlib --with pillow python3)
else
    PY_CMD=(python3)
fi

echo "=== 1. Zero-Budget CI Guard (zero .github directory) ==="
if [ -e ".github" ]; then
    echo "FAIL: .github directory exists; zero hosted CI workflows allowed" >&2
    exit 1
fi
echo "PASS: zero .github directory"

echo "=== 2. Fail-Closed Read-Only Data Manifest Verification ==="
"${PY_CMD[@]}" scripts/fetch_data.py --verify

echo "=== 3. Emit ARM64+NEON Mach-O & Compile Fair C Baselines ==="
"${PY_CMD[@]}" src/emit_arm64.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra \
    c_baseline/leecarter_c.c -o c_baseline/leecarter_c
clang -O3 -mcpu=native -Wall -Wextra \
    c_baseline/leecarter_c_simd.c -o c_baseline/leecarter_c_simd

echo "=== 4. Binary SHA-256 Receipts & Mach-O Integrity Gates ==="
shasum -a 256 dist/leecarter_arm64 c_baseline/leecarter_c_simd c_baseline/leecarter_c
BIN_SIZE=$(stat -f%z dist/leecarter_arm64)
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/leecarter_arm64 size $BIN_SIZE exceeds 65536 B cap" >&2
    exit 1
fi
echo "PASS: dist/leecarter_arm64 size = ${BIN_SIZE} bytes (<= 65,536 B)"
codesign -vvv dist/leecarter_arm64
DYLIBS=$(otool -L dist/leecarter_arm64 | tail -n +2 | sed '/^[[:space:]]*$/d')
if [ -n "$DYLIBS" ]; then
    echo "FAIL: unexpected dylib imports: $DYLIBS" >&2
    exit 1
fi
UNDEFS=$(nm -u dist/leecarter_arm64)
if [ -n "$UNDEFS" ]; then
    echo "FAIL: unexpected undefined symbols: $UNDEFS" >&2
    exit 1
fi
echo "PASS: zero dylibs, zero undefined symbols, valid ad-hoc signature"

echo "=== 5. ARM64 Disassembly Hygiene & Operand-Aware SP/ZR Audit ==="
"${PY_CMD[@]}" - << 'PYEOF'
import re, subprocess, sys
r = subprocess.run(["objdump", "-d", "dist/leecarter_arm64"], capture_output=True, text=True, check=True)
insns = [l for l in r.stdout.splitlines() if re.match(r"^\s*[0-9a-f]+:", l)]
udfs = [l for l in insns if "\tudf" in l or "<unknown>" in l]
x18s = [l for l in insns if re.search(r"\b[xw]18\b", l)]
neons = [l for l in insns if re.search(r"\.2d\b|\.16b\b|\.d\[|ld1r|faddp", l, re.IGNORECASE)]

bad_reg31 = []
allowed_sp = [
    re.compile(r"^(?:add|sub)\s+sp,\s*sp,\s*#"),
    re.compile(r"^add\s+x\d+,\s*sp,\s*#"),
    re.compile(r"^(?:ldr|str)\s+[xwqd]\d+,\s*\[sp(?:,\s*#-?(?:0x)?[0-9a-f]+)?\]!?$"),
    re.compile(r"^(?:ldp|stp)\s+[xwqd]\d+,\s*[xwqd]\d+,\s*\[sp(?:,\s*#-?(?:0x)?[0-9a-f]+)?\]!?(?:,\s*#-?(?:0x)?[0-9a-f]+)?$"),
]
allowed_zr = [
    re.compile(r"^str\s+[xw]zr,\s*\[(?:x\d+|sp)"),
    re.compile(r"^fmov\s+d\d+,\s*xzr$"),
    re.compile(r"^dup\.2d\s+v\d+,\s*xzr$"),
]
for l in insns:
    m = re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\S+)\s*(.*)$", l)
    if not m:
        continue
    body = f"{m.group(1)} {m.group(2).split(';')[0].strip()}".strip()
    if re.search(r"\bsp\b", body) and not any(p.match(body) for p in allowed_sp):
        bad_reg31.append(f"SP misuse: {l.strip()}")
    if re.search(r"\b[xw]zr\b", body):
        if re.search(r"\[\s*[xw]zr\b", body) or not any(p.match(body) for p in allowed_zr):
            bad_reg31.append(f"ZR misuse: {l.strip()}")

print(f"Disassembly: total={len(insns)} | NEON={len(neons)} | udf={len(udfs)} | x18={len(x18s)} | bad_reg31={len(bad_reg31)}")
if udfs or x18s or bad_reg31 or len(neons) < 1000:
    for b in bad_reg31[:10]:
        print("FAIL:", b, file=sys.stderr)
    sys.exit(1)
PYEOF

echo "=== 6. Pytest Hardening, ULP, Parity & Empirical Suite ==="
"${PY_CMD[@]}" -m pytest -v tests/test_leecarter.py

echo "=== 7. Verify Required Receipts & Visual Assets ==="
for f in results/empirical_longevity.json results/math_ulp_audit.json results/benchmark.json \
         assets/header.jpg assets/leecarter_benchmark.png data/manifest.json; do
    if [ ! -s "$f" ]; then
        echo "FAIL: missing or empty artifact $f" >&2
        exit 1
    fi
done
echo "PASS: all JSON receipts and visual assets present and non-empty"

echo "=== 7b. Live Fair-C (-O3 -mcpu=native) FP64 Parity & 5-Rep Interleaved Receipt ==="
"${PY_CMD[@]}" - << 'PYEOF'
import json, statistics, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from src.wire import FullOutput, pack_full_input, unpack_output

panel = json.loads(Path("data/processed/us_mortality_panel.json").read_text(encoding="utf-8"))
D = np.array(panel["populations"]["total"]["deaths_D"], dtype=np.float64)
E = np.array(panel["populations"]["total"]["exposure_E"], dtype=np.float64)
r20 = panel["treasury_curve"]["annuity_discount_rate"]
payload = pack_full_input(D, E, H=40, x_ann=65, M=100_000, n_bdv_iter=80, discount_rate=r20)

specs = [("arm64", Path("dist/leecarter_arm64")), ("fair_c", Path("c_baseline/leecarter_c_simd"))]
times = {"arm64": [], "fair_c": []}
outs = {}
with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    fi = td_p / "live.in"
    fi.write_bytes(payload)
    for r in range(6):  # 1 warmup + 5 interleaved measured reps
        order = specs if (r % 2 == 0) else list(reversed(specs))
        for key, b in order:
            fo = td_p / f"{key}.out"
            subprocess.run([str(b), str(fi), str(fo)], check=True)
            o = unpack_output(fo.read_bytes())
            assert isinstance(o, FullOutput)
            outs[key] = o
            if r >= 1:
                times[key].append(o.elapsed_ms)

arm_o, c_o = outs["arm64"], outs["fair_c"]
max_abs = max(abs(arm_o.scalars[k] - c_o.scalars[k]) for k in arm_o.scalars)
max_rel = max(
    abs(arm_o.scalars[k] - c_o.scalars[k])
    / (max(abs(c_o.scalars[k]), 1.0) if k == "max_death_match_rel_err" else max(abs(c_o.scalars[k]), 1e-12))
    for k in arm_o.scalars
)
t_arm = statistics.median(times["arm64"])
t_c = statistics.median(times["fair_c"])
ratio = t_c / t_arm
print(
    f"Live Fair-C Receipt (5 reps): ARM64={t_arm:.2f} ms | Fair-C={t_c:.2f} ms | "
    f"ratio={ratio:.4f}x | max_abs={max_abs:.3e} | max_rel={max_rel:.3e}"
)
if max_rel >= 1e-12:
    print(f"FAIL: Fair-C FP64 parity exceeded 1e-12: max_rel={max_rel}", file=sys.stderr)
    sys.exit(1)
PYEOF

echo "=== 8. Privacy & Clean-Repo Hygiene Scan (Text + Compiled Binaries) ==="
"${PY_CMD[@]}" - << 'PYEOF'
import pathlib, re, sys
root = pathlib.Path(".")
text_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".csv", ".txt"}
bin_paths = [
    root / "dist" / "leecarter_arm64",
    root / "c_baseline" / "leecarter_c",
    root / "c_baseline" / "leecarter_c_simd",
]
sep = chr(47)
at = chr(64)
# Build privacy patterns dynamically so this scanner script does not self-trigger
bad_patterns = [
    re.compile(sep + "Use" + "rs" + sep),
    re.compile(sep + "ho" + "me" + sep),
    re.compile(sep + "pri" + "vate" + sep + "tm" + "p" + sep),
    re.compile(r"(?<![A-Za-z0-9_])" + sep + "tm" + "p" + sep + r"[A-Za-z0-9_-]"),
    re.compile(r"[A-Za-z0-9._%+-]+" + at + "(?:gma" + r"il|yah" + r"oo|hotm" + r"ail|utk|vols\.utk)\.com", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+" + at + r"(?:utk|vols\.utk)\.edu", re.IGNORECASE),
    re.compile(r"\b(?:mac" + "mini|dulal" + "m5|dulal" + "m4|agent" + r"box[23]?|mdde" + r"luairhossen)\b", re.IGNORECASE),
]
hits = []
for p in sorted(root.rglob("*")):
    if not p.is_file() or ".git" in p.parts or p.suffix.lower() not in text_exts:
        continue
    content = p.read_text(encoding="utf-8", errors="replace")
    for pat in bad_patterns:
        m = pat.search(content)
        if m:
            hits.append(f"{p.as_posix()}: matched {m.group(0)!r}")
for bp in bin_paths:
    if not bp.is_file():
        continue
    raw_txt = bp.read_bytes().decode("latin-1")
    for pat in bad_patterns:
        m = pat.search(raw_txt)
        if m:
            hits.append(f"{bp.as_posix()} (binary): matched {m.group(0)!r}")
if hits:
    print("FAIL: privacy/path scan violations:\n" + "\n".join(hits), file=sys.stderr)
    sys.exit(1)
print("PASS: zero private paths, machine names, or personal emails in repo text & compiled binaries")
PYEOF

echo "=== ALL VERIFICATION GATES PASSED ==="
