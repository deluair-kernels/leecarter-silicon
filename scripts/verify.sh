#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Zero-Budget CI Guard (zero .github directory) ==="
if [ -e ".github" ]; then
    echo "FAIL: .github directory exists; zero hosted CI workflows allowed" >&2
    exit 1
fi
echo "PASS: zero .github directory"

echo "=== 2. Fail-Closed Read-Only Data Manifest Verification ==="
python3 scripts/fetch_data.py --verify

echo "=== 3. Emit ARM64+NEON Mach-O & Compile Fair C Baselines ==="
python3 src/emit_arm64.py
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

echo "=== 5. ARM64 Disassembly Hygiene Audit ==="
python3 - << 'PYEOF'
import re, subprocess, sys
r = subprocess.run(["objdump", "-d", "dist/leecarter_arm64"], capture_output=True, text=True, check=True)
insns = [l for l in r.stdout.splitlines() if re.match(r"^\s*[0-9a-f]+:", l)]
udfs = [l for l in insns if "\tudf" in l or "<unknown>" in l]
x18s = [l for l in insns if re.search(r"\b[xw]18\b", l)]
neons = [l for l in insns if re.search(r"\.2d\b|\.16b\b|\.d\[|ld1r|faddp", l, re.IGNORECASE)]
print(f"Disassembly: total={len(insns)} | NEON={len(neons)} | udf={len(udfs)} | x18={len(x18s)}")
if udfs or x18s or len(neons) < 1000:
    sys.exit(1)
PYEOF

echo "=== 6. Pytest Hardening, ULP, Parity & Empirical Suite ==="
python3 -m pytest -v tests/test_leecarter.py

echo "=== 7. Verify Required Receipts & Visual Assets ==="
for f in results/empirical_longevity.json results/math_ulp_audit.json results/benchmark.json \
         assets/header.jpg assets/leecarter_benchmark.png data/manifest.json; do
    if [ ! -s "$f" ]; then
        echo "FAIL: missing or empty artifact $f" >&2
        exit 1
    fi
done
echo "PASS: all JSON receipts and visual assets present and non-empty"

echo "=== 8. Privacy & Clean-Repo Hygiene Scan ==="
python3 - << 'PYEOF'
import pathlib, re, sys
root = pathlib.Path(".")
text_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".csv", ".txt"}
sep = chr(47)
at = chr(64)
bad_patterns = [
    re.compile(sep + "Use" + "rs" + sep),
    re.compile(sep + "pri" + "vate" + sep + "tm" + "p" + sep),
    re.compile(r"(?<![A-Za-z0-9_])" + sep + "tm" + "p" + sep + r"[A-Za-z0-9_-]"),
    re.compile(r"[A-Za-z0-9._%+-]+" + at + "gma" + r"il\.com", re.IGNORECASE),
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
if hits:
    print("FAIL: privacy/path scan violations:\n" + "\n".join(hits), file=sys.stderr)
    sys.exit(1)
print("PASS: zero private paths or personal emails in repository text files")
PYEOF

echo "=== ALL VERIFICATION GATES PASSED ==="
