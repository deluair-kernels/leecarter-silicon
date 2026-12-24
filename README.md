![leecarter-silicon](assets/header.jpg)

# leecarter-silicon

**Standalone Apple Silicon ARM64 + NEON Mach-O engine (`33,120 B`, zero `libc`/`libm` imports) for Lee-Carter (1992) SVD + Brouhns-Denuit-Vermunt (2002) Poisson Bilinear Mortality Forecasting, Random-Walk-with-Drift Longevity Projection, Period & Cohort Life Expectancy ($e_0, e_{65}$), and Actuarial Life-Annuity Valuation with Solvency-II 99.5% Longevity Capital Requirement.**

Built on pinned official US Federal Government demographic and financial data — **CDC NCHS Complete United States Life Tables (2006–2024, NVSR Vols. 58–75, single ages 0–100+, Total/Male/Female)**, **US Census Bureau Intercensal & Vintage 2024 Single-Year-of-Age Resident Population Estimates**, and the **US Department of the Treasury Daily Par Yield Curve (observation date 12/23/2026: 20Y = 5.45%, 10Y = 5.03%, 30Y = 5.42%)**.

![Empirical US Longevity & Apple Silicon Benchmark](assets/leecarter_benchmark.png)

---

## Key Empirical Findings (US National Mortality, 2006–2024 vs Pre-COVID 2006–2019)

All figures below are emitted directly by `dist/leecarter_arm64` ($M = 100{,}000$ Monte Carlo paths with drift parameter uncertainty, $H = 40$-year horizon, $80$ BDV Poisson Newton-Raphson iterations, discounted at the 20-year US Treasury yield $r = 5.45\%$ on `12/23/2026`) and archived in [`results/empirical_longevity.json`](results/empirical_longevity.json).

| Sample & Population | SVD $R^2$ | Poisson Deviance (LC2 $\to$ BDV) | RWD $\hat\mu$ / $\hat\sigma_\varepsilon$ ($\text{SE}_{\hat\mu}$) | Base $e_0$ / $e_{65}$ (Obs) | Horizon $H=40$ Period $e_0$ P50 [P5, P95] | Horizon $H=40$ Period $e_{65}$ P50 [P5, P95] | Cohort $e_{65}^{\text{coh}}$ P50 [P5, P95] | Age-65 Annuity $a_{65}$ Static $\to$ Mean [P5, P95] | Solvency-II $Q_{0.995}(a_{65})$ (SCR %) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full 2006–2024 · Total** | 73.15% | 146,302 $\to$ **72,743** | $-0.455$ / **5.500** (1.296) | 78.97 / 19.67 | 80.64 [66.72, 87.82] | 20.31 [15.23, 25.07] | 19.73 [17.92, 21.81] | 10.832 $\to$ **10.921** [10.335, 11.520] | 11.869 (**+8.68%**) |
| **Full 2006–2024 · Male** | 72.69% | 116,066 $\to$ **52,926** | $-0.432$ / **5.524** (1.302) | 76.53 / 18.36 | 78.20 [62.26, 85.68] | 18.84 [13.82, 23.38] | 18.27 [16.66, 20.09] | 10.304 $\to$ **10.383** [9.818, 10.957] | 11.286 (**+8.70%**) |
| **Full 2006–2024 · Female** | 68.87% | 62,091 $\to$ **28,043** | $-0.596$ / **5.269** (1.242) | 81.45 / 20.84 | 83.53 [72.85, 90.34] | 21.99 [16.58, 26.97] | 21.18 [19.10, 23.58] | 11.321 $\to$ **11.455** [10.810, 12.106] | 12.477 (**+8.92%**) |
| **Pre-COVID 2006–2019 · Total** | 58.55% | 19,384 $\to$ **12,059** | $-0.365$ / **0.359** (0.100) | 78.85 / 19.60 | 80.70 [80.00, 80.89] | 22.17 [20.89, 23.34] | 20.50 [19.98, 21.01] | 10.898 $\to$ **11.183** [11.015, 11.349] | 11.439 (**+2.29%**) |
| **Pre-COVID 2006–2019 · Male** | 56.01% | 14,587 $\to$ **8,806** | $-0.404$ / **0.315** (0.087) | 76.31 / 18.21 | 78.31 [77.78, 78.45] | 21.13 [19.98, 22.22] | 19.28 [18.80, 19.76] | 10.379 $\to$ **10.715** [10.559, 10.871] | 10.957 (**+2.25%**) |
| **Pre-COVID 2006–2019 · Female** | 62.01% | 5,697 $\to$ **4,236** | $-0.354$ / **0.445** (0.123) | 81.39 / 20.83 | 83.47 [82.25, 84.00] | 23.43 [21.75, 24.92] | 21.77 [21.07, 22.46] | 11.362 $\to$ **11.650** [11.434, 11.862] | 11.979 (**+2.82%**) |

### Three Core Health-Economics & Actuarial Takeaways
1. **Brouhns-Denuit-Vermunt (2002) Poisson MLE cuts Poisson deviance in half vs. Lee-Carter (1992) Stage-2:** On Full 2006–2024 US Total mortality, BDV MLE lowers Poisson deviance by **50.3%** (`146,302` $\to$ `72,743`; Female **54.8%**, `62,091` $\to$ `28,043`), while Stage-2 Lee-Carter matches observed annual total deaths to `<= 7.90e-13` relative error across all six panels.
2. **COVID-19 shock explodes single-factor longevity capital:** Including the 2020–2021 pandemic spike and 2022–2024 rebound raises RWD innovation volatility $\hat\sigma_\varepsilon$ by **15.3×** (`0.359` $\to$ `5.500`), widening the 40-year $e_{65}$ P5–P95 interval from `2.45` years to `9.84` years and nearly **quadrupling** the 99.5% Solvency-II longevity capital requirement on an age-65 immediate life annuity from **+2.29%** to **+8.68%** (Male `+2.25%` $\to$ `+8.70%`; Female `+2.82%` $\to$ `+8.92%`).
3. **2014–2019 US opioid divergence shows up directly in pre-COVID $b_x$:** In the 2006–2019 pre-COVID sample, young-adult ages `25–42` exhibit negative $b_x$ (mortality worsened while older-adult mortality improved), capping projected 2059 period $e_0$ around `80.89` even as $e_{65}$ rises to `22.17`.

### US Treasury Discount-Rate Sensitivity (Full 2006–2024, US Total, `12/23/2026`)
| Treasury Tenor | Yield | Static $a_{65}$ | Stochastic $\mathbb{E}[a_{65}]$ | P5–P95 Band | $Q_{0.995}(a_{65})$ | Solvency-II SCR (Abs / %) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10-Year** | 5.03% | 11.238 | 11.337 | [10.702, 11.988] | 12.374 | 1.037 (**+9.15%**) |
| **20-Year (Base)** | 5.45% | 10.832 | 10.921 | [10.335, 11.520] | 11.869 | 0.947 (**+8.68%**) |
| **30-Year** | 5.42% | 10.860 | 10.950 | [10.360, 11.552] | 11.904 | 0.954 (**+8.71%**) |

---

## Apple Silicon Performance Benchmark (`M = 100,000` Paths × `40` Years × `101` Ages)

Measured on **Apple M5 Max** using hardware `CNTVCT_EL0` / `CNTFRQ_EL0` timers across the compute region (pre-touched workspace arena, excluding file I/O; 3 warmup + 11 measured runs; exact receipts in [`results/benchmark.json`](results/benchmark.json)). Both C baselines implement the **exact same** degree-11 minimax polynomial math, SplitMix64 PRNG, Box-Muller transform, 8-path L1-streaming Monte Carlo, Quickselect, pre-touch, and hardening guards — **never handicapped**.

| Engine | Binary Size | Median Total (ms) | BDV MLE (ms) | 100k MC + Quantiles (ms) | Speedup vs ARM64 | Max Scalar Rel. Diff vs ARM64 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON Mach-O (`dist/leecarter_arm64`)** | **33,120 B** (0 dylibs) | **39.65 ms** | 0.67 ms | **38.91 ms** | **1.00×** | — |
| **C-SIMD (`-O3 -mcpu=native` `<arm_neon.h>`)** | 50,880 B | 46.42 ms | 0.54 ms | 45.82 ms | **1.17× slower** | `1.52e-15` |
| **C-Scalar (`-O3 -fno-tree-vectorize`)** | 50,824 B | 72.29 ms | 0.83 ms | 71.40 ms | **1.82× slower** | `1.84e-14` |
| **Python / NumPy Reference (`src/reference.py`)** | — | 122.80 ms | 3.32 ms | 119.21 ms | **3.10× slower** | `3.06e-15` |

### Why Raw ARM64+NEON Beats Fair `-O3 -mcpu=native` NEON-C
- **Permanent 16-register constant pinning (`v16..v31`):** All 16 range-reduction and degree-11 Even-Odd Horner `_exp` constants remain permanently pinned across all `100,000` Monte Carlo paths (Clang's `c_baseline/leecarter_c_simd` emits `364` vector stack spills under `-O3`).
- **In-register fused dual-exp (`p = exp(-exp(z))`):** Evaluates 8 paths simultaneously across 4 interleaved `float64x2_t` pipelines (`8` independent FMAs in flight per Horner round), immediately feeding `-m` into the second exponential without spilling `m` to memory.
- **Telescoped survival & branch-free period accumulation:** Replaces per-age trapezoidal averages and `x >= x_ann` branches with exact telescoping identities ($\sum_{k=0}^{N-1} \frac{S_k + S_{k+1}}{2} = \frac{1}{2} - \frac{1}{2}S_N + \sum_{k=1}^N S_k$, and $T_{65} = T_0 - T_0|_{x=65}$).
- **4-way interleaved NEON `_boxmuller_8d` & incremental-range Quickselect:** Runs 4-wide NEON `_ln_8d` + `_cos_sin_8d` inside Box-Muller and tightens Quickselect partition bounds monotonically across `(P5, P50, P95, P99.5)`.

---

## Direct Math Probe ULP Accuracy Audit (`results/math_ulp_audit.json`)

Audited on `1,024` FP64 inputs per primitive against 50-digit `mpmath` via Mode 1 (`Direct Math Probe`):

| Primitive | Audited Domain | ARM64 Mach-O Max ULP | Key Edge-Case Audit |
| :--- | :--- | ---: | :--- |
| `_ln_2d` (branchless $2^{54}$ subnormal scaling) | `[5e-324, 1.79769e308]` | **1 ULP** | Minimum IEEE-754 subnormal `5e-324`: **0 ULP** |
| `_exp_2d` (split-$k$ degree-11 Even-Odd Horner) | `[-745.13, +709.7827]` | **2 ULP** | Subnormal `-745.13`: **0 ULP**; `+709.7827`: **1 ULP** |
| `_cos_sin_2d` (3-part Cody-Waite reduction) | `[-1e6, +1e6]` | **1 ULP** (`cos=1, sin=1`) | Quadrants 0–3 + large $|x|=10^6$: **1 ULP** |

---

## Hardening & Binary Hygiene Summary

1. **Zero external dependencies:** `dist/leecarter_arm64` is `33,120 B` (`<= 65,536 B`), `otool -L` empty, `nm -u` empty (`rc=0`), `codesign -vvv` valid, `4,735` ARM64 instructions (`2,177` NEON), `0` `udf`, `0` `x18`.
2. **TOCTOU-free aliasing guard:** Opens output with `O_WRONLY | O_CREAT` (no `O_TRUNC`), calls `fstat64` fail-closed on both descriptors, rejects matching `(st_dev, st_ino)` (direct path, symlink, or hard link) with exit code `12` **before** calling `ftruncate(out_fd, 0)`, and checks `SYS_CLOSE` return status.
3. **Private input copy & strict finiteness guards:** Reads input via full `read()` loop into a `MAP_PRIVATE | MAP_ANON` buffer before header/dimension validation, rejects any IEEE-754 `0x7FF` non-finite or domain-invalid input (exit `22`), and audits every output FP64 scalar and array element before writing (exit `25`).
4. **Fail-closed data manifest:** `scripts/fetch_data.py --verify` is strictly read-only, mutually exclusive with `--download`/`--refresh`, and rejects missing or unexpected files against the 62-file exact SHA-256 manifest in [`data/manifest.json`](data/manifest.json).

---

## Reproducing Everything Locally

```bash
# 1. Verify pinned primary US mortality, exposure & Treasury data (read-only)
python3 scripts/fetch_data.py --verify

# 2. Emit ARM64+NEON Mach-O, compile fair C baselines, run all 28 pytest gates & hygiene audits
./scripts/verify.sh

# 3. Regenerate empirical receipts, ULP audit, benchmarks, and charts
python3 scripts/run_empirical_and_bench.py
python3 scripts/make_charts.py
```

---

## Scope, Limitations & Where We Lose

- **Single-factor mortality structure:** Classic Lee-Carter (1992) and Brouhns-Denuit-Vermunt (2002) assume a single period index $\kappa_t$ with time-invariant age loadings $b_x$. As the 2014–2019 US opioid surge and 2020–2021 COVID-19 shock demonstrate, age-specific mortality shocks do not move proportionally across all ages, and a single Gaussian random walk with drift treats transient pandemic spikes as permanent variance shocks (inflating Solvency-II SCR from `2.29%` to `8.68%`). Multi-factor cohort models (Renshaw-Haberman, Cairns-Blake-Dowd M5–M7) or jump-diffusion / regime-switching $\kappa_t$ processes are better suited when explicitly modeling pandemic outliers.
- **Sample window & 2006–2009 85+ exposure apportionment:** Complete single-year-of-age (`0..100+`) OOXML CDC NCHS US life tables span `2006–2024` (`T = 19` years). Years `2010–2024` use direct US Census single-age (`0..100+`) resident exposures; years `2006–2009` use direct Census single ages `0..84` and apportion the exact Census `85+` total across ages `85..100+` by each year's official NCHS life-table stationary distribution $L_x / \sum_{a=85}^{100+} L_a$ (preserving exact NCHS central rates $m_{x,t}$ and exact Census `85+` totals).
- **Where our raw ARM64 kernel loses:**
  - **Stage 3 BDV Poisson MLE (`0.67 ms` vs C-SIMD `0.54 ms`):** Because BDV accounts for `< 1.7%` of total runtime, `dist/leecarter_arm64` invokes the shared 2-wide `_exp_2d` subroutine inside BDV rather than duplicating an inlined 4-way `_exp_8d` loop; Clang inlines `neon_exp_2d` inside `leecarter_c_simd` and wins that `0.13 ms` sub-stage.
  - **Single-threaded execution:** All engines run single-threaded on one Apple Silicon P-core; multi-core thread pools or GPU dispatch would scale linearly for `M >= 10^6` simulation portfolios.
  - **Platform specificity:** `dist/leecarter_arm64` targets macOS ARM64 (Apple Silicon) syscalls and Mach-O headers directly; Linux/x86_64 users should use the portable C/Python implementations.

---

## Author & License

**Md Deluair Hossen** (`deluair@users.noreply.github.com`) · MIT License ([`LICENSE`](LICENSE)).
