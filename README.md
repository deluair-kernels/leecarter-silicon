![leecarter-silicon](assets/header.jpg)

# leecarter-silicon

**Standalone Apple Silicon ARM64 + NEON Mach-O engine (`33,120 B`, zero `libc`/`libm` imports) for Lee-Carter (1992) SVD + Brouhns-Denuit-Vermunt (2002) Poisson Bilinear Mortality Forecasting, Random-Walk-with-Drift Longevity Projection, Period & Cohort Life Expectancy ($e_0, e_{65}$), and Actuarial Life-Annuity Valuation with a Run-Off 99.5% Longevity Capital Proxy.**

Built on pinned official US Federal Government demographic and financial data — **CDC NCHS Complete United States Life Tables (2006–2024, NVSR Vols. 58–75, single ages 0–100+, Total/Male/Female)**, **US Census Bureau Intercensal & Vintage 2024 Single-Year-of-Age Resident Population Estimates**, and the **US Department of the Treasury Daily Par Yield Curve (observation date 12/23/2026: 20Y = 5.45%, 10Y = 5.03%, 30Y = 5.42%)**.

![Empirical US Longevity & Apple Silicon Benchmark](assets/leecarter_benchmark.png)

---

## Key Empirical Findings (US National Mortality, 2006–2024 vs Pre-COVID 2006–2019)

All figures below are emitted directly by `dist/leecarter_arm64` ($M = 100{,}000$ Monte Carlo paths with drift parameter uncertainty, $H = 40$-year horizon — ending **2064** for Full 2006–2024 and **2059** for Pre-COVID 2006–2019, fixed $80$ BDV Poisson Newton-Raphson sweeps, discounted using the 20-year US Treasury par yield $r = 5.45\%$ on `12/23/2026`) and archived in [`results/empirical_longevity.json`](results/empirical_longevity.json).

> **Important methodological definitions:**
> 1. **Implied deaths ($D_{x,t} = m_{x,t} E_{x,t}$):** Cell death counts are reconstructed by multiplying official CDC NCHS life-table central death rates $m_{x,t}$ by US Census July 1 resident population exposures $E_{x,t}$ (yielding `3,135,124.2` implied US Total deaths in 2024 vs. `3,072,666` registered deaths in CDC NCHS Data Brief No. 548). Stage-2 death matching and Poisson deviance therefore evaluate fit against these implied counts.
> 2. **Run-Off 99.5% Longevity Capital Proxy vs. Solvency II SCR:** The reported `+8.69%` / `+2.30%` figures are a **run-off lifetime annuity capital proxy**, $(Q_{0.995}(a_{65}) - \mathbb{E}[a_{65}]) / \mathbb{E}[a_{65}]$. Under **EIOPA Solvency II Article 101**, regulatory SCR is a **one-year 99.5% Value-at-Risk of Basic Own Funds** (re-evaluating technical provisions at $t=1$ with risk margin), not a 40-year run-off quantile. For regulatory comparison, the table also reports the deterministic **EIOPA Article 138 longevity stress** (permanent `-20%` reduction in annual mortality probabilities $q_x' = 0.80\,q_x$ on the fitted base-year curve).

| Sample & Population (Horizon End) | SVD $R^2$ | Poisson Deviance LC2 $\to$ BDV (df, ratio) | RWD $\hat\mu$ / $\hat\sigma_\varepsilon$ ($\text{SE}_{\hat\mu}$) | Base $e_0$ / $e_{65}$ Obs (Fit $e_{65}$) | Horizon $H=40$ Period $e_0$ P50 [P5, P95] | Horizon $H=40$ Period $e_{65}$ P50 [P5, P95] | Cohort $e_{65}^{\text{coh}}$ P50 [P5, P95] | Age-65 Annuity $a_{65}$ Fit Static $\to$ Mean [P5, P95] | Run-Off 99.5% Proxy $Q_{0.995}(a_{65})$ (%) | EIOPA Art. 138 `-20%` $q_x$ Stress (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full 2006–2024 · Total (2064)** | 73.15% | 146,302 $\to$ **72,743** (1,700, 42.8×) | $-0.455$ / **5.500** (1.296) | 78.97 / 19.67 (19.43) | 80.60 [66.66, 87.85] | 20.29 [15.22, 25.09] | 19.72 [17.92, 21.82] | 10.832 $\to$ **10.922** [10.333, 11.523] | 11.871 (**+8.69%**) | +5.64% |
| **Full 2006–2024 · Male (2064)** | 72.69% | 116,066 $\to$ **52,926** (1,700, 31.1×) | $-0.432$ / **5.524** (1.302) | 76.53 / 18.36 (18.03) | 78.16 [62.19, 85.70] | 18.82 [13.80, 23.40] | 18.27 [16.66, 20.10] | 10.304 $\to$ **10.383** [9.817, 10.960] | 11.292 (**+8.75%**) | +6.24% |
| **Full 2006–2024 · Female (2064)** | 68.87% | 62,091 $\to$ **28,043** (1,700, 16.5×) | $-0.596$ / **5.269** (1.242) | 81.45 / 20.84 (20.71) | 83.50 [72.81, 90.36] | 21.97 [16.57, 26.99] | 21.18 [19.09, 23.59] | 11.321 $\to$ **11.456** [10.809, 12.109] | 12.480 (**+8.95%**) | +5.02% |
| **Pre-COVID 2006–2019 · Total (2059)** | 58.55% | 19,384 $\to$ **12,059** (1,200, 10.1×) | $-0.365$ / **0.359** (0.099) | 78.85 / 19.60 (19.61) | 80.70 [79.99, 80.89] | 22.16 [20.89, 23.34] | 20.50 [19.98, 21.02] | 10.898 $\to$ **11.183** [11.015, 11.350] | 11.440 (**+2.30%**) | +5.56% |
| **Pre-COVID 2006–2019 · Male (2059)** | 56.01% | 14,587 $\to$ **8,806** (1,200, 7.3×) | $-0.404$ / **0.315** (0.087) | 76.31 / 18.21 (18.24) | 78.31 [77.78, 78.45] | 21.13 [19.98, 22.23] | 19.28 [18.80, 19.76] | 10.379 $\to$ **10.716** [10.558, 10.872] | 10.957 (**+2.25%**) | +6.16% |
| **Pre-COVID 2006–2019 · Female (2059)** | 62.01% | 5,697 $\to$ **4,236** (1,200, 3.5×) | $-0.354$ / **0.445** (0.123) | 81.39 / 20.83 (20.82) | 83.47 [82.24, 84.00] | 23.42 [21.75, 24.93] | 21.77 [21.07, 22.46] | 11.362 $\to$ **11.650** [11.434, 11.864] | 11.979 (**+2.82%**) | +4.96% |

### Three Core Health-Economics & Actuarial Findings (With Fit Caveats)
1. **BDV (2002) Poisson MLE vs. Lee-Carter (1992) Stage-2 on implied deaths:** Starting from Stage-2 Lee-Carter (which matches annual total implied deaths to `<= 8.38e-13` relative error across all six panels; `6.33e-13` on Full Total), BDV MLE lowers implied-count Poisson deviance by **50.3%** on Full Total (`146,302` $\to$ `72,743`; Female **54.8%**, `62,091` $\to$ `28,043`). This deviance drop is **largely by construction** because BDV directly minimizes Poisson deviance; residual deviance remains **42.8×** its `1,700` residual degrees of freedom on Full Total (`10.1×` on Pre-COVID Total), indicating severe Poisson overdispersion relative to an exact rank-1 bilinear model.
2. **COVID-19 pandemic variance dominates a single-factor Gaussian RWD:** Including 2020–2024 raises RWD innovation volatility $\hat\sigma_\varepsilon$ by **15.3×** (`0.359` $\to$ `5.500`), rendering the full-sample drift $\hat\mu = -0.455$ ($\text{SE} = 1.296$, $t = -0.35$) statistically indistinguishable from zero, widening the 40-year $e_{65}$ P5–P95 band from `2.45` years to `9.87` years, and lifting the run-off 99.5% longevity capital proxy from **+2.30%** to **+8.69%** (above the deterministic EIOPA Art. 138 `-20%` $q_x$ stress comparator of **+5.64%**, whereas pre-COVID `+2.30%` sits well below Art. 138's **+5.56%**).
3. **Age-loading sign inversions ($b_x < 0$) across both samples:** In Pre-COVID 2006–2019 Total mortality, $b_x < 0$ spans young-adult ages **`24–41`** (age `42` is positive) plus ages **`10–12`, `55–61`, and `98–100`** — reflecting rising all-cause mortality in those age bands during 2006–2019 (all-cause life tables alone do not identify cause-specific drivers) and capping projected 2059 period $e_0$ around `80.89` even as $e_{65}$ rises to `22.16`. In Full 2006–2024, $b_x < 0$ occurs at childhood ages **`0–5`** (Total, Male) and age **`0`** (Female), mechanically implying rising projected child mortality as $\kappa_t$ declines.

### US Treasury Discount-Rate Sensitivity (Full 2006–2024, US Total, `12/23/2026`)
> **Yield convention:** US Treasury daily par yields are semi-annual **bond-equivalent yields (BEY)**. The valuation kernel applies the quoted par rate directly as an effective annual discount rate $v = 1/(1+r)$; the implied semi-annual-compounded effective annual equivalent $(1 + r/2)^2 - 1$ is listed alongside each tenor. Static $a_{65}$ is evaluated on the BDV-fitted 2024 mortality curve (fitted $e_{65} = 19.429$ vs. observed NCHS $e_{65} = 19.667$).

| Treasury Tenor | Par Yield (BEY) | Eff. Annual Equiv. | Fitted Static $a_{65}$ | Stochastic $\mathbb{E}[a_{65}]$ | Empirical P5–P95 Band | Run-Off $Q_{0.995}(a_{65})$ | Run-Off 99.5% Proxy (Abs / %) | EIOPA Art. 138 `-20%` $q_x$ (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10-Year** | 5.03% | 5.09% | 11.238 | 11.338 | [10.700, 11.992] | 12.374 | 1.036 (**+9.14%**) | +5.87% |
| **20-Year (Base)** | 5.45% | 5.52% | 10.832 | 10.922 | [10.333, 11.523] | 11.871 | 0.949 (**+8.69%**) | +5.64% |
| **30-Year** | 5.42% | 5.49% | 10.860 | 10.951 | [10.359, 11.556] | 11.906 | 0.955 (**+8.72%**) | +5.66% |

---

## Fair Matched Apple Silicon Benchmark (`M = 100,000` Paths × `40` Years × `101` Ages)

Measured live on **Apple M5 Max** (`Apple clang 21.0.0`, strict IEEE-754 `-O3 -mcpu=native`, zero `-ffast-math`) using **3 warmup + 20 interleaved rotated rounds** across all three native engines (`CNTVCT_EL0` / `CNTFRQ_EL0` over the pre-touched compute arena, excluding file I/O) and 1 warmup + 5 runs for Python/NumPy (`time.perf_counter_ns()`); exact receipts in [`results/benchmark.json`](results/benchmark.json).

**100% algorithmically matched baselines (zero strawman handicaps):** Both `c_baseline/leecarter_c_simd.c` (`-O3 -mcpu=native` `<arm_neon.h>`, strict IEEE-754) and `c_baseline/leecarter_c.c` (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`, portable across non-ARM64 via `#if defined(__aarch64__)` + `clock_gettime` fallback) implement the **exact same** algorithms as `dist/leecarter_arm64`: full-range split-$k$ `[-746, +715]` degree-11 minimax `exp`, 4-way interleaved branchless $2^{54}$ `<= 2 ULP` `ln`, 4-way 3-part Cody-Waite `cos/sin`, bijective SplitMix64 path seeding + 4-way NEON Box-Muller, telescoped cohort survival, peeled branch-free period survival, incremental-range Quickselect, pre-touch, and all hardening guards.

| Engine | Binary Size | Timer | Median Total (ms) | BDV MLE (ms) | 100k MC + Quantiles (ms) | Ratio vs ARM64 (`Engine / ARM64`) | Max Scalar Abs / Rel Diff vs ARM64 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON Mach-O (`dist/leecarter_arm64`)** | **33,120 B** (0 dylibs) | `CNTVCT_EL0` | **45.67 ms** | 0.68 ms | **44.90 ms** | **1.00×** | — |
| **Fair C-SIMD (`-O3 -mcpu=native` `<arm_neon.h>`)** | 67,392 B | `CNTVCT_EL0` | **40.39 ms** | **0.54 ms** | **39.78 ms** | **0.88×** (`11.6% faster`) | `5.82e-11` / `1.41e-15` |
| **Matched C-Scalar (`-O3 -mcpu=native -fno-tree-vectorize`)** | 50,792 B | `CNTVCT_EL0` | 71.53 ms | 0.84 ms | 70.64 ms | **1.57×** (`slower`) | `5.82e-11` / `2.04e-14` |
| **Python / NumPy Reference (`src/reference.py`)** | — | `perf_counter_ns` | 124.99 ms | 3.37 ms | 121.21 ms | **2.74×** (`slower`) | `5.24e-10` / `6.34e-15` |

### Root-Cause Audit Note: Why the Fair-C Ratio Moved from `1.10×` to `0.88×`
An earlier benchmark (`51.36 ms` vs `56.44 ms`, `1.10×` on Apple M4; `43.86 ms` vs `47.89 ms`, `1.09×` live on M5 Max before audit) reflected two unintentional C-baseline handicaps inside a 650-line monolithic `main()` rather than an intrinsic raw-assembly advantage:
1. **Un-inlined `neon_exp_8d` (3.41M out-of-line calls/run):** Clang's inliner declined to inline `static inline void neon_exp_8d(float64x2_t x[4])` across its 11 call sites inside the monolithic `main()`, emitting `bl _neon_exp_8d` with callee-save `d8..d15` spills, stack round-trips on `ev[4]`, and ~80 `mov`/`movk`/`dup` constant-materialization instructions on every single call.
2. **Sequential 2-wide `boxmuller_8_neon`:** The earlier C-SIMD baseline looped 4 sequential 2-wide `neon_ln_2d` + `neon_cos_sin_2d` calls over scalar `double u1[8], u2[8]` stack arrays (triggering stack-canary checks) instead of matching the ARM64 kernel's 4-way interleaved `_ln_8d` + `_cos_sin_8d` and vectorized `uint64 -> float64` conversion.

Removing both handicaps cleanly in `c_baseline/leecarter_c_simd.c` — using strict IEEE-754 `-O3 -mcpu=native` (zero `-ffast-math`), value-type 8-lane `f64x8_t` structs, force-inlined `neon_dual_exp_8d` / `neon_ln_8d` / `neon_cos_sin_8d` / `boxmuller_8_neon`, and a dedicated `run_mc_stage()` with `restrict` pointers — lets LLVM hoist all loop-invariant polynomial constants (`0` `movk` inside inner cohort/period loops), emit post-indexed `ld1r.2d` age loads, and keep all 8 SplitMix64 states in GPRs. Result: **Fair `-O3 -mcpu=native` NEON-C runs in `40.39 ms` vs `45.67 ms` (`0.8845×`, 11.6% faster than raw ARM64+NEON)** with identical `<= 2 ULP` Mode 1 / Mode 99 accuracy and **`1.41e-15` max relative FP64 parity** (`5.82e-11` max absolute diff on `deviance_lc2 = 146,302.1`, i.e., 2 ULP).

---

## Expanded ULP Math Accuracy Audit: Mode 1 & Mode 99 (`results/math_ulp_audit.json`)

Audited on `2,048` FP64 inputs per primitive against **85-digit `mpmath`** across **BOTH** Mode 1 (`_ln_2d`, `_exp_2d`, `_cos_sin_2d`) **AND** Mode 99 (the actual production 4-way/8-wide hot-loop kernels `_ln_8d`, `_exp_8d_sub`/`emit_exp_8d_body`, `_cos_sin_8d` — zero unaudited fast-path kernels remain):

| Primitive | Audited Domain (2,048 pts) | Mode 1 Max ULP | Mode 99 Hot-Loop Max ULP | Key Edge-Case Audit |
| :--- | :--- | ---: | ---: | :--- |
| `_ln_2d` / `_ln_8d` (branchless $2^{54}$ subnormal scaling) | `[5e-324, 1.79769e308]` (incl. 512 dense near `1.0`) | **2 ULP** | **2 ULP** | Min subnormal `5e-324`: **0 ULP**; `1.0009672`: **2 ULP** |
| `_exp_2d` / `_exp_8d` (full-range split-$k$, `[-746, +715]` clamp) | `[-745.13, +709.7827]` (incl. 256 subnormal pts) | **2 ULP** | **2 ULP** | `-745.13`: **0 ULP**; `-709.0`: **0 ULP**; `+709.7827`: **1 ULP**; `+710.0` $\to$ `+Inf` (exit `25`) |
| `_cos_sin_2d` / `_cos_sin_8d` (3-part Cody-Waite reduction) | `[-9.99e6, +9.99e6]` | **1 ULP** | **1 ULP** | All quadrants & large $|x| \le 9.99\times 10^6$: **1 ULP** |

---

## Hardening & Binary Hygiene Summary

1. **Zero external dependencies:** `dist/leecarter_arm64` is `33,120 B` (`<= 65,536 B`), `otool -L` empty, `nm -u` empty (`rc=0`), `codesign -vvv` valid, `4,564` ARM64 instructions (`1,843` NEON), `0` `udf`, `0` `x18`, and `0` invalid `sp`/`xzr`/`wzr` operand encodings.
2. **Deferred output creation + TOCTOU-free aliasing guard:** Input is copied into a `MAP_PRIVATE | MAP_ANON` buffer and validated before the output file is ever opened (rejected inputs for exit `20`, `21`, `22`, or `25` leave zero empty output file behind). While `in_fd` remains open (pinning the input inode), output is opened with `O_WRONLY | O_CREAT` (no `O_TRUNC`), both descriptors are `fstat64`-checked for `(st_dev, st_ino)` aliasing (exit `12` before any `ftruncate`), and both `in_fd` and `out_fd` `close()` return statuses are verified.
3. **NaN-safe Quickselect, zero-rank SVD guard & overflow propagation:** Quickselect uses strictly NaN-safe ordered branches (`b.pl` / `b.le`), zero-rank time-invariant panels ($\sigma_1 = 0$ or $S_b = 0$) exit deterministically with `25` across all three binaries (verified on repeated-2024 US Total mortality with $M=8$), out-of-range `exp(710)` overflows cleanly to `+Inf` (exit `25`), unused probe discount fields reject `NaN`/`±Inf` (exit `22`) and non-zero finite values (exit `21`), and bijective SplitMix64 path seeding eliminates stream overlap at `seed = 0`.
4. **Fail-closed data manifest:** `scripts/fetch_data.py --verify` is strictly read-only, mutually exclusive with `--download`/`--refresh` (exact argparse exit `2`), and rejects missing files, extra files, symlinks (including dangling symlinks), altered `file_count`, missing/altered source URLs, and byte/SHA-256 mismatches across all 62 pinned files in [`data/manifest.json`](data/manifest.json).

---

## Reproducing Everything Locally

```bash
# 1. Verify pinned primary US mortality, exposure & Treasury data (read-only)
python3 scripts/fetch_data.py --verify

# 2. Emit ARM64+NEON Mach-O, compile fair C baselines, run all 43 pytest gates & hygiene audits
./scripts/verify.sh

# 3. Regenerate empirical receipts, Mode 1 + Mode 99 ULP audit, 20-rep interleaved benchmarks & charts
python3 scripts/run_empirical_and_bench.py
python3 scripts/make_charts.py
```

---

## Scope, Limitations & Where We Lose

- **Single-factor mortality structure & overdispersion:** Classic Lee-Carter (1992) and Brouhns-Denuit-Vermunt (2002) assume a single period index $\kappa_t$ with time-invariant age loadings $b_x$. Residual Poisson deviance is `42.8×` its degrees of freedom on 2006–2024 Total mortality (`10.1×` pre-COVID), full-sample $b_x$ turns negative at ages `0–5`, full-sample drift is statistically insignificant (`-0.455 ± 1.296`), and a Gaussian random walk treats transient pandemic spikes as permanent variance shocks. Multi-factor cohort models (Renshaw-Haberman, Cairns-Blake-Dowd M5–M7) or jump-diffusion / regime-switching $\kappa_t$ processes are better suited for explicit pandemic outlier modeling.
- **Implied deaths, BDV iteration cap & Census exposure transitions:** Deaths $D_{x,t} = m_{x,t} E_{x,t}$ are reconstructed from NCHS central rates and Census resident exposures (`3,135,124.2` implied vs. `3,072,666` registered in 2024). BDV runs a fixed `80` sweeps with no early-stopping check. Exposure series transition across three Census releases: `2006–2009` (2000–2010 Intercensal ages `0..84` + `85+` apportioned by NCHS $L_x$), `2010–2019` (2010–2020 Intercensal direct ages `0..100+`), and `2020–2024` (Vintage 2024 direct ages `0..100+`).
- **Actuarial conventions:** Static $a_{65}$ uses BDV-fitted base-year rates (`e65 = 19.429` vs. observed `19.667`); Treasury par yields are applied directly as effective annual discount rates (`5.45%` BEY vs. `5.52%` effective annual); and the reported `99.5%` metric is a run-off longevity capital proxy, not a full Solvency II Article 101 one-year Basic Own Funds SCR.
- **Where our raw ARM64 kernel loses:**
  - **Full end-to-end throughput vs. Fair `-O3 -mcpu=native` NEON-C (`45.67 ms` vs. `40.39 ms`, `0.88×`):** Once Clang inlines `neon_dual_exp_8d` and 4-way `boxmuller_8_neon` into `run_mc_stage`, LLVM wins both Stage 3 BDV MLE (`0.54 ms` vs. `0.68 ms`) and Stage 4 100k MC + Quantiles (`39.78 ms` vs. `44.90 ms`) by hoisting all constants across loop nests, keeping SplitMix64 states in GPRs, using post-indexed `ld1r.2d`, and avoiding `_boxmuller_8d` / `_ln_8d` / `_cos_sin_8d` subroutine call/spill boundaries.
  - **Single-threaded execution:** All engines run single-threaded on one Apple Silicon P-core; multi-core parallelism is unimplemented and unmeasured here.
  - **Platform specificity:** `dist/leecarter_arm64` targets macOS ARM64 (Apple Silicon) syscalls and Mach-O headers directly; Linux/x86_64 users should use the portable C (`c_baseline/leecarter_c.c`) or Python (`src/reference.py`) implementations.

---

## Author & License

**Md Deluair Hossen** (`deluair@users.noreply.github.com`) · MIT License ([`LICENSE`](LICENSE)).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (leecarter-silicon):** **Fair `-O3 -mcpu=native` NEON-C (LLVM) wins (`0.88×` live on Apple M5 Max: `45.67 ms` raw ARM64 vs `40.39 ms` Fair NEON-C) — Rust / C with explicit NEON intrinsics is strictly superior for production compute.** Once `neon_dual_exp_8d` and 4-way `boxmuller_8_neon` are properly inlined without monolithic-`main()` compiler handicaps, LLVM matches the exact same strict IEEE-754 math (`1.41e-15` max relative diff, `<= 2 ULP`) while running **11.6% faster**, with full compile-time safety, `x86_64`/Linux portability, and trivial multi-threading. Pure raw ARM64+NEON remains valuable here primarily for its `33,120 B` zero-import standalone Mach-O footprint and direct instruction-level verification.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Fair NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`US Mortality BDV MLE + 100k Longevity MC + Quickselect`, Apple M5 Max) | `45.67 ms` (`1.00×`) | **`40.39 ms`** (**`0.88×`**, 11.6% faster) | `71.53 ms` (`1.57×`) | 124.99 ms (`2.74×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`33,120 B`**, `1,843` NEON insns (`4,564` total), **`0` libc/libm imports** | `67,392 B` (`clang`/LLVM; same backend as `rustc`) | `50,792 B` (`libSystem`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
