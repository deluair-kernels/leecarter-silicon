#!/usr/bin/env python3
"""Generate publication-grade assets/header.jpg and 4-panel assets/leecarter_benchmark.png
strictly driven by verified JSON receipts in results/ (true empirical quantiles, zero-based bars).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
RESULTS_DIR = REPO_ROOT / "results"


def make_header(emp: dict) -> None:
    """Clean editorial matplotlib header (assets/header.jpg) with separated right-hand longevity fan."""
    fig = plt.figure(figsize=(14.0, 4.2), dpi=140)
    bg = "#0B132B"
    fig.patch.set_facecolor(bg)

    # Full-canvas dark backdrop for left-aligned typography (zero visual overlap with right fan!)
    ax_txt = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_txt.set_facecolor(bg)
    ax_txt.axis("off")

    ax_txt.text(
        0.035, 0.72, "leecarter-silicon",
        transform=ax_txt.transAxes, fontsize=34, fontweight="bold", color="#F8FAFC",
        family="DejaVu Sans",
    )
    ax_txt.text(
        0.035, 0.50,
        "Lee-Carter (1992) SVD · Brouhns-Denuit-Vermunt (2002) Poisson MLE",
        transform=ax_txt.transAxes, fontsize=13.6, color="#E2E8F0", family="DejaVu Sans",
    )
    ax_txt.text(
        0.035, 0.34,
        "Stochastic Longevity Projection, Cohort Life Expectancy & Life-Annuity Valuation",
        transform=ax_txt.transAxes, fontsize=12.0, color="#94A3B8", family="DejaVu Sans",
    )
    ax_txt.text(
        0.035, 0.14,
        "Standalone Apple Silicon ARM64 + NEON Mach-O  |  US CDC NCHS · US Census · US Treasury",
        transform=ax_txt.transAxes, fontsize=10.6, color="#38BDF8", family="DejaVu Sans",
    )

    # Dedicated right-side inset axes for real US Total BDV kappa_t + true empirical P5-P95 fan
    ax_fan = fig.add_axes([0.62, 0.10, 0.35, 0.80])
    ax_fan.set_facecolor("#0F1B3D")
    full_tot = emp["scenarios"]["full_2006_2024"]["populations"]["total"]
    k_hist = np.array(full_tot["k_bdv"], dtype=float)
    k_p50 = np.array(full_tot["k_proj_p50"], dtype=float)
    k_p05 = np.array(full_tot["k_proj_p05"], dtype=float)
    k_p95 = np.array(full_tot["k_proj_p95"], dtype=float)
    yrs_h = np.array(emp["scenarios"]["full_2006_2024"]["years"], dtype=float)
    yrs_f = np.arange(2025, 2025 + len(k_p50), dtype=float)

    ax_fan.fill_between(yrs_f, k_p05, k_p95, color="#3A86FF", alpha=0.26, lw=0)
    ax_fan.plot(yrs_h, k_hist, color="#F72585", lw=2.2, alpha=0.90)
    ax_fan.plot(yrs_f, k_p50, color="#00F5D4", lw=2.0, ls="--", alpha=0.90)
    ax_fan.axvline(2024.5, color="#FFFFFF", lw=0.8, ls=":", alpha=0.35)
    ax_fan.set_xlim(2005, 2065)
    ax_fan.set_ylim(float(np.min(k_p05)) - 6.0, float(np.max(k_p95)) + 6.0)
    for spine in ax_fan.spines.values():
        spine.set_color("#1E3A5F")
        spine.set_linewidth(0.8)
    ax_fan.tick_params(colors="#64748B", labelsize=7.5)
    ax_fan.set_title("US Total BDV $\\kappa_t$ (2006–2024) & Empirical P5–P95 Fan (to 2064)", color="#CBD5E1", fontsize=8.3, pad=6)

    tmp_png = ASSETS_DIR / "_header_tmp.png"
    fig.savefig(tmp_png, dpi=140, facecolor=bg)
    plt.close(fig)

    with Image.open(tmp_png) as im:
        im.convert("RGB").save(ASSETS_DIR / "header.jpg", format="JPEG", quality=93, optimize=True)
    tmp_png.unlink()


def make_benchmark_figure(emp: dict, bench: dict) -> None:
    """4-panel empirical longevity + Apple Silicon benchmark figure driven strictly by JSON receipts."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.9), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    plt.subplots_adjust(left=0.06, right=0.94, top=0.895, bottom=0.075, wspace=0.35, hspace=0.33)

    t_arm = bench["engines"]["arm64_macho"]["median_total_ms"]
    t_csimd = bench["engines"]["c_simd"]["median_total_ms"]
    sp_csimd = bench["speedups"]["arm64_vs_c_simd"]
    r20_pct = emp["treasury_curve"]["annuity_discount_rate"] * 100.0
    r_date = emp["treasury_curve"]["observation_date"]
    fig.suptitle(
        f"US Mortality Forecasting & Longevity Capital (CDC NCHS 2006–2024 · 20Y Treasury {r20_pct:.2f}% on {r_date})\n"
        f"{bench['hardware']} · Raw ARM64+NEON ({bench['arm64_macho_stats']['binary_bytes']:,} B, 0 dylibs): "
        f"{t_arm:.2f} ms vs Fair -O3 -mcpu=native NEON-C {t_csimd:.2f} ms ({sp_csimd:.2f}×, 20 interleaved reps)",
        fontsize=12.2, fontweight="bold", color="#0F172A", y=0.975,
    )

    full = emp["scenarios"]["full_2006_2024"]
    pre = emp["scenarios"]["precovid_2006_2019"]
    yrs_full = np.array(full["years"], dtype=float)
    yrs_pre = np.array(pre["years"], dtype=float)
    yrs_proj_full = np.arange(2025, 2025 + 40, dtype=float)
    yrs_proj_pre = np.arange(2020, 2020 + 40, dtype=float)

    # ------------------------------------------------------------------
    # Panel A: BDV Mortality Index kappa_t + TRUE Empirical P5-P95 Fan
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ft = full["populations"]["total"]
    pt = pre["populations"]["total"]
    kh_full = np.array(ft["k_bdv"])
    kp50_full = np.array(ft["k_proj_p50"])
    kp05_full = np.array(ft["k_proj_p05"])
    kp95_full = np.array(ft["k_proj_p95"])
    kh_pre = np.array(pt["k_bdv"])
    kp50_pre = np.array(pt["k_proj_p50"])
    kp05_pre = np.array(pt["k_proj_p05"])
    kp95_pre = np.array(pt["k_proj_p95"])

    ax.fill_between(yrs_proj_full, kp05_full, kp95_full,
                    color="#2563EB", alpha=0.14, label="Full 2006–2024 empirical P5–P95 (to 2064)")
    ax.fill_between(yrs_proj_pre, kp05_pre, kp95_pre,
                    color="#059669", alpha=0.24, label="Pre-COVID 2006–2019 empirical P5–P95 (to 2059)")
    ax.plot(yrs_full, kh_full, color="#1D4ED8", lw=2.3, marker="o", ms=3.0, label="BDV $\\kappa_t$ (2006–2024)")
    ax.plot(yrs_proj_full, kp50_full, color="#1D4ED8", lw=1.9, ls="--")
    ax.plot(yrs_pre, kh_pre, color="#047857", lw=1.8, alpha=0.85, label="BDV $\\kappa_t$ (2006–2019)")
    ax.plot(yrs_proj_pre, kp50_pre, color="#047857", lw=1.6, ls=":")
    ax.axvspan(2019.6, 2021.4, color="#EF4444", alpha=0.12)
    ax.annotate(
        f"COVID-19 shock\n($\\hat\\sigma_\\varepsilon$: {pt['scalars']['rwd_sigma']:.2f} → {ft['scalars']['rwd_sigma']:.2f})",
        xy=(2021, float(kh_full[15])), xytext=(2026, float(kh_full[15]) + 32),
        fontsize=8.2, color="#B91C1C", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.1},
    )
    ax.set_title("A. BDV Poisson Mortality Index $\\kappa_t$ & 40-Yr Empirical RWD Fan")
    ax.set_xlabel("Calendar Year")
    ax.set_ylabel("Mortality Index $\\kappa_t$ (lower = longer life)")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel B: Age Sensitivity b_x & Base Log-Mortality a_x (0..100+)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ages = np.arange(101)
    bx_full = np.array(ft["b_bdv"])
    bx_pre = np.array(pt["b_bdv"])
    ax_full = np.array(ft["a_bdv"])

    l1 = ax.plot(ages, bx_full * 100.0, color="#1D4ED8", lw=2.1, label="BDV $b_x$ (% share, Full 2006–2024)")
    l2 = ax.plot(ages, bx_pre * 100.0, color="#059669", lw=1.9, ls="--", label="BDV $b_x$ (% share, Pre-COVID 2006–2019)")
    ax.axhline(0.0, color="#64748B", lw=0.9, ls=":")
    ax.set_ylim(float(min(np.min(bx_pre), np.min(bx_full)) * 100.0) - 0.8,
                float(max(np.max(bx_pre), np.max(bx_full)) * 100.0) + 2.4)
    ax.set_xlabel("Age $x$ (years, 0 to 100+)")
    ax.set_ylabel("Age Sensitivity $b_x$ (% of $\\sum b_x = 1$)", color="#0F172A")
    ax.set_title("B. Age-Specific Log-Mortality $a_x$ & Sensitivity $b_x$")
    ax.grid(True, alpha=0.6)

    ax2 = ax.twinx()
    l3 = ax2.plot(ages, ax_full, color="#DC2626", lw=1.6, alpha=0.75, label="BDV mean $\\ln m_x$ ($a_x$, right axis)")
    ax2.set_ylabel("Mean Log-Mortality $a_x$", color="#B91C1C")
    ax2.tick_params(axis="y", colors="#B91C1C")
    ax.annotate(
        "Pre-COVID negative $b_x$\n(ages 24–41; also 10–12,\n55–61, 98–100)",
        xy=(34, float(bx_pre[34] * 100.0)), xytext=(56, -5.8),
        fontsize=7.6, color="#047857",
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0},
    )
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper center", bbox_to_anchor=(0.56, 0.99), fontsize=7.5, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel C: Age-65 Life Annuity & Run-Off 99.5% Longevity Capital Proxy (zero-based!)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cats = ["Total\n(Full)", "Male\n(Full)", "Female\n(Full)", "Total\n(Pre-COVID)", "Male\n(Pre-COVID)", "Female\n(Pre-COVID)"]
    recs = [
        full["populations"]["total"]["scalars"],
        full["populations"]["male"]["scalars"],
        full["populations"]["female"]["scalars"],
        pre["populations"]["total"]["scalars"],
        pre["populations"]["male"]["scalars"],
        pre["populations"]["female"]["scalars"],
    ]
    x_pos = np.arange(len(cats))
    means = [r["a65_mean"] for r in recs]
    p05s = [r["a65_p05"] for r in recs]
    p95s = [r["a65_p95"] for r in recs]
    p995s = [r["a65_p995"] for r in recs]
    statics = [r["base_a65_static"] for r in recs]
    caps = [r["runoff_995_cap_pct"] for r in recs]

    colors = ["#2563EB", "#3B82F6", "#60A5FA", "#059669", "#10B981", "#34D399"]
    bars = ax.bar(x_pos, means, width=0.54, color=colors, alpha=0.86, edgecolor="#0F172A", lw=0.7, label="Stochastic $\\mathbb{E}[a_{65}]$")
    ax.errorbar(
        x_pos, means,
        yerr=[np.array(means) - np.array(p05s), np.array(p95s) - np.array(means)],
        fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4, label="Empirical P5–P95 band",
    )
    ax.scatter(x_pos, p995s, color="#DC2626", marker="^", s=44, zorder=5, label="Run-off $Q_{0.995}(a_{65})$")
    ax.scatter(x_pos, statics, color="#F59E0B", marker="D", s=32, zorder=5, label="Fitted static $a_{65}$")

    for i, (bar, cap, p995) in enumerate(zip(bars, caps, p995s)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, p995 + 0.35,
            f"Proxy\n+{cap:.1f}%", ha="center", va="bottom",
            fontsize=7.6, fontweight="bold", color="#991B1B" if i < 3 else "#065F46",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylim(0.0, max(p995s) + 5.2)
    ax.set_ylabel("Immediate Annuity PV $a_{65}$ (USD per 1 USD/yr)")
    ax.set_title(f"C. Age-65 Annuity & Run-Off 99.5% Capital Proxy (r = {r20_pct:.2f}%)")
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(loc="upper center", fontsize=7.5, framealpha=0.95, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Matched Compute Benchmark (20 Interleaved Reps, Honest Timers!)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    eng_keys = ["arm64_macho", "c_simd", "c_scalar", "python_numpy"]
    eng_labels = [
        f"Raw ARM64+NEON\n({bench['arm64_macho_stats']['binary_bytes']:,} B, 0 dylibs)",
        "Fair C-SIMD\n(-O3 -mcpu=native NEON)",
        "Matched C-Scalar\n(-O3 -fno-tree-vectorize)",
        "Python / NumPy\n(perf_counter_ns)",
    ]
    eng_ms = [bench["engines"][k]["median_total_ms"] for k in eng_keys]
    eng_colors = ["#0EA5E9", "#6366F1", "#F59E0B", "#94A3B8"]
    y_pos = np.arange(len(eng_keys))

    hbars = ax.barh(y_pos, eng_ms, height=0.56, color=eng_colors, edgecolor="#0F172A", lw=0.8)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(eng_labels, fontsize=8.5)
    ax.set_xlabel("Median Compute Time (ms; CNTVCT_EL0 native / perf_counter_ns Python)")
    ax.set_title(f"D. {bench['hardware']} Fair Matched Benchmark (20 Interleaved Reps)")
    ax.set_xlim(0, max(eng_ms) * 1.42)
    ax.grid(True, axis="x", alpha=0.6)

    for i, (bar, ms) in enumerate(zip(hbars, eng_ms)):
        ratio = ms / eng_ms[0]
        if i == 0:
            tag = f"{ms:.2f} ms (1.00×)"
        elif ratio < 0.995:
            tag = f"{ms:.2f} ms ({ratio:.2f}×, {(1.0 - ratio) * 100.0:.1f}% faster)"
        elif ratio <= 1.005:
            tag = f"{ms:.2f} ms ({ratio:.2f}× parity)"
        else:
            tag = f"{ms:.2f} ms ({ratio:.2f}× slower)"
        ax.text(
            ms + max(eng_ms) * 0.015, bar.get_y() + bar.get_height() / 2.0,
            tag, va="center", ha="left", fontsize=8.5,
            fontweight="bold" if i == 0 else "normal",
            color="#0369A1" if i == 0 else "#1E293B",
        )

    fig.savefig(ASSETS_DIR / "leecarter_benchmark.png", dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    emp = json.loads((RESULTS_DIR / "empirical_longevity.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS_DIR / "benchmark.json").read_text(encoding="utf-8"))
    make_header(emp)
    make_benchmark_figure(emp, bench)
    print(
        f"Generated assets/header.jpg ({(ASSETS_DIR / 'header.jpg').stat().st_size:,} B) and "
        f"assets/leecarter_benchmark.png ({(ASSETS_DIR / 'leecarter_benchmark.png').stat().st_size:,} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
