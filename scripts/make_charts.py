#!/usr/bin/env python3
"""Generate publication-grade assets/header.jpg and 4-panel assets/leecarter_benchmark.png
strictly driven by verified JSON receipts in results/ and data/processed/.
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
PANEL_PATH = REPO_ROOT / "data" / "processed" / "us_mortality_panel.json"


def make_header(emp: dict) -> None:
    """Clean editorial matplotlib header (assets/header.jpg). Zero premature badges or fake metrics."""
    fig, ax = plt.subplots(figsize=(14.0, 4.4), dpi=140)
    bg = "#0B132B"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    # Background silhouette: real US Total BDV log-mortality curve + 40-yr stochastic longevity fan
    full_tot = emp["scenarios"]["full_2006_2024"]["populations"]["total"]
    k_hist = np.array(full_tot["k_bdv"], dtype=float)
    k_mean = np.array(full_tot["k_proj_mean"], dtype=float)
    k_std = np.array(full_tot["k_proj_std"], dtype=float)
    yrs_h = np.array(emp["scenarios"]["full_2006_2024"]["years"], dtype=float)
    yrs_f = np.arange(2025, 2025 + len(k_mean), dtype=float)

    ax.fill_between(yrs_f, k_mean - 1.96 * k_std, k_mean + 1.96 * k_std, color="#3A86FF", alpha=0.14, lw=0)
    ax.fill_between(yrs_f, k_mean - 1.00 * k_std, k_mean + 1.00 * k_std, color="#00BBF9", alpha=0.20, lw=0)
    ax.plot(yrs_h, k_hist, color="#F72585", lw=2.0, alpha=0.45)
    ax.plot(yrs_f, k_mean, color="#00F5D4", lw=1.8, ls="--", alpha=0.45)
    ax.axvline(2024.5, color="#FFFFFF", lw=0.8, ls=":", alpha=0.22)

    # Shift mortality fan cleanly to the right side of the banner so left typography is uncluttered
    ax.set_xlim(1972, 2066)
    ax.set_ylim(float(np.min(k_mean - 2.1 * k_std)), float(np.max(k_mean + 2.1 * k_std)))
    ax.axis("off")

    # Crisp left-aligned typography over dark backdrop
    ax.text(
        0.04, 0.72, "leecarter-silicon",
        transform=ax.transAxes, fontsize=34, fontweight="bold", color="#F8FAFC",
        family="DejaVu Sans",
    )
    ax.text(
        0.04, 0.50,
        "Lee-Carter (1992) SVD · Brouhns-Denuit-Vermunt (2002) Poisson Bilinear MLE",
        transform=ax.transAxes, fontsize=14.2, color="#E2E8F0", family="DejaVu Sans",
    )
    ax.text(
        0.04, 0.34,
        "Stochastic Longevity Projection, Cohort Life Expectancy & Solvency-II Annuity Valuation",
        transform=ax.transAxes, fontsize=12.8, color="#94A3B8", family="DejaVu Sans",
    )
    ax.text(
        0.04, 0.14,
        "Standalone Apple Silicon ARM64 + NEON Mach-O Kernel  |  US CDC NCHS · US Census · US Treasury",
        transform=ax.transAxes, fontsize=11.0, color="#38BDF8", fontweight="normal", family="DejaVu Sans",
    )

    tmp_png = ASSETS_DIR / "_header_tmp.png"
    fig.savefig(tmp_png, dpi=140, bbox_inches="tight", pad_inches=0.18, facecolor=bg)
    plt.close(fig)

    with Image.open(tmp_png) as im:
        im.convert("RGB").save(ASSETS_DIR / "header.jpg", format="JPEG", quality=93, optimize=True)
    tmp_png.unlink()


def make_benchmark_figure(emp: dict, bench: dict) -> None:
    """4-panel empirical longevity + Apple Silicon benchmark figure driven strictly by JSON receipts."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    plt.subplots_adjust(left=0.065, right=0.935, top=0.895, bottom=0.075, wspace=0.28, hspace=0.31)

    # Super-title
    t_arm = bench["engines"]["arm64_macho"]["median_total_ms"]
    t_csimd = bench["engines"]["c_simd"]["median_total_ms"]
    sp_csimd = bench["speedups"]["arm64_vs_c_simd"]
    r20_pct = emp["treasury_curve"]["annuity_discount_rate"] * 100.0
    r_date = emp["treasury_curve"]["observation_date"]
    fig.suptitle(
        f"US Mortality Forecasting & Longevity Capital (CDC NCHS 2006–2024 · 20Y Treasury {r20_pct:.2f}% on {r_date})\n"
        f"Raw Apple Silicon ARM64+NEON ({bench['arm64_macho_stats']['binary_bytes']:,} B, 0 dylibs): "
        f"{t_arm:.2f} ms vs Fair -O3 NEON-C {t_csimd:.2f} ms ({sp_csimd:.2f}× speedup, M = 100,000 paths)",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.975,
    )

    full = emp["scenarios"]["full_2006_2024"]
    pre = emp["scenarios"]["precovid_2006_2019"]
    yrs_full = np.array(full["years"], dtype=float)
    yrs_pre = np.array(pre["years"], dtype=float)
    yrs_proj_full = np.arange(2025, 2025 + 40, dtype=float)
    yrs_proj_pre = np.arange(2020, 2020 + 40, dtype=float)

    # ------------------------------------------------------------------
    # Panel A: BDV Mortality Index kappa_t + 40-Year RWD Longevity Fan
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ft = full["populations"]["total"]
    pt = pre["populations"]["total"]
    kh_full = np.array(ft["k_bdv"])
    km_full = np.array(ft["k_proj_mean"])
    ks_full = np.array(ft["k_proj_std"])
    kh_pre = np.array(pt["k_bdv"])
    km_pre = np.array(pt["k_proj_mean"])
    ks_pre = np.array(pt["k_proj_std"])

    ax.fill_between(yrs_proj_full, km_full - 1.645 * ks_full, km_full + 1.645 * ks_full,
                    color="#2563EB", alpha=0.14, label="Full 2006–2024 P5–P95 fan")
    ax.fill_between(yrs_proj_pre, km_pre - 1.645 * ks_pre, km_pre + 1.645 * ks_pre,
                    color="#059669", alpha=0.22, label="Pre-COVID 2006–2019 P5–P95 fan")
    ax.plot(yrs_full, kh_full, color="#1D4ED8", lw=2.3, marker="o", ms=3.2, label="BDV $\\kappa_t$ (2006–2024)")
    ax.plot(yrs_proj_full, km_full, color="#1D4ED8", lw=1.9, ls="--")
    ax.plot(yrs_pre, kh_pre, color="#047857", lw=1.8, alpha=0.85, label="BDV $\\kappa_t$ (2006–2019)")
    ax.plot(yrs_proj_pre, km_pre, color="#047857", lw=1.6, ls=":")
    ax.axvspan(2019.6, 2021.4, color="#EF4444", alpha=0.12)
    ax.annotate(
        f"COVID-19 shock\n($\\hat\\sigma_\\varepsilon$: {pt['scalars']['rwd_sigma']:.2f} → {ft['scalars']['rwd_sigma']:.2f})",
        xy=(2021, float(kh_full[15])), xytext=(2026, float(kh_full[15]) + 32),
        fontsize=8.3, color="#B91C1C", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.1},
    )
    ax.set_title("A. BDV Poisson Mortality Index $\\kappa_t$ & 40-Yr RWD Fan")
    ax.set_xlabel("Calendar Year")
    ax.set_ylabel("Mortality Index $\\kappa_t$ (lower = longer life)")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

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
    ax.set_xlabel("Age $x$ (years, 0 to 100+)")
    ax.set_ylabel("Age Sensitivity $b_x$ (% of $\\sum b_x = 1$)", color="#0F172A")
    ax.set_title("B. Age-Specific Log-Mortality $a_x$ & Sensitivity $b_x$")
    ax.grid(True, alpha=0.6)

    ax2 = ax.twinx()
    l3 = ax2.plot(ages, ax_full, color="#DC2626", lw=1.6, alpha=0.75, label="BDV mean $\\ln m_x$ ($a_x$, right axis)")
    ax2.set_ylabel("Mean Log-Mortality $a_x$", color="#B91C1C")
    ax2.tick_params(axis="y", colors="#B91C1C")
    ax.annotate(
        "2014–2019 opioid surge\n(negative young-adult $b_x$)",
        xy=(33, float(bx_pre[33] * 100.0)), xytext=(36, float(np.min(bx_pre) * 100.0) - 0.15),
        fontsize=8.0, color="#047857",
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0},
    )
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Age-65 Life Annuity a_65 & Solvency-II 99.5% Capital (SCR)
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
    scrs = [r["scr_995_pct"] for r in recs]

    colors = ["#2563EB", "#3B82F6", "#60A5FA", "#059669", "#10B981", "#34D399"]
    bars = ax.bar(x_pos, means, width=0.56, color=colors, alpha=0.88, edgecolor="#0F172A", lw=0.7, label="Stochastic $\\mathbb{E}[a_{65}]$")
    ax.errorbar(
        x_pos, means,
        yerr=[np.array(means) - np.array(p05s), np.array(p95s) - np.array(means)],
        fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4, label="P5–P95 longevity band",
    )
    ax.scatter(x_pos, p995s, color="#DC2626", marker="^", s=46, zorder=5, label="99.5% Solvency-II $Q_{0.995}(a_{65})$")
    ax.scatter(x_pos, statics, color="#F59E0B", marker="D", s=34, zorder=5, label="Static $a_{65}$ (no improvement)")

    for i, (bar, scr, p995) in enumerate(zip(bars, scrs, p995s)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, p995 + 0.14,
            f"SCR\n+{scr:.1f}%", ha="center", va="bottom",
            fontsize=7.8, fontweight="bold", color="#991B1B" if i < 3 else "#065F46",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(9.0, max(p995s) + 1.05)
    ax.set_ylabel("Immediate Annuity Present Value $a_{65}$ (USD per 1 USD/yr)")
    ax.set_title(f"C. Age-65 Life Annuity & Solvency-II 99.5% SCR (r = {r20_pct:.2f}%)")
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Apple Silicon Compute Benchmark (M=100,000 paths, CNTVCT_EL0)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    eng_keys = ["arm64_macho", "c_simd", "c_scalar", "python_numpy"]
    eng_labels = [
        f"Raw ARM64+NEON\nMach-O ({bench['arm64_macho_stats']['binary_bytes']:,} B, 0 dylibs)",
        "C-SIMD\n(-O3 -mcpu=native NEON)",
        "C-Scalar\n(-O3 -fno-tree-vectorize)",
        "Python / NumPy\nReference",
    ]
    eng_ms = [bench["engines"][k]["median_total_ms"] for k in eng_keys]
    eng_colors = ["#0EA5E9", "#6366F1", "#F59E0B", "#94A3B8"]
    y_pos = np.arange(len(eng_keys))

    hbars = ax.barh(y_pos, eng_ms, height=0.56, color=eng_colors, edgecolor="#0F172A", lw=0.8)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(eng_labels, fontsize=8.8)
    ax.set_xlabel("Median Compute Time (ms, CNTVCT_EL0 — lower is faster)")
    ax.set_title(f"D. {bench['hardware']} Compute Benchmark (M = 100,000 × 40 yr × 101 ages)")
    ax.set_xlim(0, max(eng_ms) * 1.40)
    ax.grid(True, axis="x", alpha=0.6)

    for i, (bar, ms) in enumerate(zip(hbars, eng_ms)):
        ratio = ms / eng_ms[0]
        tag = f"{ms:.2f} ms (1.00×)" if i == 0 else f"{ms:.2f} ms ({ratio:.2f}× slower)"
        ax.text(
            ms + max(eng_ms) * 0.015, bar.get_y() + bar.get_height() / 2.0,
            tag, va="center", ha="left", fontsize=8.6,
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
    print(f"Generated assets/header.jpg ({(ASSETS_DIR / 'header.jpg').stat().st_size:,} B) and assets/leecarter_benchmark.png ({(ASSETS_DIR / 'leecarter_benchmark.png').stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
