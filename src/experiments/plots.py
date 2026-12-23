"""EvoSearch AI için Türkçe akademik Matplotlib görselleştirmeleri (Aşama 9, Adım 12).

YALNIZCA önceden hesaplanmış Aşama 11 analiz CSV dosyalarını okur (aramayı veya
GA'yı asla yeniden çalıştırmaz) ve tutarlı renkler, ayrılmış derinlikler, Türkçe
akademik başlık/etiketler, açık birimler ve %95 CI ile yüksek çözünürlüklü
(200 DPI) PNG şekilleri üretir.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.runner import ALGORITHMS

DEFAULT_DPI: Final[int] = 200
DEFAULT_ANALYSIS_DIR: Final[Path] = Path("results") / "analysis" / "stage9_analysis_v1"

ALGO_COLORS: Final[dict[str, str]] = {
    "minimax": "#7F7F7F",
    "alphabeta_default": "#D62728",
    "random_ordering": "#FF7F0E",
    "center_first": "#9467BD",
    "handcrafted": "#1F77B4",
    "ga_frozen": "#2CA02C",
}

ALGO_LABELS_TR: Final[dict[str, str]] = {
    "minimax": "Minimax",
    "alphabeta_default": "Temel\nAlpha-Beta",
    "random_ordering": "Rastgele\nSıralama",
    "center_first": "Merkez\nÖncelikli",
    "handcrafted": "El Yapımı\n(DEFAULT)",
    "ga_frozen": "GA\n(D2, s=101)",
}

ALGO_SHORT_TR: Final[dict[str, str]] = {
    "minimax": "Minimax",
    "alphabeta_default": "Temel AB",
    "random_ordering": "Rastgele",
    "center_first": "Merkez",
    "handcrafted": "El Yapımı",
    "ga_frozen": "GA (D2)",
}

PHASE_LABELS_TR: Final[dict[str, str]] = {
    "early": "Erken Oyun\n(n=20)",
    "midgame": "Orta Oyun\n(n=20)",
    "late": "Oyun Sonu\n(n=20)",
}

DEFAULT_TRAIN_FITNESS_REF: Final[float] = -19.1667


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_nodes_and_time_by_depth(summary_df: pd.DataFrame, out_path: Path, dpi: int = DEFAULT_DPI) -> Path:
    """Şekil 1: Derinlik 3 ve Derinlik 4 ayrı olacak şekilde algoritmaya göre genişletilen düğümler ve arama süresi."""
    _configure_style()
    depths = sorted(summary_df["depth"].unique())
    if len(depths) != 2:
        raise ValueError(f"Expected 2 depths for 2x2 plot, got {depths}.")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    algos = [a for a in ALGORITHMS if a in set(summary_df["algorithm"])]
    x = np.arange(len(algos))
    colors = [ALGO_COLORS[a] for a in algos]
    labels = [ALGO_LABELS_TR[a] for a in algos]

    for col_idx, depth_val in enumerate(depths):
        dsub = summary_df[summary_df["depth"] == depth_val].set_index("algorithm").loc[algos]

        # Satır 0: Genişletilen Düğümler
        ax_n = axes[0, col_idx]
        means = dsub["expanded_mean"].to_numpy(dtype=float)
        # Asimetrik %95 Bootstrap CI hata çubuklarını negatif değer olmayacak şekilde kırp
        lo = np.maximum(0.0, means - dsub["expanded_ci95_low"].to_numpy(dtype=float))
        hi = np.maximum(0.0, dsub["expanded_ci95_high"].to_numpy(dtype=float) - means)
        bars_n = ax_n.bar(
            x,
            means,
            width=0.6,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            yerr=[lo, hi],
            capsize=4,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
        ax_n.set_title(f"Derinlik {depth_val}: Ortalama Genişletilen Düğüm (%95 GA)")
        ax_n.set_ylabel("Genişletilen Düğüm Sayısı (Expanded Nodes)")
        ax_n.set_xticks(x)
        ax_n.set_xticklabels(labels, fontsize=8.5)
        ax_n.grid(axis="y", linestyle=":", alpha=0.6)
        y_max_n = float(np.max(means + hi))
        ax_n.set_ylim(0, y_max_n * 1.18)
        for bar, val, err_h in zip(bars_n, means, hi):
            ax_n.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err_h + y_max_n * 0.02,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

        # Satır 1: Arama Süresi (ms)
        ax_t = axes[1, col_idx]
        t_means = dsub["elapsed_ms_mean"].to_numpy(dtype=float)
        t_lo = np.maximum(0.0, t_means - dsub["elapsed_ms_ci95_low"].to_numpy(dtype=float))
        t_hi = np.maximum(0.0, dsub["elapsed_ms_ci95_high"].to_numpy(dtype=float) - t_means)
        ov_pcts = dsub["ordering_overhead_est_pct"].to_numpy(dtype=float)
        bars_t = ax_t.bar(
            x,
            t_means,
            width=0.6,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            yerr=[t_lo, t_hi],
            capsize=4,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
        ax_t.set_title(f"Derinlik {depth_val}: Ortalama Arama Süresi (%95 GA)")
        ax_t.set_ylabel("Arama Süresi (ms / konum)")
        ax_t.set_xticks(x)
        ax_t.set_xticklabels(labels, fontsize=8.5)
        ax_t.grid(axis="y", linestyle=":", alpha=0.6)
        y_max_t = float(np.max(t_means + t_hi))
        ax_t.set_ylim(0, y_max_t * 1.24)
        for bar, val, err_h, ov in zip(bars_t, t_means, t_hi, ov_pcts):
            ov_tag = f"\n(ek yük ~%{ov:.0f})" if (not np.isnan(ov) and ov >= 1.0) else ""
            ax_t.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err_h + y_max_t * 0.02,
                f"{val:.2f} ms{ov_tag}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    fig.suptitle(
        "EvoSearch AI — Sabit Derinlik Kıyaslaması: Genişletilen Düğümler ve Arama Süresi (60 Bağımsız Konum)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_ga_vs_handcrafted_by_phase(
    phase_summary_df: pd.DataFrame,
    ga_vs_hc_phase_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Şekil 2: Her derinlikte oyun fazları boyunca GA Frozen ve Handcrafted yöntemlerinin yakın plan karşılaştırması."""
    _configure_style()
    depths = sorted(ga_vs_hc_phase_df["depth"].unique())
    phases = ["early", "midgame", "late"]

    fig, axes = plt.subplots(1, len(depths), figsize=(13.5, 5.6))
    if len(depths) == 1:
        axes = [axes]

    x = np.arange(len(phases))
    w = 0.34

    for ax, depth_val in zip(axes, depths):
        psub = phase_summary_df[phase_summary_df["depth"] == depth_val]
        hc_df = psub[psub["algorithm"] == "handcrafted"].set_index("phase").loc[phases]
        ga_df = psub[psub["algorithm"] == "ga_frozen"].set_index("phase").loc[phases]
        cmp_df = ga_vs_hc_phase_df[ga_vs_hc_phase_df["depth"] == depth_val].set_index("phase").loc[phases]

        hc_m = hc_df["expanded_mean"].to_numpy(dtype=float)
        hc_lo = np.maximum(0.0, hc_m - hc_df["expanded_ci95_low"].to_numpy(dtype=float))
        hc_hi = np.maximum(0.0, hc_df["expanded_ci95_high"].to_numpy(dtype=float) - hc_m)

        ga_m = ga_df["expanded_mean"].to_numpy(dtype=float)
        ga_lo = np.maximum(0.0, ga_m - ga_df["expanded_ci95_low"].to_numpy(dtype=float))
        ga_hi = np.maximum(0.0, ga_df["expanded_ci95_high"].to_numpy(dtype=float) - ga_m)

        b_hc = ax.bar(
            x - w / 2.0,
            hc_m,
            width=w,
            label="El Yapımı (DEFAULT)",
            color=ALGO_COLORS["handcrafted"],
            edgecolor="#222222",
            linewidth=0.6,
            yerr=[hc_lo, hc_hi],
            capsize=4,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        b_ga = ax.bar(
            x + w / 2.0,
            ga_m,
            width=w,
            label="GA (D2, s=101)",
            color=ALGO_COLORS["ga_frozen"],
            edgecolor="#222222",
            linewidth=0.6,
            yerr=[ga_lo, ga_hi],
            capsize=4,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )

        y_top = float(max(np.max(hc_m + hc_hi), np.max(ga_m + ga_hi)))
        ax.set_ylim(0, y_top * 1.28)
        ax.set_xticks(x)
        ax.set_xticklabels([PHASE_LABELS_TR[p] for p in phases])
        ax.set_ylabel("Ortalama Genişletilen Düğüm (Expanded Nodes)")
        ax.set_title(f"Derinlik {depth_val}: Oyun Fazına Göre GA vs El Yapımı (%95 GA)")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True, fontsize=8.8)

        for i, ph in enumerate(phases):
            top_pair = max(hc_m[i] + hc_hi[i], ga_m[i] + ga_hi[i])
            red = float(cmp_df.loc[ph, "node_reduction_pct"])
            imp = int(cmp_df.loc[ph, "improved_positions"])
            tie = int(cmp_df.loc[ph, "tied_positions"])
            reg = int(cmp_df.loc[ph, "regressed_positions"])
            sign = "+" if red >= 0 else ""
            ax.text(
                x[i],
                top_pair + y_top * 0.035,
                f"Fark: {sign}{red:.1f}%\n(+{imp} / ={tie} / -{reg})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
            )
            ax.text(
                b_hc[i].get_x() + b_hc[i].get_width() / 2.0,
                hc_m[i] * 0.5,
                f"{hc_m[i]:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=8.2,
                fontweight="bold",
            )
            ax.text(
                b_ga[i].get_x() + b_ga[i].get_width() / 2.0,
                ga_m[i] * 0.5,
                f"{ga_m[i]:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=8.2,
                fontweight="bold",
            )

    fig.suptitle(
        "Yakın Plan Ablasyon: GA (D2) vs El Yapımı (Aynı 7 Özellik, Sadece Ağırlık Farkı)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_achievable_depth_10ms(depth_df: pd.DataFrame, out_path: Path, dpi: int = DEFAULT_DPI) -> Path:
    """Şekil 3: Tekdüze 10 ms bütçe altında ulaşılabilir arama derinliği ve d>=3 / d>=4 ulaşma oranları."""
    _configure_style()
    algos = [a for a in ALGORITHMS if a in set(depth_df["algorithm"])]
    dsub = depth_df.set_index("algorithm").loc[algos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    x = np.arange(len(algos))
    colors = [ALGO_COLORS[a] for a in algos]
    labels = [ALGO_LABELS_TR[a] for a in algos]

    # Sol: %95 CI ile ortalama ulaşılabilir derinlik
    means = dsub["achieved_depth_mean"].to_numpy(dtype=float)
    lo = np.maximum(0.0, means - dsub["achieved_depth_ci95_low"].to_numpy(dtype=float))
    hi = np.maximum(0.0, dsub["achieved_depth_ci95_high"].to_numpy(dtype=float) - means)
    bars1 = ax1.bar(
        x,
        means,
        width=0.58,
        color=colors,
        edgecolor="#222222",
        linewidth=0.6,
        yerr=[lo, hi],
        capsize=4,
        error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
    )
    ax1.set_title("10 ms Kümülatif Bütçede Ortalama Derinlik (%95 GA)")
    ax1.set_ylabel("Tamamlanan Son Derinlik (Katman / Ply)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, float(np.max(means + hi)) * 1.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    for bar, val, err_h in zip(bars1, means, hi):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err_h + 0.08,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    # Sağ: d >= 3 ve d >= 4 eşiklerine ulaşma yüzdesi
    w = 0.36
    p3 = dsub["pct_reaching_d3_plus"].to_numpy(dtype=float)
    p4 = dsub["pct_reaching_d4_plus"].to_numpy(dtype=float)
    b3 = ax2.bar(x - w / 2.0, p3, width=w, label="Derinlik ≥ 3", color="#4C78A8", edgecolor="#222222", linewidth=0.5)
    b4 = ax2.bar(x + w / 2.0, p4, width=w, label="Derinlik ≥ 4", color="#2CA02C", edgecolor="#222222", linewidth=0.5)
    ax2.set_title("10 ms İçinde Derinlik Eşiğine Ulaşma Oranı (%)")
    ax2.set_ylabel("Konumların Yüzdesi (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                f"%{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )

    fig.suptitle(
        "Zaman Bütçesi Deneyi: Tekdüze 10 ms Kümülatif Bütçede Ulaşılabilir Derinlik (60 Bağımsız Konum)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_tournament_results(tournament_df: pd.DataFrame, out_path: Path, dpi: int = DEFAULT_DPI) -> Path:
    """Şekil 4: 400 maçlık rol değişimli turnuva G/B/M dağılımı ve çift-açılış %95 CI ile Skor Oranı."""
    _configure_style()
    opp_order = [o for o in ("handcrafted", "center_first", "random_ordering", "alphabeta_default", "minimax") if o in set(tournament_df["opponent"])]
    tsub = tournament_df.set_index("opponent").loc[opp_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    x = np.arange(len(opp_order))
    opp_labels = [f"vs\n{ALGO_SHORT_TR[o]}" for o in opp_order]

    # Sol: 80 maç üzerinden yığılmış G/B/M dağılımı
    wins = tsub["ga_wins"].to_numpy(dtype=float)
    draws = tsub["draws"].to_numpy(dtype=float)
    losses = tsub["ga_losses"].to_numpy(dtype=float)
    ax1.bar(x, wins, width=0.55, label="GA Galibiyet (W)", color="#2CA02C", edgecolor="#222222", linewidth=0.5)
    ax1.bar(x, draws, width=0.55, bottom=wins, label="Beraberlik (D)", color="#BFBFBF", edgecolor="#222222", linewidth=0.5)
    ax1.bar(x, losses, width=0.55, bottom=wins + draws, label="Rakip Galibiyet (L)", color="#D62728", edgecolor="#222222", linewidth=0.5)
    ax1.set_title("GA (D2) Maç Sonuçları Dağılımı (Her Rakibe 80 Maç)")
    ax1.set_ylabel("Maç Sayısı (Toplam = 80 / Rakip)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(opp_labels, fontsize=8.8)
    ax1.set_ylim(0, 96)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.2)
    for i in range(len(opp_order)):
        ax1.text(i, wins[i] / 2.0, f"{int(wins[i])}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        ax1.text(i, wins[i] + draws[i] / 2.0, f"{int(draws[i])}", ha="center", va="center", color="#222222", fontweight="bold", fontsize=8.5)
        ax1.text(i, wins[i] + draws[i] + losses[i] / 2.0, f"{int(losses[i])}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)

    # Sağ: Çift-açılış %95 CI ve %50 eşitlik çizgisi ile skor oranı
    sr = tsub["score_rate_pct"].to_numpy(dtype=float)
    sr_lo = np.maximum(0.0, sr - tsub["score_rate_ci95_low_pct"].to_numpy(dtype=float))
    sr_hi = np.maximum(0.0, tsub["score_rate_ci95_high_pct"].to_numpy(dtype=float) - sr)
    bar_colors = [ALGO_COLORS[o] for o in opp_order]
    ax2.axhline(50.0, color="#333333", linestyle="--", linewidth=1.2, label="Eşitlik Çizgisi (%50)")
    ax2.errorbar(
        x,
        sr,
        yerr=[sr_lo, sr_hi],
        fmt="o",
        markersize=8,
        color="#2CA02C",
        ecolor="#222222",
        elinewidth=1.4,
        capsize=5,
        label="GA Skor Oranı (%95 GA)",
    )
    for i, (val, lo_e, hi_e, c) in enumerate(zip(sr, sr_lo, sr_hi, bar_colors)):
        ax2.scatter([i], [val], color=c, s=55, zorder=5, edgecolor="#222222", linewidth=0.7)
        ax2.text(
            i,
            val + hi_e + 1.4,
            f"%{val:.1f}\n[%{val - lo_e:.1f}, %{val + hi_e:.1f}]",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.set_title("GA Skor Oranı = (W + 0.5D)/N (%95 Çift-Açılış GA)")
    ax2.set_ylabel("Skor Oranı (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(opp_labels, fontsize=8.8)
    ax2.set_ylim(30, 72)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Adil Turnuva Sonuçları: Derinlik 4, 40 Çeşitli Açılış × Rol Değişimi = 400 Maç",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_ga_training_convergence(
    conv_df: pd.DataFrame,
    out_path: Path,
    *,
    default_fitness_ref: float = DEFAULT_TRAIN_FITNESS_REF,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Şekil 5: 10 bağımsız eğitim tohumundan elde edilen 0..20 nesilleri boyunca gerçek GA yakınsama eğrisi."""
    _configure_style()
    csub = conv_df.sort_values("generation")
    gens = csub["generation"].to_numpy(dtype=int)

    bf_m = csub["best_fitness_mean"].to_numpy(dtype=float)
    bf_lo = csub["best_fitness_ci95_low"].to_numpy(dtype=float)
    bf_hi = csub["best_fitness_ci95_high"].to_numpy(dtype=float)

    mf_m = csub["mean_fitness_mean"].to_numpy(dtype=float)
    mf_lo = csub["mean_fitness_ci95_low"].to_numpy(dtype=float)
    mf_hi = csub["mean_fitness_ci95_high"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(gens, bf_m, color=ALGO_COLORS["ga_frozen"], linewidth=2.2, marker="o", markersize=4.5, label="En İyi Uygunluk Ortalaması (10 Tohum)")
    ax.fill_between(gens, bf_lo, bf_hi, color=ALGO_COLORS["ga_frozen"], alpha=0.20, label="En İyi Uygunluk %95 GA")

    ax.plot(gens, mf_m, color=ALGO_COLORS["handcrafted"], linewidth=2.0, linestyle="-.", marker="s", markersize=4.0, label="Popülasyon Ortalama Uygunluğu (10 Tohum)")
    ax.fill_between(gens, mf_lo, mf_hi, color=ALGO_COLORS["handcrafted"], alpha=0.16, label="Popülasyon Ort. %95 GA")

    ax.axhline(
        default_fitness_ref,
        color="#D62728",
        linestyle="--",
        linewidth=1.4,
        label=f"El Yapımı Referans (DEFAULT = {default_fitness_ref:.4f})",
    )

    ax.set_title("GA Eğitim Yakınsaması: 10 Bağımsız Tohum (D2, Eğitim Seti = 60 Konum, d = 3)")
    ax.set_xlabel("Nesil (Generation)")
    ax.set_ylabel("Uygunluk — Fitness (-Ortalama Genişletilen Düğüm)")
    ax.set_xticks(gens)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=8.6)

    y_low = float(np.min(mf_lo))
    y_high = float(np.max(bf_hi))
    ax.set_ylim(y_low - 0.08, y_high + 0.14)

    # Nesil 0 ve Nesil 20 değerlerini boş alana temiz şekilde işaretle
    ax.annotate(
        f"Nesil 0: {bf_m[0]:.2f}",
        xy=(gens[0], bf_m[0]),
        xytext=(gens[0] + 0.8, y_high + 0.02),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
        fontsize=8.4,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CCCCCC"},
    )
    ax.annotate(
        f"Nesil 20: {bf_m[-1]:.4f}",
        xy=(gens[-1], bf_m[-1]),
        xytext=(gens[-1] - 4.8, bf_m[-1] - 0.13),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
        fontsize=8.4,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CCCCCC"},
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def generate_all_plots(
    analysis_dir: str | Path = DEFAULT_ANALYSIS_DIR,
    *,
    plots_subdir: str = "plots",
    dpi: int = DEFAULT_DPI,
) -> dict[str, str]:
    """Aşama 11 analiz CSV çıktılarından tüm Aşama 9 Türkçe Matplotlib grafiklerini üretir."""
    base = Path(analysis_dir)
    out_dir = base / plots_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(base / "summary_by_algorithm_depth.csv")
    phase_summary_df = pd.read_csv(base / "summary_by_algorithm_depth_phase.csv")
    ga_vs_hc_phase_df = pd.read_csv(base / "ga_vs_handcrafted_by_phase.csv")

    generated: dict[str, str] = {}
    p1 = plot_nodes_and_time_by_depth(summary_df, out_dir / "fig1_nodes_and_time_by_depth.png", dpi=dpi)
    generated["fig1_nodes_and_time_by_depth"] = p1.as_posix()

    p2 = plot_ga_vs_handcrafted_by_phase(
        phase_summary_df, ga_vs_hc_phase_df, out_dir / "fig2_ga_vs_handcrafted_by_phase.png", dpi=dpi
    )
    generated["fig2_ga_vs_handcrafted_by_phase"] = p2.as_posix()

    depth_csv = base / "depth_budget_analysis.csv"
    if depth_csv.exists():
        p3 = plot_achievable_depth_10ms(pd.read_csv(depth_csv), out_dir / "fig3_achievable_depth_10ms.png", dpi=dpi)
        generated["fig3_achievable_depth_10ms"] = p3.as_posix()

    tourney_csv = base / "tournament_analysis.csv"
    if tourney_csv.exists():
        p4 = plot_tournament_results(pd.read_csv(tourney_csv), out_dir / "fig4_tournament_results_d4.png", dpi=dpi)
        generated["fig4_tournament_results_d4"] = p4.as_posix()

    conv_csv = base / "training_convergence_by_generation.csv"
    if conv_csv.exists():
        p5 = plot_ga_training_convergence(pd.read_csv(conv_csv), out_dir / "fig5_ga_training_convergence.png", dpi=dpi)
        generated["fig5_ga_training_convergence"] = p5.as_posix()

    manifest_path = out_dir / "plots_manifest.json"
    manifest_path.write_text(
        json.dumps({"analysis_dir": base.as_posix(), "dpi": dpi, "plots": generated}, indent=2) + "\n",
        encoding="utf-8",
    )
    return generated


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Stage 9 Turkish Matplotlib figures.")
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Tüm Aşama 9 Türkçe Matplotlib grafiklerini üretmek için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    generated = generate_all_plots(analysis_dir=args.analysis_dir, dpi=args.dpi)
    print(json.dumps(generated, indent=2))


if __name__ == "__main__":
    main()
