"""EvoSearch AI deneysel değerlendirmesi için istatistiksel analiz (Aşama 9, Adım 11).

Ham CSV/JSON çıktılarını yalnızca diskten okur (aramayı ASLA yeniden çalıştırmaz)
ve katmanlı eşleştirilmiş Bootstrap (konumlar) ile çift-açılış Bootstrap (turnuva)
yöntemleri kullanarak doğrulanmış özet tabloları, eşleştirilmiş karşılaştırmaları
ve tekrarlanabilir %95 güven aralıklarını (CI) hesaplar.

Temel metodolojik güvenceler:
- Ortalamalar, örneklem standart sapmaları (ddof=1) ve güven aralıkları
  hesaplanmadan ÖNCE zamanlama tekrarları (position, config) bazında medyanla
  indirgenir; tekrarlar ASLA bağımsız örneklem gibi ele alınmaz.
- Tüm GA vs temel yöntem karşılaştırmaları her derinlikte ayrı ayrı bire bir
  aynı eşleştirilmiş konumları kullanır ve sıfır paydaları açıkça tanımsız (NaN)
  olarak işler.
- Eksik ve başarısız denklik karşılaştırmaları ayrı ayrı sayılır ve raporlanır.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.experiments.positions import compute_file_sha256
from src.experiments.runner import ALGORITHMS, collect_environment_metadata

DEFAULT_BOOTSTRAP_SEED: Final[int] = 42026
DEFAULT_N_BOOTSTRAP: Final[int] = 5000
DEFAULT_ANALYSIS_OUTPUT_DIR: Final[Path] = Path("results") / "analysis"

PHASE_ORDER: Final[tuple[str, ...]] = ("early", "midgame", "late")
BASELINE_COMPARISON_ORDER: Final[tuple[str, ...]] = (
    "handcrafted",
    "center_first",
    "random_ordering",
    "alphabeta_default",
    "minimax",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _relative_or_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def safe_node_reduction_pct(ga_expanded_sum: float, ref_expanded_sum: float) -> tuple[float, str]:
    """Ref == 0 durumunda açık tanımsızlık kontrolüyle 100 * (1 - sum(GA) / sum(Ref)) değerini hesaplar."""
    if ref_expanded_sum == 0.0:
        return float("nan"), "undefined (ref_expanded_sum == 0)"
    return 100.0 * (1.0 - (ga_expanded_sum / ref_expanded_sum)), "defined"


def safe_speedup(ref_time_sum: float, ga_time_sum: float) -> tuple[float, str]:
    """sum(time_Ref) / sum(time_GA) hızlanma oranını hesaplar (<1 GA'nın daha yavaş olduğunu gösterir; GA == 0 ise açıkça tanımsız döner)."""
    if ga_time_sum == 0.0:
        return float("nan"), "undefined (ga_time_sum == 0)"
    return ref_time_sum / ga_time_sum, "defined"


def safe_value_agreement_pct(
    matches: int,
    expected_comparisons: int,
) -> tuple[float, str]:
    """Sıfır payda korumasıyla 100 * matches / expected_comparisons değerini hesaplar."""
    if expected_comparisons <= 0:
        return float("nan"), "undefined (expected_comparisons == 0)"
    return 100.0 * (matches / expected_comparisons), "defined"


def _sample_std(values: np.ndarray) -> float:
    if len(values) <= 1:
        return float("nan")
    return float(np.std(values, ddof=1))


def _bootstrap_ci_mean(
    values: np.ndarray,
    *,
    strata: np.ndarray | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Örneklem ortalaması için %95 yüzdelik dilim Bootstrap CI aralığını (isteğe bağlı katmanlı olarak) hesaplar."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(arr[0]), float(arr[0])

    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        boot_means = arr[idx].mean(axis=1)
    else:
        # Katman oranlarını korumak için her katmandan kendi boyutu kadar yerine koyarak örnekle
        strata_arr = np.asarray(strata)
        unique_strata = sorted(set(strata_arr.tolist()))
        parts = []
        for st in unique_strata:
            st_vals = arr[strata_arr == st]
            m = len(st_vals)
            if m == 0:
                continue
            idx = rng.integers(0, m, size=(n_bootstrap, m))
            parts.append(st_vals[idx])
        combined = np.concatenate(parts, axis=1)
        boot_means = combined.mean(axis=1)

    low, high = np.percentile(boot_means, [2.5, 97.5])
    return float(low), float(high)


def stratified_paired_bootstrap_metrics(
    ga_expanded: np.ndarray,
    ref_expanded: np.ndarray,
    ga_time_ms: np.ndarray,
    ref_time_ms: np.ndarray,
    phases: np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float]]:
    """Oyun fazı oranlarını koruyan katmanlı eşleştirilmiş Bootstrap %95 CI değerlerini hesaplar.

    Eşleştirilmiş ``(ga_i, ref_i)`` konumlarını her faz katmanı içinde yerine koyarak
    yeniden örnekler ve aşağıdaki metrikler için %95 yüzdelik dilim CI aralıklarını döner:
    - ``node_reduction_pct``
    - ``speedup``
    - ``mean_expanded_diff`` (``ref - ga``; pozitif = GA daha az düğüm genişletti)
    - ``mean_time_diff_ms`` (``ref - ga``; pozitif = GA daha hızlı)
    """
    n = len(ga_expanded)
    if not (len(ref_expanded) == len(ga_time_ms) == len(ref_time_ms) == len(phases) == n):
        raise ValueError("All paired bootstrap arrays must have identical length.")
    if n == 0:
        nan_pair = (float("nan"), float("nan"))
        return {
            "node_reduction_pct": nan_pair,
            "speedup": nan_pair,
            "mean_expanded_diff": nan_pair,
            "mean_time_diff_ms": nan_pair,
        }

    rng = np.random.default_rng(seed)
    phase_arr = np.asarray(phases)
    unique_phases = sorted(set(phase_arr.tolist()))

    ga_e_parts: list[np.ndarray] = []
    ref_e_parts: list[np.ndarray] = []
    ga_t_parts: list[np.ndarray] = []
    ref_t_parts: list[np.ndarray] = []

    # Aynı konum indekslerini (ga, ref) çifti olarak her faz katmanı içinde yeniden örnekle
    for ph in unique_phases:
        mask = phase_arr == ph
        ge_s = np.asarray(ga_expanded[mask], dtype=float)
        re_s = np.asarray(ref_expanded[mask], dtype=float)
        gt_s = np.asarray(ga_time_ms[mask], dtype=float)
        rt_s = np.asarray(ref_time_ms[mask], dtype=float)
        m = len(ge_s)
        if m == 0:
            continue
        idx = rng.integers(0, m, size=(n_bootstrap, m))
        ga_e_parts.append(ge_s[idx])
        ref_e_parts.append(re_s[idx])
        ga_t_parts.append(gt_s[idx])
        ref_t_parts.append(rt_s[idx])

    ge_mat = np.concatenate(ga_e_parts, axis=1)
    re_mat = np.concatenate(ref_e_parts, axis=1)
    gt_mat = np.concatenate(ga_t_parts, axis=1)
    rt_mat = np.concatenate(ref_t_parts, axis=1)

    ge_sum = ge_mat.sum(axis=1)
    re_sum = re_mat.sum(axis=1)
    gt_sum = gt_mat.sum(axis=1)
    rt_sum = rt_mat.sum(axis=1)

    # Sıfır payda oluşan örneklerde oranı NaN olarak işaretle; yüzdelik CI yalnızca geçerli örneklerden alınır
    with np.errstate(divide="ignore", invalid="ignore"):
        red_boot = np.where(re_sum > 0.0, 100.0 * (1.0 - (ge_sum / re_sum)), np.nan)
        spd_boot = np.where(gt_sum > 0.0, rt_sum / gt_sum, np.nan)

    diff_e_boot = (re_mat - ge_mat).mean(axis=1)
    diff_t_boot = (rt_mat - gt_mat).mean(axis=1)

    def _pct_ci(samples: np.ndarray) -> tuple[float, float]:
        valid = samples[~np.isnan(samples)]
        if len(valid) == 0:
            return float("nan"), float("nan")
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "node_reduction_pct": _pct_ci(red_boot),
        "speedup": _pct_ci(spd_boot),
        "mean_expanded_diff": _pct_ci(diff_e_boot),
        "mean_time_diff_ms": _pct_ci(diff_t_boot),
    }


def validate_and_collapse_fixed_depth_raw(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ham sabit derinlik metriklerini doğrular ve zamanlama tekrarlarını (config, position) bazında medyanla indirger.

    ``(per_seed_position_df, per_algo_position_df)`` ikilisini döner:
    - ``per_seed_position_df``: her ``(depth, algorithm, ordering_seed, training_seed, position_id)``
      için ``elapsed_ms`` değerini zamanlama tekrarlarının medyanıyla indirgeyen tek satır içerir.
    - ``per_algo_position_df``: her algoritmanın ``(depth, position_id)`` başına tam 1 eşleştirilmiş
      satıra sahip olması için ``random_ordering`` için ``ordering_seed`` üzerinden ortalama alır.
    """
    required_cols = {
        "run_id",
        "position_id",
        "phase",
        "algorithm",
        "depth",
        "ordering_seed",
        "training_seed",
        "repeat",
        "best_move",
        "best_score",
        "visited_nodes",
        "evaluated_nodes",
        "expanded_nodes",
        "cutoffs",
        "elapsed_ms",
    }
    missing = required_cols - set(raw_df.columns)
    if missing:
        raise ValueError(f"raw_runs.csv missing required columns: {sorted(missing)}")

    df = raw_df.copy()
    numeric_cols = ["depth", "repeat", "best_score", "visited_nodes", "evaluated_nodes", "expanded_nodes", "cutoffs", "elapsed_ms"]
    for col in numeric_cols:
        if df[col].isna().any():
            raise ValueError(f"Unexpected NaN in numeric column {col!r}.")

    if (df["elapsed_ms"] < 0).any():
        raise ValueError("Negative elapsed_ms detected; check timing units.")
    if not (df["expanded_nodes"] == df["visited_nodes"] - df["evaluated_nodes"]).all():
        raise ValueError("Invariant violated: expanded_nodes != visited_nodes - evaluated_nodes.")
    if (df["expanded_nodes"] < 0).any():
        raise ValueError("Negative expanded_nodes detected.")

    # Aynı (config, position) tekrarları arasında deterministik alanların değişmediğini doğrula
    group_cols = ["depth", "algorithm", "ordering_seed", "training_seed", "position_id", "phase"]
    det_check = df.groupby(group_cols, dropna=False)[
        ["best_score", "visited_nodes", "evaluated_nodes", "expanded_nodes", "cutoffs"]
    ].nunique()
    if (det_check > 1).any().any():
        raise ValueError("Non-deterministic variation detected across timing repeats.")

    per_seed_pos = (
        df.groupby(group_cols, dropna=False)
        .agg(
            repeats_count=("repeat", "count"),
            best_score=("best_score", "first"),
            visited_nodes=("visited_nodes", "first"),
            evaluated_nodes=("evaluated_nodes", "first"),
            expanded_nodes=("expanded_nodes", "first"),
            cutoffs=("cutoffs", "first"),
            elapsed_ms=("elapsed_ms", "median"),
        )
        .reset_index()
    )

    # random_ordering tohumlarını konum bazında ortalayarak her algoritma için tek eşleştirilmiş satır oluştur
    per_algo_pos = (
        per_seed_pos.groupby(["depth", "algorithm", "position_id", "phase"], dropna=False)
        .agg(
            seeds_aggregated=("elapsed_ms", "count"),
            visited_nodes=("visited_nodes", "mean"),
            evaluated_nodes=("evaluated_nodes", "mean"),
            expanded_nodes=("expanded_nodes", "mean"),
            cutoffs=("cutoffs", "mean"),
            elapsed_ms=("elapsed_ms", "mean"),
        )
        .reset_index()
    )

    # Her derinlikte tüm algoritmaların aynı konum kümesine eksiksiz sahip olduğunu doğrula
    for depth_val, dsub in per_algo_pos.groupby("depth"):
        pos_sets = {
            algo: set(asub["position_id"].tolist())
            for algo, asub in dsub.groupby("algorithm")
        }
        all_pos = set().union(*pos_sets.values())
        for algo, pset in pos_sets.items():
            if pset != all_pos:
                missing_pids = sorted(all_pos - pset)
                raise ValueError(
                    f"Incomplete position pairing at depth={depth_val} for algorithm={algo!r}: "
                    f"missing {len(missing_pids)} position(s) (first: {missing_pids[:3]})."
                )

    return per_seed_pos, per_algo_pos


def summarize_fixed_depth_tables(
    per_algo_pos: pd.DataFrame,
    overhead_df: pd.DataFrame | None = None,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(depth, algorithm) ve (depth, phase, algorithm) kırılımında %95 CI içeren özet tablolar oluşturur."""
    ov_map: dict[tuple[int, str], float] = {}
    if overhead_df is not None and not overhead_df.empty:
        ov_agg = overhead_df.groupby(["depth", "algorithm"])["median_ordering_ms_per_pos"].mean()
        for (d, a), val in ov_agg.items():
            ov_map[(int(d), str(a))] = float(val)

    overall_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []

    algo_rank = {a: i for i, a in enumerate(ALGORITHMS)}

    for depth_val in sorted(per_algo_pos["depth"].unique()):
        dsub = per_algo_pos[per_algo_pos["depth"] == depth_val]
        algos_present = sorted(dsub["algorithm"].unique(), key=lambda a: algo_rank.get(a, 999))

        for algo_idx, algo in enumerate(algos_present):
            asub = dsub[dsub["algorithm"] == algo].sort_values("position_id")
            n = len(asub)
            exp_vals = asub["expanded_nodes"].to_numpy(dtype=float)
            vis_vals = asub["visited_nodes"].to_numpy(dtype=float)
            ev_vals = asub["evaluated_nodes"].to_numpy(dtype=float)
            cut_vals = asub["cutoffs"].to_numpy(dtype=float)
            ms_vals = asub["elapsed_ms"].to_numpy(dtype=float)
            phases_arr = asub["phase"].to_numpy()

            # Tekrarlanabilirlik için her (derinlik, algoritma) çiftine deterministik Bootstrap tohumu türet
            exp_lo, exp_hi = _bootstrap_ci_mean(
                exp_vals, strata=phases_arr, n_bootstrap=n_bootstrap, seed=bootstrap_seed + int(depth_val) * 100 + algo_idx
            )
            ms_lo, ms_hi = _bootstrap_ci_mean(
                ms_vals, strata=phases_arr, n_bootstrap=n_bootstrap, seed=bootstrap_seed + int(depth_val) * 100 + algo_idx + 50
            )

            ov_ms = ov_map.get((int(depth_val), str(algo)), float("nan"))
            mean_ms = float(ms_vals.mean())
            ov_pct = (ov_ms / mean_ms * 100.0) if (not math.isnan(ov_ms) and mean_ms > 0.0) else float("nan")

            overall_rows.append(
                {
                    "depth": int(depth_val),
                    "algorithm": algo,
                    "n_positions": n,
                    "expanded_mean": round(float(exp_vals.mean()), 4),
                    "expanded_std": round(_sample_std(exp_vals), 4),
                    "expanded_ci95_low": round(exp_lo, 4),
                    "expanded_ci95_high": round(exp_hi, 4),
                    "visited_mean": round(float(vis_vals.mean()), 4),
                    "visited_std": round(_sample_std(vis_vals), 4),
                    "evaluated_mean": round(float(ev_vals.mean()), 4),
                    "evaluated_std": round(_sample_std(ev_vals), 4),
                    "cutoffs_mean": round(float(cut_vals.mean()), 4),
                    "cutoffs_std": round(_sample_std(cut_vals), 4),
                    "elapsed_ms_mean": round(mean_ms, 4),
                    "elapsed_ms_std": round(_sample_std(ms_vals), 4),
                    "elapsed_ms_median": round(float(np.median(ms_vals)), 4),
                    "elapsed_ms_ci95_low": round(ms_lo, 4),
                    "elapsed_ms_ci95_high": round(ms_hi, 4),
                    "ordering_overhead_est_ms": round(ov_ms, 4) if not math.isnan(ov_ms) else float("nan"),
                    "ordering_overhead_est_pct": round(ov_pct, 2) if not math.isnan(ov_pct) else float("nan"),
                }
            )

            for ph_idx, ph in enumerate(PHASE_ORDER):
                psub = asub[asub["phase"] == ph]
                if psub.empty:
                    continue
                p_exp = psub["expanded_nodes"].to_numpy(dtype=float)
                p_ms = psub["elapsed_ms"].to_numpy(dtype=float)
                p_exp_lo, p_exp_hi = _bootstrap_ci_mean(
                    p_exp,
                    strata=None,
                    n_bootstrap=n_bootstrap,
                    seed=bootstrap_seed + int(depth_val) * 1000 + algo_idx * 10 + ph_idx,
                )
                p_ms_lo, p_ms_hi = _bootstrap_ci_mean(
                    p_ms,
                    strata=None,
                    n_bootstrap=n_bootstrap,
                    seed=bootstrap_seed + int(depth_val) * 1000 + algo_idx * 10 + ph_idx + 5,
                )
                phase_rows.append(
                    {
                        "depth": int(depth_val),
                        "phase": ph,
                        "algorithm": algo,
                        "n_positions": len(psub),
                        "expanded_mean": round(float(p_exp.mean()), 4),
                        "expanded_std": round(_sample_std(p_exp), 4),
                        "expanded_ci95_low": round(p_exp_lo, 4),
                        "expanded_ci95_high": round(p_exp_hi, 4),
                        "visited_mean": round(float(psub["visited_nodes"].mean()), 4),
                        "evaluated_mean": round(float(psub["evaluated_nodes"].mean()), 4),
                        "cutoffs_mean": round(float(psub["cutoffs"].mean()), 4),
                        "elapsed_ms_mean": round(float(p_ms.mean()), 4),
                        "elapsed_ms_std": round(_sample_std(p_ms), 4),
                        "elapsed_ms_ci95_low": round(p_ms_lo, 4),
                        "elapsed_ms_ci95_high": round(p_ms_hi, 4),
                    }
                )

    return pd.DataFrame(overall_rows), pd.DataFrame(phase_rows)


def compute_ga_paired_comparisons(
    per_algo_pos: pd.DataFrame,
    *,
    ga_algorithm: str = "ga_frozen",
    baselines: Sequence[str] = BASELINE_COMPARISON_ORDER,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eşleştirilmiş GA vs temel yöntem karşılaştırmalarını hesaplar (derinlik bazında genel + faz bazında GA vs handcrafted)."""
    overall_rows: list[dict[str, Any]] = []
    hc_phase_rows: list[dict[str, Any]] = []

    for depth_val in sorted(per_algo_pos["depth"].unique()):
        dsub = per_algo_pos[per_algo_pos["depth"] == depth_val]
        ga_sub = dsub[dsub["algorithm"] == ga_algorithm].set_index("position_id")

        for b_idx, base_algo in enumerate(baselines):
            ref_sub = dsub[dsub["algorithm"] == base_algo].set_index("position_id")
            if ref_sub.empty:
                continue

            common_ids = sorted(set(ga_sub.index) & set(ref_sub.index))
            if len(common_ids) != len(ga_sub) or len(common_ids) != len(ref_sub):
                raise ValueError(
                    f"Mismatched positions at depth={depth_val} between {ga_algorithm} and {base_algo}."
                )

            # Aynı ortak konum sırasına hizalayarak bire bir eşleştirilmiş karşılaştırma yap
            ga_aligned = ga_sub.loc[common_ids]
            ref_aligned = ref_sub.loc[common_ids]

            ga_e = ga_aligned["expanded_nodes"].to_numpy(dtype=float)
            ref_e = ref_aligned["expanded_nodes"].to_numpy(dtype=float)
            ga_t = ga_aligned["elapsed_ms"].to_numpy(dtype=float)
            ref_t = ref_aligned["elapsed_ms"].to_numpy(dtype=float)
            phases = ga_aligned["phase"].to_numpy()

            red_pct, red_status = safe_node_reduction_pct(float(ga_e.sum()), float(ref_e.sum()))
            spd, spd_status = safe_speedup(float(ref_t.sum()), float(ga_t.sum()))

            improved = int(np.sum(ga_e < ref_e))
            tied = int(np.sum(ga_e == ref_e))
            regressed = int(np.sum(ga_e > ref_e))

            cis = stratified_paired_bootstrap_metrics(
                ga_e,
                ref_e,
                ga_t,
                ref_t,
                phases,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed + int(depth_val) * 500 + b_idx * 17,
            )

            overall_rows.append(
                {
                    "depth": int(depth_val),
                    "candidate": ga_algorithm,
                    "baseline": base_algo,
                    "n_paired_positions": len(common_ids),
                    "ga_expanded_sum": round(float(ga_e.sum()), 4),
                    "ref_expanded_sum": round(float(ref_e.sum()), 4),
                    "node_reduction_pct": round(red_pct, 4) if not math.isnan(red_pct) else float("nan"),
                    "node_reduction_ci95_low": round(cis["node_reduction_pct"][0], 4),
                    "node_reduction_ci95_high": round(cis["node_reduction_pct"][1], 4),
                    "node_reduction_status": red_status,
                    "ga_time_sum_ms": round(float(ga_t.sum()), 4),
                    "ref_time_sum_ms": round(float(ref_t.sum()), 4),
                    "speedup": round(spd, 4) if not math.isnan(spd) else float("nan"),
                    "speedup_ci95_low": round(cis["speedup"][0], 4),
                    "speedup_ci95_high": round(cis["speedup"][1], 4),
                    "speedup_status": spd_status,
                    "mean_expanded_diff_ref_minus_ga": round(float((ref_e - ga_e).mean()), 4),
                    "mean_expanded_diff_ci95_low": round(cis["mean_expanded_diff"][0], 4),
                    "mean_expanded_diff_ci95_high": round(cis["mean_expanded_diff"][1], 4),
                    "improved_positions": improved,
                    "tied_positions": tied,
                    "regressed_positions": regressed,
                }
            )

            if base_algo == "handcrafted":
                for ph_idx, ph in enumerate(PHASE_ORDER):
                    mask = phases == ph
                    if not np.any(mask):
                        continue
                    ge_p = ga_e[mask]
                    re_p = ref_e[mask]
                    gt_p = ga_t[mask]
                    rt_p = ref_t[mask]
                    ph_p = phases[mask]

                    p_red, p_red_status = safe_node_reduction_pct(float(ge_p.sum()), float(re_p.sum()))
                    p_spd, p_spd_status = safe_speedup(float(rt_p.sum()), float(gt_p.sum()))
                    p_cis = stratified_paired_bootstrap_metrics(
                        ge_p,
                        re_p,
                        gt_p,
                        rt_p,
                        ph_p,
                        n_bootstrap=n_bootstrap,
                        seed=bootstrap_seed + int(depth_val) * 700 + ph_idx * 23,
                    )
                    hc_phase_rows.append(
                        {
                            "depth": int(depth_val),
                            "phase": ph,
                            "n_paired_positions": int(mask.sum()),
                            "ga_expanded_mean": round(float(ge_p.mean()), 4),
                            "handcrafted_expanded_mean": round(float(re_p.mean()), 4),
                            "node_reduction_pct": round(p_red, 4) if not math.isnan(p_red) else float("nan"),
                            "node_reduction_ci95_low": round(p_cis["node_reduction_pct"][0], 4),
                            "node_reduction_ci95_high": round(p_cis["node_reduction_pct"][1], 4),
                            "node_reduction_status": p_red_status,
                            "ga_time_mean_ms": round(float(gt_p.mean()), 4),
                            "handcrafted_time_mean_ms": round(float(rt_p.mean()), 4),
                            "speedup": round(p_spd, 4) if not math.isnan(p_spd) else float("nan"),
                            "speedup_ci95_low": round(p_cis["speedup"][0], 4),
                            "speedup_ci95_high": round(p_cis["speedup"][1], 4),
                            "speedup_status": p_spd_status,
                            "improved_positions": int(np.sum(ge_p < re_p)),
                            "tied_positions": int(np.sum(ge_p == re_p)),
                            "regressed_positions": int(np.sum(ge_p > re_p)),
                        }
                    )

    return pd.DataFrame(overall_rows), pd.DataFrame(hc_phase_rows)


def audit_correctness_table(
    corr_df: pd.DataFrame,
    *,
    expected_per_depth_algo: dict[tuple[int, str], int] | None = None,
) -> pd.DataFrame:
    """Eksik ve başarısız karşılaştırmaları ayrı raporlayarak değer uyumu (%) ve hamle uyumu (%) özetini çıkarır."""
    rows: list[dict[str, Any]] = []
    for (depth_val, algo), grp in corr_df.groupby(["depth", "algorithm"]):
        actual_rows = len(grp)
        expected = (
            expected_per_depth_algo[(int(depth_val), str(algo))]
            if expected_per_depth_algo is not None and (int(depth_val), str(algo)) in expected_per_depth_algo
            else actual_rows
        )
        missing_cnt = max(0, expected - actual_rows)
        score_matches = int(grp["score_matches_minimax"].astype(bool).sum())
        score_failed = actual_rows - score_matches
        move_matches = int(grp["move_matches_minimax"].astype(bool).sum())
        move_optimal = int((grp["move_is_legal"].astype(bool) & grp["move_is_optimal"].astype(bool)).sum())
        move_failed = actual_rows - move_optimal

        val_agr_pct, val_status = safe_value_agreement_pct(score_matches, expected)
        move_agr_pct, _ = safe_value_agreement_pct(move_matches, expected)
        move_opt_pct, _ = safe_value_agreement_pct(move_optimal, expected)

        rows.append(
            {
                "depth": int(depth_val),
                "algorithm": str(algo),
                "expected_comparisons": expected,
                "observed_comparisons": actual_rows,
                "missing_comparisons": missing_cnt,
                "score_matches": score_matches,
                "score_failed": score_failed,
                "value_agreement_pct": round(val_agr_pct, 4) if not math.isnan(val_agr_pct) else float("nan"),
                "value_agreement_status": val_status,
                "move_optimal_count": move_optimal,
                "move_optimal_failed": move_failed,
                "move_optimal_pct": round(move_opt_pct, 4) if not math.isnan(move_opt_pct) else float("nan"),
                "exact_move_agreement_count": move_matches,
                "exact_move_agreement_pct": round(move_agr_pct, 4) if not math.isnan(move_agr_pct) else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["depth", "algorithm"]).reset_index(drop=True)


def analyze_depth_budget_raw(
    depth_df: pd.DataFrame,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Kümülatif 10 ms ulaşılabilir derinlik ham CSV verisini tekrar medyanı indirgemesi ve %95 CI ile analiz eder."""
    # Önce (config, position) tekrarlarını medyanla indirge, ardından rastgele sıralama tohumlarını ortala
    per_seed_pos = (
        depth_df.groupby(
            ["algorithm", "ordering_seed", "training_seed", "position_id", "phase"], dropna=False
        )
        .agg(
            achieved_depth=("achieved_depth", "median"),
            total_cumulative_ms=("total_cumulative_ms", "median"),
            overshoot_ms=("overshoot_ms", "median"),
        )
        .reset_index()
    )
    per_algo_pos = (
        per_seed_pos.groupby(["algorithm", "position_id", "phase"], dropna=False)
        .agg(
            achieved_depth=("achieved_depth", "mean"),
            total_cumulative_ms=("total_cumulative_ms", "mean"),
            overshoot_ms=("overshoot_ms", "mean"),
            reached_d3=("achieved_depth", lambda s: float((s >= 3).mean())),
            reached_d4=("achieved_depth", lambda s: float((s >= 4).mean())),
        )
        .reset_index()
    )

    algo_rank = {a: i for i, a in enumerate(ALGORITHMS)}
    rows: list[dict[str, Any]] = []
    for idx, algo in enumerate(sorted(per_algo_pos["algorithm"].unique(), key=lambda a: algo_rank.get(a, 999))):
        asub = per_algo_pos[per_algo_pos["algorithm"] == algo].sort_values("position_id")
        depths = asub["achieved_depth"].to_numpy(dtype=float)
        phases = asub["phase"].to_numpy()
        d_lo, d_hi = _bootstrap_ci_mean(
            depths, strata=phases, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 3000 + idx
        )
        rows.append(
            {
                "algorithm": algo,
                "n_positions": len(asub),
                "achieved_depth_mean": round(float(depths.mean()), 4),
                "achieved_depth_std": round(_sample_std(depths), 4),
                "achieved_depth_median": round(float(np.median(depths)), 2),
                "achieved_depth_ci95_low": round(d_lo, 4),
                "achieved_depth_ci95_high": round(d_hi, 4),
                "pct_reaching_d3_plus": round(float(asub["reached_d3"].mean()) * 100.0, 2),
                "pct_reaching_d4_plus": round(float(asub["reached_d4"].mean()) * 100.0, 2),
                "mean_cumulative_ms": round(float(asub["total_cumulative_ms"].mean()), 4),
                "mean_overshoot_ms": round(float(asub["overshoot_ms"].mean()), 4),
                "max_overshoot_ms": round(float(asub["overshoot_ms"].max()), 4),
            }
        )
    return pd.DataFrame(rows)


def analyze_tournament_paired_bootstrap(
    games_df: pd.DataFrame,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Turnuva maçlarını çift-açılış Bootstrap %95 CI ile analiz eder (P1+P2 çiftlerini birlikte yeniden örnekler)."""
    opp_rank = {o: i for i, o in enumerate(BASELINE_COMPARISON_ORDER)}
    rows: list[dict[str, Any]] = []

    for opp_idx, opp in enumerate(sorted(games_df["opponent"].unique(), key=lambda o: opp_rank.get(o, 999))):
        osub = games_df[games_df["opponent"] == opp]
        n_games = len(osub)
        wins = int((osub["ga_outcome"] == "win").sum())
        draws = int((osub["ga_outcome"] == "draw").sum())
        losses = int((osub["ga_outcome"] == "loss").sum())

        # Her opening_id için rol değişimli 2 maçı tek bir küme olarak eşleştir
        paired = (
            osub.groupby("opening_id")
            .agg(
                games_in_pair=("ga_points", "count"),
                pair_score_rate=("ga_points", "mean"),
                pair_win_rate=("ga_outcome", lambda s: float((s == "win").mean())),
            )
            .reset_index()
            .sort_values("opening_id")
        )
        if not (paired["games_in_pair"] == 2).all():
            raise ValueError(f"Incomplete swapped-role opening pair detected for opponent={opp!r}.")

        n_openings = len(paired)
        pair_scores = paired["pair_score_rate"].to_numpy(dtype=float)
        pair_wins = paired["pair_win_rate"].to_numpy(dtype=float)

        sr_lo, sr_hi = _bootstrap_ci_mean(
            pair_scores, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 4000 + opp_idx * 11
        )
        wr_lo, wr_hi = _bootstrap_ci_mean(
            pair_wins, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 4000 + opp_idx * 11 + 5
        )

        win_rate = wins / n_games if n_games > 0 else float("nan")
        score_rate = (wins + 0.5 * draws) / n_games if n_games > 0 else float("nan")

        rows.append(
            {
                "opponent": opp,
                "depth": int(osub["depth"].iloc[0]),
                "n_games": n_games,
                "n_opening_pairs": n_openings,
                "ga_wins": wins,
                "draws": draws,
                "ga_losses": losses,
                "win_rate_pct": round(win_rate * 100.0, 2),
                "win_rate_ci95_low_pct": round(wr_lo * 100.0, 2),
                "win_rate_ci95_high_pct": round(wr_hi * 100.0, 2),
                "score_rate_pct": round(score_rate * 100.0, 2),
                "score_rate_std_across_pairs_pct": round(_sample_std(pair_scores) * 100.0, 2),
                "score_rate_ci95_low_pct": round(sr_lo * 100.0, 2),
                "score_rate_ci95_high_pct": round(sr_hi * 100.0, 2),
                "ga_mean_expanded_per_move": round(
                    float(osub["ga_total_expanded"].sum() / osub["ga_moves"].sum()), 4
                ),
                "opp_mean_expanded_per_move": round(
                    float(osub["opponent_total_expanded"].sum() / osub["opponent_moves"].sum()), 4
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze_multiseed_ga_on_test_set(
    multiseed_raw_df: pd.DataFrame,
    handcrafted_per_algo_pos: pd.DataFrame,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sabit ayrılmış test kümesinde çoklu tohumlu GA değerlendirmesini training_seed bazında özetler."""
    per_seed_pos, _ = validate_and_collapse_fixed_depth_raw(multiseed_raw_df)
    hc_only = handcrafted_per_algo_pos[handcrafted_per_algo_pos["algorithm"] == "handcrafted"]

    by_seed_rows: list[dict[str, Any]] = []
    for depth_val in sorted(per_seed_pos["depth"].unique()):
        dsub = per_seed_pos[per_seed_pos["depth"] == depth_val]
        hc_d = hc_only[hc_only["depth"] == depth_val].set_index("position_id")
        hc_exp_sum = float(hc_d["expanded_nodes"].sum())
        hc_time_sum = float(hc_d["elapsed_ms"].sum())

        for t_seed, ssub in dsub.groupby("training_seed"):
            ssub_i = ssub.set_index("position_id").loc[hc_d.index]
            ga_e = ssub_i["expanded_nodes"].to_numpy(dtype=float)
            ga_t = ssub_i["elapsed_ms"].to_numpy(dtype=float)
            hc_e = hc_d["expanded_nodes"].to_numpy(dtype=float)

            red_pct, _ = safe_node_reduction_pct(float(ga_e.sum()), hc_exp_sum)
            spd, _ = safe_speedup(hc_time_sum, float(ga_t.sum()))
            by_seed_rows.append(
                {
                    "depth": int(depth_val),
                    "training_seed": int(t_seed),
                    "n_positions": len(ssub_i),
                    "expanded_mean": round(float(ga_e.mean()), 4),
                    "visited_mean": round(float(ssub_i["visited_nodes"].mean()), 4),
                    "elapsed_ms_mean": round(float(ga_t.mean()), 4),
                    "node_reduction_vs_handcrafted_pct": round(red_pct, 4),
                    "speedup_vs_handcrafted": round(spd, 4),
                    "improved_vs_handcrafted": int(np.sum(ga_e < hc_e)),
                    "tied_vs_handcrafted": int(np.sum(ga_e == hc_e)),
                    "regressed_vs_handcrafted": int(np.sum(ga_e > hc_e)),
                    "beats_handcrafted_overall": bool(float(ga_e.sum()) < hc_exp_sum),
                }
            )

    by_seed_df = pd.DataFrame(by_seed_rows).sort_values(["depth", "training_seed"]).reset_index(drop=True)

    # Her derinlikte eğitim tohumları genelinde ortalama, standart sapma ve %95 CI özetlerini hesapla
    summary_rows: list[dict[str, Any]] = []
    for d_idx, depth_val in enumerate(sorted(by_seed_df["depth"].unique())):
        dsub = by_seed_df[by_seed_df["depth"] == depth_val]
        exp_arr = dsub["expanded_mean"].to_numpy(dtype=float)
        red_arr = dsub["node_reduction_vs_handcrafted_pct"].to_numpy(dtype=float)
        ms_arr = dsub["elapsed_ms_mean"].to_numpy(dtype=float)

        exp_lo, exp_hi = _bootstrap_ci_mean(
            exp_arr, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 5000 + d_idx * 10
        )
        red_lo, red_hi = _bootstrap_ci_mean(
            red_arr, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 5000 + d_idx * 10 + 3
        )
        ms_lo, ms_hi = _bootstrap_ci_mean(
            ms_arr, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 5000 + d_idx * 10 + 6
        )

        summary_rows.append(
            {
                "depth": int(depth_val),
                "n_training_seeds": len(dsub),
                "expanded_mean_across_seeds": round(float(exp_arr.mean()), 4),
                "expanded_std_across_seeds": round(_sample_std(exp_arr), 4),
                "expanded_ci95_low": round(exp_lo, 4),
                "expanded_ci95_high": round(exp_hi, 4),
                "node_reduction_vs_handcrafted_mean_pct": round(float(red_arr.mean()), 4),
                "node_reduction_vs_handcrafted_std_pct": round(_sample_std(red_arr), 4),
                "node_reduction_ci95_low_pct": round(red_lo, 4),
                "node_reduction_ci95_high_pct": round(red_hi, 4),
                "seeds_beating_handcrafted": int(dsub["beats_handcrafted_overall"].sum()),
                "elapsed_ms_mean_across_seeds": round(float(ms_arr.mean()), 4),
                "elapsed_ms_std_across_seeds": round(_sample_std(ms_arr), 4),
                "elapsed_ms_ci95_low": round(ms_lo, 4),
                "elapsed_ms_ci95_high": round(ms_hi, 4),
            }
        )
    return by_seed_df, pd.DataFrame(summary_rows)


def analyze_training_convergence(
    gen_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tohumlar genelinde gerçek nesil bazlı GA yakınsamasını ve çevrimdışı eğitim maliyetini özetler."""
    gen_rows: list[dict[str, Any]] = []
    for gen_val, gsub in gen_df.groupby("generation"):
        bf = gsub["best_fitness"].to_numpy(dtype=float)
        mf = gsub["mean_fitness"].to_numpy(dtype=float)
        bf_lo, bf_hi = _bootstrap_ci_mean(
            bf, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 6000 + int(gen_val)
        )
        mf_lo, mf_hi = _bootstrap_ci_mean(
            mf, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 6500 + int(gen_val)
        )
        gen_rows.append(
            {
                "generation": int(gen_val),
                "n_seeds": len(gsub),
                "best_fitness_mean": round(float(bf.mean()), 4),
                "best_fitness_std": round(_sample_std(bf), 4),
                "best_fitness_ci95_low": round(bf_lo, 4),
                "best_fitness_ci95_high": round(bf_hi, 4),
                "mean_fitness_mean": round(float(mf.mean()), 4),
                "mean_fitness_std": round(_sample_std(mf), 4),
                "mean_fitness_ci95_low": round(mf_lo, 4),
                "mean_fitness_ci95_high": round(mf_hi, 4),
            }
        )

    times = seed_df["elapsed_time_sec"].to_numpy(dtype=float)
    val_red = seed_df["val_reduction_percent"].to_numpy(dtype=float)
    t_lo, t_hi = _bootstrap_ci_mean(times, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 7000)
    v_lo, v_hi = _bootstrap_ci_mean(val_red, strata=None, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 7001)

    train_summary = {
        "n_training_seeds": int(len(seed_df)),
        "time_per_seed_sec_mean": round(float(times.mean()), 4),
        "time_per_seed_sec_std": round(_sample_std(times), 4),
        "time_per_seed_sec_median": round(float(np.median(times)), 4),
        "time_per_seed_sec_ci95": [round(t_lo, 4), round(t_hi, 4)],
        "total_10seed_training_sec": round(float(times.sum()), 4),
        "val_reduction_pct_mean": round(float(val_red.mean()), 4),
        "val_reduction_pct_std": round(_sample_std(val_red), 4),
        "val_reduction_pct_ci95": [round(v_lo, 4), round(v_hi, 4)],
        "seeds_improving_on_val": int(seed_df["improved_over_default"].astype(bool).sum()),
        "seed_101_exact_frozen_match": bool(
            seed_df.loc[seed_df["training_seed"] == 101, "exact_match_frozen_d2_seed101"].iloc[0]
        )
        if (seed_df["training_seed"] == 101).any()
        else None,
    }
    return pd.DataFrame(gen_rows).sort_values("generation").reset_index(drop=True), train_summary


def run_full_analysis(
    *,
    fixed_depth_dir: str | Path,
    output_dir: str | Path = DEFAULT_ANALYSIS_OUTPUT_DIR,
    analysis_id: str | None = None,
    multiseed_eval_dir: str | Path | None = None,
    training_dir: str | Path | None = None,
    depth_budget_dir: str | Path | None = None,
    tournament_dir: str | Path | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    cli_command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Tüm Aşama 9 ham CSV çıktıları üzerinde eksiksiz çevrimdışı istatistiksel analizi çalıştırır."""
    repo_root = _default_repo_root()
    fd_dir = Path(fixed_depth_dir)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_id = analysis_id.strip() if analysis_id is not None and analysis_id.strip() else f"analysis_{stamp}"
    out_dir = Path(output_dir) / resolved_id
    if out_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing analysis directory: {out_dir}. Choose a new --analysis-id."
        )
    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Birincil sabit derinlik ham verisi
    raw_path = fd_dir / "raw_runs.csv"
    corr_path = fd_dir / "correctness_checks.csv"
    ov_path = fd_dir / "ordering_overhead_estimate.csv"
    raw_df = pd.read_csv(raw_path)
    corr_df = pd.read_csv(corr_path)
    ov_df = pd.read_csv(ov_path) if ov_path.exists() else None

    per_seed_pos, per_algo_pos = validate_and_collapse_fixed_depth_raw(raw_df)
    summary_overall_df, summary_phase_df = summarize_fixed_depth_tables(
        per_algo_pos, ov_df, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
    )
    paired_comp_df, hc_phase_df = compute_ga_paired_comparisons(
        per_algo_pos, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
    )

    # İndirgenmiş per_seed_pos tablosundan (depth, algorithm) başına beklenen karşılaştırma sayıları
    expected_map = {
        (int(d), str(a)): int(cnt)
        for (d, a), cnt in per_seed_pos.groupby(["depth", "algorithm"]).size().items()
    }
    corr_audit_df = audit_correctness_table(corr_df, expected_per_depth_algo=expected_map)

    saved_files: dict[str, str] = {}

    def _save_csv(df: pd.DataFrame, filename: str) -> None:
        p = out_dir / filename
        df.to_csv(p, index=False)
        saved_files[filename] = _relative_or_posix(p, repo_root)

    _save_csv(summary_overall_df, "summary_by_algorithm_depth.csv")
    _save_csv(summary_phase_df, "summary_by_algorithm_depth_phase.csv")
    _save_csv(paired_comp_df, "ga_paired_comparisons_by_depth.csv")
    _save_csv(hc_phase_df, "ga_vs_handcrafted_by_phase.csv")
    _save_csv(corr_audit_df, "correctness_audit_summary.csv")

    input_fingerprints: dict[str, str] = {
        _relative_or_posix(raw_path, repo_root): compute_file_sha256(raw_path),
        _relative_or_posix(corr_path, repo_root): compute_file_sha256(corr_path),
    }
    if ov_path.exists():
        input_fingerprints[_relative_or_posix(ov_path, repo_root)] = compute_file_sha256(ov_path)

    report: dict[str, Any] = {
        "analysis_id": resolved_id,
        "status": "COMPLETED",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(cli_command) if cli_command is not None else list(sys.argv),
        "environment": collect_environment_metadata(repo_root),
        "statistical_settings": {
            "bootstrap_seed": bootstrap_seed,
            "n_bootstrap": n_bootstrap,
            "ci_level": 0.95,
            "std_ddof": 1,
            "repeat_aggregation": "median per (position, config) before cross-position statistics",
            "position_bootstrap": "stratified paired resampling preserving early/midgame/late proportions",
            "tournament_bootstrap": "clustered paired resampling keeping both swapped-role games per opening together",
        },
        "input_file_sha256": input_fingerprints,
        "fixed_depth_overall": summary_overall_df.to_dict(orient="records"),
        "ga_paired_comparisons": paired_comp_df.to_dict(orient="records"),
        "ga_vs_handcrafted_by_phase": hc_phase_df.to_dict(orient="records"),
        "correctness_audit": corr_audit_df.to_dict(orient="records"),
    }

    # 2. İsteğe bağlı ulaşılabilir derinlik analizi
    if depth_budget_dir is not None:
        db_raw_path = Path(depth_budget_dir) / "achievable_depth_raw.csv"
        db_df = pd.read_csv(db_raw_path)
        db_analysis_df = analyze_depth_budget_raw(
            db_df, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
        )
        _save_csv(db_analysis_df, "depth_budget_analysis.csv")
        input_fingerprints[_relative_or_posix(db_raw_path, repo_root)] = compute_file_sha256(db_raw_path)
        report["depth_budget_analysis"] = db_analysis_df.to_dict(orient="records")

    # 3. İsteğe bağlı turnuva analizi
    if tournament_dir is not None:
        t_raw_path = Path(tournament_dir) / "tournament_games.csv"
        t_df = pd.read_csv(t_raw_path)
        t_analysis_df = analyze_tournament_paired_bootstrap(
            t_df, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
        )
        _save_csv(t_analysis_df, "tournament_analysis.csv")
        input_fingerprints[_relative_or_posix(t_raw_path, repo_root)] = compute_file_sha256(t_raw_path)
        report["tournament_analysis"] = t_analysis_df.to_dict(orient="records")

    # 4. İsteğe bağlı test kümesi çoklu tohumlu GA değerlendirmesi
    if multiseed_eval_dir is not None:
        ms_raw_path = Path(multiseed_eval_dir) / "raw_runs.csv"
        ms_df = pd.read_csv(ms_raw_path)
        ms_by_seed_df, ms_summary_df = analyze_multiseed_ga_on_test_set(
            ms_df, per_algo_pos, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
        )
        _save_csv(ms_by_seed_df, "multiseed_ga_by_seed.csv")
        _save_csv(ms_summary_df, "multiseed_ga_summary.csv")
        input_fingerprints[_relative_or_posix(ms_raw_path, repo_root)] = compute_file_sha256(ms_raw_path)
        report["multiseed_ga_summary"] = ms_summary_df.to_dict(orient="records")

    # 5. İsteğe bağlı eğitim yakınsaması analizi
    if training_dir is not None:
        tr_dir = Path(training_dir)
        gen_path = tr_dir / "generation_history.csv"
        seed_path = tr_dir / "seed_summaries.csv"
        gen_df = pd.read_csv(gen_path)
        seed_df = pd.read_csv(seed_path)
        conv_df, train_summary = analyze_training_convergence(
            gen_df, seed_df, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
        )
        _save_csv(conv_df, "training_convergence_by_generation.csv")
        input_fingerprints[_relative_or_posix(gen_path, repo_root)] = compute_file_sha256(gen_path)
        input_fingerprints[_relative_or_posix(seed_path, repo_root)] = compute_file_sha256(seed_path)
        report["training_summary"] = train_summary

    report["output_files"] = saved_files
    report_path = out_dir / "analysis_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run offline statistical analysis on Stage 9 raw experiment CSVs."
    )
    parser.add_argument(
        "--fixed-depth-dir",
        type=Path,
        default=Path("results") / "runs" / "full_fixed_depth_v1",
    )
    parser.add_argument(
        "--multiseed-eval-dir",
        type=Path,
        default=Path("results") / "runs" / "multiseed_ga_eval_v1",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=Path("results") / "training" / "ga_d2_10seeds_v1",
    )
    parser.add_argument(
        "--depth-budget-dir",
        type=Path,
        default=Path("results") / "runs" / "depth_budget_10ms_v1",
    )
    parser.add_argument(
        "--tournament-dir",
        type=Path,
        default=Path("results") / "runs" / "tournament_d4_400games_v1",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ANALYSIS_OUTPUT_DIR)
    parser.add_argument("--analysis-id", type=str, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Aşama 9 ham CSV dosyalarının çevrimdışı istatistiksel analizi için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    cli_cmd = (
        ["python", "-m", "src.experiments.analysis", *list(argv)]
        if argv is not None
        else ["python", "-m", "src.experiments.analysis", *sys.argv[1:]]
    )
    report = run_full_analysis(
        fixed_depth_dir=args.fixed_depth_dir,
        output_dir=args.output_dir,
        analysis_id=args.analysis_id,
        multiseed_eval_dir=args.multiseed_eval_dir if args.multiseed_eval_dir.exists() else None,
        training_dir=args.training_dir if args.training_dir.exists() else None,
        depth_budget_dir=args.depth_budget_dir if args.depth_budget_dir.exists() else None,
        tournament_dir=args.tournament_dir if args.tournament_dir.exists() else None,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        cli_command=cli_cmd,
    )
    print(json.dumps({"analysis_id": report["analysis_id"], "status": report["status"], "output_files": report["output_files"]}, indent=2))


if __name__ == "__main__":
    main()
