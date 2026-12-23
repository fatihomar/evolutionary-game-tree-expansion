"""Read-only CSV loader for frozen Stage 9 analysis outputs.

Reads strictly from an allowlisted set of files inside
``results/analysis/stage9_analysis_v1/`` (UTF-8), never accepting client paths
and never substituting fabricated fallback numbers if a file is missing.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Final

DEFAULT_ANALYSIS_RELPATH: Final[Path] = (
    Path("results") / "analysis" / "stage9_analysis_v1"
)

REQUIRED_SCHEMAS: Final[dict[str, tuple[str, ...]]] = {
    "summary_by_algorithm_depth.csv": (
        "depth",
        "algorithm",
        "n_positions",
        "expanded_mean",
        "expanded_std",
        "expanded_ci95_low",
        "expanded_ci95_high",
        "visited_mean",
        "evaluated_mean",
        "cutoffs_mean",
        "elapsed_ms_mean",
        "elapsed_ms_std",
        "elapsed_ms_ci95_low",
        "elapsed_ms_ci95_high",
        "ordering_overhead_est_pct",
    ),
    "ga_paired_comparisons_by_depth.csv": (
        "depth",
        "candidate",
        "baseline",
        "n_paired_positions",
        "node_reduction_pct",
        "node_reduction_ci95_low",
        "node_reduction_ci95_high",
        "speedup",
        "speedup_ci95_low",
        "speedup_ci95_high",
        "improved_positions",
        "tied_positions",
        "regressed_positions",
    ),
    "depth_budget_analysis.csv": (
        "algorithm",
        "n_positions",
        "achieved_depth_mean",
        "achieved_depth_std",
        "achieved_depth_ci95_low",
        "achieved_depth_ci95_high",
        "pct_reaching_d3_plus",
        "pct_reaching_d4_plus",
        "mean_cumulative_ms",
        "mean_overshoot_ms",
        "max_overshoot_ms",
    ),
    "tournament_analysis.csv": (
        "opponent",
        "depth",
        "n_games",
        "n_opening_pairs",
        "ga_wins",
        "draws",
        "ga_losses",
        "win_rate_pct",
        "win_rate_ci95_low_pct",
        "win_rate_ci95_high_pct",
        "score_rate_pct",
        "score_rate_ci95_low_pct",
        "score_rate_ci95_high_pct",
        "ga_mean_expanded_per_move",
        "opp_mean_expanded_per_move",
    ),
    "training_convergence_by_generation.csv": (
        "generation",
        "n_seeds",
        "best_fitness_mean",
        "best_fitness_std",
        "best_fitness_ci95_low",
        "best_fitness_ci95_high",
        "mean_fitness_mean",
        "mean_fitness_std",
        "mean_fitness_ci95_low",
        "mean_fitness_ci95_high",
    ),
    "ga_vs_handcrafted_by_phase.csv": (
        "depth",
        "phase",
        "n_paired_positions",
        "ga_expanded_mean",
        "handcrafted_expanded_mean",
        "node_reduction_pct",
        "node_reduction_ci95_low",
        "node_reduction_ci95_high",
        "ga_time_mean_ms",
        "handcrafted_time_mean_ms",
        "speedup",
        "improved_positions",
        "tied_positions",
        "regressed_positions",
    ),
}


class Stage9ResultsError(RuntimeError):
    """Raised when a required Stage 9 CSV artifact or column is missing or unreadable."""


def _parse_cell(value: str | None) -> Any:
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("nan", "inf", "-inf"):
        return None
    try:
        int_val = int(stripped)
        if str(int_val) == stripped:
            return int_val
    except ValueError:
        pass
    try:
        float_val = float(stripped)
        if math.isfinite(float_val):
            return float_val
        return None
    except ValueError:
        return stripped


def _read_validated_csv(
    analysis_dir: Path,
    filename: str,
    required_columns: tuple[str, ...],
) -> list[dict[str, Any]]:
    file_path = analysis_dir / filename
    if not file_path.is_file():
        raise Stage9ResultsError(
            f"Gerekli Stage 9 sonuç dosyası bulunamadı: {filename}"
        )

    try:
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            missing = [col for col in required_columns if col not in fieldnames]
            if missing:
                raise Stage9ResultsError(
                    f"{filename} dosyasında eksik sütun(lar): {', '.join(missing)}"
                )
            rows: list[dict[str, Any]] = []
            for raw_row in reader:
                rows.append({k: _parse_cell(v) for k, v in raw_row.items() if k is not None})
            return rows
    except Stage9ResultsError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise Stage9ResultsError(
            f"{filename} dosyası okunamadı: {exc}"
        ) from exc


def load_stage9_results(analysis_dir: Path) -> dict[str, Any]:
    """Load all 6 allowlisted Stage 9 CSV tables from ``analysis_dir``."""
    summary = _read_validated_csv(
        analysis_dir,
        "summary_by_algorithm_depth.csv",
        REQUIRED_SCHEMAS["summary_by_algorithm_depth.csv"],
    )
    paired = _read_validated_csv(
        analysis_dir,
        "ga_paired_comparisons_by_depth.csv",
        REQUIRED_SCHEMAS["ga_paired_comparisons_by_depth.csv"],
    )
    depth_budget = _read_validated_csv(
        analysis_dir,
        "depth_budget_analysis.csv",
        REQUIRED_SCHEMAS["depth_budget_analysis.csv"],
    )
    tournament = _read_validated_csv(
        analysis_dir,
        "tournament_analysis.csv",
        REQUIRED_SCHEMAS["tournament_analysis.csv"],
    )
    training = _read_validated_csv(
        analysis_dir,
        "training_convergence_by_generation.csv",
        REQUIRED_SCHEMAS["training_convergence_by_generation.csv"],
    )
    by_phase = _read_validated_csv(
        analysis_dir,
        "ga_vs_handcrafted_by_phase.csv",
        REQUIRED_SCHEMAS["ga_vs_handcrafted_by_phase.csv"],
    )

    return {
        "source": "results/analysis/stage9_analysis_v1",
        "summary_by_algorithm_depth": summary,
        "ga_paired_comparisons_by_depth": paired,
        "depth_budget_analysis": depth_budget,
        "tournament_analysis": tournament,
        "training_convergence_by_generation": training,
        "ga_vs_handcrafted_by_phase": by_phase,
    }
