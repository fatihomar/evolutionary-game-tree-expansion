"""EvoSearch AI için deneysel değerlendirme paketi (Üye 4, Aşama 9)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_POSITION_EXPORTS = {
    "DEFAULT_TEST_SEED",
    "DEFAULT_DEV_SEED",
    "DEFAULT_TEST_SIZE",
    "DEFAULT_DEV_SIZE",
    "DEFAULT_TACTICAL_BIAS",
    "DEFAULT_GENERATION_POLICY",
    "ExclusionAudit",
    "BenchmarkPosition",
    "BenchmarkPositionSet",
    "collect_excluded_canonical_keys",
    "generate_independent_position_set",
    "validate_position_set",
    "save_position_set",
    "load_position_set",
    "compute_file_sha256",
}

_RUNNER_EXPORTS = {
    "ALGORITHMS",
    "FROZEN_GA_TRAINING_SEED",
    "ROW_FIELDNAMES",
    "CORRECTNESS_FIELDNAMES",
    "OVERHEAD_FIELDNAMES",
    "DEFAULT_SMOKE_DEPTHS",
    "DEFAULT_SMOKE_RANDOM_SEEDS",
    "DEFAULT_SMOKE_REPEATS",
    "DEFAULT_SMOKE_MAX_POSITIONS",
    "DEFAULT_FULL_DEPTHS",
    "DEFAULT_FULL_RANDOM_SEEDS",
    "DEFAULT_FULL_REPEATS",
    "ExperimentRow",
    "SingleRunOutcome",
    "EquivalenceViolationError",
    "ComparisonVerification",
    "RunnerSpec",
    "load_frozen_ga_weights",
    "derive_position_ordering_seed",
    "make_seeded_random_orderer",
    "compute_expanded_nodes",
    "build_move_orderer",
    "build_runner_specs",
    "run_single_configuration",
    "run_single_position_spec",
    "evaluate_move_from_fixed_root",
    "verify_outcome_against_minimax",
    "collect_environment_metadata",
    "measure_ordering_overhead_diagnostic",
    "run_fixed_depth_experiment",
    "run_multiseed_ga_evaluation",
}

_TRAINING_EXPORTS = {
    "ORIGINAL_DATASET_RELPATH",
    "DEFAULT_TRAINING_OUTPUT_DIR",
    "DEFAULT_TRAINING_SEEDS",
    "GENERATION_HISTORY_FIELDNAMES",
    "SEED_SUMMARY_FIELDNAMES",
    "build_d2_ga_config",
    "run_multi_seed_training_replication",
}

_DEPTH_BUDGET_EXPORTS = {
    "DEFAULT_BUDGET_MS",
    "DEFAULT_DEPTH_CAP",
    "DEPTH_BUDGET_FIELDNAMES",
    "DepthBudgetRow",
    "measure_achievable_depth_single",
    "run_achievable_depth_experiment",
}

_TOURNAMENT_EXPORTS = {
    "TOURNAMENT_OPPONENTS",
    "DEFAULT_OPENINGS_SEED",
    "DEFAULT_TOURNAMENT_OPENINGS_FULL",
    "DEFAULT_TOURNAMENT_DEPTH_FULL",
    "TOURNAMENT_GAME_FIELDNAMES",
    "TournamentOpening",
    "TournamentGameRow",
    "generate_tournament_openings",
    "play_single_tournament_game",
    "summarize_tournament_rows",
    "run_tournament_experiment",
}

_ANALYSIS_EXPORTS = {
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_N_BOOTSTRAP",
    "safe_node_reduction_pct",
    "safe_speedup",
    "safe_value_agreement_pct",
    "stratified_paired_bootstrap_metrics",
    "validate_and_collapse_fixed_depth_raw",
    "summarize_fixed_depth_tables",
    "compute_ga_paired_comparisons",
    "audit_correctness_table",
    "analyze_depth_budget_raw",
    "analyze_tournament_paired_bootstrap",
    "analyze_multiseed_ga_on_test_set",
    "analyze_training_convergence",
    "run_full_analysis",
}

_PLOTS_EXPORTS = {
    "ALGO_COLORS",
    "ALGO_LABELS_TR",
    "plot_nodes_and_time_by_depth",
    "plot_ga_vs_handcrafted_by_phase",
    "plot_achievable_depth_10ms",
    "plot_tournament_results",
    "plot_ga_training_convergence",
    "generate_all_plots",
}

__all__ = sorted(
    _POSITION_EXPORTS
    | _RUNNER_EXPORTS
    | _TRAINING_EXPORTS
    | _DEPTH_BUDGET_EXPORTS
    | _TOURNAMENT_EXPORTS
    | _ANALYSIS_EXPORTS
    | _PLOTS_EXPORTS
)


# Ağır alt modülleri paket içe aktarımında yüklemek yerine talep üzerine tembel (lazy) içe aktarır.
def __getattr__(name: str) -> Any:
    if name in _POSITION_EXPORTS:
        module = import_module(".positions", __name__)
        return getattr(module, name)
    if name in _RUNNER_EXPORTS:
        module = import_module(".runner", __name__)
        return getattr(module, name)
    if name in _TRAINING_EXPORTS:
        module = import_module(".training", __name__)
        return getattr(module, name)
    if name in _DEPTH_BUDGET_EXPORTS:
        module = import_module(".depth_budget", __name__)
        return getattr(module, name)
    if name in _TOURNAMENT_EXPORTS:
        module = import_module(".tournament", __name__)
        return getattr(module, name)
    if name in _ANALYSIS_EXPORTS:
        module = import_module(".analysis", __name__)
        return getattr(module, name)
    if name in _PLOTS_EXPORTS:
        module = import_module(".plots", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
