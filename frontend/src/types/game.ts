export type Player = 1 | 2;
export type CellValue = 0 | Player;

export type AlgorithmId =
  | "minimax"
  | "alphabeta_default"
  | "random_ordering"
  | "center_first"
  | "handcrafted"
  | "ga_frozen";

export type SearchDepth = 1 | 2 | 3 | 4;

export type NavTab = "oyun" | "karsilastirma" | "sonuclar";

export type GameMode = "human_vs_ai" | "ai_vs_ai";

export interface Coord {
  row: number;
  col: number;
}

export interface GameStateData {
  board: CellValue[][];
  moves: number[];
  move_count: number;
  legal_moves: number[];
  last_move: Coord | null;
  status: string;
  winner: Player | null;
  is_terminal: boolean;
  is_draw: boolean;
  next_player: Player | null;
  winning_cells: Coord[];
  position_id: string;
}

export interface AiMoveMetrics {
  algorithm: AlgorithmId;
  depth: SearchDepth;
  column: number;
  row: number;
  best_score: number;
  visited_nodes: number;
  evaluated_nodes: number;
  expanded_nodes: number;
  cutoffs: number;
  elapsed_ms: number;
  ordering_seed: number | null;
  training_seed: number | null;
}

export interface AiMoveApiResponse {
  state: GameStateData;
  ai_move: AiMoveMetrics;
}

export interface LastAiMetrics {
  elapsedMs: number;
  visitedNodes: number;
  expandedNodes: number;
  algorithm: AlgorithmId;
  depth: SearchDepth;
  player?: Player;
}

export interface AlgorithmOption {
  id: AlgorithmId;
  label: string;
}

export const ROWS = 6;
export const COLS = 7;

export const DEPTH_OPTIONS: readonly SearchDepth[] = [1, 2, 3, 4];

/** Display order for dropdowns (default GA + Alpha-Beta first). */
export const ALGORITHM_OPTIONS: readonly AlgorithmOption[] = [
  { id: "ga_frozen", label: "GA + Alpha-Beta" },
  { id: "handcrafted", label: "Elle Ayarlanmış" },
  { id: "center_first", label: "Merkez Öncelikli" },
  { id: "random_ordering", label: "Rastgele Sıralama" },
  { id: "alphabeta_default", label: "Alpha-Beta" },
  { id: "minimax", label: "Minimax" },
];

/** Canonical comparison progression order from Minimax -> GA + Alpha-Beta. */
export const COMPARISON_ALGORITHM_ORDER: readonly AlgorithmId[] = [
  "minimax",
  "alphabeta_default",
  "random_ordering",
  "center_first",
  "handcrafted",
  "ga_frozen",
];

export const ALGORITHM_LABELS: Record<AlgorithmId, string> = {
  minimax: "Minimax",
  alphabeta_default: "Alpha-Beta",
  random_ordering: "Rastgele Sıralama",
  center_first: "Merkez Öncelikli",
  handcrafted: "Elle Ayarlanmış",
  ga_frozen: "GA + Alpha-Beta",
};

/**
 * Verified Connect Four sequence matching the reference visual state:
 * 8 moves (4 Red, 4 Yellow), Red (Player 1) to move next, non-terminal.
 */
export const EXAMPLE_POSITION_MOVES: readonly number[] = [
  3, 3, 2, 2, 3, 4, 4, 1,
];


export interface CompareEntry {
  algorithm: AlgorithmId;
  best_move: number | null;
  best_score: number;
  visited_nodes: number;
  evaluated_nodes: number;
  expanded_nodes: number;
  cutoffs: number;
  elapsed_ms: number;
  ordering_seed: number | null;
  training_seed: number | null;
  score_matches_minimax: boolean;
  move_matches_minimax: boolean;
  move_is_legal: boolean;
  move_is_optimal: boolean;
  verified_move_score: number | null;
  node_reduction_vs_minimax_pct: number | null;
  speedup_vs_minimax: number | null;
}

export interface CompareApiResponse {
  measurement_scope: "live_single_position";
  state: GameStateData;
  depth: SearchDepth;
  minimax_score: number;
  minimax_move: number | null;
  all_scores_match_minimax: boolean;
  all_moves_optimal: boolean;
  any_move_differs_with_equal_score: boolean;
  best_expanded_algorithms: AlgorithmId[];
  best_time_algorithms: AlgorithmId[];
  results: CompareEntry[];
}


export interface Stage9SummaryRow {
  depth: number;
  algorithm: AlgorithmId;
  n_positions: number;
  expanded_mean: number;
  expanded_std: number;
  expanded_ci95_low: number;
  expanded_ci95_high: number;
  visited_mean: number;
  evaluated_mean: number;
  cutoffs_mean: number;
  elapsed_ms_mean: number;
  elapsed_ms_std: number;
  elapsed_ms_ci95_low: number;
  elapsed_ms_ci95_high: number;
  ordering_overhead_est_pct: number;
}

export interface Stage9PairedRow {
  depth: number;
  candidate: string;
  baseline: AlgorithmId;
  n_paired_positions: number;
  node_reduction_pct: number;
  node_reduction_ci95_low: number;
  node_reduction_ci95_high: number;
  speedup: number;
  speedup_ci95_low: number;
  speedup_ci95_high: number;
  improved_positions: number;
  tied_positions: number;
  regressed_positions: number;
}

export interface Stage9DepthBudgetRow {
  algorithm: AlgorithmId;
  n_positions: number;
  achieved_depth_mean: number;
  achieved_depth_std: number;
  achieved_depth_ci95_low: number;
  achieved_depth_ci95_high: number;
  pct_reaching_d3_plus: number;
  pct_reaching_d4_plus: number;
  mean_cumulative_ms: number;
  mean_overshoot_ms: number;
  max_overshoot_ms: number;
}

export interface Stage9TournamentRow {
  opponent: AlgorithmId;
  depth: number;
  n_games: number;
  n_opening_pairs: number;
  ga_wins: number;
  draws: number;
  ga_losses: number;
  win_rate_pct: number;
  win_rate_ci95_low_pct: number;
  win_rate_ci95_high_pct: number;
  score_rate_pct: number;
  score_rate_ci95_low_pct: number;
  score_rate_ci95_high_pct: number;
  ga_mean_expanded_per_move: number;
  opp_mean_expanded_per_move: number;
}

export interface Stage9TrainingRow {
  generation: number;
  n_seeds: number;
  best_fitness_mean: number;
  best_fitness_std: number;
  best_fitness_ci95_low: number;
  best_fitness_ci95_high: number;
  mean_fitness_mean: number;
  mean_fitness_std: number;
  mean_fitness_ci95_low: number;
  mean_fitness_ci95_high: number;
}

export interface Stage9PhaseRow {
  depth: number;
  phase: string;
  n_paired_positions: number;
  ga_expanded_mean: number;
  handcrafted_expanded_mean: number;
  node_reduction_pct: number;
  node_reduction_ci95_low: number;
  node_reduction_ci95_high: number;
  ga_time_mean_ms: number;
  handcrafted_time_mean_ms: number;
  speedup: number;
  improved_positions: number;
  tied_positions: number;
  regressed_positions: number;
}

export interface Stage9ResultsResponse {
  source: string;
  summary_by_algorithm_depth: Stage9SummaryRow[];
  ga_paired_comparisons_by_depth: Stage9PairedRow[];
  depth_budget_analysis: Stage9DepthBudgetRow[];
  tournament_analysis: Stage9TournamentRow[];
  training_convergence_by_generation: Stage9TrainingRow[];
  ga_vs_handcrafted_by_phase: Stage9PhaseRow[];
}
