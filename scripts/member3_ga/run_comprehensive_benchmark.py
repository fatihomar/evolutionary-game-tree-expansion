"""EvoSearch AI için Kapsamlı Karşılaştırma (Benchmark) Betiği (Aşama 8.D — D2, seed=101).

Karşılaştırılan yöntemler:
  1. Minimax
  2. Varsayılan Alpha-Beta (hamle sıralaması olmadan)
  3. Rastgele Sıralama (3 rastgele tohum: 101, 202, 303)
  4. Elle Tasarlanmış Sıralama (DEFAULT_WEIGHTS)
  5. GA Sıralaması (Aşama 8.D — D2, seed=101, ga_final_weights.json)

Herhangi bir proje dosyasını, arama algoritmasını, değerlendirme fonksiyonunu veya GA ağırlıklarını değiştirmez.
Sonuçları artımlı olarak benchmark_results/ dizinine JSON, CSV ve PNG biçimlerinde kaydeder.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

# scripts/member3_ga/ konumundan depo kök dizinini import yoluna ekle
REPO_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_DIR / "artifacts" / "member3_ga"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.game import COLS, PLAYER_1, PLAYER_2, ConnectFourGame, GameStatus
from src.ga import (
    PositionDataset,
    PositionSpec,
    canonical_board_key,
    extract_canonical_keys_from_dataset,
    extract_canonical_keys_from_demo_log,
    generate_dataset,
    load_dataset,
    load_weights,
    save_dataset,
)
from src.ga.fitness import _verify_chosen_move_score
from src.search import (
    DEFAULT_WEIGHTS,
    MoveOrderingWeights,
    SearchResult,
    alphabeta_search,
    center_first_orderer,
    create_weighted_orderer,
    minimax_search,
)

SEEDS: tuple[int, int, int] = (101, 202, 303)
DEPTHS: tuple[int, int] = (3, 4)
TIMING_REPEATS: int = 5
DEPTH_BUDGET_SEC: float = 0.010  # 10 ms ortak zaman bütçesi
DEPTH_BUDGET_REPEATS: int = 3
DEPTH_CAP: int = 8
WIN_RATE_OPENINGS: int = 40  # 40 açılış x 2 değişimli rol = eşleşme başına 80 oyun
WIN_RATE_DEPTH: int = 4

OUTPUT_DIR = ARTIFACTS_DIR / "benchmark_results"
RESULTS_JSON = OUTPUT_DIR / "comprehensive_benchmark_results.json"
POSITIONS_JSON = ARTIFACTS_DIR / "benchmark_positions_60.json"

PRIOR_DATASETS = [
    ARTIFACTS_DIR / "ga_dataset_candidate.json",
    ARTIFACTS_DIR / "dataset_8d_60_30_45.json",
]
DEMO_LOG_PATH = ARTIFACTS_DIR / "demo_logs" / "demo_default_weights_log.json"
GA_WEIGHTS_PATH = ARTIFACTS_DIR / "ga_final_weights.json"


def _flush_json(payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / len(vals)
    return m, math.sqrt(v)


def _pct_reduction(base: float, cand: float) -> float:
    if base == 0.0:
        return 0.0
    return round(((base - cand) / base) * 100.0, 4)


def _pct_change(base: float, cand: float) -> float:
    if base == 0.0:
        return 0.0
    return round(((cand - base) / base) * 100.0, 4)


# ---------------------------------------------------------------------------
# 1. Bağımsız 60 Pozisyonluk Karşılaştırma Veri Setini Oluştur (20 Early / 20 Mid / 20 Late)
# ---------------------------------------------------------------------------
def build_benchmark_positions() -> tuple[list[PositionSpec], dict[str, Any]]:
    excluded: set[Any] = set()
    excluded_sources: dict[str, int] = {}
    for p in PRIOR_DATASETS:
        if p.exists():
            ds_old = load_dataset(p)
            keys = extract_canonical_keys_from_dataset(ds_old)
            excluded_sources[p.name] = len(keys)
            excluded |= keys
    if DEMO_LOG_PATH.exists():
        demo_keys = extract_canonical_keys_from_demo_log(DEMO_LOG_PATH)
        excluded_sources[DEMO_LOG_PATH.name] = len(demo_keys)
        excluded |= demo_keys

    chosen_ds: PositionDataset | None = None
    chosen_seed: int | None = None
    for seed in range(5000, 5100):
        try:
            ds = generate_dataset(
                train_size=0,
                val_size=0,
                test_size=60,
                dataset_seed=seed,
                tactical_bias=0.5,
                max_attempts=20000,
                generation_policy="mixed",
                excluded_canonical_keys=excluded,
            )
        except RuntimeError:
            continue
        stats = ds.summarize().test
        tc = stats.tactical_counts
        # Yeterli taktik çeşitliliği (kazanma, bloklama, hediye tuzağı) sağlayan ilk tohum seçilir
        if tc["immediate_win"] >= 4 and tc["immediate_block"] >= 6 and tc["gift_trap"] >= 6:
            chosen_ds = ds
            chosen_seed = seed
            break

    if chosen_ds is None or chosen_seed is None:
        raise RuntimeError("Could not generate a tactically diverse 60-position benchmark dataset.")

    chosen_ds.verify_no_leakage()
    new_keys = extract_canonical_keys_from_dataset(chosen_ds)
    if not new_keys.isdisjoint(excluded):
        raise RuntimeError("Data leakage detected against prior datasets or demo log!")
    if len(new_keys) != 60:
        raise RuntimeError(f"Expected 60 unique canonical positions, got {len(new_keys)}.")

    save_dataset(chosen_ds, POSITIONS_JSON)
    ts = chosen_ds.summarize().test
    meta = {
        "file": POSITIONS_JSON.relative_to(REPO_DIR).as_posix(),
        "dataset_seed": chosen_seed,
        "generation_policy": "mixed",
        "total_positions": ts.total_positions,
        "phase_counts": dict(ts.phase_counts),
        "player_counts": {str(k): v for k, v in ts.player_counts.items()},
        "tactical_counts": dict(ts.tactical_counts),
        "excluded_canonical_keys_count": len(excluded),
        "excluded_sources": excluded_sources,
        "leakage_verified_zero": True,
    }
    return list(chosen_ds.test), meta


# ---------------------------------------------------------------------------
# 2. Arama Çalıştırıcıları ve Derinlik 3 ile Derinlik 4'te Temel 5 Algoritma Karşılaştırması
# ---------------------------------------------------------------------------
def _make_seeded_random_orderer(seed_int: int) -> Callable[[ConnectFourGame, list[int]], list[int]]:
    rng = random.Random(seed_int)

    def _order(game: ConnectFourGame, legal_moves: list[int]) -> list[int]:
        out = list(legal_moves)
        rng.shuffle(out)
        return out

    return _order


def _run_algorithm_single(
    algo_key: str,
    game: ConnectFourGame,
    depth: int,
    pos_idx: int,
    handcrafted_orderer: Callable[[ConnectFourGame, list[int]], list[int]],
    ga_orderer: Callable[[ConnectFourGame, list[int]], list[int]],
    seed: int | None = None,
) -> SearchResult:
    if algo_key == "minimax":
        return minimax_search(game, depth=depth)
    if algo_key == "alphabeta_default":
        return alphabeta_search(game, depth=depth, move_orderer=None)
    if algo_key == "random_ordering":
        assert seed is not None
        # Her pozisyon ve derinlik için deterministik ancak benzersiz rastgele tohum türetilir
        rand_ord = _make_seeded_random_orderer(seed * 100000 + pos_idx * 100 + depth)
        return alphabeta_search(game, depth=depth, move_orderer=rand_ord)
    if algo_key == "handcrafted_default":
        return alphabeta_search(game, depth=depth, move_orderer=handcrafted_orderer)
    if algo_key == "ga_d2":
        return alphabeta_search(game, depth=depth, move_orderer=ga_orderer)
    raise ValueError(f"Unknown algo_key: {algo_key}")


def _measure_ordering_overhead(
    algo_key: str,
    games: list[ConnectFourGame],
    depth: int,
    handcrafted_orderer: Callable[[ConnectFourGame, list[int]], list[int]],
    ga_orderer: Callable[[ConnectFourGame, list[int]], list[int]],
    seed: int | None = None,
    repeats: int = TIMING_REPEATS,
) -> dict[str, Any]:
    """Ana zamanlama ölçümünü etkilememek için saf move_orderer çalışma süresini ayrı bir geçişte ölçer."""
    if algo_key in ("minimax", "alphabeta_default"):
        return {
            "median_ordering_total_sec": 0.0,
            "median_ordering_ms_per_pos": 0.0,
            "ordering_calls_total": 0,
            "ordering_calls_per_pos": 0.0,
        }

    n = len(games)

    def _one_pass() -> tuple[float, int]:
        ord_time = 0.0
        ord_calls = 0
        for idx, g in enumerate(games):
            if algo_key == "random_ordering":
                assert seed is not None
                base_ord = _make_seeded_random_orderer(seed * 100000 + idx * 100 + depth)
            elif algo_key == "handcrafted_default":
                base_ord = handcrafted_orderer
            elif algo_key == "ga_d2":
                base_ord = ga_orderer
            else:
                raise ValueError(algo_key)

            acc = [0.0, 0]

            def _wrapped(state: ConnectFourGame, legal: list[int], _b=base_ord, _a=acc) -> list[int]:
                t0 = time.perf_counter()
                res = _b(state, legal)
                _a[0] += time.perf_counter() - t0
                _a[1] += 1
                return res

            alphabeta_search(g.clone(), depth=depth, move_orderer=_wrapped)
            ord_time += acc[0]
            ord_calls += acc[1]
        return ord_time, ord_calls

    # Isınma (warm-up) geçişi
    _, total_calls = _one_pass()
    pass_ord_times: list[float] = []
    for _ in range(repeats):
        gc.collect()
        t_ord, _ = _one_pass()
        pass_ord_times.append(t_ord)

    med_sec = statistics.median(pass_ord_times)
    return {
        "median_ordering_total_sec": round(med_sec, 6),
        "median_ordering_ms_per_pos": round((med_sec / n) * 1000.0, 4),
        "ordering_calls_total": total_calls,
        "ordering_calls_per_pos": round(total_calls / n, 4),
    }


def run_core_search_benchmark(
    positions: list[PositionSpec],
    ga_weights: MoveOrderingWeights,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    handcrafted_orderer = create_weighted_orderer(DEFAULT_WEIGHTS)
    ga_orderer = create_weighted_orderer(ga_weights)
    games = [p.to_game() for p in positions]
    n = len(games)

    runner_specs: list[tuple[str, str, int | None]] = [
        ("minimax", "minimax", None),
        ("alphabeta_default", "alphabeta_default", None),
        ("random_s101", "random_ordering", SEEDS[0]),
        ("random_s202", "random_ordering", SEEDS[1]),
        ("random_s303", "random_ordering", SEEDS[2]),
        ("handcrafted_default", "handcrafted_default", None),
        ("ga_d2", "ga_d2", None),
    ]
    runner_ids = [r[0] for r in runner_specs]
    spec_map = {r[0]: (r[1], r[2]) for r in runner_specs}

    by_depth_report: dict[str, Any] = {}
    per_pos_rows: list[dict[str, Any]] = []

    for depth in DEPTHS:
        print(f"  [Depth {depth}] Running warm-up, correctness checks, and {TIMING_REPEATS} interleaved timing passes...")
        # Adım A: Isınma geçişi + deterministik düğüm sayıları ile best_move/score kaydı
        per_runner_records: dict[str, list[dict[str, int]]] = {}
        for rid, algo_key, seed in runner_specs:
            recs: list[dict[str, int]] = []
            for idx, g in enumerate(games):
                res = _run_algorithm_single(
                    algo_key, g.clone(), depth, idx, handcrafted_orderer, ga_orderer, seed=seed
                )
                assert res.best_move is not None
                recs.append(
                    {
                        "best_move": int(res.best_move),
                        "best_score": int(res.best_score),
                        "expanded": int(res.stats.visited_nodes - res.stats.evaluated_nodes),
                        "visited": int(res.stats.visited_nodes),
                        "evaluated": int(res.stats.evaluated_nodes),
                        "cutoffs": int(res.stats.cutoffs),
                    }
                )
            per_runner_records[rid] = recs

        # Adım B: Minimax Uyumu (Agreement) ve En İyi Hamle Doğruluğu teyidi
        ref_scores = [r["best_score"] for r in per_runner_records["minimax"]]
        correctness_by_runner: dict[str, dict[str, Any]] = {}
        for rid, algo_key, seed in runner_specs:
            score_matches = 0
            move_valid_matches = 0
            for idx, g in enumerate(games):
                rec = per_runner_records[rid][idx]
                if rec["best_score"] == ref_scores[idx]:
                    score_matches += 1
                chosen_move = rec["best_move"]
                if chosen_move in g.get_legal_moves():
                    verified_score, _, _, _ = _verify_chosen_move_score(
                        g,
                        chosen_move=chosen_move,
                        depth=depth,
                        root_player=g.get_current_player(),
                        orderer=center_first_orderer,
                    )
                    if verified_score == ref_scores[idx]:
                        move_valid_matches += 1
            correctness_by_runner[rid] = {
                "minimax_agreement_count": score_matches,
                "minimax_agreement_rate": round(score_matches / n, 6),
                "best_move_correct_count": move_valid_matches,
                "best_move_correct_rate": round(move_valid_matches / n, 6),
            }

        # Adım C: Adil İç İçe Zamanlama (TIMING_REPEATS boyunca gc.collect() + döngüsel çalıştırıcı sırası)
        pass_times: dict[str, list[float]] = {rid: [] for rid in runner_ids}
        num_r = len(runner_ids)
        for rep in range(TIMING_REPEATS):
            gc.collect()
            shift = rep % num_r
            rotated = runner_ids[shift:] + runner_ids[:shift]
            for rid in rotated:
                algo_key, seed = spec_map[rid]
                t0 = time.perf_counter()
                for idx, g in enumerate(games):
                    _run_algorithm_single(
                        algo_key, g.clone(), depth, idx, handcrafted_orderer, ga_orderer, seed=seed
                    )
                pass_times[rid].append(time.perf_counter() - t0)

        # Adım D: Sezgisel Sıralama Ek Yükü (ayrı geçiş)
        overhead_by_runner: dict[str, dict[str, Any]] = {}
        for rid, algo_key, seed in runner_specs:
            overhead_by_runner[rid] = _measure_ordering_overhead(
                algo_key, games, depth, handcrafted_orderer, ga_orderer, seed=seed, repeats=TIMING_REPEATS
            )

        # Çalıştırıcı bazlı istatistikleri derle
        runner_summaries: dict[str, dict[str, Any]] = {}
        for rid in runner_ids:
            recs = per_runner_records[rid]
            tot_exp = sum(r["expanded"] for r in recs)
            tot_vis = sum(r["visited"] for r in recs)
            tot_eval = sum(r["evaluated"] for r in recs)
            tot_cut = sum(r["cutoffs"] for r in recs)
            times = pass_times[rid]
            med_t = statistics.median(times)
            st = sorted(times)
            iqr_t = st[(3 * len(st)) // 4] - st[len(st) // 4]
            ov = overhead_by_runner[rid]
            ov_pct = round((ov["median_ordering_total_sec"] / med_t) * 100.0, 2) if med_t > 0 else 0.0
            runner_summaries[rid] = {
                "total_expanded_nodes": tot_exp,
                "mean_expanded_nodes": round(tot_exp / n, 4),
                "total_visited_nodes": tot_vis,
                "mean_visited_nodes": round(tot_vis / n, 4),
                "total_evaluated_nodes": tot_eval,
                "mean_evaluated_nodes": round(tot_eval / n, 4),
                "total_cutoffs": tot_cut,
                "mean_cutoffs": round(tot_cut / n, 4),
                "median_total_time_sec": round(med_t, 6),
                "median_time_per_position_ms": round((med_t / n) * 1000.0, 4),
                "iqr_total_time_sec": round(iqr_t, 6),
                "pass_times_sec": [round(t, 6) for t in times],
                "heuristic_overhead_ms_per_pos": ov["median_ordering_ms_per_pos"],
                "heuristic_overhead_percent": ov_pct,
                "ordering_calls_per_pos": ov["ordering_calls_per_pos"],
                **correctness_by_runner[rid],
            }

        # random_ordering için 3 tohumu tek bir kanonik özette birleştir (tohum bazlı dökümle birlikte)
        rand_rids = ["random_s101", "random_s202", "random_s303"]
        rand_exp_m, rand_exp_s = _mean_std([runner_summaries[r]["mean_expanded_nodes"] for r in rand_rids])
        rand_vis_m, rand_vis_s = _mean_std([runner_summaries[r]["mean_visited_nodes"] for r in rand_rids])
        rand_eval_m, rand_eval_s = _mean_std([runner_summaries[r]["mean_evaluated_nodes"] for r in rand_rids])
        rand_cut_m, rand_cut_s = _mean_std([runner_summaries[r]["mean_cutoffs"] for r in rand_rids])
        rand_ms_m, rand_ms_s = _mean_std([runner_summaries[r]["median_time_per_position_ms"] for r in rand_rids])
        rand_ov_ms_m, _ = _mean_std([runner_summaries[r]["heuristic_overhead_ms_per_pos"] for r in rand_rids])
        rand_ov_pct_m, _ = _mean_std([runner_summaries[r]["heuristic_overhead_percent"] for r in rand_rids])
        rand_calls_m, _ = _mean_std([runner_summaries[r]["ordering_calls_per_pos"] for r in rand_rids])

        algo_table: dict[str, dict[str, Any]] = {
            "minimax": runner_summaries["minimax"],
            "alphabeta_default": runner_summaries["alphabeta_default"],
            "random_ordering": {
                "seeds": list(SEEDS),
                "mean_expanded_nodes": round(rand_exp_m, 4),
                "std_expanded_nodes": round(rand_exp_s, 4),
                "mean_visited_nodes": round(rand_vis_m, 4),
                "std_visited_nodes": round(rand_vis_s, 4),
                "mean_evaluated_nodes": round(rand_eval_m, 4),
                "std_evaluated_nodes": round(rand_eval_s, 4),
                "mean_cutoffs": round(rand_cut_m, 4),
                "std_cutoffs": round(rand_cut_s, 4),
                "median_time_per_position_ms": round(rand_ms_m, 4),
                "std_time_per_position_ms": round(rand_ms_s, 4),
                "heuristic_overhead_ms_per_pos": round(rand_ov_ms_m, 4),
                "heuristic_overhead_percent": round(rand_ov_pct_m, 2),
                "ordering_calls_per_pos": round(rand_calls_m, 4),
                "minimax_agreement_rate": min(runner_summaries[r]["minimax_agreement_rate"] for r in rand_rids),
                "best_move_correct_rate": min(runner_summaries[r]["best_move_correct_rate"] for r in rand_rids),
                "per_seed": {str(SEEDS[i]): runner_summaries[rand_rids[i]] for i in range(3)},
            },
            "handcrafted_default": runner_summaries["handcrafted_default"],
            "ga_d2": runner_summaries["ga_d2"],
        }

        # GA ile diğer tüm algoritmaların karşılaştırmaları
        ga_m = algo_table["ga_d2"]
        ga_vs_all: dict[str, dict[str, Any]] = {}
        for other_key in ("minimax", "alphabeta_default", "random_ordering", "handcrafted_default"):
            om = algo_table[other_key]
            ga_vs_all[other_key] = {
                "expanded_reduction_percent": _pct_reduction(om["mean_expanded_nodes"], ga_m["mean_expanded_nodes"]),
                "visited_reduction_percent": _pct_reduction(om["mean_visited_nodes"], ga_m["mean_visited_nodes"]),
                "evaluated_reduction_percent": _pct_reduction(om["mean_evaluated_nodes"], ga_m["mean_evaluated_nodes"]),
                "cutoffs_change_percent": _pct_change(om["mean_cutoffs"], ga_m["mean_cutoffs"]),
                "time_reduction_percent": _pct_reduction(om["median_time_per_position_ms"], ga_m["median_time_per_position_ms"]),
                "speedup_ratio": round(om["median_time_per_position_ms"] / ga_m["median_time_per_position_ms"], 4)
                if ga_m["median_time_per_position_ms"] > 0
                else 0.0,
            }

        # Pozisyon bazlı GA ve Elle Tasarlanmış (Handcrafted) dökümü (genel + aşama bazlı)
        hc_recs = per_runner_records["handcrafted_default"]
        ga_recs = per_runner_records["ga_d2"]
        improved = 0
        equal = 0
        regressed = 0
        by_phase: dict[str, dict[str, int]] = {
            ph: {"improved": 0, "equal": 0, "regressed": 0} for ph in ("early", "midgame", "late")
        }
        diffs: list[int] = []
        for idx, pos in enumerate(positions):
            hc_e = hc_recs[idx]["expanded"]
            ga_e = ga_recs[idx]["expanded"]
            diff = hc_e - ga_e  # pozitif = GA daha az düğüm genişletti (daha iyi)
            diffs.append(diff)
            if ga_e < hc_e:
                status = "improved"
                improved += 1
            elif ga_e == hc_e:
                status = "equal"
                equal += 1
            else:
                status = "regressed"
                regressed += 1
            by_phase[pos.phase][status] += 1
            per_pos_rows.append(
                {
                    "depth": depth,
                    "position_index": idx,
                    "phase": pos.phase,
                    "ply": len(pos.moves),
                    "active_player": pos.current_player,
                    "handcrafted_expanded": hc_e,
                    "ga_expanded": ga_e,
                    "expanded_diff_hc_minus_ga": diff,
                    "handcrafted_visited": hc_recs[idx]["visited"],
                    "ga_visited": ga_recs[idx]["visited"],
                    "outcome": status,
                }
            )

        ga_vs_hc_breakdown = {
            "total_positions": n,
            "improved_count": improved,
            "equal_count": equal,
            "regressed_count": regressed,
            "improved_percent": round((improved / n) * 100.0, 2),
            "equal_percent": round((equal / n) * 100.0, 2),
            "regressed_percent": round((regressed / n) * 100.0, 2),
            "max_single_position_gain_nodes": max(diffs),
            "max_single_position_loss_nodes": min(diffs),
            "by_phase": by_phase,
        }

        by_depth_report[f"depth_{depth}"] = {
            "depth": depth,
            "num_positions": n,
            "timing_repeats": TIMING_REPEATS,
            "algorithms": algo_table,
            "ga_vs_all": ga_vs_all,
            "ga_vs_handcrafted_per_position": ga_vs_hc_breakdown,
        }

    return by_depth_report, per_pos_rows


# ---------------------------------------------------------------------------
# 3. Ortak 10 ms Bütçe Altında Ulaşılabilir Derinlik (Yinelemeli Derinleştirme)
# ---------------------------------------------------------------------------
def run_achievable_depth_benchmark(
    positions: list[PositionSpec],
    ga_weights: MoveOrderingWeights,
) -> dict[str, Any]:
    print(f"  [Achievable Depth <= {int(DEPTH_BUDGET_SEC*1000)}ms] Running {DEPTH_BUDGET_REPEATS} interleaved passes...")
    handcrafted_orderer = create_weighted_orderer(DEFAULT_WEIGHTS)
    ga_orderer = create_weighted_orderer(ga_weights)
    games = [p.to_game() for p in positions]
    n = len(games)

    runner_specs: list[tuple[str, str, int | None]] = [
        ("minimax", "minimax", None),
        ("alphabeta_default", "alphabeta_default", None),
        ("random_s101", "random_ordering", SEEDS[0]),
        ("random_s202", "random_ordering", SEEDS[1]),
        ("random_s303", "random_ordering", SEEDS[2]),
        ("handcrafted_default", "handcrafted_default", None),
        ("ga_d2", "ga_d2", None),
    ]
    runner_ids = [r[0] for r in runner_specs]
    spec_map = {r[0]: (r[1], r[2]) for r in runner_specs}

    def _measure_one_pos(algo_key: str, g: ConnectFourGame, pos_idx: int, seed: int | None) -> int:
        max_possible = min(DEPTH_CAP, 42 - g.get_move_count())
        achieved = 0
        t0 = time.perf_counter()
        for d in range(1, max_possible + 1):
            _run_algorithm_single(
                algo_key, g.clone(), d, pos_idx, handcrafted_orderer, ga_orderer, seed=seed
            )
            elapsed = time.perf_counter() - t0
            # Kümülatif süre bütçe içinde kaldığı sürece derinlik artırılır; aşılınca durulur
            if elapsed <= DEPTH_BUDGET_SEC:
                achieved = d
            else:
                break
        return achieved

    # İlk 5 pozisyonda hızlı ısınma (warm-up)
    for rid, algo_key, seed in runner_specs:
        for idx in range(min(5, n)):
            _measure_one_pos(algo_key, games[idx], idx, seed)

    depths_per_runner_repeats: dict[str, list[list[int]]] = {rid: [] for rid in runner_ids}
    num_r = len(runner_ids)
    for rep in range(DEPTH_BUDGET_REPEATS):
        gc.collect()
        shift = rep % num_r
        rotated = runner_ids[shift:] + runner_ids[:shift]
        for rid in rotated:
            algo_key, seed = spec_map[rid]
            rep_depths = [_measure_one_pos(algo_key, games[idx], idx, seed) for idx in range(n)]
            depths_per_runner_repeats[rid].append(rep_depths)

    def _summarize_depths(per_pos_med: list[int]) -> dict[str, Any]:
        hist = dict(sorted(Counter(per_pos_med).items()))
        return {
            "mean_depth": round(sum(per_pos_med) / len(per_pos_med), 4),
            "median_depth": round(float(statistics.median(per_pos_med)), 2),
            "min_depth": min(per_pos_med),
            "max_depth": max(per_pos_med),
            "pct_reaching_d3_plus": round(sum(1 for d in per_pos_med if d >= 3) / len(per_pos_med) * 100.0, 2),
            "pct_reaching_d4_plus": round(sum(1 for d in per_pos_med if d >= 4) / len(per_pos_med) * 100.0, 2),
            "pct_reaching_d5_plus": round(sum(1 for d in per_pos_med if d >= 5) / len(per_pos_med) * 100.0, 2),
            "depth_histogram": {str(k): v for k, v in hist.items()},
        }

    per_runner_med: dict[str, list[int]] = {}
    runner_stats: dict[str, dict[str, Any]] = {}
    for rid in runner_ids:
        reps = depths_per_runner_repeats[rid]
        meds = [int(statistics.median([reps[r][i] for r in range(DEPTH_BUDGET_REPEATS)])) for i in range(n)]
        per_runner_med[rid] = meds
        runner_stats[rid] = _summarize_depths(meds)

    rand_rids = ["random_s101", "random_s202", "random_s303"]
    rand_all_depths = [d for rid in rand_rids for d in per_runner_med[rid]]
    rand_mean_m, rand_mean_s = _mean_std([runner_stats[r]["mean_depth"] for r in rand_rids])

    return {
        "budget_ms": int(DEPTH_BUDGET_SEC * 1000),
        "mode": "cumulative_iterative_deepening",
        "depth_cap": DEPTH_CAP,
        "repeats": DEPTH_BUDGET_REPEATS,
        "num_positions": n,
        "algorithms": {
            "minimax": runner_stats["minimax"],
            "alphabeta_default": runner_stats["alphabeta_default"],
            "random_ordering": {
                **_summarize_depths(rand_all_depths),
                "mean_depth_across_seeds": round(rand_mean_m, 4),
                "std_depth_across_seeds": round(rand_mean_s, 4),
                "per_seed": {str(SEEDS[i]): runner_stats[rand_rids[i]] for i in range(3)},
            },
            "handcrafted_default": runner_stats["handcrafted_default"],
            "ga_d2": runner_stats["ga_d2"],
        },
    }


# ---------------------------------------------------------------------------
# 4. Kazanma Oranı Turnuvası (Eşleşme Başına 80 Oyun, Çeşitli Açılışlar, Değişimli Roller)
# ---------------------------------------------------------------------------
def _generate_diverse_openings(num_openings: int = WIN_RATE_OPENINGS, seed: int = 9001) -> list[list[int]]:
    """Tüm 7 başlangıç sütununu kapsayan 40 benzersiz, yasal ve aynalama tekilleştirilmiş 4-ply açılış üretir."""
    rng = random.Random(seed)
    openings: list[list[int]] = []
    seen: set[Any] = set()
    attempts = 0
    while len(openings) < num_openings:
        attempts += 1
        if attempts > 5000:
            raise RuntimeError("Could not generate enough diverse openings.")
        first_col = len(openings) % COLS
        g = ConnectFourGame(starting_player=PLAYER_1)
        moves = [first_col]
        g.make_move(first_col)
        for _ in range(3):
            legal = g.get_legal_moves()
            col = rng.choice(legal)
            g.make_move(col)
            moves.append(col)
            if g.is_terminal():
                break
        if g.is_terminal():
            continue
        ckey = canonical_board_key(g)
        if ckey in seen:
            continue
        seen.add(ckey)
        openings.append(moves)
    return openings


def run_win_rate_tournament(ga_weights: MoveOrderingWeights) -> dict[str, Any]:
    handcrafted_orderer = create_weighted_orderer(DEFAULT_WEIGHTS)
    ga_orderer = create_weighted_orderer(ga_weights)
    openings = _generate_diverse_openings(WIN_RATE_OPENINGS, seed=9001)

    opponents = [
        ("handcrafted_default", "Handcrafted Ordering (DEFAULT_WEIGHTS)"),
        ("alphabeta_default", "Default Alpha-Beta (no ordering)"),
        ("random_ordering", "Random Ordering (3 seeds rotated)"),
        ("minimax", "Minimax"),
    ]

    pairings_report: dict[str, Any] = {}
    for opp_key, opp_label in opponents:
        print(f"  [Win Rate d={WIN_RATE_DEPTH}] Playing {WIN_RATE_OPENINGS * 2} games: GA (D2) vs {opp_label}...")
        t0 = time.perf_counter()
        ga_wins = 0
        opp_wins = 0
        draws = 0
        ga_as_p1 = {"wins": 0, "draws": 0, "losses": 0}
        ga_as_p2 = {"wins": 0, "draws": 0, "losses": 0}
        total_plies = 0
        ga_total_exp = 0
        ga_total_moves = 0
        opp_total_exp = 0
        opp_total_moves = 0

        for op_idx, op_moves in enumerate(openings):
            opp_seed = SEEDS[op_idx % len(SEEDS)]
            for ga_player in (PLAYER_1, PLAYER_2):
                g = ConnectFourGame(starting_player=PLAYER_1)
                for c in op_moves:
                    g.make_move(c)

                ply_counter = len(op_moves)
                while not g.is_terminal():
                    cur = g.get_current_player()
                    if cur == ga_player:
                        res = alphabeta_search(g.clone(), depth=WIN_RATE_DEPTH, move_orderer=ga_orderer)
                        ga_total_exp += res.stats.visited_nodes - res.stats.evaluated_nodes
                        ga_total_moves += 1
                    else:
                        if opp_key == "handcrafted_default":
                            res = alphabeta_search(g.clone(), depth=WIN_RATE_DEPTH, move_orderer=handcrafted_orderer)
                        elif opp_key == "alphabeta_default":
                            res = alphabeta_search(g.clone(), depth=WIN_RATE_DEPTH, move_orderer=None)
                        elif opp_key == "random_ordering":
                            rand_ord = _make_seeded_random_orderer(
                                opp_seed * 100000 + op_idx * 1000 + ga_player * 100 + ply_counter
                            )
                            res = alphabeta_search(g.clone(), depth=WIN_RATE_DEPTH, move_orderer=rand_ord)
                        elif opp_key == "minimax":
                            res = minimax_search(g.clone(), depth=WIN_RATE_DEPTH)
                        else:
                            raise ValueError(opp_key)
                        opp_total_exp += res.stats.visited_nodes - res.stats.evaluated_nodes
                        opp_total_moves += 1

                    assert res.best_move is not None
                    g.make_move(res.best_move)
                    ply_counter += 1

                total_plies += ply_counter
                status = g.get_status()
                bucket = ga_as_p1 if ga_player == PLAYER_1 else ga_as_p2
                if status == GameStatus.DRAW:
                    draws += 1
                    bucket["draws"] += 1
                elif (status == GameStatus.WIN_PLAYER_1 and ga_player == PLAYER_1) or (
                    status == GameStatus.WIN_PLAYER_2 and ga_player == PLAYER_2
                ):
                    ga_wins += 1
                    bucket["wins"] += 1
                else:
                    opp_wins += 1
                    bucket["losses"] += 1

        total_games = WIN_RATE_OPENINGS * 2
        elapsed = time.perf_counter() - t0
        pairings_report[opp_key] = {
            "opponent_label": opp_label,
            "depth": WIN_RATE_DEPTH,
            "total_games": total_games,
            "num_openings": WIN_RATE_OPENINGS,
            "ga_wins": ga_wins,
            "draws": draws,
            "opponent_wins": opp_wins,
            "ga_win_rate_percent": round((ga_wins / total_games) * 100.0, 2),
            "ga_score_rate_percent": round(((ga_wins + 0.5 * draws) / total_games) * 100.0, 2),
            "ga_as_player_1": ga_as_p1,
            "ga_as_player_2": ga_as_p2,
            "avg_game_length_plies": round(total_plies / total_games, 2),
            "ga_mean_expanded_per_move": round(ga_total_exp / ga_total_moves, 4) if ga_total_moves else 0.0,
            "opponent_mean_expanded_per_move": round(opp_total_exp / opp_total_moves, 4) if opp_total_moves else 0.0,
            "in_game_expanded_reduction_percent": _pct_reduction(
                opp_total_exp / opp_total_moves, ga_total_exp / ga_total_moves
            )
            if ga_total_moves and opp_total_moves
            else 0.0,
            "elapsed_sec": round(elapsed, 2),
        }

    return {
        "depth": WIN_RATE_DEPTH,
        "games_per_pairing": WIN_RATE_OPENINGS * 2,
        "total_games_played": WIN_RATE_OPENINGS * 2 * len(opponents),
        "openings_seed": 9001,
        "opening_ply_length": 4,
        "pairings": pairings_report,
    }


# ---------------------------------------------------------------------------
# 5. CSV Dışa Aktarımları ve Matplotlib Grafikleri
# ---------------------------------------------------------------------------
def export_csvs(results: dict[str, Any], per_pos_rows: list[dict[str, Any]]) -> list[str]:
    csv_files: list[str] = []

    # CSV 1: Derinlikler ve algoritmalar genelinde temel metrik özeti
    p1 = OUTPUT_DIR / "benchmark_summary_metrics.csv"
    with p1.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "depth", "algorithm", "mean_expanded", "mean_visited", "mean_evaluated",
            "mean_cutoffs", "median_time_ms_per_pos", "heuristic_overhead_ms_per_pos",
            "heuristic_overhead_percent", "ordering_calls_per_pos",
            "minimax_agreement_rate", "best_move_correct_rate",
        ])
        for dkey, dval in results["core_search_benchmark"].items():
            depth = dval["depth"]
            for akey, am in dval["algorithms"].items():
                w.writerow([
                    depth, akey, am["mean_expanded_nodes"], am["mean_visited_nodes"],
                    am["mean_evaluated_nodes"], am["mean_cutoffs"],
                    am["median_time_per_position_ms"], am["heuristic_overhead_ms_per_pos"],
                    am["heuristic_overhead_percent"], am["ordering_calls_per_pos"],
                    am["minimax_agreement_rate"], am["best_move_correct_rate"],
                ])
    csv_files.append(p1.relative_to(REPO_DIR).as_posix())

    # CSV 2: GA ve diğerleri arasındaki göreli iyileşme/gerilemeler
    p2 = OUTPUT_DIR / "benchmark_ga_vs_all_comparisons.csv"
    with p2.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "depth", "compared_against", "expanded_reduction_pct", "visited_reduction_pct",
            "evaluated_reduction_pct", "cutoffs_change_pct", "time_reduction_pct", "speedup_ratio",
        ])
        for dval in results["core_search_benchmark"].values():
            depth = dval["depth"]
            for other, cm in dval["ga_vs_all"].items():
                w.writerow([
                    depth, other, cm["expanded_reduction_percent"], cm["visited_reduction_percent"],
                    cm["evaluated_reduction_percent"], cm["cutoffs_change_percent"],
                    cm["time_reduction_percent"], cm["speedup_ratio"],
                ])
    csv_files.append(p2.relative_to(REPO_DIR).as_posix())

    # CSV 3: Pozisyon bazlı GA ve Handcrafted karşılaştırması
    p3 = OUTPUT_DIR / "benchmark_per_position_ga_vs_handcrafted.csv"
    with p3.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(per_pos_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(per_pos_rows)
    csv_files.append(p3.relative_to(REPO_DIR).as_posix())

    # CSV 4: Ulaşılabilir Derinlik (10 ms)
    p4 = OUTPUT_DIR / "benchmark_achievable_depth_10ms.csv"
    with p4.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "algorithm", "mean_depth", "median_depth", "min_depth", "max_depth",
            "pct_d3_plus", "pct_d4_plus", "pct_d5_plus",
        ])
        for akey, am in results["achievable_depth_10ms"]["algorithms"].items():
            w.writerow([
                akey, am["mean_depth"], am["median_depth"], am["min_depth"], am["max_depth"],
                am["pct_reaching_d3_plus"], am["pct_reaching_d4_plus"], am["pct_reaching_d5_plus"],
            ])
    csv_files.append(p4.relative_to(REPO_DIR).as_posix())

    # CSV 5: Kazanma Oranı (eşleşme başına 80 oyun)
    p5 = OUTPUT_DIR / "benchmark_win_rate_80games.csv"
    with p5.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "opponent", "depth", "total_games", "ga_wins", "draws", "opponent_wins",
            "ga_win_rate_pct", "ga_score_rate_pct", "avg_game_length_plies",
            "ga_mean_expanded_per_move", "opponent_mean_expanded_per_move", "in_game_expanded_reduction_pct",
        ])
        for okey, om in results["win_rate_tournament"]["pairings"].items():
            w.writerow([
                okey, om["depth"], om["total_games"], om["ga_wins"], om["draws"], om["opponent_wins"],
                om["ga_win_rate_percent"], om["ga_score_rate_percent"], om["avg_game_length_plies"],
                om["ga_mean_expanded_per_move"], om["opponent_mean_expanded_per_move"],
                om["in_game_expanded_reduction_percent"],
            ])
    csv_files.append(p5.relative_to(REPO_DIR).as_posix())

    return csv_files


def generate_plots(results: dict[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_files: list[str] = []
    algo_order = ["minimax", "alphabeta_default", "random_ordering", "handcrafted_default", "ga_d2"]
    algo_labels = ["Minimax", "Default\nAB", "Random\nOrder", "Handcrafted\n(DEFAULT)", "GA\n(D2)"]
    colors = ["#72B7B2", "#E45756", "#F58518", "#4C78A8", "#54A24B"]

    # Grafik 1: Derinlik 3 ve Derinlik 4 boyunca 2x2 Düğüm, Süre ve Ek Yük
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    x = list(range(len(algo_order)))
    w = 0.36
    d3 = results["core_search_benchmark"]["depth_3"]["algorithms"]
    d4 = results["core_search_benchmark"]["depth_4"]["algorithms"]

    # (0,0) Genişletilen Düğümler (Minimax çok daha büyük olduğu için logaritmik ölçek)
    e3 = [d3[a]["mean_expanded_nodes"] for a in algo_order]
    e4 = [d4[a]["mean_expanded_nodes"] for a in algo_order]
    b1 = axes[0, 0].bar([i - w / 2 for i in x], e3, w, label="Depth 3", color="#4C78A8")
    b2 = axes[0, 0].bar([i + w / 2 for i in x], e4, w, label="Depth 4", color="#54A24B")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(algo_labels, fontsize=8.5)
    axes[0, 0].set_ylabel("Mean Expanded Nodes (Log Scale)")
    axes[0, 0].set_title("Mean Expanded Nodes (60 Independent Positions)")
    axes[0, 0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0, 0].legend(fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, h * 1.08, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    # (0,1) Yakınlaştırılmış Genişletilen Düğümler (yalnızca Alpha-Beta türevleri, doğrusal ölçek)
    ab_order = ["alphabeta_default", "random_ordering", "handcrafted_default", "ga_d2"]
    ab_labels = ["Default AB", "Random", "Handcrafted", "GA (D2)"]
    xa = list(range(len(ab_order)))
    ae3 = [d3[a]["mean_expanded_nodes"] for a in ab_order]
    ae4 = [d4[a]["mean_expanded_nodes"] for a in ab_order]
    zb1 = axes[0, 1].bar([i - w / 2 for i in xa], ae3, w, label="Depth 3", color="#4C78A8")
    zb2 = axes[0, 1].bar([i + w / 2 for i in xa], ae4, w, label="Depth 4", color="#54A24B")
    axes[0, 1].set_xticks(xa)
    axes[0, 1].set_xticklabels(ab_labels, fontsize=8.5)
    axes[0, 1].set_ylabel("Mean Expanded Nodes (Linear)")
    axes[0, 1].set_title("Alpha-Beta Variants Zoom: Expanded Nodes")
    axes[0, 1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0, 1].legend(fontsize=8.5)
    for bars in (zb1, zb2):
        for bar in bars:
            h = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    # (1,0) Adil Medyan Çalışma Süresi (ms/pozisyon)
    t3 = [d3[a]["median_time_per_position_ms"] for a in algo_order]
    t4 = [d4[a]["median_time_per_position_ms"] for a in algo_order]
    tb1 = axes[1, 0].bar([i - w / 2 for i in x], t3, w, label="Depth 3", color="#F58518")
    tb2 = axes[1, 0].bar([i + w / 2 for i in x], t4, w, label="Depth 4", color="#E45756")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(algo_labels, fontsize=8.5)
    axes[1, 0].set_ylabel("Fair Median Time / Position (ms, Log)")
    axes[1, 0].set_title("Execution Time (Interleaved Warm-up Median)")
    axes[1, 0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1, 0].legend(fontsize=8.5)
    for bars in (tb1, tb2):
        for bar in bars:
            h = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width() / 2, h * 1.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    # (1,1) Sezgisel Ek Yük (toplam arama süresinin yüzdesi)
    o3 = [d3[a]["heuristic_overhead_percent"] for a in algo_order]
    o4 = [d4[a]["heuristic_overhead_percent"] for a in algo_order]
    ob1 = axes[1, 1].bar([i - w / 2 for i in x], o3, w, label="Depth 3", color="#B279A2")
    ob2 = axes[1, 1].bar([i + w / 2 for i in x], o4, w, label="Depth 4", color="#72B7B2")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(algo_labels, fontsize=8.5)
    axes[1, 1].set_ylabel("Move Ordering Overhead (% of Search Time)")
    axes[1, 1].set_title("Heuristic Move-Ordering Overhead")
    axes[1, 1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1, 1].legend(fontsize=8.5)
    for bars in (ob1, ob2):
        for bar in bars:
            h = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("EvoSearch AI – Comprehensive Benchmark: Search Efficiency & Overhead", fontsize=13)
    fig.tight_layout()
    f1 = OUTPUT_DIR / "benchmark_nodes_and_time.png"
    fig.savefig(f1, dpi=150)
    plt.close(fig)
    plot_files.append(f1.relative_to(REPO_DIR).as_posix())

    # Grafik 2: Pozisyon Bazlı GA ve Handcrafted Dökümü (Genel + Aşama Bazlı)
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))
    groups = ["All (60)", "Early (20)", "Midgame (20)", "Late (20)"]
    xg = list(range(len(groups)))
    wb = 0.26
    for ax_idx, depth in enumerate(DEPTHS):
        bk = results["core_search_benchmark"][f"depth_{depth}"]["ga_vs_handcrafted_per_position"]
        imp = [bk["improved_count"], bk["by_phase"]["early"]["improved"], bk["by_phase"]["midgame"]["improved"], bk["by_phase"]["late"]["improved"]]
        eq = [bk["equal_count"], bk["by_phase"]["early"]["equal"], bk["by_phase"]["midgame"]["equal"], bk["by_phase"]["late"]["equal"]]
        reg = [bk["regressed_count"], bk["by_phase"]["early"]["regressed"], bk["by_phase"]["midgame"]["regressed"], bk["by_phase"]["late"]["regressed"]]
        ax = axes2[ax_idx]
        p_i = ax.bar([i - wb for i in xg], imp, wb, label="GA Improved", color="#54A24B")
        p_e = ax.bar(xg, eq, wb, label="Equal", color="#BAB0AC")
        p_r = ax.bar([i + wb for i in xg], reg, wb, label="GA Regressed", color="#E45756")
        ax.set_xticks(xg)
        ax.set_xticklabels(groups)
        ax.set_ylabel("Number of Positions")
        ax.set_title(f"Depth {depth}: GA (D2) vs Handcrafted (DEFAULT_WEIGHTS)")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5)
        for bars in (p_i, p_e, p_r):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    fig2.suptitle("Per-Position Expanded Nodes Breakdown: GA (D2) vs Handcrafted", fontsize=12)
    fig2.tight_layout()
    f2 = OUTPUT_DIR / "benchmark_ga_vs_handcrafted_breakdown.png"
    fig2.savefig(f2, dpi=150)
    plt.close(fig2)
    plot_files.append(f2.relative_to(REPO_DIR).as_posix())

    # Grafik 3: Ulaşılabilir Derinlik (10 ms) ve Kazanma Oranı (eşleşme başına 80 oyun)
    fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
    ad = results["achievable_depth_10ms"]["algorithms"]
    mean_d = [ad[a]["mean_depth"] for a in algo_order]
    bd = axes3[0].bar(x, mean_d, color=colors, width=0.55)
    axes3[0].set_xticks(x)
    axes3[0].set_xticklabels(algo_labels, fontsize=8.5)
    axes3[0].set_ylabel("Mean Achievable Depth (Cumulative <= 10ms)")
    axes3[0].set_title("Achievable Depth within 10ms Budget (60 Positions)")
    axes3[0].set_ylim(0, max(mean_d) + 1.0)
    axes3[0].grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bd:
        h = bar.get_height()
        axes3[0].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    wr_pairings = results["win_rate_tournament"]["pairings"]
    opp_keys = ["handcrafted_default", "alphabeta_default", "random_ordering", "minimax"]
    opp_short = ["vs Handcrafted", "vs Default AB", "vs Random", "vs Minimax"]
    xw = list(range(len(opp_keys)))
    wins = [wr_pairings[k]["ga_wins"] for k in opp_keys]
    draws = [wr_pairings[k]["draws"] for k in opp_keys]
    losses = [wr_pairings[k]["opponent_wins"] for k in opp_keys]
    axes3[1].bar(xw, wins, width=0.52, label="GA Wins", color="#54A24B")
    axes3[1].bar(xw, draws, width=0.52, bottom=wins, label="Draws", color="#BAB0AC")
    axes3[1].bar(xw, losses, width=0.52, bottom=[wins[i] + draws[i] for i in xw], label="Opponent Wins", color="#E45756")
    axes3[1].set_xticks(xw)
    axes3[1].set_xticklabels(opp_short, fontsize=8.5)
    axes3[1].set_ylabel("Games (Out of 80 per Pairing, d=4)")
    axes3[1].set_title("GA (D2) Win / Draw / Loss Across 80 Swapped-Role Games")
    axes3[1].set_ylim(0, 102)
    axes3[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes3[1].legend(fontsize=8.5, loc="upper center", ncol=3)
    for i in xw:
        sr = wr_pairings[opp_keys[i]]["ga_score_rate_percent"]
        axes3[1].text(i, 82, f"Score: {sr:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig3.suptitle("EvoSearch AI – Depth Budget (10ms) & Match Win Rate (Depth 4)", fontsize=12)
    fig3.tight_layout()
    f3 = OUTPUT_DIR / "benchmark_depth_and_winrate.png"
    fig3.savefig(f3, dpi=150)
    plt.close(fig3)
    plot_files.append(f3.relative_to(REPO_DIR).as_posix())

    return plot_files


def main() -> None:
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ga_weights = load_weights(GA_WEIGHTS_PATH)

    report: dict[str, Any] = {
        "status": "IN_PROGRESS",
        "seeds": list(SEEDS),
        "depths": list(DEPTHS),
        "timing_repeats": TIMING_REPEATS,
        "default_weights": list(DEFAULT_WEIGHTS.to_vector()),
        "ga_weights_source": GA_WEIGHTS_PATH.relative_to(REPO_DIR).as_posix(),
        "ga_weights": list(ga_weights.to_vector()),
    }
    _flush_json(report)

    print("Step 1/4: Generating 60 independent benchmark positions (20 Early, 20 Midgame, 20 Late)...")
    positions, ds_meta = build_benchmark_positions()
    report["dataset"] = ds_meta
    _flush_json(report)

    print("Step 2/4: Running 5-algorithm search benchmark at Depth 3 and Depth 4...")
    core_report, per_pos_rows = run_core_search_benchmark(positions, ga_weights)
    report["core_search_benchmark"] = core_report
    _flush_json(report)

    print("Step 3/4: Measuring Achievable Depth under unified 10ms budget...")
    depth_report = run_achievable_depth_benchmark(positions, ga_weights)
    report["achievable_depth_10ms"] = depth_report
    _flush_json(report)

    print("Step 4/4: Running Win Rate tournament (80 games per pairing, 320 games total at depth=4)...")
    wr_report = run_win_rate_tournament(ga_weights)
    report["win_rate_tournament"] = wr_report
    _flush_json(report)

    print("Exporting CSVs and Matplotlib plots...")
    report["csv_files"] = export_csvs(report, per_pos_rows)
    report["plot_files"] = generate_plots(report)
    report["total_benchmark_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    report["status"] = "COMPLETED"
    _flush_json(report)
    print(f"BENCHMARK COMPLETED in {report['total_benchmark_elapsed_sec']}s -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
