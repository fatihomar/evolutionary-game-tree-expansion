"""Adım 7 çoklu-seed GA eğitim tekrarlama modülü için hızlı birim testleri."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.experiments.training import (
    GENERATION_HISTORY_FIELDNAMES,
    SEED_SUMMARY_FIELDNAMES,
    build_d2_ga_config,
    run_multi_seed_training_replication,
)
from src.ga import load_dataset


def test_build_d2_ga_config_matches_documented_hyperparameters() -> None:
    cfg = build_d2_ga_config(seed=101)
    assert cfg.population_size == 20
    assert cfg.generations == 20
    assert cfg.search_depth == 3
    assert cfg.crossover_rate == 0.8
    assert cfg.mutation_rate == 0.25
    assert cfg.mutation_scale == 0.15
    assert cfg.tournament_size == 3
    assert cfg.elitism_count == 2
    assert cfg.derived_ratio == 0.4
    assert cfg.perturbation_scale == 0.15
    assert cfg.use_visited_tiebreak is True
    assert cfg.reference_algorithm == "auto"
    assert cfg.verify_best_move_training is False
    assert cfg.verify_best_move_final is True
    assert cfg.seed == 101


def test_tiny_training_replication_writes_logs_and_rejects_test_split(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ds = load_dataset(repo_root / "artifacts" / "member3_ga" / "dataset_8d_60_30_45.json")
    tiny_cfg = replace(
        build_d2_ga_config(seed=101),
        population_size=4,
        generations=1,
        search_depth=2,
        tournament_size=2,
        elitism_count=1,
    )

    # Test pozisyonlarını açıkça reddeder
    with pytest.raises(ValueError, match="forbidden"):
        run_multi_seed_training_replication(
            output_dir=tmp_path,
            run_id="bad_test_split",
            seeds=(101,),
            base_config=tiny_cfg,
            train_positions_override=ds.test[:2],
            val_positions_override=ds.validation[:2],
            verbose=False,
        )

    # Küçük train/val dilimleri üzerinde temiz biçimde çalışır; CSV, JSON ve metadata yazar
    meta = run_multi_seed_training_replication(
        output_dir=tmp_path,
        run_id="tiny_train_ok",
        seeds=(101, 202),
        base_config=tiny_cfg,
        train_positions_override=ds.train[:2],
        val_positions_override=ds.validation[:2],
        verbose=False,
    )
    assert meta["status"] == "COMPLETED"
    assert meta["training_dataset"]["test_positions_used"] == 0
    assert meta["verification"]["actual_generation_rows"] == 4  # 2 seed * (1 + 1) nesil
    assert meta["verification"]["actual_seed_rows"] == 2
    assert meta["seed_101_reproducibility"] is not None

    with (tmp_path / "tiny_train_ok" / "generation_history.csv").open(encoding="utf-8") as f:
        gen_rows = list(csv.DictReader(f))
    with (tmp_path / "tiny_train_ok" / "seed_summaries.csv").open(encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    weights_data = json.loads((tmp_path / "tiny_train_ok" / "trained_weights.json").read_text(encoding="utf-8"))

    assert len(gen_rows) == 4
    assert tuple(gen_rows[0].keys()) == GENERATION_HISTORY_FIELDNAMES
    assert len(sum_rows) == 2
    assert tuple(sum_rows[0].keys()) == SEED_SUMMARY_FIELDNAMES
    assert set(weights_data["models_by_seed"].keys()) == {"101", "202"}

    # Mevcut run_id üzerine yazmayı reddeder
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_multi_seed_training_replication(
            output_dir=tmp_path,
            run_id="tiny_train_ok",
            seeds=(101,),
            base_config=tiny_cfg,
            train_positions_override=ds.train[:2],
            val_positions_override=ds.validation[:2],
            verbose=False,
        )
