"""Adım 6 CLI toplu çalıştırıcısı, CSV şeması, tekrarlanabilirlik ve güvenlik için birim testleri."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.experiments.runner import (
    CORRECTNESS_FIELDNAMES,
    OVERHEAD_FIELDNAMES,
    ROW_FIELDNAMES,
    main,
    run_fixed_depth_experiment,
)


def test_smoke_run_writes_expected_rows_metadata_and_reproduces_deterministically(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_dataset = repo_root / "results" / "datasets" / "dev_positions_6.json"

    meta1 = run_fixed_depth_experiment(
        dataset_path=dev_dataset,
        output_dir=tmp_path,
        depths=(2, 3),
        random_seeds=(7001, 7002),
        repeats=2,
        run_id="smoke_a",
        mode="smoke",
        max_positions=3,
        measure_overhead=True,
    )
    meta2 = run_fixed_depth_experiment(
        dataset_path=dev_dataset,
        output_dir=tmp_path,
        depths=(2, 3),
        random_seeds=(7001, 7002),
        repeats=2,
        run_id="smoke_b",
        mode="smoke",
        max_positions=3,
        measure_overhead=False,
    )

    # 3 pozisyon * 2 derinlik * (5 deterministik + 2 rastgele seed = 7 çalıştırıcı) * 2 tekrar = 84 satır
    assert meta1["status"] == "COMPLETED"
    assert meta1["verification"]["expected_raw_rows"] == 84
    assert meta1["verification"]["actual_raw_rows"] == 84
    assert meta1["verification"]["unique_keys_verified"] is True
    assert meta1["verification"]["all_scores_match_minimax"] is True
    assert meta1["verification"]["all_moves_legal_and_optimal"] is True

    raw1_path = tmp_path / "smoke_a" / "raw_runs.csv"
    raw2_path = tmp_path / "smoke_b" / "raw_runs.csv"
    corr1_path = tmp_path / "smoke_a" / "correctness_checks.csv"
    ov1_path = tmp_path / "smoke_a" / "ordering_overhead_estimate.csv"

    with raw1_path.open(encoding="utf-8") as f:
        rows1 = list(csv.DictReader(f))
    with raw2_path.open(encoding="utf-8") as f:
        rows2 = list(csv.DictReader(f))
    with corr1_path.open(encoding="utf-8") as f:
        corr_rows = list(csv.DictReader(f))
    with ov1_path.open(encoding="utf-8") as f:
        ov_rows = list(csv.DictReader(f))

    assert len(rows1) == 84
    assert len(rows2) == 84
    assert tuple(rows1[0].keys()) == ROW_FIELDNAMES
    assert tuple(corr_rows[0].keys()) == CORRECTNESS_FIELDNAMES
    assert tuple(ov_rows[0].keys()) == OVERHEAD_FIELDNAMES
    # 3 pozisyon * 2 derinlik * 7 çalıştırıcı = 42 doğrulama satırı
    assert len(corr_rows) == 42
    # 2 derinlik * 7 çalıştırıcı = 14 ek yük (overhead) tanılama satırı
    assert len(ov_rows) == 14

    # Birimleri ve smoke_a ile smoke_b arasındaki birebir deterministik tekrarlanabilirliği kontrol et (run_id ve elapsed_ms hariç)
    def _det_map(rows: list[dict[str, str]]) -> dict[tuple[str, ...], tuple[str, ...]]:
        out: dict[tuple[str, ...], tuple[str, ...]] = {}
        for r in rows:
            key = (r["position_id"], r["algorithm"], r["depth"], r["ordering_seed"], r["training_seed"], r["repeat"])
            val = (
                r["best_move"],
                r["best_score"],
                r["visited_nodes"],
                r["evaluated_nodes"],
                r["expanded_nodes"],
                r["cutoffs"],
            )
            assert int(r["expanded_nodes"]) == int(r["visited_nodes"]) - int(r["evaluated_nodes"])
            assert float(r["elapsed_ms"]) >= 0.0
            out[key] = val
        return out

    assert _det_map(rows1) == _det_map(rows2)
    assert meta2["outputs"]["ordering_overhead_estimate_csv"] is None


def test_runner_refuses_to_overwrite_existing_run_dir(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_dataset = repo_root / "results" / "datasets" / "dev_positions_6.json"

    main(
        [
            "--mode",
            "smoke",
            "--dataset",
            str(dev_dataset),
            "--max-positions",
            "1",
            "--depths",
            "2",
            "--random-seeds",
            "7001",
            "--repeats",
            "1",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "fixed_id",
            "--skip-overhead",
        ]
    )
    meta = json.loads((tmp_path / "fixed_id" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "COMPLETED"
    assert meta["verification"]["actual_raw_rows"] == 6

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        main(
            [
                "--mode",
                "smoke",
                "--dataset",
                str(dev_dataset),
                "--max-positions",
                "1",
                "--depths",
                "2",
                "--random-seeds",
                "7001",
                "--repeats",
                "1",
                "--output-dir",
                str(tmp_path),
                "--run-id",
                "fixed_id",
                "--skip-overhead",
            ]
        )


def test_multiseed_ga_evaluation_runs_separately_and_verifies_equivalence(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_dataset = repo_root / "results" / "datasets" / "dev_positions_6.json"
    fake_weights = tmp_path / "trained_weights.json"
    fake_weights.write_text(
        json.dumps(
            {
                "models_by_seed": {
                    "101": {
                        "training_seed": 101,
                        "weights_vector": [17195.59, 4688.04, 41.47, 156.91, 19.18, 104.46, -2406.46],
                    },
                    "202": {
                        "training_seed": 202,
                        "weights_vector": [10000.0, 5000.0, 10.0, 80.0, 15.0, 25.0, -500.0],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    main(
        [
            "--mode",
            "multiseed_ga",
            "--dataset",
            str(dev_dataset),
            "--weights-json",
            str(fake_weights),
            "--max-positions",
            "2",
            "--depths",
            "2",
            "--repeats",
            "2",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "ms_check",
        ]
    )
    meta = json.loads((tmp_path / "ms_check" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "COMPLETED"
    assert meta["verification"]["actual_raw_rows"] == 8  # 2 poz * 1 derinlik * 2 model * 2 tekrar
    assert meta["verification"]["all_scores_match_minimax"] is True
    assert meta["verification"]["all_moves_legal_and_optimal"] is True
    assert meta["environment"]["experiments_code_sha256"] is not None
