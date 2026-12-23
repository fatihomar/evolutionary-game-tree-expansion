# EvoSearch AI – Evolutionary Optimization of Game Tree Search

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Project Motivation](#2-project-motivation)
- [3. How It Works](#3-how-it-works)
- [4. Core Algorithms](#4-core-algorithms)
- [5. Genetic Algorithm Optimization](#5-genetic-algorithm-optimization)
- [6. System Architecture](#6-system-architecture)
- [7. Connect Four Environment](#7-connect-four-environment)
- [8. Technologies Used](#8-technologies-used)
- [9. Project Structure](#9-project-structure)
- [10. Getting Started (Installation, Tests & Experiments)](#10-getting-started-installation-tests--experiments)
- [11. Experimental Results, Key Findings & Limitations](#11-experimental-results-key-findings--limitations)
- [12. Team Members](#12-team-members)
- [13. Project Scope](#13-project-scope)
- [14. Documentation](#14-documentation)

---

## 1. Project Overview

**EvoSearch AI** is a university software engineering and artificial intelligence project that explores how evolutionary optimization can improve the efficiency of classical game-tree search algorithms.

Using **Connect Four** as its experimental environment, the project brings together:

- **Minimax Search**
- **Alpha-Beta Pruning**
- **Move Ordering**
- **Genetic Algorithm-based Optimization**

The central objective is to investigate whether a Genetic Algorithm can discover effective Move Ordering weights that allow Alpha-Beta Pruning to explore fewer game states while strictly preserving search correctness. Rather than replacing classical search with neural networks, the project focuses on making classical adversarial search more efficient and measurable.

---

## 2. Project Motivation

In two-player turn-based games, the number of reachable game states grows exponentially with search depth. Exploring every branch exhaustively with Minimax quickly becomes computationally expensive, limiting how far ahead an agent can look within practical time constraints.

**Alpha-Beta Pruning** addresses this problem by eliminating branches that cannot affect the final optimal decision. However, its efficiency depends heavily on **the order in which candidate moves are explored**:

- Examining weak moves first delays bound tightening and causes Alpha-Beta to inspect nearly as many nodes as Minimax.
- Examining strong moves first tightens the Alpha and Beta bounds early, pruning large portions of the search tree.

This motivates the project's primary research question:

> **Can evolutionary optimization discover better Move Ordering strategies and improve Alpha-Beta Pruning efficiency?**

---

## 3. How It Works

The system operates as a layered decision-making and evaluation pipeline:

1. **Game Environment:** The Connect Four Game Engine maintains the `6 × 7` board, enforces gravity and turn rules, generates legal moves, and detects wins or draws.
2. **Move Generation and Evaluation:** At any board position, the search engine generates legal candidate columns and evaluates non-terminal leaf states using a static heuristic evaluation function.
3. **Baseline Search (Minimax):** Minimax explores the game tree to a specified depth and serves as the reference baseline for optimal score verification.
4. **Branch Pruning (Alpha-Beta Pruning):** Alpha-Beta Pruning searches the same game tree while maintaining upper and lower bounds to skip branches that cannot improve the outcome.
5. **Move Prioritization (Move Ordering):** Before expanding child nodes, Move Ordering sorts legal moves so promising tactical and positional moves are examined first.
6. **Evolutionary Weight Optimization (Genetic Algorithm):** A Real-Coded Genetic Algorithm (`src/ga/`) evolves the 7 numerical weights used by feature-based Move Ordering to reduce search effort.
7. **Experimental Comparison:** Controlled evaluation (`src/experiments/`) compares search configurations across shared unseen board positions, search depths, a unified time budget, and a fair tournament using objective efficiency, correctness, and statistical metrics.

---

## 4. Core Algorithms

### 4.1 Minimax Search

**Minimax** (`src/search/minimax.py`) is an adversarial search algorithm designed for two-player zero-sum games:

- **Maximizing and Minimizing Players:** The player initiating the search acts as the *Maximizing Player* (seeking the highest score from the root player's perspective), while the opponent acts as the *Minimizing Player* (seeking the lowest score).
- **Search Depth:** Because searching to the end of a full Connect Four game is prohibitive from early positions, search is bounded by a positive integer `depth`.
- **Heuristic Evaluation Function:** When the search reaches `depth == 0` at a non-terminal state, a static heuristic function (`src/search/evaluator.py`) evaluates the board using center-column control and all 69 four-cell windows, while terminal states use depth-adjusted win/loss scores and `0` for draws.
- **Baseline Role:** Minimax serves as the reference implementation against which Alpha-Beta Pruning and Move Ordering strategies are verified for correctness and compared for efficiency.

### 4.2 Alpha-Beta Pruning

**Alpha-Beta Pruning** (`src/search/alphabeta.py`) optimizes Minimax by tracking two bounds throughout recursive traversal:

- **Alpha (`α`):** The best (highest) score the Maximizing Player is already guaranteed along the current path.
- **Beta (`β`):** The best (lowest) score the Minimizing Player is already guaranteed along the current path.

Whenever `α >= β` holds at a node, the remaining unvisited sibling branches cannot influence the parent's choice and are immediately pruned (recorded in `cutoffs` whenever at least one sibling branch is skipped). Under identical search depth, evaluation function, and starting conditions, Alpha-Beta Pruning preserves the exact same optimal search value (`best_score`) as Minimax.

### 4.3 Move Ordering

Move Ordering (`src/search/move_ordering.py`) determines the sequence in which legal moves are explored inside Alpha-Beta Pruning, directly impacting how early `α >= β` cutoffs occur. The project implements two deterministic ordering strategies:

#### Center-First Ordering

A lightweight static baseline that orders candidate columns by proximity to the center column (`col = 3`):

```python
[3, 2, 4, 1, 5, 0, 6]
```

#### Weighted Feature-Based Ordering

A parameterized strategy that computes a linear ordering score for each legal move from the active player's perspective using **seven local features** in a fixed order:

| Index | Feature | Description |
| :---: | :--- | :--- |
| 1 | `immediate_win` | Indicates whether placing a disc in the candidate column immediately wins the game for the active player. |
| 2 | `immediate_block` | Indicates whether the candidate move blocks an immediate winning move by the opponent. |
| 3 | `center_proximity` | Measures closeness to the center column (`3 - abs(col - 3)`), favoring central control. |
| 4 | `open_three_created` | Counts new open three-in-a-row threats created directly by placing a disc at the candidate cell. |
| 5 | `open_two_created` | Counts new open two-in-a-row patterns formed directly by placing a disc at the candidate cell. |
| 6 | `opponent_two_blocked` | Counts open opponent two-in-a-row windows directly interrupted by the candidate move. |
| 7 | `gives_opponent_win_above` | Indicates whether placing a disc enables an immediate winning move for the opponent in the cell directly above. |

For each legal move, the weighted strategy computes the dot product of its seven feature values and a corresponding seven-element weight vector (`MoveOrderingWeights`), then sorts legal moves in descending score order using stable sorting.

Move Ordering changes **only the order of exploration**, not the search objective itself. **Search Equivalence** tests verify that Alpha-Beta with Move Ordering produces the exact same optimal `best_score` as Minimax and raw Alpha-Beta under identical conditions.

---

## 5. Genetic Algorithm Optimization

The **Genetic Algorithm (GA)** component (`src/ga/`) serves as the evolutionary optimization layer connected to weighted Move Ordering:

- **Chromosome Representation:** Each individual chromosome encodes a 7-element real-valued weight vector corresponding directly to the seven Move Ordering features (`MoveOrderingWeights.from_vector()`).
- **Population Initialization:** A diverse hybrid initial population of candidate weight vectors is generated within gene-specific numeric bounds (`DEFAULT_WEIGHTS`, perturbed variants, and uniform random exploration).
- **Fitness Evaluation:** Each chromosome is converted into a `MoveOrderer` and evaluated inside Alpha-Beta Pruning across standardized Connect Four positions to minimize mean expanded nodes while strictly checking Minimax equivalence.
- **Selection:** Higher-fitness chromosomes are selected via tournament selection as parents for the next generation.
- **Crossover:** Parent weight vectors are recombined via arithmetic crossover to produce offspring inheriting effective weight combinations.
- **Mutation:** Gene-specific Gaussian perturbations are applied to maintain diversity and avoid premature convergence.
- **Generation-Based Optimization:** The evolutionary cycle repeats over multiple generations with elitism to search for weights that improve pruning efficiency.

> Note: The Genetic Algorithm module (`src/ga/`, Stage 8) and the frozen `D2 (seed=101)` weight vector (`artifacts/member3_ga/ga_final_weights.json`) are implemented and evaluated independently in Stage 9 (`src/experiments/`, `docs/experimental_evaluation.md`).

---

## 6. System Architecture

The system is organized into four modular components with strict unidirectional dependencies:

- **Game Engine (`src/game/`):** Encapsulates Connect Four state representation, gravity, rules, move application/undo, cloning, and win/draw detection. Has zero dependencies on upper layers.
- **Search Engine (`src/search/`):** Implements heuristic evaluation, Minimax, Fail-Soft Alpha-Beta Pruning, Move Ordering, and search instrumentation (`SearchStats`, `SearchResult`). Interacts exclusively with the public `ConnectFourGame` API.
- **Evolutionary AI (`src/ga/`):** Evolves 7-weight chromosomes and passes them to the search engine's Move Ordering interface to evaluate fitness.
- **Evaluation, Integration & Interactive UI (`src/experiments/`, `src/ui/`, `frontend/`):** Executes controlled comparative benchmarks across search configurations, collects metrics, generates statistical summaries/visualizations, and provides the local offline-ready Turkish Web UI (`Oyun`, `Karşılaştırma`, `Sonuçlar`) powered by FastAPI + React.

```mermaid
flowchart LR
    GE["Game Engine\n(Connect Four Rules, Board,\nMake/Undo, Win/Draw)"]
    SE["Search Engine\n(Minimax, Alpha-Beta,\nEvaluator, Move Ordering)"]
    GA["Evolutionary AI\n(Genetic Algorithm,\n7-Weight Chromosomes)"]
    EV["Evaluation & Integration\n(Benchmarks, Metrics,\nAnalysis & Visualization)"]

    SE -->|"Uses public game API\n(make_move, undo_move, legal moves)"| GE
    GA -->|"Supplies 7-feature\nMoveOrderingWeights"| SE
    SE -->|"Returns SearchStats\n(visited_nodes, cutoffs, time)"| GA
    EV -->|"Clones test positions"| GE
    EV -->|"Compares search configs"| SE
    EV -->|"Tracks GA optimization"| GA
```

---

## 7. Connect Four Environment

| Property | Value |
| :--- | :--- |
| **Board Size** | 6 × 7 |
| **Number of Players** | 2 |
| **Winning Condition** | Four connected discs |
| **Directions** | Horizontal, Vertical, Diagonal |
| **Maximum Moves** | 42 |

### Game Engine Responsibilities

- **Board Representation:** Pure Python `6 × 7` 2D list (`row = 0` top, `row = 5` bottom, columns `0..6` left-to-right) with per-column height tracking.
- **Legal Move Generation:** Deterministically returns all non-full columns in ascending order (`0..6`), or an empty list once the game ends.
- **Disc Placement:** Applies gravity so each disc lands in the lowest unoccupied row of the chosen column, enforcing strict validation and custom domain exceptions (`InvalidColumnError`, `ColumnFullError`, `GameOverError`).
- **Move Undo Operations:** Reverts the topmost disc in the last played column and restores all game-state fields (`current_player`, `status`, `winner`, `move_history`) for safe tree-search backtracking.
- **Win Detection:** Performs localized 4-axis win checks around the last placed disc (skipping checks before move 7, when a win is mathematically impossible).
- **Draw Detection:** Declares a draw only when all 42 cells are filled without a winner, ensuring win detection takes precedence on move 42.
- **Game-State Management:** Tracks turn alternation, terminal lock, reset capability, and independent deep copying via `clone()`.

---

## 8. Technologies Used

Based on the repository configuration (`requirements.txt`, `pytest.ini`, and Git setup):

| Technology | Role in the Project |
| :--- | :--- |
| **Python** | Primary implementation language for the game engine, search algorithms, evolutionary optimization, and evaluation modules. |
| **Pytest** | Automated unit, equivalence, and integration testing framework (`pytest.ini`). |
| **NumPy** | Numerical computation and paired bootstrap resampling for experimental analysis. |
| **Pandas** | Tabular data organization and statistical aggregation in `src/experiments/analysis.py`. |
| **Matplotlib** | Charting and visualization for benchmark comparisons and GA convergence plots in `src/experiments/plots.py`. |
| **Git** | Distributed version control and feature-branch workflow. |
| **GitHub** | Repository hosting, pull requests, and peer code reviews. |

---

## 9. Project Structure

The repository is organized into modular layers with unidirectional dependencies:

```text
evolutionary-game-tree-expansion/
├── artifacts/
│   └── member3_ga/                 # Frozen GA weights (D2, seed=101), Stage 8 datasets & demo log
├── docs/                           # Turkish academic stage documentation
│   ├── requirements_analysis.md
│   ├── architecture_design.md
│   ├── game_engine.md
│   ├── genetic_algorithm.md
│   └── experimental_evaluation.md  # Stage 9 full experimental evaluation report
├── frontend/                       # [Member 4] Stage 10 React + Vite + TypeScript + Tailwind local Web UI
├── results/                        # Frozen Stage 9 datasets, raw CSVs, analysis tables & figures
│   ├── datasets/                   # test_positions_60.json, dev_positions_6.json, manifest
│   ├── training/                   # 10-seed D2 GA convergence history & trained weights
│   ├── runs/                       # Fixed-depth, 10-seed GA, 10 ms depth budget & 400-game tournament
│   └── analysis/                   # Offline Bootstrap CSV tables, JSON report & 5 Turkish PNG plots
├── scripts/
│   ├── member3_ga/                 # Interactive CLI demo and Stage 8 benchmark script
│   └── start_ui.ps1                # One-command local Windows launcher for the built Stage 10 Web UI
├── src/
│   ├── __init__.py
│   ├── game/                       # [Member 1] Connect Four board, rules, make/undo, clone
│   ├── search/                     # [Member 2] Minimax, Alpha-Beta, evaluator, move ordering, stats
│   ├── ga/                         # [Member 3] Real-coded GA chromosome, operators, fitness, positions
│   ├── experiments/                # [Member 4] Independent datasets, runner, training, depth budget, tournament, analysis, plots
│   └── ui/                         # [Member 4] Stateless FastAPI layer (/api/state, /api/ai-move, /api/compare, /api/results)
├── tests/
│   ├── game/                       # Game engine unit & edge-case tests (59)
│   ├── search/                     # Search & equivalence tests (116)
│   ├── ga/                         # Genetic algorithm tests (67)
│   ├── experiments/                # Experimental evaluation, correctness & analysis tests (31)
│   ├── integration/                # End-to-end Stage 9 pipeline integration test (1)
│   └── ui/                         # Stage 10 FastAPI validation, comparison, results & SPA tests (36)
├── .gitignore
├── pytest.ini
├── README.md
├── requirements.txt
└── requirements-ui.txt             # Optional Stage 10 Web UI Python dependencies (FastAPI, Uvicorn, httpx)
```

---

## 10. Getting Started (Installation, Tests & Experiments)

### Prerequisites

- Python `3.11+` (Stage 8 and Stage 9 experiments were verified on `Python 3.11.9`).
- Git.
- Visual Studio Code or another Python-compatible editor.

### Installation

```bash
git clone https://github.com/fatihomar/evolutionary-game-tree-expansion.git
cd evolutionary-game-tree-expansion
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running Tests

Run the full automated Python suite (`310` tests: `274` core engine/search/GA/experiments + `36` Stage 10 UI API tests):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Frontend typecheck & production build:

```powershell
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

### Running the Interactive Web UI (Stage 10 · Offline-Ready)

The local Web UI (`Oyun`, `Karşılaştırma`, `Sonuçlar`) runs completely offline after first-time installation, bundling Turkish fonts locally with zero external CDN dependencies.

**1. First-Time Setup (Windows PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
npm --prefix frontend install
npm --prefix frontend run build
```

**2. Presentation / Offline Single-Command Launch (serves built UI + FastAPI on `http://127.0.0.1:8000`):**

```powershell
.\scripts\start_ui.ps1
```

*(Or directly without running the script: `.\.venv\Scripts\python.exe -m uvicorn src.ui.app:app --host 127.0.0.1 --port 8000`.)*

**3. Separate Development Mode (Hot Reload on `http://127.0.0.1:5173` with `/api` proxy to `:8000`):**

```powershell
# Terminal 1 — FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn src.ui.app:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Vite React frontend
npm --prefix frontend run dev
```

### Running Experiments

All experimental modules run reproducibly from the repository root without modifying teammate modules:

```powershell
# Safe, bounded smoke run on 3 dev positions (writes to results/smoke/)
.\.venv\Scripts\python.exe -m src.experiments.runner --run-id smoke_check

# Full 6-method fixed-depth benchmark on 60 unseen positions (depths 3 & 4)
.\.venv\Scripts\python.exe -m src.experiments.runner --mode full --run-id full_fixed_depth_repro

# Cumulative 10 ms time-budget achievable depth benchmark
.\.venv\Scripts\python.exe -m src.experiments.depth_budget --mode full --run-id depth_budget_repro

# 400-game fair swapped-role tournament at depth 4 (40 openings x 2 roles x 5 opponents)
.\.venv\Scripts\python.exe -m src.experiments.tournament --mode full --run-id tournament_repro

# Offline statistical analysis (Bootstrap 95% CIs) & Turkish Matplotlib plots (no search re-run)
.\.venv\Scripts\python.exe -m src.experiments.analysis --analysis-id stage9_analysis_repro
.\.venv\Scripts\python.exe -m src.experiments.plots --analysis-dir results/analysis/stage9_analysis_repro
```

---

## 11. Experimental Results, Key Findings & Limitations

To evaluate search efficiency objectively, Stage 9 compares **six search configurations** under identical unseen board positions, search depths, and static leaf evaluation (`src/search/evaluator.py`):

1. **Minimax** (`minimax_search`, unpruned baseline and value-correctness reference)
2. **Alpha-Beta Pruning** (`move_orderer=None`, raw `0..6` move order)
3. **Alpha-Beta with Random Move Ordering** (local seeded `random.Random` shuffling legal moves across 10 independent ordering seeds `7001..7010`)
4. **Alpha-Beta with Center-First Ordering** (`center_first_orderer`)
5. **Alpha-Beta with Weighted Feature-Based Ordering** (`DEFAULT_WEIGHTS`, handcrafted 7-feature baseline)
6. **Alpha-Beta with Genetic Algorithm-Optimized Weights** (`ga_frozen`, `D2 seed=101` from `artifacts/member3_ga/ga_final_weights.json`, plus a separate 10-seed GA training evaluation `101..1010`)

### Experimental Results (60 Unseen Positions, `dataset_seed=20260`)

All `1,800` primary fixed-depth comparisons and `1,200` multi-seed GA comparisons verified **`100.0%` Minimax `best_score` agreement** (`0` missing, `0` failed) and **`100.0%` legal, optimal moves**. Timing repeats (`5` balanced interleaved passes after warm-up) were collapsed by median per `(position, config)` before cross-position statistics (`n = 60`).

| Depth | Configuration | Mean Expanded Nodes (`95% CI`) | Mean Runtime (`ms`, `95% CI`) | Ordering Overhead *(Est.)* | Minimax Agreement |
| :-: | :--- | :---: | :---: | :---: | :---: |
| **3** | `minimax` | `44.93` `[43.1, 46.8]` | `14.47 ms` `[13.6, 15.4]` | `0.0%` | `100.0%` |
| **3** | `alphabeta_default` | `29.90` `[28.1, 31.6]` | `5.45 ms` `[4.9, 6.0]` | `0.0%` | `100.0%` |
| **3** | `random_ordering` *(10 seeds)* | `28.21` `[26.7, 29.7]` | `5.45 ms` `[4.9, 6.0]` | `1.7%` | `100.0%` |
| **3** | `center_first` | `23.77` `[22.1, 25.4]` | `4.10 ms` `[3.7, 4.5]` | `1.1%` | `100.0%` |
| **3** | `handcrafted` (`DEFAULT`) | `18.18` `[16.9, 19.4]` | `3.82 ms` `[3.4, 4.2]` | `18.0%` | `100.0%` |
| **3** | **`ga_frozen` (`D2, s=101`)** | **`18.12`** `[16.9, 19.3]` | **`3.22 ms`** `[2.9, 3.5]` | `20.3%` | `100.0%` |
| **4** | `minimax` | `282.27` `[266.2, 298.4]` | `82.72 ms` `[77.6, 87.8]` | `0.0%` | `100.0%` |
| **4** | `alphabeta_default` | `134.17` `[122.4, 146.1]` | `21.18 ms` `[19.0, 23.4]` | `0.0%` | `100.0%` |
| **4** | `random_ordering` *(10 seeds)* | `118.23` `[109.7, 126.9]` | `17.66 ms` `[16.1, 19.3]` | `2.2%` | `100.0%` |
| **4** | `center_first` | `89.10` `[79.9, 98.4]` | `10.80 ms` `[9.4, 12.2]` | `1.2%` | `100.0%` |
| **4** | `handcrafted` (`DEFAULT`) | `60.67` `[54.2, 67.3]` | `7.61 ms` `[6.6, 8.7]` | `29.4%` | `100.0%` |
| **4** | **`ga_frozen` (`D2, s=101`)** | **`60.33`** `[54.1, 66.8]` | **`6.71 ms`** `[5.8, 7.6]` | `37.6%` | `100.0%` |

![Fixed-Depth Expanded Nodes and Runtime Comparison](results/analysis/stage9_analysis_v1/plots/fig1_nodes_and_time_by_depth.png)

### Key Findings

*Sign convention for Node Reduction (%):* $\text{Node Reduction (\%)} = 100 \times (1 - \sum \text{expanded}_{\text{GA}} / \sum \text{expanded}_{\text{Ref}})$ — **positive (`+`) means GA expanded fewer nodes than the reference; negative (`-`) means GA expanded more nodes.**

- **Large system-level pruning and ordering gains (Depth 4, stratified paired bootstrap `95% CI`):** `ga_frozen` reduced expanded nodes by **`+78.63%`** (`12.32×` speedup) vs `minimax`, **`+55.03%`** (`3.15×`) vs `alphabeta_default`, **`+48.97%`** (`2.63×`) vs `random_ordering`, and **`+32.29%`** (`1.61×`) vs `center_first`. Despite `~29%–38%` Python feature-extraction overhead, the extra pruning more than pays for the ordering cost at depth 4 (`10.80 ms → 6.71–7.61 ms`).
- **Primary ablation (`ga_frozen` vs `handcrafted`, same 7 features) and separate 10-seed GA summary:**
  - **Frozen model (`ga_frozen`, `D2 seed=101`, `n = 60` paired-position `95% CI`):** **`+0.37%`** node reduction (`95% CI [-2.64%, +3.19%]`) at depth 3 and **`+0.55%`** (`95% CI [-2.40%, +3.62%]`) at depth 4 — both position-sampling CIs span `0%`.
  - **Separate 10-seed GA training evaluation (`101..1010`, `n = 10` training-seed `95% CI` on the fixed 60 test positions):** mean node reduction vs `handcrafted` was **`-0.27% ± 0.45%`** (`95% CI [-0.52%, -0.01%]`, `2/10` seeds better — slightly below `0%`) at depth 3, and **`+0.04% ± 0.43%`** (`95% CI [-0.22%, +0.27%]`, `4/10` seeds better — spanning `0%`) at depth 4.
  - Thus, on unseen positions, GA does **not** demonstrate statistically significant superiority over `DEFAULT_WEIGHTS`; most of the observed efficiency gain comes from Alpha-Beta pruning and the 7 tactical features.
- **10 ms cumulative depth budget (`n = 60`):** Weighted 7-feature ordering achieved **`3.97`** plies (`ga_frozen`, `95% CI [3.68, 4.25]`) and **`4.02`** (`handcrafted`, `[3.73, 4.30]`) compared to **`3.53`** (`center_first`), **`3.10`** (`alphabeta_default`), and **`2.25`** (`minimax`).
- **400-game swapped-role tournament (`d = 4`, `40` openings × `2` roles × `5` opponents):** `ga_frozen` achieved score rates from **`49.38%`** (vs `center_first`, `95% CI [43.12%, 55.62%]`) to **`53.12%`** (vs `handcrafted`, `[48.12%, 58.75%]`, and vs `random_ordering`, `[46.88%, 59.38%]`), and **`52.50%`** (`[46.25%, 58.75%]`) against both `alphabeta_default` and `minimax`. All five paired-opening `95%` CIs span `50%`, indicating **no statistically significant difference from parity (`50%`)** at this sample size (`40` opening pairs per opponent), while noting that finite-sample CIs cannot prove exact equivalence in playing strength and that small match differences arise from tie-breaking among equal-value optimal moves.
- **Offline training vs. online search cost:** Replicating `D2` across 10 independent seeds on the original Stage 8 train/val splits reproduced `seed=101` bit-for-bit (`max_abs_diff = 0.0`) with one-time offline training cost of **`84.76 ± 5.89 s/seed`**. Online search runtime per move using the frozen weights (full Alpha-Beta search including 7-feature ordering, excluding one-time JSON weight loading) averaged **`3.22 ms`** (`d=3`) and **`6.71 ms`** (`d=4`).

### Limitations

- **Generalization gap & possible explanations:** While GA consistently improved fitness on the 60-position training split (`-19.10 → -18.78`) and 30-position validation split (`+4.00% ± 0.71%`), incremental gains over `DEFAULT_WEIGHTS` did not transfer strongly to the 60 unseen test positions. Possible explanations include weight saturation near the ceiling of the linear 7-feature space, mild overfitting to the 60-position training set, and finite test-sample variance; the current experiment does not isolate which single factor dominates.
- **Feature-extraction overhead & OS jitter:** Computing 7 local features in pure Python accounts for `~18%–38%` of search runtime; on individual positions where pruning gains are small, overhead can offset node savings, and small wall-clock differences (`~0.6–0.9 ms`) between `ga_frozen` and `handcrafted` reflect OS/CPU jitter rather than structural speedup.
- **Fixed-depth scope & timeout granularity:** Fixed-depth tests cover depths `3` and `4`, and because `src/search/` has no mid-search timeout hook, the 10 ms iterative-deepening experiment allows the budget-crossing depth call to finish while reporting `overshoot_ms` transparently.
- **Control scope:** `random_ordering` controls for random move order rather than random weight search; no claim is made that GA outperforms alternative hyperparameter optimizers (e.g., grid search or Bayesian optimization).

For complete tables, all five Turkish figures, statistical methods, and reproduction details, see [`docs/experimental_evaluation.md`](docs/experimental_evaluation.md).

---

## 12. Team Members

This project is developed by a team of **four members**:

| Member | Name | Role | Responsibilities |
| :--- | :--- | :--- | :--- |
| **Member 1** | **Fatih** | Game Engine Developer | Connect Four board, game rules, legal moves, game-state management, and engine testing. |
| **Member 2** | **Raha** | Search Algorithms Lead | Minimax, Alpha-Beta Pruning, Move Ordering, and search algorithm testing. |
| **Member 3** | **Rula** | Evolutionary AI Developer | Genetic Algorithm, chromosome representation, fitness evaluation, selection, crossover, mutation, and weight optimization. |
| **Member 4** | **Mohamad** | Evaluation & Integration Lead | System integration, benchmarking, experimental comparisons, performance analysis, and final project presentation. |

### Collaboration Workflow

The team follows a modular development workflow in which each member owns dedicated source and test modules behind clear API contracts. Changes are developed on dedicated Git branches, reviewed via GitHub Pull Requests, and validated with automated unit and integration testing before merging into `main`.

---

## 13. Project Scope

The project focuses strictly on:

- Classical adversarial game-tree search (Minimax and Alpha-Beta Pruning).
- Static heuristic game-state evaluation.
- Alpha-Beta search optimization via Move Ordering.
- Feature-based Move Ordering with a 7-parameter weight representation.
- Genetic Algorithm-based parameter optimization.
- Controlled experimental performance analysis.

This project is **not** based on Neural Networks or Deep Learning.

---

## 14. Documentation

Detailed Turkish academic documentation for each completed stage is maintained under `docs/`:

| Stage | Document | Scope |
| :---: | :--- | :--- |
| **Stage 2** | [`docs/requirements_analysis.md`](docs/requirements_analysis.md) | Requirements analysis, acceptance criteria, and evaluation metrics. |
| **Stage 3** | [`docs/architecture_design.md`](docs/architecture_design.md) | Layered modular architecture, API contracts, and technical decisions. |
| **Stage 4** | [`docs/game_engine.md`](docs/game_engine.md) | Connect Four board mechanics, local win detection, and engine validation. |
| **Stage 8** | [`docs/genetic_algorithm.md`](docs/genetic_algorithm.md) | Real-coded Genetic Algorithm design, ablation (`D1–D4`), and frozen `D2 (seed=101)` weights. |
| **Stage 9** | [`docs/experimental_evaluation.md`](docs/experimental_evaluation.md) | Independent 6-method benchmarks, 10-seed training replication, 10 ms budget, 400-game tournament, Bootstrap 95% CIs, and figures. |

---

**EvoSearch AI — Exploring Evolutionary Optimization for More Efficient Game-Tree Search.**
