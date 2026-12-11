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
- [10. Getting Started](#10-getting-started)
- [11. Performance Evaluation](#11-performance-evaluation)
- [12. Team Members](#12-team-members)
- [13. Project Scope](#13-project-scope)
- [14. Expected Outcome](#14-expected-outcome)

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
6. **Evolutionary Weight Optimization (Genetic Algorithm):** A planned Genetic Algorithm component evolves the numerical weights used by feature-based Move Ordering to reduce search effort.
7. **Experimental Comparison:** Controlled evaluation compares all search configurations across shared board positions and search depths using objective efficiency and correctness metrics.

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

The **Genetic Algorithm (GA)** component is planned as the evolutionary optimization layer connected to weighted Move Ordering:

- **Chromosome Representation:** Each individual chromosome encodes a 7-element real-valued weight vector corresponding directly to the seven Move Ordering features (`MoveOrderingWeights.from_vector()`).
- **Population Initialization:** A diverse initial population of candidate weight vectors is generated within defined numeric bounds.
- **Fitness Evaluation:** Each chromosome is converted into a `MoveOrderer` and evaluated inside Alpha-Beta Pruning across standardized Connect Four positions to measure search efficiency (such as minimizing visited nodes).
- **Selection:** Higher-fitness chromosomes are selected as parents for the next generation.
- **Crossover:** Parent weight vectors are recombined to produce offspring inheriting effective weight combinations.
- **Mutation:** Controlled perturbations are applied to gene values to maintain diversity and avoid premature convergence.
- **Generation-Based Optimization:** The evolutionary cycle repeats over multiple generations to search for weights that improve pruning efficiency.

> Note: The Genetic Algorithm module is a planned component and has not yet been implemented; its effectiveness will be assessed empirically once implemented and benchmarked.

---

## 6. System Architecture

The system is organized into four modular components with strict unidirectional dependencies:

- **Game Engine (`src/game/`):** Encapsulates Connect Four state representation, gravity, rules, move application/undo, cloning, and win/draw detection. Has zero dependencies on upper layers.
- **Search Engine (`src/search/`):** Implements heuristic evaluation, Minimax, Fail-Soft Alpha-Beta Pruning, Move Ordering, and search instrumentation (`SearchStats`, `SearchResult`). Interacts exclusively with the public `ConnectFourGame` API.
- **Evolutionary AI *(Planned)*:** Evolves 7-weight chromosomes and passes them to the search engine's Move Ordering interface to evaluate fitness.
- **Evaluation and Integration *(Planned)*:** Executes controlled comparative benchmarks across search configurations, collects metrics, and generates statistical summaries and visualizations.

```mermaid
flowchart LR
    GE["Game Engine\n(Connect Four Rules, Board,\nMake/Undo, Win/Draw)"]
    SE["Search Engine\n(Minimax, Alpha-Beta,\nEvaluator, Move Ordering)"]
    GA["Evolutionary AI (Planned)\n(Genetic Algorithm,\n7-Weight Chromosomes)"]
    EV["Evaluation & Integration (Planned)\n(Benchmarks, Metrics,\nAnalysis & Visualization)"]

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
| **Python** | Primary implementation language for the game engine, search algorithms, and planned evolutionary/evaluation modules. |
| **Pytest** | Automated unit and equivalence testing framework (`pytest.ini`). |
| **NumPy** | Numerical computation support for planned evolutionary optimization and experiment processing. |
| **Pandas** | Tabular data organization and statistical analysis for planned experimental evaluation. |
| **Matplotlib** | Charting and visualization for planned benchmark comparisons and GA convergence plots. |
| **Git** | Distributed version control and feature-branch workflow. |
| **GitHub** | Repository hosting, pull requests, and peer code reviews. |

---

## 9. Project Structure

The repository currently contains the following files and directories:

```text
evolutionary-game-tree-expansion/
├── docs/
│   ├── architecture_design.md
│   └── requirements_analysis.md
├── src/
│   ├── __init__.py
│   ├── game/
│   │   ├── __init__.py
│   │   ├── board.py
│   │   ├── constants.py
│   │   ├── engine.py
│   │   └── exceptions.py
│   └── search/
│       ├── __init__.py
│       ├── alphabeta.py
│       ├── evaluator.py
│       ├── minimax.py
│       ├── move_ordering.py
│       └── stats.py
├── tests/
│   ├── __init__.py
│   ├── game/
│   │   ├── __init__.py
│   │   ├── test_board.py
│   │   ├── test_edge_cases.py
│   │   └── test_engine.py
│   └── search/
│       ├── __init__.py
│       ├── test_alphabeta.py
│       ├── test_equivalence.py
│       ├── test_minimax.py
│       └── test_move_ordering.py
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

---

## 10. Getting Started

### Prerequisites

- Python 3.13 or a compatible Python 3.12+ version.
- Git.
- Visual Studio Code or another Python-compatible editor.

### Clone Repository

```bash
git clone https://github.com/fatihomar/evolutionary-game-tree-expansion.git
cd evolutionary-game-tree-expansion
```

### Create Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Tests

```bash
python -m pytest -v
```

---

## 11. Performance Evaluation

To evaluate search efficiency objectively, the project is structured to compare five search configurations under identical board positions, search depths, and heuristic evaluation settings:

1. **Minimax** (unpruned baseline)
2. **Alpha-Beta Pruning** (raw `0..6` move order)
3. **Alpha-Beta with Center-First Ordering**
4. **Alpha-Beta with Weighted Feature-Based Ordering** (static default weights)
5. **Alpha-Beta with Genetic Algorithm-Optimized Weights** *(planned)*

### Evaluation Metrics

- **Visited Nodes:** Total nodes entered during search.
- **Evaluated Nodes:** Total leaf and terminal evaluations performed.
- **Cutoffs:** Number of pruning events where at least one sibling branch is skipped.
- **Execution Time:** Wall-clock runtime per search call, accounting for ordering overhead.
- **Search Equivalence:** Strict equality of `best_score` between Minimax and every Alpha-Beta configuration under identical conditions.
- **Genetic Algorithm Fitness Progress:** Convergence of best and average population fitness across generations *(planned)*.

Performance gains are treated as hypotheses to be demonstrated empirically through controlled multi-position experiments rather than assumed in advance.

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

## 14. Expected Outcome

The intended final outcome is a clean, modular Connect Four AI research system demonstrating how evolutionary optimization can be integrated with classical game-tree search.

The final experimental evaluation will investigate:

- Whether evolved Move Ordering weights reduce the number of visited nodes compared to raw Alpha-Beta Pruning.
- Whether optimized ordering improves overall pruning efficiency (`cutoffs`).
- How weighted and evolved Move Ordering compare against the lightweight Center-First baseline.
- Whether observed improvements remain consistent across diverse board positions and multiple search depths.
- The practical trade-offs between node reduction and per-node feature-extraction execution time.

---

**EvoSearch AI — Exploring Evolutionary Optimization for More Efficient Game-Tree Search.**
