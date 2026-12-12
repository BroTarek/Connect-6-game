# Intelligent Connect-6 Player AI

A Python-based implementation of the strategic board game **Connect-6**, featuring an object-oriented AI engine built around **Minimax**, **Alpha-Beta Pruning**, **6-Cell Sliding-Window Heuristics**, **Zobrist Transposition Tables**, **Two-Stage Pair Decomposition**, **Bitboard Incremental Evaluation**, and **Threat-Space Search (TSS) with Relevance Zones**.

---

## 🎯 The General Problem of Connect-6

**Connect-6** (introduced by Prof. I-Chen Wu in 2005) is a two-player connection game played on an $N \times N$ grid (standard $19 \times 19$, configurable $6 \times 6$ to $19 \times 19$):

1. **Black (`X`)** places **1 stone** on the very first turn.
2. **White (`O`)** and **Black (`X`)** alternate placing **2 stones per turn** thereafter.
3. The first player to align **6 or more stones** horizontally, vertically, or diagonally wins.

### Why Connect-6 Is Hard for Classical Game-Tree Search

* **Combinatorial Pair Explosion**: Because a player places 2 stones per turn, $K$ available candidate squares produce $\binom{K}{2} = \frac{K(K-1)}{2}$ distinct move pairs per ply. On an empty $19 \times 19$ board ($361$ squares), the first 2-stone turn already has $\binom{360}{2} = 64{,}620$ legal moves—giving a tree branching factor orders of magnitude higher than Chess or Gomoku.
* **Transposition Redundancy**: Placing pair `(A, B)` then `(C, D)` yields the exact same board as `(C, D)` then `(A, B)`, causing naive Alpha-Beta search to re-evaluate identical subtrees repeatedly.
* **Sudden-Death Tactical Gaps**: A 4-stone pattern with 2 empty spaces (even split patterns like `OO.OO` or `OO..OO`) wins on a single turn. Contiguous run counters miss split threats and waste work rescanning blocked lines.
* **Expensive Leaf Evaluation**: Scanning all $N^2$ cells across 4 directions at every leaf node dominates runtime as search depth grows.

---

## 🚀 Solutions & Optimizations Implemented (`experemental` Branch)

Each optimization was designed from peer-reviewed Connect-6 literature and applied cleanly inside an object-oriented Strategy architecture ([`AISearchStrategy`](src/ai_base.py), [`BaseHeuristic`](src/heuristics.py), [`Board`](src/board.py), [`AlphaBetaPruning`](src/alpha_beta.py), [`MinimaxAI`](src/minimax.py)):

### 1. Object-Oriented Strategy Architecture & Bug Fixes
* **Solution**: Organized every search algorithm (`MinimaxAI`, `AlphaBetaPruning`) under `AISearchStrategy`, every evaluator (`WindowPatternHeuristic`, `TacticalThreatHeuristic`) under `BaseHeuristic`, and CLI/GUI controllers under `Connect6Console` and `Connect6GUI`.
* **Fixed Core Search Bugs**: Corrected MIN-node move ordering perspective (`player=c.PLAYER`), first-stone `(x1, y1)` win/draw detection inside search, `board.empty_cells` tracking during search, and exact endpoint checking in `heuristic_2`.

### 2. 6-Cell Sliding-Window Heuristics
* **Research Paper**: I-Chen Wu & Dei-Yen Huang, *"A New Family of k-in-a-Row Games,"* *Advances in Computer Games (ACG 2005)*, LNCS vol. 4250, pp. 180–194, Springer, 2006.
  * **Link**: [https://doi.org/10.1007/11922155_14](https://doi.org/10.1007/11922155_14)
* **Problem Solved**: Replaced stone-by-stone contiguous scanning (which double-counted runs, scored blocked lines, and missed split threats like `OO.OO`) with **6-cell sliding windows** across all 4 directions (`→`, `↓`, `↘`, `↗`).
* **How It Works**:
  * Windows containing both `X` and `O` are dead and skipped (`0` points).
  * **Heuristic 1 (`WindowPatternHeuristic`)**: Scores live 6-windows by stone count (`{1: 1, 2: 12, 3: 150, 4: 4000, 5: 8000, 6: 1_000_000}`), automatically recognizing 4-stone and 5-stone live windows—including split threats—as 1-turn wins.
  * **Heuristic 2 (`TacticalThreatHeuristic`)**: Adds **turn-aware tempo** (`game_state.current_player`), **disjoint double-threat fork detection** (`set.intersection` checks whether a single defensive stone can cover all threats), and size-normalized center control.

### 3. Zobrist Hashing, Transposition Table & Iterative Deepening
* **Research Paper**: Weiyi Shi & Yunfu Shen, *"An Algorithm Design and Implementation of Connect6,"* *Advanced Materials Research*, vols. 546–547, pp. 1501–1506, 2012.
  * **Link**: [https://doi.org/10.4028/www.scientific.net/AMR.546-547.1501](https://doi.org/10.4028/www.scientific.net/AMR.546-547.1501)
* **Problem Solved**: Eliminated redundant re-search of transposed stone orders and weak initial move ordering.
* **How It Works**:
  * `Board` maintains a 64-bit `zobrist_hash` updated in $O(1)$ via XOR in `place_move()` / `undo_move()`.
  * `AlphaBetaPruning` caches `(depth, flag, score, best_pair)` (`TT_EXACT`, `TT_LOWER`, `TT_UPPER`) in `transposition_table`.
  * **Iterative Deepening** (`depth = 1 → max_depth`) seeds the root and internal TT entries with the principal variation move pair so deeper searches trigger immediate $\beta \le \alpha$ cutoffs.

### 4. Two-Stage Pair Decomposition
* **Research Paper**: Shi-Jim Yen & Jung-Kuei Yang, *"Two-Stage Monte Carlo Tree Search for Connect6,"* *IEEE Transactions on Computational Intelligence and AI in Games*, vol. 3, no. 2, pp. 100–118, June 2011.
  * **Link**: [https://doi.org/10.1109/TCIAIG.2011.2134097](https://doi.org/10.1109/TCIAIG.2011.2134097)
* **Problem Solved**: Tamed the $\binom{20}{2} = 190$ root/node pair explosion and improved 2-stone coordination.
* **How It Works**: `_generate_two_stage_pairs()` selects the top `stage1_k = 10` first stones, temporarily places stone 1, and re-scores second stones (`stage2_k = 6`) **conditioned on stone 1** (boosting collinear synergies within distance $\le 5$ and immediate threat completions), reducing pairs per node from $190$ to $\le 60$ high-synergy candidates.

### 5. Per-Player Bitboards & $O(1)$ Incremental 6-Window Scoring
* **Research Paper**: Shi-Jim Yen, Jung-Kuei Yang, Kuo-Yuan Kao, & Tai-Ning Yang, *"Bitboard knowledge base system and elegant search architectures for Connect6,"* *Knowledge-Based Systems*, vol. 34, pp. 43–54, 2012.
  * **Link**: [https://doi.org/10.1016/j.knosys.2012.05.002](https://doi.org/10.1016/j.knosys.2012.05.002)
* **Problem Solved**: Eliminated $O(N^2)$ board scanning during win detection and leaf evaluation.
* **How It Works**:
  * `Board` precomputes the 6-window topology and bitmasks (`_window_masks`, `_cell_to_windows`) once per board size.
  * `place_move()` / `undo_move()` update integer `bitboards['X']` / `bitboards['O']`, `live_windows`, and `incremental_pattern_score` across only the $\le 24$ windows touching `(x, y)`.
  * `has_six_in_a_row(x, y)` checks `(bb & mask) == mask` in $O(1)$, and `WindowPatternHeuristic.evaluate()` reads `board.incremental_pattern_score` directly in $O(1)$.

### 6. Threat-Space Search (TSS) & Relevance Zones
* **Research Paper**: I-Chen Wu & Ping-Hung Lin, *"Relevance-Zone-Oriented Proof Search for Connect6,"* *IEEE Transactions on Computational Intelligence and AI in Games*, vol. 2, no. 3, pp. 191–207, September 2010.
  * **Link**: [https://doi.org/10.1109/TCIAIG.2010.2060262](https://doi.org/10.1109/TCIAIG.2010.2060262)
* **Problem Solved**: Detects forced multi-threat winning combinations without increasing general Alpha-Beta depth.
* **How It Works**: Before general search, `_threat_space_search()` tests forcing pairs from live 2/3-stone windows and uses `_relevance_zone_blocking_pairs()`—restricting defensive analysis strictly to the empty cells inside the active threat windows (the Relevance Zone)—to identify unblockable double/triple-threat wins immediately.

---

## 📊 Complexity & Performance Comparison (Before vs. After)

### Asymptotic Time Complexity per Operation ($N$ = board size, $K$ = candidate limit, $d$ = search depth)

| Component | Before (`main`) | After (`experemental`) |
| :--- | :--- | :--- |
| **Win Detection (`check_winner`)** | $O(N)$ line walk along 4 axes | **$O(1)$** ($\le 24$ bitboard mask checks) |
| **Heuristic 1 Evaluation** | $O(N^2)$ full grid scan $\times 4$ directions | **$O(1)$** incremental lookup ($O(1)$ update per move) |
| **Heuristic 2 Evaluation** | $O(N^2)$ full grid scan $\times 4$ directions | **$O(\lvert \text{live\_windows} \rvert + N^2_{\text{center}})$** (no line rescanning) |
| **Pair Branching Factor ($B$)** | $\binom{K}{2} = \frac{K(K-1)}{2}$ ($190$ for $K=20$) | **$\le K_1 \cdot K_2$** ($\le 60$ ordered synergy pairs) |
| **Search Tree Complexity** | $O(B^d)$ without transposition reuse | **$O(B_{\text{eff}}^{d/2})$** with TT + Iterative Deepening + TSS |

### Measured Benchmarks (`main` vs. `experemental`, Depth 3 Alpha-Beta)

Measured directly on the same machine across identical board states (`AlphaBetaPruning`, `max_depth=3`):

| Benchmark Scenario | Metric | Before (`main`) | After (`experemental`) | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **19×19 Mid-Game (`heuristic_1`)** | **Time Taken** | `2.1486 s` | **`0.5862 s`** | **3.67× faster** |
| | **Nodes Explored** | `63,931` | **`4,041`** | **93.7% fewer (15.8×)** |
| | **TT Hits** | `0` | **`699`** | Cache active |
| **19×19 Mid-Game (`heuristic_2`)** | **Time Taken** | `2.4475 s` | **`0.6555 s`** | **3.73× faster** |
| | **Nodes Explored** | `65,529` | **`4,046`** | **93.8% fewer (16.2×)** |
| | **TT Hits** | `0` | **`699`** | Cache active |
| **7×7 Early-Game (`heuristic_1`)** | **Time Taken** | `0.7459 s` | **`0.2049 s`** | **3.64× faster** |
| | **Nodes Explored** | `42,137` | **`3,830`** | **90.9% fewer (11.0×)** |
| | **TT Hits** | `0` | **`656`** | Cache active |
| **1,000× `heuristic_1` Calls (19×19)** | **Eval Latency** | `18.30 ms` | **`0.36 ms`** | **50.8× faster** |
| **1,000× `heuristic_2` Calls (19×19)** | **Eval Latency** | `20.38 ms` | **`17.13 ms`** | **1.19× faster** *(+ fork & tempo analysis)* |

> **Tactical Quality Gain**: On the 19×19 mid-game benchmark, `main` chose `[(11, 9), (11, 8)]`, whereas `experemental` discovered the stronger anti-diagonal 4-stone threat `[(8, 11), (11, 8)]` while exploring **16× fewer nodes**.

---

## 🕹️ Getting Started & Usage

### Prerequisites
* **Python 3.10+** (`tkinter` required for GUI mode; `pytest` for unit tests)

### Running the Game
* **GUI Mode**:
  ```bash
  python3 main.py
  ```
* **Console Mode**:
  ```bash
  python3 main.py --console
  ```
* **AI Playthrough Simulation**:
  ```bash
  python3 run_playthrough.py
  ```
* **Run Unit Tests (57 tests)**:
  ```bash
  .venv/bin/pytest -v
  ```

---

## 📂 Project Structure

```text
Intelligent-Connect-6-Player-AI/
├── main.py                 # Entry point & Connect6Console CLI class
├── run_playthrough.py      # Script for AI playthrough simulation
├── debug_board.py          # Board threat-blocking verification script
├── README.md               # Project documentation, paper links, and benchmarks
├── src/
│   ├── ai_base.py          # Abstract AISearchStrategy base class & threat utilities
│   ├── alpha_beta.py       # AlphaBetaPruning (Zobrist TT, Two-Stage Pairs, TSS)
│   ├── minimax.py          # MinimaxAI strategy class
│   ├── heuristics.py       # BaseHeuristic, WindowPatternHeuristic, TacticalThreatHeuristic
│   ├── board.py            # Board state, Zobrist hashing, integer bitboards, live 6-windows
│   ├── game_logic.py       # Connect6Game rules, validation, strategy factory
│   ├── gui.py              # Connect6GUI Tkinter interface
│   └── constants.py        # Depth, candidate limit, and symbol constants
└── tests/
    ├── test_game_logic.py  # Board, rules, Zobrist, and bitboard unit tests
    ├── test_heuristics.py  # Sliding-window, split-threat, fork, and incremental score tests
    └── test_minimax.py     # Minimax, Alpha-Beta, TT, Two-Stage, and TSS unit tests
```
