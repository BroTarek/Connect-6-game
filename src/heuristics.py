# src/heuristics.py
"""
Object-oriented 6-cell sliding-window heuristic strategies for Connect-6.

Leverages `Board`'s incremental bitboard/6-window tracking for O(1) baseline
evaluation (`WindowPatternHeuristic`) and fast live-window threat/fork analysis
(`TacticalThreatHeuristic`).
"""

from abc import ABC, abstractmethod
import src.constants as c
from src.board import PATTERN_WEIGHTS


class BaseHeuristic(ABC):
    """Abstract base class for Connect-6 6-window board evaluation heuristics."""

    DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))

    @abstractmethod
    def evaluate(self, game_state):
        """Evaluate `game_state` and return a numerical score from the AI's perspective."""

    @staticmethod
    def _iter_live_windows(game_state):
        """Yield `(ai_count, human_count, cells)` from the board's live 6-windows."""
        board = game_state.board
        board.ensure_synced()

        ai_is_o = (game_state.ai_player == c.AI)
        windows = board._windows
        for win_id, (xc, oc) in board.live_windows.items():
            if ai_is_o:
                yield oc, xc, windows[win_id]
            else:
                yield xc, oc, windows[win_id]


class WindowPatternHeuristic(BaseHeuristic):
    """Heuristic 1: O(1) incremental 6-cell sliding-window pattern evaluator."""

    WEIGHTS = {i: PATTERN_WEIGHTS[i] for i in range(1, 7)}

    def evaluate(self, game_state):
        board = game_state.board
        board.ensure_synced()
        score = board.incremental_pattern_score
        return score if game_state.ai_player == c.AI else -score


class TacticalThreatHeuristic(BaseHeuristic):
    """Heuristic 2: Turn-aware threat, fork, and center-control evaluator."""

    BASE_WEIGHTS = {1: 2, 2: 20, 3: 250, 4: 5000, 5: 10000, 6: 1_000_000}

    def evaluate(self, game_state):
        grid = game_state.board.grid
        size = game_state.board.size
        ai_to_move = (game_state.current_player == game_state.ai_player)

        score = 0.0
        ai_threat_empties = []
        hu_threat_empties = []

        for ai_cnt, hu_cnt, cells in self._iter_live_windows(game_state):
            if ai_cnt:
                score += self.BASE_WEIGHTS[ai_cnt]
                if ai_cnt in (4, 5):
                    ai_threat_empties.append({(x, y) for x, y in cells if grid[x][y] == c.EMPTY})
            else:
                score -= self.BASE_WEIGHTS[hu_cnt]
                if hu_cnt in (4, 5):
                    hu_threat_empties.append({(x, y) for x, y in cells if grid[x][y] == c.EMPTY})

        if ai_to_move and ai_threat_empties:
            score += 500_000
        if not ai_to_move and hu_threat_empties:
            score -= 500_000

        score += self._fork_bonus(ai_threat_empties) * 15_000
        score -= self._fork_bonus(hu_threat_empties) * 20_000

        center = (size - 1) / 2.0
        for r in range(size):
            for col in range(size):
                if grid[r][col] == c.EMPTY:
                    continue
                dist = abs(r - center) + abs(col - center)
                bonus = max(0.0, (size - dist) / size) * 3.0
                score += bonus if grid[r][col] == game_state.ai_player else -bonus

        return score

    @staticmethod
    def _fork_bonus(threat_sets):
        """Return count of threats when no single cell blocks all threat windows."""
        if len(threat_sets) <= 1:
            return 0
        common = set.intersection(*threat_sets)
        return 0 if common else len(threat_sets)


# Backward-compatible class aliases
SequenceHeuristic = WindowPatternHeuristic
ThreatAndCenterHeuristic = TacticalThreatHeuristic
Heuristic1 = WindowPatternHeuristic
Heuristic2 = TacticalThreatHeuristic

HEURISTIC_REGISTRY = {
    c.EVAL1: WindowPatternHeuristic,
    c.EVAL2: TacticalThreatHeuristic,
}


def create_heuristic(name=c.EVAL1):
    """Factory returning a BaseHeuristic instance for the given heuristic name."""
    if isinstance(name, BaseHeuristic):
        return name
    heuristic_cls = HEURISTIC_REGISTRY.get(name, WindowPatternHeuristic)
    return heuristic_cls()


def heuristic_1(game_state):
    """Evaluate `game_state` using WindowPatternHeuristic."""
    return WindowPatternHeuristic().evaluate(game_state)


def heuristic_2(game_state):
    """Evaluate `game_state` using TacticalThreatHeuristic."""
    return TacticalThreatHeuristic().evaluate(game_state)
