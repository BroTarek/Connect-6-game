# src/heuristics.py
"""
Object-oriented 6-cell sliding-window heuristic strategies for Connect-6.

Each evaluation approach inherits from `BaseHeuristic` and implements
`evaluate(game_state)`, returning a score from the AI's perspective
(positive = favorable for AI, negative = favorable for human).
"""

from abc import ABC, abstractmethod
import src.constants as c


class BaseHeuristic(ABC):
    """Abstract base class for Connect-6 6-window board evaluation heuristics."""

    DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))

    @abstractmethod
    def evaluate(self, game_state):
        """Evaluate `game_state` and return a numerical score from the AI's perspective."""

    @classmethod
    def _iter_live_windows(cls, game_state):
        """Yield `(ai_count, human_count, cells)` for unblocked 6-cell windows.

        Scans only the active bounding box (`±5`) around occupied stones across all
        four directions. Windows containing stones from both players are dead
        (cannot become 6-in-a-row) and are skipped.
        """
        grid = game_state.board.grid
        size = game_state.board.size
        ai, human = game_state.ai_player, game_state.human_player

        occupied = [(r, col) for r in range(size) for col in range(size) if grid[r][col] != c.EMPTY]
        if not occupied:
            return

        min_r = max(0, min(r for r, _ in occupied) - 5)
        max_r = min(size - 1, max(r for r, _ in occupied) + 5)
        min_c = max(0, min(col for _, col in occupied) - 5)
        max_c = min(size - 1, max(col for _, col in occupied) + 5)

        for r in range(min_r, max_r + 1):
            for col in range(min_c, max_c + 1):
                for dr, dc in cls.DIRECTIONS:
                    end_r, end_c = r + 5 * dr, col + 5 * dc
                    if not (0 <= end_r < size and 0 <= end_c < size):
                        continue

                    cells = [(r + k * dr, col + k * dc) for k in range(6)]
                    vals = [grid[x][y] for x, y in cells]
                    ai_cnt = vals.count(ai)
                    hu_cnt = vals.count(human)

                    if (ai_cnt > 0) ^ (hu_cnt > 0):
                        yield ai_cnt, hu_cnt, cells


class WindowPatternHeuristic(BaseHeuristic):
    """Heuristic 1: Pure 6-cell sliding-window pattern evaluator."""

    WEIGHTS = {1: 1, 2: 12, 3: 150, 4: 4000, 5: 8000, 6: 1_000_000}

    def evaluate(self, game_state):
        score = 0
        for ai_cnt, hu_cnt, _ in self._iter_live_windows(game_state):
            if ai_cnt:
                score += self.WEIGHTS[ai_cnt]
            else:
                score -= self.WEIGHTS[hu_cnt]
        return score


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
