# src/board.py
import random
import src.constants as c

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
PATTERN_WEIGHTS = (0, 1, 12, 150, 4000, 8000, 1_000_000)


def _build_zobrist_table(max_size=19, seed=42):
    """Precompute deterministic 64-bit Zobrist keys for (x, y, player)."""
    rng = random.Random(seed)
    return {
        (x, y, player): rng.getrandbits(64)
        for x in range(max_size)
        for y in range(max_size)
        for player in (c.PLAYER, c.AI)
    }


_ZOBRIST_TABLE = _build_zobrist_table()
_TOPOLOGY_CACHE = {}


def _get_window_topology(size):
    """Precompute all 6-cell windows, bitmasks, and cell->window adjacency for `size`."""
    cached = _TOPOLOGY_CACHE.get(size)
    if cached is not None:
        return cached

    windows = []
    window_masks = []
    cell_to_windows = [[[] for _ in range(size)] for _ in range(size)]

    for r in range(size):
        for col in range(size):
            for dr, dc in DIRECTIONS:
                end_r, end_c = r + 5 * dr, col + 5 * dc
                if not (0 <= end_r < size and 0 <= end_c < size):
                    continue
                win_id = len(windows)
                cells = tuple((r + k * dr, col + k * dc) for k in range(6))
                mask = 0
                for x, y in cells:
                    mask |= 1 << (x * size + y)
                    cell_to_windows[x][y].append(win_id)
                windows.append(cells)
                window_masks.append(mask)

    cell_to_windows_tuple = tuple(
        tuple(tuple(cell_to_windows[r][col]) for col in range(size))
        for r in range(size)
    )
    topology = (tuple(windows), tuple(window_masks), cell_to_windows_tuple)
    _TOPOLOGY_CACHE[size] = topology
    return topology


class Board:
    def __init__(self, size=c.BOARD_SIZE):
        """
        Initialize the board with a given size (default 19x19).
        Each cell is represented by '.' when it's empty.
        """
        self.size = size
        self.grid = [['.' for _ in range(size)] for _ in range(size)]
        self.empty_cells = size * size  # Track empty cells for efficient draw checking
        self.zobrist_hash = 0

        windows, window_masks, cell_to_windows = _get_window_topology(size)
        self._windows = windows
        self._window_masks = window_masks
        self._cell_to_windows = cell_to_windows

        # Per-player integer bitboards (bit `r * size + c`)
        self.bitboards = {c.PLAYER: 0, c.AI: 0}
        # Incremental [X_count, O_count] per 6-window + live windows + cached pattern score (O minus X)
        self.window_counts = [[0, 0] for _ in range(len(windows))]
        self.live_windows = {}
        self.incremental_pattern_score = 0

    @staticmethod
    def _zobrist_key(x, y, player):
        """Return the 64-bit Zobrist key for placing `player` at `(x, y)`."""
        key = _ZOBRIST_TABLE.get((x, y, player))
        if key is None:
            key = hash((x, y, player)) & ((1 << 64) - 1)
            _ZOBRIST_TABLE[(x, y, player)] = key
        return key

    def compute_zobrist_hash(self):
        """Recompute Zobrist hash from the current grid state."""
        h = 0
        for x in range(self.size):
            for y in range(self.size):
                cell = self.grid[x][y]
                if cell != c.EMPTY:
                    h ^= self._zobrist_key(x, y, cell)
        return h

    def _window_score_delta(self, xc, oc):
        """Score contribution (AI 'O' minus Human 'X') for a single 6-window."""
        if xc > 0 and oc == 0:
            return -PATTERN_WEIGHTS[xc]
        if oc > 0 and xc == 0:
            return PATTERN_WEIGHTS[oc]
        return 0

    def _update_windows_for_cell(self, x, y, player, delta):
        """Incrementally update bitboard, 6-window counts, live_windows, and score."""
        bit = 1 << (x * self.size + y)
        if delta > 0:
            self.bitboards[player] |= bit
        else:
            self.bitboards[player] &= ~bit

        p_idx = 0 if player == c.PLAYER else 1
        for win_id in self._cell_to_windows[x][y]:
            counts = self.window_counts[win_id]
            old_xc, old_oc = counts[0], counts[1]
            self.incremental_pattern_score -= self._window_score_delta(old_xc, old_oc)

            counts[p_idx] += delta
            new_xc, new_oc = counts[0], counts[1]
            self.incremental_pattern_score += self._window_score_delta(new_xc, new_oc)

            if (new_xc > 0) ^ (new_oc > 0):
                self.live_windows[win_id] = (new_xc, new_oc)
            else:
                self.live_windows.pop(win_id, None)

    def sync_from_grid(self):
        """Rebuild bitboards, Zobrist hash, and incremental window state from `grid`."""
        self.bitboards = {c.PLAYER: 0, c.AI: 0}
        self.zobrist_hash = 0
        self.window_counts = [[0, 0] for _ in range(len(self._windows))]
        self.live_windows = {}
        self.incremental_pattern_score = 0

        for x in range(self.size):
            for y in range(self.size):
                cell = self.grid[x][y]
                if cell != c.EMPTY:
                    self.zobrist_hash ^= self._zobrist_key(x, y, cell)
                    self._update_windows_for_cell(x, y, cell, 1)

    def ensure_synced(self):
        """Sync incremental bitboards/windows if `grid` was mutated directly."""
        bb_stones = (self.bitboards[c.PLAYER] | self.bitboards[c.AI]).bit_count()
        grid_stones = self.size * self.size - self.empty_cells
        if bb_stones != grid_stones:
            self.sync_from_grid()

    def has_six_in_a_row(self, x, y):
        """O(1) bitboard check for whether the stone at `(x, y)` completes 6-in-a-row."""
        if not (0 <= x < self.size and 0 <= y < self.size):
            return False
        player = self.grid[x][y]
        if player == c.EMPTY:
            return False
        self.ensure_synced()
        bb = self.bitboards.get(player, 0)
        for win_id in self._cell_to_windows[x][y]:
            mask = self._window_masks[win_id]
            if (bb & mask) == mask:
                return True
        return False

    def display(self):
        """
        Print the board to the console.
        Each row of the grid is displayed as space-separated symbols.
        """
        print("    ", end="")
        for col in range(self.size):
            print(f"{col + 1:2}", end=" ")
        print()

        print("   " + "---" * self.size)

        for row_index, row in enumerate(self.grid):
            print(f"{row_index + 1:2} |", end=" ")
            for cell in row:
                print(cell, end="  ")
            print()
        print()

    def is_valid_move(self, x, y):
        """Check if a move at (x, y) is inside bounds and empty."""
        return (
            0 <= x < self.size and
            0 <= y < self.size and
            self.grid[x][y] == '.'
        )

    def place_move(self, x, y, player):
        """Place `player` at (x, y) and incrementally update board & bitboard state."""
        if not self.is_valid_move(x, y):
            return False
        self.grid[x][y] = player
        self.empty_cells -= 1
        self.zobrist_hash ^= self._zobrist_key(x, y, player)
        self._update_windows_for_cell(x, y, player, 1)
        return True

    def undo_move(self, x, y):
        """Undo a placed stone at (x, y) and incrementally revert board & bitboard state."""
        prev = self.grid[x][y]
        if prev != c.EMPTY:
            self.grid[x][y] = c.EMPTY
            self.empty_cells += 1
            self.zobrist_hash ^= self._zobrist_key(x, y, prev)
            self._update_windows_for_cell(x, y, prev, -1)
            return True
        return False

    def is_full(self):
        """Check if the board is completely filled in O(1)."""
        return self.empty_cells == 0

    def get_empty_cells_count(self):
        """Return the number of empty cells remaining on the board."""
        return self.empty_cells

    def copy(self):
        """Create and return a fast isolated copy of the board."""
        new_board = Board(self.size)
        new_board.grid = [row[:] for row in self.grid]
        new_board.empty_cells = self.empty_cells
        new_board.zobrist_hash = self.zobrist_hash
        new_board.bitboards = self.bitboards.copy()
        new_board.window_counts = [counts[:] for counts in self.window_counts]
        new_board.live_windows = self.live_windows.copy()
        new_board.incremental_pattern_score = self.incremental_pattern_score
        return new_board
