# src/board.py
import copy
import random
import src.constants as c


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

    def display(self):
        """
        Print the board to the console.
        Each row of the grid is displayed as space-separated symbols.
        """
        print("    ", end="")  # Add padding before column numbers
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
        """
        Check if a move at (x, y) is valid.
        A move is valid if:
          - The coordinates are inside the board boundaries.
          - The cell is currently empty ('.').
        """
        return (
            0 <= x < self.size and
            0 <= y < self.size and
            self.grid[x][y] == '.'
        )

    def place_move(self, x, y, player):
        """
        Place a player's symbol ('X' or 'O') at position (x, y)
        if the move is valid. Returns True if the move was made,
        otherwise False.
        """
        if not self.is_valid_move(x, y):
            return False
        self.grid[x][y] = player
        self.empty_cells -= 1
        self.zobrist_hash ^= self._zobrist_key(x, y, player)
        return True

    def undo_move(self, x, y):
        """
        Undo a previously placed move and restore the empty cell count and Zobrist hash.
        """
        prev = self.grid[x][y]
        if prev != c.EMPTY:
            self.grid[x][y] = c.EMPTY
            self.empty_cells += 1
            self.zobrist_hash ^= self._zobrist_key(x, y, prev)
            return True
        return False

    def is_full(self):
        """
        Check if the board is completely filled.
        Optimized to use empty_cells counter for O(1) check.
        """
        return self.empty_cells == 0

    def get_empty_cells_count(self):
        """Get the number of empty cells remaining on the board."""
        return self.empty_cells

    def copy(self):
        """Create and return a deep copy of the board."""
        new_board = Board(self.size)
        new_board.grid = copy.deepcopy(self.grid)
        new_board.empty_cells = self.empty_cells
        new_board.zobrist_hash = self.zobrist_hash
        return new_board
