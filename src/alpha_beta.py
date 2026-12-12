# src/alpha_beta.py
"""Object-oriented Alpha-Beta Pruning search strategy for Connect-6."""

import math
import time
import src.constants as c
from src.ai_base import AISearchStrategy
from src.heuristics import create_heuristic

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


class AlphaBetaPruning(AISearchStrategy):
    """Alpha-Beta Pruning with Zobrist Transposition Table & Iterative Deepening."""

    def __init__(
        self,
        game,
        heuristic=c.EVAL1,
        max_depth=c.ALPHA_BETA_DEPTH,
        limit=20,
        stage1_k=10,
        stage2_k=6,
    ):
        self.game = game
        self.max_depth = max_depth
        self.heuristic = heuristic
        self.heuristic_evaluator = create_heuristic(heuristic)
        self.limit = limit
        self.stage1_k = stage1_k
        self.stage2_k = stage2_k
        self.nodes_explored = 0
        self.nodes_pruned = 0
        self.tt_hits = 0
        self.transposition_table = {}
        self.start_time = None

    def _evaluate_board(self, game, win, draw):
        """Evaluate terminal or leaf game states via the configured heuristic."""
        if win:
            winner = game.board.grid[game.last_row][game.last_col]
            return math.inf if winner == c.AI else -math.inf
        if draw:
            return 0
        return self.heuristic_evaluator.evaluate(game)

    def alpha_beta(self, game, depth, alpha, beta, maximizing_player):
        """Recursive Alpha-Beta search with Zobrist Transposition Table lookup."""
        self.nodes_explored += 1

        orig_alpha = alpha
        orig_beta = beta
        tt_key = (game.board.zobrist_hash, maximizing_player)
        tt_best_pair = None

        entry = self.transposition_table.get(tt_key)
        if entry is not None:
            entry_depth, entry_flag, entry_score, entry_pair = entry
            tt_best_pair = entry_pair
            if entry_depth >= depth:
                if entry_flag == TT_EXACT:
                    self.tt_hits += 1
                    return entry_score
                if entry_flag == TT_LOWER:
                    alpha = max(alpha, entry_score)
                elif entry_flag == TT_UPPER:
                    beta = min(beta, entry_score)
                if alpha >= beta:
                    self.tt_hits += 1
                    self.nodes_pruned += 1
                    return entry_score

        if game.last_row is not None and game.last_col is not None:
            win = game.check_winner(game.last_row, game.last_col)
        else:
            win = False
        draw = game.is_draw()

        if (not depth) or draw or win:
            leaf_score = self._evaluate_board(game, win, draw)
            self.transposition_table[tt_key] = (depth, TT_EXACT, leaf_score, None)
            return leaf_score

        score, best_pair = self._search_node(
            game, depth, alpha, beta, maximizing_player, tt_best_pair=tt_best_pair
        )

        if score <= orig_alpha:
            flag = TT_UPPER
        elif score >= orig_beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        self.transposition_table[tt_key] = (depth, flag, score, best_pair)
        return score

    def _search_node(self, game, depth, alpha, beta, maximizing, tt_best_pair=None):
        """Explore 2-stone turn pairs for MAX or MIN, prioritizing any TT hash move."""
        best_score = -math.inf if maximizing else math.inf
        best_pair = None
        player = c.AI if maximizing else c.PLAYER
        win_score = math.inf if maximizing else -math.inf
        orig_r, orig_c = game.last_row, game.last_col

        moves = self.get_prioritized_moves(game, self.limit, player=player)

        # Evaluate cached transposition-table move pair first when still legal
        if tt_best_pair is not None:
            (tx1, ty1), (tx2, ty2) = tt_best_pair
            if (
                game.board.grid[tx1][ty1] == c.EMPTY
                and game.board.grid[tx2][ty2] == c.EMPTY
                and (tx1, ty1) != (tx2, ty2)
            ):
                self.set_stone(tx1, ty1, player)
                if game.check_winner(tx1, ty1):
                    self.nodes_explored += 1
                    self.remove_stone(tx1, ty1)
                    game.last_row, game.last_col = orig_r, orig_c
                    return win_score, ((tx1, ty1), (tx2, ty2))
                self.set_stone(tx2, ty2, player)
                score = self.alpha_beta(game, depth - 1, alpha, beta, not maximizing)
                self.remove_stone(tx2, ty2)
                self.remove_stone(tx1, ty1)
                game.last_row, game.last_col = orig_r, orig_c

                best_score = score
                best_pair = ((tx1, ty1), (tx2, ty2))
                if maximizing:
                    alpha = max(alpha, score)
                else:
                    beta = min(beta, score)
                if beta <= alpha:
                    self.nodes_pruned += 1
                    return best_score, best_pair

        pairs = self._generate_two_stage_pairs(game, moves, player)
        for (x1, y1), (x2, y2) in pairs:
            if tt_best_pair is not None and (
                ((x1, y1), (x2, y2)) == tt_best_pair or ((x2, y2), (x1, y1)) == tt_best_pair
            ):
                continue

            self.set_stone(x1, y1, player)
            if game.check_winner(x1, y1):
                self.nodes_explored += 1
                self.remove_stone(x1, y1)
                game.last_row, game.last_col = orig_r, orig_c
                return win_score, ((x1, y1), (x2, y2))
            if game.is_draw():
                self.nodes_explored += 1
                self.remove_stone(x1, y1)
                game.last_row, game.last_col = orig_r, orig_c
                draw_val = max(best_score, 0) if maximizing else min(best_score, 0)
                return draw_val, best_pair

            self.set_stone(x2, y2, player)
            score = self.alpha_beta(game, depth - 1, alpha, beta, not maximizing)
            self.remove_stone(x2, y2)
            self.remove_stone(x1, y1)
            game.last_row, game.last_col = orig_r, orig_c

            if maximizing:
                if score > best_score:
                    best_score = score
                    best_pair = ((x1, y1), (x2, y2))
                alpha = max(alpha, score)
            else:
                if score < best_score:
                    best_score = score
                    best_pair = ((x1, y1), (x2, y2))
                beta = min(beta, score)

            if beta <= alpha:
                self.nodes_pruned += 1
                return best_score, best_pair

        game.last_row, game.last_col = orig_r, orig_c
        return best_score, best_pair

    def _generate_two_stage_pairs(self, game, moves, player, k1=None, k2=None):
        """Decompose 2-stone selection into stage 1 -> place -> stage 2 conditioned on stone 1."""
        if len(moves) < 2:
            return []

        k1 = self.stage1_k if k1 is None else k1
        k2 = self.stage2_k if k2 is None else k2
        opponent = self.opponent_of(player)
        orig_r, orig_c = game.last_row, game.last_col

        best_pair_scores = {}
        try:
            for i, m1 in enumerate(moves[:k1]):
                x1, y1 = m1
                self.set_stone(x1, y1, player)
                stage1_wins = game.check_winner(x1, y1)

                scored_second = []
                for j, m2 in enumerate(moves):
                    if m2 == m1:
                        continue
                    x2, y2 = m2
                    if stage1_wins:
                        synergy = 100_000 - j
                    else:
                        threat = self.check_threat_at_position(game, x2, y2, player)
                        opp_block = self.check_threat_at_position(game, x2, y2, opponent)
                        dx, dy = abs(x2 - x1), abs(y2 - y1)
                        collinear = (dx == 0 or dy == 0 or dx == dy) and max(dx, dy) <= 5
                        synergy = threat * 100 + opp_block * 20 + (15 if collinear else 0) - i - j
                    scored_second.append((synergy, m2))

                scored_second.sort(reverse=True, key=lambda item: item[0])
                for synergy, m2 in scored_second[:k2]:
                    canonical = (m1, m2) if m1 < m2 else (m2, m1)
                    prev = best_pair_scores.get(canonical)
                    if prev is None or synergy > prev:
                        best_pair_scores[canonical] = synergy

                self.remove_stone(x1, y1)
        finally:
            game.last_row, game.last_col = orig_r, orig_c

        ordered = sorted(best_pair_scores.items(), key=lambda item: item[1], reverse=True)
        return [pair for pair, _ in ordered]

    def _max_node(self, game, depth, alpha, beta):
        score, _ = self._search_node(game, depth, alpha, beta, maximizing=True)
        return score

    def _min_node(self, game, depth, alpha, beta):
        score, _ = self._search_node(game, depth, alpha, beta, maximizing=False)
        return score

    def get_prioritized_moves(self, game, limit=None, player=None):
        """Prioritize candidates: Win > Block 5 > Block 4 > Attack 5 > Attack 4 > Other."""
        all_moves = game.get_available_moves()
        if not all_moves:
            return []

        if len(all_moves) >= (game.board.size * game.board.size - 5):
            center = game.board.size // 2
            return [
                (x, y) for x, y in all_moves
                if abs(x - center) <= 4 and abs(y - center) <= 4
            ][:limit]

        if player is not None:
            current_player = player
        else:
            current_player = c.AI if game.current_player == c.AI else c.PLAYER
        opponent = self.opponent_of(current_player)

        winning_moves = []
        critical_blocks = []   # Block 5-in-a-row
        important_blocks = []  # Block 4-in-a-row
        strong_attacks = []    # Create 5-in-a-row
        good_attacks = []      # Create 4-in-a-row
        decent_moves = []

        relevant = set()
        size = game.board.size
        grid = game.board.grid
        for x in range(size):
            for y in range(size):
                if grid[x][y] != c.EMPTY:
                    for dx in range(-3, 4):
                        for dy in range(-3, 4):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < size and 0 <= ny < size and grid[nx][ny] == c.EMPTY:
                                relevant.add((nx, ny))

        moves_to_check = list(relevant) if relevant else all_moves

        for move in moves_to_check:
            x, y = move
            my_threat = self.check_threat_at_position(game, x, y, current_player)
            opp_threat = self.check_threat_at_position(game, x, y, opponent)

            if my_threat >= 6:
                winning_moves.append(move)
            elif opp_threat >= 5:
                critical_blocks.append((move, opp_threat))
            elif opp_threat >= 4:
                important_blocks.append((move, opp_threat))
            elif my_threat >= 5:
                strong_attacks.append((move, my_threat))
            elif my_threat >= 4:
                good_attacks.append((move, my_threat))
            else:
                score = my_threat * 10 + opp_threat * 5
                decent_moves.append((move, score))

        for bucket in (critical_blocks, important_blocks, strong_attacks, good_attacks, decent_moves):
            bucket.sort(key=lambda item: item[1], reverse=True)

        result = (
            winning_moves
            + [m for m, _ in critical_blocks]
            + [m for m, _ in important_blocks]
            + [m for m, _ in strong_attacks]
            + [m for m, _ in good_attacks]
            + [m for m, _ in decent_moves]
        )

        unique = list(dict.fromkeys(result))
        return unique[:limit] if limit else unique

    def find_best_move(self, game):
        """Return the best 1 or 2 moves using Iterative Deepening + Zobrist TT."""
        self.game = game
        self.nodes_explored = 0
        self.nodes_pruned = 0
        self.tt_hits = 0
        self.transposition_table.clear()
        self.start_time = time.time()

        # Sync bitboards, live windows, and Zobrist hash in case grid was mutated directly
        game.board.ensure_synced()

        if game.first_move:
            center = game.board.size // 2
            return [(center, center)]

        moves = self.get_prioritized_moves(game, self.limit, player=c.AI)
        current_player = c.AI
        opponent = c.PLAYER

        # Immediate win check (1 or 2 stones)
        for i in range(len(moves)):
            x1, y1 = moves[i]
            if self.check_threat_at_position(game, x1, y1, current_player) >= 6:
                return [(x1, y1), moves[0] if moves[0] != (x1, y1) else moves[1]]

            self.set_stone(x1, y1, current_player)
            for j in range(i + 1, len(moves)):
                x2, y2 = moves[j]
                if self.check_threat_at_position(game, x2, y2, current_player) >= 6:
                    self.remove_stone(x1, y1)
                    return [(x1, y1), (x2, y2)]
            self.remove_stone(x1, y1)

        # Critical block check for opponent 5-in-a-row threats
        critical_threats = []
        for move in moves[:15]:
            x, y = move
            threat_level = self.check_threat_at_position(game, x, y, opponent)
            if threat_level >= 5:
                critical_threats.append((move, threat_level))

        if critical_threats:
            critical_threats.sort(key=lambda item: item[1], reverse=True)
            block1 = critical_threats[0][0]
            if len(critical_threats) > 1:
                block2 = critical_threats[1][0]
            else:
                block2 = moves[1] if moves[1] != block1 else moves[2]
            return [block1, block2]

        # Threat-Space Search (TSS) with Relevance Zones: find forced double-threat wins
        tss_moves = self._threat_space_search(game, current_player)
        if tss_moves is not None:
            return tss_moves

        # Build high-synergy root move pairs via two-stage decomposition and run Iterative Deepening
        root_pairs = self._generate_two_stage_pairs(game, moves, current_player)

        best_score = -math.inf
        best_moves = None
        orig_r, orig_c = game.last_row, game.last_col

        for current_depth in range(1, max(1, self.max_depth) + 1):
            # Move previous iteration's best pair to the front for immediate alpha cutoff
            if best_moves is not None:
                pv_pair = (best_moves[0], best_moves[1])
                if pv_pair in root_pairs:
                    root_pairs.remove(pv_pair)
                    root_pairs.insert(0, pv_pair)

            iter_best_score = -math.inf
            iter_best_moves = None
            alpha = -math.inf
            beta = math.inf

            for (x1, y1), (x2, y2) in root_pairs:
                self.set_stone(x1, y1, c.AI)
                self.set_stone(x2, y2, c.AI)

                score = self.alpha_beta(game, current_depth - 1, alpha, beta, False)

                self.remove_stone(x2, y2)
                self.remove_stone(x1, y1)
                game.last_row, game.last_col = orig_r, orig_c

                if score > iter_best_score:
                    iter_best_score = score
                    iter_best_moves = [(x1, y1), (x2, y2)]

                alpha = max(alpha, score)

            if iter_best_moves is not None:
                best_score = iter_best_score
                best_moves = iter_best_moves

        elapsed_time = time.time() - self.start_time
        print(f"==== Alpha Beta at depth {self.max_depth} ====")
        print(f"Nodes Explored: {self.nodes_explored:,}")
        print(f"Pruned {self.nodes_pruned:} times (TT Hits: {self.tt_hits:,})")
        print(f"Time Taken: {elapsed_time:.2f} seconds")
        print(f"Best Move Returned From AlphaBetaPurning Class: {best_moves}")
        print(f"Best Score: {best_score}")
        return best_moves if best_moves else [moves[0], moves[1]]

    @staticmethod
    def _threat_windows_for(game, player):
        """Return list of frozensets of empty cells for `player`'s 4/5-stone live windows."""
        board = game.board
        board.ensure_synced()
        grid = board.grid
        windows = board._windows
        p_idx = 0 if player == c.PLAYER else 1
        opp_idx = 1 - p_idx

        threat_sets = []
        for win_id, counts in board.live_windows.items():
            if counts[p_idx] in (4, 5) and counts[opp_idx] == 0:
                empties = frozenset((x, y) for x, y in windows[win_id] if grid[x][y] == c.EMPTY)
                if empties:
                    threat_sets.append(empties)
        return threat_sets

    @staticmethod
    def _relevance_zone_blocking_pairs(threat_sets):
        """Return 2-stone defensive pairs inside the Relevance Zone that block all `threat_sets`."""
        if not threat_sets:
            return []
        rz_cells = sorted(set().union(*threat_sets))

        # Single-cell blockers (cells hitting every threat window)
        common_cells = [cell for cell in rz_cells if all(cell in ts for ts in threat_sets)]
        if common_cells:
            return [(common_cells[0], other) for other in rz_cells if other != common_cells[0]][:4]

        # Two-cell blocking pairs inside the Relevance Zone
        valid_pairs = []
        for i in range(len(rz_cells)):
            c1 = rz_cells[i]
            remaining = [ts for ts in threat_sets if c1 not in ts]
            for j in range(i + 1, len(rz_cells)):
                c2 = rz_cells[j]
                if all(c2 in ts for ts in remaining):
                    valid_pairs.append((c1, c2))
                    if len(valid_pairs) >= 4:
                        return valid_pairs
        return valid_pairs

    def _threat_space_search(self, game, attacker):
        """Lightweight TSS pass: return a forcing pair if `attacker` creates an unblockable threat."""
        board = game.board
        board.ensure_synced()
        grid = board.grid
        windows = board._windows
        p_idx = 0 if attacker == c.PLAYER else 1
        opp_idx = 1 - p_idx

        # Collect empty cells from attacker's live 2/3-stone windows to build threats
        forcing_scores = {}
        for win_id, counts in board.live_windows.items():
            if counts[p_idx] >= 2 and counts[opp_idx] == 0:
                weight = counts[p_idx] * 10
                for cell in windows[win_id]:
                    if grid[cell[0]][cell[1]] == c.EMPTY:
                        forcing_scores[cell] = forcing_scores.get(cell, 0) + weight

        if len(forcing_scores) < 2:
            return None

        forcing_cells = [
            cell for cell, _ in sorted(forcing_scores.items(), key=lambda item: item[1], reverse=True)[:10]
        ]
        orig_r, orig_c = game.last_row, game.last_col
        opponent = self.opponent_of(attacker)

        try:
            for i in range(len(forcing_cells)):
                x1, y1 = forcing_cells[i]
                self.set_stone(x1, y1, attacker)
                for j in range(i + 1, len(forcing_cells)):
                    x2, y2 = forcing_cells[j]
                    self.set_stone(x2, y2, attacker)

                    # Only accept positions where opponent has no immediate winning counter-threat
                    opp_threats = self._threat_windows_for(game, opponent)
                    if not opp_threats:
                        att_threats = self._threat_windows_for(game, attacker)
                        if len(att_threats) >= 2 and not self._relevance_zone_blocking_pairs(att_threats):
                            self.remove_stone(x2, y2)
                            self.remove_stone(x1, y1)
                            game.last_row, game.last_col = orig_r, orig_c
                            return [(x1, y1), (x2, y2)]

                    self.remove_stone(x2, y2)
                self.remove_stone(x1, y1)
        finally:
            game.last_row, game.last_col = orig_r, orig_c

        return None

    def set_stone(self, x, y, stone):
        """Temporarily place a stone during search while keeping board state consistent."""
        self.game.board.place_move(x, y, stone)
        self.game.last_row = x
        self.game.last_col = y
        self.game._remove_move(x, y)

    def remove_stone(self, x, y):
        """Undo a temporary stone placement during search."""
        self.game.board.undo_move(x, y)
        self.game._add_move(x, y)
