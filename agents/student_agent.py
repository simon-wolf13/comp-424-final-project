
"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, render_text, LINES)
from constants import *
import constants 
import numpy as np
import time
import math
import traceback

PRUNING_TIME = 0.5
TIME_BUDGET = 1.6
PRUNING = True
RNG = np.random.default_rng()
MAX_DEPTH = 15
SCORE_WEIGHT = 20
DRAW_VALUE = 0.4    
FORK_ATTACK_TIME = 0.25   
FORK_DEFENSE_TIME = 0.4  

SIZE_Weight = {SMALL: 1, MEDIUM: 1.5, LARGE: 2}

def reward_function(winner, me):
    if winner == PLAYER_1:
        return 1
    elif winner == PLAYER_2:
        return 0
    else:
        return DRAW_VALUE if me == PLAYER_1 else 1 - DRAW_VALUE


def apply_fast(board, reserves, player, move):
    """Play a move already known to be legal, changing the arrays
    in place. Same effect as helpers.execute_move, without re-checking that the move is legal."""
    if move.src is None:
        reserves[player, move.size] -= 1
    else:
        board[move.src[0], move.src[1], move.size] = EMPTY
    board[move.dest[0], move.dest[1], move.size] = player

def line_has_obstacle(owners, line):
    for (r,c) in line:
        if owners[r][c] == OBSTACLE:
            return True
    return False

def largest_tile_player(player, reserves,owners, sizes, exclude=()):
    ''' Find max size avaliable in player reserves or movable from the board.
        Board pieces on cells in `exclude` are skipped'''

    max_size = -1

    if reserves[player, LARGE] != 0:
        return LARGE
    elif reserves[player, MEDIUM] != 0:
        max_size = MEDIUM
    elif reserves[player, SMALL] != 0:
        max_size = SMALL

    if constants.ALLOW_MOVES: #only run if moving tiles is allowed
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                size = sizes[r][c]
                if owners[r][c] != player or (r, c) in exclude:
                    continue
                elif size == LARGE:
                    return LARGE
                elif size > max_size:
                    max_size = size
    return max_size

def complete_line(owners, p):
    """ Squares that would complete one of player p's lines (p tops every other square of it).
        `owners` is the owners grid as nested Python lists (top_view(board)[0].tolist()),
        which is much faster to index than the numpy array."""
    l = constants.WIN_LENGTH
    winning = set()
    for lines in LINES[l]:
        count = 0
        for (r,c) in lines:
            if owners[r][c] == p:
                count += 1
        if count == l-1:
            for (r,c) in lines:
                if owners[r][c] != OBSTACLE and owners[r][c] != p:
                    winning.add((r,c))
    return winning

def threat_squares(board, reserves, p):
    """The squares where player p has a move that wins at once (verified with check_winner,
    so a move that uncovers an opponent line does not count)."""
    candidates = complete_line(top_view(board)[0].tolist(), p)
    if not candidates:
        return set()
    found = set()
    for mv in get_valid_moves(board, reserves, p):
        if mv.dest in candidates and mv.dest not in found:
            b, r = copy_state(board, reserves)
            apply_fast(b, r, p, mv)
            if check_winner(b, p) == p:
                found.add(mv.dest)
    return found


def wins_now(board, reserves, p):
    """True if player p (to move) has a move that wins at once."""
    candidates = complete_line(top_view(board)[0].tolist(), p)
    if not candidates:
        return False
    for mv in get_valid_moves(board, reserves, p):
        if mv.dest in candidates:
            b, r = copy_state(board, reserves)
            apply_fast(b, r, p, mv)
            if check_winner(b, p) == p:
                return True
    return False


def is_forced_win(board, reserves, attacker, deadline):
    """The defender is to move. True if EVERY defender reply leaves the attacker
    a move that wins at once (a fork: the defender cannot stop both threats).
    Returns False if the deadline passes before this is proven."""
    defender = 3 - attacker
    replies = get_valid_moves(board, reserves, defender)
    if not replies:
        return bool(constants.ALLOW_MOVES)      # no legal move: the defender loses
    for mv in replies:
        if time.perf_counter() > deadline:
            return False
        b, r = copy_state(board, reserves)
        apply_fast(b, r, defender, mv)
        w = check_winner(b, defender)
        if w == defender:
            return False                        # the defender wins first
        if w == attacker:
            continue                            # the reply uncovered the attacker's line
        if not wins_now(b, r, attacker):
            return False                        # this reply stops every threat
    return True


def can_complete_line(player, line, owners, sizes, reserves):
    """True if `player` owns all but one cell of `line` and has a piece (from the reserve,
    or on the board outside this line) big enough to go on the missing cell."""
    gap = None
    for (r, c) in line:
        if owners[r][c] != player:
            if gap is not None:
                return False
            gap = (r, c)
    if gap is None:
        return False
    gap_size = sizes[gap[0]][gap[1]]  # -1 when empty
    reach = largest_tile_player(player, reserves, owners, sizes, exclude=line)
    return reach > gap_size


def score_line(line, owners, sizes,to_move, reserves):
    """ Scores how promising a line is for PLAYER 1 based on 
        number of tiles, size of tiles, and avaliable tiles.

        To match other functions scored using P1 as reference frame.
    """
    length = len(line)
    p1_pieces = 0
    p1_weight = 0
    p2_weight = 0
    p2_pieces = 0

    for (r,c) in line:
        owner = owners[r][c]
        size = sizes[r][c]
        if owner == PLAYER_1:
            p1_pieces += 1
            p1_weight += SIZE_Weight[size]
        elif owner == PLAYER_2:
            p2_pieces += 1
            p2_weight += SIZE_Weight[size]

    score = 0.0
  

    if p1_pieces > 0 and p2_pieces == 0:
        #exponentiate score with more pieces but reduce if pieces small
        score += (3 **p1_pieces - 1) * p1_weight/p1_pieces
    elif p1_pieces == 0 and p2_pieces > 0:
        score -= (3**p2_pieces - 1) *p2_weight/p2_pieces


    if p1_pieces == (length - 1) and can_complete_line(PLAYER_1, line, owners, sizes, reserves):
            #Next move can win p1 the game, still favorable if not their move
            score+= 40 if to_move == PLAYER_1 else 10
    
    if p2_pieces == (length - 1) and can_complete_line(PLAYER_2, line, owners, sizes, reserves):
            score-=40 if to_move == PLAYER_2 else 10


    return score
    
        

def evaluate_state(board, reserves, p_to_move):
    """Evaluate the state and return a score for the current player.
    
       Returns score from perspective of player 1"""

    owners, sizes = top_view(board)
    l = constants.WIN_LENGTH
    owners = owners.tolist()
    sizes = sizes.tolist()

    score = 0.0

    for line in LINES[l]:
        if line_has_obstacle(owners, line):
            continue

        score += score_line(line, owners, sizes, p_to_move, reserves)

    score += SIZE_Weight[LARGE] * reserves[PLAYER_1, LARGE]
    score -= SIZE_Weight[LARGE] * reserves[PLAYER_2, LARGE]

    return score

    
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        ITERATIONS = 100
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.myturns = 0
        self.mcts = MCTS()

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """

        # PLAN : Use random_agent.py for default policy, we can improve on default policy later. 

        #print("RUNNING: PRUNING =", PRUNING, "TIME_BUDGET =", TIME_BUDGET)
        #print("Win Length =", constants.WIN_LENGTH)

        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        ply = 2* self.myturns + (player - 1)
        self.myturns += 1
        self.mcts.me = player   # rewards for draws depend on which player we are
        try:
            current_state = State(board, reserves, player, opponent, ply)
            if PRUNING:
                forced_mv, safe_moves = self.root_pruning(current_state, start)
            else:
                forced_mv, safe_moves = None, get_valid_moves(board, reserves, player)

            if forced_mv is not None:
                return forced_mv
            if safe_moves and PRUNING:
                # A move that creates threats the opponent cannot all stop wins the game: play it.
                fork_mv = self.find_fork(safe_moves, player, ply)
                if fork_mv is not None:
                    return fork_mv
                # Drop moves that let the opponent build such a fork against us.
                safe_moves = self.avoid_opponent_forks(safe_moves, player, ply)
            if safe_moves:
                if (self.mcts.root == None):
                    # If root is none we start tree from scratch
                    self.mcts.root = Node(current_state)
                else:
                    #print("Current state : \n"  , current_state)
                    #print("Root state: \n"  , self.mcts.root.state)
                    #print("Root move: " , self.mcts.root.move)
                    #print("Root children : ", len(self.mcts.root.children))
                    self.mcts.find_state(current_state)
                # mcts = MCTS(root_state, safe_moves).Tree_policy(time_limit=start + TIME_BUDGET)
                move = self.mcts.get_move(safe_moves, time_limit = start + TIME_BUDGET)
                return move
        except Exception as e:
            traceback.print_exc()
            return random_move(board, reserves, player)
        return random_move(board, reserves, player)


    def root_pruning(self, state, start):
        """Prune the root node the MCTS tree by removing children that are losing moves for the current player."""
        moves = get_valid_moves(state.board, state.reserves, state.player)
        if not moves:
            return None, []
        if len(moves) == 1:
            return moves[0], [] #only one valid option

        candidate_moves = []
        for mv in moves:
            child = state.copy()
            child.apply_move(mv)
            
            is_winner = check_winner(child.board,state.player)
            if is_winner ==state.player:
                return mv, []
            if is_winner==state.opponent:
                continue

            candidate_moves.append((mv, child))

        if not candidate_moves:
            return moves[0], []

        safe = []
        for i, (mv, child) in enumerate(candidate_moves):
            if time.perf_counter() - start > PRUNING_TIME:
                safe.extend(candidate_moves[i:])
                print("pruning timed out after", i, "of", len(candidate_moves), "moves")
                break
            if not self.opponent_wins_next(child):
                safe.append((mv, child))

        if not safe:
            return candidate_moves[0][0], []

        return None, safe


    def find_fork(self, safe_moves, player, ply):
        """Return a safe move after which we win by force, or None. Moves that create more threats are tried first."""
        # We must still be able to win before the turn limit: our move, their reply, our win.
        if ply + 2 >= MAX_PLIES:
            return None
        deadline = time.perf_counter() + FORK_ATTACK_TIME
        scored = []
        for mv, child in safe_moves:
            if time.perf_counter() > deadline:
                break
            n = len(threat_squares(child.board, child.reserves, player))
            if n:
                scored.append((n, mv, child))
        scored.sort(key=lambda t: -t[0])
        for n, mv, child in scored:
            if time.perf_counter() > deadline:
                break
            if is_forced_win(child.board, child.reserves, player, deadline):
                return mv
        return None

    def avoid_opponent_forks(self, safe_moves, player, ply):
        """Remove moves after which the opponent has a reply that forks us (creates at least two
        winning squares that we cannot all stop). If every move allows a fork, or the time runs
        out, the moves not proven bad are kept."""
        opponent = 3 - player
        if ply + 3 >= MAX_PLIES:
            return safe_moves
        deadline = time.perf_counter() + FORK_DEFENSE_TIME
        kept = []
        for i, (mv, child) in enumerate(safe_moves):
            if time.perf_counter() > deadline:
                kept.extend(safe_moves[i:])         # not checked: keep them
                break
            if not self.opponent_can_fork(child, opponent, deadline):
                kept.append((mv, child))
        return kept if kept else safe_moves

    def opponent_can_fork(self, state, opponent, deadline):
        """state: the position after our move, opponent to move. True if some opponent reply
        creates two or more winning squares and leaves us no defence."""
        me = 3 - opponent
        for mv in get_valid_moves(state.board, state.reserves, opponent):
            if time.perf_counter() > deadline:
                return False
            b, r = copy_state(state.board, state.reserves)
            apply_fast(b, r, opponent, mv)
            if check_winner(b, opponent) != 0:
                continue        # an immediate win was ruled out already; a reveal of our line is good for us
            # Cheap filter: one threat square can be taken by us, so a fork needs at least two.
            candidates = complete_line(top_view(b)[0].tolist(), opponent)
            if len(candidates) < 2:
                continue
            if len(threat_squares(b, r, opponent)) < 2:
                continue
            if wins_now(b, r, me):
                continue        # we would win first
            if is_forced_win(b, r, opponent, deadline):
                return True
        return False

    def opponent_wins_next(self, state):
        """Check if the opponent can win in their next move."""
        p = state.player #from perspective of the opponent
        # Only a move onto a square that completes one of their lines can win at once.
        winning_squares = complete_line(top_view(state.board)[0].tolist(), p)
        if not winning_squares:
            return False
        for opponent_move in get_valid_moves(state.board, state.reserves, p):
            if opponent_move.dest not in winning_squares:
                continue
            b,r  = copy_state(state.board, state.reserves)
            apply_fast(b, r, p, opponent_move)
            if check_winner(b,p) == p:
                return True
        return False

        
class MCTS:

    def __init__(self):
        # root init is done in "step"
        self.root =  None
        self.me = PLAYER_1      # our player number, set in StudentAgent.step
        self.rng = np.random.default_rng()
        # self.root.untried_moves = [] 
        #for mv, child in root_moves:
        #    self.root.children.append(Node(child, parent=self.root, move=mv))


    def get_move(self, safe_moves, time_limit):
        #TODO : implement move pruning (safe moves are being passed, but not being used currently). Need to remove every child node of the root from the tree before calling TP
        #HACK : passing an argument for max iter forces that many iterations, keep at 0 for time constraint
        if PRUNING:
            self.prune_root(set(mv for mv, _ in safe_moves))
        return self.Tree_policy(time_limit, max_iter = 0)


    def prune_root(self, allowed):
        root = self.root
        root.get_untried_moves()

        root.untried_moves = [mv for mv in root.untried_moves if mv in allowed]

        kept_children = []

        for child in root.children:
            if child.move in allowed:
                kept_children.append(child)

        root.children = kept_children



    def Tree_policy(self, time_limit, max_iter = 0):
        # Keep the iteration logic, we need it to debug, don't pass an arg for submission
        iterations = 0
        while (time.perf_counter() < time_limit or iterations < max_iter):
            curr = self.select_node()
            result = self.truncated_rollout(curr)
            self.backpropagate(curr, result)
            iterations += 1
    
        #print("tree size", self.root.count_nodes())
        best_move_node = self.select_best_move()
        self.set_new_root(best_move_node)
        #print(" iterations", iterations)

        return best_move_node.move

    def set_new_root(self, node):
        """Sets the chosen node (must be child of root) as the new root"""
        assert node.parent is self.root
        self.root = node
        node.parent = None

    def find_state(self, current_state) -> bool:
        """Finds state amongst root children and sets it, If we have not anticipated the move, discard current tree and start from scratch
        Returns true if state was found, false if we discard"""
        for child in self.root.children:
            if child.state == current_state:
                self.set_new_root(child)
                return True
        self.root = Node(current_state)
        return False

    def select_node(self):
        current = self.root
        while not current.over:
            current.get_untried_moves()
            if current.untried_moves:
                return current.expand()
            if not current.children:
                return current
            current = max(current.children, key=lambda c: c.get_node_score())
        return current

    def backpropagate(self, node, reward):

        "'Award points to nodes depending on if terminal node is winning for that player'"

        mover = node.state.opponent #opponent of the node's player is the one who made the last move
        reward_node = reward if mover == PLAYER_1 else 1 - reward

        while node is not None:
            node.visits += 1
            node.wins += reward_node
            reward_node = 1 - reward_node  # Switch perspective between players
            node = node.parent
    
    def select_best_move(self):
        """Selects the best child of the root"""
        # We don't use score here since we are uninterested in exploration 
        return max(self.root.children, key=lambda c: (c.visits))

    
    def truncated_rollout(self, curr):
        #TODO : Implement and test
        """Rollout strategy with eval function after a couple of moves played. Eval function needs to account for : 
        pieces in a row
        Covered pieces
        Pieces in reserve
        """
        if (curr.over):
            return reward_function(curr.winner, self.me)

        state = curr.state.copy()
        for _ in range(MAX_DEPTH):
            if state.ply >= MAX_PLIES:
                return reward_function(0, self.me)     # turn limit reached: draw
            move = self.rollout_move(state)
            if move is None:
                return reward_function(state.opponent, self.me)
            state.apply_move(move)
            winner = check_winner(state.board, state.opponent)
            if winner != 0:
                return reward_function(winner, self.me)


        score = evaluate_state(state.board, state.reserves, state.player) / SCORE_WEIGHT
        score = max(-20.0, min(20.0, score)) #prevent under/overflow
        score_to_0_1 = 1 / (1 + math.exp(-score))
        return score_to_0_1

    def rollout_move(self, state):
        """Pick the rollout move for the player to move"""
        moves = get_valid_moves(state.board, state.reserves, state.player)
        if not moves:
            return None

        player, opponent = state.player, state.opponent
        owners = top_view(state.board)[0].tolist()

        # 1. win at once
        winning_squares = complete_line(owners, player)
        if winning_squares:
            for mv in moves:
                if mv.dest in winning_squares and self.result_after(state, mv) == player:
                    return mv

        # 2. block: take a square that would complete an opponent line
        threats = complete_line(owners, opponent)
        if threats:
            blocks = [mv for mv in moves if mv.dest in threats]
            n = len(blocks)
            if n:
                first = int(self.rng.integers(n))       # try them in a random order
                for i in range(n):
                    mv = blocks[(first + i) % n]
                    if self.result_after(state, mv) != opponent:
                        return mv

        # 3. random, but don't lift a piece that uncovers an opponent line (rule 26)
        for _ in range(4):
            mv = moves[int(self.rng.integers(len(moves)))]
            if mv.src is None or not self.uncovers(state.board, mv, opponent) \
                    or self.result_after(state, mv) != opponent:
                return mv
        return mv

    def uncovers(board, mv, opponent):
        """True if lifting the piece of board move mv shows an opponent piece underneath.
        Only then can the move hand the opponent a line, so only then is the full check needed."""
        r, c = mv.src
        for s in range(mv.size - 1, -1, -1):
            if board[r, c, s] != EMPTY:
                return board[r, c, s] == opponent
        return False

    def result_after(state, mv):
        """Winner (0, 1 or 2) right after state.player plays mv; the state is not changed."""
        b, r = copy_state(state.board, state.reserves)
        apply_fast(b, r, state.player, mv)
        return check_winner(b, state.player)
        



    

    def random_rollout(self, curr):
        """plays random moves for both sides until we reach the end of a game, returns the winning player's number"""
        state = curr.state.copy()
        for i in range(100 - state.ply):
            # Bad, random move checks all available moves, very expensive
            move = random_move(state.board, state. reserves, state.player, self.rng)

            if move is None:
                return state.opponent # Player to move has no legal moves => they lost

            state.apply_move(move)
            winner = check_winner(state.board, state.opponent)
            if winner != 0:
                return reward_function(winner, self.me)

        endgame = check_endgame(state.board, state.reserves, state.player, state.ply)
        return endgame[1]


class Node:
    """A node representing a state in the Monte Carlo search tree."""
    C =0.5

    def __init__(self, state, parent=None, move=None):
        self.state : State = state
        self.parent  : Node = parent
        self.move = move
        self.children :list [Node]= []
        self.score = 0
        self.wins = 0
        self.visits = 0
        # TODO : Get rid of this, a new rng for every node is crazy expensive, use one for MCTS and pass maybe, or a global one. Just not a new one every time.
        self.rng = RNG

        self._winner = None
        self._over = None
        self.untried_moves = None #only generate untried moves when we need to expand the node

    @property
    def over(self) -> bool: 
        if self._over == None:
            self._over, self._winner , _ = check_endgame(self.state.board, self.state.reserves, self.state.player, self.state.ply)
        return self._over
    @property
    def winner(self) -> int:
        if self._winner == None:
            self._over, self._winner , _ = check_endgame(self.state.board, self.state.reserves, self.state.player, self.state.ply)
        return self._winner

    def get_untried_moves(self):
        if self.untried_moves is None:
            moves = get_valid_moves(self.state.board, self.state.reserves, self.state.player)
            self.untried_moves = list(moves) if moves else [None]



    def get_node_score(self):
        if self.visits ==0:
            return float('inf') #unvisited nodes are prioritized
        reward = self.wins / self.visits
        score = reward + self.C * math.sqrt((math.log(self.parent.visits))/(self.visits))
        return score


    def expand(self):
        """Creates a new node with an untried move from state, returns it"""
        i = int(self.rng.integers(0, len(self.untried_moves)))
        move = self.untried_moves.pop(i)
        new_state = self.state.copy()
        new_state.apply_move(move)
        new_node = Node(new_state, parent=self, move=move)
        self.children.append(new_node)
        return new_node


    def isTerminal(self):
        """returns True if this node corresponds to the end of the game"""
        return self.state.isTerminal()

    def count_nodes(self):
        if not self.children: return 1
        children = 0
        for child in self.children:
            children += child.count_nodes()
        return 1 + children


    
class State:
    def __init__(self,board, reserves, player, opponent, ply):
        self.board = board
        self.reserves = reserves
        self.player = player
        self.opponent = opponent
        self.ply = ply

    def __eq__(self, other):
        """Checks if two State objects are functionaly identical"""
        # Needed for checking if we are in the right state when changing the root
        if not isinstance(other, State):
            raise NotImplemented
        return (
            self.player == other.player
            and np.array_equal(self.board, other.board)
            and np.array_equal(self.reserves, other.reserves)
        )
    def __str__(self):
        return render_text(self.board, self.reserves)
    
    def copy(self):
        # built in copy state method
        board_copy, reserves_copy = copy_state(self.board, self.reserves)
        new_state = State(board_copy, reserves_copy, self.player, self.opponent, self.ply)
        return new_state

    def apply_move(self, move):
        if move is not None:
            apply_fast(self.board, self.reserves, self.player, move)   # moves come from get_valid_moves
        tmp = self.player
        self.player = self.opponent
        self.opponent = tmp
        self.ply +=1

    def isTerminal(self):
        """returns True if this state corresponds to the end of the game"""
        return check_endgame(self.board, self.reserves, self.player, self.ply)






        
            
               



        

        
