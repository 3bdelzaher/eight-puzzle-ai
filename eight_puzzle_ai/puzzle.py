"""
puzzle.py
أساسيات اللعبة: الـ goal، الحركات، وفحص هل الـ puzzle ينفع يتحل.
The puzzle is a tuple of 9 numbers read row by row. 0 = the empty space.
"""
import random

GOAL = (1, 2, 3,
        4, 5, 6,
        7, 8, 0)

# Where each tile belongs in the goal: tile -> (row, column)
GOAL_POSITION = {tile: divmod(GOAL.index(tile), 3) for tile in range(1, 9)}

# For every cell: which cells the empty space can move to (and the name of that move)
MOVES_FROM = []
for cell in range(9):
    row, column = divmod(cell, 3)
    options = []
    if row > 0:
        options.append((cell - 3, "Up"))
    if row < 2:
        options.append((cell + 3, "Down"))
    if column > 0:
        options.append((cell - 1, "Left"))
    if column < 2:
        options.append((cell + 1, "Right"))
    MOVES_FROM.append(options)


def neighbors(state):
    """Every puzzle reachable by one move. Returns a list of (new_state, move_name)."""
    empty = state.index(0)
    result = []
    for new_cell, move_name in MOVES_FROM[empty]:
        new_state = list(state)
        new_state[empty], new_state[new_cell] = new_state[new_cell], new_state[empty]
        result.append((tuple(new_state), move_name))
    return result


def is_valid(state):
    """Must contain each of 0..8 exactly once."""
    return len(state) == 9 and sorted(state) == list(range(9))


def is_solvable(state):
    """Half of all puzzles are impossible. Solvable <=> number of inversions is even."""
    tiles = [t for t in state if t != 0]
    inversions = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                inversions += 1
    return inversions % 2 == 0


def random_state():
    """A random puzzle that can be solved."""
    while True:
        tiles = list(range(9))
        random.shuffle(tiles)
        if is_solvable(tuple(tiles)):
            return tuple(tiles)


def scramble(number_of_moves):
    """Start from the goal and make random moves (never undoing the last move)."""
    state, previous = GOAL, None
    for _ in range(number_of_moves):
        options = [s for s, _ in neighbors(state) if s != previous]
        previous, state = state, random.choice(options)
    return state


def print_puzzle(state):
    """Print the 3x3 grid (the empty space is shown as a dot)."""
    for row in range(3):
        print("   " + " ".join("." if t == 0 else str(t) for t in state[row * 3: row * 3 + 3]))
