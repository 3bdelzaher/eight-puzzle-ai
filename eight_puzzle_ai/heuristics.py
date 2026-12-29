"""
heuristics.py
الـ heuristic = تخمين المسافة المتبقية للـ goal. الـ search بيستخدمه عشان يختار يفتح انهي puzzle.
"""
from puzzle import GOAL, GOAL_POSITION


def no_heuristic(state):
    """Always 0 ("no idea"). Used by UCS."""
    return 0


def misplaced_tiles(state):
    """Count the tiles that are not in their goal cell."""
    count = 0
    for cell in range(9):
        if state[cell] != 0 and state[cell] != GOAL[cell]:
            count += 1
    return count


def manhattan(state):
    """For every tile: |row difference| + |column difference| from its goal cell, summed."""
    total = 0
    for cell in range(9):
        tile = state[cell]
        if tile != 0:
            goal_row, goal_column = GOAL_POSITION[tile]
            total += abs(cell // 3 - goal_row) + abs(cell % 3 - goal_column)
    return total


def linear_conflict(state):
    """Manhattan + 2 for every pair of tiles in their goal row/column but in the wrong order."""
    total = manhattan(state)
    for line in range(3):
        for first in range(3):
            for second in range(first + 1, 3):
                # --- rows
                a, b = state[line * 3 + first], state[line * 3 + second]
                if a and b and GOAL_POSITION[a][0] == line and GOAL_POSITION[b][0] == line \
                        and GOAL_POSITION[a][1] > GOAL_POSITION[b][1]:
                    total += 2
                # --- columns
                a, b = state[first * 3 + line], state[second * 3 + line]
                if a and b and GOAL_POSITION[a][1] == line and GOAL_POSITION[b][1] == line \
                        and GOAL_POSITION[a][0] > GOAL_POSITION[b][0]:
                    total += 2
    return total
