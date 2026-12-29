"""
search_algorithms.py
خوارزميات البحث: BFS, UCS, A*, Greedy, Weighted A*.
"""
import heapq
import time
from collections import deque

from puzzle import GOAL, neighbors
from heuristics import no_heuristic


class Result:
    """Everything we report about one search run."""

    def __init__(self, algorithm_name):
        self.algo = algorithm_name
        self.solved = False
        self.path = []            # list of states from start to goal
        self.moves = []           # names of the moves
        self.length = None        # number of moves in the solution
        self.expanded = 0         # nodes expanded (the main measure of search effort)
        self.generated = 0        # nodes created
        self.max_frontier = 0     # biggest size of the waiting list (memory)
        self.time = 0.0           # seconds

    def as_dict(self):
        return dict(algo=self.algo, solved=self.solved, length=self.length,
                    expanded=self.expanded, generated=self.generated,
                    max_frontier=self.max_frontier, time_ms=round(self.time * 1000, 2),
                    moves=self.moves, path=[list(p) for p in self.path])


def build_path(came_from, goal_state):
    """Walk backwards from the goal to the start."""
    path, moves = [], []
    state = goal_state
    while state is not None:
        path.append(state)
        state, move = came_from[state]
        if move:
            moves.append(move)
    path.reverse()
    moves.reverse()
    return path, moves


def finish(result, start_time):
    result.time = time.perf_counter() - start_time
    result.length = len(result.moves) if result.solved else None
    return result


def bfs(start, max_nodes=None):
    """BFS: all puzzles 1 move away, then 2 moves away, ... Always shortest, but opens a LOT."""
    result = Result("BFS")
    start_time = time.perf_counter()
    came_from = {start: (None, None)}
    queue = deque([start])
    while queue:
        result.max_frontier = max(result.max_frontier, len(queue))
        state = queue.popleft()
        result.expanded += 1
        if state == GOAL:
            result.path, result.moves = build_path(came_from, state)
            result.solved = True
            break
        if max_nodes and result.expanded >= max_nodes:
            break
        for new_state, move in neighbors(state):
            if new_state not in came_from:
                came_from[new_state] = (state, move)
                queue.append(new_state)
                result.generated += 1
    return finish(result, start_time)


def best_first(start, heuristic=no_heuristic, h_weight=1.0, g_weight=1.0,
               algorithm_name="A*", max_nodes=None):
    """
    One function for 4 algorithms. The puzzle with the LOWEST score is opened first:
        score = g_weight * (moves so far) + h_weight * (heuristic guess)

        UCS         : heuristic = no_heuristic
        A*          : g_weight = 1, h_weight = 1
        Greedy      : g_weight = 0                 (fast, not optimal)
        Weighted A* : h_weight > 1                 (faster, maybe longer)
    """
    result = Result(algorithm_name)
    start_time = time.perf_counter()
    moves_so_far = {start: 0}
    came_from = {start: (None, None)}
    done = set()
    counter = 0                                    # breaks ties in the heap
    frontier = [(h_weight * heuristic(start), 0, counter, start)]
    while frontier:
        result.max_frontier = max(result.max_frontier, len(frontier))
        _, g, _, state = heapq.heappop(frontier)
        if state in done or g > moves_so_far[state]:
            continue                               # old entry, skip
        done.add(state)
        result.expanded += 1
        if state == GOAL:
            result.path, result.moves = build_path(came_from, state)
            result.solved = True
            break
        if max_nodes and result.expanded >= max_nodes:
            break
        for new_state, move in neighbors(state):
            new_g = g + 1
            if new_state not in moves_so_far or new_g < moves_so_far[new_state]:
                moves_so_far[new_state] = new_g
                came_from[new_state] = (state, move)
                counter += 1
                result.generated += 1
                score = g_weight * new_g + h_weight * heuristic(new_state)
                heapq.heappush(frontier, (score, new_g, counter, new_state))
    return finish(result, start_time)


def ucs(start, max_nodes=None):
    """UCS = A* with a heuristic that always says 0. (Same as BFS when every move costs 1.)"""
    return best_first(start, no_heuristic, algorithm_name="UCS", max_nodes=max_nodes)


def astar(start, heuristic, name="A*", max_nodes=None):
    return best_first(start, heuristic, algorithm_name=name, max_nodes=max_nodes)


def greedy(start, heuristic, name="Greedy", max_nodes=None):
    return best_first(start, heuristic, g_weight=0, algorithm_name=name, max_nodes=max_nodes)
