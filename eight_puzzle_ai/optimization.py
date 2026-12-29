"""
optimization.py
Optimization: نضبط أوزان الـ evaluation function بتاعة Weighted A*

    f(n) = g(n) + w * ( a*Manhattan + b*Misplaced + c*MLP + d*LinearConflict )

الـ genes = [w, a, b, c, d]
الـ fitness (أقل = أحسن) = nodes / nodes_of_plain_A*  +  PENALTY * (solution_length / optimal - 1)
يعني بنوازن بين سرعة البحث وجودة الحل.

Two optimizers: Genetic Algorithm and Hill Climbing (with random restarts).
"""
import json
import random
import statistics

import heuristics
import search_algorithms
from settings import (WEIGHTS_FILE, WEIGHT_LIMITS, PENALTY_PER_EXTRA_MOVE, NUMBER_OF_TUNING_PUZZLES,
                      MIN_TUNING_DEPTH, MAX_NODES_WHILE_TUNING, GA_POPULATION, GA_GENERATIONS,
                      GA_MUTATION_CHANCE, GA_MUTATION_SIZE, HC_RESTARTS, HC_ROUNDS, HC_STEP_SIZE)

GENE_NAMES = ["w", "a_manhattan", "b_misplaced", "c_learned", "d_linconf"]
PLAIN_ASTAR_GENES = [1.0, 1.0, 0.0, 0.0, 0.0]          # = ordinary A* with Manhattan


def make_heuristic(genes, learned):
    """Blend the heuristics. The genes say how much to trust each one."""
    _, a, b, c, d = genes

    def combined(state):
        value = a * heuristics.manhattan(state) + b * heuristics.misplaced_tiles(state) \
                + d * heuristics.linear_conflict(state)
        if c > 1e-9:
            value += c * learned(state)
        return value
    return combined


def solve_with_genes(state, genes, learned, max_nodes=None):
    return search_algorithms.best_first(state, make_heuristic(genes, learned), h_weight=genes[0],
                                        algorithm_name="Optimized Weighted A*", max_nodes=max_nodes)


def tuning_puzzles(distance):
    """Hard puzzles used ONLY for tuning (they are removed from the final test)."""
    rng = random.Random(123)
    hard = [s for s in distance if distance[s] >= MIN_TUNING_DEPTH]
    return rng.sample(hard, NUMBER_OF_TUNING_PUZZLES)


def baseline_nodes(puzzles):
    """Average nodes of ordinary A* + Manhattan (the yardstick of the fitness)."""
    return statistics.mean(search_algorithms.astar(s, heuristics.manhattan).expanded for s in puzzles)


def fitness(genes, puzzles, distance, learned, base_nodes):
    """Lower = better. Returns (score, details)."""
    nodes, quality = [], []
    for state in puzzles:
        result = solve_with_genes(state, genes, learned, MAX_NODES_WHILE_TUNING)
        if not result.solved:
            return 1000.0, dict(nodes=MAX_NODES_WHILE_TUNING, quality=9.9)
        nodes.append(result.expanded)
        quality.append(result.length / distance[state])
    avg_nodes, avg_quality = statistics.mean(nodes), statistics.mean(quality)
    score = avg_nodes / base_nodes + PENALTY_PER_EXTRA_MOVE * (avg_quality - 1.0)
    return score, dict(nodes=avg_nodes, quality=avg_quality)


def keep_in_limits(genes):
    return [min(max(g, low), high) for g, (low, high) in zip(genes, WEIGHT_LIMITS)]


def random_genes(rng):
    return [rng.uniform(low, high) for low, high in WEIGHT_LIMITS]


def remember(score_function):
    """Wrap the fitness so the same genes are never evaluated twice."""
    saved = {}

    def cached(genes):
        key = tuple(round(g, 3) for g in genes)
        if key not in saved:
            saved[key] = score_function(genes)[0]
        return saved[key]
    return cached


def genetic_algorithm(score_function, seed=0, log=print):
    rng = random.Random(seed)
    score = remember(score_function)
    population = [PLAIN_ASTAR_GENES, [1.0, 0.0, 0.0, 1.0, 0.0]] + \
                 [random_genes(rng) for _ in range(GA_POPULATION - 2)]
    history = []
    for generation in range(GA_GENERATIONS):
        ranked = sorted(population, key=score)
        history.append(score(ranked[0]))
        log(f"  GA generation {generation:2d}  best fitness = {score(ranked[0]):.4f}  "
            f"genes = {[round(g, 2) for g in ranked[0]]}")
        next_generation = ranked[:2]                                    # elitism: keep the 2 best
        while len(next_generation) < GA_POPULATION:
            parent1 = min(rng.sample(population, 3), key=score)        # tournament selection
            parent2 = min(rng.sample(population, 3), key=score)
            mix = rng.random()
            child = [mix * x + (1 - mix) * y for x, y in zip(parent1, parent2)]   # blend crossover
            child = [g + rng.gauss(0, GA_MUTATION_SIZE) if rng.random() < GA_MUTATION_CHANCE else g
                     for g in child]                                    # mutation
            next_generation.append(keep_in_limits(child))
        population = next_generation
    best = min(population, key=score)
    return best, score(best), history


def hill_climbing(score_function, seed=0, log=print):
    rng = random.Random(seed)
    score = remember(score_function)
    history, best_genes, best_score = [], None, 1e9
    for restart in range(HC_RESTARTS):
        current = list(PLAIN_ASTAR_GENES) if restart == 0 else random_genes(rng)
        current_score = score(current)
        for _ in range(HC_ROUNDS):
            # try every gene a bit bigger and a bit smaller, take the best neighbour
            neighbours = []
            for i in range(5):
                for direction in (-1, 1):
                    candidate = list(current)
                    candidate[i] += direction * HC_STEP_SIZE
                    neighbours.append(keep_in_limits(candidate))
            best_neighbour = min(neighbours, key=score)
            if score(best_neighbour) < current_score - 1e-9:
                current, current_score = best_neighbour, score(best_neighbour)
            else:                                                       # stuck: try small random jumps
                jumps = [keep_in_limits([g + rng.gauss(0, HC_STEP_SIZE / 2) for g in current])
                         for _ in range(6)]
                best_jump = min(jumps, key=score)
                if score(best_jump) < current_score - 1e-9:
                    current, current_score = best_jump, score(best_jump)
            history.append(min(current_score, best_score))
        log(f"  Hill Climbing restart {restart}: fitness = {current_score:.4f}  "
            f"genes = {[round(g, 2) for g in current]}")
        if current_score < best_score:
            best_genes, best_score = current, current_score
    return best_genes, best_score, history


def run_optimization(distance, learned, log=print):
    puzzles = tuning_puzzles(distance)
    base = baseline_nodes(puzzles)
    score_function = lambda genes: fitness(genes, puzzles, distance, learned, base)
    log("Genetic Algorithm ...")
    ga_genes, ga_score, ga_history = genetic_algorithm(score_function, log=log)
    log("Hill Climbing ...")
    hc_genes, hc_score, hc_history = hill_climbing(score_function, log=log)
    if ga_score <= hc_score:
        best, best_score, winner = ga_genes, ga_score, "GA"
    else:
        best, best_score, winner = hc_genes, hc_score, "HC"
    output = dict(best=dict(zip(GENE_NAMES, best)), winner=winner, fitness=best_score,
                  GA=dict(genes=dict(zip(GENE_NAMES, ga_genes)), fitness=ga_score, history=ga_history),
                  HC=dict(genes=dict(zip(GENE_NAMES, hc_genes)), fitness=hc_score, history=hc_history),
                  lambda_=PENALTY_PER_EXTRA_MOVE, baseline_nodes=base)
    with open(WEIGHTS_FILE, "w") as file:
        json.dump(output, file, indent=2)
    log(f"Winner: {winner}")
    return output


def load_best_genes():
    with open(WEIGHTS_FILE) as file:
        data = json.load(file)
    return [data["best"][name] for name in GENE_NAMES], data
