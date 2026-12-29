"""
comparison.py
نقارن كل الاستراتيجيات على puzzles ما اتدربش ولا اتضبط عليها، ونرسم الـ charts.
Outputs: results/benchmark.csv, results/summary.json, results/*.png
"""
import csv
import json
import os
import random
import statistics

import heuristics
import optimization
import search_algorithms as search
from settings import RESULTS_FOLDER, TEST_DEPTHS, PUZZLES_PER_DEPTH, TEST_SEED


def build_strategies(learned, genes):
    """name -> function(puzzle) that solves it. Used by the comparison AND the window."""
    return {
        "BFS": lambda s: search.bfs(s),
        "UCS": lambda s: search.ucs(s),
        "A* (Misplaced)": lambda s: search.astar(s, heuristics.misplaced_tiles, "A* (Misplaced)"),
        "A* (Manhattan)": lambda s: search.astar(s, heuristics.manhattan, "A* (Manhattan)"),
        "Greedy (Manhattan)": lambda s: search.greedy(s, heuristics.manhattan, "Greedy (Manhattan)"),
        "Learned A* (MLP)": lambda s: search.astar(s, learned, "Learned A* (MLP)"),
        "Optimized Weighted A* (GA)": lambda s: optimization.solve_with_genes(s, genes, learned),
    }


def pick_test_puzzles(distance):
    tuning = set(optimization.tuning_puzzles(distance))          # never test on tuning puzzles
    rng = random.Random(TEST_SEED)
    puzzles = []
    for depth in TEST_DEPTHS:
        pool = [s for s in distance if distance[s] == depth and s not in tuning]
        puzzles += rng.sample(pool, PUZZLES_PER_DEPTH)
    return puzzles


def run_comparison(distance, learned, make_charts=True):
    genes, weights_data = optimization.load_best_genes()
    tests = pick_test_puzzles(distance)
    strategies = build_strategies(learned, genes)
    print("test puzzles:", len(tests))

    rows = []
    for name, solve in strategies.items():
        for state in tests:
            r = solve(state)
            rows.append(dict(algo=name, state="".join(map(str, state)), optimal=distance[state],
                             length=r.length, expanded=r.expanded, time_ms=r.time * 1000,
                             max_frontier=r.max_frontier))
        print("done", name)
    with open(os.path.join(RESULTS_FOLDER, "benchmark.csv"), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for name in strategies:
        mine = [r for r in rows if r["algo"] == name]
        summary[name] = dict(
            avg_length=statistics.mean(r["length"] for r in mine),
            avg_expanded=statistics.mean(r["expanded"] for r in mine),
            avg_time_ms=statistics.mean(r["time_ms"] for r in mine),
            avg_max_frontier=statistics.mean(r["max_frontier"] for r in mine),
            solution_quality=statistics.mean(r["optimal"] / r["length"] for r in mine),
            optimal_rate=sum(r["length"] == r["optimal"] for r in mine) / len(mine),
            success_rate=1.0)
    manhattan_nodes = summary["A* (Manhattan)"]["avg_expanded"]
    for values in summary.values():
        values["expanded_vs_manhattan"] = values["avg_expanded"] / manhattan_nodes
    with open(os.path.join(RESULTS_FOLDER, "summary.json"), "w") as file:
        json.dump(summary, file, indent=2)

    print(f"{'algorithm':30s}{'length':>8s}{'expanded':>11s}{'ms':>9s}{'optimal%':>10s}")
    for name, v in summary.items():
        print(f"{name:30s}{v['avg_length']:8.2f}{v['avg_expanded']:11.0f}{v['avg_time_ms']:9.1f}"
              f"{100 * v['optimal_rate']:9.0f}%")
    if make_charts:
        draw_charts(summary, weights_data)
    return summary


def draw_charts(summary, weights_data):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    short = [n.replace(" (", "\n(").replace("Optimized Weighted A*", "Optimized\nwA*") for n in names]
    colors = ["#9aa5b1", "#7b8794", "#e0a458", "#d1603d", "#8e6bbf", "#3e7cb1", "#2a9d8f"]

    def bar_chart(key, title, file_name, log_scale, ylabel):
        plt.figure(figsize=(9, 4.4))
        values = [summary[n][key] for n in names]
        bars = plt.bar(short, values, color=colors)
        if log_scale:
            plt.yscale("log")
        plt.title(title)
        plt.ylabel(ylabel)
        plt.xticks(fontsize=7)
        for bar, v in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.1f}" if v < 100 else f"{v:,.0f}",
                     ha="center", va="bottom", fontsize=8)
        plt.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_FOLDER, file_name), dpi=140)
        plt.close()

    bar_chart("avg_expanded", "Average nodes expanded (log scale)", "chart_nodes.png", True, "nodes")
    bar_chart("avg_time_ms", "Average execution time (log scale)", "chart_time.png", True, "ms")
    bar_chart("avg_length", "Average solution length (moves)", "chart_length.png", False, "moves")

    plt.figure(figsize=(6.5, 4))
    ga, hc = weights_data["GA"]["history"], weights_data["HC"]["history"]
    plt.plot(ga, marker="o", label="Genetic Algorithm")
    plt.plot(np.linspace(0, len(ga) - 1, len(hc)), hc, marker="s", label="Hill Climbing (3 restarts)")
    plt.yscale("log")
    plt.xlabel("generation / iteration (scaled)")
    plt.ylabel("best fitness (lower = better)")
    plt.title("Optimization convergence")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, "chart_optimization.png"), dpi=140)
    plt.close()

    data = np.load(os.path.join(RESULTS_FOLDER, "mlp_test_preds.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    pick = np.random.default_rng(0).choice(len(data["y"]), 4000, replace=False)
    axes[0].scatter(data["y"][pick] + np.random.default_rng(1).normal(0, .12, 4000),
                    data["p_mlp"][pick], s=4, alpha=.35)
    axes[0].plot([0, 31], [0, 31], "r--", lw=1)
    axes[0].set_xlabel("true optimal moves")
    axes[0].set_ylabel("predicted moves")
    axes[0].set_title("MLP prediction on UNSEEN states")
    with open(os.path.join(RESULTS_FOLDER, "model_report.json")) as file:
        report = json.load(file)
    axes[1].bar(list(report), [v["MAE"] for v in report.values()], color=["#9aa5b1", "#e0a458", "#2a9d8f"])
    axes[1].set_ylabel("MAE (moves)")
    axes[1].set_title("Regression models - test error")
    for i, v in enumerate(report.values()):
        axes[1].text(i, v["MAE"], f"{v['MAE']:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, "chart_learning.png"), dpi=140)
    plt.close()
    print("charts saved")
