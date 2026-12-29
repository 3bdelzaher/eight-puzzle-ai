"""
main.py
شغّل الملف ده عشان تعيد المشروع كله من الأول (بالترتيب):

  settings.py          -> الأرقام اللي ممكن تتغير
  puzzle.py            -> قواعد اللعبة
  heuristics.py        -> Misplaced / Manhattan / Linear Conflict
  search_algorithms.py -> BFS, UCS, A*, Greedy, Weighted A*
  machine_learning.py  -> Linear / Random Forest / MLP
  optimization.py      -> Genetic Algorithm + Hill Climbing
  comparison.py        -> المقارنة + الـ charts
  gui.py               -> الواجهة التفاعلية (python gui.py)

Run:  python main.py            (full run, a few minutes)
      python main.py --compare  (only the final comparison, uses the saved models)
"""
import sys

import machine_learning
import optimization
import comparison
from puzzle import print_puzzle, random_state


def main():
    only_compare = "--compare" in sys.argv

    print("=" * 60)
    print("STEP 1: Learning (train 3 models, measure error on unseen puzzles)")
    print("=" * 60)
    if only_compare:
        print("skipped (using models/mlp_heuristic.json)")
        distance = machine_learning.exact_distance_table()
    else:
        distance = machine_learning.train_and_save()
    learned = machine_learning.LearnedHeuristic()

    print("\n" + "=" * 60)
    print("STEP 2: Example puzzle")
    print("=" * 60)
    example = random_state()
    print_puzzle(example)
    print(f"true moves = {distance[example]}   ML prediction = {learned(example):.1f}")

    print("\n" + "=" * 60)
    print("STEP 3: Optimization (Genetic Algorithm + Hill Climbing)")
    print("=" * 60)
    if only_compare:
        print("skipped (using models/best_weights.json)")
    else:
        optimization.run_optimization(distance, learned)

    print("\n" + "=" * 60)
    print("STEP 4: Compare all strategies on unseen puzzles")
    print("=" * 60)
    comparison.run_comparison(distance, learned)


if __name__ == "__main__":
    main()
