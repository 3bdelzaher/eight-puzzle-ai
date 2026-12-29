"""
machine_learning.py
Supervised learning: موديل بيبص على puzzle ويتوقع كام حركة فاضلة للـ goal.

Labels   : exact answers from a backward BFS from the goal (all 181,440 solvable puzzles)
Features : 84 numbers = 81 (which tile is in which cell) + Manhattan + Misplaced + Linear Conflict
Models   : Linear Regression, Random Forest, MLP (neural network)
The MLP is saved as JSON and run with plain numpy, so it is fast enough to sit inside A*.
"""
import json
import os
import random
import time
from collections import deque

import numpy as np

import heuristics
from puzzle import GOAL, neighbors
from settings import (MODEL_FILE, RESULTS_FOLDER, NUMBER_OF_TRAINING_STATES, NUMBER_OF_TEST_STATES,
                      MLP_LAYERS, RANDOM_FOREST_TREES, RANDOM_SEED)


def exact_distance_table():
    """Backward BFS from the goal: the TRUE number of moves for every solvable puzzle."""
    distance = {GOAL: 0}
    queue = deque([GOAL])
    while queue:
        state = queue.popleft()
        for new_state, _ in neighbors(state):
            if new_state not in distance:
                distance[new_state] = distance[state] + 1
                queue.append(new_state)
    return distance


def three_heuristics(state):
    return (heuristics.manhattan(state), heuristics.misplaced_tiles(state), heuristics.linear_conflict(state))


def get_features(state):
    """Turn a puzzle into 84 numbers."""
    features = np.zeros(84, dtype=np.float32)
    for cell, tile in enumerate(state):
        features[cell * 9 + tile] = 1.0              # one-hot: this tile sits in this cell
    manhattan, misplaced, conflict = three_heuristics(state)
    features[81], features[82], features[83] = manhattan / 20.0, misplaced / 8.0, conflict / 24.0
    return features


def build_dataset(distance):
    """Split the states into TRAIN and TEST (no overlap, so the test puzzles are really unseen)."""
    states = list(distance.keys())
    random.Random(RANDOM_SEED).shuffle(states)
    train = states[:NUMBER_OF_TRAINING_STATES]
    test = states[NUMBER_OF_TRAINING_STATES:NUMBER_OF_TRAINING_STATES + NUMBER_OF_TEST_STATES]

    def to_arrays(group):
        x = np.stack([get_features(s) for s in group])
        y = np.array([distance[s] for s in group], dtype=np.float32)
        return x, y

    return (*to_arrays(train), *to_arrays(test))


def error_report(true_values, predictions):
    """MAE, RMSE, R2, how often the guess is within 1 move, how often it is too high."""
    error = predictions - true_values
    ss_res = float((error ** 2).sum())
    ss_total = float(((true_values - true_values.mean()) ** 2).sum())
    return dict(MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt((error ** 2).mean())),
                R2=1 - ss_res / ss_total,
                within1=float((np.abs(error) <= 1).mean()),
                overestimate=float((error > 0.5).mean()))


def train_all_models(distance):
    """Train 3 models, measure each on unseen puzzles. Returns (mlp, report, test data)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neural_network import MLPRegressor

    x_train, y_train, x_test, y_test = build_dataset(distance)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=RANDOM_FOREST_TREES, max_depth=18,
                                               n_jobs=-1, random_state=RANDOM_SEED),
        "MLP (128-64)": MLPRegressor(hidden_layer_sizes=MLP_LAYERS, max_iter=200, early_stopping=True,
                                     n_iter_no_change=15, random_state=RANDOM_SEED),
    }
    report = {}
    for name, model in models.items():
        started = time.time()
        model.fit(x_train, y_train)
        report[name] = error_report(y_test, model.predict(x_test))
        report[name]["train_s"] = round(time.time() - started, 1)
        print(f"{name:18s}", {k: round(v, 3) for k, v in report[name].items()})
    return models["MLP (128-64)"], report, (x_test, y_test, models)


def save_mlp(mlp, path=MODEL_FILE):
    data = {"W": [w.tolist() for w in mlp.coefs_], "b": [b.tolist() for b in mlp.intercepts_]}
    with open(path, "w") as file:
        json.dump(data, file)


class LearnedHeuristic:
    """The saved MLP as a function:  h(state) = predicted number of moves left."""

    def __init__(self, path=MODEL_FILE):
        with open(path) as file:
            data = json.load(file)
        self.W = [np.array(w, dtype=np.float32) for w in data["W"]]
        self.b = [np.array(b, dtype=np.float32) for b in data["b"]]
        self.cell_offsets = np.arange(9) * 9

    def __call__(self, state):
        # First layer = sum of 9 rows of W[0] (one-hot trick) + the 3 heuristic features
        rows = self.cell_offsets + np.fromiter(state, dtype=np.int64, count=9)
        manhattan, misplaced, conflict = three_heuristics(state)
        layer1 = (self.W[0][rows].sum(0) + manhattan / 20.0 * self.W[0][81]
                  + misplaced / 8.0 * self.W[0][82] + conflict / 24.0 * self.W[0][83] + self.b[0])
        layer1 = np.maximum(layer1, 0)
        layer2 = np.maximum(layer1 @ self.W[1] + self.b[1], 0)
        return max(0.0, float((layer2 @ self.W[2])[0] + self.b[2][0]))


def train_and_save():
    """Train everything and write the model + reports to models/ and results/."""
    distance = exact_distance_table()
    mlp, report, (x_test, y_test, models) = train_all_models(distance)
    save_mlp(mlp)
    with open(os.path.join(RESULTS_FOLDER, "model_report.json"), "w") as file:
        json.dump(report, file, indent=2)
    predictions = models["MLP (128-64)"].predict(x_test)
    error_by_depth = {}
    for depth in range(32):
        mask = y_test == depth
        if mask.sum():
            error_by_depth[depth] = float(np.abs(predictions[mask] - y_test[mask]).mean())
    with open(os.path.join(RESULTS_FOLDER, "mlp_error_by_depth.json"), "w") as file:
        json.dump(error_by_depth, file, indent=2)
    np.savez(os.path.join(RESULTS_FOLDER, "mlp_test_preds.npz"), y=y_test, p_mlp=predictions,
             p_lin=models["Linear Regression"].predict(x_test), p_rf=models["Random Forest"].predict(x_test))
    return distance


if __name__ == "__main__":
    train_and_save()
