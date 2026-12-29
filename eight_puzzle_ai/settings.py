"""
settings.py
كل الأرقام اللي ممكن تتغير موجودة هنا في مكان واحد.
(All the numbers you can change live here.)
"""
import os

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_FOLDER, "models", "mlp_heuristic.json")
WEIGHTS_FILE = os.path.join(BASE_FOLDER, "models", "best_weights.json")
RESULTS_FOLDER = os.path.join(BASE_FOLDER, "results")

# ---- Machine learning
NUMBER_OF_TRAINING_STATES = 100000     # states the models learn from
NUMBER_OF_TEST_STATES = 30000          # unseen states used to measure the error
MLP_LAYERS = (128, 64)                 # hidden layers of the neural network
RANDOM_FOREST_TREES = 60
RANDOM_SEED = 0

# ---- Optimization (Genetic Algorithm + Hill Climbing)
NUMBER_OF_TUNING_PUZZLES = 30          # puzzles used while tuning the weights
MIN_TUNING_DEPTH = 16                  # tuning puzzles are hard ones (>= 16 moves)
PENALTY_PER_EXTRA_MOVE = 10.0          # fitness punishes longer solutions
WEIGHT_LIMITS = [(1.0, 4.0), (0.0, 1.5), (0.0, 1.5), (0.0, 1.5), (0.0, 1.5)]   # w, a, b, c, d
GA_POPULATION = 16
GA_GENERATIONS = 12
GA_MUTATION_CHANCE = 0.3
GA_MUTATION_SIZE = 0.15
HC_RESTARTS = 3
HC_ROUNDS = 10
HC_STEP_SIZE = 0.25
MAX_NODES_WHILE_TUNING = 60000

# ---- Final comparison
TEST_DEPTHS = (10, 14, 18, 22, 26, 28, 30)   # how hard the test puzzles are
PUZZLES_PER_DEPTH = 8                        # -> 7 x 8 = 56 test puzzles
TEST_SEED = 2026

# ---- Window
PORT = 8000
