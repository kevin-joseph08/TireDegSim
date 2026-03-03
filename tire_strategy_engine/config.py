"""Configuration file for tire strategy engine."""

# Data parameters
SEASON = 2023
RACE = "Bahrain"
SESSION_TYPE = "R"

# Race parameters
TOTAL_LAPS = 57
PIT_STOP_LOSS = 22.0  # seconds

# Strategy simulation parameters
MIN_PIT_LAP = 10
MAX_PIT_LAP = 40

# Model parameters
TRAIN_SPLIT = 0.8
XGBOOST_PARAMS = {
    "max_depth": 5,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42
}

# Feature engineering parameters
ROLLING_WINDOW = 3

# Output paths
OUTPUT_DIR = "outputs"
