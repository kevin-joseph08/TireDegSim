# Tire Degradation & Pit Strategy Optimization Engine

A production-grade machine learning system for Formula 1 tire degradation prediction and pit stop strategy optimization.

## Project Description

In Formula 1, tire management and pit stop timing are critical strategic decisions that can determine race outcomes. This project simulates the analytical tools used by F1 performance engineers to:

- Predict tire degradation patterns using real race data
- Optimize pit stop timing through simulation
- Quantify the performance impact of strategic decisions

This system demonstrates the intersection of motorsport domain knowledge, time-series machine learning, and simulation-based optimization.

## Architecture

```
tire_strategy_engine/
│
├── config.py                  # Configuration parameters
├── data_loader.py             # FastF1 API integration & data cleaning
├── feature_engineering.py     # Target creation & feature engineering
├── train_model.py             # Model training (Linear + XGBoost)
├── evaluation.py              # Model evaluation & visualization
├── strategy_simulator.py      # Pit strategy simulation & optimization
├── main.py                    # Pipeline orchestration
├── requirements.txt           # Dependencies
└── outputs/                   # Generated plots and results
```

### Data Flow

```
FastF1 API → Data Cleaning → Feature Engineering → Model Training → Evaluation → Strategy Optimization
```

## Model Explanation

### Target Variable
**Fuel-corrected lap time delta**: The difference between each lap time and the fastest lap in that stint. This isolates tire degradation from fuel load effects.

```
Target = LapTime - min(StintLapTimes)
```

### Features

**Physical Features:**
- `TyreLife`: Age of tire in laps
- `Compound`: Tire compound (SOFT/MEDIUM/HARD) - one-hot encoded
- `AirTemp`, `TrackTemp`: Environmental conditions

**Engineered Features:**
- `StintLapNumber`: Position within stint
- `RollingMeanDelta`: 3-lap moving average of degradation
- `RollingStdDelta`: 3-lap moving standard deviation
- `DegradationSlope`: First derivative (rate of degradation)
- `DegradationAcceleration`: Second derivative (degradation trend)

### Models

1. **Baseline: Linear Regression**
   - Interpretable coefficients
   - Establishes performance floor

2. **Primary: XGBoost Regressor**
   - Captures non-linear degradation patterns
   - Handles compound interactions
   - Parameters tuned for motorsport time-series data

## Strategy Logic

### Simulation Process

For each candidate pit lap (10-40):

1. **Stint 1 Simulation**
   - Start on MEDIUM compound
   - Simulate lap-by-lap degradation using trained model
   - Accumulate total stint time

2. **Pit Stop**
   - Add 22-second pit loss

3. **Stint 2 Simulation**
   - Switch to HARD compound
   - Reset tire age to 0
   - Simulate remaining laps

4. **Optimization**
   - Select pit lap minimizing total race time

### Key Assumptions
- 57-lap race (Bahrain GP)
- Two-compound strategy (MEDIUM → HARD)
- 22-second pit stop time loss
- Green flag racing only

## Installation & Usage

### Prerequisites
- Python 3.10+
- pip

### Setup

```bash
cd tire_strategy_engine
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

### Expected Runtime
- Data loading: ~30 seconds (first run with cache creation)
- Model training: ~10 seconds
- Strategy simulation: ~5 seconds
- Total: ~45 seconds

## Output

### Console Output

```
Model Performance:
MAE: 0.12s
RMSE: 0.18s
R²: 0.89

Optimal Strategy:
Best Pit Lap: 23
Total Race Time: 5487.34s (91.46 min)
Time Gain vs Worst Strategy: 12.45s
```

### Generated Visualizations

1. **XGBoost_predictions.png**: Predicted vs actual degradation scatter plot
2. **XGBoost_residuals.png**: Residual distribution histogram
3. **feature_importance.png**: Top 10 feature importance bar chart
4. **degradation_curves.png**: Compound-specific degradation curves
5. **strategy_comparison.png**: Race time vs pit lap line plot

All saved to `outputs/` directory.

## Technical Highlights

### Time-Series Considerations
- No data shuffling (preserves temporal order)
- Rolling window features capture recent trends
- Derivative features detect degradation acceleration

### Domain Knowledge Integration
- Fuel correction through stint-relative baseline
- Compound-specific degradation modeling
- Safety car lap filtering
- In/out lap removal

### Production Readiness
- Modular architecture
- Type hints throughout
- Comprehensive docstrings
- Configurable parameters
- Reproducible results (random seed)

## Performance Expectations

- **MAE < 0.15s**: Model predicts degradation within 0.15 seconds per lap
- **Strategy evaluation**: 30+ scenarios in < 5 seconds
- **R² > 0.85**: Strong predictive performance

## Future Enhancements

- Monte Carlo uncertainty quantification
- Multi-driver comparative analysis
- Weather impact modeling
- Real-time strategy updates during race
- Three-stop strategy evaluation
- Tire compound allocation optimization


## Acknowledgments

- **FastF1**: Excellent F1 data API
- **XGBoost**: High-performance gradient boosting
---
