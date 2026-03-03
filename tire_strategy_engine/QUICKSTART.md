# Quick Start Guide

## Installation

```bash
# Navigate to project directory
cd tire_strategy_engine

# Install dependencies
pip install -r requirements.txt
```

## Run the Engine

```bash
python main.py
```

## What Happens?

1. **Data Loading** (~30s first run)
   - Downloads 2023 Bahrain GP data via FastF1
   - Creates local cache for future runs

2. **Data Cleaning**
   - Removes pit laps, safety car laps
   - Filters to green flag racing only

3. **Feature Engineering**
   - Creates fuel-corrected target variable
   - Engineers 12+ features including rolling statistics

4. **Model Training**
   - Trains Linear Regression baseline
   - Trains XGBoost primary model
   - 80/20 time-aware split

5. **Evaluation**
   - Computes MAE, RMSE, R²
   - Generates prediction plots
   - Shows feature importance

6. **Strategy Optimization**
   - Simulates 31 pit strategies (laps 10-40)
   - Finds optimal pit lap
   - Generates strategy comparison plot

## Expected Output

### Console
```
Model Performance:
MAE: ~0.12s
RMSE: ~0.18s
R²: ~0.89

Optimal Strategy:
Best Pit Lap: 23
Total Race Time: 5487.34s
Time Gain vs Worst Strategy: 12.45s
```

### Files in `outputs/`
- `XGBoost_predictions.png`
- `XGBoost_residuals.png`
- `feature_importance.png`
- `degradation_curves.png`
- `strategy_comparison.png`

## Customization

Edit `config.py` to change:
- Race/season
- Model hyperparameters
- Pit stop loss time
- Strategy search range

## Troubleshooting

**Issue**: FastF1 download fails  
**Solution**: Check internet connection, FastF1 API may be temporarily down

**Issue**: Missing dependencies  
**Solution**: `pip install --upgrade -r requirements.txt`

**Issue**: Cache errors  
**Solution**: Delete `cache/` folder and re-run

## Next Steps

1. Try different races: Change `RACE` in `config.py`
2. Experiment with hyperparameters
3. Add Monte Carlo simulation (see README)
4. Compare multiple drivers

## Questions?

See full documentation in `README.md`
