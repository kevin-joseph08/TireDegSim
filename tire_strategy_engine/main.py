"""Main entry point for tire strategy engine."""

import os
import config
from data_loader import get_cleaned_data
from feature_engineering import get_features_and_target
from train_model import train_models
from evaluation import evaluate_and_visualize
from strategy_simulator import run_strategy_optimization


def main():
    """Run the complete tire strategy optimization pipeline."""
    print("=" * 60)
    print("Tire Degradation & Pit Strategy Optimization Engine")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Load and clean data
    df = get_cleaned_data()
    
    # Feature engineering
    X, y, feature_names = get_features_and_target(df)
    
    # Train models
    models_dict = train_models(X, y)
    
    # Evaluate and visualize
    metrics = evaluate_and_visualize(models_dict, feature_names)
    
    # Strategy optimization
    strategy_results = run_strategy_optimization(
        models_dict['xgb_model'],
        feature_names
    )
    
    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print(f"\nAll outputs saved to: {config.OUTPUT_DIR}/")
    
    return {
        'metrics': metrics,
        'strategy': strategy_results,
        'model': models_dict['xgb_model']
    }


if __name__ == "__main__":
    main()
