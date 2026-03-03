"""Model evaluation and visualization module."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Any
import config
import os


def evaluate_model(model: Any, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
    """Evaluate model performance.
    
    Args:
        model: Trained model
        X_val: Validation features
        y_val: Validation target
        
    Returns:
        Dictionary of metrics
    """
    y_pred = model.predict(X_val)
    
    mae = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'predictions': y_pred
    }


def plot_predictions(y_val: pd.Series, y_pred: np.ndarray, model_name: str) -> None:
    """Plot predicted vs actual values.
    
    Args:
        y_val: Actual values
        y_pred: Predicted values
        model_name: Name of the model
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(y_val, y_pred, alpha=0.5)
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
    plt.xlabel('Actual Degradation (s)')
    plt.ylabel('Predicted Degradation (s)')
    plt.title(f'{model_name}: Predicted vs Actual')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, f'{model_name}_predictions.png'), dpi=150)
    plt.close()


def plot_residuals(y_val: pd.Series, y_pred: np.ndarray, model_name: str) -> None:
    """Plot residual distribution.
    
    Args:
        y_val: Actual values
        y_pred: Predicted values
        model_name: Name of the model
    """
    residuals = y_val - y_pred
    
    plt.figure(figsize=(10, 6))
    plt.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Residual (s)')
    plt.ylabel('Frequency')
    plt.title(f'{model_name}: Residual Distribution')
    plt.axvline(x=0, color='r', linestyle='--', lw=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, f'{model_name}_residuals.png'), dpi=150)
    plt.close()


def plot_feature_importance(model: Any, feature_names: list) -> None:
    """Plot feature importance for XGBoost model.
    
    Args:
        model: Trained XGBoost model
        feature_names: List of feature names
    """
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1][:10]  # Top 10
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importance[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('XGBoost: Top 10 Feature Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'feature_importance.png'), dpi=150)
    plt.close()


def evaluate_and_visualize(models_dict: Dict[str, Any], feature_names: list) -> Dict[str, float]:
    """Complete evaluation and visualization pipeline.
    
    Args:
        models_dict: Dictionary containing models and data
        feature_names: List of feature names
        
    Returns:
        Dictionary of XGBoost metrics
    """
    print("\nEvaluating models...")
    
    # Evaluate XGBoost (primary model)
    xgb_metrics = evaluate_model(
        models_dict['xgb_model'],
        models_dict['X_val'],
        models_dict['y_val']
    )
    
    print("\nModel Performance:")
    print(f"MAE: {xgb_metrics['MAE']:.4f}s")
    print(f"RMSE: {xgb_metrics['RMSE']:.4f}s")
    print(f"R²: {xgb_metrics['R2']:.4f}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_predictions(
        models_dict['y_val'],
        xgb_metrics['predictions'],
        'XGBoost'
    )
    
    plot_residuals(
        models_dict['y_val'],
        xgb_metrics['predictions'],
        'XGBoost'
    )
    
    plot_feature_importance(models_dict['xgb_model'], feature_names)
    
    print(f"Visualizations saved to {config.OUTPUT_DIR}/")
    
    return xgb_metrics
