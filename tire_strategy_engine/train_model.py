"""Model training module."""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from typing import Tuple, Dict, Any
import config


def split_data(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into train and validation sets (time-aware).
    
    Args:
        X: Feature matrix
        y: Target vector
        
    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    split_idx = int(len(X) * config.TRAIN_SPLIT)
    
    X_train = X.iloc[:split_idx]
    X_val = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_val = y.iloc[split_idx:]
    
    return X_train, X_val, y_train, y_val


def train_baseline_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Train baseline linear regression model.
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        Trained LinearRegression model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_xgboost_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    """Train XGBoost model.
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        Trained XGBRegressor model
    """
    model = XGBRegressor(**config.XGBOOST_PARAMS)
    model.fit(X_train, y_train, verbose=False)
    return model


def train_models(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """Train all models and return results.
    
    Args:
        X: Feature matrix
        y: Target vector
        
    Returns:
        Dictionary containing models and data splits
    """
    print("Splitting data...")
    X_train, X_val, y_train, y_val = split_data(X, y)
    print(f"Train size: {len(X_train)}, Validation size: {len(X_val)}")
    
    print("Training baseline model...")
    baseline_model = train_baseline_model(X_train, y_train)
    
    print("Training XGBoost model...")
    xgb_model = train_xgboost_model(X_train, y_train)
    
    return {
        'baseline_model': baseline_model,
        'xgb_model': xgb_model,
        'X_train': X_train,
        'X_val': X_val,
        'y_train': y_train,
        'y_val': y_val
    }
