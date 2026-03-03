"""Feature engineering module."""

import pandas as pd
import numpy as np
from typing import Tuple
import config


def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """Create fuel-corrected lap time delta target.
    
    Args:
        df: Cleaned lap data
        
    Returns:
        DataFrame with target variable
    """
    df = df.copy()
    
    # Calculate baseline lap time per stint (minimum lap time)
    df['BaselineLap'] = df.groupby(['Driver', 'Stint'])['LapTimeSeconds'].transform('min')
    
    # Target: delta from baseline
    df['Target'] = df['LapTimeSeconds'] - df['BaselineLap']
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features for modeling.
    
    Args:
        df: DataFrame with target variable
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    
    # One-hot encode compound
    compound_dummies = pd.get_dummies(df['Compound'], prefix='Compound')
    df = pd.concat([df, compound_dummies], axis=1)
    
    # Stint lap number
    df['StintLapNumber'] = df.groupby(['Driver', 'Stint']).cumcount() + 1
    
    # Rolling statistics (per driver per stint)
    df['RollingMeanDelta'] = df.groupby(['Driver', 'Stint'])['Target'].transform(
        lambda x: x.rolling(window=config.ROLLING_WINDOW, min_periods=1).mean()
    )
    df['RollingStdDelta'] = df.groupby(['Driver', 'Stint'])['Target'].transform(
        lambda x: x.rolling(window=config.ROLLING_WINDOW, min_periods=1).std()
    ).fillna(0)
    
    # Degradation slope (first derivative)
    df['DegradationSlope'] = df.groupby(['Driver', 'Stint'])['Target'].transform(
        lambda x: x.diff()
    ).fillna(0)
    
    # Degradation acceleration (second derivative)
    df['DegradationAcceleration'] = df.groupby(['Driver', 'Stint'])['DegradationSlope'].transform(
        lambda x: x.diff()
    ).fillna(0)
    
    return df


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list]:
    """Prepare final feature matrix and target.
    
    Args:
        df: DataFrame with all features
        
    Returns:
        Tuple of (X, y, feature_names)
    """
    # Define feature columns
    base_features = [
        'TyreLife', 'AirTemp', 'TrackTemp', 'StintLapNumber',
        'RollingMeanDelta', 'RollingStdDelta', 
        'DegradationSlope', 'DegradationAcceleration'
    ]
    
    # Add compound columns
    compound_cols = [col for col in df.columns if col.startswith('Compound_')]
    feature_cols = base_features + compound_cols
    
    # Remove rows with NaN in features or target
    df_clean = df[feature_cols + ['Target']].dropna()
    
    X = df_clean[feature_cols]
    y = df_clean['Target']
    
    return X, y, feature_cols


def get_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list]:
    """Complete feature engineering pipeline.
    
    Args:
        df: Cleaned lap data
        
    Returns:
        Tuple of (X, y, feature_names)
    """
    print("Creating target variable...")
    df = create_target_variable(df)
    
    print("Engineering features...")
    df = engineer_features(df)
    
    print("Preparing feature matrix...")
    X, y, feature_names = prepare_features(df)
    print(f"Feature matrix shape: {X.shape}")
    
    return X, y, feature_names
