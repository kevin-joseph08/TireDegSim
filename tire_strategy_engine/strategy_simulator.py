"""Pit strategy simulation and optimization module."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple
import config
import os


def simulate_stint(
    model: Any,
    compound: str,
    stint_laps: int,
    air_temp: float,
    track_temp: float,
    feature_names: list
) -> float:
    """Simulate a single stint using the trained model.
    
    Args:
        model: Trained model
        compound: Tire compound
        stint_laps: Number of laps in stint
        air_temp: Air temperature
        track_temp: Track temperature
        feature_names: List of feature names
        
    Returns:
        Total stint time in seconds
    """
    total_time = 0.0
    rolling_deltas = []
    
    for lap in range(1, stint_laps + 1):
        # Build feature vector
        features = {
            'TyreLife': lap,
            'AirTemp': air_temp,
            'TrackTemp': track_temp,
            'StintLapNumber': lap,
            'RollingMeanDelta': np.mean(rolling_deltas[-config.ROLLING_WINDOW:]) if rolling_deltas else 0.0,
            'RollingStdDelta': np.std(rolling_deltas[-config.ROLLING_WINDOW:]) if len(rolling_deltas) >= 2 else 0.0,
            'DegradationSlope': rolling_deltas[-1] - rolling_deltas[-2] if len(rolling_deltas) >= 2 else 0.0,
            'DegradationAcceleration': 0.0
        }
        
        # Add compound one-hot encoding
        for col in feature_names:
            if col.startswith('Compound_'):
                features[col] = 1.0 if col == f'Compound_{compound}' else 0.0
        
        # Ensure correct order
        feature_vector = pd.DataFrame([features])[feature_names]
        
        # Predict degradation
        predicted_delta = model.predict(feature_vector)[0]
        rolling_deltas.append(predicted_delta)
        
        # Assume baseline lap time of 95 seconds (typical for Bahrain)
        lap_time = 95.0 + predicted_delta
        total_time += lap_time
    
    return total_time


def simulate_race(
    model: Any,
    pit_lap: int,
    feature_names: list,
    air_temp: float = 25.0,
    track_temp: float = 35.0
) -> float:
    """Simulate a full race with a given pit strategy.
    
    Args:
        model: Trained model
        pit_lap: Lap number to pit
        feature_names: List of feature names
        air_temp: Air temperature
        track_temp: Track temperature
        
    Returns:
        Total race time in seconds
    """
    # First stint on Medium
    stint1_laps = pit_lap - 1
    stint1_time = simulate_stint(
        model, 'MEDIUM', stint1_laps, air_temp, track_temp, feature_names
    )
    
    # Second stint on Hard
    stint2_laps = config.TOTAL_LAPS - pit_lap + 1
    stint2_time = simulate_stint(
        model, 'HARD', stint2_laps, air_temp, track_temp, feature_names
    )
    
    # Total time including pit stop
    total_time = stint1_time + config.PIT_STOP_LOSS + stint2_time
    
    return total_time


def optimize_strategy(model: Any, feature_names: list) -> Dict[str, Any]:
    """Find optimal pit stop lap.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        Dictionary with optimization results
    """
    print("\nSimulating pit strategies...")
    
    results = {}
    for pit_lap in range(config.MIN_PIT_LAP, config.MAX_PIT_LAP + 1):
        race_time = simulate_race(model, pit_lap, feature_names)
        results[pit_lap] = race_time
    
    # Find optimal
    optimal_pit_lap = min(results, key=results.get)
    optimal_time = results[optimal_pit_lap]
    worst_time = max(results.values())
    time_gain = worst_time - optimal_time
    
    print("\nOptimal Strategy:")
    print(f"Best Pit Lap: {optimal_pit_lap}")
    print(f"Total Race Time: {optimal_time:.2f}s ({optimal_time/60:.2f} min)")
    print(f"Time Gain vs Worst Strategy: {time_gain:.2f}s")
    
    return {
        'optimal_pit_lap': optimal_pit_lap,
        'optimal_time': optimal_time,
        'time_gain': time_gain,
        'all_results': results
    }


def plot_strategy_comparison(results: Dict[int, float]) -> None:
    """Plot strategy comparison.
    
    Args:
        results: Dictionary mapping pit lap to race time
    """
    pit_laps = list(results.keys())
    race_times = list(results.values())
    
    plt.figure(figsize=(12, 6))
    plt.plot(pit_laps, race_times, 'b-', linewidth=2, marker='o', markersize=4)
    
    # Highlight optimal
    optimal_lap = min(results, key=results.get)
    optimal_time = results[optimal_lap]
    plt.scatter([optimal_lap], [optimal_time], color='red', s=200, zorder=5, label='Optimal')
    
    plt.xlabel('Pit Stop Lap')
    plt.ylabel('Total Race Time (s)')
    plt.title('Pit Strategy Comparison')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'strategy_comparison.png'), dpi=150)
    plt.close()


def plot_degradation_curves(model: Any, feature_names: list) -> None:
    """Plot tire degradation curves for different compounds.
    
    Args:
        model: Trained model
        feature_names: List of feature names
    """
    compounds = ['SOFT', 'MEDIUM', 'HARD']
    colors = {'SOFT': 'red', 'MEDIUM': 'yellow', 'HARD': 'white'}
    
    plt.figure(figsize=(12, 6))
    
    for compound in compounds:
        if f'Compound_{compound}' not in feature_names:
            continue
            
        laps = range(1, 41)
        deltas = []
        rolling_deltas = []
        
        for lap in laps:
            features = {
                'TyreLife': lap,
                'AirTemp': 25.0,
                'TrackTemp': 35.0,
                'StintLapNumber': lap,
                'RollingMeanDelta': np.mean(rolling_deltas[-config.ROLLING_WINDOW:]) if rolling_deltas else 0.0,
                'RollingStdDelta': np.std(rolling_deltas[-config.ROLLING_WINDOW:]) if len(rolling_deltas) >= 2 else 0.0,
                'DegradationSlope': rolling_deltas[-1] - rolling_deltas[-2] if len(rolling_deltas) >= 2 else 0.0,
                'DegradationAcceleration': 0.0
            }
            
            for col in feature_names:
                if col.startswith('Compound_'):
                    features[col] = 1.0 if col == f'Compound_{compound}' else 0.0
            
            feature_vector = pd.DataFrame([features])[feature_names]
            predicted_delta = model.predict(feature_vector)[0]
            deltas.append(predicted_delta)
            rolling_deltas.append(predicted_delta)
        
        plt.plot(laps, deltas, label=compound, linewidth=2, 
                color=colors[compound], markeredgecolor='black', markeredgewidth=0.5)
    
    plt.xlabel('Tire Age (laps)')
    plt.ylabel('Degradation (s from baseline)')
    plt.title('Tire Degradation Curves by Compound')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'degradation_curves.png'), dpi=150)
    plt.close()


def run_strategy_optimization(model: Any, feature_names: list) -> Dict[str, Any]:
    """Complete strategy optimization pipeline.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        Optimization results
    """
    # Optimize strategy
    results = optimize_strategy(model, feature_names)
    
    # Generate visualizations
    print("\nGenerating strategy visualizations...")
    plot_strategy_comparison(results['all_results'])
    plot_degradation_curves(model, feature_names)
    
    return results
