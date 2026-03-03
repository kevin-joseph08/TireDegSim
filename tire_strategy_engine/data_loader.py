"""Data loading and cleaning module."""

import fastf1
import pandas as pd
from typing import Tuple
import config


def load_race_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load race data and weather data from the FastF1 API.

    The FIA timing data returned by session.laps doesnt include
    environmental values such as air or track temperature. Those values are
    provided by a separate call to session.laps.get_weather_data() and the
    two dataframes have completely different timestamps and indices. The
    reason is that the weather feed is recorded at roughly one‑minute
    intervals whereas the lap dataframe is indexed by lap start times.

    We sort both frames by the Time column and then perform a
    pd.merge_asof so that each lap is annotated with the nearest
    weather observation. A tolerance can be added if you want to discard
    matches that are too far apart.

    Returns:
        A tuple containing the laps dataframe (with two new columns,
        AirTemp and TrackTemp) and the original weather dataframe
        (in case it’s useful elsewhere).
    """
    fastf1.Cache.enable_cache('cache')
    session = fastf1.get_session(config.SEASON, config.RACE, config.SESSION_TYPE)
    session.load()

    laps = session.laps
    weather_data = session.laps.get_weather_data()

    # make sure the merge keys are sorted
    laps = laps.sort_values('Time').reset_index(drop=True)
    weather_data = weather_data.sort_values('Time').reset_index(drop=True)

    # join the two tables on the closest timestamp; keep laps even if no match
    merged = pd.merge_asof(
        laps,
        weather_data[['Time', 'AirTemp', 'TrackTemp']],
        on='Time',
        direction='nearest',
        # optional: tolerance=pd.Timedelta('30s')
    )

    # debugging prints removed in normal operation
    # print(merged.head())
    # print(weather_data.head())
    return merged, weather_data


def clean_data(laps: pd.DataFrame) -> pd.DataFrame:
    """Clean race data according to specification.
    
    Args:
        laps: Raw lap data
        
    Returns:
        Cleaned DataFrame
    """
    df = laps.copy()
    print(df.columns)
    
    # Remove in-laps and out-laps
    df = df[df['PitOutTime'].isna()]
    df = df[df['PitInTime'].isna()]
    
    # Remove laps under Safety Car (keep only green flag)
    df = df[df['TrackStatus'] == '1']
    
    # Drop laps with missing sector times
    df = df.dropna(subset=['Sector1Time', 'Sector2Time', 'Sector3Time'])
    
    # Drop missing lap times
    df = df.dropna(subset=['LapTime'])
    
    # Convert LapTime to seconds
    df['LapTimeSeconds'] = df['LapTime'].dt.total_seconds()
    
    # Extract required columns
    columns = [
        'LapNumber', 'LapTimeSeconds', 'Compound', 'Stint', 
        'TyreLife', 'TrackStatus', 'Sector1Time', 'Sector2Time', 
        'Sector3Time', 'AirTemp', 'TrackTemp', 'Driver'
    ]
    
    df = df[columns].copy()
    
    # Remove invalid values
    df = df[df['LapTimeSeconds'] > 0]
    df = df[df['TyreLife'] > 0]
    
    return df.reset_index(drop=True)


def get_cleaned_data() -> pd.DataFrame:
    """Load, merge and clean race data.

    Any callers only need the cleaned lap dataframe; the weather frame is no
    longer returned because its values are already folded into the lap rows.
    """
    print("Loading race data...")
    laps, _weather = load_race_data()
    print(f"Loaded {len(laps)} laps (with weather merged)")

    print("Cleaning data...")
    cleaned = clean_data(laps)
    print(f"Cleaned data: {len(cleaned)} laps remaining")

    return cleaned
