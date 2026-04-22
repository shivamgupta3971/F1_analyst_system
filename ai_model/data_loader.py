import os
import fastf1
import pandas as pd

# Setup cache folder
cache_dir = os.path.join(os.getcwd(), 'cache')
os.makedirs(cache_dir, exist_ok=True)

fastf1.Cache.enable_cache(cache_dir)

def load_data(year, round):
    session = fastf1.get_session(year, round, 'R')
    session.load()

    laps = session.laps
    df = laps[['Driver', 'LapTime', 'LapNumber']].dropna()

    # Convert lap time to seconds
    df['LapTime'] = df['LapTime'].dt.total_seconds()

    return df