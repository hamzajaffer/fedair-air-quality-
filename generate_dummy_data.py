import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from pathlib import Path

# Configuration
STATIONS = ["CCM", "MGQ", "OTZX", "PK", "RJL", "SXL", "XLDXC", "XWH", "ZHM"]
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Generate data
start_date = datetime(2023, 1, 1)
end_date = datetime(2023, 12, 31)
dates = pd.date_range(start=start_date, end=end_date, freq='H')

print(f"Generating data for {len(STATIONS)} stations...")

for station in STATIONS:
    print(f"Generating {station}.csv...")
    
    # Generate random data with some patterns
    n_samples = len(dates)
    
    # PM2.5 with daily and seasonal cycles
    t = np.linspace(0, 4*np.pi, n_samples)
    daily = np.sin(np.linspace(0, 365*2*np.pi, n_samples))
    seasonal = np.sin(t)
    noise = np.random.normal(0, 10, n_samples)
    
    pm25 = 50 + 20*daily + 30*seasonal + noise
    pm25 = np.maximum(0, pm25)  # Ensure non-negative
    
    # Other pollutants correlated with PM2.5
    pm10 = pm25 * 1.5 + np.random.normal(0, 5, n_samples)
    no2 = pm25 * 0.5 + np.random.normal(0, 5, n_samples)
    o3 = 100 - pm25 * 0.5 + np.random.normal(0, 10, n_samples)  # Inverse correlation
    co = pm25 * 0.01 + np.random.normal(0, 0.1, n_samples)
    so2 = pm25 * 0.2 + np.random.normal(0, 2, n_samples)
    
    # AQI calculation (simplified)
    aqi = pm25 * 2
    
    df = pd.DataFrame({
        'pubtime': dates,
        'PM2.5': pm25,
        'PM10': pm10,
        'NO2': no2,
        'O3': o3,
        'CO': co,
        'SO2': so2,
        'AQI': aqi
    })
    
    # Save to CSV
    df.to_csv(DATA_DIR / f"{station}.csv", index=False)

print("Data generation complete!")
