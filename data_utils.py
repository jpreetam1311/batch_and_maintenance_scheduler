import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch

def generate_synthetic_data(days=30, interval_min=15):
    """
    Generates synthetic 15-min data with:
      - renewable_energy (0-100%, solar-like)
      - industrial_load
      - temperature
    """
    timestamps = pd.date_range(
        start="2025-01-01",
        periods=days * 24 * (60 // interval_min),
        freq=f"{interval_min}min"
    )
    n = len(timestamps)

    hour_arg = (timestamps.hour + timestamps.minute / 60.0)

    # Solar-like pattern: peaks mid-day, zero at night
    solar_potential = np.clip(np.sin((hour_arg - 6) * np.pi / 12), 0, 1)

    # Weather noise (cloud-like attenuation)
    weather_noise = np.random.uniform(0.8, 1.0, n)
    renewable_energy = solar_potential * 100 * weather_noise  # 0-100%

    industrial_load = np.random.normal(loc=50, scale=10, size=n)
    temperature = 20 + 10 * np.sin((hour_arg - 9) * np.pi / 12) + np.random.normal(0, 1, n)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "renewable_energy": renewable_energy,
        "industrial_load": industrial_load,
        "temperature": temperature
    })
    return df

def create_sequences(data, seq_length, horizon):
    """
    Creates sliding windows for multi-horizon forecasting.

    Inputs:
      data: np.array shape [N, num_features] (scaled)
      seq_length: number of past steps to look back
      horizon: number of future steps to predict (96 = 24h)

    Outputs:
      X: [num_samples, seq_length, num_features]
      y: [num_samples, horizon]  (target is renewable_energy for next horizon steps)
    """
    xs, ys = [], []
    target_col = 0  # renewable_energy is first column

    # Need enough room: past seq_length + future horizon
    for i in range(len(data) - seq_length - horizon + 1):
        x = data[i : i + seq_length]
        y = data[i + seq_length : i + seq_length + horizon, target_col]
        xs.append(x)
        ys.append(y)

    return np.array(xs), np.array(ys)

def preprocess_data(df, seq_length=24, horizon=96):
    """
    Scales the features and returns:
      X: [samples, seq_length, features]
      y: [samples, horizon]
      scaler: to invert predictions back to 0-100 scale
    """
    scaler = MinMaxScaler()
    feature_cols = ["renewable_energy", "industrial_load", "temperature"]
    data_scaled = scaler.fit_transform(df[feature_cols])

    X, y = create_sequences(data_scaled, seq_length, horizon)

    X = torch.FloatTensor(X)
    y = torch.FloatTensor(y)  # [samples, horizon]

    return X, y, scaler
