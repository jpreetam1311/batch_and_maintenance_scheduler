import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from model import TimeSeriesTransformer
from data_utils import generate_synthetic_data, preprocess_data

# --- Configuration ---
INTERVAL_MIN = 15

SEQ_LENGTH = 24        # look back 24 steps = 6 hours (because 24*15min = 6h)
HORIZON = 96           # predict next 96 steps = 24 hours (96*15min = 24h)

WINDOW_HOURS = 4
WINDOW_STEPS = (WINDOW_HOURS * 60) // INTERVAL_MIN  # 4h / 15min = 16 steps

EPOCHS = 10
LR = 0.001
D_MODEL = 64
N_HEAD = 4
NUM_LAYERS = 2

NUM_BATCH_WINDOWS = 3
NUM_MAINT_WINDOWS = 2


def train_model(model, X_train, y_train):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("--- Starting Training ---")
    model.train()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        output = model(X_train)              # [batch, horizon]
        loss = criterion(output, y_train)    # multi-step loss over entire horizon
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 2 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.4f}")

    print("--- Training Complete ---")


def inverse_transform_renewable(predictions_scaled, scaler):
    """
    Convert scaled predictions back to renewable_energy in 0-100.

    scaler expects 3 features, so we make a dummy array:
      [renewable_energy, industrial_load, temperature]
    and fill only the renewable column.
    """
    dummy = np.zeros((len(predictions_scaled), 3), dtype=np.float32)
    dummy[:, 0] = predictions_scaled
    inv = scaler.inverse_transform(dummy)
    return inv[:, 0]  # renewable_energy column in original scale


def rolling_mean(x, window):
    """
    Simple rolling mean for 1D array x over 'window' steps.
    Returns array of length len(x)-window+1.
    """
    csum = np.cumsum(np.insert(x, 0, 0.0))
    return (csum[window:] - csum[:-window]) / window


def pick_non_overlapping(starts_sorted, window_len, limit):
    """
    Greedily pick non-overlapping windows from sorted start indices.

    starts_sorted: start indices in priority order (best first)
    window_len: number of steps in a window
    limit: number of windows to pick
    """
    chosen = []
    occupied = np.zeros(10_000, dtype=bool)  # big enough buffer

    for s in starts_sorted:
        s = int(s)
        e = s + window_len
        if occupied[s:e].any():
            continue
        chosen.append(s)
        occupied[s:e] = True
        if len(chosen) >= limit:
            break
    return chosen


def recommend_windows(forecast_values, forecast_start_ts):
    """
    forecast_values: length 96 (24h) renewable availability in 0-100
    forecast_start_ts: timestamp of first forecast step
    Returns: two lists of windows (batch, maintenance) each with start/end timestamps
    """
    # Compute rolling mean scores for 4-hour windows
    scores = rolling_mean(forecast_values, WINDOW_STEPS)  # length: 96-16+1 = 81

    # Batch windows: highest average renewable
    batch_order = np.argsort(-scores)  # descending
    batch_starts = pick_non_overlapping(batch_order, WINDOW_STEPS, NUM_BATCH_WINDOWS)

    # Maintenance windows: lowest average renewable
    maint_order = np.argsort(scores)   # ascending
    maint_starts = pick_non_overlapping(maint_order, WINDOW_STEPS, NUM_MAINT_WINDOWS)

    def idx_to_window(start_idx):
        start_ts = forecast_start_ts + pd.Timedelta(minutes=INTERVAL_MIN * start_idx)
        end_ts = start_ts + pd.Timedelta(minutes=INTERVAL_MIN * WINDOW_STEPS)
        return {"start": start_ts, "end": end_ts}

    batch_windows = [idx_to_window(s) for s in batch_starts]
    maint_windows = [idx_to_window(s) for s in maint_starts]

    return batch_windows, maint_windows, scores


def main():
    print("Generating synthetic data...")
    df = generate_synthetic_data(days=10, interval_min=INTERVAL_MIN)

    # Preprocess into multi-horizon dataset
    X, y, scaler = preprocess_data(df, seq_length=SEQ_LENGTH, horizon=HORIZON)

    # Train/test split:
    # We'll use last 1 sample for "planning 24h ahead" (prototype)
    train_size = len(X) - 1
    X_train, y_train = X[:train_size], y[:train_size]
    X_last = X[train_size:]  # shape [1, seq_len, features]

    # Model now predicts 96 steps
    model = TimeSeriesTransformer(
        input_dim=3,
        d_model=D_MODEL,
        nhead=N_HEAD,
        num_layers=NUM_LAYERS,
        horizon=HORIZON
    )

    train_model(model, X_train, y_train)

    # Forecast next 24 hours from last available context window
    model.eval()
    with torch.no_grad():
        pred_scaled = model(X_last).cpu().numpy().reshape(-1)  # length 96 (scaled)

    pred_actual = inverse_transform_renewable(pred_scaled, scaler)  # length 96 in 0-100

    # Build forecast timestamps (start after the last input timestamp)
    # The last input window ends at df timestamp: index = (train_size + SEQ_LENGTH - 1)
    last_input_end_idx = train_size + SEQ_LENGTH - 1
    forecast_start_ts = df["timestamp"].iloc[last_input_end_idx] + pd.Timedelta(minutes=INTERVAL_MIN)
    forecast_index = pd.date_range(forecast_start_ts, periods=HORIZON, freq=f"{INTERVAL_MIN}min")

    forecast_df = pd.DataFrame({
        "timestamp": forecast_index,
        "predicted_renewable": pred_actual
    })

    # Recommend 4-hour windows for batch and maintenance
    batch_windows, maint_windows, scores = recommend_windows(pred_actual, forecast_start_ts)

    print("\n--- RECOMMENDED BATCH WINDOWS (High Renewable) ---")
    for w in batch_windows:
        print(f"✅ {w['start']}  ->  {w['end']}")

    print("\n--- RECOMMENDED MAINTENANCE WINDOWS (Low Renewable) ---")
    for w in maint_windows:
        print(f"🔧 {w['start']}  ->  {w['end']}")

    # Optional visualization: forecast curve + highlight selected windows
    plt.figure(figsize=(12, 6))
    plt.plot(forecast_df["timestamp"], forecast_df["predicted_renewable"], label="Predicted Renewable (%)")
    plt.title("24h Renewable Forecast with Recommended 4h Windows")
    plt.xlabel("Date and Time (MM-DD HH)")
    plt.ylabel("Renewable Availability (%)")
    plt.grid(True)

    # Shade windows
    
    # Shade Batch (Production) Windows - GREEN
    for w in batch_windows:
        plt.axvspan(
            w["start"],
            w["end"],
            color="green",
            alpha=0.25,
            label="Batch Window (High Renewable)"
        )

    # Shade Maintenance Windows - RED
    for w in maint_windows:
        plt.axvspan(
            w["start"],
            w["end"],
            color="red",
            alpha=0.25,
            label="Maintenance Window (Low Renewable)"
        )


    # De-duplicate legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    seen = set()
    unique = []
    for h, l in zip(handles, labels):
        if l not in seen:
            unique.append((h, l))
            seen.add(l)
    plt.legend([h for h, _ in unique], [l for _, l in unique])

    plt.show()

    # Save outputs
    forecast_df.to_csv("forecast_24h.csv", index=False)
    print("\nSaved forecast_24h.csv")


if __name__ == "__main__":
    main()
