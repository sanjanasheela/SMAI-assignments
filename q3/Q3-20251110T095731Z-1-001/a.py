# %% [markdown]
# # Question 3 — Time Series Forecasting: Cumulative GitHub Stars
# 

# %%
import torch
# print(torch.cuda.is_available())
# print(torch.cuda.get_device_name(0))


# %%
# 0. Imports and config
import os
import math
import json
from typing import Tuple, Dict, List, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# statsmodels for ARIMA
from statsmodels.tsa.arima.model import ARIMA

# PyTorch for RNN and CNN
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# replace with your email username (required in assignment plots)
PLOT_USERNAME = "your_email_here"

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


# %% [markdown]
# ## 3.1 Dataset loading and description utilities
# 

# %%
def load_stars_data(csv_path: str):
    """
    Load stars CSV with columns:
    timestamp, stars, repository_id  (string)

    We rename repository_id -> repo_id (string)
    """
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])

    expected = {"timestamp", "stars", "repository_id"}
    assert expected.issubset(set(df.columns)), \
        f"CSV must contain columns: {expected}. Found: {df.columns}"

    # Rename to a uniform name
    df = df.rename(columns={"repository_id": "repo_id"})
    
    return df


def load_repo_metadata(json_path: str = "repo_metadata.json") -> Dict:
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            return json.load(f)
    return {}


# %% [markdown]
# ## 3.2 Preprocessing & Feature Engineering (3.2.1)
# - Clean & align time series
# - Decide cumulative vs incremental
# - Scaling
# - Temporal splits
# - Visualization
# 

# %%
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def preprocess_repo_series(
    df: pd.DataFrame,
    repo_id: str,
    freq: str = "D",
    domain: str = "cumulative",
    scaling: str = "minmax",
    train_frac: float = 0.7,
    val_frac: float = 0.15
):
    """
    Returns series_df (with numeric columns 'y' and 'y_scaled') and meta dict.
    Ensures y_scaled is a 1-D float column (not arrays/object dtype).
    """
    # Filter safely by string repo ID
    mask = df["repo_id"].astype(str).str.strip() == str(repo_id).strip()
    repo_df = df[mask].copy()

    if repo_df.empty:
        raise ValueError(f"No rows found for repo_id = {repo_id}. Available: {df['repo_id'].unique()[:10].tolist()}")

    # sort and drop duplicate timestamps
    repo_df = repo_df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

    # continuous index
    idx = pd.date_range(repo_df["timestamp"].min(), repo_df["timestamp"].max(), freq=freq)
    series = repo_df.set_index("timestamp")["stars"].reindex(idx)
    series = series.ffill().fillna(0)

    series_df = pd.DataFrame({"y": series.astype(float)})

    if domain == "incremental":
        series_df["y"] = series_df["y"].diff().fillna(0)

    n = len(series_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    meta = {"n": n, "train_end": train_end, "val_end": val_end, "domain": domain, "freq": freq}

    # Scaling: fit on train only and assign a FLATTENED column
    scaler = None
    if scaling:
        if scaling == "minmax":
            scaler = MinMaxScaler()
        elif scaling == "standard":
            scaler = StandardScaler()
        else:
            raise ValueError("Unknown scaling method")

        train_vals = series_df["y"].values[:train_end].reshape(-1, 1)
        scaler.fit(train_vals)
        scaled_full = scaler.transform(series_df["y"].values.reshape(-1, 1)).ravel()  # <--- flatten here
        series_df["y_scaled"] = scaled_full.astype(float)  # ensure dtype float
    else:
        # simply copy as float
        series_df["y_scaled"] = series_df["y"].astype(float)

    meta["scaler"] = scaler
    return series_df, meta


# %%
def plot_series(series_df: pd.DataFrame, repo_id: int, domain: str, username: str = PLOT_USERNAME):
    plt.figure(figsize=(12,4))
    plt.plot(series_df.index, series_df["y"], label="y")
    plt.title(f"Repo {repo_id} — {domain} series")
    plt.xlabel("Date")
    plt.ylabel("Stars" if domain=="cumulative" else "Delta Stars")
    plt.grid(True)
    plt.text(0.95, 0.95, username, ha='right', va='top', transform=plt.gca().transAxes,
             fontsize=10, color='gray', alpha=0.7)
    plt.show()


# %% [markdown]
# ## 3.2.2 Forecasting Models
# We implement:
# - ARIMA (classical)
# - Small RNN (LSTM)
# - 1D-CNN
# 

# %%
# --------- ARIMA helper ----------
def fit_arima_and_forecast(series: pd.Series, order=(1,1,1), steps=1):
    """
    Fit ARIMA on training series (series is pd.Series)
    Returns fitted model and forecast (steps ahead)
    """
    model = ARIMA(series, order=order)
    fit_res = model.fit()
    forecast = fit_res.forecast(steps=steps)
    return fit_res, np.asarray(forecast)

# %%
# --------- [NEW] ARIMA helper for single-step (was missing) ----------
def fit_arima_and_forecast_one(series: pd.Series, order=(1,1,1)):
    """
    Fit ARIMA on training series (series is pd.Series)
    Returns single-step forecast (float)
    """
    model = ARIMA(series, order=order)
    fit_res = model.fit()
    forecast = fit_res.forecast(steps=1)
    # forecast is likely a pd.Series; get the first value
    try:
        return float(forecast.iloc[0])
    except:
        # fallback
        return float(forecast[0])


# %%
# --------- RNN Model (LSTM) ----------
class SmallRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1, fc_dim=16):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, fc_dim),
            nn.ReLU(),
            nn.Linear(fc_dim, 1)
        )
    def forward(self, x):
        # x shape: (batch, seq_len) -> add feature dim
        x = x.unsqueeze(-1)  # (batch, seq_len, 1)
        out, (h, c) = self.lstm(x)  # out: (batch, seq_len, hidden)
        last = out[:, -1, :]  # (batch, hidden)
        return self.fc(last).squeeze(-1)


# %%
# --------- 1D-CNN Model ----------
class SmallCNN(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=16, kernel_size=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=kernel_size, padding=(kernel_size-1)//2),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=(kernel_size-1)//2),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)  # collapse time
        self.fc = nn.Linear(hidden_channels, 1)
    def forward(self, x):
        # x shape: (batch, seq_len) -> add channel dim
        x = x.unsqueeze(1)  # (batch, channels=1, seq_len)
        out = self.conv(x)
        out = self.pool(out).squeeze(-1)  # (batch, channels)
        return self.fc(out).squeeze(-1)


# %%
# --------- Training loop for PyTorch models [FIXED np.mean] ----------
def train_model_torch(model, train_loader, val_loader=None, epochs=30, lr=1e-3, verbose=True):
    model = model.to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_val = float('inf')
    best_state = None # Initialize best_state
    history = {"train_loss": [], "val_loss": []}
    for ep in range(1, epochs+1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE).squeeze(-1)
            optim.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optim.step()
            train_losses.append(loss.item())
        
        # [FIX]: Replaced np.mean with pure Python
        tr_loss = sum(train_losses) / len(train_losses) if train_losses else float('nan')
        history["train_loss"].append(tr_loss)
        
        if val_loader is not None:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(DEVICE)
                    yb = yb.to(DEVICE).squeeze(-1)
                    preds = model(xb)
                    loss = criterion(preds, yb)
                    val_losses.append(loss.item())
            
            # [FIX]: Replaced np.mean with pure Python
            val_loss = sum(val_losses) / len(val_losses) if val_losses else float('nan')
            history["val_loss"].append(val_loss)
            
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            val_loss = None
            
        if verbose and ep % 5 == 0:
            print(f"Epoch {ep}/{epochs}  train_loss={tr_loss:.6f}  val_loss={val_loss}")
            
    # load best
    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# %%
import torch
import math

# Pure-Python MAE (already defined earlier, but redefine safely)
def mean_absolute_error_py(true_list, pred_list):
    n = len(true_list)
    if n == 0:
        return float('nan')
    s = 0.0
    for t, p in zip(true_list, pred_list):
        s += abs(t - p)
    return s / n

# ---------------------------
# numpy-free autoregressive forecast for torch models
# ---------------------------
def autoregressive_forecast_npfree(model, init_window, horizon: int, scaler=None):
    """
    model: PyTorch model (expects input shape (1, p) tensor on DEVICE)
    init_window: Python iterable (list/tuple/pandas slice) of length p (already scaled values)
    horizon: number of steps to produce
    scaler: scaler object (optional). If present, we attempt inverse_transform using scaler; if it fails we fall back to scaled predictions.
    Returns: list of floats (length = horizon) in the ORIGINAL domain (if scaler inverse succeeded) or in scaled domain fallback.
    """
    model.eval()
    # ensure a list of floats
    window = [float(x) for x in init_window]
    preds_out = []
    for _ in range(horizon):
        # create tensor from Python list (no numpy)
        inp = torch.tensor(window, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # (1, p)
        with torch.no_grad():
            out_t = model(inp)
            # extract scalar safely
            try:
                pred_scaled_val = float(out_t.detach().cpu().item())
            except Exception:
                # last resort: NaN
                pred_scaled_val = float('nan')
        # try inverse-scaling if possible
        pred_val = pred_scaled_val
        if scaler is not None:
            try:
                # scaler may require numpy internally; guard against exceptions
                pred_val = float(scaler.inverse_transform([[pred_scaled_val]])[0][0])
            except Exception:
                # fallback: keep scaled value (best-effort)
                pred_val = pred_scaled_val
        preds_out.append(pred_val)
        # slide window: use scaled value to continue autoregression (maintain same domain as model input)
        # If scaler exists, feed next step with scaled prediction; but we only have pred_scaled_val in scaled domain
        # so update window with pred_scaled_val (which is in scaled domain)
        window = window[1:] + [pred_scaled_val]
    return preds_out

# ---------------------------
# numpy-free multi-horizon evaluation using autoregression
# ---------------------------
def evaluate_multi_horizon_npfree(series_df, meta, torch_model, history_p=30, horizons=[1,3,7,14]):
    """
    For each horizon h in horizons, compute average MAE across rolling windows on test set by autoregressively generating h steps.
    Returns dict mapping horizon -> average MAE (float) or None.
    """
    test_start = meta['val_end']
    n = meta['n']
    scaler = meta.get('scaler', None)
    results = {}
    for h in horizons:
        errors = []
        # we need to ensure t-history_p >= 0 and also t+h <= n
        for t in range(test_start, n - h + 1):
            if t - history_p < 0:
                continue
            # build init window of scaled values (as plain Python list)
            # use .iloc to get pandas slice, convert to floats
            window_slice = series_df['y_scaled'].iloc[t-history_p:t]
            init_window = [float(x) for x in window_slice]
            # get preds (list of floats in original domain if scaler inverse succeeded inside function)
            preds = autoregressive_forecast_npfree(torch_model, init_window, horizon=h, scaler=scaler)
            # get true values (original domain) as Python floats
            true_vals = [float(x) for x in series_df['y'].iloc[t:t+h]]
            # compute MAE for this rollout
            mae = mean_absolute_error_py(true_vals, preds)
            errors.append(mae)
        results[h] = float(sum(errors) / len(errors)) if len(errors) > 0 else None
    return results


# %% [markdown]
# ## 3.2.3 Evaluation Protocol
# - Single-step MAE/RMSE
# - Multi-step autoregressive forecasts for horizons h = [1,3,7,14]
# 

# %%
import math
import torch

def mean_absolute_error_py(true_list, pred_list):
    # both lists of floats, equal length
    n = len(true_list)
    if n == 0: return float('nan')
    s = 0.0
    for t, p in zip(true_list, pred_list):
        s += abs(t - p)
    return s / n

def root_mean_squared_error_py(true_list, pred_list):
    n = len(true_list)
    if n == 0: return float('nan')
    s = 0.0
    for t, p in zip(true_list, pred_list):
        diff = t - p
        s += diff * diff
    return math.sqrt(s / n)

def compute_metrics_py(true_list, pred_list):
    return {"MAE": mean_absolute_error_py(true_list, pred_list),
            "RMSE": root_mean_squared_error_py(true_list, pred_list)}

def evaluate_single_step(series_df, meta, model_type="arima", model_obj=None, history_p=30, arima_order=(1,1,1), debug=False):
    """
    Numpy-free single-step rolling evaluation.
    Returns: (metrics_dicts, trues_list, arima_preds_list, torch_preds_list)
      - metrics_dicts: dict with keys 'arima' and 'torch' (each is dict or None)
      - trues_list: list of true floats (for each test step)
      - arima_preds_list: list of ARIMA float preds (same length as trues)
      - torch_preds_list: list of torch model preds (floats or math.nan where not available)
    """
    test_start = meta['val_end']
    n = meta['n']
    scaler = meta.get('scaler', None)

    trues = []
    arima_preds = []
    torch_preds = []

    for t in range(test_start, n):
        # true value
        true_val = float(series_df['y'].iloc[t])
        trues.append(true_val)

        # ARIMA prediction (train on y[:t])
        if model_type in ("arima", "both"):
            try:
                # [FIX]: Calling the new function
                arima_pred = fit_arima_and_forecast_one(series_df['y'].iloc[:t], order=arima_order)
                arima_pred = float(arima_pred)
            except Exception as e:
                # fallback to naive last-value
                arima_pred = float(series_df['y'].iloc[t-1])
                if debug:
                    print(f"[DEBUG] ARIMA failed at t={t}, fallback used. Err: {e}")
            arima_preds.append(arima_pred)

        # Torch model prediction
        if model_type in ("torch", "both"):
            if t - history_p < 0:
                torch_preds.append(float('nan'))
            else:
                # Build plain Python list window (no numpy)
                window_slice = series_df['y_scaled'].iloc[t-history_p:t]
                window = [float(x) for x in window_slice]  # list of floats
                # Make torch tensor from list (no numpy)
                inp = torch.tensor(window, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # shape (1, history_p)
                model_obj.eval()
                with torch.no_grad():
                    out_tensor = model_obj(inp)
                    # extract scalar safely using .item()
                    try:
                        pred_scaled_val = float(out_tensor.detach().cpu().item())
                    except Exception:
                        # last-resort: set NaN
                        pred_scaled_val = float('nan')
                        if debug:
                            print("[DEBUG] Could not extract scalar via .item() from model output.")
                # Inverse-scale if scaler available (scaler may require numpy; do best-effort)
                pred_val = pred_scaled_val
                if scaler is not None:
                    # Try scaler.inverse_transform if available; guard against numpy inside scaler
                    try:
                        # Some scaler objects require numpy; we catch exceptions
                        pred_val = float(scaler.inverse_transform([[pred_scaled_val]])[0][0])
                    except Exception:
                        # fallback: use scaled value directly
                        pred_val = pred_scaled_val
                        if debug:
                            print("[DEBUG] scaler.inverse_transform failed; using scaled pred directly.")
                torch_preds.append(pred_val)

    # Compute metrics using pure Python on available predictions
    metrics = {"arima": None, "torch": None}

    if len(arima_preds) == len(trues) and len(arima_preds) > 0:
        metrics["arima"] = compute_metrics_py(trues, arima_preds)
    else:
        metrics["arima"] = None

    # For torch preds, filter out NaNs
    valid_true = []
    valid_pred = []
    for tv, pv in zip(trues, torch_preds):
        if pv == pv:  # filters out NaN (NaN != NaN)
            valid_true.append(tv)
            valid_pred.append(pv)
    if len(valid_true) > 0:
        metrics["torch"] = compute_metrics_py(valid_true, valid_pred)
    else:
        metrics["torch"] = None

    return metrics, trues, arima_preds, torch_preds


# %%
def evaluate_multi_horizon(series_df: pd.DataFrame, meta: Dict, torch_model, history_p: int, horizons=[1,3,7,14]):
    """
    [DEPRECATED - THIS FUNCTION USED NUMPY AND WAS REPLACED BY evaluate_multi_horizon_npfree]
    For each horizon h, compute MAE averaged across rolling windows on test set by autoregressively generating h steps.
    Returns dict mapping horizon->MAE
    """
    print("[Warning] Using deprecated evaluate_multi_horizon. Use evaluate_multi_horizon_npfree instead.")
    train_end = meta["train_end"]
    val_end = meta["val_end"]
    n = meta["n"]
    test_start = val_end
    scaler = meta["scaler"]
    results = {}
    for h in horizons:
        errors = []
        for t in range(test_start, n - h + 1):
            # use window ending at t-1
            # [BROKEN: uses .values]
            window = series_df["y_scaled"].values[t-history_p:t] 
            # [BROKEN: autoregressive_forecast is not defined]
            # preds = autoregressive_forecast(torch_model, window, horizon=h, model_type="torch", scaler=scaler)
            preds = [] # placeholder
            # [BROKEN: uses .values]
            true_vals = series_df["y"].values[t:t+h]
            # [BROKEN: uses sklearn MAE]
            # errors.append(mean_absolute_error(true_vals, preds)) # This function not defined here
            pass
        # [BROKEN: uses np.mean]
        # results[h] = np.mean(errors) if errors else None
        results[h] = None
    return results


# %% [markdown]
# ## 3.3 Putting it all together — Example run for two repos
# - change repo_ids list to choose which two repositories you want to run experiments for.
# - filesystem should contain `stars_data.csv`.
# 

# %%
# Example driver code (adapt repos list to two repo IDs you want)
# [USER]: Make sure this path is correct for your system
# You can UNCOMMENT these lines to use your specific paths
# STARS_CSV_PATH = "/home/sanjana/Documents/SMAI/assignment-5-sanjanasheela/q3/Q3-20251110T095731Z-1-001/Q3/stars_data.csv"
# META_JSON_PATH = "/home/sanjana/Documents/SMAI/assignment-5-sanjanasheela/q3/Q3-20251110T095731Z-1-001/Q3/repo_metadata.json"

# Using placeholder paths - replace these if you don't uncomment above
# This assumes the files are in the SAME directory as the script
STARS_CSV_PATH = "stars_data.csv"
META_JSON_PATH = "repo_metadata.json"

if not os.path.exists(STARS_CSV_PATH):
    print(f"Warning: '{STARS_CSV_PATH}' not found. Please update the path or place the file next to the script.")
    print("Using dummy data as a fallback...")
    # Create dummy data to allow script to run
    dates = pd.date_range(start='2010-01-01', end='2015-01-01', freq='D')
    n_dates = len(dates)
    df1 = pd.DataFrame({
        'timestamp': np.random.choice(dates, n_dates // 2, replace=False),
        'stars': np.sort(np.random.randint(1, 1000, n_dates // 2)).cumsum(),
        'repository_id': 'facebook/react'
    })
    df2 = pd.DataFrame({
        'timestamp': np.random.choice(dates, n_dates // 2, replace=False),
        'stars': np.sort(np.random.randint(1, 500, n_dates // 2)).cumsum(),
        'repository_id': 'tensorflow/tensorflow'
    })
    df = pd.concat([df1, df2])
    
    # [THIS WAS THE BUGFIX]
    # Rename the dummy data column to match what load_stars_data produces
    df = df.rename(columns={"repository_id": "repo_id"})
else:
     df = load_stars_data(STARS_CSV_PATH)
     
if not os.path.exists(META_JSON_PATH):
    print(f"Warning: '{META_JSON_PATH}' not found. Using empty metadata.")
    meta_info = {}
else:
    meta_info = load_repo_metadata(META_JSON_PATH)


# set these to the two repo IDs you want to analyze
repo_ids = ["facebook/react", "tensorflow/tensorflow"]

# general model hyperparams
history_p = 30  # window length for DL models
batch_size = 32
rnn_epochs = 30
cnn_epochs = 30


# %%
import torch
from torch.utils.data import Dataset, DataLoader

# ---------- Safe dataset that does NOT use numpy ----------
class TimeSeriesDatasetTensor(Dataset):
    """
    Safe dataset that builds tensors from Python lists (no np.stack).
    series: any sequence supporting __len__ and indexing (list, numpy array, pd.Series)
    history: int
    """
    def __init__(self, series, history: int):
        # Convert series to a Python list of floats (handles pd.Series, numpy array, list)
        try:
            # if it's a pandas Series or numpy array
            seq = [float(x) for x in series]
        except Exception:
            # fall back to iterate
            seq = [float(x) for x in list(series)]

        xs = []
        ys = []
        L = len(seq)
        for i in range(history, L):
            xs.append(seq[i-history:i])  # list of length `history`
            ys.append(seq[i])           # scalar

        if len(xs) == 0:
            # empty dataset
            self.X = torch.empty((0, history), dtype=torch.float32)
            self.y = torch.empty((0, 1), dtype=torch.float32)
        else:
            # torch.tensor from list-of-lists (no numpy)
            self.X = torch.tensor(xs, dtype=torch.float32)        # shape (N, history)
            self.y = torch.tensor(ys, dtype=torch.float32).unsqueeze(-1)  # shape (N,1)
        self.history = history

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
# -------------------------
# Edited training & evaluation loop (replace your original block)


# %%
# ---------------------------
# REPLACEMENT: Full safe loop for repo experiments
# ---------------------------

results_summary = {}

for repo_id in repo_ids:
    print("====== Processing repo", repo_id, "======")
    # 1. Preprocess
    try:
        series_df, meta = preprocess_repo_series(df, repo_id=repo_id, domain="cumulative",
                                                 scaling="minmax", train_frac=0.7, val_frac=0.15)
    except ValueError as e:
        print(f"Skipping repo {repo_id}: {e}")
        continue
        
    plot_series(series_df, repo_id, meta["domain"], username=PLOT_USERNAME)

    # 2. Prepare scaled arrays and chronological splits
    train_end = meta["train_end"]
    val_end = meta["val_end"]
    n = meta["n"]

    # [FIX]: Use pandas Series directly, not .values or numpy arrays
    series_scaled_pd = series_df["y_scaled"]
    train_scaled_pd = series_scaled_pd.iloc[:train_end]
    val_scaled_pd   = series_scaled_pd.iloc[train_end:val_end]
    # test_scaled is not used for dataset creation, so we don't need it

    # 3. Create PyTorch datasets (tensor-returning)
    #    These will be fed the pandas Series slices
    train_dataset = TimeSeriesDatasetTensor(train_scaled_pd, history=history_p)
    val_dataset   = TimeSeriesDatasetTensor(val_scaled_pd, history=history_p) if len(val_scaled_pd) > history_p else None
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader    = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if val_dataset is not None else None

    print(f"train samples: {len(train_dataset)}, val samples: {len(val_dataset) if val_dataset is not None else 0}")
    
    if len(train_dataset) == 0:
        print("Skipping training, not enough train data.")
        continue

    # 4. Train RNN
    rnn_model = SmallRNN(input_size=1, hidden_size=64, num_layers=1, fc_dim=32)
    rnn_model, hist_rnn = train_model_torch(rnn_model, train_loader, val_loader=val_loader, epochs=rnn_epochs, lr=1e-3, verbose=False)

    # 5. Train CNN
    cnn_model = SmallCNN(in_channels=1, hidden_channels=32, kernel_size=3)
    cnn_model, hist_cnn = train_model_torch(cnn_model, train_loader, val_loader=val_loader, epochs=cnn_epochs, lr=1e-3, verbose=False)

    print("Models trained.")
    
    # 6. Evaluate single-step:
    # ARIMA (returns metrics_arima, trues_arima, arima_preds, torch_preds_placeholder)
    metrics_arima_all, trues, arima_preds_all, _ = evaluate_single_step(series_df, meta, model_type="arima", model_obj=None, history_p=history_p)
    # RNN (returns metrics_rnn_all, trues, arima_preds_placeholder, rnn_preds)
    metrics_rnn_all, _, _, rnn_preds_all = evaluate_single_step(series_df, meta, model_type="torch", model_obj=rnn_model, history_p=history_p)
    # CNN
    metrics_cnn_all, _, _, cnn_preds_all = evaluate_single_step(series_df, meta, model_type="torch", model_obj=cnn_model, history_p=history_p)

    # extract the metric dicts
    arima_metrics = metrics_arima_all.get('arima') if isinstance(metrics_arima_all, dict) else None
    rnn_metrics   = metrics_rnn_all.get('torch') if isinstance(metrics_rnn_all, dict) else None
    cnn_metrics   = metrics_cnn_all.get('torch') if isinstance(metrics_cnn_all, dict) else None

    print("ARIMA single-step:", arima_metrics)
    print("RNN single-step:", rnn_metrics)
    print("CNN single-step:", cnn_metrics)

    # 7. Multi-step horizons
    horizons = [1,3,7,14]
    # [FIX]: Call the correct numpy-free function
    rnn_multi = evaluate_multi_horizon_npfree(series_df, meta, rnn_model, history_p, horizons=horizons)
    cnn_multi = evaluate_multi_horizon_npfree(series_df, meta, cnn_model, history_p, horizons=horizons)
    print("RNN multi-step MAE:", rnn_multi)
    print("CNN multi-step MAE:", cnn_multi)

    # 8. Save to results_summary
    results_summary[repo_id] = {
        "arima_single": arima_metrics,
        "rnn_single": rnn_metrics,
        "cnn_single": cnn_metrics,
        "rnn_multi": rnn_multi,
        "cnn_multi": cnn_multi,
    }

    # 9. Plot representative forecasts on test portion (single-step)
    
    # [FIX]: Get dates directly from series_df index
    dates_test = series_df.index[val_end:n]
    
    # Ensure lists from evaluation match the dates
    # `trues`, `arima_preds_all`, `rnn_preds_all`, `cnn_preds_all` are Python lists
    if len(dates_test) != len(trues):
        print("Warning: Mismatch in test dates and true values length. Skipping plot.")
        continue

    plt.figure(figsize=(12,4))
    plt.plot(dates_test, trues, label="true (test)", linestyle='-', linewidth=1.2)
    
    if len(dates_test) == len(arima_preds_all):
        plt.plot(dates_test, arima_preds_all, label="ARIMA preds", alpha=0.8)
    
    # [FIX]: Pure-Python filtering for NaNs before plotting
    rnn_dates_valid = []
    rnn_preds_valid = []
    if len(dates_test) == len(rnn_preds_all):
        for d, p in zip(dates_test, rnn_preds_all):
            if p == p:  # Check for NaN (NaN != NaN)
                rnn_dates_valid.append(d)
                rnn_preds_valid.append(p)
        if rnn_preds_valid:
            plt.plot(rnn_dates_valid, rnn_preds_valid, label="RNN preds", alpha=0.8)

    cnn_dates_valid = []
    cnn_preds_valid = []
    if len(dates_test) == len(cnn_preds_all):
        for d, p in zip(dates_test, cnn_preds_all):
            if p == p:  # Check for NaN
                cnn_dates_valid.append(d)
                cnn_preds_valid.append(p)
        if cnn_preds_valid:
            plt.plot(cnn_dates_valid, cnn_preds_valid, label="CNN preds", alpha=0.8)

    plt.legend()
    plt.title(f"Repo {repo_id} — single-step predictions (test)")
    plt.grid(True)
    plt.text(0.95, 0.95, PLOT_USERNAME, ha='right', va='top', transform=plt.gca().transAxes,
             fontsize=10, color='gray', alpha=0.7)
    plt.show()

# final summary print
print("\nFinal summary for all repos:")
print(json.dumps(results_summary, indent=2))