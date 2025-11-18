# train.py
"""
Training script for sequence prediction (Assignment Q2).

Usage in notebook:
    from train import train
    model, dp = train(csv_path=CSV_PATH, model_name='lstm', history_len=5, epochs=30)

Or run as CLI:
    python train.py --csv "/path/to/data.csv" --model lstm --history 5 --epochs 30

Supported models: 'linear', 'mlp', 'lstm'
Requires data_prep.DataPrep (data_prep.py) in the same folder or pythonpath.
"""

import os
import argparse
import random
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# local imports
from data_prep import DataPrep
from model import LinearAR, MLPRegressor, LSTMRegressor


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_dataloader(X: np.ndarray, y: np.ndarray, batch_size: int = 128, shuffle: bool = True) -> DataLoader:
    if X.ndim == 2:
        Xt = X.reshape(X.shape[0], X.shape[1], 1).astype(np.float32)
    elif X.ndim == 3:
        Xt = X.astype(np.float32)
    else:
        raise ValueError("Unexpected X shape")
    yt = y.reshape(-1, 1).astype(np.float32)
    tensX = torch.from_numpy(Xt)
    tensy = torch.from_numpy(yt)
    ds = TensorDataset(tensX, tensy)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def build_model(model_name: str, history_len: int, **kwargs) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "linear":
        return LinearAR(history_len=history_len)
    elif model_name == "mlp":
        return MLPRegressor(history_len=history_len, hidden_sizes=kwargs.get("hidden_sizes", [128, 64]), dropout=kwargs.get("dropout", 0.0))
    elif model_name == "lstm":
        return LSTMRegressor(input_size=1, hidden_size=kwargs.get("hidden_size", 64), num_layers=kwargs.get("num_layers", 1), dropout=kwargs.get("dropout", 0.0), bidirectional=kwargs.get("bidirectional", False))
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def train(
    csv_path: str,
    model_name: str = "lstm",
    history_len: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = 30,
    device: Optional[str] = None,
    seed: int = 0,
    checkpoint_path: str = "best_checkpoint.pth",
    **model_kwargs
) -> Tuple[nn.Module, DataPrep]:
    """
    Train and return (model, DataPrep object). Saves best model by validation MSE.
    """
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dp = DataPrep(history_len=history_len)
    sequences = dp.load_sequences(csv_path)
    print(f"Loaded {len(sequences)} sequences from {csv_path!r}")

    # chronological per-sequence splits (recommended)
    dp.create_splits(sequences, train_frac=0.7, val_frac=0.15, split_mode="per_sequence")
    pairs = dp.get_train_val_test_pairs()
    X_train, y_train = pairs["train"]
    X_val, y_val = pairs["val"]
    X_test, y_test = pairs["test"]

    if X_train.shape[0] == 0:
        raise RuntimeError("No training pairs available. Check history_len and sequence lengths.")

    # normalization fit on training features (scalar mean/std)
    dp.fit_normalizer(X_train)
    X_train_n = dp.transform(X_train)
    y_train_n = dp.transform(y_train)
    X_val_n = dp.transform(X_val) if X_val.shape[0] else np.empty_like(X_val)
    y_val_n = dp.transform(y_val) if y_val.shape[0] else np.empty_like(y_val)
    X_test_n = dp.transform(X_test) if X_test.shape[0] else np.empty_like(X_test)
    y_test_n = dp.transform(y_test) if y_test.shape[0] else np.empty_like(y_test)

    train_loader = to_dataloader(X_train_n, y_train_n, batch_size=batch_size, shuffle=True)
    val_loader = to_dataloader(X_val_n, y_val_n, batch_size=batch_size, shuffle=False) if X_val_n.size else None
    test_loader = to_dataloader(X_test_n, y_test_n, batch_size=batch_size, shuffle=False) if X_test_n.size else None

    model = build_model(model_name, history_len, **model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    for ep in range(1, epochs + 1):
        # train
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).squeeze(-1)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        train_mse = float(np.mean(losses)) if losses else 0.0

        # val
        val_mse = None
        if val_loader is not None:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device).squeeze(-1)
                    pred = model(xb)
                    val_losses.append(float(criterion(pred, yb).item()))
            val_mse = float(np.mean(val_losses)) if val_losses else None

        print(f"Epoch {ep:03d} | train MSE: {train_mse:.6f}" + (f" | val MSE: {val_mse:.6f}" if val_mse is not None else ""))

        # checkpoint
        if val_mse is not None and val_mse < best_val:
            best_val = val_mse
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": ep,
                "val_mse": val_mse,
                "history_len": history_len,
                "model_name": model_name,
            }, checkpoint_path)
            print(f"  -> Saved best model (val MSE {val_mse:.6f}) to {checkpoint_path}")

    # evaluate on test set (load best)
    if test_loader is not None:
        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            print("Loaded best checkpoint from epoch", ckpt.get("epoch"))
        model.eval()
        preds = []
        tgts = []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device).squeeze(-1)
                p = model(xb)
                preds.append(p.cpu().numpy())
                tgts.append(yb.cpu().numpy())
        if preds:
            preds = np.concatenate(preds, axis=0)
            tgts = np.concatenate(tgts, axis=0)
            preds_orig = dp.inverse_transform(preds)
            tgts_orig = dp.inverse_transform(tgts)
            mse_test = float(np.mean((preds_orig - tgts_orig) ** 2))
            mae_test = float(np.mean(np.abs(preds_orig - tgts_orig)))
            print(f"Test MSE (orig scale): {mse_test:.6f} | Test MAE: {mae_test:.6f}")
        else:
            print("No test samples available to evaluate.")

    return model, dp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=False, default=None)
    parser.add_argument("--model", type=str, default="lstm", choices=["linear", "mlp", "lstm"])
    parser.add_argument("--history", type=int, default=5)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--checkpoint", type=str, default="best_checkpoint.pth")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    CSV_PATH = args.csv or "/home/sanjana/Documents/.../your_file.csv"
    train(
        csv_path=CSV_PATH,
        model_name=args.model,
        history_len=args.history,
        batch_size=args.batch,
        lr=args.lr,
        epochs=args.epochs,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
    )
