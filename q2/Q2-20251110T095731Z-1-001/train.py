import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from model import LinearAR, SimpleMLP, SimpleRNN, SimpleGRU
from data_prep import load_data_and_process

LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 32

def train_model(model, X_train, y_train, X_val, y_val, model_name, epochs, lr):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        avg_train_loss = train_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)

    print(f"[{model_name}] Final Train Loss: {history['train_loss'][-1]:.6f}, Final Val Loss: {val_loss:.6f}")

    torch.save(model.state_dict(), f'{model_name}_best.pth')

    return model, history

def tune_and_train_all(file_path):
    print("--- Q2.2: Tuning History Length p ---")
    P_CANDIDATES = [3, 5, 10, 15, 20]
    best_p = P_CANDIDATES[0]
    best_val_loss = float('inf')

    for p_test in P_CANDIDATES:
        X_train, y_train, X_val, y_val, _, _, _, _ = load_data_and_process(file_path, p_test)
        rnn_model = SimpleRNN(p=p_test, hidden_size=64, num_layers=2)
        _, history = train_model(rnn_model, X_train, y_train, X_val, y_val,
                                 model_name=f'RNN_p{p_test}_tuning', epochs=50, lr=LEARNING_RATE)
        final_val_loss = history['val_loss'][-1]
        if final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_p = p_test

    print(f"\nOptimal History Length Selected: p = {best_p} (Min Val Loss: {best_val_loss:.6f})")
    print("\n--- Q2.2: Final Model Training (using best p) ---")

    X_train, y_train, X_val, y_val, X_test, y_test, scaler, p = load_data_and_process(file_path, best_p)

    X_train_ar = X_train.squeeze(2)
    X_val_ar = X_val.squeeze(2)

    rnn_model_final = SimpleRNN(p=best_p, hidden_size=64, num_layers=2)
    trained_rnn, rnn_history = train_model(rnn_model_final, X_train, y_train, X_val, y_val,
                                           model_name='SimpleRNN_FINAL', epochs=EPOCHS, lr=LEARNING_RATE)

    ar_model_final = LinearAR(p=best_p)
    trained_ar, ar_history = train_model(ar_model_final, X_train_ar, y_train, X_val_ar, y_val,
                                         model_name='LinearAR_FINAL', epochs=EPOCHS, lr=LEARNING_RATE)

    mlp_model_final = SimpleMLP(p=best_p, hidden_size=64)
    trained_mlp, mlp_history = train_model(mlp_model_final, X_train_ar, y_train, X_val_ar, y_val,
                                           model_name='SimpleMLP_FINAL', epochs=EPOCHS, lr=LEARNING_RATE)

    gru_model_final = SimpleGRU(p=best_p, hidden_size=64, num_layers=2)
    trained_gru, gru_history = train_model(gru_model_final, X_train, y_train, X_val, y_val,
                                           model_name='SimpleGRU_FINAL', epochs=EPOCHS, lr=LEARNING_RATE)

    return (trained_rnn, rnn_history,
            trained_ar, ar_history,
            trained_mlp, mlp_history,
            trained_gru, gru_history,
            X_test, y_test, scaler, best_p)

# Cell 3: function to train one experiment given a config dict
def train_single_config(config, data_path):
    # robust parsing of config fields
    def safe_int(x, default):
        if x is None:
            return default
        # handle pandas NaN (float) and other non-int types
        try:
            if isinstance(x, float) and np.isnan(x):
                return default
            return int(x)
        except Exception:
            return default

    model_type = str(config["model"]).upper()
    p = safe_int(config.get("p", None), default=3)
    hidden_size = safe_int(config.get("hidden_size", None), default=64)
    num_layers = safe_int(config.get("num_layers", None), default=1)
    lr = float(config.get("lr", 0.001))
    epochs = safe_int(config.get("epochs", 100), default=100)
    batch_size = safe_int(config.get("batch_size", 32), default=32)
    name = str(config.get("name", f"{model_type}_p{p}"))

    # load data for this p
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, p_used = load_data_and_process(data_path, p)

    # choose model and appropriate input shapes
    if model_type == "AR":
        model = LinearAR(p=p)
        X_train_input = X_train.squeeze(2)
        X_val_input = X_val.squeeze(2)
        X_test_input = X_test.squeeze(2)
    elif model_type == "MLP":
        model = SimpleMLP(p=p, hidden_size=hidden_size)
        X_train_input = X_train.squeeze(2)
        X_val_input = X_val.squeeze(2)
        X_test_input = X_test.squeeze(2)
    elif model_type == "LSTM":
        model = SimpleRNN(p=p, hidden_size=hidden_size, num_layers=num_layers)
        X_train_input = X_train
        X_val_input = X_val
        X_test_input = X_test
    elif model_type == "GRU":
        model = SimpleGRU(p=p, hidden_size=hidden_size, num_layers=num_layers)
        X_train_input = X_train
        X_val_input = X_val
        X_test_input = X_test
    else:
        raise ValueError("Unknown model type: " + model_type)

    # sanity print
    print(f"[CONFIG] name={name}, model={model_type}, p={p}, hidden_size={hidden_size}, num_layers={num_layers}, lr={lr}, epochs={epochs}, batch_size={batch_size}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    X_train_input = X_train_input.to(device)
    y_train = y_train.to(device)
    X_val_input = X_val_input.to(device)
    y_val = y_val.to(device)
    X_test_input = X_test_input.to(device)
    y_test = y_test.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_ds = TensorDataset(X_train_input, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
        avg_train = running / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_input)
            val_loss = criterion(val_out, y_val).item()

        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)

    torch.save(model.state_dict(), f"{name}_best.pth")

    model.eval()
    with torch.no_grad():
        preds_norm = model(X_test_input).cpu().numpy().flatten()
    y_test_norm = y_test.cpu().numpy().flatten()
    y_test_orig = scaler.inverse_transform(y_test_norm.reshape(-1,1)).flatten()
    preds_orig = scaler.inverse_transform(preds_norm.reshape(-1,1)).flatten()

    return {
        "name": name,
        "config": config,
        "model": model,
        "history": history,
        "X_test_input": X_test_input.cpu() if isinstance(X_test_input, torch.Tensor) else X_test_input,
        "y_test_orig": y_test_orig,
        "preds_orig": preds_orig,
        "scaler": scaler,
        "p": p_used
    }
