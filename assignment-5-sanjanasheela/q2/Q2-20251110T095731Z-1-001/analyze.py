import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Helper function to calculate metrics (Q2.4)
def calculate_metrics(y_true, y_pred):
    """Calculates MAE and MSE for unscaled data."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    return {'MAE': mae, 'MSE': mse}

# Core autoregressive forecasting function (Q2.4)
def autoregressive_forecast(model, start_history, forecast_length, model_type, p):
    """
    Performs multi-step forecasting by feeding model outputs back as inputs.
    
    Args:
        model (nn.Module or function): DL model (RNN/MLP) or analytical function (F_theta).
        start_history (torch.Tensor): The initial history vector (normalized).
        forecast_length (int): The number of steps to forecast (H).
        model_type (str): 'RNN', 'MLP', or 'ANALYTICAL'.
        p (int): The history length.
        
    Returns:
        np.ndarray: The sequence of normalized predictions (length H).
    """
    predictions = []
    
    if model_type == 'RNN':
        # DL-RNN: Keep as Tensor, correct shape [1, p, 1]
        current_history = start_history.clone().detach().unsqueeze(0) 
    else: # MLP or ANALYTICAL
        # Convert to NumPy array, correct shape [p]
        current_history = start_history.cpu().numpy().flatten()
        
    
    for _ in range(forecast_length):
        if model_type == 'RNN':
            # DL-RNN: Input is 3D [1, p, 1]
            model.eval()
            with torch.no_grad():
                pred_tensor = model(current_history)
                prediction = pred_tensor.cpu().numpy().flatten()[0]
            
            # Update history (Tensor)
            new_history_list = current_history.squeeze().cpu().numpy().tolist()[1:] + [prediction]
            current_history = torch.tensor(new_history_list, dtype=torch.float32).view(1, p, 1)
        
        elif model_type == 'MLP':
            # DL-MLP: Input must be 2D NumPy array [p]
            model.eval()
            with torch.no_grad():
                # Convert NumPy history to 2D Tensor [1, p] for MLP
                history_tensor = torch.tensor(current_history, dtype=torch.float32).unsqueeze(0)
                pred_tensor = model(history_tensor) 
                prediction = pred_tensor.cpu().numpy().flatten()[0]
            
            # Update history (NumPy)
            new_history_list = current_history.tolist()[1:] + [prediction]
            current_history = np.array(new_history_list)

        elif model_type == 'ANALYTICAL':
            # Analytical Model: Input must be 1D NumPy array [p]
            
            # Predict the next step
            prediction = model(current_history) 
            
            # Update history (NumPy)
            new_history_list = current_history.tolist()[1:] + [prediction]
            current_history = np.array(new_history_list)

        predictions.append(prediction)
        
    return np.array(predictions)

def calculate_forecast_error(model_predictor, X_test, y_test, scaler, horizons, N_SAMPLES, model_type, p):
    """Calculates the average MAE at multiple forecast horizons (Q2.4)."""
    
    test_inputs = X_test[:N_SAMPLES]
    error_data = []

    for H in horizons:
        mae_at_H = []
        
        for i in range(N_SAMPLES):
            start_history = test_inputs[i]
            
            # 1. Generate the multi-step forecast (normalized)
            forecast_norm = autoregressive_forecast(
                model_predictor, start_history, H, model_type, p
            )
            
            # 2. Get the true values (normalized) for comparison
            true_sequence_norm = []
            
            if i < len(y_test):
                true_sequence_norm.append(y_test.cpu().numpy()[i].item())
            
            for j in range(1, H):
                if i + j < len(X_test):
                    # The value x_{k+j} is the LAST element (x_{k+j-1}) of the history X_test[i+j]
                    true_sequence_norm.append(X_test[i+j, p-1, 0].item())
                else:
                    break 
            
            true_sequence_norm = np.array(true_sequence_norm)
            min_len = min(len(true_sequence_norm), len(forecast_norm))
            
            if min_len == 0 or min_len != H:
                continue 

            # 3. Inverse transform predictions and true sequence
            true_seq_original = scaler.inverse_transform(true_sequence_norm[:min_len].reshape(-1, 1)).flatten()
            forecast_original = scaler.inverse_transform(forecast_norm[:min_len].reshape(-1, 1)).flatten()
            
            # 4. Calculate error for this sequence
            mae_at_H.append(mean_absolute_error(true_seq_original, forecast_original))

        # 5. Store average error for this horizon
        if mae_at_H:
            error_data.append({
                'Horizon': H,
                'MAE': np.mean(mae_at_H)
            })

    return error_data