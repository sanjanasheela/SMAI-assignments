import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# If you use the LinearAR class from model.py, this will import it when available.
# The function extract_ar_parameters expects the saved state dict of that exact class.
try:
    from model import LinearAR
except Exception:
    LinearAR = None


def extract_ar_parameters(model_path: str, p: int):
    
    if LinearAR is None:
        raise RuntimeError("LinearAR class not found in model.py. Please ensure model.py is available.")

    model = LinearAR(p)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)

    # linear.weight shape -> [1, p], bias shape -> [1]
    weights = model.linear.weight.detach().cpu().numpy().flatten()
    bias = model.linear.bias.detach().cpu().numpy().item()
    return weights, bias


def fit_analytical_recurrence_ols(X_histories, y_targets):
    
    X = np.asarray(X_histories, dtype=float)
    y = np.asarray(y_targets, dtype=float).reshape(-1, 1)
    ones = np.ones((X.shape[0], 1), dtype=float)
    X_aug = np.hstack([ones, X])  # [1, x_{k-1}, ..., x_{k-p}]
    # solve least squares
    theta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    theta = theta.flatten()
    bias = float(theta[0])
    coeffs = theta[1:]
    return coeffs, bias


def analytical_recurrence_predict_batch(coeffs, bias, X_histories):
   
    X = np.asarray(X_histories, dtype=float)
    preds = X.dot(coeffs) + bias
    return preds


def analytical_recurrence_single_step_from_params(history_vector, coeffs, bias):
    """
    Single-step prediction. history_vector can be a 1D array-like of length p.
    """
    h = np.asarray(history_vector, dtype=float).flatten()
    return float(h.dot(coeffs) + bias)


def compute_residuals_and_metrics(coeffs, bias, X_histories, y_true_orig, scaler=None, model_preds=None):
   
    X = np.asarray(X_histories)
    y_true = np.asarray(y_true_orig).flatten()

    # Analytical normalized preds (if X is normalized)
    analytic_norm = analytical_recurrence_predict_batch(coeffs, bias, X)

    if scaler is not None:
        # If scaler provided, assume analytic_norm is in normalized scale and inverse transform
        analytic_orig = scaler.inverse_transform(analytic_norm.reshape(-1, 1)).flatten()
    else:
        analytic_orig = analytic_norm

    res = {}
    res['analytic'] = {
        'preds_orig': analytic_orig,
        'residuals': y_true - analytic_orig,
        'MAE': float(mean_absolute_error(y_true, analytic_orig)),
        'MSE': float(mean_squared_error(y_true, analytic_orig))
    }

    if model_preds is not None:
        for name, preds in model_preds.items():
            preds_arr = np.asarray(preds).flatten()
            if scaler is not None:
                preds_orig = scaler.inverse_transform(preds_arr.reshape(-1, 1)).flatten()
            else:
                preds_orig = preds_arr
            res[name] = {
                'preds_orig': preds_orig,
                'residuals': y_true - preds_orig,
                'MAE': float(mean_absolute_error(y_true, preds_orig)),
                'MSE': float(mean_squared_error(y_true, preds_orig))
            }

    return res


def compare_and_report(coeffs, bias, X_histories_norm, y_test_norm, scaler, dl_models_preds_norm=None):
   
    # Convert y_test_norm to original scale
    if scaler is not None:
        y_test_orig = scaler.inverse_transform(np.asarray(y_test_norm).reshape(-1, 1)).flatten()
    else:
        y_test_orig = np.asarray(y_test_norm).flatten()

    report = compute_residuals_and_metrics(coeffs, bias, X_histories_norm, y_test_orig, scaler, dl_models_preds_norm)

    # print short summary
    print("Analytical recurrence -- MAE: {:.6f}, MSE: {:.6f}".format(report['analytic']['MAE'], report['analytic']['MSE']))
    if dl_models_preds_norm is not None:
        for name in dl_models_preds_norm.keys():
            print(f"{name} -- MAE: {report[name]['MAE']:.6f}, MSE: {report[name]['MSE']:.6f}")

    return report
