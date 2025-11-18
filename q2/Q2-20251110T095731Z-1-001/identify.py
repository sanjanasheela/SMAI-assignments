# identify.py
"""
Q2.3 – Recover a recurrent analytical expression g_phi(x_{k-1}...x_{k-p})

This script:
 - Loads sequences using DataPrep
 - Builds (history -> next) pairs
 - Fits interpretable models:
       1. Linear Regression (OLS)
       2. Lasso Regression (sparse)
       3. Polynomial Regression (optional)
 - Prints discovered recurrence
 - Plots prediction comparison and residuals
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import PolynomialFeatures
from data_prep import DataPrep


def fit_linear_ar(X, y):
    model = LinearRegression().fit(X, y)
    return model


def fit_lasso_ar(X, y, alpha=1e-3):
    model = Lasso(alpha=alpha).fit(X, y)
    return model


def fit_poly(X, y, degree=2):
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    Xp = poly.fit_transform(X)
    model = LinearRegression().fit(Xp, y)
    return model, poly


def print_ar_equation(model, p, name="AR Model"):
    coefs = model.coef_
    intercept = model.intercept_
    print("\n======================")
    print(f"{name} – analytical recurrence")
    print("======================")
    print(f"x_k = {intercept:.5f}", end="")
    for i in range(p):
        print(f" + ({coefs[i]:.5f}) * x_(k-{i+1})", end="")
    print("\n")


def identify(csv_path, history_len=5):
    dp = DataPrep(history_len=history_len)
    seqs = dp.load_sequences(csv_path)
    dp.create_splits(seqs, train_frac=0.7, val_frac=0.15)

    X_train, y_train = dp.create_history_pairs(dp.train_seqs)
    X_test, y_test = dp.create_history_pairs(dp.test_seqs)

    # ---- 1. Linear AR(p)
    linear_model = fit_linear_ar(X_train, y_train)
    print_ar_equation(linear_model, history_len, "Linear AR(p)")

    # ---- 2. Lasso AR(p) for sparsity
    lasso_model = fit_lasso_ar(X_train, y_train, alpha=1e-3)
    print_ar_equation(lasso_model, history_len, "Lasso AR(p) (Sparse)")

    # ---- 3. Polynomial regression (optional)
    poly_model, poly = fit_poly(X_train, y_train, degree=2)
    print("\nPolynomial AR(2) model recovered (coefficients available but large).")

    # ---- Evaluate linear model
    pred = linear_model.predict(X_test)
    mse = np.mean((pred - y_test) ** 2)
    print("\nTest MSE (Linear AR):", mse)

    # ---- Plots
    plt.figure(figsize=(5, 4))
    plt.scatter(y_test, pred, s=10)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
    plt.xlabel("True")
    plt.ylabel("Pred")
    plt.title("True vs Pred (Linear AR)")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(5, 4))
    plt.plot(pred[:200], label="Pred")
    plt.plot(y_test[:200], label="True")
    plt.legend()
    plt.title("Linear AR one-step predictions")
    plt.tight_layout()
    plt.show()

    return linear_model, lasso_model, poly_model


