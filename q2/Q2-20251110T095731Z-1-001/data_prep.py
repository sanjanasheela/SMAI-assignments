import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch 




def load_data_and_process(file_path,p):
    df = pd.read_csv(file_path)
    data = df.values.flatten().astype(float)
    train_size = int(len(data)*0.6)
    val_size = int(len(data)*0.2)
    test_size = len(data) - train_size - val_size
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_data.reshape(-1, 1))
    scaled_train_data = scaler.transform(train_data.reshape(-1, 1))
    scaled_val_data = scaler.transform(val_data.reshape(-1, 1))
    scaled_test_data = scaler.transform(test_data.reshape(-1, 1))
    def create_dataset(data, p):
        X, y = [], []
        for i in range(len(data) - p):
            X.append(data[i:(i + p), 0]) 
            y.append(data[i + p, 0])      
        return np.array(X), np.array(y)
    X_train, y_train = create_dataset(scaled_train_data, p)
    X_val, y_val = create_dataset(scaled_val_data, p)
    X_test, y_test = create_dataset(scaled_test_data, p)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    return X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, scaler, p