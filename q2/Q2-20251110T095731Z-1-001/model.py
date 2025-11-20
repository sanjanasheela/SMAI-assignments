import torch
import torch.nn as nn

class LinearAR(nn.Module):
    def __init__(self, p):
        super(LinearAR, self).__init__()
        self.linear = nn.Linear(p, 1)

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(2)
        return self.linear(x)

class SimpleMLP(nn.Module):
    def __init__(self, p, hidden_size=64):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(p, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(2)
        return self.net(x)

class SimpleRNN(nn.Module):
    def __init__(self, p, hidden_size=64, num_layers=2):
        super(SimpleRNN, self).__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        return self.fc(hn[-1])

class SimpleGRU(nn.Module):
    def __init__(self, p, hidden_size=64, num_layers=2):
        super(SimpleGRU, self).__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, hn = self.gru(x)
        return self.fc(hn[-1])
