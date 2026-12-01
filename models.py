import torch
import torch.nn as nn


class BatchNormReLU(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.norm = nn.BatchNorm1d(features)

    def forward(self, x):
        return torch.relu(self.norm(x.transpose(1, 2)).transpose(1, 2))


class LSTMKWS(nn.Module):
    """2-laags LSTM over tijdsframes, mean-pooling en een genormaliseerde classifier."""
    def __init__(self, n_mels=40, hidden=64, layers=2, n_classes=2,
                 dropout=0.2, batchnorm=False):
        super().__init__()
        self.lstm = nn.LSTM(n_mels, hidden, layers, batch_first=True, dropout=dropout)
        self.fc = (
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, n_classes),
            )
            if batchnorm else nn.Linear(hidden, n_classes)
        )

    def forward(self, x):                      # x: (B, T, n_mels)
        out, _ = self.lstm(x)
        return self.fc(out.mean(dim=1))


class KWT(nn.Module):
    """Vereenvoudigde Keyword Transformer: elk tijdsframe = 1 token, CLS-token + positional emb."""
    def __init__(self, n_mels=40, T=101, dim=64, depth=3, heads=4, n_classes=2,
                 dropout=0.1, batchnorm=False):
        super().__init__()
        self.proj = nn.Linear(n_mels, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, T + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        activation = BatchNormReLU(dim * 2) if batchnorm else nn.ReLU()
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=dropout,
                                           activation=activation,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.fc = (
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim, n_classes),
            )
            if batchnorm else nn.Linear(dim, n_classes)
        )

    def forward(self, x):                      # x: (B, T, n_mels)
        x = self.proj(x)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        x = x + self.pos[:, : x.size(1)]
        x = self.norm(self.enc(x))
        return self.fc(x[:, 0])


def build_models(n_classes, config=None):
    if config is None:
        return {
            "LSTM": LSTMKWS(n_classes=n_classes),
            "KWT": KWT(n_classes=n_classes),
        }

    lstm_config = config.get("LSTM", config)
    kwt_config = config.get("KWT", config)
    return {
        "LSTM": LSTMKWS(
            n_classes=n_classes,
            hidden=lstm_config.get("hidden_dim", 64),
            dropout=lstm_config.get("dropout", 0.2),
            batchnorm=lstm_config.get("batchnorm", False),
        ),
        "KWT": KWT(
            n_classes=n_classes,
            dim=kwt_config.get("hidden_dim", 64),
            dropout=kwt_config.get("dropout", 0.1),
            batchnorm=kwt_config.get("batchnorm", False),
        ),
    }