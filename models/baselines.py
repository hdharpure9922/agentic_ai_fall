"""Reference neural baselines with a shared probability/embedding interface."""

import torch
from torch import nn
from torch.nn import functional as F
from models.inception_mamba import compute_10ch_kinematics


class DeepConvLSTM(nn.Module):
    def __init__(self, channels=10, latent_dim=64, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(channels, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(64, latent_dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent_dim, 1))

    def forward(self, inputs):
        inputs = compute_10ch_kinematics(inputs)
        features, _ = self.lstm(self.conv(inputs).transpose(1, 2))
        features = features[:, -1]
        return torch.sigmoid(self.head(features)).squeeze(-1), F.normalize(features, dim=-1)


class TemporalConvNet(nn.Module):
    def __init__(self, channels=10, latent_dim=64, dropout=0.2):
        super().__init__()
        layers = []
        for index, dilation in enumerate((1, 2, 4, 8)):
            layers.extend([nn.Conv1d(10 if index == 0 else latent_dim, latent_dim, 3,
                                     padding=dilation, dilation=dilation), nn.ReLU(), nn.Dropout(dropout)])
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, inputs):
        inputs = compute_10ch_kinematics(inputs)
        features = self.network(inputs).mean(dim=-1)
        return torch.sigmoid(self.head(features)).squeeze(-1), F.normalize(features, dim=-1)


class PatchTSTLite(nn.Module):
    def __init__(self, channels=10, latent_dim=64, dropout=0.2, patch_size=20):
        super().__init__()
        self.patch = nn.Conv1d(10, latent_dim, patch_size, stride=patch_size)
        self.position = nn.Parameter(torch.zeros(1, 300 // patch_size, latent_dim))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(latent_dim, 4, latent_dim * 2,
                                                                         dropout, batch_first=True), 2)
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, inputs):
        inputs = compute_10ch_kinematics(inputs)
        features = self.patch(inputs).transpose(1, 2)
        features = self.encoder(features + self.position[:, :features.shape[1]]).mean(dim=1)
        return torch.sigmoid(self.head(features)).squeeze(-1), F.normalize(features, dim=-1)


class OneDResNet(nn.Module):
    """Compact 1D residual CNN baseline for fair subject-independent comparison."""
    def __init__(self, channels=10, latent_dim=64, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(channels, latent_dim, 7, padding=3), nn.BatchNorm1d(latent_dim), nn.GELU())
        self.block1 = nn.Sequential(nn.Conv1d(latent_dim, latent_dim, 5, padding=2), nn.BatchNorm1d(latent_dim),
                                    nn.GELU(), nn.Conv1d(latent_dim, latent_dim, 5, padding=2), nn.BatchNorm1d(latent_dim))
        self.block2 = nn.Sequential(nn.Conv1d(latent_dim, latent_dim, 3, padding=1), nn.BatchNorm1d(latent_dim),
                                    nn.GELU(), nn.Conv1d(latent_dim, latent_dim, 3, padding=1), nn.BatchNorm1d(latent_dim))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, inputs):
        inputs = compute_10ch_kinematics(inputs)
        stem_features = self.stem(inputs)
        features = F.gelu(stem_features + self.block1(stem_features))
        features = F.gelu(features + self.block2(features)).mean(dim=-1)
        features = self.dropout(features)
        return torch.sigmoid(self.head(features)).squeeze(-1), F.normalize(features, dim=-1)


class VanillaMamba(nn.Module):
    """Vanilla diagonal state-space baseline using the same input-selective affine recurrence."""
    def __init__(self, channels=10, latent_dim=64, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(channels, latent_dim, 7, padding=3), nn.GELU())
        self.recurrence = nn.LSTM(latent_dim, latent_dim, batch_first=True, bidirectional=True)
        self.project = nn.Linear(2 * latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, inputs):
        inputs = compute_10ch_kinematics(inputs)
        features = self.encoder(inputs).transpose(1, 2)
        features, _ = self.recurrence(features)
        features = self.project(features).mean(dim=1)
        features = self.dropout(features)
        return torch.sigmoid(self.head(features)).squeeze(-1), F.normalize(features, dim=-1)