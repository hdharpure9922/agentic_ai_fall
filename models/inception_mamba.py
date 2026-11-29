"""Multi-scale encoder and bidirectional input-selective state-space model."""

import torch
from torch import nn
from torch.nn import functional as F


class MultiScaleInception1D(nn.Module):
    def __init__(self, channels, kernels=(1, 3, 5, 7, 11, 15)):
        super().__init__()
        width = max(4, channels // len(kernels))
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv1d(channels, width, kernel, padding=kernel // 2),
                                                     nn.GELU()) for kernel in kernels])
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(channels, width, 1), nn.GELU())
        self.mix = nn.Conv1d(width * (len(kernels) + 1), channels, 1)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(channels, max(4, channels // 4), 1),
                                       nn.GELU(), nn.Conv1d(max(4, channels // 4), channels, 1), nn.Sigmoid())
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, inputs):
        features = self.mix(torch.cat([branch(inputs) for branch in self.branches] + [self.pool(inputs)], dim=1))
        return F.gelu(self.norm(inputs + features * self.attention(features)))


class BiSelectiveSSMBlock(nn.Module):
    """Selective diagonal SSM, with a vectorized stable parallel affine scan."""
    def __init__(self, channels, state_dim=16, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(channels, channels)
        self.delta = nn.Linear(channels, channels)
        self.bc = nn.Linear(channels, 2 * state_dim)
        self.log_a = nn.Parameter(torch.log(torch.arange(1, state_dim + 1, dtype=torch.float32)).repeat(channels, 1))
        self.output = nn.Linear(2 * channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def scan(self, inputs):
        value = self.input_proj(inputs)
        delta = F.softplus(self.delta(inputs)).clamp(max=5.0)
        b_value, c_value = self.bc(inputs).chunk(2, dim=-1)
        decay = torch.exp(-delta.unsqueeze(-1) * self.log_a.exp())
        drive = delta.unsqueeze(-1) * value.unsqueeze(-1) * b_value.unsqueeze(-2)
        # Parallel prefix composition of affine recurrences avoids Python time steps.
        step = 1
        while step < inputs.shape[1]:
            old_decay, old_drive = decay, drive
            decay = torch.cat((old_decay[:, :step], old_decay[:, step:] * old_decay[:, :-step]), dim=1)
            drive = torch.cat((old_drive[:, :step], old_drive[:, step:] + old_decay[:, step:] * old_drive[:, :-step]), dim=1)
            step *= 2
        return (drive * c_value.unsqueeze(-2)).sum(-1)

    def forward(self, inputs):
        forward = self.scan(inputs)
        backward = self.scan(inputs.flip(1)).flip(1)
        return self.norm(inputs + self.dropout(self.output(torch.cat((forward, backward), dim=-1))))


def compute_10ch_kinematics(inputs):
    acc, gyro = inputs[:, :3, :], inputs[:, 3:, :]
    smv_acc = torch.norm(acc, p=2, dim=1, keepdim=True)
    smv_gyro = torch.norm(gyro, p=2, dim=1, keepdim=True)
    jerk = torch.zeros_like(smv_acc)
    jerk[:, :, 1:] = torch.norm(acc[:, :, 1:] - acc[:, :, :-1], p=2, dim=1, keepdim=True) * 100.0
    g_ref = torch.mean(acc[:, :, :50], dim=2, keepdim=True)
    cos_tilt = torch.sum(acc * g_ref, dim=1, keepdim=True) / (
        torch.norm(acc, p=2, dim=1, keepdim=True) * torch.norm(g_ref, p=2, dim=1, keepdim=True) + 1e-6)
    return torch.cat((acc, gyro, smv_acc, smv_gyro, jerk, cos_tilt), dim=1)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels), nn.Sigmoid())
    def forward(self, inputs):
        weights = self.fc(self.pool(inputs).squeeze(-1))
        return inputs * weights.unsqueeze(-1)


class InceptionMamba(nn.Module):
    def __init__(self, channels=10, latent_dim=64, ssm_state_dim=16, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(channels, latent_dim, 7, stride=2, padding=3), nn.BatchNorm1d(latent_dim), nn.GELU())
        self.attention = ChannelAttention(latent_dim)
        self.inception = nn.Sequential(MultiScaleInception1D(latent_dim), nn.MaxPool1d(2),
                                       MultiScaleInception1D(latent_dim), nn.MaxPool1d(2))
        self.ssm = BiSelectiveSSMBlock(latent_dim, ssm_state_dim, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent_dim, 1))

    def forward(self, inputs):
        inputs = compute_10ch_kinematics(inputs)
        features = self.attention(self.stem(inputs))
        features = self.inception(features).transpose(1, 2)
        features = self.ssm(features).mean(dim=1)
        return torch.sigmoid(self.head(features)).squeeze(-1), F.normalize(features, dim=-1)