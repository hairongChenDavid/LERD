# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

# Interval [a, b] = [1/18, 1/6] and tanh mapping parameters.
A, B = 1.0 / 18.0, 1.0 / 6.0
M, H = (A + B) / 2.0, (B - A) / 2.0       # M = 1/9, H = 1/18
TAU = 1.5                                 # Tanh temperature.
C = 0.01                                   # r = C / z  -> r ∈ [0.06, 0.18]
OFFSET = -3.0

class ZHead(nn.Module):
    """Single-channel two-layer MLP; maps z into (A, B) with tanh, then r = C / z."""
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.fc2.bias)  # Make the initial mean near 0, so z starts near M=1/9.
        self.relu = nn.ReLU()

    def forward(self, emb):  # emb: [B, in_dim]
        x = self.fc1(emb)
        x = self.relu(self.fc2(x)).squeeze(-1) + 1e-12       # [B]
        v = torch.clamp((x+OFFSET) / TAU, -10.0, 10.0)  # Numerical guard.
        z = M + H * torch.tanh(v)              # (A, B)
        z = torch.clamp(z, A + 1e-8, B - 1e-8) # Additional guard.
        r = C / z
        return r, z

class MultiChannelZHead(nn.Module):
    """Independent ZHead for each channel."""
    def __init__(self, in_dim=250, hidden=128, channels=19):
        super().__init__()
        self.channels = channels
        self.heads = nn.ModuleList([ZHead(in_dim, hidden) for _ in range(channels)])

    def forward(self, x):  # x: [B, C, 1, D], where C=channels and D=in_dim.
        # print(x.shape)
        # x = x.squeeze(1)
        assert x.dim() == 4 and x.size(1) == self.channels and x.size(2) == 1
        B, C, _, D = x.shape
        x = x.squeeze(2)  # [B, C, D]
        r_list, z_list = [], []
        for c in range(C):
            r_c, z_c = self.heads[c](x[:, c, :])  # Per-channel independent head.
            r_list.append(r_c)  # [B]
            z_list.append(z_c)  # [B]
        r = torch.stack(r_list, dim=1)  # [B, C]
        z = torch.stack(z_list, dim=1)  # [B, C]
        return r, z

def prior_loss_L2norm(r, phi_prime_hz):
    """
    Per-sample L2 norm aggregated over the batch:
    mean over batch of || r - 0.01*phi' ||_2 over channels.
    r, phi_prime_hz: [B, C]
    """
    target = C * phi_prime_hz
    # Compute the channel-wise L2 norm per sample, then average over the batch.
    per_sample_l2 = torch.norm(r - target, p=2, dim=1)  # [B]
    return per_sample_l2.mean()

