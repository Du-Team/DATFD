import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralPhaseAligner(nn.Module):
    def __init__(self, period_len: int, dropout: float = 0.0):
        super().__init__()
        freq_dim = period_len // 2 + 1
        self.complex_weight = nn.Parameter(
            torch.randn(freq_dim, dtype=torch.cfloat) / (freq_dim ** 0.5)
        )
        self.norm = nn.LayerNorm(period_len)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        period_len = x.shape[-1]
        residual = x

        x_f = torch.fft.rfft(x, dim=-1)
        x_f = x_f * self.complex_weight
        x_out = torch.fft.irfft(x_f, n=period_len, dim=-1)

        return self.norm(residual + self.drop(x_out))



class RevIN(nn.Module):

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def normalize(self, x):
        mu = x.mean(dim=1, keepdim=True)
        sigma = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt()
        return (x - mu) / sigma, (mu, sigma)

    def denormalize(self, y, stats):
        mu, sigma = stats
        return y * sigma + mu


class DualAxisDecouplingBlock(nn.Module):

    def __init__(self, seq_len: int, period_len: int, dropout: float = 0.0):
        super().__init__()
        self.period_len = period_len
        self.n_periods = math.ceil(seq_len / period_len)
        self.padded_len = self.n_periods * period_len
        self.pad_len = self.padded_len - seq_len


        self.spa = SpectralPhaseAligner(period_len, dropout)
        self.ctm = nn.Linear(self.n_periods, self.n_periods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape

        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode='circular')

        x = x.reshape(B * C, self.n_periods, self.period_len)

        x = self.spa(x)

        x = x.transpose(1, 2)

        x = self.ctm(x)

        x = x.transpose(1, 2).reshape(B, C, self.padded_len)
        if self.pad_len > 0:
            x = x[..., :L]

        return x


class Model(nn.Module):

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        dropout = getattr(configs, 'dropout', 0.1)
        top_k = getattr(configs, 'DATFD_top_k', 3)

        periods = []
        for divisor in range(2, top_k + 20):
            p = self.seq_len // divisor
            if p < 2:
                break
            if p not in periods:
                periods.append(p)
            if len(periods) == top_k:
                break
        self.periods = periods
        self.top_k = len(periods)

        self.revin = RevIN(self.enc_in)

        self.branches = nn.ModuleList([
            DualAxisDecouplingBlock(self.seq_len, p, dropout)
            for p in self.periods
        ])

        self.fusion_weights = nn.Parameter(torch.ones(self.top_k))

        self.pred_head = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        x, stats = self.revin.normalize(x_enc)

        x = x.permute(0, 2, 1)

        branch_outputs = [branch(x) for branch in self.branches]

        attn = torch.softmax(self.fusion_weights, dim=0)
        z = sum(attn[k] * branch_outputs[k] for k in range(self.top_k))

        y = self.pred_head(z)

        y = y.permute(0, 2, 1)

        y = self.revin.denormalize(y, stats)

        return y
