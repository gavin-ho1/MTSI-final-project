"""Streaming causal backbones. Each maps (B, T, C) input -> (B, T) per-token
risk logits, using only past tokens at each position (causal). The LRU is the
default; GRU/TCN/LSTM/Transformer are provided for ablation parity with SOTERIA.

The head is shared: input projection -> LayerNorm -> Dropout -> backbone ->
LayerNorm -> Dropout -> Linear(->1). sigmoid(logit) is the per-token risk.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class LRUCell(nn.Module):
    """Linear Recurrent Unit (Orvieto et al. 2023), diagonal complex SSM.

        h_t = A ⊙ h_{t-1} + B · u_t        (complex)
        y_t = 2·Re(C · h_t) + D · u_t

        A = diag(r·e^{iθ}),  r = exp(-exp(ν_log)) ∈ (0,1),  θ = exp(θ_log)

    r is parameterised through a double exponential so eigenvalues stay strictly
    inside the unit circle -> unconditionally stable, no gating.
    """

    def __init__(self, d_model: int, d_state: int, r_min: float = 0.0,
                 r_max: float = 0.99, max_phase: float = math.pi * 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Init eigenvalue magnitudes/phases on a ring (LRU paper scheme).
        u1 = torch.rand(d_state)
        u2 = torch.rand(d_state)
        nu_log = torch.log(-0.5 * torch.log(u1 * (r_max**2 - r_min**2) + r_min**2))
        theta_log = torch.log(max_phase * u2)
        self.nu_log = nn.Parameter(nu_log)
        self.theta_log = nn.Parameter(theta_log)

        # Input (B) and output (C) projections, complex via re/im parts.
        self.B_re = nn.Parameter(torch.randn(d_state, d_model) / math.sqrt(2 * d_model))
        self.B_im = nn.Parameter(torch.randn(d_state, d_model) / math.sqrt(2 * d_model))
        self.C_re = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.C_im = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.D = nn.Parameter(torch.randn(d_model))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, T, d_model). Causal linear recurrence
        #     h_t = A ⊙ h_{t-1} + B·u_t  =>  h_t = Σ_{k<=t} A^{t-k} (B·u_k)
        # Because A is diagonal and time-invariant, we evaluate the whole scan as
        # one masked power-matrix contraction instead of a T-step Python loop.
        # This is exact and, since |A|<1, the powers decay (numerically stable).
        B, T, _ = u.shape
        r = torch.exp(-torch.exp(self.nu_log))           # (S,) in (0,1)
        theta = torch.exp(self.theta_log)                # (S,)
        a = torch.complex(r * torch.cos(theta), r * torch.sin(theta))  # (S,)
        gamma = torch.sqrt((1.0 - r**2).clamp_min(1e-4)) # (S,) state-variance norm

        B_c = torch.complex(self.B_re, self.B_im)        # (S, d_model)
        C_c = torch.complex(self.C_re, self.C_im)        # (d_model, S)
        uc = u.to(B_c.dtype)
        bu = torch.einsum("sd,btd->bts", B_c, uc) * gamma  # (B, T, S)

        # Power tensor P[t,k,s] = a_s^{t-k} for t>=k else 0.
        idx = torch.arange(T, device=u.device)
        diff = idx[:, None] - idx[None, :]               # (T, T)
        loga = torch.log(a)                              # (S,) complex
        # a_pow[j, s] = exp(j · log a_s); decays because Re(log a) < 0.
        a_pow = torch.exp(idx.to(loga.dtype)[:, None] * loga[None, :])  # (T, S)
        P = a_pow[diff.clamp_min(0)]                      # (T, T, S)
        P = P * (diff >= 0).unsqueeze(-1)                # causal mask

        h = torch.einsum("tks,bks->bts", P, bu)          # (B, T, S) complex
        y = 2.0 * torch.einsum("ds,bts->btd", C_c, h).real  # (B, T, d_model)
        return y + u * self.D                            # skip connection

    # ------------------------------------------------------------------
    # Incremental (streaming) interface: O(1) per step, vs. forward()'s
    # O(T^2) full-sequence scan. Mathematically identical -- forward() just
    # unrolls the same recurrence h_t = a*h_{t-1} + B*u_t as one masked
    # power-matrix contraction so training can batch over T in parallel; at
    # inference there's no T to parallelise over, so carry h_t directly.
    def init_state(self, batch_size: int, device) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_state, dtype=torch.complex64, device=device)

    def step(self, u_t: torch.Tensor, h_prev: torch.Tensor):
        # u_t: (B, d_model), h_prev: (B, d_state) complex -> (y_t: (B, d_model), h_t)
        r = torch.exp(-torch.exp(self.nu_log))
        theta = torch.exp(self.theta_log)
        a = torch.complex(r * torch.cos(theta), r * torch.sin(theta))  # (S,)
        gamma = torch.sqrt((1.0 - r**2).clamp_min(1e-4))

        B_c = torch.complex(self.B_re, self.B_im)
        C_c = torch.complex(self.C_re, self.C_im)
        uc = u_t.to(B_c.dtype)
        bu = torch.einsum("sd,bd->bs", B_c, uc) * gamma   # (B, S)

        h_t = h_prev * a.unsqueeze(0) + bu                # (B, S) complex
        y_t = 2.0 * torch.einsum("ds,bs->bd", C_c, h_t).real + u_t * self.D
        return y_t, h_t


class _Head(nn.Module):
    """Shared input projection + output head around a backbone module."""

    def __init__(self, in_dim: int, cfg: ModelConfig, backbone: nn.Module):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, cfg.d_model)
        self.norm_in = nn.LayerNorm(cfg.d_model)
        self.drop_in = nn.Dropout(cfg.dropout)
        self.backbone = backbone
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.drop_out = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(cfg.d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop_in(self.norm_in(self.in_proj(x)))
        h = self.backbone(h)
        h = self.drop_out(self.norm_out(h))
        return self.out(h).squeeze(-1)                   # (B, T) logits

    # ------------------------------------------------------------------
    # Incremental (streaming) interface -- only available when the backbone
    # supports it (lru, gru, lstm). TCN/transformer have no cheap O(1) step
    # form and are left out; callers should fall back to windowed forward().
    def supports_incremental(self) -> bool:
        return hasattr(self.backbone, "step") and hasattr(self.backbone, "init_state")

    def init_state(self, batch_size: int, device) -> object:
        return self.backbone.init_state(batch_size, device)

    def step(self, x_t: torch.Tensor, state: object):
        # x_t: (B, in_dim) raw features at the newest timestep only.
        h = self.drop_in(self.norm_in(self.in_proj(x_t)))
        h, state = self.backbone.step(h, state)
        h = self.drop_out(self.norm_out(h))
        return self.out(h).squeeze(-1), state             # (B,) logit, new state


class _CausalTCN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        layers = []
        for i in range(cfg.tcn_layers):
            d = 2**i
            pad = (cfg.tcn_kernel - 1) * d
            layers.append(nn.Conv1d(cfg.d_model, cfg.d_model, cfg.tcn_kernel,
                                    padding=pad, dilation=d))
            layers.append(nn.GELU())
        self.layers = nn.ModuleList(layers)
        self.chomp = [(cfg.tcn_kernel - 1) * (2**i) for i in range(cfg.tcn_layers)]

    def forward(self, x):
        h = x.transpose(1, 2)                            # (B, C, T)
        ci = 0
        for layer in self.layers:
            if isinstance(layer, nn.Conv1d):
                h = layer(h)[..., : -self.chomp[ci]] if self.chomp[ci] > 0 else layer(h)
                ci += 1
            else:
                h = layer(h)
        return h.transpose(1, 2)


class _CausalTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        enc = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.transformer_heads, dim_feedforward=2 * cfg.d_model,
            dropout=cfg.dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, cfg.transformer_layers)

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        return self.enc(x, mask=mask)


class _RNNWrap(nn.Module):
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn
        self.is_lstm = isinstance(rnn, nn.LSTM)

    def forward(self, x):
        return self.rnn(x)[0]

    # GRU/LSTM are natively O(1)-per-step recurrent; just feed one step at a
    # time with the carried hidden state instead of the whole window.
    def init_state(self, batch_size: int, device):
        h0 = torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=device)
        return (h0, torch.zeros_like(h0)) if self.is_lstm else h0

    def step(self, u_t: torch.Tensor, state):
        y, state = self.rnn(u_t.unsqueeze(1), state)      # u_t: (B, d_model) -> (B, 1, d_model)
        return y.squeeze(1), state


def build_model(in_dim: int, cfg: ModelConfig) -> nn.Module:
    b = cfg.backbone
    if b == "lru":
        backbone: nn.Module = LRUCell(cfg.d_model, cfg.d_state,
                                      r_min=cfg.lru_r_min, r_max=cfg.lru_r_max)
    elif b == "gru":
        backbone = _RNNWrap(nn.GRU(cfg.d_model, cfg.d_model, batch_first=True))
    elif b == "lstm":
        backbone = _RNNWrap(nn.LSTM(cfg.d_model, cfg.d_model, batch_first=True))
    elif b == "tcn":
        backbone = _CausalTCN(cfg)
    elif b == "transformer":
        backbone = _CausalTransformer(cfg)
    else:
        raise ValueError(f"unknown backbone: {b}")
    return _Head(in_dim, cfg, backbone)
