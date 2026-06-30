import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal, Dict
import math

# ---------- Utility: build Pearson prior from x ----------
@torch.no_grad()
def build_pearson_prior(x_raw: torch.Tensor) -> torch.Tensor:
    """
    x_raw: [B, 1, N, L] or [B, N, L]
    Returns s in [-1, 1] with shape [B, N, N].
    The matrix is symmetric; the diagonal is near 1 and ignored by the loss.
    Correlation signs are preserved for Fisher-z alignment.
    """
    if x_raw.dim() == 4:
        x = x_raw[:, 0, :, :]        # [B,N,L]
    else:
        x = x_raw                     # [B,N,L]
    B, N, L = x.shape
    x = x - x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-12)
    x = x / std
    s = torch.matmul(x, x.transpose(1, 2)) / (L - 1)   # [-1,1]
    s = (s + s.transpose(1, 2)) / 2.0                  # Numerical symmetrization.
    return s

# ---------- Core Fisher-z alignment loss ----------
class PearsonFisherAlignLoss(nn.Module):
    """
    Edge-wise Fisher-z alignment:
      1) s_ij = Pearson(x_i, x_j)
      2) z_obs = atanh(s_ij)
      3) rho_ij = 2*e_ij - 1, or transform A_pred
      4) z_pred = atanh(ρ_ij)
      5) L = mean_{i<j} [ (z_obs - z_pred)^2 / (2 σ_ij^2) + 0.5 log σ_ij^2 ]
         - Homoscedastic case: σ_ij = 1
         - Heteroscedastic case: σ_ij = eps + softplus(MLP([x_i, x_j]))
    """
    def __init__(
        self,
        lambda_corr: float = 1.0,
        clip_delta: float = 1e-6,                     # Guard atanh boundaries.
        pred_transform: Literal["identity","sigmoid","clip01"] = "identity",
        heteroscedastic: bool = False,
        node_feat_mode: Literal["meanstd","flat"] = "meanstd",
        feat_hidden: int = 64,                        # Used only when heteroscedastic=True.
        eps_sigma: float = 1e-6,
    ):
        super().__init__()
        self.lambda_corr = float(lambda_corr)
        self.clip_delta = float(clip_delta)
        self.pred_transform = pred_transform
        self.hetero = bool(heteroscedastic)
        self.eps_sigma = float(eps_sigma)

        # Optional heteroscedastic MLP: input dimension 2D or 2L, output dimension 1.
        if self.hetero:
            self.mlp_sigma = None  # Lazily initialized on the first forward pass.
            self.node_feat_mode = node_feat_mode
            self.feat_hidden = int(feat_hidden)

    @staticmethod
    def _atanh_safe(x: torch.Tensor, delta: float) -> torch.Tensor:
        x = x.clamp(-1.0 + delta, 1.0 - delta)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))   # Numerically stable atanh.

    def _pred_to_rho(self, A_pred: torch.Tensor) -> torch.Tensor:
        if self.pred_transform == "identity":
            # Assume A_pred is in (0, 1).
            rho = 2.0 * A_pred - 1.0
        elif self.pred_transform == "sigmoid":
            rho = 2.0 * torch.sigmoid(A_pred) - 1.0
        else:  # "clip01"
            rho = 2.0 * A_pred.clamp(0.0, 1.0) - 1.0
        return rho

    def _node_features(self, x_raw: torch.Tensor) -> torch.Tensor:
        """
        Return node features Xf: [B, N, D].
        meanstd: concatenate per-node (mean, std), so D=2.
        flat: use the flattened time series directly, so D=L.
        The flat mode is suitable for small inputs but not recommended for large inputs.
        """
        if x_raw.dim() == 4:
            x = x_raw[:, 0, :, :]  # [B,N,L]
        else:
            x = x_raw
        if self.node_feat_mode == "meanstd":
            m = x.mean(dim=-1, keepdim=True)
            s = x.std(dim=-1, keepdim=True)
            return torch.cat([m, s], dim=-1)  # [B,N,2]
        else:
            return x  # [B,N,L]

    def _build_sigma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """
        Build symmetric heteroscedastic sigma_ij with shape [B, N, N].
        """
        Xf = self._node_features(x_raw)          # [B,N,D]
        B, N, D = Xf.shape

        # Create the MLP on the first call.
        if self.mlp_sigma is None:
            self.mlp_sigma = nn.Sequential(
                nn.Linear(2*D, self.feat_hidden), nn.ReLU(inplace=True),
                nn.Linear(self.feat_hidden, 1)
            ).to(Xf.device)

        xi = Xf.unsqueeze(2).expand(B, N, N, D)
        xj = Xf.unsqueeze(1).expand(B, N, N, D)
        feat_ij = torch.cat([xi, xj], dim=-1).reshape(B*N*N, 2*D)
        feat_ji = torch.cat([xj, xi], dim=-1).reshape(B*N*N, 2*D)

        u_ij = self.mlp_sigma(feat_ij).view(B, N, N)
        u_ji = self.mlp_sigma(feat_ji).view(B, N, N)
        u = 0.5 * (u_ij + u_ji)                  # Symmetrize.
        sigma = self.eps_sigma + F.softplus(u)   # >0
        return sigma

    def forward(self, A_pred: torch.Tensor, x_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        A_pred: [B,N,N]
        x_raw : [B,1,N,L] or [B,N,L]
        return: {"loss": scalar, "A_ref": [B,N,N], "z_obs": [B,N,N], "z_pred":[B,N,N]}
        """
        B, N, _ = A_pred.shape
        device = A_pred.device

        # 1) Pearson prior graph.
        s_obs = build_pearson_prior(x_raw)                        # [B,N,N] in [-1,1]

        # 2) Fisher-z
        z_obs  = self._atanh_safe(s_obs, self.clip_delta)         # [B,N,N]
        rho    = self._pred_to_rho(A_pred)                        # [-1,1]
        z_pred = self._atanh_safe(rho,   self.clip_delta)

        # 3) Variance.
        if self.hetero:
            sigma = self._build_sigma(x_raw)                      # [B,N,N]
        else:
            sigma = torch.ones_like(z_obs)                        # Homoscedastic sigma = 1.

        # 4) Upper-triangular mask, excluding the diagonal.
        tri = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
        tri = tri.unsqueeze(0).expand(B, -1, -1)

        # 5) Heteroscedastic Gaussian NLL for correlation alignment.
        diff2 = (z_obs - z_pred).pow(2)
        nll = diff2 / (2.0 * sigma.pow(2)) + 0.5 * torch.log(sigma.pow(2))
        loss = self.lambda_corr * nll[tri].mean()

        return {"loss": loss, "A_ref": s_obs, "z_obs": z_obs, "z_pred": z_pred}, A_pred, s_obs


# ============================================================
# 6) Minimal unit test
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    # Fake alpha-like EEG
    B, N, L = 2, 19, 512
    fs = 1000.0
    t = torch.arange(L) / fs
    base = (torch.sin(2 * math.pi * 10.0 * t)[None, None, :] +
            0.5 * torch.sin(2 * math.pi * 12.0 * t)[None, None, :])
    x = base + 0.2 * torch.randn(B, N, L)
    x = x.unsqueeze(1)  # [B,1,N,L]

    # A_pred: some precomputed edge weights (e.g., from a model)
    A_pred = torch.randn(B, N, N)

    loss_fn = PearsonFisherAlignLoss()
    out = loss_fn(A_pred, x)
    print("loss =", out["loss"].item())
