import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphBuilder(nn.Module):
    """
    Build graph node features and edge weights from an EEG tensor x in R[B, N, 1, T].

    node_feat : [B, N, T]               # 1 x T temporal feature per node
    edge_w    : [B, N, N]               # symmetric positive edge weights, diag = 0

    Three edge-weight modes are supported:
        - 'exp'   : w = exp(-γ · diff)
        - 'gauss' : w = exp(-γ · diff²)
        - 'inv1'  : w = 1 / (1 + γ · diff)

    γ is parameterized by learnable raw_gamma and constrained positive by softplus.
    """

    def __init__(self, init_gamma: float = 1.0, mode: str = "exp", eps: float = 1e-6):
        """
        Parameters
        ----------
        init_gamma : positive initial value for gamma
        mode       : 'exp' | 'gauss' | 'inv1'
        eps        : numerical guard for 'inv1'
        """
        super().__init__()
        assert mode in ("exp", "gauss", "inv1"), "mode must be 'exp', 'gauss', or 'inv1'"
        # raw_gamma is unconstrained; softplus(raw_gamma) makes gamma positive.
        self.raw_gamma = nn.Parameter(torch.log(torch.expm1(torch.tensor(init_gamma))))
        self.mode = mode
        self.eps = eps

    # ------------------------------------------------------------------
    @staticmethod
    def _pairwise_abs_diff(s: torch.Tensor) -> torch.Tensor:
        """s:[B,N] → |s_i-s_j|:[B,N,N]"""
        return (s.unsqueeze(2) - s.unsqueeze(1)).abs()

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : [B, N, 1, T]

        Returns
        -------
        node_feat : [B, N, T]
        edge_w    : [B, N, N]   symmetric positive weights, diag=0
        """
        B, N, T = x.shape
        node_feat = x

        # Scalar node summary; mean can be replaced by another statistic if needed.
        s = node_feat.mean(dim=-1)                   # [B,N]

        diff = self._pairwise_abs_diff(s)            # [B,N,N]

        gamma_pos = F.softplus(self.raw_gamma) + 1e-8   # Positive and differentiable.

        if self.mode == "exp":                       # Exponential decay.
            edge_w = torch.exp(-gamma_pos * diff)
        elif self.mode == "gauss":                   # Gaussian kernel.
            edge_w = torch.exp(-gamma_pos * diff.pow(2))
        else:                                        # Reciprocal kernel.
            edge_w = 1.0 / (1.0 + gamma_pos * diff + self.eps)

        # Remove self-loops.
        eye = torch.eye(N, device=edge_w.device, dtype=edge_w.dtype)
        edge_w = edge_w * (1.0 - eye)

        return node_feat, edge_w


# -------------------------- Unit test --------------------------
if __name__ == "__main__":
    B, N, T = 8, 19, 256
    x = torch.randn(B, N, 1, T)

    for mode in ("exp", "gauss", "inv1"):
        gb = GraphBuilder(init_gamma=2.0, mode=mode)
        node_feat, edge_w = gb(x)

        assert node_feat.shape == (B, N, T)
        assert edge_w.shape == (B, N, N)
        assert torch.all(edge_w >= 0)

        # Simple gradient check.
        loss = edge_w.mean()
        loss.backward()
        print(f"{mode:5s} | γ={F.softplus(gb.raw_gamma).item():.4f} | "
              f"node_feat {node_feat.shape} | edge_w {edge_w.shape}")
