import math
import torch
from torch import nn
from torch.nn import init
import torch.nn.functional as F


class GCN(nn.Module):
    """
    Single-layer graph convolution:
        Z = Â X W + b
    Supports batched inputs:
        A: [B,N,N] or [N,N]
        X: [B,N,F] or [N,F]
    """
    def __init__(self,
                 in_features:  int,
                 out_features: int,
                 bias:         bool = True,
                 normalize:    bool = True):
        super().__init__()
        self.normalize = normalize

        # W, b
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.reset_parameters()

    # ------------------------------------------------------------
    def reset_parameters(self):
        """Initialization strategy kept consistent with the original implementation."""
        if self.linear.in_features == self.linear.out_features:
            init.orthogonal_(self.linear.weight)
        else:
            bound = math.sqrt(3 / self.linear.in_features)
            init.uniform_(self.linear.weight, -bound, bound)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    # ------------------------------------------------------------
    @staticmethod
    def _normalize_adj(A: torch.Tensor):
        """
        Ā = D^(-1/2) · (A + I) · D^(-1/2)
        A : [B,N,N]  or [N,N]
        """
        if A.dim() == 2:          # [N,N]  → [1,N,N]
            A = A.unsqueeze(0)
        B, N, _ = A.shape
        I = torch.eye(N, device=A.device, dtype=A.dtype).expand(B, -1, -1)
        A_tilde = A + I

        deg = A_tilde.sum(-1)                     # [B,N]
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.

        D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)   # [B,N,N]
        return D_inv_sqrt @ A_tilde @ D_inv_sqrt      # [B,N,N]

    # ------------------------------------------------------------
    def forward(self, X: torch.Tensor, A: torch.Tensor):
        """
        Parameters
        ----------
        X : [B,N,F] or [N,F]
        A : [B,N,N] or [N,N]

        Returns
        -------
        Z : [B,N,out_features]
        """
        # --- broadcast batch ---
        if X.dim() == 2:          # [N,F]
            X = X.unsqueeze(0)    # -> [1,N,F]
        if A.dim() == 2:          # [N,N]
            A = A.unsqueeze(0)    # -> [1,N,N]
        B = X.size(0)

        # --- (optional) normalize adjacency ---
        if self.normalize:
            A_hat = self._normalize_adj(A)        # [B,N,N]
        else:
            A_hat = A

        # --- graph convolution ---
        AX   = torch.bmm(A_hat, X)                # [B,N,F]
        Z    = self.linear(AX)                    # [B,N,out]
        return Z                                  # No activation; the caller decides.
