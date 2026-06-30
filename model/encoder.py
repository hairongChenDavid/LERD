import torch
import torch.nn as nn


class Conv2dWithConstraint(nn.Conv2d):
    """EEGNet-style max-norm constraint ‖w‖₂ ≤ max_norm."""
    def __init__(self, *args, max_norm=1, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        # NOTE: in-place .data usage is discouraged; see review below.
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class Encoder(nn.Module):
    """
    Input:  x ∈ ℝ[B, 1, num_electrodes, chunk_size]
    Return: main_vec (flattened features), temp_feat (19-channel temporal features)
    """

    def __init__(self,
                 chunk_size=1024,
                 num_electrodes=19,
                 D=2,                    # spatial channel multiplier
                 kernel_1=64,
                 kernel_2=16,
                 dropout=0.1):
        super().__init__()

        F1 = num_electrodes          # make temporal DW produce 19 channels

        # ---------- (a) Temporal depth-wise ----------
        self.temporal_dw = nn.Sequential(
            nn.Conv2d(1, F1,
                      kernel_size=(1, kernel_1),
                      padding='same',          # preserve time length
                      bias=False),
            nn.BatchNorm2d(F1, momentum=0.01, eps=1e-3),
            nn.ELU(),
        )

        # ---------- (b) Spatial depth-wise ----------
        self.spatial_dw = nn.Sequential(
            Conv2dWithConstraint(
                in_channels=F1,
                out_channels=F1 * D,
                kernel_size=(num_electrodes, 1),   # spans all 19 electrodes
                groups=F1,
                bias=False),
            nn.BatchNorm2d(F1 * D, momentum=0.01, eps=1e-3),
            nn.ELU(),
        )

        # ---------- (c) Pool only along time ----------
        self.time_pool = nn.Sequential(
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(dropout),
        )

        # Average pool across electrodes
        self.pool_elec = nn.AvgPool2d(kernel_size=(19, 1))

        # ---------- Block-2 ----------
        self.block2 = nn.Sequential(
            # depth-wise temporal conv
            nn.Conv2d(F1 * D, F1 * D,
                      kernel_size=(1, kernel_2),
                      padding='same',          # even kernel_2 also keeps width
                      groups=F1 * D,
                      bias=False),
            nn.BatchNorm2d(F1 * D, momentum=0.01, eps=1e-3),
            nn.ELU(),

            # point-wise (1x1) conv
            nn.Conv2d(F1 * D, F1 * D, kernel_size=1, bias=False),
            nn.BatchNorm2d(F1 * D, momentum=0.01, eps=1e-3),
            nn.ELU(),

            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout),
        )

        # ---------- compute flattened dimension ----------
        with torch.no_grad():
            dummy = torch.zeros(1, 1, num_electrodes, chunk_size)
            feat = self.block2(
                self.time_pool(
                    self.spatial_dw(
                        self.temporal_dw(dummy))))
            self.feature_dim = feat.numel()

    # --------------------------------------------------
    def forward(self, x):
        """
        x shape : [B, 1, 19, 1024]
        returns : main_flat  [B, feature_dim]
                  temp_feat  [B, 19, 1, 256]  ← taken from time_pool(temporal)
        """
        t_feat    = self.temporal_dw(x)            # [B, 19, 19, 1024]

        # Downsample time 1024 → 256 to form temp_feat
        temp_feat = self.time_pool(t_feat)         # [B, 19, 19, 256]
        temp_feat = self.pool_elec(temp_feat)      # [B, 19, 1, 256]

        # Spatial depthwise still uses unpooled t_feat (per EEGNet paper)
        s_out     = self.spatial_dw(t_feat)        # [B, 19*D, 1, 1024]

        # Then apply the same 1×4 pooling along time
        pooled    = self.time_pool(s_out)          # [B, 19*D, 1, 256]

        # Block-2 → flatten
        main_feat = self.block2(pooled)            # [B, 19*D, 1, 32]
        main_flat = main_feat.flatten(1)

        return main_flat, temp_feat


# ------------------ unit test ------------------
if __name__ == "__main__":
    BATCH, T, E = 8, 1024, 19
    model = Encoder(chunk_size=T, num_electrodes=E)

    x = torch.randn(BATCH, 1, E, T)
    main_vec, temp_feat = model(x)

    # backward check
    (main_vec.norm()).backward()
    print("✓ unit test passed!")
    print("  input       :", x.shape)
    print("  temp_feat   :", temp_feat.shape)
    print("  main_vec    :", main_vec.shape)
    print("  feature_dim :", model.feature_dim)