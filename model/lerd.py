import torch
import torch.nn as nn

from model.encoder import Encoder
from model.strode import STRODE
from model.graph_builder import GraphBuilder
from model.gcn import GCN
from model.spiking_prior import MultiChannelZHead, prior_loss_L2norm
from model.graph_prior import PearsonFisherAlignLoss

class LERD(nn.Module):
    """
    LERD model: Encoder → STRODE → GraphBuilder → Classification head
    """
    def __init__(
        self,
        chunk_size: int = 1000,
        num_electrodes: int = 19,
        strode_h_dim: int = 16,
        graph_node_dim: int = 64,
        encoder_dropout=0.1,
        graph_dropout: float = 0.3,
        num_classes: int = 4,
    ):
        super(LERD, self).__init__()

        # 1. Encoder: [B,1,19,chunk_size] → [B,19,1,T2], where T2 = chunk_size/(pool1*pool2)
        self.encoder = Encoder(
            chunk_size=chunk_size,
            num_electrodes=num_electrodes,
            dropout=encoder_dropout
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, num_electrodes, chunk_size)
            _, temp_feat = self.encoder(dummy)
            temporal_dim = int(temp_feat.size(-1))
        self.temporal_dim = temporal_dim

        # 2. STRODE: input_dim = T2, h_dim = strode_h_dim, t_dim = strode_t_dim
        #    STRODE expects feat_in shape [B,19,1, T2]
        self.strode = STRODE(
            input_dim=temporal_dim,
            h_dim=strode_h_dim
        )

        # 3. GraphBuilder: takes STRODE output zt [B,19,T2] as x with h_dim=T2
        self.graph_builder = GraphBuilder(init_gamma=2.0)
        gcn_out_dim = 64
        self.gcn = GCN(in_features=temporal_dim, out_features=gcn_out_dim, normalize=True)

        # 4. Classification head: global-pooling over graph embeddings → num_classes
        #    GraphBuilder produces H_g of shape [B,19,graph_node_dim]
        classifier_in_dim = self.encoder.feature_dim + num_electrodes * gcn_out_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, graph_node_dim),
            nn.ReLU(),
            nn.Dropout(graph_dropout),
            nn.Linear(graph_node_dim, num_classes)
        )

        # Spiking prior.
        self.spiking_z = MultiChannelZHead(in_dim=temporal_dim, channels=num_electrodes)

        # Graph prior.
        self.graph_prior = PearsonFisherAlignLoss()


    def forward(self, x: torch.Tensor, mode: str = 'train', labels=None):
        """
        Args:
            x: raw EEG tensor [B, 1, 19, chunk_size]
            mode: 'train' or 'eval'
        Returns:
            logits: [B, num_classes]
            total_kl: sum of STRODE KL loss + GraphBuilder KLs (scalar)
        """
        # 1. Encoder
        main_vec, temp_feat = self.encoder(x)
        # feat: [B, 19, 1, T2]

        # 2. STRODE
        zt, kl_strode, smphi_w, smphi_m, smphi_v, smphi_prime = self.strode(temp_feat, mode=mode)
        # zt: [B, 19, T2]; kl_strode: scalar

        # Spiking prior.
        smphi_prime = smphi_prime.reshape(temp_feat.shape[0], -1)
        r, z = self.spiking_z(temp_feat)
        # print(r)
        loss_spk = prior_loss_L2norm(r, smphi_prime)

        # 3. GraphBuilder
        node_feat, edge_w = self.graph_builder(zt)
        # H_g: [B, 19, graph_node_dim]; kl_g, kl_b: scalars

        # Graph prior.
        got, A_pred, s_obs = self.graph_prior(A_pred=edge_w, x_raw=x)  # x: [B,1,N,L]
        loss_got = got["loss"]  # Scalar.

        # 4. Graph Convolution
        G = self.gcn(node_feat, edge_w)
        # flatten G to [B, 19 * graph_node_dim] if needed
        G = G.view(G.size(0), -1)

        # Residual connection, main_vec and G
        H = torch.cat([main_vec, G], dim=1)    # [B, 2432]

        # 5. Classification
        logits = self.classifier(H)  # [B, num_classes]

        # Sum all KL losses if in training; otherwise zero
        if mode == 'train':
            total_kl = kl_strode
        else:
            total_kl = torch.tensor(0.0, device=x.device)

        return logits, total_kl, G, node_feat, edge_w, loss_spk, loss_got, A_pred


if __name__ == "__main__":
    # Unit test
    B = 4
    num_electrodes = 19
    chunk_size = 1000
    num_classes = 3

    model = LERD(chunk_size=chunk_size, num_electrodes=19,
                     strode_h_dim=16, graph_node_dim=1024,
                     graph_dropout=0.1, num_classes=3)#.cuda()

    x = torch.randn(B, 1, num_electrodes, chunk_size)#.cuda()
    logits, total_kl, G, _, _, loss_spk, loss_got, _ = model(x, mode='train')

    print("Logits shape:", logits.shape)     # [B, num_classes]
    print("Total KL loss:", total_kl.item())
    print("spk loss:", loss_spk.item())
    print("loss got:", loss_got.item())
    # For eval mode
    logits_eval, kl_eval, G, _, _, loss_spk, loss_got, _ = model(x, mode='eval')
    print("Eval logits shape:", logits_eval.shape)
    print("Eval KL loss:", kl_eval.item())
    print("Eval spk loss:", loss_spk.item())
    print("Eval loss got:", loss_got.item())
