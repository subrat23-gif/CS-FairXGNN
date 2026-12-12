"""cs_fairxgnn.py: Plug-and-Play Dual-Mask Fair Information Bottleneck GNN (CS-FairXGNN v5.2).

Supports multiple GNN backbones (`--backbone gcn | sage | gin`) via unified FairDisentangledConv:
  - gcn  : Symmetric D^{-1/2} A(M) D^{-1/2} propagation + decoupled ego residual + bias neutralization
  - sage : Weighted mean-pooling GraphSAGE concatenation [x_i || agg_c(i)] + bias neutralization
  - gin  : Weighted sum aggregation (1 + eps) x_i + sum_j m_c x_j - alpha sum_j m_s x_j + 2-layer MLP

Core components:
1. DualEdgeMaskGenerator: Full-rank Concrete/Gumbel-Sigmoid stochastic masks M_causal & M_bias.
2. Neighbor-only bias encoder (no ego shortcut, no self-loops) forcing M_bias to isolate structural bias.
3. RFFHSIC: Linear-time O(N * D^2) multi-bandwidth Random Fourier Feature HSIC.
4. compute_fair_xgnn_loss: Stratum-balanced CE, nonlinear RFF-HSIC, neighbor-only bias supervision
   with non-saturating ranking margin, counterfactual inter-group mixup, threshold-robust DP/EO
   with 1D Wasserstein-2 margin alignment, sparse bimodal IB (prior_s=0.25), and procedural fairness.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


def symmetric_norm_propagate(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    weights: torch.Tensor,
    add_self_loops: bool = True,
) -> torch.Tensor:
    """Differentiable D^{-1/2} A(w) D^{-1/2} X message passing for undirected edge_index (2, E)."""
    n = x.size(0)
    u, v = edge_index
    if add_self_loops:
        self_idx = torch.arange(n, device=x.device)
        u2 = torch.cat([u, v, self_idx])
        v2 = torch.cat([v, u, self_idx])
        w2 = torch.cat([weights, weights, torch.ones(n, device=x.device, dtype=weights.dtype)])
    else:
        u2 = torch.cat([u, v])
        v2 = torch.cat([v, u])
        w2 = torch.cat([weights, weights])

    deg = torch.zeros(n, device=x.device, dtype=weights.dtype).index_add(0, v2, w2).clamp_min(1e-8)
    norm = w2 * (deg[u2] * deg[v2]).rsqrt()
    out = torch.zeros_like(x).index_add(0, v2, x[u2] * norm.unsqueeze(-1))
    return out


def mean_pool_propagate(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Differentiable weighted row-mean aggregation sum_j w_ij x_j / max(sum_j w_ij, eps) (GraphSAGE)."""
    n = x.size(0)
    u, v = edge_index
    u2 = torch.cat([u, v])
    v2 = torch.cat([v, u])
    w2 = torch.cat([weights, weights])
    deg = torch.zeros(n, device=x.device, dtype=weights.dtype).index_add(0, v2, w2).clamp_min(1e-8)
    out = torch.zeros_like(x).index_add(0, v2, x[u2] * w2.unsqueeze(-1))
    return out / deg.unsqueeze(-1)


def sum_propagate(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Differentiable weighted sum aggregation sum_j w_ij x_j (GIN)."""
    n = x.size(0)
    u, v = edge_index
    u2 = torch.cat([u, v])
    v2 = torch.cat([v, u])
    w2 = torch.cat([weights, weights])
    return torch.zeros_like(x).index_add(0, v2, x[u2] * w2.unsqueeze(-1))


class FairDisentangledConv(nn.Module):
    """Backbone-agnostic fair & bias-neutralizing message passing layer (gcn | sage | gin)."""

    def __init__(self, in_dim: int, out_dim: int, neutralize: bool = True, backbone: str = "gcn"):
        super().__init__()
        if backbone not in ("gcn", "sage", "gin"):
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.backbone = backbone
        self.register_buffer("use_neutralize", torch.tensor(1.0 if neutralize else 0.0))
        self.neut_gate = nn.Parameter(torch.tensor(-1.5))

        if backbone == "gcn":
            self.lin_ego = nn.Linear(in_dim, out_dim)
            self.lin_nbr = nn.Linear(in_dim, out_dim)
            self.lin_neut = nn.Linear(in_dim, out_dim, bias=False)
            self.nbr_gate = nn.Parameter(torch.tensor(0.0))
            self.norm = nn.LayerNorm(out_dim)
        elif backbone == "sage":
            self.lin_sage = nn.Linear(in_dim * 2, out_dim)
            self.lin_neut = nn.Linear(in_dim, out_dim, bias=False)
            self.nbr_gate = nn.Parameter(torch.tensor(0.0))
            self.norm = nn.LayerNorm(out_dim)
        else:  # gin
            self.eps = nn.Parameter(torch.tensor(0.0))
            self.pre_norm = nn.LayerNorm(in_dim)
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )
            self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        m_causal: torch.Tensor,
        m_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        neut_active = float(self.use_neutralize.item()) > 0.5 and m_bias is not None
        alpha = 0.5 * torch.sigmoid(self.neut_gate)

        if self.backbone == "gcn":
            h_ego = self.lin_ego(x)
            h_nbr = symmetric_norm_propagate(self.lin_nbr(x), edge_index, m_causal, add_self_loops=False)
            out = h_ego + torch.sigmoid(self.nbr_gate) * h_nbr
            if neut_active:
                h_bias = symmetric_norm_propagate(self.lin_neut(x), edge_index, m_bias, add_self_loops=False)
                out = out - alpha * h_bias
            return self.norm(out)

        if self.backbone == "sage":
            agg_c = mean_pool_propagate(x, edge_index, m_causal)
            out = self.lin_sage(torch.cat([x, torch.sigmoid(self.nbr_gate) * agg_c], dim=-1))
            if neut_active:
                agg_s = mean_pool_propagate(x, edge_index, m_bias)
                out = out - alpha * self.lin_neut(agg_s)
            return self.norm(out)

        # gin: (1 + eps) x_i + sum_j m_c x_j - alpha * sum_j m_s x_j -> 2-layer MLP
        agg_c = sum_propagate(x, edge_index, m_causal)
        combined = (1.0 + self.eps) * x + agg_c
        if neut_active:
            agg_s = sum_propagate(x, edge_index, m_bias)
            combined = combined - alpha * agg_s
        return self.norm(self.mlp(self.pre_norm(combined)))


class DualEdgeMaskGenerator(nn.Module):
    """Learns complementary stochastic masks: M_causal (task-sufficient) & M_bias (bias-exposing)."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),  # [logit_causal, logit_bias]
        )
        nn.init.zeros_(self.edge_mlp[-1].weight)
        self.edge_mlp[-1].bias.data = torch.tensor([0.5, -0.5])

    @staticmethod
    def _sample_concrete(logits: torch.Tensor, tau: float, training: bool) -> torch.Tensor:
        if training:
            u = torch.empty_like(logits).uniform_(1e-5, 1.0 - 1e-5)
            g = torch.log(u) - torch.log(1.0 - u)
            return torch.sigmoid((logits + g) / tau)
        return torch.sigmoid(logits / tau)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        tau: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u, v = edge_index
        h0 = self.node_enc(x)
        ones = torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype)
        h_nbr = symmetric_norm_propagate(h0, edge_index, ones, add_self_loops=True)
        h = 0.5 * (h0 + h_nbr)
        # Permutation-invariant undirected edge features: (E, 3 * hidden)
        z_e = torch.cat([h[u] + h[v], (h[u] - h[v]).abs(), h[u] * h[v]], dim=-1)
        logits = self.edge_mlp(z_e)
        logit_c, logit_s = logits[:, 0], logits[:, 1]

        p_c = torch.sigmoid(logit_c / tau)
        p_s = torch.sigmoid(logit_s / tau)
        m_c = self._sample_concrete(logit_c, tau=tau, training=self.training)
        m_s = self._sample_concrete(logit_s, tau=tau, training=self.training)
        return m_c, m_s, p_c, p_s


class RFFHSIC(nn.Module):
    """Linear-time O(N * D^2) multi-bandwidth Random Fourier Feature HSIC independence criterion."""

    def __init__(self, dim_x: int, dim_y: int, num_rff: int = 48, sigmas: tuple[float, ...] = (0.5, 1.0, 2.0)):
        super().__init__()
        self.sigmas = sigmas
        self.num_rff = num_rff
        self.register_buffer("omega_x", torch.randn(dim_x, num_rff))
        self.register_buffer("bias_x", torch.rand(num_rff) * 2.0 * math.pi)
        self.register_buffer("omega_y", torch.randn(dim_y, num_rff))
        self.register_buffer("bias_y", torch.rand(num_rff) * 2.0 * math.pi)

    def _rff(self, z: torch.Tensor, omega: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        z_norm = (z - z.mean(0, keepdim=True)) / z.std(0, keepdim=True, unbiased=False).clamp_min(1e-5)
        scale = math.sqrt(2.0 / self.num_rff)
        feats = [scale * torch.cos(z_norm @ (omega / s) + bias) for s in self.sigmas]
        return torch.cat(feats, dim=-1) / math.sqrt(len(self.sigmas))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.size(0) < 4:
            return x.new_tensor(0.0)
        if y.ndim == 1:
            y = y.unsqueeze(-1).float()
        phi_x = self._rff(x, self.omega_x, self.bias_x)
        phi_y = self._rff(y, self.omega_y, self.bias_y)
        phi_x = phi_x - phi_x.mean(0, keepdim=True)
        phi_y = phi_y - phi_y.mean(0, keepdim=True)
        n = x.size(0)
        cov = (phi_x.T @ phi_y) / max(n - 1, 1)
        return (cov * cov).sum()


class CS_FairXGNNv5(nn.Module):
    """Inductive Dual-Mask Fair-IB GNN with plug-and-play backbone (gcn | sage | gin)."""

    def __init__(
        self,
        nfeatures: int,
        hidden: int = 64,
        dropout: float = 0.3,
        masked: bool = True,
        n_nodes: int | None = None,
        backbone: str = "gcn",
    ):
        super().__init__()
        self.masked = masked
        self.dropout = dropout
        self.backbone = backbone
        self.d_c = hidden // 2
        self.d_s = hidden - self.d_c

        if masked:
            self.mask_gen = DualEdgeMaskGenerator(nfeatures, hidden)

        self.conv1 = FairDisentangledConv(nfeatures, hidden, neutralize=masked, backbone=backbone)
        self.conv2 = FairDisentangledConv(hidden, hidden, neutralize=masked, backbone=backbone)

        # Separate linear heads on disentangled subspaces
        self.clf_task = nn.Linear(self.d_c, 2)
        self.clf_sens_from_zs = nn.Linear(self.d_s, 2)

        # Neighbor-only bias-exposure encoder (NO ego shortcut, NO self-loops -> forces M_bias to expose edges)
        self.bias_lin = nn.Linear(nfeatures, hidden // 2)
        self.bias_norm = nn.LayerNorm(hidden // 2)
        self.bias_head = nn.Linear(hidden // 2, 2)

        # Nonlinear independence modules
        self.hsic_zs = RFFHSIC(self.d_c, self.d_s, num_rff=48)
        self.hsic_s = RFFHSIC(self.d_c, 1, num_rff=48)

    def get_mask(self, x: torch.Tensor, edge_index: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
        if not self.masked:
            return torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype)
        m_c, _, _, _ = self.mask_gen(x, edge_index, tau=tau)
        return m_c

    def get_dual_masks(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        tau: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.masked:
            ones = torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype)
            zeros = torch.zeros_like(ones)
            return ones, zeros, ones, zeros
        return self.mask_gen(x, edge_index, tau=tau)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        force_full: bool = False,
        mask_override: torch.Tensor | None = None,
        tau: float = 0.5,
        return_aux: bool = False,
    ):
        if self.masked:
            m_c, m_s, p_c, p_s = self.mask_gen(x, edge_index, tau=tau)
        else:
            ones = torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype)
            zeros = torch.zeros_like(ones)
            m_c, m_s, p_c, p_s = ones, zeros, ones, zeros

        if force_full:
            w_c = torch.ones_like(m_c)
            w_s = torch.zeros_like(m_s)
        elif mask_override is not None:
            w_c = mask_override
            w_s = torch.zeros_like(m_s)
        else:
            w_c = m_c
            w_s = m_s

        h = F.relu(self.conv1(x, edge_index, w_c, w_s))
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = F.relu(self.conv2(h, edge_index, w_c, w_s))

        z_c = z[:, :self.d_c]
        z_s = z[:, self.d_c:]
        logits = self.clf_task(z_c)

        if not return_aux:
            return logits, m_c

        sens_logits_zs = self.clf_sens_from_zs(z_s)
        h_bias_nbr = symmetric_norm_propagate(self.bias_lin(x), edge_index, m_s, add_self_loops=False)
        h_bias = F.relu(self.bias_norm(h_bias_nbr))
        bias_sens_logits = self.bias_head(h_bias)
        return {
            "logits": logits,
            "m_c": m_c,
            "m_s": m_s,
            "p_c": p_c,
            "p_s": p_s,
            "z_c": z_c,
            "z_s": z_s,
            "sens_logits_zs": sens_logits_zs,
            "bias_sens_logits": bias_sens_logits,
        }


def wasserstein1d_loss(a: torch.Tensor, b: torch.Tensor, n_quantiles: int = 64) -> torch.Tensor:
    """Differentiable 1D Wasserstein-2 alignment across all decision thresholds."""
    if a.numel() < 2 or b.numel() < 2:
        return a.new_tensor(0.0)
    q = torch.linspace(0.02, 0.98, n_quantiles, device=a.device, dtype=a.dtype)
    return (torch.quantile(a, q) - torch.quantile(b, q)).pow(2).mean()


def compute_fair_xgnn_loss(
    model: CS_FairXGNNv5,
    aux: dict,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    train_idx: torch.Tensor,
    prior_r: float = 0.5,
    lambdas: dict | None = None,
) -> tuple[torch.Tensor, dict]:
    """Joint Fair + Explainable + Bias-Exposing training objective (strictly train_idx only)."""
    cfg = {
        "hsic": 1.5,
        "dp": 1.5,
        "eo": 1.5,
        "cf_mixup": 0.5,
        "ib": 0.15,
        "disj": 0.25,
        "bias_exp": 0.5,
        "exp_fair": 0.3,
        "reweight_gamma": 0.75,
        "w2_weight": 0.15,
    }
    if lambdas:
        cfg.update(lambdas)

    logits_tr = aux["logits"][train_idx]
    y_tr = y[train_idx]
    s_tr = s[train_idx]
    z_c_tr = aux["z_c"][train_idx]
    z_s_tr = aux["z_s"][train_idx]

    # 1. Group-balanced task cross-entropy (FairGB-style stratum balancing)
    if cfg["reweight_gamma"] > 0.0:
        strata = 2 * y_tr + s_tr
        counts = torch.bincount(strata, minlength=4).float().clamp_min(1.0)
        weights_strata = (len(train_idx) / (4.0 * counts)).pow(cfg["reweight_gamma"])
        sample_w = weights_strata[strata]
        sample_w = sample_w / sample_w.mean()
        loss_task = (F.cross_entropy(logits_tr, y_tr, reduction="none") * sample_w).mean()
    else:
        loss_task = F.cross_entropy(logits_tr, y_tr)

    # 2. Disentanglement: Z_s predicts S; Z_c is nonlinearly independent of (Z_s, S)
    loss_zs_s = F.cross_entropy(aux["sens_logits_zs"][train_idx], s_tr)
    loss_hsic = (
        model.hsic_zs(z_c_tr, z_s_tr.detach()) + model.hsic_s(z_c_tr, s_tr)
        if cfg["hsic"] > 0.0
        else logits_tr.new_tensor(0.0)
    )

    # 3. Bias-Exposing Mask Supervision: neighbor-only S prediction + non-saturating ranking margin
    if cfg["bias_exp"] > 0.0:
        loss_bias_ce = F.cross_entropy(aux["bias_sens_logits"][train_idx], s_tr)
        tr_mask = torch.zeros(aux["logits"].size(0), dtype=torch.bool, device=y.device)
        tr_mask[train_idx] = True
        u_e, v_e = edge_index
        tt_mask = tr_mask[u_e] & tr_mask[v_e]
        if tt_mask.any():
            same_s_tt = (s[u_e[tt_mask]] == s[v_e[tt_mask]]).float()
            p_same = aux["p_s"][tt_mask][same_s_tt > 0.5]
            p_diff = aux["p_s"][tt_mask][same_s_tt < 0.5]
            if p_same.numel() > 0 and p_diff.numel() > 0:
                loss_edge_hom = F.relu(0.25 - (p_same.mean() - p_diff.mean()))
            else:
                loss_edge_hom = logits_tr.new_tensor(0.0)
        else:
            loss_edge_hom = logits_tr.new_tensor(0.0)
        loss_bias_exp = loss_bias_ce + 0.25 * loss_edge_hom
    else:
        loss_bias_exp = logits_tr.new_tensor(0.0)

    # 4. Counterfactual Inter-Group Mixup in Z_c (same Y, opposite S)
    loss_cf = logits_tr.new_tensor(0.0)
    if cfg["cf_mixup"] > 0.0:
        cf_terms = 0
        for cls in (0, 1):
            idx0 = torch.where((y_tr == cls) & (s_tr == 0))[0]
            idx1 = torch.where((y_tr == cls) & (s_tr == 1))[0]
            if len(idx0) > 0 and len(idx1) > 0:
                k = min(len(idx0), len(idx1), 256)
                p0 = idx0[torch.randint(len(idx0), (k,), device=y.device)]
                p1 = idx1[torch.randint(len(idx1), (k,), device=y.device)]
                lam = torch.distributions.Beta(2.0, 2.0).sample((k, 1)).to(y.device)
                z_mix = lam * z_c_tr[p0] + (1.0 - lam) * z_c_tr[p1]
                mix_logits = model.clf_task(z_mix)
                target_cls = torch.full((k,), cls, dtype=torch.long, device=y.device)
                p_mix = F.log_softmax(mix_logits, dim=-1)
                p_orig = F.softmax(0.5 * (logits_tr[p0] + logits_tr[p1]).detach(), dim=-1)
                loss_cf = loss_cf + F.cross_entropy(mix_logits, target_cls) + F.kl_div(
                    p_mix, p_orig, reduction="batchmean"
                )
                cf_terms += 1
        if cf_terms > 0:
            loss_cf = loss_cf / cf_terms

    # 5. Threshold-Robust DP & EO: sharpened sigmoid rate gap + 1D Wasserstein-2 margin alignment
    margin_tr = logits_tr[:, 1] - logits_tr[:, 0]
    sharp_p = torch.sigmoid(margin_tr / 0.25)
    m_s0 = s_tr == 0
    m_s1 = s_tr == 1
    w2_w = cfg["w2_weight"]
    if m_s0.any() and m_s1.any():
        dp_diff = sharp_p[m_s1].mean() - sharp_p[m_s0].mean()
        loss_dp = (
            dp_diff.pow(2)
            + 0.35 * (dp_diff.pow(2) + 1e-4).sqrt()
            + w2_w * wasserstein1d_loss(margin_tr[m_s0], margin_tr[m_s1])
        )
    else:
        loss_dp = logits_tr.new_tensor(0.0)

    m_y1s0 = (y_tr == 1) & m_s0
    m_y1s1 = (y_tr == 1) & m_s1
    if m_y1s0.any() and m_y1s1.any():
        eo_diff = sharp_p[m_y1s1].mean() - sharp_p[m_y1s0].mean()
        loss_eo = (
            eo_diff.pow(2)
            + 0.35 * (eo_diff.pow(2) + 1e-4).sqrt()
            + w2_w * wasserstein1d_loss(margin_tr[m_y1s0], margin_tr[m_y1s1])
        )
    else:
        loss_eo = logits_tr.new_tensor(0.0)

    # 6. Budget-Constrained Bimodal Information Bottleneck + Causal/Bias Disjointness
    eps = 1e-6
    p_c = aux["p_c"].clamp(eps, 1.0 - eps)
    p_s = aux["p_s"].clamp(eps, 1.0 - eps)
    mean_pc = p_c.mean().clamp(eps, 1.0 - eps)
    mean_ps = p_s.mean().clamp(eps, 1.0 - eps)
    kl_budget_c = mean_pc * torch.log(mean_pc / prior_r) + (1.0 - mean_pc) * torch.log(
        (1.0 - mean_pc) / (1.0 - prior_r)
    )
    prior_s = 0.25
    kl_budget_s = mean_ps * torch.log(mean_ps / prior_s) + (1.0 - mean_ps) * torch.log(
        (1.0 - mean_ps) / (1.0 - prior_s)
    )
    ent_c = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c)).mean()
    ent_s = -(p_s * torch.log(p_s) + (1.0 - p_s) * torch.log(1.0 - p_s)).mean()
    loss_ib = kl_budget_c + 0.25 * ent_c
    if cfg["bias_exp"] > 0.0 or cfg["disj"] > 0.0:
        loss_ib = loss_ib + 0.5 * (kl_budget_s + 0.25 * ent_s)
    loss_disj = (p_c * p_s).mean()

    # 7. Procedural / Explanation Fairness (Group-Invariant Node-Level Explanation Density & Entropy)
    loss_exp_fair = logits_tr.new_tensor(0.0)
    if cfg["exp_fair"] > 0.0 and m_s0.any() and m_s1.any():
        n = aux["logits"].size(0)
        u, v = edge_index
        deg = (
            torch.zeros(n, device=y.device)
            .index_add(0, u, torch.ones_like(p_c))
            .index_add(0, v, torch.ones_like(p_c))
            .clamp_min(1.0)
        )
        node_m_mean = (torch.zeros(n, device=y.device).index_add(0, u, p_c).index_add(0, v, p_c)) / deg
        edge_ent = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
        node_m_ent = (torch.zeros(n, device=y.device).index_add(0, u, edge_ent).index_add(0, v, edge_ent)) / deg
        nm_tr, ne_tr = node_m_mean[train_idx], node_m_ent[train_idx]
        loss_exp_fair = (
            (nm_tr[m_s1].mean() - nm_tr[m_s0].mean()).pow(2)
            + (nm_tr[m_s1].std(unbiased=False) - nm_tr[m_s0].std(unbiased=False)).pow(2)
            + (ne_tr[m_s1].mean() - ne_tr[m_s0].mean()).pow(2)
        )

    total = (
        loss_task
        + (0.5 * loss_zs_s if cfg["hsic"] > 0.0 else 0.0)
        + cfg["hsic"] * loss_hsic
        + cfg["bias_exp"] * loss_bias_exp
        + cfg["cf_mixup"] * loss_cf
        + cfg["dp"] * loss_dp
        + cfg["eo"] * loss_eo
        + cfg["ib"] * loss_ib
        + cfg["disj"] * loss_disj
        + cfg["exp_fair"] * loss_exp_fair
    )
    stats = {
        "task": float(loss_task.item()),
        "hsic": float(loss_hsic.item()),
        "cf": float(loss_cf.item()),
        "dp": float(loss_dp.item()),
        "eo": float(loss_eo.item()),
        "ib": float(loss_ib.item()),
        "disj": float(loss_disj.item()),
        "exp_fair": float(loss_exp_fair.item()),
    }
    return total, stats


# Backward-compatible aliases
CS_FairXGNN = CS_FairXGNNv5
FairCD_GNN = CS_FairXGNNv5
MaskGCN = CS_FairXGNNv5
