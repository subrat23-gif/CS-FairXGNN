"""run_baselines.py: Apples-to-apples SOTA Fairness & Explainability Baselines on Exact NPZ Splits.

Implements 8 standardized baselines sharing the EXACT same data loader, undirected edge handling,
5-seed splits, fixed t=0.5 evaluation protocol, and zero test-label leakage guarantee as train.py:
  1. vanilla    : Standard 2-layer GNN (GCN / GraphSAGE / GIN)
  2. fairgnn    : FairGNN (Dai & Wang, WSDM 2021) - Adversarial debiasing + covariance constraint
  3. nifty      : NIFTY (Agarwal et al., UAI 2021) - Counterfactual Siamese invariance + spectral norm
  4. edits      : EDITS (Dong et al., WWW 2022) - Wasserstein attribute & structure debiasing preprocessor
  5. fairvgnn   : FairVGNN (Wang et al., ICML 2022) - Learnable feature masking + adversarial + weight clamping
  6. fairsad    : FairSAD (Zhu et al., WWW 2024) - Multi-channel sensitive disentanglement & channel masking
  7. fairgb     : FairGB (Li et al., WWW 2024) - Counterfactual node mixup + group contribution alignment
  8. fairsad_pg : FairSAD + Post-hoc PGExplainer (Luo et al., NeurIPS 2020) - evaluates fidelity & procedural
                  explanation fairness (mask_exposure_gap) of post-hoc explanations on a fair GNN.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from sklearn.linear_model import LogisticRegression

from cs_fairxgnn import symmetric_norm_propagate, mean_pool_propagate, sum_propagate
from train import (
    set_seed,
    load_npz,
    undirected_edges,
    filter_induced_edges,
    compute_metrics,
    _exact_topk_mask,
)


class StandardGNNConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, backbone: str = "gcn", use_sn: bool = False):
        super().__init__()
        self.backbone = backbone

        def _lin(d_in, d_out, bias=True):
            layer = nn.Linear(d_in, d_out, bias=bias)
            return spectral_norm(layer) if use_sn else layer

        if backbone == "gcn":
            self.lin = _lin(in_dim, out_dim)
        elif backbone == "sage":
            self.lin = _lin(in_dim * 2, out_dim)
        elif backbone == "gin":
            self.eps = nn.Parameter(torch.tensor(0.0))
            self.mlp = nn.Sequential(
                _lin(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
                _lin(out_dim, out_dim),
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        w = torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype) if edge_weight is None else edge_weight
        if self.backbone == "gcn":
            return symmetric_norm_propagate(self.lin(x), edge_index, w, add_self_loops=True)
        if self.backbone == "sage":
            agg = mean_pool_propagate(x, edge_index, w)
            return self.lin(torch.cat([x, agg], dim=-1))
        agg = sum_propagate(x, edge_index, w)
        return self.mlp((1.0 + self.eps) * x + agg)


class StandardGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.3,
                 backbone: str = "gcn", use_sn: bool = False):
        super().__init__()
        self.dropout = dropout
        self.conv1 = StandardGNNConv(in_dim, hidden, backbone=backbone, use_sn=use_sn)
        self.conv2 = StandardGNNConv(hidden, hidden, backbone=backbone, use_sn=use_sn)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        clf = nn.Linear(hidden, 2)
        self.clf = spectral_norm(clf) if use_sn else clf

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor,
               edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x, edge_index, edge_weight)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = F.relu(self.norm2(self.conv2(h, edge_index, edge_weight)))
        return z

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, edge_index, edge_weight)
        return self.clf(z), z


class FairSADModel(nn.Module):
    """K-channel disentangled GNN: K-1 task channels + 1 sensitive channel with channel masking."""
    def __init__(self, in_dim: int, hidden: int = 64, num_channels: int = 4,
                 dropout: float = 0.3, backbone: str = "gcn"):
        super().__init__()
        assert hidden % num_channels == 0, "hidden must be divisible by num_channels"
        self.num_channels = num_channels
        self.ch_dim = hidden // num_channels
        self.dropout = dropout
        self.enc1 = nn.ModuleList([
            StandardGNNConv(in_dim, self.ch_dim, backbone=backbone) for _ in range(num_channels)
        ])
        self.enc2 = nn.ModuleList([
            StandardGNNConv(self.ch_dim, self.ch_dim, backbone=backbone) for _ in range(num_channels)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(self.ch_dim) for _ in range(num_channels)])
        self.chan_gate = nn.Parameter(torch.ones(num_channels - 1))
        self.clf_task = nn.Linear(self.ch_dim * (num_channels - 1), 2)
        self.clf_sens = nn.Linear(self.ch_dim, 2)

    def encode_channels(self, x: torch.Tensor, edge_index: torch.Tensor,
                        edge_weight: torch.Tensor | None = None) -> list[torch.Tensor]:
        chans = []
        for k in range(self.num_channels):
            h = F.relu(self.enc1[k](x, edge_index, edge_weight))
            h = F.dropout(h, p=self.dropout, training=self.training)
            z = F.relu(self.norms[k](self.enc2[k](h, edge_index, edge_weight)))
            chans.append(z)
        return chans

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None):
        chans = self.encode_channels(x, edge_index, edge_weight)
        z_sens = chans[-1]
        gates = torch.sigmoid(self.chan_gate)
        z_task = torch.cat([gates[k] * chans[k] for k in range(self.num_channels - 1)], dim=-1)
        return self.clf_task(z_task), self.clf_sens(z_sens), chans


class PGExplainerHead(nn.Module):
    def __init__(self, emb_dim: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor, tau: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        u, v = edge_index
        pair_uv = self.mlp(torch.cat([z[u], z[v]], dim=-1)).squeeze(-1)
        pair_vu = self.mlp(torch.cat([z[v], z[u]], dim=-1)).squeeze(-1)
        logits = 0.5 * (pair_uv + pair_vu)
        p = torch.sigmoid(logits / tau)
        if self.training:
            eps = torch.empty_like(logits).uniform_(1e-5, 1.0 - 1e-5)
            g = torch.log(eps) - torch.log(1.0 - eps)
            m = torch.sigmoid((logits + g) / tau)
        else:
            m = p
        return m, p


def _fit_train_sens_direction(x: torch.Tensor, s: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x[train_idx].detach().cpu().numpy(), s[train_idx].detach().cpu().numpy())
    d = torch.tensor(clf.coef_.reshape(-1), dtype=x.dtype, device=x.device)
    return d / d.norm().clamp_min(1e-8)


def _wasserstein1_per_feature(p0: torch.Tensor, p1: torch.Tensor, n_q: int = 64) -> torch.Tensor:
    if p0.size(0) < 2 or p1.size(0) < 2:
        return p0.new_tensor(0.0)
    q = torch.linspace(0.02, 0.98, n_q, device=p0.device, dtype=p0.dtype)
    q0 = torch.quantile(p0, q, dim=0)
    q1 = torch.quantile(p1, q, dim=0)
    return (q0 - q1).abs().mean()


def _val_selection_score(vmet: dict, fair_weight: float = 0.75) -> float:
    base = 0.5 * (vmet["auc"] + vmet["macro_f1"]) if np.isfinite(vmet["auc"]) else vmet["macro_f1"]
    return float(base - fair_weight * (vmet["parity"] + vmet["equality"]))


def _evaluate_posthoc_explainer(
    model_fn, p_mask: torch.Tensor, x: torch.Tensor, ei: torch.Tensor,
    y: torch.Tensor, s: torch.Tensor, val_idx: torch.Tensor, test_idx: torch.Tensor,
    retention: float = 0.5, seed: int = 0,
) -> dict:
    e = p_mask.numel()
    k_keep = max(1, int(retention * e))
    hard_c = _exact_topk_mask(p_mask, k_keep)
    hard_comp = 1.0 - hard_c

    gen = torch.Generator(device=x.device).manual_seed(seed + 777)
    rand_scores = torch.rand(e, generator=gen, device=x.device)
    hard_rand = _exact_topk_mask(rand_scores, k_keep)

    with torch.no_grad():
        lg_full = model_fn(x, ei, None)
        lg_keep = model_fn(x, ei, hard_c)
        lg_comp = model_fn(x, ei, hard_comp)
        lg_rand = model_fn(x, ei, hard_rand)

    p_full = lg_full.softmax(-1)[test_idx, 1]
    p_keep = lg_keep.softmax(-1)[test_idx, 1]
    p_comp = lg_comp.softmax(-1)[test_idx, 1]
    y_hat = (p_full >= 0.5).float()
    fid_plus = float(((p_full - p_comp) * (2.0 * y_hat - 1.0)).mean().item())
    fid_minus = float(((p_full - p_keep) * (2.0 * y_hat - 1.0)).abs().mean().item())

    val_keep = compute_metrics(lg_keep, y, s, val_idx, 0.5)
    val_rand = compute_metrics(lg_rand, y, s, val_idx, 0.5)
    test_keep = compute_metrics(lg_keep, y, s, test_idx, 0.5)
    test_rand = compute_metrics(lg_rand, y, s, test_idx, 0.5)

    n = x.size(0)
    u, v = ei
    deg = (
        torch.zeros(n, device=x.device)
        .index_add(0, u, torch.ones_like(p_mask))
        .index_add(0, v, torch.ones_like(p_mask))
        .clamp_min(1.0)
    )
    node_exp = (torch.zeros(n, device=x.device).index_add(0, u, p_mask).index_add(0, v, p_mask)) / deg
    s_te = s[test_idx]
    ne_te = node_exp[test_idx]
    exp_gap = (
        float((ne_te[s_te == 0].mean() - ne_te[s_te == 1].mean()).abs().item())
        if ((s_te == 0).any() and (s_te == 1).any())
        else float("nan")
    )
    p_cl = p_mask.clamp(1e-6, 1.0 - 1e-6)
    ent = float((-(p_cl * p_cl.log() + (1.0 - p_cl) * (1.0 - p_cl).log())).mean().item())
    return {
        "fid_plus": fid_plus,
        "fid_minus": fid_minus,
        "val_fidelity_gain": float(val_keep["auc"] - val_rand["auc"]),
        "test_auc_fid_gain": float(test_keep["auc"] - test_rand["auc"]),
        "test_macro_f1_fid_gain": float(test_keep["macro_f1"] - test_rand["macro_f1"]),
        "mask_exposure_gap": exp_gap,
        "mask_mean": float(p_mask.mean().item()),
        "mask_score_std": float(p_mask.std(unbiased=False).item()),
        "mask_entropy": ent,
    }


def run_vanilla(x, ei_tr, ei_va, ei_te, y, s, idx, args, device):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    model = StandardGNN(x.size(1), args.hidden, args.dropout, backbone=args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, bad = -1e9, None, 0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        logits, _ = model(x, ei_tr)
        loss = F.cross_entropy(logits[tr], y[tr])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl, _ = model(x, ei_va)
            vmet = compute_metrics(vl, y, s, va, 0.5)
        sc = 0.5 * (vmet["auc"] + vmet["macro_f1"])
        if sc > best + 1e-6:
            best, bad, best_state = sc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return compute_metrics(model(x, ei_te)[0], y, s, te, 0.5), compute_metrics(model(x, ei_va)[0], y, s, va, 0.5), {}


def run_fairgnn(x, ei_tr, ei_va, ei_te, y, s, idx, args, device):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    model = StandardGNN(x.size(1), args.hidden, args.dropout, backbone=args.backbone).to(device)
    adv = nn.Sequential(nn.Linear(args.hidden, args.hidden // 2), nn.ReLU(), nn.Linear(args.hidden // 2, 1)).to(device)
    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_a = torch.optim.AdamW(adv.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best, best_state, bad = -1e9, None, 0
    s_tr_f = s[tr].float()
    s_tr_c = s_tr_f - s_tr_f.mean()

    for ep in range(args.epochs):
        model.train(); adv.train()
        with torch.no_grad():
            _, z_det = model(x, ei_tr)
        for _ in range(2):
            opt_a.zero_grad()
            loss_a = F.binary_cross_entropy_with_logits(adv(z_det[tr]).squeeze(-1), s_tr_f)
            loss_a.backward(); opt_a.step()

        opt_g.zero_grad()
        logits, z = model(x, ei_tr)
        loss_cls = F.cross_entropy(logits[tr], y[tr])
        adv_logits = adv(z[tr]).squeeze(-1)
        loss_adv = F.binary_cross_entropy_with_logits(adv_logits, s_tr_f)
        probs = logits[tr].softmax(-1)[:, 1]
        cov_loss = ((probs - probs.mean()) * s_tr_c).mean().abs()
        ramp = min(1.0, ep / 30.0)
        loss_g = loss_cls + ramp * (-0.5 * loss_adv + 4.0 * cov_loss)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_g.step()

        if ep < 30:
            continue
        model.eval()
        with torch.no_grad():
            vl, _ = model(x, ei_va)
            vmet = compute_metrics(vl, y, s, va, 0.5)
        sc = _val_selection_score(vmet, args.val_fair_weight)
        if sc > best + 1e-6:
            best, bad, best_state = sc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return compute_metrics(model(x, ei_te)[0], y, s, te, 0.5), compute_metrics(model(x, ei_va)[0], y, s, va, 0.5), {}


def run_nifty(x, ei_tr, ei_va, ei_te, y, s, idx, args, device):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    model = StandardGNN(x.size(1), args.hidden, args.dropout, backbone=args.backbone, use_sn=True).to(device)
    proj = nn.Sequential(nn.Linear(args.hidden, args.hidden), nn.ReLU(), nn.Linear(args.hidden, args.hidden)).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=args.lr, weight_decay=args.weight_decay)

    d_s = _fit_train_sens_direction(x, s, tr)
    best, best_state, bad = -1e9, None, 0

    for ep in range(args.epochs):
        model.train(); proj.train(); opt.zero_grad()
        e_keep = torch.rand(ei_tr.size(1), device=device) > 0.10
        ei_cf = ei_tr[:, e_keep] if e_keep.any() else ei_tr
        f_keep = (torch.rand(x.size(1), device=device) > 0.10).float()
        x_cf = x * f_keep.unsqueeze(0)
        proj_s = (x @ d_s).unsqueeze(-1)
        x_cf = x_cf - 2.0 * proj_s * d_s.unsqueeze(0)

        lg1, z1 = model(x, ei_tr)
        lg2, z2 = model(x_cf, ei_cf)
        p1, p2 = proj(z1[tr]), proj(z2[tr])
        sim_loss = 0.5 * (
            (1.0 - F.cosine_similarity(p1, z2[tr].detach(), dim=-1)).mean()
            + (1.0 - F.cosine_similarity(p2, z1[tr].detach(), dim=-1)).mean()
        )
        loss = F.cross_entropy(lg1[tr], y[tr]) + 0.6 * sim_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep < 25:
            continue
        model.eval()
        with torch.no_grad():
            vl, _ = model(x, ei_va)
            vmet = compute_metrics(vl, y, s, va, 0.5)
        sc = _val_selection_score(vmet, args.val_fair_weight)
        if sc > best + 1e-6:
            best, bad, best_state = sc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return compute_metrics(model(x, ei_te)[0], y, s, te, 0.5), compute_metrics(model(x, ei_va)[0], y, s, va, 0.5), {}


def run_edits(x, ei_tr, ei_va, ei_te, y, s, idx, args, device):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    m_s0 = tr[s[tr] == 0]
    m_s1 = tr[s[tr] == 1]

    feat_logits = nn.Parameter(torch.full((x.size(1),), 2.0, device=device))
    edge_scorer = nn.Sequential(nn.Linear(x.size(1) * 2, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    nn.init.zeros_(edge_scorer[-1].weight)
    nn.init.constant_(edge_scorer[-1].bias, 2.0)
    opt_d = torch.optim.Adam([feat_logits] + list(edge_scorer.parameters()), lr=0.01)

    u_tr, v_tr = ei_tr
    for _ in range(60):
        opt_d.zero_grad()
        x_deb = x * torch.sigmoid(feat_logits).unsqueeze(0)
        e_in = torch.cat([x_deb[u_tr] + x_deb[v_tr], (x_deb[u_tr] - x_deb[v_tr]).abs()], dim=-1)
        w_deb = torch.sigmoid(edge_scorer(e_in).squeeze(-1))
        p1 = symmetric_norm_propagate(x_deb, ei_tr, w_deb, add_self_loops=True)
        p2 = symmetric_norm_propagate(p1, ei_tr, w_deb, add_self_loops=True)
        loss_w1 = _wasserstein1_per_feature(p2[m_s0], p2[m_s1]) + 0.5 * _wasserstein1_per_feature(x_deb[m_s0], x_deb[m_s1])
        loss_rec = (1.0 - torch.sigmoid(feat_logits)).pow(2).mean() + 0.25 * (1.0 - w_deb).pow(2).mean()
        (loss_w1 + 0.3 * loss_rec).backward()
        opt_d.step()

    with torch.no_grad():
        x_deb = x * torch.sigmoid(feat_logits).unsqueeze(0)
        def _edge_w(ei):
            u, v = ei
            e_in = torch.cat([x_deb[u] + x_deb[v], (x_deb[u] - x_deb[v]).abs()], dim=-1)
            return torch.sigmoid(edge_scorer(e_in).squeeze(-1))
        w_tr, w_va, w_te = _edge_w(ei_tr), _edge_w(ei_va), _edge_w(ei_te)

    model = StandardGNN(x.size(1), args.hidden, args.dropout, backbone=args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, bad = -1e9, None, 0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        lg, _ = model(x_deb, ei_tr, w_tr)
        loss = F.cross_entropy(lg[tr], y[tr])
        loss.backward(); opt.step()
        if ep < 20:
            continue
        model.eval()
        with torch.no_grad():
            vmet = compute_metrics(model(x_deb, ei_va, w_va)[0], y, s, va, 0.5)
        sc = _val_selection_score(vmet, args.val_fair_weight)
        if sc > best + 1e-6:
            best, bad, best_state = sc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return (
            compute_metrics(model(x_deb, ei_te, w_te)[0], y, s, te, 0.5),
            compute_metrics(model(x_deb, ei_va, w_va)[0], y, s, va, 0.5),
            {},
        )


def run_fairvgnn(x, ei_tr, ei_va, ei_te, y, s, idx, args, device):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    model = StandardGNN(x.size(1), args.hidden, args.dropout, backbone=args.backbone).to(device)
    feat_mask_logits = nn.Parameter(torch.full((x.size(1),), 1.5, device=device))
    adv = nn.Sequential(nn.Linear(args.hidden, args.hidden // 2), nn.ReLU(), nn.Linear(args.hidden // 2, 1)).to(device)

    opt_g = torch.optim.AdamW(list(model.parameters()) + [feat_mask_logits], lr=args.lr, weight_decay=args.weight_decay)
    opt_a = torch.optim.AdamW(adv.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    x_tr_c = x[tr] - x[tr].mean(0, keepdim=True)
    s_tr_f = s[tr].float()
    s_tr_c = s_tr_f - s_tr_f.mean()
    feat_s_corr = ((x_tr_c * s_tr_c.unsqueeze(-1)).mean(0).abs()
                   / (x_tr_c.std(0, unbiased=False).clamp_min(1e-5) * s_tr_c.std(unbiased=False).clamp_min(1e-5)))

    best, best_state, bad = -1e9, None, 0
    for ep in range(args.epochs):
        model.train(); adv.train()
        fm = torch.sigmoid(feat_mask_logits)
        with torch.no_grad():
            _, z_det = model(x * fm.unsqueeze(0), ei_tr)
        for _ in range(2):
            opt_a.zero_grad()
            F.binary_cross_entropy_with_logits(adv(z_det[tr]).squeeze(-1), s_tr_f).backward()
            opt_a.step()

        opt_g.zero_grad()
        fm = torch.sigmoid(feat_mask_logits)
        lg, z = model(x * fm.unsqueeze(0), ei_tr)
        loss_cls = F.cross_entropy(lg[tr], y[tr])
        loss_adv = F.binary_cross_entropy_with_logits(adv(z[tr]).squeeze(-1), s_tr_f)
        loss_corr_mask = (fm * feat_s_corr).mean()
        ramp = min(1.0, ep / 30.0)
        loss = loss_cls + ramp * (-0.5 * loss_adv + 1.5 * loss_corr_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_g.step()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "weight" in name and p.ndim >= 2:
                    p.clamp_(-0.5, 0.5)

        if ep < 30:
            continue
        model.eval()
        with torch.no_grad():
            xm = x * torch.sigmoid(feat_mask_logits).unsqueeze(0)
            vmet = compute_metrics(model(xm, ei_va)[0], y, s, va, 0.5)
        sc = _val_selection_score(vmet, args.val_fair_weight)
        if sc > best + 1e-6:
            best, bad = sc, 0
            best_state = (
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                feat_mask_logits.detach().cpu().clone(),
            )
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state[0]); model.eval()
    fm_best = torch.sigmoid(best_state[1].to(device))
    with torch.no_grad():
        xm = x * fm_best.unsqueeze(0)
        return compute_metrics(model(xm, ei_te)[0], y, s, te, 0.5), compute_metrics(model(xm, ei_va)[0], y, s, va, 0.5), {}


def run_fairsad(x, ei_tr, ei_va, ei_te, y, s, idx, args, device, run_pgexplainer: bool = False, seed: int = 0):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    model = FairSADModel(x.size(1), args.hidden, num_channels=4, dropout=args.dropout, backbone=args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    s_tr = s[tr]
    s_tr_f = s_tr.float()
    s_tr_c = s_tr_f - s_tr_f.mean()
    best, best_state, bad = -1e9, None, 0

    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        lg_task, lg_sens, chans = model(x, ei_tr)
        loss_cls = F.cross_entropy(lg_task[tr], y[tr])
        loss_sens = F.cross_entropy(lg_sens[tr], s_tr)

        z_norm = [(c[tr] - c[tr].mean(0, keepdim=True)) / c[tr].std(0, keepdim=True, unbiased=False).clamp_min(1e-5) for c in chans]
        loss_ind = lg_task.new_tensor(0.0)
        z_s_n = z_norm[-1].detach()
        for k in range(len(chans) - 1):
            cc = (z_norm[k].T @ z_s_n) / max(len(tr) - 1, 1)
            loss_ind = loss_ind + (cc * cc).mean()
            cov_s = (z_norm[k] * s_tr_c.unsqueeze(-1)).mean(0)
            loss_ind = loss_ind + (cov_s * cov_s).mean()

        probs = lg_task[tr].softmax(-1)[:, 1]
        cov_p = ((probs - probs.mean()) * s_tr_c).mean().pow(2)
        ramp = min(1.0, ep / 30.0)
        loss = loss_cls + 0.5 * loss_sens + ramp * (2.0 * loss_ind + 5.0 * cov_p)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep < 30:
            continue
        model.eval()
        with torch.no_grad():
            vmet = compute_metrics(model(x, ei_va)[0], y, s, va, 0.5)
        sc = _val_selection_score(vmet, args.val_fair_weight)
        if sc > best + 1e-6:
            best, bad, best_state = sc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        test_m = compute_metrics(model(x, ei_te)[0], y, s, te, 0.5)
        val_m = compute_metrics(model(x, ei_va)[0], y, s, va, 0.5)

    extra = {}
    if run_pgexplainer:
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            ref_logits, _, chans_full = model(x, ei_tr)
            z_emb = torch.cat(chans_full, dim=-1).detach()
            ref_probs_tr = ref_logits[tr].softmax(-1).detach()

        pg = PGExplainerHead(z_emb.size(1), hidden=64).to(device)
        opt_pg = torch.optim.Adam(pg.parameters(), lr=0.01)
        for ep_pg in range(80):
            pg.train(); opt_pg.zero_grad()
            tau = 2.0 * (0.25 ** (ep_pg / 79.0))
            m_e, p_e = pg(z_emb, ei_tr, tau=tau)
            lg_m = model(x, ei_tr, edge_weight=m_e)[0]
            loss_fid = F.kl_div(F.log_softmax(lg_m[tr], dim=-1), ref_probs_tr, reduction="batchmean")
            p_cl = p_e.clamp(1e-6, 1.0 - 1e-6)
            loss_size = (p_e.mean() - 0.5).pow(2)
            loss_ent = -(p_cl * p_cl.log() + (1.0 - p_cl) * (1.0 - p_cl).log()).mean()
            (loss_fid + 0.5 * loss_size + 0.05 * loss_ent).backward()
            opt_pg.step()

        pg.eval()
        with torch.no_grad():
            _, _, chans_te = model(x, ei_te)
            z_te = torch.cat(chans_te, dim=-1)
            _, p_te = pg(z_te, ei_te, tau=0.5)
        extra = _evaluate_posthoc_explainer(
            lambda xx, ee, ww: model(xx, ee, edge_weight=ww)[0],
            p_te, x, ei_te, y, s, va, te, retention=0.5, seed=seed,
        )
    return test_m, val_m, extra


def run_fairgb(x, ei_tr, ei_va, ei_te, y, s, idx, args, device):
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    model = StandardGNN(x.size(1), args.hidden, args.dropout, backbone=args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    y_tr, s_tr = y[tr], s[tr]
    strata = 2 * y_tr + s_tr
    best, best_state, bad = -1e9, None, 0

    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        lg, z = model(x, ei_tr)
        ce_vec = F.cross_entropy(lg[tr], y_tr, reduction="none")
        loss_ca = lg.new_tensor(0.0)
        for st_id in range(4):
            m = strata == st_id
            if m.any():
                loss_ca = loss_ca + ce_vec[m].mean()
        loss_ca = 0.25 * loss_ca

        loss_mix = lg.new_tensor(0.0)
        n_terms = 0
        for cls in (0, 1):
            i0 = torch.where((y_tr == cls) & (s_tr == 0))[0]
            i1 = torch.where((y_tr == cls) & (s_tr == 1))[0]
            if len(i0) > 0 and len(i1) > 0:
                k = min(len(i0), len(i1), 256)
                p0 = i0[torch.randint(len(i0), (k,), device=device)]
                p1 = i1[torch.randint(len(i1), (k,), device=device)]
                lam = torch.distributions.Beta(2.0, 2.0).sample((k, 1)).to(device)
                z_mix = lam * z[tr[p0]] + (1.0 - lam) * z[tr[p1]]
                lg_mix = model.clf(z_mix)
                tgt = torch.full((k,), cls, dtype=torch.long, device=device)
                loss_mix = loss_mix + F.cross_entropy(lg_mix, tgt)
                n_terms += 1
        if n_terms > 0:
            loss_mix = loss_mix / n_terms

        probs = lg[tr].softmax(-1)[:, 1]
        m0, m1 = (s_tr == 0), (s_tr == 1)
        dp_pen = (probs[m1].mean() - probs[m0].mean()).pow(2) if (m0.any() and m1.any()) else lg.new_tensor(0.0)
        ramp = min(1.0, ep / 30.0)
        loss = loss_ca + ramp * (0.75 * loss_mix + 2.0 * dp_pen)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep < 30:
            continue
        model.eval()
        with torch.no_grad():
            vmet = compute_metrics(model(x, ei_va)[0], y, s, va, 0.5)
        sc = _val_selection_score(vmet, args.val_fair_weight)
        if sc > best + 1e-6:
            best, bad, best_state = sc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return compute_metrics(model(x, ei_te)[0], y, s, te, 0.5), compute_metrics(model(x, ei_va)[0], y, s, va, 0.5), {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dataset", choices=["bail", "credit", "german", "pokec_z", "pokec_n", "nba"], required=True)
    p.add_argument("--backbone", choices=["gcn", "sage", "gin"], default="gcn")
    p.add_argument("--inductive", action="store_true")
    p.add_argument(
        "--baselines",
        nargs="+",
        choices=["vanilla", "fairgnn", "nifty", "edits", "fairvgnn", "fairsad", "fairgb", "fairsad_pg"],
        default=["vanilla", "fairgnn", "nifty", "edits", "fairvgnn", "fairsad", "fairgb", "fairsad_pg"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=60)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--val-fair-weight", type=float, default=0.75)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    suffix = "_ind" if args.inductive else ""
    out_dir = Path(args.output or f"results_baselines/{args.dataset}_{args.backbone}{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "baselines.csv"
    if csv_path.exists():
        csv_path.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={device} | Dataset={args.dataset} | Backbone={args.backbone} | Inductive={args.inductive}", flush=True)

    path = Path(args.data_dir) / f"{args.dataset}.npz"
    x, ei_raw, y, s, idx = load_npz(path, device)
    ei_full = undirected_edges(ei_raw, len(x))
    if args.inductive:
        n = len(x)
        tr_env = torch.ones(n, dtype=torch.bool, device=device)
        tr_env[idx["val_idx"]] = False
        tr_env[idx["test_idx"]] = False
        ei_tr = filter_induced_edges(ei_full, torch.where(tr_env)[0], n)
        va_env = torch.ones(n, dtype=torch.bool, device=device)
        va_env[idx["test_idx"]] = False
        ei_va = filter_induced_edges(ei_full, torch.where(va_env)[0], n)
    else:
        ei_tr = ei_full
        ei_va = ei_full

    extra_keys = [
        "fid_plus", "fid_minus", "val_fidelity_gain", "test_auc_fid_gain",
        "test_macro_f1_fid_gain", "mask_exposure_gap", "mask_mean", "mask_score_std", "mask_entropy",
    ]

    for seed in args.seeds:
        for bname in args.baselines:
            set_seed(seed)
            if bname == "vanilla":
                tm, vm, ex = run_vanilla(x, ei_tr, ei_va, ei_full, y, s, idx, args, device)
            elif bname == "fairgnn":
                tm, vm, ex = run_fairgnn(x, ei_tr, ei_va, ei_full, y, s, idx, args, device)
            elif bname == "nifty":
                tm, vm, ex = run_nifty(x, ei_tr, ei_va, ei_full, y, s, idx, args, device)
            elif bname == "edits":
                tm, vm, ex = run_edits(x, ei_tr, ei_va, ei_full, y, s, idx, args, device)
            elif bname == "fairvgnn":
                tm, vm, ex = run_fairvgnn(x, ei_tr, ei_va, ei_full, y, s, idx, args, device)
            elif bname == "fairsad":
                tm, vm, ex = run_fairsad(x, ei_tr, ei_va, ei_full, y, s, idx, args, device, run_pgexplainer=False, seed=seed)
            elif bname == "fairsad_pg":
                tm, vm, ex = run_fairsad(x, ei_tr, ei_va, ei_full, y, s, idx, args, device, run_pgexplainer=True, seed=seed)
            elif bname == "fairgb":
                tm, vm, ex = run_fairgb(x, ei_tr, ei_va, ei_full, y, s, idx, args, device)

            row = {
                "dataset": args.dataset,
                "backbone": args.backbone,
                "inductive": int(args.inductive),
                "baseline": bname,
                "seed": seed,
                **tm,
                "val_auc": vm["auc"],
                "val_macro_f1": vm["macro_f1"],
                "val_parity": vm["parity"],
                "val_equality": vm["equality"],
            }
            for k in extra_keys:
                row[k] = ex.get(k, float("nan"))

            exists = csv_path.exists()
            with csv_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(row)
            print(json.dumps(row, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()