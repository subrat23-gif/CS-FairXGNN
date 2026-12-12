"""diagnose.py: Scalable Subspace Geometry, Dual-Mask Health & Causal Bias-Exposure Audit
for CS-FairXGNN v5.

Measures:
1. Causal Representation Subspace Angles (in R^{d_c}):
   - Task directions: per-node gradients d L_CE / d Z_c on train_idx.
   - Sensitive directions: discrete sensitive feature flips (--sensitive-col) and/or
     train-only logistic probe shifts (--proxy) propagated into Z_c.
   - Principal angles, overlap, whitened angles, Haar random null p-value, selective basis,
     and 95% bootstrap confidence interval via src/subspaces.py.
2. Dual-Mask Health & Procedural Fairness:
   - Bimodality (std, entropy, <0.1, >0.9), M_causal vs M_bias disjointness, and
     group-level explanation density gap on train and test splits.
3. Causal Bias-Exposure Verification (if --m0-checkpoint is passed):
   - Compares DP/EO reduction on frozen M0 when removing top-k% M_bias edges vs equal-budget random edges.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score

from cs_fairxgnn import CS_FairXGNNv5
from train import load_npz, undirected_edges
from src.subspaces import basis, angles, null_overlaps, selective_basis, whitened_angles


def _sanitize(obj):
    """Convert non-finite floats to None so json.dumps(..., allow_nan=False) never crashes."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj

def _load_v5_checkpoint(ckpt_path: str, nfeatures: int, hidden: int, dropout: float, device: torch.device):
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    masked = any(k.startswith("mask_gen.") for k in state.keys())
    if any("lin_sage" in k for k in state.keys()):
        backbone = "sage"
    elif any("conv1.mlp." in k for k in state.keys()):
        backbone = "gin"
    else:
        backbone = "gcn"
    model = CS_FairXGNNv5(nfeatures, hidden=hidden, dropout=dropout, masked=masked, backbone=backbone).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, masked


def _task_rep_gradients(model: CS_FairXGNNv5, x: torch.Tensor, edges: torch.Tensor,
                        y: torch.Tensor, selected: torch.Tensor, tau: float) -> np.ndarray:
    """Per-node task gradients d CE(clf_task(z_c_i), y_i) / d z_c_i in R^{d_c}."""
    model.eval()
    with torch.no_grad():
        aux = model(x, edges, force_full=not model.masked, tau=tau, return_aux=True)
        z_c_base = aux["z_c"].detach()

    z_c_req = z_c_base.clone().requires_grad_(True)
    logits = model.clf_task(z_c_req[selected])
    losses = F.cross_entropy(logits, y[selected], reduction="none")
    # Because clf_task acts row-wise on z_c, sum(losses) gives exact per-node gradients in one backward pass
    grads = torch.autograd.grad(losses.sum(), z_c_req, retain_graph=False)[0][selected]
    return grads.detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def _sensitive_rep_drift(model: CS_FairXGNNv5, x: torch.Tensor, edges: torch.Tensor,
                         s: torch.Tensor, train_idx: torch.Tensor, selected: torch.Tensor,
                         tau: float, sensitive_col: int | None = None,
                         use_proxy: bool = False, step: float = 0.5) -> np.ndarray:
    """Shift Delta Z_c under sensitive-feature flip and/or train-only probe perturbation."""
    model.eval()
    z_orig = model(x, edges, force_full=not model.masked, tau=tau, return_aux=True)["z_c"][selected]
    parts = []

    if sensitive_col is not None:
        # Perturb each selected node individually so neighbor interference cannot mix rows
        col_drifts = []
        for idx_i in selected.tolist():
            x_pert = x.clone()
            x_pert[idx_i, sensitive_col] = 1.0 - x_pert[idx_i, sensitive_col]
            z_p = model(x_pert, edges, force_full=not model.masked, tau=tau, return_aux=True)["z_c"][idx_i]
            col_drifts.append((z_p - z_orig[len(col_drifts)]).cpu().numpy())
        parts.append(np.asarray(col_drifts, dtype=np.float64))

    if use_proxy:
        clf_s = LogisticRegression(max_iter=1000)
        clf_s.fit(x[train_idx].cpu().numpy(), s[train_idx].cpu().numpy())
        d_s = torch.tensor(clf_s.coef_.reshape(-1), dtype=x.dtype, device=x.device)
        d_s = d_s / d_s.norm().clamp_min(1e-8)

        # Batched ego shift (exact for 0-hop) vs single-node exact shift (for <=128 samples, exact is fast on GPU)
        if len(selected) <= 128:
            proxy_drifts = []
            for k, idx_i in enumerate(selected.tolist()):
                x_pert = x.clone()
                x_pert[idx_i] = x_pert[idx_i] + step * d_s
                z_p = model(x_pert, edges, force_full=not model.masked, tau=tau, return_aux=True)["z_c"][idx_i]
                proxy_drifts.append((z_p - z_orig[k]).cpu().numpy())
            parts.append(np.asarray(proxy_drifts, dtype=np.float64))
        else:
            x_pert = x.clone()
            x_pert[selected] = x_pert[selected] + step * d_s
            z_p = model(x_pert, edges, force_full=not model.masked, tau=tau, return_aux=True)["z_c"][selected]
            parts.append((z_p - z_orig).cpu().numpy().astype(np.float64))

    return np.vstack(parts)


@torch.no_grad()
def _mask_diagnostics(model: CS_FairXGNNv5, x: torch.Tensor, edges: torch.Tensor,
                      s: torch.Tensor, train_idx: torch.Tensor, test_idx: torch.Tensor, tau: float) -> dict:
    if not model.masked:
        return {"masked": False}
    _, _, p_c, p_s = model.get_dual_masks(x, edges, tau=tau)
    eps = 1e-6
    pc_cl = p_c.clamp(eps, 1.0 - eps)
    ps_cl = p_s.clamp(eps, 1.0 - eps)
    ent_c = float((-(pc_cl * pc_cl.log() + (1.0 - pc_cl) * (1.0 - pc_cl).log())).mean().item())
    ent_s = float((-(ps_cl * ps_cl.log() + (1.0 - ps_cl) * (1.0 - ps_cl).log())).mean().item())

    n = x.size(0)
    u, v = edges
    deg = torch.zeros(n, device=x.device).index_add(0, u, torch.ones_like(p_c)).index_add(0, v, torch.ones_like(p_c)).clamp_min(1.0)
    node_c = (torch.zeros(n, device=x.device).index_add(0, u, p_c).index_add(0, v, p_c)) / deg
    node_s = (torch.zeros(n, device=x.device).index_add(0, u, p_s).index_add(0, v, p_s)) / deg

    def _gap(vec, split_idx):
        sv = s[split_idx]
        vv = vec[split_idx]
        if not ((sv == 0).any() and (sv == 1).any()):
            return float("nan")
        return float((vv[sv == 0].mean() - vv[sv == 1].mean()).abs().item())

    # Check whether M_bias concentrates on same-sensitive-group (homophilic) edges
    valid_s = (s[u] >= 0) & (s[v] >= 0)
    same_s_edge = (s[u[valid_s]] == s[v[valid_s]]).float()
    p_s_valid = p_s[valid_s]
    bias_homophily_corr = float(torch.corrcoef(torch.stack([p_s_valid, same_s_edge]))[0, 1].item()) if p_s_valid.std() > 1e-6 else float("nan")
    return {
        "masked": True,
        "causal_mask_mean": float(p_c.mean().item()),
        "causal_mask_std": float(p_c.std(unbiased=False).item()),
        "causal_mask_entropy": ent_c,
        "causal_mask_lt_01": float((p_c < 0.1).float().mean().item()),
        "causal_mask_gt_09": float((p_c > 0.9).float().mean().item()),
        "bias_mask_mean": float(p_s.mean().item()),
        "bias_mask_std": float(p_s.std(unbiased=False).item()),
        "bias_mask_entropy": ent_s,
        "causal_bias_overlap": float((p_c * p_s).mean().item()),
        "bias_mask_sens_homophily_corr": bias_homophily_corr,
        "train_causal_exposure_gap": _gap(node_c, train_idx),
        "test_causal_exposure_gap": _gap(node_c, test_idx),
        "test_bias_exposure_gap": _gap(node_s, test_idx),
    }


@torch.no_grad()
def _causal_bias_exposure_audit(frozen_m0: CS_FairXGNNv5, model_v5: CS_FairXGNNv5,
                                x: torch.Tensor, edges: torch.Tensor, y: torch.Tensor,
                                s: torch.Tensor, test_idx: torch.Tensor,
                                drop_ratios: list[float], tau: float, seed: int) -> dict:
    """Tests whether pruning top-k% M_bias edges drops bias on a frozen reference M0 more than random pruning."""
    _, _, _, p_s = model_v5.get_dual_masks(x, edges, tau=tau)
    yt = y[test_idx].cpu().numpy()
    st = s[test_idx].cpu().numpy()

    def _eval_mask(edge_mask):
        logits, _ = frozen_m0(x, edges, force_full=False, mask_override=edge_mask, tau=tau)
        probs = logits.softmax(-1)[test_idx, 1].cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        dp = abs(float(preds[st == 1].mean() - preds[st == 0].mean()))
        p0 = (yt == 1) & (st == 0)
        p1 = (yt == 1) & (st == 1)
        eo = abs(float(preds[p1].mean() - preds[p0].mean())) if (p0.any() and p1.any()) else float("nan")
        auc = float(roc_auc_score(yt, probs)) if len(np.unique(yt)) == 2 else float("nan")
        mf1 = float(f1_score(yt, preds, average="macro", zero_division=0))
        return {"auc": auc, "macro_f1": mf1, "dp": dp, "eo": eo}

    base = _eval_mask(torch.ones_like(p_s))
    out = {"m0_full_graph": base, "drop_bias_edges": {}, "drop_random_control": {}}
    gen = torch.Generator(device=x.device).manual_seed(seed + 42)
    rand_scores = torch.rand(p_s.numel(), generator=gen, device=x.device)

    for r in drop_ratios:
        k = max(1, int(r * p_s.numel()))
        thresh_s = torch.topk(p_s, k=k).values[-1]
        keep_non_bias = (p_s < thresh_s).float()
        thresh_r = torch.topk(rand_scores, k=k).values[-1]
        keep_rand = (rand_scores < thresh_r).float()

        res_b = _eval_mask(keep_non_bias)
        res_r = _eval_mask(keep_rand)
        res_b["dp_reduction_vs_full"] = base["dp"] - res_b["dp"]
        res_r["dp_reduction_vs_full"] = base["dp"] - res_r["dp"]
        res_b["eo_reduction_vs_full"] = base["eo"] - res_b["eo"]
        res_r["eo_reduction_vs_full"] = base["eo"] - res_r["eo"]
        out["drop_bias_edges"][f"{r:.2f}"] = res_b
        out["drop_random_control"][f"{r:.2f}"] = res_r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--m0-checkpoint", default=None, help="Optional frozen M0 checkpoint for causal bias-exposure test")
    p.add_argument("--sensitive-col", type=int, default=None, help="Binary sensitive column index in X (if present)")
    p.add_argument("--proxy", action="store_true", help="Use train-only sensitive probe direction")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--samples", type=int, default=64, help="Train nodes sampled for subspace geometry")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--proxy-step", type=float, default=0.5)
    p.add_argument("--variance", type=float, default=0.95)
    p.add_argument("--null-repeats", type=int, default=200)
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--drop-ratios", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-drift", type=float, default=1e-7)
    p.add_argument("--output", default="results_v5/diagnostic")
    args = p.parse_args()

    if args.sensitive_col is None and not args.proxy:
        p.error("Specify --sensitive-col or --proxy (or both)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, edge_raw, y, s, idx = load_npz(args.data, device)
    edges = undirected_edges(edge_raw, len(x))
    if args.sensitive_col is not None and not (0 <= args.sensitive_col < x.size(1)):
        p.error("Invalid --sensitive-col")

    model, masked = _load_v5_checkpoint(args.checkpoint, x.size(1), args.hidden, args.dropout, device)

    rng = np.random.default_rng(args.seed)
    tr = idx["train_idx"]
    n_sub = min(args.samples, len(tr))
    chosen_local = rng.choice(len(tr), size=n_sub, replace=False)
    selected = tr[torch.as_tensor(chosen_local, dtype=torch.long, device=device)]

    # 1. Dual-mask health & procedural fairness
    mask_stats = _mask_diagnostics(model, x, edges, s, tr, idx["test_idx"], tau=args.tau)

    # 2. Causal representation-space subspace geometry (R^{d_c})
    A = _sensitive_rep_drift(
        model, x, edges, s, tr, selected, tau=args.tau,
        sensitive_col=args.sensitive_col, use_proxy=args.proxy, step=args.proxy_step
    )
    T = _task_rep_gradients(model, x, edges, y, selected, tau=args.tau)

    drift_a = float(np.linalg.norm(A, axis=1).mean())
    drift_t = float(np.linalg.norm(T, axis=1).mean())

    status = "ok"
    if masked:
        if (mask_stats["causal_mask_lt_01"] > 0.95 or mask_stats["causal_mask_gt_09"] > 0.95
                or mask_stats["causal_mask_std"] < 1e-4):
            status = "collapsed_mask"
    if drift_a < args.min_drift or drift_t < args.min_drift:
        status = "negligible_drift"

    ua, sa = basis(A, args.variance, args.rank)
    ut, st = basis(T, args.variance, args.rank)
    measured, overlap = angles(ua, ut)
    whitened, whiten_overlap = whitened_angles(A, T, variance=args.variance, max_rank=args.rank)
    null = null_overlaps(ua, ut, args.null_repeats, args.seed) if (ua.shape[1] and ut.shape[1]) else np.array([])
    qb = selective_basis(ua, ut)

    boots = []
    if status == "ok" and ua.shape[1] and ut.shape[1]:
        for _ in range(args.bootstrap):
            aa = A[rng.integers(len(A), size=len(A))]
            tt = T[rng.integers(len(T), size=len(T))]
            ua_b, _ = basis(aa, args.variance, args.rank)
            ut_b, _ = basis(tt, args.variance, args.rank)
            _, ov_b = angles(ua_b, ut_b)
            if math.isfinite(ov_b):
                boots.append(ov_b)

    p_val = float((np.sum(null >= overlap) + 1) / (len(null) + 1)) if len(null) else None
    if p_val is not None and p_val > 0.05 and status == "ok":
        status = "orthogonal_or_indistinguishable_from_random"

    result = {
        "status": status,
        "geometry_space": f"causal_embedding_R^{model.d_c}",
        "n_train_samples": int(len(selected)),
        "ambient_edges": int(edges.shape[1]),
        "sensitive_drift_norm": drift_a,
        "task_gradient_norm": drift_t,
        "sensitive_rank": int(ua.shape[1]),
        "task_rank": int(ut.shape[1]),
        "selective_rank": int(qb.shape[1]),
        "angles_degrees": measured.tolist(),
        "overlap": overlap,
        "whitened_angles_degrees": whitened.tolist(),
        "whitened_overlap": whiten_overlap,
        "null_mean": float(null.mean()) if len(null) else None,
        "null_p_ge_observed": p_val,
        "bootstrap_overlap_95": np.quantile(boots, [0.025, 0.975]).tolist() if len(boots) else None,
        "mask_diagnostics": mask_stats,
        "note": "Representation-space sensitivity geometry; pair with bias_exposure_audit for causal edge validation.",
    }

    # 3. Optional Causal Bias-Exposure Audit on frozen M0
    if args.m0_checkpoint is not None and masked:
        m0_model, _ = _load_v5_checkpoint(args.m0_checkpoint, x.size(1), args.hidden, args.dropout, device)
        result["bias_exposure_audit"] = _causal_bias_exposure_audit(
            m0_model, model, x, edges, y, s, idx["test_idx"], args.drop_ratios, args.tau, args.seed
        )

    clean_result = _sanitize(result)
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(clean_result, indent=2, allow_nan=False))
    np.savez_compressed(
        folder / "subspaces.npz",
        sensitive_basis=ua,
        task_basis=ut,
        selective_basis=qb,
        sensitive_singular=sa,
        task_singular=st,
        null_overlaps=null,
    )
    print(json.dumps(clean_result, indent=2))


if __name__ == "__main__":
    main()