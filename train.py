"""train.py: Publication-grade multi-backbone training & evaluation runner for CS-FairXGNN v5.2.

Supports:
  - Backbones: --backbone gcn | sage | gin
  - Semi-supervised large social graphs (Pokec-z, Pokec-n) where unlabeled nodes carry y = -1
  - Transductive (default, standard FairSAD/FairGB protocol) AND strict --inductive mode
    (training graph removes all edges touching val/test nodes; unseen nodes evaluated inductively)
  - Modular ablations M0-M5 (and backward-compatible A0-A5 naming)
"""
from __future__ import annotations
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

from cs_fairxgnn import CS_FairXGNNv5, CS_FairXGNN, MaskGCN, FairCD_GNN, compute_fair_xgnn_loss
from global_fallback import choose_checkpoint, GateConfig


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_npz(path, device):
    """Loads graph NPZ. Allows unlabeled nodes (y == -1) outside train/val/test (e.g., Pokec-z/n)."""
    arr = np.load(path, allow_pickle=False)
    required = ["x", "edge_index", "y", "sensitive", "train_idx", "val_idx", "test_idx"]
    missing = [k for k in required if k not in arr]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    x = torch.as_tensor(arr["x"], dtype=torch.float32, device=device)
    ei = torch.as_tensor(arr["edge_index"], dtype=torch.long, device=device)
    y = torch.as_tensor(arr["y"], dtype=torch.long, device=device).view(-1)
    s = torch.as_tensor(arr["sensitive"], dtype=torch.long, device=device).view(-1)
    if ei.shape[0] != 2 and ei.shape[1] == 2:
        ei = ei.T.contiguous()
    assert ei.shape[0] == 2 and ei.numel() > 0
    n = len(x)
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError("x must be a finite [N, F] matrix")
    if len(y) != n or len(s) != n:
        raise ValueError("labels/sensitive must match node count")
    if ei.min() < 0 or ei.max() >= n:
        raise ValueError("edge indices out of range")
    idx = {
        k: torch.as_tensor(arr[k], dtype=torch.long, device=device).view(-1)
        for k in ["train_idx", "val_idx", "test_idx"]
    }
    for k, v in idx.items():
        if v.numel() == 0 or v.min() < 0 or v.max() >= n or len(v.unique()) != len(v):
            raise ValueError(f"invalid split {k}")
    sets = [set(v.cpu().tolist()) for v in idx.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("splits overlap")

    # Validate binary {0, 1} labels & sensitive attributes strictly on labeled split nodes
    labeled = torch.cat([idx["train_idx"], idx["val_idx"], idx["test_idx"]])
    if set(y[labeled].unique().tolist()) != {0, 1}:
        raise ValueError("both binary task labels {0, 1} must be present across splits")
    if set(s[labeled].unique().tolist()) - {0, 1}:
        raise ValueError("binary sensitive attribute {0, 1} required on labeled splits")
    return x, ei, y, s, idx


def undirected_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    a, b = edge_index
    keep = a != b
    a, b = a[keep], b[keep]
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    pairs = torch.unique(torch.stack((lo, hi), dim=1), dim=0)
    return pairs.T.contiguous()


def filter_induced_edges(edge_index: torch.Tensor, allowed_nodes: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Returns edges with both endpoints inside allowed_nodes (for strict inductive training)."""
    mask = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
    mask[allowed_nodes] = True
    keep = mask[edge_index[0]] & mask[edge_index[1]]
    return edge_index[:, keep]


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan")


def compute_metrics(
    logits: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    indices: torch.Tensor,
    threshold: float = 0.5,
) -> dict:
    probs = logits.softmax(-1)[:, 1].detach().cpu().numpy()
    yt = y.detach().cpu().numpy()
    st = s.detach().cpu().numpy()
    ids = indices.detach().cpu().numpy()
    a = yt[ids]
    pr = probs[ids]
    b = (pr >= threshold).astype(int)
    sen = st[ids]

    rates, tprs = [], []
    for g in (0, 1):
        m = sen == g
        rates.append(float(b[m].mean()) if m.any() else float("nan"))
        pos = m & (a == 1)
        tprs.append(float(b[pos].mean()) if pos.any() else float("nan"))

    return {
        "auc": safe_auc(a, pr),
        "f1": float(f1_score(a, b, zero_division=0)),
        "macro_f1": float(f1_score(a, b, average="macro", zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(a, b)),
        "parity": abs(rates[0] - rates[1]),
        "equality": abs(tprs[0] - tprs[1]),
        "positive_prediction_rate": float(b.mean()),
    }


def select_safe_threshold(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    train_base_rate: float,
    mode: str = "fixed",
    max_ppr_dev: float = 0.08,
) -> float:
    if mode == "fixed":
        return 0.5
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.25, 0.75, 51):
        pred = (val_probs >= t).astype(int)
        if abs(float(pred.mean()) - train_base_rate) > max_ppr_dev:
            continue
        score = float(f1_score(val_y, pred, average="macro", zero_division=0))
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


def random_edge_perturb(edge_index: torch.Tensor, num_nodes: int, frac: float, seed: int) -> torch.Tensor:
    e = edge_index.size(1)
    if frac <= 0.0 or e == 0:
        return edge_index
    gen = torch.Generator(device=edge_index.device).manual_seed(seed)
    k = max(1, min(e - 1, int(0.5 * frac * e)))
    keep_idx = torch.randperm(e, generator=gen, device=edge_index.device)[k:]
    kept = edge_index[:, keep_idx]
    u_new = torch.randint(0, num_nodes, (k,), generator=gen, device=edge_index.device)
    v_new = torch.randint(0, num_nodes, (k,), generator=gen, device=edge_index.device)
    valid = u_new != v_new
    if valid.any():
        added = torch.stack(
            [torch.minimum(u_new[valid], v_new[valid]), torch.maximum(u_new[valid], v_new[valid])], dim=0
        )
        return torch.cat([kept, added], dim=1)
    return kept


def _exact_topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    mask = torch.zeros_like(scores)
    if k <= 0:
        return mask
    k = min(k, scores.numel())
    top_idx = torch.topk(scores, k=k, sorted=False).indices
    mask[top_idx] = 1.0
    return mask


@torch.no_grad()
def evaluate_explanation_and_exposure(
    model: CS_FairXGNNv5,
    frozen_ref: CS_FairXGNNv5 | None,
    x: torch.Tensor,
    ei: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    threshold: float,
    retention: float = 0.5,
    seed: int = 0,
) -> dict:
    model.eval()
    _, _, p_c, p_s = model.get_dual_masks(x, ei, tau=0.5)
    e = p_c.numel()

    k_keep = max(1, int(retention * e))
    hard_c = _exact_topk_mask(p_c, k_keep)
    hard_comp = 1.0 - hard_c

    gen = torch.Generator(device=x.device).manual_seed(seed + 777)
    rand_scores = torch.rand(e, generator=gen, device=x.device)
    hard_rand = _exact_topk_mask(rand_scores, k_keep)

    lg_full, _ = model(x, ei, force_full=True, tau=0.5)
    lg_keep, _ = model(x, ei, mask_override=hard_c, tau=0.5)
    lg_comp, _ = model(x, ei, mask_override=hard_comp, tau=0.5)
    lg_rand, _ = model(x, ei, mask_override=hard_rand, tau=0.5)

    p_full = lg_full.softmax(-1)[test_idx, 1]
    p_keep = lg_keep.softmax(-1)[test_idx, 1]
    p_comp = lg_comp.softmax(-1)[test_idx, 1]
    y_hat_full = (p_full >= threshold).float()
    fid_plus = float(((p_full - p_comp) * (2.0 * y_hat_full - 1.0)).mean().item())
    fid_minus = float(((p_full - p_keep) * (2.0 * y_hat_full - 1.0)).abs().mean().item())

    val_keep_m = compute_metrics(lg_keep, y, s, val_idx, threshold)
    val_rand_m = compute_metrics(lg_rand, y, s, val_idx, threshold)
    test_keep_m = compute_metrics(lg_keep, y, s, test_idx, threshold)
    test_rand_m = compute_metrics(lg_rand, y, s, test_idx, threshold)

    n = x.size(0)
    u, v = ei
    deg = (
        torch.zeros(n, device=x.device)
        .index_add(0, u, torch.ones_like(p_c))
        .index_add(0, v, torch.ones_like(p_c))
        .clamp_min(1.0)
    )
    node_exp = (torch.zeros(n, device=x.device).index_add(0, u, p_c).index_add(0, v, p_c)) / deg
    s_te = s[test_idx]
    ne_te = node_exp[test_idx]
    mask_exp_gap = (
        float((ne_te[s_te == 0].mean() - ne_te[s_te == 1].mean()).abs().item())
        if ((s_te == 0).any() and (s_te == 1).any())
        else float("nan")
    )

    bias_dp_drop = float("nan")
    rand_dp_drop = float("nan")
    if frozen_ref is not None:
        frozen_ref.eval()
        base_m0 = compute_metrics(frozen_ref(x, ei, force_full=True, tau=0.5)[0], y, s, test_idx, 0.5)
        k_drop = max(1, int(0.20 * e))
        keep_non_bias = 1.0 - _exact_topk_mask(p_s, k_drop)
        keep_rand_80 = 1.0 - _exact_topk_mask(rand_scores, k_drop)
        m0_debiased = compute_metrics(frozen_ref(x, ei, mask_override=keep_non_bias, tau=0.5)[0], y, s, test_idx, 0.5)
        m0_rand = compute_metrics(frozen_ref(x, ei, mask_override=keep_rand_80, tau=0.5)[0], y, s, test_idx, 0.5)
        bias_dp_drop = float(base_m0["parity"] - m0_debiased["parity"])
        rand_dp_drop = float(base_m0["parity"] - m0_rand["parity"])

    p_cl = p_c.clamp(1e-6, 1.0 - 1e-6)
    entropy = float((-(p_cl * p_cl.log() + (1.0 - p_cl) * (1.0 - p_cl).log())).mean().item())
    lt_01 = float((p_c < 0.1).float().mean().item())
    gt_09 = float((p_c > 0.9).float().mean().item())
    std_c = float(p_c.std(unbiased=False).item())

    return {
        "fid_plus": fid_plus,
        "fid_minus": fid_minus,
        "val_fidelity_gain": float(val_keep_m["auc"] - val_rand_m["auc"]),
        "test_auc_fid_gain": float(test_keep_m["auc"] - test_rand_m["auc"]),
        "test_macro_f1_fid_gain": float(test_keep_m["macro_f1"] - test_rand_m["macro_f1"]),
        "random_mask_auc": test_rand_m["auc"],
        "random_mask_f1": test_rand_m["f1"],
        "mask_exposure_gap": mask_exp_gap,
        "bias_dp_drop_on_m0": bias_dp_drop,
        "rand_dp_drop_on_m0": rand_dp_drop,
        "mask_mean": float(p_c.mean().item()),
        "mask_score_std": std_c,
        "val_mask_std": std_c,
        "mask_entropy": entropy,
        "mask_lt_01": lt_01,
        "mask_gt_09": gt_09,
        "mask_overlap_cs": float((p_c * p_s).mean().item()),
        "degenerate_mask": int(lt_01 > 0.95 or gt_09 > 0.95 or std_c < 1e-4),
    }


def _canonical_stage(model_name: str) -> str:
    if model_name.startswith("A") and len(model_name) == 2 and model_name[1].isdigit():
        return "M" + model_name[1]
    return model_name


def get_ablation_lambdas(stage_name: str, args) -> dict:
    lam_hsic = getattr(args, "lambda_hsic", 1.5)
    lam_dp = getattr(args, "lambda_dp", 1.5)
    lam_eo = getattr(args, "lambda_eo", 1.5)
    lam_cf = getattr(args, "lambda_cf", 0.5)
    lam_ib = getattr(args, "lambda_ib", 0.15)
    lam_disj = getattr(args, "lambda_disj", 0.25)
    lam_bias_exp = getattr(args, "lambda_bias_exp", 0.5)
    lam_exp_fair = getattr(args, "lambda_exp_fair", getattr(args, "lambda_mask_fair", 0.3))
    rw_gamma = getattr(args, "reweight_gamma", 0.75)
    w2_w = getattr(args, "w2_weight", 0.15)

    if stage_name == "M1":
        return dict(hsic=0.0, dp=0.0, eo=0.0, cf_mixup=0.0, ib=lam_ib,
                    disj=0.0, bias_exp=0.0, exp_fair=0.0, reweight_gamma=0.0, w2_weight=w2_w)
    if stage_name == "M2":
        return dict(hsic=0.0, dp=0.0, eo=0.0, cf_mixup=0.0, ib=lam_ib,
                    disj=lam_disj, bias_exp=lam_bias_exp, exp_fair=0.0, reweight_gamma=0.5, w2_weight=w2_w)
    if stage_name == "M3":
        return dict(hsic=lam_hsic, dp=lam_dp, eo=lam_eo, cf_mixup=lam_cf, ib=lam_ib,
                    disj=lam_disj, bias_exp=lam_bias_exp, exp_fair=0.0, reweight_gamma=rw_gamma, w2_weight=w2_w)
    if stage_name in ("M4", "M5"):
        return dict(hsic=lam_hsic, dp=lam_dp, eo=lam_eo, cf_mixup=lam_cf, ib=lam_ib,
                    disj=lam_disj, bias_exp=lam_bias_exp, exp_fair=lam_exp_fair, reweight_gamma=rw_gamma, w2_weight=w2_w)
    return {}


def train_one(data, model_name: str, seed: int, args, device, frozen_ref=None) -> dict:
    set_seed(seed)
    x, ei_raw, y, s, idx = data
    ei_full = undirected_edges(ei_raw, len(x))
    tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    train_base_rate = float(y[tr].float().mean().item())

    inductive = getattr(args, "inductive", False)
    if inductive:
        # Strict inductive training: hide val & test nodes/edges completely during training
        # Keep train_idx + unlabeled background nodes (not in val or test)
        n = len(x)
        train_env_mask = torch.ones(n, dtype=torch.bool, device=device)
        train_env_mask[va] = False
        train_env_mask[te] = False
        ei_train = filter_induced_edges(ei_full, torch.where(train_env_mask)[0], n)
        # Val sees train_env + val (no test edges)
        val_env_mask = torch.ones(n, dtype=torch.bool, device=device)
        val_env_mask[te] = False
        ei_val = filter_induced_edges(ei_full, torch.where(val_env_mask)[0], n)
    else:
        ei_train = ei_full
        ei_val = ei_full

    backbone = getattr(args, "backbone", "gcn")
    stage = _canonical_stage(model_name)
    masked = stage != "M0"
    model = CS_FairXGNNv5(x.size(1), args.hidden, args.dropout, masked=masked, backbone=backbone).to(device)
    if stage == "M1":
        model.conv1.use_neutralize.zero_()
        model.conv2.use_neutralize.zero_()

    if masked and frozen_ref is None:
        ref_prefix = "A0" if model_name.startswith("A") else "M0"
        ref_ckpt = Path(args.output) / f"{args.dataset}_{ref_prefix}_seed{seed}.pt"
        if ref_ckpt.exists():
            frozen_ref = CS_FairXGNNv5(x.size(1), args.hidden, args.dropout, masked=False, backbone=backbone).to(device)
            frozen_ref.load_state_dict(torch.load(ref_ckpt, map_location=device, weights_only=True))
            frozen_ref.eval()
            frozen_ref.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    base_lambdas = get_ablation_lambdas(stage, args)

    anneal_epochs = getattr(args, "anneal_epochs", max(1, min(100, args.epochs)))
    mask_warmup = getattr(args, "mask_warmup", 15)
    fair_ramp = getattr(args, "fair_ramp", 35)
    retention = getattr(args, "retention", 0.5)
    lambda_robust = getattr(args, "lambda_robust", 0.25)
    lambda_nec = getattr(args, "lambda_nec", 0.15)
    perturb_frac = getattr(args, "perturb_frac", 0.02)
    val_fair_weight = getattr(args, "val_fair_weight", 0.75)
    thresh_mode = getattr(args, "thresh_mode", "fixed")

    best_score = -float("inf")
    best_state = None
    bad = 0
    max_mask_grad = 0.0

    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()

        progress = min(1.0, epoch / max(1, anneal_epochs))
        tau = 2.0 * (0.25 ** progress)
        warmup = masked and (epoch < mask_warmup)

        if not masked:
            logits, _ = model(x, ei_train, force_full=True, tau=tau)
            loss = F.cross_entropy(logits[tr], y[tr])
        else:
            aux = model(x, ei_train, force_full=warmup, tau=tau, return_aux=True)
            if warmup:
                loss = F.cross_entropy(aux["logits"][tr], y[tr])
            else:
                ramp = min(1.0, (epoch - mask_warmup + 1) / max(1, fair_ramp))
                cur_lam = dict(base_lambdas)
                for k in ("hsic", "dp", "eo", "cf_mixup", "exp_fair", "disj"):
                    cur_lam[k] = base_lambdas[k] * ramp
                loss, _ = compute_fair_xgnn_loss(
                    model, aux, ei_train, y, s, tr, prior_r=retention, lambdas=cur_lam
                )
                if lambda_nec > 0.0:
                    backbone_mods = [model.conv1, model.conv2, model.clf_task]
                    for mod in backbone_mods:
                        for param in mod.parameters():
                            param.requires_grad_(False)
                    lg_comp, _ = model(x, ei_train, mask_override=(1.0 - aux["m_c"]), tau=tau)
                    for mod in backbone_mods:
                        for param in mod.parameters():
                            param.requires_grad_(True)
                    ce_keep = F.cross_entropy(aux["logits"][tr].detach(), y[tr])
                    ce_comp = F.cross_entropy(lg_comp[tr], y[tr])
                    loss = loss + lambda_nec * ramp * F.relu(0.15 - (ce_comp - ce_keep))

                if stage == "M5" and lambda_robust > 0.0:
                    pert_ei = random_edge_perturb(ei_train, len(x), perturb_frac, seed * 10000 + epoch)
                    lg_pert, _ = model(x, pert_ei, tau=tau)
                    p_clean = aux["logits"][tr].detach().softmax(-1)
                    loss = loss + lambda_robust * F.kl_div(
                        F.log_softmax(lg_pert[tr], dim=-1), p_clean, reduction="batchmean"
                    )

        loss.backward()
        if masked and not warmup and model.mask_gen.edge_mlp[-1].weight.grad is not None:
            g_norm = float(model.mask_gen.edge_mlp[-1].weight.grad.norm().detach().item())
            max_mask_grad = max(max_mask_grad, g_norm)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()

        target_start = max(mask_warmup + fair_ramp, int(0.80 * anneal_epochs))
        min_ckpt_epoch = target_start if (masked and args.epochs > target_start + 15) else mask_warmup
        if warmup or (masked and epoch < min_ckpt_epoch):
            continue

        model.eval()
        with torch.no_grad():
            vl, _ = model(x, ei_val, force_full=not masked, tau=0.5)
            vmet = compute_metrics(vl, y, s, va, threshold=0.5)

        base_util = 0.5 * (vmet["auc"] + vmet["macro_f1"]) if np.isfinite(vmet["auc"]) else vmet["macro_f1"]
        if stage in ("M3", "M4", "M5"):
            score = base_util - val_fair_weight * (vmet["parity"] + vmet["equality"])
        else:
            score = base_util

        if score > best_score + 1e-6:
            best_score = score
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / f"{args.dataset}_{model_name}_seed{seed}.pt")

    with torch.no_grad():
        lg_val, _ = model(x, ei_val, force_full=not masked, tau=0.5)
        val_probs = lg_val.softmax(-1)[va, 1].cpu().numpy()
        val_y = y[va].cpu().numpy()
        threshold = select_safe_threshold(val_probs, val_y, train_base_rate, mode=thresh_mode)

        lg_test, _ = model(x, ei_full, force_full=not masked, tau=0.5)
        test_m = compute_metrics(lg_test, y, s, te, threshold)
        val_m = compute_metrics(lg_val, y, s, va, threshold)

        pert_val_ei = random_edge_perturb(ei_val, len(x), perturb_frac, seed + 1901)
        lg_pert_v, _ = model(x, pert_val_ei, force_full=not masked, tau=0.5)
        val_pred_drift = float(
            ((lg_val[va].softmax(-1)[:, 1] >= threshold) != (lg_pert_v[va].softmax(-1)[:, 1] >= threshold))
            .float().mean().item()
        )
        pert_test_ei = random_edge_perturb(ei_full, len(x), perturb_frac, seed + 2901)
        lg_pert_t, _ = model(x, pert_test_ei, force_full=not masked, tau=0.5)
        test_pred_drift = float(
            ((lg_test[te].softmax(-1)[:, 1] >= threshold) != (lg_pert_t[te].softmax(-1)[:, 1] >= threshold))
            .float().mean().item()
        )

    row = {
        "dataset": args.dataset,
        "backbone": backbone,
        "inductive": int(inductive),
        "model": model_name,
        "seed": seed,
        "validation_threshold": threshold,
        **test_m,
        "val_auc": val_m["auc"],
        "val_f1": val_m["f1"],
        "val_macro_f1": val_m["macro_f1"],
        "val_parity": val_m["parity"],
        "val_equality": val_m["equality"],
        "val_prediction_drift": val_pred_drift,
        "test_prediction_drift": test_pred_drift,
        "mask_grad_max": max_mask_grad if masked else float("nan"),
        "best_validation_score": float(best_score),
        "epochs_trained": epoch + 1,
        "retention_target": retention,
    }

    if masked:
        exp_stats = evaluate_explanation_and_exposure(
            model, frozen_ref, x, ei_full, y, s, va, te, threshold, retention=retention, seed=seed
        )
        row.update(exp_stats)
    else:
        row.update(
            {
                "fid_plus": float("nan"),
                "fid_minus": float("nan"),
                "val_fidelity_gain": float("nan"),
                "test_auc_fid_gain": float("nan"),
                "test_macro_f1_fid_gain": float("nan"),
                "random_mask_auc": float("nan"),
                "random_mask_f1": float("nan"),
                "mask_exposure_gap": float("nan"),
                "bias_dp_drop_on_m0": float("nan"),
                "rand_dp_drop_on_m0": float("nan"),
                "mask_mean": 1.0,
                "mask_score_std": float("nan"),
                "val_mask_std": float("nan"),
                "mask_entropy": float("nan"),
                "mask_lt_01": float("nan"),
                "mask_gt_09": float("nan"),
                "mask_overlap_cs": float("nan"),
                "degenerate_mask": 0,
            }
        )

    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dataset", choices=["bail", "credit", "german", "pokec_z", "pokec_n", "nba"], required=True)
    p.add_argument("--backbone", choices=["gcn", "sage", "gin"], default="gcn")
    p.add_argument("--inductive", action="store_true", help="Strict inductive split: hide val/test edges during training")
    p.add_argument("--output", default=None)
    p.add_argument(
        "--models",
        nargs="+",
        choices=["M0", "M1", "M2", "M3", "M4", "M5", "A0", "A1", "A2", "A3", "A4", "A5"],
        default=["M0", "M1", "M2", "M3", "M4", "M5"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=60)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--retention", type=float, default=0.5)
    p.add_argument("--mask-warmup", type=int, default=15)
    p.add_argument("--fair-ramp", type=int, default=35)
    p.add_argument("--anneal-epochs", type=int, default=100)
    p.add_argument("--lambda-hsic", type=float, default=1.5)
    p.add_argument("--lambda-dp", type=float, default=1.5)
    p.add_argument("--lambda-eo", type=float, default=1.5)
    p.add_argument("--lambda-cf", type=float, default=0.5)
    p.add_argument("--lambda-ib", type=float, default=0.15)
    p.add_argument("--lambda-disj", type=float, default=0.25)
    p.add_argument("--lambda-bias-exp", type=float, default=0.5)
    p.add_argument("--lambda-exp-fair", type=float, default=0.3)
    p.add_argument("--lambda-robust", type=float, default=0.25)
    p.add_argument("--lambda-nec", type=float, default=0.15)
    p.add_argument("--w2-weight", type=float, default=0.15)
    p.add_argument("--reweight-gamma", type=float, default=0.75)
    p.add_argument("--val-fair-weight", type=float, default=0.75)
    p.add_argument("--perturb-frac", type=float, default=0.02)
    p.add_argument("--thresh-mode", choices=["fixed", "safe_macro_f1"], default="fixed")
    p.add_argument("--max-dp", type=float, default=0.05)
    p.add_argument("--max-eo", type=float, default=0.05)
    p.add_argument("--max-auc-drop", type=float, default=0.03)
    p.add_argument("--max-prediction-drift", type=float, default=0.08)
    p.add_argument("--min-val-fidelity-gain", type=float, default=0.01)
    p.add_argument("--no-overwrite", action="store_true")
    args = p.parse_args()

    if not 0.0 < args.retention < 1.0:
        raise ValueError("--retention must be in (0, 1)")
    if args.epochs <= args.mask_warmup:
        raise ValueError("--epochs must exceed --mask-warmup")

    suffix = "_ind" if args.inductive else ""
    out_dir = Path(args.output or f"results_v52/{args.dataset}_{args.backbone}{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    args.output = str(out_dir)
    result_file = out_dir / "results.csv"
    if result_file.exists():
        if args.no_overwrite:
            raise FileExistsError(f"{result_file} already exists; choose a new --output directory")
        print(f"[INFO] Overwriting existing {result_file}", flush=True)
        result_file.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={device} | Dataset={args.dataset} | Backbone={args.backbone} | Inductive={args.inductive}", flush=True)

    for seed in args.seeds:
        seed_rows = []
        specific = Path(args.data_dir) / f"{args.dataset}_seed{seed}.npz"
        path = specific if specific.exists() else Path(args.data_dir) / f"{args.dataset}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        data = load_npz(path, device)

        for name in args.models:
            row = train_one(data, name, seed, args, device)
            seed_rows.append(row)
            exists = result_file.exists()
            with result_file.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(row)
            print(json.dumps(row, allow_nan=True), flush=True)

        uses_m = any(r["model"].startswith("M") for r in seed_rows)
        fb_rows = [dict(r, model=r["model"].replace("M", "A")) if uses_m else r for r in seed_rows]
        decision = choose_checkpoint(
            fb_rows,
            GateConfig(
                max_dp=args.max_dp,
                max_eo=args.max_eo,
                max_auc_drop=args.max_auc_drop,
                max_prediction_drift=args.max_prediction_drift,
                min_val_fidelity_gain=args.min_val_fidelity_gain,
            ),
        )
        if uses_m:
            if decision.get("selected_model"):
                decision["selected_model"] = decision["selected_model"].replace("A", "M")
            decision["candidate_failures"] = {
                k.replace("A", "M"): v for k, v in decision.get("candidate_failures", {}).items()
            }
        decision.update(dataset=args.dataset, backbone=args.backbone, inductive=args.inductive, seed=seed)
        (out_dir / f"fallback_seed{seed}.json").write_text(json.dumps(decision, indent=2, allow_nan=False))
        print("GLOBAL FALLBACK:", json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
