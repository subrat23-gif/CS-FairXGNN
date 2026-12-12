"""run_step4_experiments.py: Controlled Validation, Sensitivity & Qualitative Subgraph Figures (Step 4).

Modes:
  1. angular   : Controlled synthetic angular sweep over theta in {0, 15, 30, 45, 60, 90} deg
                 comparing M0 (Vanilla), M1 (GSAT), and M4 (CS-FairXGNN v5.2) on AUC, DP,
                 and sensitive embedding drift ||Delta Z_c||.
  2. retention : Retention budget sensitivity sweep over r in {0.2, 0.3, 0.5, 0.7} on real graphs.
  3. ego_viz   : Qualitative 2-hop ego-subgraph visualization from a trained M4 checkpoint,
                 coloring M_causal (blue) vs M_bias (red dashed) vs suppressed (gray).
"""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cs_fairxgnn import CS_FairXGNNv5
from train import load_npz, undirected_edges, train_one

try:
    from src.synthetic import make_graph
    from src.subspaces import basis, angles
except ImportError:
    from synthetic import make_graph
    from subspaces import basis, angles


def _compute_rep_geometry(model: CS_FairXGNNv5, x: torch.Tensor, edges: torch.Tensor,
                          y: torch.Tensor, s: torch.Tensor, train_idx: torch.Tensor,
                          n_samples: int = 64, seed: int = 0) -> tuple[float, float, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tr_np = train_idx.detach().cpu().numpy()
    chosen = torch.as_tensor(
        rng.choice(tr_np, size=min(n_samples, len(tr_np)), replace=False),
        dtype=torch.long, device=x.device,
    )
    with torch.no_grad():
        aux = model(x, edges, force_full=not model.masked, tau=0.5, return_aux=True)
        z_c_base = aux["z_c"].detach()

    z_req = z_c_base.clone().requires_grad_(True)
    losses = F.cross_entropy(model.clf_task(z_req[chosen]), y[chosen], reduction="none")
    T = torch.autograd.grad(losses.sum(), z_req)[0][chosen].detach().cpu().numpy().astype(np.float64)

    clf_s = LogisticRegression(max_iter=1000).fit(x[train_idx].cpu().numpy(), s[train_idx].cpu().numpy())
    d_s = torch.tensor(clf_s.coef_.reshape(-1), dtype=x.dtype, device=x.device)
    d_s = d_s / d_s.norm().clamp_min(1e-8)

    with torch.no_grad():
        z_orig = z_c_base[chosen]
        drifts = []
        for k, idx_i in enumerate(chosen.tolist()):
            xp = x.clone()
            xp[idx_i] = xp[idx_i] + 0.5 * d_s
            zp = model(xp, edges, force_full=not model.masked, tau=0.5, return_aux=True)["z_c"][idx_i]
            drifts.append((zp - z_orig[k]).cpu().numpy())
        A = np.asarray(drifts, dtype=np.float64)

    drift_norm = float(np.linalg.norm(A, axis=1).mean())
    ua, _ = basis(A, variance=0.95, max_rank=6)
    ut, _ = basis(T, variance=0.95, max_rank=6)
    ang_deg, overlap = angles(ua, ut)
    min_ang = float(ang_deg[0]) if len(ang_deg) else float("nan")
    return min_ang, float(overlap), drift_norm


def _load_ckpt_auto(ckpt_path: Path, nfeatures: int, hidden: int, dropout: float, device: torch.device):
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
    return model, backbone


def run_angular_sweep(args, device):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "angular_sweep.csv"
    if csv_path.exists():
        csv_path.unlink()

    models_eval = ["M0", "M1", "M4"]
    rows = []

    for angle in args.angles:
        for seed in args.seeds:
            g = make_graph(
                n=args.synth_nodes, degree=8, angle=angle, seed=seed,
                correlation=args.synth_corr, signal=1.4,
            )
            x = torch.as_tensor(g["x"], dtype=torch.float32, device=device)
            ei = torch.as_tensor(g["edge_index"], dtype=torch.long, device=device)
            y = torch.as_tensor(g["y"], dtype=torch.long, device=device)
            s = torch.as_tensor(g["sensitive"], dtype=torch.long, device=device)
            idx = {k: torch.as_tensor(g[k], dtype=torch.long, device=device) for k in ("train_idx", "val_idx", "test_idx")}
            data = (x, ei, y, s, idx)

            ckpt_dir = out_dir / "ckpts" / f"angle_{int(angle)}"
            targs = SimpleNamespace(
                dataset=f"synth_a{int(angle)}",
                backbone=args.backbone,
                inductive=False,
                output=str(ckpt_dir),
                hidden=args.hidden,
                dropout=args.dropout,
                lr=args.lr,
                weight_decay=args.weight_decay,
                epochs=args.epochs,
                patience=args.patience,
                retention=0.5,
                mask_warmup=10,
                fair_ramp=25,
                anneal_epochs=min(80, args.epochs),
                lambda_hsic=2.0,
                lambda_dp=2.5,
                lambda_eo=2.0,
                lambda_cf=0.5,
                lambda_ib=0.15,
                lambda_disj=0.40,
                lambda_bias_exp=0.5,
                lambda_exp_fair=0.3,
                lambda_robust=0.25,
                lambda_nec=0.15,
                w2_weight=0.15,
                reweight_gamma=0.5,
                val_fair_weight=1.0,
                perturb_frac=0.02,
                thresh_mode="fixed",
            )

            ei_u = undirected_edges(ei, len(x))
            for mname in models_eval:
                res = train_one(data, mname, seed, targs, device)
                ckpt_p = ckpt_dir / f"{targs.dataset}_{mname}_seed{seed}.pt"
                mdl, _ = _load_ckpt_auto(ckpt_p, x.size(1), args.hidden, args.dropout, device)
                min_ang, overlap, sens_drift = _compute_rep_geometry(
                    mdl, x, ei_u, y, s, idx["train_idx"], n_samples=48, seed=seed
                )
                rec = {
                    "angle": float(angle),
                    "seed": seed,
                    "model": mname,
                    "auc": res["auc"],
                    "macro_f1": res["macro_f1"],
                    "parity": res["parity"],
                    "equality": res["equality"],
                    "mask_exposure_gap": res["mask_exposure_gap"],
                    "bias_dp_drop_on_m0": res["bias_dp_drop_on_m0"],
                    "rep_min_angle_deg": min_ang,
                    "rep_overlap": overlap,
                    "sens_drift_norm": sens_drift,
                }
                rows.append(rec)
                exists = csv_path.exists()
                with csv_path.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                    if not exists:
                        w.writeheader()
                    w.writerow(rec)
                print(json.dumps(rec, allow_nan=True), flush=True)

    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180)
    styles = {
        "M0": ("Vanilla GNN (M0)", "#555555", "o", "--"),
        "M1": ("GSAT Only (M1)", "#1f77b4", "s", "-."),
        "M4": ("CS-FairXGNN (M4)", "#d62728", "^", "-"),
    }
    panels = [
        (axes[0], "parity", 100.0, "Demographic Parity ΔDP (%) ↓", "(a) Bias vs. Task–Sensitive Angle"),
        (axes[1], "auc", 100.0, "Test ROC-AUC (%) ↑", "(b) Utility Preservation"),
        (axes[2], "sens_drift_norm", 1.0, "Sensitive Drift ||ΔZ_c|| ↓", "(c) Causal Embedding Invariance"),
    ]
    for ax, col, scale, ylabel, title in panels:
        for mname, (lbl, color, mk, ls) in styles.items():
            sub = df[df["model"] == mname].groupby("angle")[col].agg(["mean", "std"]).fillna(0.0).reset_index()
            ax.plot(sub["angle"], sub["mean"] * scale, label=lbl, color=color, marker=mk, ls=ls, lw=2.0, ms=6.5)
            ax.fill_between(
                sub["angle"],
                (sub["mean"] - sub["std"]) * scale,
                (sub["mean"] + sub["std"]) * scale,
                color=color, alpha=0.14,
            )
        ax.set_xlabel("Planted Task–Sensitive Angle θ (degrees)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(args.angles)
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8.5, framealpha=0.9)

    fig.suptitle(
        f"Controlled Synthetic Subspace Alignment Sweep (Backbone: {args.backbone.upper()}, {len(args.seeds)} Seeds)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "fig_angular_sweep.png", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / "fig_angular_sweep.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {csv_path} and fig_angular_sweep.{{png,pdf}}", flush=True)


def run_retention_sweep(args, device):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"retention_sweep_{args.dataset}_{args.backbone}.csv"
    if csv_path.exists():
        csv_path.unlink()

    data = load_npz(Path(args.data_dir) / f"{args.dataset}.npz", device)
    rows = []

    for r in args.retentions:
        for seed in args.seeds:
            ckpt_dir = out_dir / "ckpts_ret" / f"{args.dataset}_{args.backbone}_r{int(r*100)}"
            targs = SimpleNamespace(
                dataset=args.dataset,
                backbone=args.backbone,
                inductive=False,
                output=str(ckpt_dir),
                hidden=args.hidden,
                dropout=args.dropout,
                lr=args.lr,
                weight_decay=args.weight_decay,
                epochs=args.epochs,
                patience=args.patience,
                retention=r,
                mask_warmup=15,
                fair_ramp=35,
                anneal_epochs=min(100, args.epochs),
                lambda_hsic=args.lambda_hsic,
                lambda_dp=args.lambda_dp,
                lambda_eo=args.lambda_eo,
                lambda_cf=0.5,
                lambda_ib=0.20,
                lambda_disj=0.40,
                lambda_bias_exp=0.5,
                lambda_exp_fair=0.3,
                lambda_robust=0.25,
                lambda_nec=0.15,
                w2_weight=0.15,
                reweight_gamma=0.5,
                val_fair_weight=args.val_fair_weight,
                perturb_frac=0.02,
                thresh_mode="fixed",
            )
            train_one(data, "M0", seed, targs, device)
            res = train_one(data, "M4", seed, targs, device)
            rec = {
                "dataset": args.dataset,
                "backbone": args.backbone,
                "retention": float(r),
                "seed": seed,
                "auc": res["auc"],
                "macro_f1": res["macro_f1"],
                "parity": res["parity"],
                "equality": res["equality"],
                "fid_plus": res["fid_plus"],
                "fid_minus": res["fid_minus"],
                "test_auc_fid_gain": res["test_auc_fid_gain"],
                "mask_exposure_gap": res["mask_exposure_gap"],
                "bias_dp_drop_on_m0": res["bias_dp_drop_on_m0"],
                "mask_mean": res["mask_mean"],
            }
            rows.append(rec)
            exists = csv_path.exists()
            with csv_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(rec)
            print(json.dumps(rec, allow_nan=True), flush=True)

    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=180)

    num_cols = ["auc", "macro_f1", "parity", "equality", "fid_plus", "fid_minus",
                "test_auc_fid_gain", "mask_exposure_gap", "bias_dp_drop_on_m0", "mask_mean"]
    agg = df.groupby("retention")[num_cols].agg(["mean", "std"]).fillna(0.0).reset_index()
    rs = agg["retention"].to_numpy()
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    l1 = ax0.errorbar(rs, agg[("auc", "mean")] * 100, yerr=agg[("auc", "std")] * 100,
                      color="#1f77b4", marker="o", lw=2.0, capsize=3, label="Test ROC-AUC (%) ↑")
    l2 = ax0_r.errorbar(rs, agg[("parity", "mean")] * 100, yerr=agg[("parity", "std")] * 100,
                        color="#d62728", marker="s", ls="--", lw=2.0, capsize=3, label="Test ΔDP (%) ↓")
    l3 = ax0_r.errorbar(rs, agg[("equality", "mean")] * 100, yerr=agg[("equality", "std")] * 100,
                        color="#ff7f0e", marker="^", ls=":", lw=2.0, capsize=3, label="Test ΔEO (%) ↓")
    ax0.set_xlabel("Target Retention Budget r (Sparsity = 1 - r)", fontsize=10)
    ax0.set_ylabel("Test ROC-AUC (%)", color="#1f77b4", fontsize=10)
    ax0_r.set_ylabel("Fairness Disparity (%)", color="#d62728", fontsize=10)
    ax0.set_title(f"(a) Utility–Fairness Stability ({args.dataset.upper()})", fontsize=11, fontweight="bold")
    ax0.set_xticks(args.retentions)
    ax0.grid(True, ls=":", alpha=0.5)
    lines = [l1, l2, l3]
    ax0.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=8.5, framealpha=0.9)

    ax1 = axes[1]
    ax1.errorbar(rs, agg[("fid_plus", "mean")], yerr=agg[("fid_plus", "std")],
                 color="#2ca02c", marker="D", lw=2.0, capsize=3, label="Fidelity+ (Necessity) ↑")
    ax1.errorbar(rs, agg[("test_auc_fid_gain", "mean")], yerr=agg[("test_auc_fid_gain", "std")],
                 color="#9467bd", marker="o", ls="--", lw=2.0, capsize=3, label="AUC Gain vs. Random Mask ↑")
    ax1.errorbar(rs, agg[("mask_exposure_gap", "mean")], yerr=agg[("mask_exposure_gap", "std")],
                 color="#8c564b", marker="x", ls=":", lw=2.0, capsize=3, label="Procedural Exp. Gap ↓")
    ax1.axhline(0.0, color="#666666", lw=0.9, ls="--")
    ax1.set_xlabel("Target Retention Budget r", fontsize=10)
    ax1.set_ylabel("Explanation Metric", fontsize=10)
    ax1.set_title(f"(b) Explanation Fidelity vs. Sparsity ({args.dataset.upper()})", fontsize=11, fontweight="bold")
    ax1.set_xticks(args.retentions)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_dir / f"fig_retention_{args.dataset}_{args.backbone}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / f"fig_retention_{args.dataset}_{args.backbone}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {csv_path} and fig_retention_{args.dataset}_{args.backbone}.{{png,pdf}}", flush=True)


def _spring_layout_2d(num_nodes: int, edge_pairs: list[tuple[int, int]], center_idx: int = 0,
                      iters: int = 150, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = rng.normal(0.0, 0.4, size=(num_nodes, 2))
    pos[center_idx] = [0.0, 0.0]
    if num_nodes <= 1:
        return pos
    k = math.sqrt(4.0 / num_nodes)
    temp = 0.5
    for _ in range(iters):
        disp = np.zeros_like(pos)
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=-1).clip(min=1e-3)
        rep = (k * k) / (dist * dist)
        np.fill_diagonal(rep, 0.0)
        disp += (diff * rep[:, :, None]).sum(axis=1)
        for u, v in edge_pairs:
            d = pos[u] - pos[v]
            dist_uv = max(float(np.linalg.norm(d)), 1e-3)
            force = (dist_uv / k) * d
            disp[u] -= force
            disp[v] += force
        disp -= 0.15 * pos
        norms = np.linalg.norm(disp, axis=1, keepdims=True).clip(min=1e-6)
        pos += (disp / norms) * np.minimum(norms, temp)
        pos[center_idx] = [0.0, 0.0]
        temp *= 0.97
    max_r = max(float(np.linalg.norm(pos, axis=1).max()), 1e-3)
    return pos / max_r


@torch.no_grad()
def run_ego_visualization(args, device):
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for --mode ego_viz")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, ei_raw, y, s, idx = load_npz(Path(args.data_dir) / f"{args.dataset}.npz", device)
    ei = undirected_edges(ei_raw, len(x))
    model, backbone = _load_ckpt_auto(Path(args.checkpoint), x.size(1), args.hidden, args.dropout, device)
    _, _, p_c, p_s = model.get_dual_masks(x, ei, tau=0.5)
    logits, _ = model(x, ei, tau=0.5)
    probs = logits.softmax(-1)[:, 1].cpu().numpy()

    u_np = ei[0].cpu().numpy()
    v_np = ei[1].cpu().numpy()
    pc_np = p_c.cpu().numpy()
    ps_np = p_s.cpu().numpy()
    y_np = y.cpu().numpy()
    s_np = s.cpu().numpy()
    te_np = idx["test_idx"].cpu().numpy()

    adj = [[] for _ in range(len(x))]
    for e_id, (u, v) in enumerate(zip(u_np, v_np)):
        adj[u].append((v, e_id))
        adj[v].append((u, e_id))

    if args.node_id is not None:
        ego = int(args.node_id)
    else:
        best_ego, best_score = int(te_np[0]), -1.0
        for nid in te_np:
            nbrs = adj[nid]
            deg = len(nbrs)
            if deg < 4 or deg > 40:
                continue
            e_ids = [eid for _, eid in nbrs]
            n_causal = int((pc_np[e_ids] > 0.65).sum())
            n_bias = int((ps_np[e_ids] > 0.65).sum())
            correct = int((probs[nid] >= 0.5) == y_np[nid])
            sc = correct * 2.0 + min(n_causal, 6) + min(n_bias, 6) - 0.05 * abs(deg - 10)
            if sc > best_score:
                best_score, best_ego = sc, int(nid)
        ego = best_ego

    hop1_edges = sorted(adj[ego], key=lambda t: max(pc_np[t[1]], ps_np[t[1]]), reverse=True)[:10]
    sub_nodes = {ego}
    for nb, _ in hop1_edges:
        sub_nodes.add(nb)
        hop2 = sorted(adj[nb], key=lambda t: max(pc_np[t[1]], ps_np[t[1]]), reverse=True)[:3]
        for nb2, _ in hop2:
            if len(sub_nodes) < args.max_viz_nodes:
                sub_nodes.add(nb2)

    node_list = [ego] + sorted(sub_nodes - {ego})
    g2l = {nid: i for i, nid in enumerate(node_list)}

    sub_edges = []
    seen = set()
    for nid in node_list:
        for nb, eid in adj[nid]:
            if nb in g2l:
                key = (min(nid, nb), max(nid, nb))
                if key not in seen:
                    seen.add(key)
                    sub_edges.append((g2l[nid], g2l[nb], eid))

    pos = _spring_layout_2d(len(node_list), [(a, b) for a, b, _ in sub_edges], center_idx=0, seed=42)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=180)
    for a, b, eid in sub_edges:
        c_val, s_val = float(pc_np[eid]), float(ps_np[eid])
        xa, ya = pos[a]
        xb, yb = pos[b]
        if c_val >= 0.55 and c_val >= s_val:
            ax.plot([xa, xb], [ya, yb], color="#1565c0", lw=1.2 + 2.6 * c_val, alpha=0.88, zorder=2)
        elif s_val >= 0.55 and s_val > c_val:
            ax.plot([xa, xb], [ya, yb], color="#c62828", ls="--", lw=1.2 + 2.6 * s_val, alpha=0.88, zorder=2)
        else:
            ax.plot([xa, xb], [ya, yb], color="#bdbdbd", ls=":", lw=0.9, alpha=0.55, zorder=1)

    for local_i, nid in enumerate(node_list):
        xn, yn = pos[local_i]
        fill = "#2e7d32" if y_np[nid] == 1 else ("#f57c00" if y_np[nid] == 0 else "#9e9e9e")
        marker = "o" if s_np[nid] == 0 else "s"
        size = 340 if local_i == 0 else 155
        edge_col = "#000000" if local_i == 0 else "#222222"
        lw = 2.6 if local_i == 0 else 1.2
        ax.scatter(xn, yn, s=size, c=fill, marker=marker, edgecolors=edge_col, linewidths=lw, zorder=4)
        if local_i == 0:
            ax.annotate(f"Ego #{nid}\n(y={y_np[nid]}, s={s_np[nid]}, p̂={probs[nid]:.2f})",
                        (xn, yn), textcoords="offset points", xytext=(10, 10),
                        fontsize=8.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#333333", alpha=0.9), zorder=5)

    legend_elems = [
        Line2D([0], [0], color="#1565c0", lw=3.0, label="Causal Fair Edge (M_causal ≥ 0.55)"),
        Line2D([0], [0], color="#c62828", lw=3.0, ls="--", label="Exposed Bias Edge (M_bias ≥ 0.55)"),
        Line2D([0], [0], color="#bdbdbd", lw=1.2, ls=":", label="Suppressed Edge"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32", markeredgecolor="#222", ms=8, label="Label y=1, Group s=0"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#f57c00", markeredgecolor="#222", ms=8, label="Label y=0, Group s=1"),
    ]
    ax.legend(handles=legend_elems, loc="lower left", fontsize=8.0, framealpha=0.92)
    ax.set_title(
        f"2-Hop Dual-Mask Explanation ({args.dataset.upper()} | {backbone.upper()} M4 | Ego Node {ego})",
        fontsize=11.5, fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    stem = f"fig_ego_subgraph_{args.dataset}_{backbone}_node{ego}"
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_dir / stem}.{{png,pdf}} (nodes={len(node_list)}, edges={len(sub_edges)})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["angular", "retention", "ego_viz"], required=True)
    p.add_argument("--data-dir", default="/nas/vivek2/subrat/rai/data")
    p.add_argument("--dataset", choices=["bail", "credit", "german", "pokec_z", "pokec_n"], default="bail")
    p.add_argument("--backbone", choices=["gcn", "sage", "gin"], default="gcn")
    p.add_argument("--checkpoint", default=None, help="M4 checkpoint path for --mode ego_viz")
    p.add_argument("--node-id", type=int, default=None, help="Optional ego node id for --mode ego_viz")
    p.add_argument("--max-viz-nodes", type=int, default=26)
    p.add_argument("--angles", type=float, nargs="+", default=[0, 15, 30, 45, 60, 90])
    p.add_argument("--retentions", type=float, nargs="+", default=[0.2, 0.3, 0.5, 0.7])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--synth-nodes", type=int, default=360)
    p.add_argument("--synth-corr", type=float, default=0.35)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--lambda-hsic", type=float, default=2.0)
    p.add_argument("--lambda-dp", type=float, default=2.2)
    p.add_argument("--lambda-eo", type=float, default=1.5)
    p.add_argument("--val-fair-weight", type=float, default=0.9)
    p.add_argument("--output", default="results_step4")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Step 4 mode={args.mode} | device={device}", flush=True)
    if args.mode == "angular":
        run_angular_sweep(args, device)
    elif args.mode == "retention":
        run_retention_sweep(args, device)
    elif args.mode == "ego_viz":
        run_ego_visualization(args, device)


if __name__ == "__main__":
    main()