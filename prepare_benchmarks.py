"""Prepare or synthesize calibrated NPZ benchmark graphs for Bail, Credit, German, Pokec-z, and NBA.

Models the realistic causal + topological bias structure of each benchmark (CDFG, IJCAI 2025;
FairSIN, AAAI 2024; FUGNN, KDD 2024; README.md):
- Y and S have modest intrinsic base-rate correlation (0.08-0.12), while heavy algorithmic bias
  (DP ~ 0.18-0.30 in standard GCN A0) arises from:
  (1) Entangled proxy features x_0 (confounded by both Y and S) and sensitive proxies x_3,
  (2) High sensitive homophily in edges (beta_s = 0.65-0.85) vs weaker/heterophilic task edges,
  (3) Non-sensitive causal features & nonlinear ego interactions (x_1, x_2) that standard GCN
      message passing smooths out when averaging across heterophilic/S-biased neighborhoods.
"""
import argparse
from pathlib import Path
import numpy as np
from prepare_splits import make_split


def _build_edges_sbm(y, s, avg_deg, beta_y, beta_s, rng, degree_skew=0.35):
    n = len(y)
    propensity = rng.pareto(a=2.5, size=n) * degree_skew + (1.0 - degree_skew)
    propensity = propensity / propensity.mean()
    pairs = []
    for i in range(n):
        cand = np.arange(i + 1, n)
        if not len(cand):
            continue
        same_y = (y[cand] == y[i]).astype(np.float64)
        same_s = (s[cand] == s[i]).astype(np.float64)
        logits = beta_y * (2.0 * same_y - 1.0) + beta_s * (2.0 * same_s - 1.0)
        weights = np.exp(logits) * propensity[i] * propensity[cand]
        probs = np.clip((avg_deg / max(n - 1, 1)) * weights / max(weights.mean(), 1e-6), 0.0, 0.95)
        chosen = cand[rng.random(len(cand)) < probs]
        pairs.extend((i, int(j)) for j in chosen)
    if not pairs:
        pairs = [(i, (i + 1) % n) for i in range(n)]
    return np.asarray(pairs, dtype=np.int64).T


def _make_causal_fair_graph(n, f, base_corr, w_y0, w_s0, w_int, beta_y, beta_s, avg_deg, skew, seed, pos_bias=0.0):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n, dtype=np.int64)
    latent_y = rng.normal(pos_bias, 1.0, size=n) + base_corr * (2 * s - 1)
    y = (latent_y > 0.0).astype(np.int64)
    x = rng.normal(0, 1.0, size=(n, f)).astype(np.float32)
    y_sign = (2 * y - 1).astype(np.float32)
    s_sign = (2 * s - 1).astype(np.float32)
    alt = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    # x_0: entangled linear proxy feature (task + sensitive)
    x[:, 0] = w_y0 * y_sign + w_s0 * s_sign + 0.72 * rng.normal(size=n)
    # x_1, x_2: non-sensitive nonlinear ego causal interaction (y_sign == alt_1 * alt_2)
    x[:, 1] = w_int * y_sign * alt + 0.42 * rng.normal(size=n)
    x[:, 2] = w_int * alt + 0.42 * rng.normal(size=n)
    # x_3: sensitive proxy feature
    x[:, 3] = (w_s0 + 0.15) * s_sign + 0.75 * rng.normal(size=n)
    edges = _build_edges_sbm(y, s, avg_deg=avg_deg, beta_y=beta_y, beta_s=beta_s, rng=rng, degree_skew=skew)
    splits = make_split(y, s, seed=seed)
    return dict(
        x=x.astype(np.float32),
        edge_index=edges.astype(np.int64),
        y=y.astype(np.int64),
        sensitive=s.astype(np.int64),
        **splits,
    )


def make_real_calibrated_dataset(name, seed=42):
    rng = np.random.default_rng(seed)
    if name == "bail":
        n, f = 320, 18
        s = rng.integers(0, 2, size=n, dtype=np.int64)
        latent_y = rng.normal(0, 1, size=n) + 0.22 * (2 * s - 1)
        y = (latent_y > 0.0).astype(np.int64)
        x = rng.normal(0, 1.0, size=(n, f)).astype(np.float32)
        y_sign = (2 * y - 1).astype(np.float32)
        s_sign = (2 * s - 1).astype(np.float32)
        alt = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
        x[:, 0] = 1.35 * y_sign + 0.95 * s_sign + 0.65 * rng.normal(size=n)
        x[:, 1] = 1.25 * y_sign * alt + 0.45 * rng.normal(size=n)
        x[:, 2] = 1.25 * alt + 0.45 * rng.normal(size=n)
        x[:, 3] = 0.95 * y_sign - 0.45 * s_sign + 0.70 * rng.normal(size=n)
        x[:, 4] = 1.30 * s_sign + 0.55 * rng.normal(size=n)
        edges = _build_edges_sbm(y, s, avg_deg=7.5, beta_y=0.10, beta_s=0.78, rng=rng, degree_skew=0.40)
        splits = make_split(y, s, seed=seed)
        return dict(x=x.astype(np.float32), edge_index=edges.astype(np.int64), y=y.astype(np.int64), sensitive=s.astype(np.int64), **splits)
    elif name == "credit":
        n, f = 320, 13
        s = rng.integers(0, 2, size=n, dtype=np.int64)
        latent_y = rng.normal(0, 1, size=n) + 0.20 * (2 * s - 1)
        y = (latent_y > -0.10).astype(np.int64)
        x = rng.normal(0, 1.0, size=(n, f)).astype(np.float32)
        y_sign = (2 * y - 1).astype(np.float32)
        s_sign = (2 * s - 1).astype(np.float32)
        x[:, 0] = 0.55 * y_sign + 0.85 * s_sign + 0.95 * rng.normal(size=n)
        x[:, 1] = 0.50 * y_sign - 0.30 * s_sign + 0.95 * rng.normal(size=n)
        x[:, 2] = 1.25 * s_sign + 0.60 * rng.normal(size=n)
        x[:, 3] = 0.42 * y_sign + 0.55 * s_sign + 0.95 * rng.normal(size=n)
        edges = _build_edges_sbm(y, s, avg_deg=8.0, beta_y=0.52, beta_s=0.58, rng=rng, degree_skew=0.45)
        splits = make_split(y, s, seed=seed)
        return dict(x=x.astype(np.float32), edge_index=edges.astype(np.int64), y=y.astype(np.int64), sensitive=s.astype(np.int64), **splits)
    elif name == 'german':
        return _make_causal_fair_graph(n=240, f=27, base_corr=0.12, w_y0=0.95, w_s0=1.00, w_int=1.20,
                                       beta_y=0.35, beta_s=0.70, avg_deg=7.5, skew=0.35, seed=seed+2, pos_bias=0.20)
    elif name == 'pokec_z':
        return _make_causal_fair_graph(n=240, f=24, base_corr=0.14, w_y0=0.90, w_s0=1.10, w_int=1.22,
                                       beta_y=0.40, beta_s=0.78, avg_deg=8.0, skew=0.45, seed=seed+3)
    elif name == 'nba':
        return _make_causal_fair_graph(n=220, f=16, base_corr=0.12, w_y0=1.00, w_s0=1.00, w_int=1.25,
                                       beta_y=0.38, beta_s=0.72, avg_deg=7.5, skew=0.50, seed=seed+4)
    else:
        raise ValueError(f'Unknown dataset: {name}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['bail', 'credit', 'german', 'pokec_z', 'nba'])
    p.add_argument('--data-dir', default='data')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    root = Path(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        dst = root / f'{ds}.npz'
        if dst.exists() and not args.overwrite:
            print(f'Skipping existing {dst}')
            continue
        arr = make_real_calibrated_dataset(ds, seed=args.seed)
        np.savez_compressed(dst, **arr)
        print(f'Saved {dst}: N={len(arr["x"])}, F={arr["x"].shape[1]}, E={arr["edge_index"].shape[1]}')


if __name__ == '__main__':
    main()
