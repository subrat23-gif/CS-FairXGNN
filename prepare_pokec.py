"""prepare_pokec.py: Convert canonical FairGNN Pokec-z and Pokec-n social graphs into NPZ.

Canonical source (Dai & Wang, WSDM 2021; used by FairSAD, FairGB, FairVGNN, FairSIN):
  - pokec_z: region_job.csv + region_job_relationship.txt  (N = 67,796)
  - pokec_n: region_job_2.csv + region_job_2_relationship.txt (N = 66,569)

Download raw files once from FairGNN (https://github.com/EnyanDai/FairGNN/tree/main/dataset/pokec)
or let this script fetch them via --download, then generate standardized NPZ files with:
  - Unlabeled nodes retained in the graph with y = -1 (message passing uses full social topology)
  - Binary target y in {0, 1} on labeled nodes (I_am_working_in_field == 0 -> 0; > 0 -> 1)
  - Binary sensitive attribute s = region in {0, 1} (dropped from X by default to prevent trivial leakage)
  - Standard 50/25/25 stratified train/val/test split over labeled nodes (zero overlap)
  - Train-only z-score feature standardization (zero distribution leakage from val/test)
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FAIRGNN_RAW_BASE = "https://raw.githubusercontent.com/EnyanDai/FairGNN/main/dataset/pokec"
DATASET_FILES = {
    "pokec_z": ("region_job.csv", "region_job_relationship.txt"),
    "pokec_n": ("region_job_2.csv", "region_job_2_relationship.txt"),
}


def download_if_needed(raw_dir: Path, dataset: str):
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_name, edge_name = DATASET_FILES[dataset]
    for fname in (csv_name, edge_name):
        dst = raw_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[INFO] Found existing {dst}")
            continue
        url = f"{FAIRGNN_RAW_BASE}/{fname}"
        print(f"[INFO] Downloading {url} -> {dst} ...")
        urllib.request.urlretrieve(url, dst)


def build_pokec_npz(raw_dir: Path, out_dir: Path, dataset: str, seed: int = 42,
                    drop_sens_from_x: bool = True, train_ratio: float = 0.50):
    csv_name, edge_name = DATASET_FILES[dataset]
    csv_path = raw_dir / csv_name
    edge_path = raw_dir / edge_name
    if not csv_path.exists() or not edge_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path} or {edge_path}. Pass --download or place FairGNN pokec files in {raw_dir}."
        )

    df = pd.read_csv(csv_path)
    user_ids = df["user_id"].to_numpy(dtype=np.int64)
    id_to_idx = {int(uid): i for i, uid in enumerate(user_ids)}
    n = len(df)

    # Target: I_am_working_in_field (<0: unlabeled -> -1; 0 -> 0; >=1 -> 1)
    raw_y = df["I_am_working_in_field"].to_numpy(dtype=np.int64)
    y = np.full(n, -1, dtype=np.int64)
    y[raw_y == 0] = 0
    y[raw_y > 0] = 1

    # Sensitive attribute: region (binary {0, 1})
    raw_s = df["region"].to_numpy(dtype=np.int64)
    uniq_s = sorted(np.unique(raw_s[raw_s >= 0]).tolist())
    if len(uniq_s) != 2:
        raise ValueError(f"Expected 2 binary region values, got {uniq_s}")
    s = np.full(n, -1, dtype=np.int64)
    s[raw_s == uniq_s[0]] = 0
    s[raw_s == uniq_s[1]] = 1

    # Feature columns: exclude user_id, target, and (by default) sensitive attribute region
    drop_cols = {"user_id", "I_am_working_in_field"}
    if drop_sens_from_x:
        drop_cols.add("region")
    feat_cols = [c for c in df.columns if c not in drop_cols]
    x_raw = df[feat_cols].to_numpy(dtype=np.float32)
    x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Read undirected edges & map user_id -> contiguous [0, N-1]
    edges_raw = np.loadtxt(edge_path, dtype=np.int64)
    u_list, v_list = [], []
    for u_id, v_id in edges_raw:
        ui = id_to_idx.get(int(u_id), -1)
        vi = id_to_idx.get(int(v_id), -1)
        if ui >= 0 and vi >= 0 and ui != vi:
            lo, hi = (ui, vi) if ui < vi else (vi, ui)
            u_list.append(lo)
            v_list.append(hi)
    pairs = np.unique(np.stack([np.asarray(u_list, dtype=np.int64), np.asarray(v_list, dtype=np.int64)], axis=1), axis=0)
    edge_index = pairs.T.astype(np.int64)

    # Stratified 50/25/25 split strictly over nodes with valid binary y and s
    labeled_idx = np.where((y >= 0) & (s >= 0))[0]
    joint = 2 * y[labeled_idx] + s[labeled_idx]
    tr, rest = train_test_split(labeled_idx, train_size=train_ratio, random_state=seed, stratify=joint)
    va, te = train_test_split(rest, test_size=0.50, random_state=seed, stratify=2 * y[rest] + s[rest])
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)

    # Fit z-score standardization strictly on train_idx (zero val/test feature leakage)
    mu = x_raw[tr].mean(axis=0, keepdims=True)
    sd = x_raw[tr].std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    x = np.clip((x_raw - mu) / sd, -10.0, 10.0).astype(np.float32)

    # Edge sensitive & label homophily diagnostics
    u, v = edge_index
    valid_s = (s[u] >= 0) & (s[v] >= 0)
    s_hom = float(np.mean(s[u[valid_s]] == s[v[valid_s]]))
    valid_y = (y[u] >= 0) & (y[v] >= 0)
    y_hom = float(np.mean(y[u[valid_y]] == y[v[valid_y]])) if valid_y.any() else float("nan")

    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{dataset}.npz"
    np.savez_compressed(
        dst,
        x=x,
        edge_index=edge_index,
        y=y,
        sensitive=s,
        train_idx=tr,
        val_idx=va,
        test_idx=te,
    )
    print(f"[OK] Saved {dst}")
    print(f"     N={n}, F={x.shape[1]}, Undirected E={edge_index.shape[1]}, Labeled={len(labeled_idx)}")
    print(f"     Splits: train={len(tr)}, val={len(va)}, test={len(te)} | PosRate(tr)={y[tr].mean():.3f}")
    print(f"     Homophily: S-hom={s_hom:.4f}, Y-hom(labeled edges)={y_hom:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", choices=["pokec_z", "pokec_n"], default=["pokec_z", "pokec_n"])
    p.add_argument("--raw-dir", default="/nas/vivek2/subrat/rai/data/pokec_raw")
    p.add_argument("--out-dir", default="/nas/vivek2/subrat/rai/data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.50)
    p.add_argument("--keep-sens-in-x", action="store_true", help="Keep region column inside X (default drops it)")
    p.add_argument("--download", action="store_true", help="Download raw FairGNN Pokec files from GitHub")
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    for ds in args.datasets:
        if args.download:
            download_if_needed(raw_dir, ds)
        build_pokec_npz(
            raw_dir, out_dir, ds, seed=args.seed,
            drop_sens_from_x=not args.keep_sens_in_x,
            train_ratio=args.train_ratio,
        )


if __name__ == "__main__":
    main()
