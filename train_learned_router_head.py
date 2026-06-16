import argparse
import json
import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from router_head_utils import ROUTER_HEAD_FEATURES, build_feature_frame


def _load_trace(path: str, exclude_datasets: List[str]) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty trace: {path}")
    excluded = {x.strip().lower() for x in exclude_datasets if x.strip()}
    if excluded and "dataset" in df.columns:
        ds = df["dataset"].astype(str).str.lower().str.strip()
        df = df[~ds.isin(excluded)].copy()
    df["source_trace"] = path
    return df.reset_index(drop=True)


def _build_label(df: pd.DataFrame) -> pd.Series:
    return (
        (pd.to_numeric(df.get("strong_ok"), errors="coerce").fillna(0) > 0.5)
        & (pd.to_numeric(df.get("weak_ok"), errors="coerce").fillna(0) <= 0.5)
    ).astype(int)


def _resolve_positive_weight(pos_rate: float, positive_weight: float, target_positive_rate: float) -> float:
    if positive_weight > 0:
        return float(positive_weight)
    if target_positive_rate <= 0 or target_positive_rate >= 1 or pos_rate <= 0 or pos_rate >= 1:
        return 1.0
    neg_rate = 1.0 - pos_rate
    return float((target_positive_rate * neg_rate) / (pos_rate * (1.0 - target_positive_rate)))


def _per_trace_stats(df: pd.DataFrame, y: pd.Series) -> List[Dict[str, object]]:
    stats: List[Dict[str, object]] = []
    work = df.copy()
    work["_y"] = y.astype(int).to_numpy()
    for trace, sub in work.groupby("source_trace", dropna=False):
        stats.append(
            {
                "source_trace": str(trace),
                "n_rows": int(len(sub)),
                "positives": int(pd.to_numeric(sub["_y"], errors="coerce").fillna(0).sum()),
                "positive_rate": float(pd.to_numeric(sub["_y"], errors="coerce").fillna(0).mean()),
                "datasets": sorted(sub.get("dataset", pd.Series(dtype=str)).astype(str).str.lower().unique().tolist()),
            }
        )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a learned online-router head from historical traces")
    parser.add_argument("--train_traces", type=str, required=True, help="Comma-separated list of trace CSV files")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--exclude_datasets", type=str, default="webqa")
    parser.add_argument("--max_depth", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=0.08)
    parser.add_argument("--max_iter", type=int, default=120)
    parser.add_argument("--min_samples_leaf", type=int, default=12)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--positive_weight", type=float, default=1.0, help="Sample weight multiplier for positive rows")
    parser.add_argument("--target_positive_rate", type=float, default=0.0, help="If >0, auto-compute positive weight to approach this weighted positive rate")
    parser.add_argument("--save_train_csv", action="store_true", help="Save merged training rows with labels for auditing")
    args = parser.parse_args()

    train_traces = [x.strip() for x in str(args.train_traces).split(",") if x.strip()]
    exclude_datasets = [x.strip() for x in str(args.exclude_datasets).split(",") if x.strip()]

    frames = [_load_trace(p, exclude_datasets) for p in train_traces]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError("No rows available after filtering train traces")

    feat_df = build_feature_frame(df.to_dict("records"))
    y = _build_label(df)
    pos_rate = float(y.mean())
    resolved_positive_weight = _resolve_positive_weight(
        pos_rate=pos_rate,
        positive_weight=float(args.positive_weight),
        target_positive_rate=float(args.target_positive_rate),
    )
    sample_weight = np.where(y.to_numpy(dtype=int) > 0, resolved_positive_weight, 1.0).astype(np.float32)
    weighted_positive_rate = float(sample_weight[y.to_numpy(dtype=int) > 0].sum() / sample_weight.sum()) if len(sample_weight) else 0.0

    clf = HistGradientBoostingClassifier(
        max_depth=int(args.max_depth),
        learning_rate=float(args.learning_rate),
        max_iter=int(args.max_iter),
        min_samples_leaf=int(args.min_samples_leaf),
        random_state=int(args.random_state),
    )
    clf.fit(feat_df.to_numpy(dtype=np.float32), y.to_numpy(dtype=int), sample_weight=sample_weight)

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "learned_router_head.joblib")
    meta_path = os.path.join(args.out_dir, "learned_router_head_meta.json")
    train_csv_path = os.path.join(args.out_dir, "learned_router_head_train_rows.csv")
    joblib.dump(clf, model_path)

    per_trace = _per_trace_stats(df, y)
    if args.save_train_csv:
        train_out = df.copy()
        train_out["router_head_label"] = y.astype(int).to_numpy()
        train_out["router_head_positive_weight"] = sample_weight
        train_out.to_csv(train_csv_path, index=False, encoding="utf-8-sig")

    meta = {
        "model_type": "HistGradientBoostingClassifier",
        "feature_names": ROUTER_HEAD_FEATURES,
        "train_traces": train_traces,
        "exclude_datasets": exclude_datasets,
        "n_rows": int(len(df)),
        "positive_rate": pos_rate,
        "positive_weight": resolved_positive_weight,
        "weighted_positive_rate": weighted_positive_rate,
        "per_trace_stats": per_trace,
        "params": {
            "max_depth": int(args.max_depth),
            "learning_rate": float(args.learning_rate),
            "max_iter": int(args.max_iter),
            "min_samples_leaf": int(args.min_samples_leaf),
            "random_state": int(args.random_state),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Saved:")
    print(f"- model: {model_path}")
    print(f"- meta: {meta_path}")
    print(f"- positive_rate: {meta['positive_rate']:.6f}")
    print(f"- positive_weight: {meta['positive_weight']:.6f}")
    print(f"- weighted_positive_rate: {meta['weighted_positive_rate']:.6f}")
    if args.save_train_csv:
        print(f"- train_rows: {train_csv_path}")


if __name__ == "__main__":
    main()
