import argparse
import json
import os
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


FEATURE_COLUMNS: List[str] = [
    "route_token_estimate",
    "candidate_rank",
    "candidate_score",
    "candidate_quality",
    "candidate_cost_usd",
    "candidate_latency_sec",
    "candidate_is_top1",
    "is_cost_low",
    "is_cost_mid",
    "is_cost_high",
    "task_classification",
    "task_extraction",
    "task_generation",
    "task_qa",
    "task_reasoning",
    "task_summary",
    "complexity_easy",
    "complexity_medium",
    "complexity_hard",
]


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for col in [
        "route_token_estimate",
        "candidate_rank",
        "candidate_score",
        "candidate_quality",
        "candidate_cost_usd",
        "candidate_latency_sec",
        "candidate_is_top1",
    ]:
        work[col] = pd.to_numeric(work.get(col), errors="coerce").fillna(0.0)

    cost = work.get("candidate_cost_tier", pd.Series("", index=work.index)).astype(str).str.lower().str.strip()
    task = work.get("task_type", pd.Series("", index=work.index)).astype(str).str.lower().str.strip()
    complexity = work.get("route_complexity", pd.Series("", index=work.index)).astype(str).str.lower().str.strip()
    complexity = complexity.replace({"trivial": "easy", "simple": "easy"})

    work["is_cost_low"] = (cost == "low").astype(int)
    work["is_cost_mid"] = (cost == "mid").astype(int)
    work["is_cost_high"] = (cost == "high").astype(int)

    for name in ["classification", "extraction", "generation", "qa", "reasoning", "summary"]:
        work[f"task_{name}"] = (task == name).astype(int)
    for name in ["easy", "medium", "hard"]:
        work[f"complexity_{name}"] = (complexity == name).astype(int)

    return work[FEATURE_COLUMNS].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight multimodel router reranker head.")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=0.08)
    parser.add_argument("--max_iter", type=int, default=150)
    parser.add_argument("--min_samples_leaf", type=int, default=10)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--positive_weight", type=float, default=4.0)
    args = parser.parse_args()

    if not os.path.isfile(args.input_csv):
        raise FileNotFoundError(args.input_csv)

    df = pd.read_csv(args.input_csv)
    if df.empty:
        raise ValueError("Empty training csv")

    X = _prepare_features(df)
    y = pd.to_numeric(df.get("label_is_selected_success"), errors="coerce").fillna(0).astype(int)
    sample_weight = np.where(y.to_numpy(dtype=int) > 0, float(args.positive_weight), 1.0).astype(np.float32)

    clf = HistGradientBoostingClassifier(
        max_depth=int(args.max_depth),
        learning_rate=float(args.learning_rate),
        max_iter=int(args.max_iter),
        min_samples_leaf=int(args.min_samples_leaf),
        random_state=int(args.random_state),
    )
    clf.fit(X.to_numpy(dtype=np.float32), y.to_numpy(dtype=int), sample_weight=sample_weight)

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "multimodel_router_head.joblib")
    meta_path = os.path.join(args.out_dir, "multimodel_router_head_meta.json")
    joblib.dump(clf, model_path)

    meta = {
        "model_type": "HistGradientBoostingClassifier",
        "feature_names": FEATURE_COLUMNS,
        "n_rows": int(len(df)),
        "positive_rate": float(y.mean()),
        "positive_weight": float(args.positive_weight),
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

    print(f"[router-head-train] saved model -> {model_path}")
    print(f"[router-head-train] saved meta -> {meta_path}")
    print(f"[router-head-train] n_rows={meta['n_rows']} positive_rate={meta['positive_rate']:.6f}")


if __name__ == "__main__":
    main()
