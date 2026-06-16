import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import router_baseline_v2 as rb


def _load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _plot_overall_model_compare(compare_df: pd.DataFrame, out_path: Path) -> None:
    pivot = compare_df.pivot(index="model_id", columns="run_type", values="count").fillna(0.0)
    pivot = pivot.sort_index()
    ax = pivot.plot(kind="bar", figsize=(8, 4.5), color=["#9aa5b1", "#2f855a"])
    ax.set_title("Overall Routed Model Counts")
    ax.set_xlabel("Model")
    ax.set_ylabel("Samples")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_task_model_compare(task_df: pd.DataFrame, out_path: Path) -> None:
    task_names = sorted(task_df["task_type"].unique().tolist())
    fig, axes = plt.subplots(len(task_names), 1, figsize=(9, max(3.2 * len(task_names), 6)), sharex=True)
    if len(task_names) == 1:
        axes = [axes]
    for ax, task_name in zip(axes, task_names):
        sub = task_df[task_df["task_type"] == task_name].copy()
        pivot = sub.pivot(index="model_id", columns="run_type", values="count").fillna(0.0)
        pivot = pivot.sort_index()
        pivot.plot(kind="bar", ax=ax, color=["#cbd5e0", "#3182ce"])
        ax.set_title(task_name)
        ax.set_ylabel("Samples")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Model")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure offline replay for router decisions with optional bucketed profiles.")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--source_results_csv", type=str, required=True)
    parser.add_argument("--summary_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--policy_path", type=str, default=rb.POLICY_PATH_DEFAULT)
    parser.add_argument("--bucket_profile_dir", type=str, default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_results = pd.read_csv(args.source_results_csv)
    source_lookup = {str(row["sample_id"]).strip(): row for _, row in source_results.iterrows()}
    summary_df = rb.load_profile_summary(Path(args.summary_path))
    policy = rb.load_policy(args.policy_path)
    bucketed_profiles = rb.load_bucketed_profiles(Path(args.bucket_profile_dir)) if args.bucket_profile_dir else None

    replay_rows: List[Dict] = []
    for sample in _load_jsonl(Path(args.dataset_path)):
        sample_id = str(sample.get("sample_id", "")).strip()
        task_type = str(sample.get("task_type", "") or rb.classify_task(str(sample.get("instruction", "")) + "\n" + str(sample.get("input", ""))))
        features = rb._extract_sample_features(sample, task_type)
        candidates = rb.recommend_model(
            task_type,
            sample.get("budget_level", "medium"),
            sample.get("security_level", "public"),
            summary_df,
            policy=policy,
            sample_features=features,
            bucketed_profiles=bucketed_profiles,
        )
        top1 = candidates[0] if candidates else {}
        source_row = source_lookup.get(sample_id, {})
        replay_rows.append({
            "sample_id": sample_id,
            "task_type": task_type,
            "old_model": str(source_row.get("selected_model", "") or ""),
            "old_complexity": str(source_row.get("route_complexity", "") or ""),
            "new_model": str(top1.get("model_id", "") or ""),
            "new_score": top1.get("score", ""),
            "new_complexity": str(features.get("complexity", "") or ""),
            "route_profile_mode": str(top1.get("profile_mode", "") or "task"),
        })

    replay_df = pd.DataFrame(replay_rows)
    replay_df.to_csv(out_dir / "offline_replay_results.csv", index=False, encoding="utf-8-sig")

    overall_compare = pd.concat([
        replay_df["old_model"].value_counts().rename_axis("model_id").reset_index(name="count").assign(run_type="old"),
        replay_df["new_model"].value_counts().rename_axis("model_id").reset_index(name="count").assign(run_type="replay"),
    ], ignore_index=True)
    overall_compare.to_csv(out_dir / "overall_model_compare.csv", index=False, encoding="utf-8-sig")

    task_compare_rows: List[Dict] = []
    for task_name, sub in replay_df.groupby("task_type"):
        old_counts = sub["old_model"].value_counts().to_dict()
        new_counts = sub["new_model"].value_counts().to_dict()
        for model_id in sorted(set(old_counts) | set(new_counts)):
            task_compare_rows.append({"task_type": task_name, "model_id": model_id, "run_type": "old", "count": int(old_counts.get(model_id, 0))})
            task_compare_rows.append({"task_type": task_name, "model_id": model_id, "run_type": "replay", "count": int(new_counts.get(model_id, 0))})
    task_compare = pd.DataFrame(task_compare_rows)
    task_compare.to_csv(out_dir / "task_model_compare.csv", index=False, encoding="utf-8-sig")

    summary = {
        "old_model_dist": replay_df["old_model"].value_counts().to_dict(),
        "new_model_dist": replay_df["new_model"].value_counts().to_dict(),
        "task_count": replay_df["task_type"].value_counts().to_dict(),
        "profile_mode_dist": replay_df["route_profile_mode"].value_counts().to_dict(),
        "changed_routes": int((replay_df["old_model"] != replay_df["new_model"]).sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    _plot_overall_model_compare(overall_compare, out_dir / "overall_model_compare.png")
    _plot_task_model_compare(task_compare, out_dir / "task_model_compare.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
