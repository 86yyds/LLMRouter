import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_mixed_budget_compare_figures import (
    _eval_family_frontier,
    _eval_fixed_ours,
    _load_jsonl,
    _load_review_map,
    _our_eval_rows,
    _train_routellm_probs,
)


TASKS = ["classification", "extraction", "generation", "qa", "reasoning", "summary"]


def _prepare_matrix_all(trace_csv: Path, subset_ids: Iterable[str]) -> pd.DataFrame:
    df = pd.read_csv(trace_csv)
    df = df[df["sample_id"].astype(str).isin(set(str(x) for x in subset_ids))].copy()
    df["score_raw"] = pd.to_numeric(df["score_raw"], errors="coerce").fillna(0.0)
    df["strict_correct"] = (df["score_raw"] >= 0.9).astype(int)
    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce").fillna(0.0)
    df["latency_sec"] = pd.to_numeric(df["latency_sec"], errors="coerce").fillna(0.0)
    df["success_effective"] = (
        df.get("success_effective", df.get("success", False))
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )
    return df


def _prepare_online_all(online_csv: Path, subset_ids: Iterable[str]) -> pd.DataFrame:
    df = pd.read_csv(online_csv)
    df = df[df["sample_id"].astype(str).isin(set(str(x) for x in subset_ids))].copy()
    df["selected_cost_usd"] = pd.to_numeric(df["selected_cost_usd"], errors="coerce").fillna(0.0)
    return df


def _plot_task(df: pd.DataFrame, task: str, out_png: Path) -> None:
    colors = {
        "ours": "#2f855a",
        "eagle_style": "#d62728",
        "routellm_style": "#1f77b4",
        "random": "#7f7f7f",
        "oracle": "#ff7f0e",
    }
    labels = {
        "ours": "Ours",
        "eagle_style": "Eagle",
        "routellm_style": "RouteLLM-style",
        "random": "Random",
        "oracle": "Oracle",
    }
    plt.figure(figsize=(8.2, 5.2))
    for method in ["ours", "eagle_style", "routellm_style", "random", "oracle"]:
        sub = df[df["method"] == method].copy().sort_values("budget_total_usd")
        if sub.empty:
            continue
        plt.plot(
            sub["budget_total_usd"],
            sub["answered_accuracy"],
            marker="o",
            linewidth=2.0,
            label=labels[method],
            color=colors[method],
        )
    plt.xlabel("Total Budget (USD)")
    plt.ylabel("Accuracy")
    plt.title(f"Budget-Aligned Comparison on {task}")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _crop_task_df(df: pd.DataFrame) -> pd.DataFrame:
    work = df.sort_values(["budget_total_usd", "method"]).copy()
    budgets = sorted(work["budget_total_usd"].unique().tolist())
    if len(budgets) <= 4:
        return work

    full_cover_budget = None
    for b in budgets:
        sub = work[work["budget_total_usd"] == b]
        if not sub.empty and (sub["coverage"] >= 0.999999).all():
            full_cover_budget = b
            break

    if full_cover_budget is None:
        return work

    keep = [b for b in budgets if b <= full_cover_budget]
    if len(keep) < 4:
        keep = budgets[:4]
    return work[work["budget_total_usd"].isin(keep)].copy()


def _budget_grid(matrix_df: pd.DataFrame, our_rows: pd.DataFrame, num_points: int) -> List[float]:
    n_samples = int(matrix_df["sample_id"].astype(str).nunique())
    per_sample_min = pd.to_numeric(matrix_df["cost_usd"], errors="coerce").fillna(0.0).groupby(matrix_df["sample_id"]).min()
    per_sample_max = pd.to_numeric(matrix_df["cost_usd"], errors="coerce").fillna(0.0).groupby(matrix_df["sample_id"]).max()
    our_costs = pd.to_numeric(our_rows["cost_usd"], errors="coerce").fillna(0.0)
    lo = float(per_sample_min.min()) * max(1, n_samples // 3)
    hi = max(float(per_sample_max.max()) * n_samples, float(our_costs.sum()))
    if hi <= lo:
        hi = lo + 1e-6
    return [float(x) for x in np.linspace(lo, hi, max(8, int(num_points)))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build six per-task budget figures.")
    parser.add_argument("--matrix_trace_csv", required=True, type=str)
    parser.add_argument("--matrix_summary_csv", required=True, type=str)
    parser.add_argument("--subset_path", required=True, type=str)
    parser.add_argument("--online_results_csv", required=True, type=str)
    parser.add_argument("--classification_review_csv", required=True, type=str)
    parser.add_argument("--qa_review_csv", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument("--num_points", default=12, type=int)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subset_rows_all = _load_jsonl(Path(args.subset_path))
    matrix_all = _prepare_matrix_all(Path(args.matrix_trace_csv), [str(r["sample_id"]) for r in subset_rows_all])
    online_all = _prepare_online_all(Path(args.online_results_csv), [str(r["sample_id"]) for r in subset_rows_all])
    summary_df = pd.read_csv(args.matrix_summary_csv)
    summary_df["avg_quality"] = pd.to_numeric(summary_df.get("avg_quality"), errors="coerce").fillna(0.0)
    summary_df["success_rate"] = pd.to_numeric(summary_df.get("success_rate"), errors="coerce").fillna(1.0)
    summary_df["avg_latency_sec"] = pd.to_numeric(summary_df.get("avg_latency_sec"), errors="coerce").fillna(0.0)

    cls_review = _load_review_map(Path(args.classification_review_csv))
    qa_review = _load_review_map(Path(args.qa_review_csv))

    all_rows: List[Dict] = []
    task_stats: List[Dict] = []
    for task in TASKS:
        matrix_task_all = matrix_all[matrix_all["task_type"].astype(str) == task].copy()
        online_task_all = online_all[online_all["task_type"].astype(str) == task].copy()
        if matrix_task_all.empty or online_task_all.empty:
            continue

        full5 = (
            matrix_task_all.groupby("sample_id")["model_id"]
            .nunique()
            .reset_index(name="n_models")
        )
        full5_ids = set(full5[full5["n_models"] >= 5]["sample_id"].astype(str))
        online_ids = set(online_task_all["sample_id"].astype(str))
        chosen_ids = sorted(full5_ids & online_ids)
        if not chosen_ids:
            continue

        matrix_task = matrix_task_all[matrix_task_all["sample_id"].astype(str).isin(chosen_ids)].copy()
        online_task = online_task_all[online_task_all["sample_id"].astype(str).isin(chosen_ids)].copy()
        subset_rows = [r for r in subset_rows_all if str(r.get("sample_id")) in set(chosen_ids)]

        our_rows = _our_eval_rows(online_task, matrix_task, cls_review, qa_review)
        routellm_probs = _train_routellm_probs(matrix_task, subset_rows, "qwen35_flash", "qwq_plus")
        budgets = _budget_grid(matrix_task, our_rows, args.num_points)

        rows: List[Dict] = []
        for budget in budgets:
            rows.append({"task_type": task, **_eval_fixed_ours(our_rows, budget)})
            for family in ["eagle_style", "routellm_style", "random", "oracle"]:
                rows.append(
                    {
                        "task_type": task,
                        **_eval_family_frontier(matrix_task, budget, family, summary_df, subset_rows, routellm_probs),
                    }
                )
        task_df = pd.DataFrame(rows)
        cropped = _crop_task_df(task_df)
        cropped.to_csv(out_dir / f"{task}_budget_curve.csv", index=False, encoding="utf-8-sig")
        _plot_task(cropped, task, out_dir / f"{task}_budget_curve.png")
        all_rows.extend(cropped.to_dict(orient="records"))
        task_stats.append({"task_type": task, "samples": len(chosen_ids)})

    pd.DataFrame(all_rows).to_csv(out_dir / "all_task_budget_curves.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(task_stats).to_csv(out_dir / "task_sample_stats.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
