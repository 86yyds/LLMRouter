import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns.tolist()]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        vals = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, float):
                vals.append(f"{val:.6f}".rstrip("0").rstrip("."))
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _build_online_table(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    success = results["success"].astype(str).str.lower().isin({"true", "1", "yes"})
    task_table = (
        results.assign(success_b=success)
        .groupby("task_type", as_index=False)
        .agg(
            samples=("sample_id", "count"),
            success_rate=("success_b", "mean"),
            avg_cost_usd=("selected_cost_usd", "mean"),
            avg_latency_sec=("selected_latency_sec", "mean"),
        )
        .sort_values("task_type")
    )
    overall = pd.DataFrame(
        [
            {
                "samples": int(len(results)),
                "success_rate": float(success.mean()),
                "avg_cost_usd": float(pd.to_numeric(results["selected_cost_usd"], errors="coerce").fillna(0.0).mean()),
                "avg_latency_sec": float(pd.to_numeric(results["selected_latency_sec"], errors="coerce").fillna(0.0).mean()),
            }
        ]
    )
    return task_table, overall


def _build_model_share(results: pd.DataFrame) -> pd.DataFrame:
    counts = results["selected_model"].value_counts().rename_axis("model_id").reset_index(name="count")
    counts["share"] = counts["count"] / max(int(counts["count"].sum()), 1)
    return counts


def _plot_task_adaptation(results: pd.DataFrame, out_path: Path) -> None:
    counts = (
        results.groupby(["task_type", "selected_model"])
        .size()
        .rename("count")
        .reset_index()
        .pivot(index="task_type", columns="selected_model", values="count")
        .fillna(0.0)
    )
    costs = results.groupby("task_type")["selected_cost_usd"].mean().reindex(counts.index)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    counts.plot(kind="barh", stacked=True, ax=axes[0], colormap="tab20c")
    axes[0].set_title("Task-wise Model Allocation")
    axes[0].set_xlabel("Samples")
    axes[0].set_ylabel("Task")
    axes[0].legend(title="Model", fontsize=8)
    axes[0].grid(axis="x", alpha=0.2)

    cost_df = costs.reset_index()
    cost_df.columns = ["task_type", "avg_cost_usd"]
    axes[1].barh(cost_df["task_type"], cost_df["avg_cost_usd"], color="#2b6cb0")
    axes[1].set_title("Average Cost by Task")
    axes[1].set_xlabel("Avg Cost (USD / sample)")
    axes[1].set_ylabel("Task")
    axes[1].grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_budget_accuracy(csv_path: Path, out_path: Path) -> None:
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    label_map = {
        "ours": "Ours",
        "routellm_style": "RouteLLM-style",
        "eagle_style": "Eagle-style",
    }
    color_map = {
        "ours": "#2f855a",
        "routellm_style": "#c53030",
        "eagle_style": "#2b6cb0",
    }
    for family in ["ours", "routellm_style", "eagle_style"]:
        sub = df[df["family"] == family].sort_values("avg_cost_cny")
        ax.plot(
            sub["avg_cost_cny"],
            sub["budget_accuracy_envelope"],
            marker="o",
            linewidth=2,
            label=label_map.get(family, family),
            color=color_map.get(family),
        )
    ax.set_xlabel("Budget (avg cost CNY / sample)")
    ax.set_ylabel("Accuracy Under Budget")
    ax.set_title("Budget-Accuracy Comparison")
    ax.grid(alpha=0.2)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper-ready result tables and figures.")
    parser.add_argument("--router_results_csv", required=True, type=str)
    parser.add_argument("--budget_accuracy_csv", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(args.router_results_csv)
    for col in ["selected_cost_usd", "selected_latency_sec"]:
        results[col] = pd.to_numeric(results[col], errors="coerce").fillna(0.0)

    task_table, overall = _build_online_table(results)
    model_share = _build_model_share(results)
    task_table.to_csv(out_dir / "table1_v4_online_by_task.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(out_dir / "table1_v4_online_overall.csv", index=False, encoding="utf-8-sig")
    model_share.to_csv(out_dir / "table1_v4_model_share.csv", index=False, encoding="utf-8-sig")

    md_lines = []
    md_lines.append("# Table 1: v4 Online Formal Results")
    md_lines.append("")
    md_lines.append("## Overall")
    md_lines.append(_df_to_markdown(overall))
    md_lines.append("")
    md_lines.append("## By Task")
    md_lines.append(_df_to_markdown(task_table))
    md_lines.append("")
    md_lines.append("## Model Share")
    md_lines.append(_df_to_markdown(model_share))
    (out_dir / "table1_v4_online_results.md").write_text("\n".join(md_lines), encoding="utf-8")

    _plot_budget_accuracy(Path(args.budget_accuracy_csv), out_dir / "figure1_budget_accuracy.png")
    _plot_task_adaptation(results, out_dir / "figure2_task_adaptation_cost.png")

    meta = {
        "router_results_csv": args.router_results_csv,
        "budget_accuracy_csv": args.budget_accuracy_csv,
        "n_rows": int(len(results)),
        "figures": [
            "figure1_budget_accuracy.png",
            "figure2_task_adaptation_cost.png",
        ],
        "tables": [
            "table1_v4_online_overall.csv",
            "table1_v4_online_by_task.csv",
            "table1_v4_model_share.csv",
            "table1_v4_online_results.md",
        ],
    }
    (out_dir / "paper_results_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
