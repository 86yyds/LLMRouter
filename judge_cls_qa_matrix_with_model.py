import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from model_pool_runtime import ModelPoolRuntime


OUT_CSV = Path("artifacts_v2/cls_qa_matrix_model_judge_v1.csv")
JUDGE_MODEL = "glm_high"


def _load_dataset_rows() -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for path in Path("datasets_unified").glob("*.jsonl"):
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    sid = str(row.get("sample_id", "")).strip()
                    if sid and sid not in out:
                        out[sid] = row
        except Exception:
            continue
    return out


def _build_pool() -> pd.DataFrame:
    trace = pd.read_csv("artifacts_v2/profiling_triplet_combined_v2.csv")
    online = pd.read_csv("artifacts_v2/router_eval_100_head_m25_v1/latest_router_results.csv")
    rows = _load_dataset_rows()

    out_parts: List[pd.DataFrame] = []
    for task in ["classification", "qa"]:
        sub = trace[trace["task_type"].astype(str) == task].copy()
        full = sub.groupby("sample_id")["model_id"].nunique().reset_index(name="n")
        usable = set(full[full["n"] >= 5]["sample_id"].astype(str)) & set(
            online[online["task_type"].astype(str) == task]["sample_id"].astype(str)
        )
        sub = sub[sub["sample_id"].astype(str).isin(usable)].copy()
        out_parts.append(sub)
    df = pd.concat(out_parts, ignore_index=True)

    extra_rows = []
    for _, row in df.iterrows():
        sid = str(row["sample_id"])
        meta = rows.get(sid, {})
        extra_rows.append(
            {
                "sample_id": sid,
                "instruction": meta.get("instruction", ""),
                "input": meta.get("input", ""),
                "reference": meta.get("reference", row.get("reference", "")),
            }
        )
    extra_df = pd.DataFrame(extra_rows)
    df = df.reset_index(drop=True)
    for col in ["instruction", "input"]:
        df[col] = extra_df[col]
    if "reference" not in df.columns:
        df["reference"] = extra_df["reference"]
    else:
        df["reference"] = df["reference"].fillna(extra_df["reference"])
    return df[
        [
            "sample_id",
            "task_type",
            "model_id",
            "instruction",
            "input",
            "reference",
            "response_text",
            "score_raw",
            "cost_usd",
            "latency_sec",
        ]
    ].copy()


def _prompt_for(row: pd.Series) -> str:
    task = str(row["task_type"])
    ref = str(row.get("reference", "") or "")
    resp = str(row.get("response_text", "") or "")
    user_input = str(row.get("input", "") or "")
    if task == "classification":
        return (
            "你是一个严格的分类结果判定器。\n"
            "任务：判断模型输出是否与参考意图标签语义等价。\n"
            "规则：只有当输出与参考标签表达的是同一个明确意图时，返回 1；否则返回 0。\n"
            "不要解释，只返回单个字符 1 或 0。\n\n"
            f"用户输入：{user_input}\n"
            f"参考标签：{ref}\n"
            f"模型输出：{resp}\n"
        )
    return (
        "你是一个严格的问答结果判定器。\n"
        "任务：判断模型回答是否包含参考答案的核心实体、名称、数字或等价表述。\n"
        "如果回答与参考答案语义等价，返回 1；否则返回 0。\n"
        "不要解释，只返回单个字符 1 或 0。\n\n"
        f"问题：{user_input}\n"
        f"参考答案：{ref}\n"
        f"模型回答：{resp}\n"
    )


def _parse_judge(text: str) -> int:
    t = str(text or "").strip().lower()
    if t.startswith("1"):
        return 1
    if t.startswith("0"):
        return 0
    return 1 if "1" in t and "0" not in t else 0


def main() -> None:
    pool = _build_pool()
    if OUT_CSV.exists():
        done = pd.read_csv(OUT_CSV)
        done_keys = set(zip(done["sample_id"].astype(str), done["model_id"].astype(str)))
    else:
        done = pd.DataFrame()
        done_keys = set()

    rt = ModelPoolRuntime()
    rows = []
    for _, row in pool.iterrows():
        key = (str(row["sample_id"]), str(row["model_id"]))
        if key in done_keys:
            continue
        prompt = _prompt_for(row)
        result = rt.invoke(JUDGE_MODEL, "qa", prompt, max_tokens_override=8, timeout_override=45)
        judge_correct = _parse_judge(result.get("response_text", ""))
        rows.append(
            {
                "sample_id": str(row["sample_id"]),
                "task_type": str(row["task_type"]),
                "model_id": str(row["model_id"]),
                "instruction": row.get("instruction", ""),
                "input": row.get("input", ""),
                "reference": row.get("reference", ""),
                "response_text": row.get("response_text", ""),
                "judge_correct": judge_correct,
                "judge_model": JUDGE_MODEL,
            }
        )
        if len(rows) % 20 == 0:
            cur = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            cur.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    cur = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    cur.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"saved {OUT_CSV} rows={len(cur)}")


if __name__ == "__main__":
    main()
