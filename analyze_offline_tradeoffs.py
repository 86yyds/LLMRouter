import argparse
import re
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


DEFAULT_FORMAL_POOL = ["qwen35_flash", "glm_low", "minimax_m25", "glm_high", "qwq_plus"]
DEFAULT_POLICY_PATH = "configs/router_policy_v3.json"
DEFAULT_REGISTRY_PATH = "configs/model_registry.json"
ACCURACY_TASKS = {"classification", "qa", "reasoning"}


def _norm_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin({"true", "1", "yes"})


def _safe_float(x, default: float = 0.0) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def _normalize_text(value) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _tokenize(value) -> List[str]:
    text = _normalize_text(value)
    return re.findall(r"[a-z0-9_:.+-]+", text)


def _split_camel(text: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", str(text or ""))


def _normalize_label_text(value) -> str:
    text = _split_camel(str(value or ""))
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9:]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _label_tail(value) -> str:
    text = _normalize_label_text(value)
    if ":" in text:
        text = text.split(":")[-1].strip()
    return text


def _label_compact(value) -> str:
    return re.sub(r"[^a-z0-9]+", "", _label_tail(value))


def _token_f1(pred, ref) -> float:
    pred_tokens = _tokenize(pred)
    ref_tokens = _tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_set = set(pred_tokens)
    ref_set = set(ref_tokens)
    inter = len(pred_set & ref_set)
    precision = _safe_float(inter / len(pred_set), 0.0) if pred_set else 0.0
    recall = _safe_float(inter / len(ref_set), 0.0) if ref_set else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _char_ngram_recall(pred, ref, n: int = 3) -> float:
    pred_s = _normalize_text(pred)
    ref_s = _normalize_text(ref)
    if len(ref_s) < n or len(pred_s) < n:
        return 1.0 if ref_s and ref_s in pred_s else 0.0
    pred_ngrams = {pred_s[i:i + n] for i in range(len(pred_s) - n + 1)}
    ref_ngrams = {ref_s[i:i + n] for i in range(len(ref_s) - n + 1)}
    if not ref_ngrams:
        return 0.0
    return len(pred_ngrams & ref_ngrams) / len(ref_ngrams)


def _lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _rouge_l_f1(pred, ref) -> float:
    pred_tokens = _tokenize(pred)
    ref_tokens = _tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_len(pred_tokens, ref_tokens)
    precision = _safe_float(lcs / len(pred_tokens), 0.0) if pred_tokens else 0.0
    recall = _safe_float(lcs / len(ref_tokens), 0.0) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _extract_numbers(text) -> List[str]:
    return re.findall(r"-?\d+(?:\.\d+)?", _normalize_text(text))


def _task_eval_score(task_type: str, pred, ref) -> float:
    pred_s = _normalize_text(pred)
    ref_s = _normalize_text(ref)
    if not pred_s:
        return 0.0
    if task_type == "classification":
        pred_norm = _normalize_label_text(pred)
        ref_norm = _normalize_label_text(ref)
        pred_tail = _label_tail(pred)
        ref_tail = _label_tail(ref)
        if pred_norm == ref_norm:
            return 1.0
        if pred_tail and ref_tail and pred_tail == ref_tail:
            return 1.0
        if _label_compact(pred) and _label_compact(pred) == _label_compact(ref):
            return 1.0
        if ref_norm and ref_norm in pred_norm:
            return 0.9
        if ref_tail and ref_tail in pred_tail:
            return 0.9
        return _token_f1(pred_norm, ref_norm)
    if task_type == "qa":
        if pred_s == ref_s:
            return 1.0
        if ref_s and ref_s in pred_s:
            return 0.9
        return max(_token_f1(pred_s, ref_s), _char_ngram_recall(pred_s, ref_s))
    if task_type == "reasoning":
        pred_nums = _extract_numbers(pred_s)
        ref_nums = _extract_numbers(ref_s)
        if ref_nums and pred_nums == ref_nums:
            return 1.0
        if ref_nums and pred_nums and pred_nums[-1] == ref_nums[-1]:
            return 1.0
        if ref_nums:
            return 0.0
        return max(_token_f1(pred_s, ref_s), _char_ngram_recall(pred_s, ref_s))
    if task_type == "extraction":
        return 0.45 * _token_f1(pred_s, ref_s) + 0.2 * _char_ngram_recall(pred_s, ref_s) + 0.35 * _rouge_l_f1(pred_s, ref_s)
    if task_type == "summary":
        return 0.65 * _rouge_l_f1(pred_s, ref_s) + 0.2 * _token_f1(pred_s, ref_s) + 0.15 * _char_ngram_recall(pred_s, ref_s)
    if task_type == "generation":
        return 0.45 * _rouge_l_f1(pred_s, ref_s) + 0.35 * _token_f1(pred_s, ref_s) + 0.2 * _char_ngram_recall(pred_s, ref_s)
    return 0.65 * _token_f1(pred_s, ref_s) + 0.35 * _char_ngram_recall(pred_s, ref_s)


def _load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_prices(path: Path) -> Dict[str, Dict[str, float]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return raw["models"]


def _ensure_tokens(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "input_tokens" not in work.columns:
        work["input_tokens"] = np.nan
    if "output_tokens" not in work.columns:
        work["output_tokens"] = np.nan

    prompt_text = work.get("prompt_text", pd.Series("", index=work.index)).astype(str)
    response_text = work.get("response_text", pd.Series("", index=work.index)).astype(str)
    est_in = prompt_text.str.len().floordiv(4).clip(lower=1)
    est_out = response_text.str.len().floordiv(4).clip(lower=1)
    work["input_tokens"] = pd.to_numeric(work["input_tokens"], errors="coerce").fillna(est_in)
    work["output_tokens"] = pd.to_numeric(work["output_tokens"], errors="coerce").fillna(est_out)
    return work


def _apply_real_cost(df: pd.DataFrame, prices: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    work = _ensure_tokens(df)
    input_costs = []
    output_costs = []
    total_costs = []
    for _, row in work.iterrows():
        model_id = str(row["model_id"])
        price = prices[model_id]
        in_cost = _safe_float(row["input_tokens"]) * price["input_per_million"] / 1_000_000.0
        out_cost = _safe_float(row["output_tokens"]) * price["output_per_million"] / 1_000_000.0
        input_costs.append(in_cost)
        output_costs.append(out_cost)
        total_costs.append(in_cost + out_cost)
    work["real_input_cost_cny"] = input_costs
    work["real_output_cost_cny"] = output_costs
    work["real_total_cost_cny"] = total_costs
    return work


def _attach_subset_meta(df: pd.DataFrame, subset_rows: Iterable[Dict]) -> pd.DataFrame:
    meta_df = pd.DataFrame(list(subset_rows))
    if meta_df.empty:
        return df
    keep_cols = [
        c
        for c in [
            "sample_id",
            "task_type",
            "expected_output_length",
            "budget_level",
            "source_dataset",
            "split",
            "token_estimate",
            "complexity_hint",
        ]
        if c in meta_df.columns
    ]
    meta_df = meta_df[keep_cols].drop_duplicates(subset=["sample_id"])
    return df.merge(meta_df, on=["sample_id", "task_type"], how="left")


def _prepare_matrix(trace_csv: Path, subset_path: Path, prices_path: Path) -> pd.DataFrame:
    df = pd.read_csv(trace_csv)
    df = df[df["model_id"].isin(DEFAULT_FORMAL_POOL)].copy()
    df = _apply_real_cost(df, _load_prices(prices_path))
    df["success_b"] = _norm_bool(df["success"])
    df["quality"] = pd.to_numeric(df["score_raw"], errors="coerce").fillna(0.0)
    if "reference" in df.columns and "response_text" in df.columns:
        df["eval_quality"] = [
            _task_eval_score(str(task), pred, ref)
            for task, pred, ref in zip(df["task_type"], df["response_text"], df["reference"])
        ]
    else:
        df["eval_quality"] = df["quality"]
    df["latency_sec"] = pd.to_numeric(df["latency_sec"], errors="coerce").fillna(0.0)
    subset_rows = _load_jsonl(subset_path)
    df = _attach_subset_meta(df, subset_rows)
    df["token_estimate"] = pd.to_numeric(df.get("token_estimate"), errors="coerce").fillna(
        df.get("prompt_text", pd.Series("", index=df.index)).astype(str).str.len().floordiv(4).clip(lower=1)
    )
    df["complexity_hint"] = df.get("complexity_hint", pd.Series("medium", index=df.index)).fillna("medium")
    return df


def _filter_tasks(df: pd.DataFrame, tasks: Iterable[str]) -> pd.DataFrame:
    wanted = {str(t) for t in tasks}
    return df[df["task_type"].astype(str).isin(wanted)].copy()


@dataclass
class EvalResult:
    method: str
    family: str
    sweep_param: float
    n_samples: int
    avg_quality: float
    overall_task_score: float
    avg_cost_cny: float
    total_cost_cny: float
    avg_latency_sec: float
    success_rate: float
    chosen_strong_rate: float
    answer_accuracy: float


def _aggregate(
    rows: pd.DataFrame,
    method: str,
    family: str,
    sweep_param: float,
    strong_model: str = "qwq_plus",
) -> EvalResult:
    quality = pd.to_numeric(rows["quality"], errors="coerce").fillna(0.0)
    eval_quality = pd.to_numeric(rows.get("eval_quality", rows["quality"]), errors="coerce").fillna(0.0)
    success = pd.to_numeric(rows["success_b"], errors="coerce").fillna(0.0)
    costs = pd.to_numeric(rows["real_total_cost_cny"], errors="coerce").fillna(0.0)
    latencies = pd.to_numeric(rows["latency_sec"], errors="coerce").fillna(0.0)
    answer_accuracy = ((eval_quality >= 0.9).astype(float) * success).mean()
    return EvalResult(
        method=method,
        family=family,
        sweep_param=float(sweep_param),
        n_samples=int(len(rows)),
        avg_quality=float(eval_quality.mean()),
        overall_task_score=float((eval_quality * success).mean()),
        avg_cost_cny=float(costs.mean()),
        total_cost_cny=float(costs.sum()),
        avg_latency_sec=float(latencies.mean()),
        success_rate=float(success.mean()),
        chosen_strong_rate=float((rows["model_id"].astype(str) == strong_model).mean()),
        answer_accuracy=float(answer_accuracy),
    )


def _load_policy(path: str = DEFAULT_POLICY_PATH) -> Dict:
    policy_path = Path(path)
    if not policy_path.exists():
        return {}
    return json.loads(policy_path.read_text(encoding="utf-8-sig"))


def _load_registry_cost_tiers(path: str = DEFAULT_REGISTRY_PATH) -> Dict[str, str]:
    registry_path = Path(path)
    if not registry_path.exists():
        return {}
    raw = json.loads(registry_path.read_text(encoding="utf-8-sig"))
    return {
        str(item.get("model_id")): str(item.get("cost_tier", "mid"))
        for item in raw.get("models", [])
    }


def _normalize_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo = float(vals.min())
    hi = float(vals.max())
    if hi - lo <= 1e-12:
        return pd.Series(np.zeros(len(vals)), index=vals.index)
    return (vals - lo) / (hi - lo)


def _build_sample_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    sample_rows = (
        df.sort_values("sample_id")
        .drop_duplicates(subset=["sample_id"], keep="first")
        .copy()
    )
    sample_rows["token_estimate"] = pd.to_numeric(sample_rows["token_estimate"], errors="coerce").fillna(0.0)
    complexity = sample_rows.get("complexity_hint", pd.Series("medium", index=sample_rows.index)).astype(str).str.lower().replace({"trivial": "easy", "simple": "easy"})
    for task in ["classification", "extraction", "generation", "qa", "reasoning", "summary"]:
        sample_rows[f"task_{task}"] = (sample_rows["task_type"] == task).astype(int)
    for c in ["easy", "medium", "hard"]:
        sample_rows[f"complexity_{c}"] = (complexity == c).astype(int)
    return sample_rows


def _pick_calib_eval_ids(df: pd.DataFrame) -> Tuple[set, set]:
    sample_rows = _build_sample_feature_frame(df)
    if "split" in sample_rows.columns and sample_rows["split"].notna().any():
        split = sample_rows["split"].astype(str).str.lower()
        calib_ids = set(sample_rows.loc[split.isin({"train", "dev"}), "sample_id"].astype(str))
        eval_ids = set(sample_rows.loc[split == "test", "sample_id"].astype(str))
        if calib_ids and eval_ids:
            return calib_ids, eval_ids
    ids = sample_rows["sample_id"].astype(str).tolist()
    pivot = max(1, int(len(ids) * 0.7))
    return set(ids[:pivot]), set(ids[pivot:])


def _routellm_style_eval(
    df: pd.DataFrame,
    weak_model: str,
    strong_model: str,
    prob_thresholds: Iterable[float],
    use_all_samples: bool = False,
) -> List[EvalResult]:
    sample_rows = _build_sample_feature_frame(df).set_index("sample_id")
    weak_df = df[df["model_id"] == weak_model].set_index("sample_id")
    strong_df = df[df["model_id"] == strong_model].set_index("sample_id")
    common_ids = sorted(set(sample_rows.index) & set(weak_df.index) & set(strong_df.index))
    if not common_ids:
        return []

    feats = sample_rows.loc[common_ids, [
        "token_estimate",
        "task_classification",
        "task_extraction",
        "task_generation",
        "task_qa",
        "task_reasoning",
        "task_summary",
        "complexity_easy",
        "complexity_medium",
        "complexity_hard",
    ]]
    y = (
        (strong_df.loc[common_ids, "quality"].values - weak_df.loc[common_ids, "quality"].values) > 0.05
    ).astype(int)
    if use_all_samples:
        train_mask = np.ones(len(common_ids), dtype=bool)
        eval_mask = np.ones(len(common_ids), dtype=bool)
    else:
        calib_ids, eval_ids = _pick_calib_eval_ids(df)
        train_mask = np.array([sid in calib_ids for sid in common_ids], dtype=bool)
        eval_mask = np.array([sid in eval_ids for sid in common_ids], dtype=bool)
    if train_mask.sum() < 8 or eval_mask.sum() < 8 or len(np.unique(y[train_mask])) < 2:
        return []

    clf = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.06,
        max_iter=180,
        random_state=42,
    )
    clf.fit(feats.iloc[train_mask], y[train_mask])
    probs = clf.predict_proba(feats.iloc[eval_mask])[:, 1]
    eval_ids_order = [sid for sid, ok in zip(common_ids, eval_mask) if ok]

    results: List[EvalResult] = []
    for thr in prob_thresholds:
        chosen_rows = []
        for sid, p in zip(eval_ids_order, probs):
            chosen_model = strong_model if p >= thr else weak_model
            row = df[(df["sample_id"].astype(str) == sid) & (df["model_id"] == chosen_model)].iloc[0]
            chosen_rows.append(row)
        chosen_df = pd.DataFrame(chosen_rows)
        results.append(
            _aggregate(
                chosen_df,
                f"routellm_style@{thr:.2f}",
                "routellm_style",
                float(thr),
                strong_model=strong_model,
            )
        )
    return results


def _eagle_style_eval(
    df: pd.DataFrame,
    lambdas: Iterable[float],
    latency_penalty: float = 0.15,
    use_all_samples: bool = False,
) -> List[EvalResult]:
    if use_all_samples:
        calib = df.copy()
        eval_df = df.copy()
    else:
        calib_ids, eval_ids = _pick_calib_eval_ids(df)
        calib = df[df["sample_id"].astype(str).isin(calib_ids)].copy()
        eval_df = df[df["sample_id"].astype(str).isin(eval_ids)].copy()
        if calib.empty or eval_df.empty:
            return []

    priors = (
        calib.groupby(["task_type", "model_id"])
        .agg(
            prior_quality=("quality", "mean"),
            prior_latency=("latency_sec", "mean"),
            prior_success=("success_b", "mean"),
        )
        .reset_index()
    )
    eval_df = eval_df.merge(priors, on=["task_type", "model_id"], how="left")
    eval_df["prior_quality"] = eval_df["prior_quality"].fillna(eval_df["quality"])
    eval_df["prior_latency"] = eval_df["prior_latency"].fillna(eval_df["latency_sec"])
    eval_df["prior_success"] = eval_df["prior_success"].fillna(eval_df["success_b"].astype(float))
    eval_df["cost_norm"] = _normalize_series(eval_df["real_total_cost_cny"])
    eval_df["lat_norm"] = _normalize_series(eval_df["prior_latency"])

    results: List[EvalResult] = []
    for lam in lambdas:
        work = eval_df.copy()
        work["eagle_score"] = (
            work["prior_quality"] * (0.8 + 0.2 * work["prior_success"])
            - lam * work["cost_norm"]
            - latency_penalty * work["lat_norm"]
        )
        chosen = (
            work.sort_values(
                ["sample_id", "eagle_score", "real_total_cost_cny", "latency_sec"],
                ascending=[True, False, True, True],
            )
            .drop_duplicates(subset=["sample_id"], keep="first")
        )
        results.append(_aggregate(chosen, f"eagle_style@{lam:.2f}", "eagle_style", float(lam)))
    return results


def _our_router_style_eval(
    df: pd.DataFrame,
    beta_scales: Iterable[float],
    gamma: float = 0.15,
    policy_path: str = DEFAULT_POLICY_PATH,
    use_all_samples: bool = False,
) -> List[EvalResult]:
    if use_all_samples:
        calib = df.copy()
        eval_df = df.copy()
    else:
        calib_ids, eval_ids = _pick_calib_eval_ids(df)
        calib = df[df["sample_id"].astype(str).isin(calib_ids)].copy()
        eval_df = df[df["sample_id"].astype(str).isin(eval_ids)].copy()
        if calib.empty or eval_df.empty:
            return []

    policy = _load_policy(policy_path)
    cost_tiers = _load_registry_cost_tiers()
    task_weights = policy.get("task_weight_overrides", {})
    complexity_bias = policy.get("complexity_bias", {})
    output_bias = policy.get("output_length_bias", {})
    task_model_bias = policy.get("task_model_bias", {})

    priors = (
        calib.groupby(["task_type", "model_id"])
        .agg(
            prior_quality=("quality", "mean"),
            prior_latency=("latency_sec", "mean"),
            prior_success=("success_b", "mean"),
        )
        .reset_index()
    )
    eval_df = eval_df.merge(priors, on=["task_type", "model_id"], how="left")
    eval_df["prior_quality"] = eval_df["prior_quality"].fillna(eval_df["quality"])
    eval_df["prior_latency"] = eval_df["prior_latency"].fillna(eval_df["latency_sec"])
    eval_df["prior_success"] = eval_df["prior_success"].fillna(eval_df["success_b"].astype(float))
    eval_df["cost_norm"] = _normalize_series(eval_df["real_total_cost_cny"])
    eval_df["lat_norm"] = _normalize_series(eval_df["prior_latency"])

    results: List[EvalResult] = []
    for beta_scale in beta_scales:
        work = eval_df.copy()
        scores = []
        for _, row in work.iterrows():
            task = str(row["task_type"])
            model_id = str(row["model_id"])
            cost_tier = cost_tiers.get(model_id, "mid")
            complexity = str(row.get("complexity_hint", "medium")).lower()
            out_len = str(row.get("expected_output_length", "medium")).lower()

            task_cfg = task_weights.get(task, {})
            alpha = _safe_float(task_cfg.get("alpha"), 1.0)
            beta = _safe_float(task_cfg.get("beta"), 0.35) * beta_scale
            gamma_task = _safe_float(task_cfg.get("gamma"), gamma)

            base = (
                alpha * _safe_float(row["prior_quality"])
                - beta * _safe_float(row["cost_norm"])
                - gamma_task * _safe_float(row["lat_norm"])
                + 0.05 * _safe_float(row["prior_success"])
            )
            base += _safe_float(task_model_bias.get(task, {}).get(model_id), 0.0)
            base += _safe_float(complexity_bias.get(complexity, {}).get(cost_tier), 0.0)
            base += _safe_float(output_bias.get(out_len, {}).get(cost_tier), 0.0)
            scores.append(base)

        work["our_router_score"] = scores
        chosen = (
            work.sort_values(
                ["sample_id", "our_router_score", "real_total_cost_cny", "latency_sec"],
                ascending=[True, False, True, True],
            )
            .drop_duplicates(subset=["sample_id"], keep="first")
        )
        results.append(
            _aggregate(
                chosen,
                f"ours@{beta_scale:.2f}",
                "ours",
                float(beta_scale),
            )
        )
    return results


def _plot_pareto(results_df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    family_order = ["ours", "routellm_style", "eagle_style"]
    colors = {
        "ours": "#1f77b4",
        "routellm_style": "#d62728",
        "eagle_style": "#2ca02c",
    }
    labels = {
        "ours": "Ours",
        "routellm_style": "RouteLLM-style",
        "eagle_style": "Eagle-style",
    }
    curve_df = results_df[results_df["family"].isin(family_order)].copy()
    for family in family_order:
        fam = curve_df[curve_df["family"] == family].sort_values("avg_cost_cny")
        if fam.empty:
            continue
        plt.plot(
            fam["avg_cost_cny"],
            fam["avg_quality"],
            marker="o",
            linewidth=2.2,
            markersize=4,
            color=colors[family],
            label=labels[family],
        )
    plt.xlabel("Average Cost per Sample (CNY)")
    plt.ylabel("Average Quality")
    plt.title("Cost-Quality Trade-off Curves")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_ours_only_curve(
    results_df: pd.DataFrame,
    out_path: Path,
    score_col: str,
    y_label: str,
    title: str,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = results_df[results_df["family"] == "ours"].copy()
    plt.figure(figsize=(9.5, 6.2))
    curve = (
        work.sort_values(["total_cost_cny", score_col], ascending=[True, True])
        .drop_duplicates(subset=["total_cost_cny", score_col], keep="first")
        .reset_index(drop=True)
    )
    frontier = _pareto_frontier(work, "total_cost_cny", score_col)
    if not curve.empty:
        plt.plot(
            curve["total_cost_cny"],
            curve[score_col],
            color="#2ca02c",
            marker="o",
            linewidth=2.4,
            markersize=6,
            label="Ours",
        )
        plt.legend()
    plt.xlabel("Total Cost on Evaluation Subset (CNY)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.28)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    return frontier


def _pareto_frontier(df: pd.DataFrame, cost_col: str, score_col: str) -> pd.DataFrame:
    work = df.copy().sort_values([cost_col, score_col], ascending=[True, False]).reset_index(drop=True)
    keep_rows = []
    best_score = -1.0
    for _, row in work.iterrows():
        score = _safe_float(row[score_col], -1.0)
        if score > best_score + 1e-12:
            keep_rows.append(row)
            best_score = score
    out = pd.DataFrame(keep_rows)
    if out.empty:
        return work.head(0)
    return out.sort_values(cost_col, ascending=True).reset_index(drop=True)


def _plot_three_router_comparison(
    results_df: pd.DataFrame,
    out_path: Path,
    score_col: str,
    y_label: str,
    title: str,
    frontier_only: bool = True,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = results_df[results_df["family"].isin(["ours", "routellm_style", "eagle_style"])].copy()

    family_order = ["ours", "eagle_style", "routellm_style"]
    colors = {
        "ours": "#2ca02c",
        "eagle_style": "#d62728",
        "routellm_style": "#1f77b4",
    }
    markers = {
        "ours": "^",
        "eagle_style": "s",
        "routellm_style": "o",
    }
    labels = {
        "ours": "Ours",
        "eagle_style": "Eagle",
        "routellm_style": "RouteLLM-style",
    }

    frontier_rows = []
    plt.figure(figsize=(10, 6.5))
    for family in family_order:
        fam = work[work["family"] == family].copy()
        plot_df = _pareto_frontier(fam, "total_cost_cny", score_col) if frontier_only else (
            fam.sort_values(["total_cost_cny", score_col], ascending=[True, True])
            .drop_duplicates(subset=["total_cost_cny", score_col], keep="first")
            .reset_index(drop=True)
        )
        if plot_df.empty:
            continue
        frontier_rows.append(plot_df)
        plt.plot(
            plot_df["total_cost_cny"],
            plot_df[score_col],
            color=colors[family],
            marker=markers[family],
            linewidth=2.2,
            markersize=6,
            label=labels[family],
        )

    plt.xlabel("Total Cost on Evaluation Subset (CNY)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.28)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

    if frontier_rows:
        return pd.concat(frontier_rows, ignore_index=True)
    return work.head(0)


def _budget_accuracy_envelope(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = (
        df.sort_values(["avg_cost_cny", "answer_accuracy"], ascending=[True, False])
        .drop_duplicates(subset=["avg_cost_cny"], keep="first")
        .reset_index(drop=True)
    )
    best = -1.0
    kept = []
    for _, row in work.iterrows():
        acc = _safe_float(row["answer_accuracy"], -1.0)
        if acc > best + 1e-12:
            best = acc
        row = row.copy()
        row["budget_accuracy_envelope"] = best
        kept.append(row)
    return pd.DataFrame(kept)


def _plot_budget_accuracy_comparison(
    results_df: pd.DataFrame,
    out_path: Path,
    title: str,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = results_df[results_df["family"].isin(["ours", "routellm_style", "eagle_style"])].copy()

    family_order = ["ours", "eagle_style", "routellm_style"]
    colors = {
        "ours": "#2ca02c",
        "eagle_style": "#d62728",
        "routellm_style": "#1f77b4",
    }
    markers = {
        "ours": "^",
        "eagle_style": "s",
        "routellm_style": "o",
    }
    labels = {
        "ours": "Ours",
        "eagle_style": "Eagle",
        "routellm_style": "RouteLLM-style",
    }

    env_rows = []
    plt.figure(figsize=(10, 6.5))
    for family in family_order:
        fam = work[work["family"] == family].copy()
        env = _budget_accuracy_envelope(fam)
        if env.empty:
            continue
        env_rows.append(env)
        plt.plot(
            env["avg_cost_cny"],
            env["budget_accuracy_envelope"],
            color=colors[family],
            marker=markers[family],
            linewidth=2.2,
            markersize=6,
            label=labels[family],
        )

    plt.xlabel("Budget per Sample (CNY)")
    plt.ylabel("Accuracy Under Budget")
    plt.title(title)
    plt.grid(alpha=0.28)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

    if env_rows:
        return pd.concat(env_rows, ignore_index=True)
    return work.head(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze offline cost-quality-latency tradeoffs on a full sample-model matrix.")
    parser.add_argument("--trace_csv", default="artifacts_v2/profiling_v2/profiling_trace.csv")
    parser.add_argument("--subset_path", default="datasets_unified/offline_compare_subset_v1.jsonl")
    parser.add_argument("--prices_path", default="configs/formal_model_prices_v1.json")
    parser.add_argument("--out_dir", default="artifacts_v2/offline_tradeoffs_v1")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _prepare_matrix(Path(args.trace_csv), Path(args.subset_path), Path(args.prices_path))

    accuracy_df = _filter_tasks(df, ACCURACY_TASKS)
    full_results: List[EvalResult] = []
    full_results.extend(
        _our_router_style_eval(
            df,
            beta_scales=np.linspace(0.6, 1.8, 13),
            use_all_samples=True,
        )
    )
    full_results_df = pd.DataFrame([r.__dict__ for r in full_results]).sort_values(
        ["family", "sweep_param", "avg_cost_cny"], ascending=[True, True, True]
    )

    accuracy_results: List[EvalResult] = []
    accuracy_results.extend(
        _our_router_style_eval(
            accuracy_df,
            beta_scales=np.linspace(0.6, 1.8, 13),
            use_all_samples=True,
        )
    )
    accuracy_results.extend(
        _eagle_style_eval(
            accuracy_df,
            lambdas=np.linspace(0.0, 2.0, 13),
            use_all_samples=True,
        )
    )
    accuracy_results.extend(
        _routellm_style_eval(
            accuracy_df,
            weak_model="qwen35_flash",
            strong_model="qwq_plus",
            prob_thresholds=np.linspace(0.1, 0.9, 9),
            use_all_samples=True,
        )
    )
    accuracy_results_df = pd.DataFrame([r.__dict__ for r in accuracy_results]).sort_values(
        ["family", "sweep_param", "avg_cost_cny"], ascending=[True, True, True]
    )

    results_csv = out_dir / "offline_tradeoff_results.csv"
    full_results_df.to_csv(results_csv, index=False, encoding="utf-8-sig")
    _plot_pareto(full_results_df, out_dir / "pareto_cost_quality.png")
    ours_frontier_df = _plot_ours_only_curve(
        full_results_df,
        out_dir / "ours_all_tasks_curve.png",
        score_col="overall_task_score",
        y_label="Overall Task Score",
        title="Ours: Cost-Performance Curve on All Tasks",
    )
    ours_frontier_csv = out_dir / "ours_all_tasks_frontier.csv"
    ours_frontier_df.to_csv(ours_frontier_csv, index=False, encoding="utf-8-sig")

    accuracy_csv = out_dir / "accuracy_tasks_tradeoff_results.csv"
    accuracy_results_df.to_csv(accuracy_csv, index=False, encoding="utf-8-sig")
    three_curve_df = _plot_three_router_comparison(
        accuracy_results_df,
        out_dir / "three_router_accuracy_comparison.png",
        score_col="overall_task_score",
        y_label="Overall Accuracy-like Score",
        title="Three Router Comparison on Accuracy-Friendly Tasks",
        frontier_only=False,
    )
    frontier_df = _plot_three_router_comparison(
        accuracy_results_df,
        out_dir / "three_router_accuracy_frontier.png",
        score_col="overall_task_score",
        y_label="Overall Accuracy-like Score",
        title="Three Router Pareto Frontier on Accuracy-Friendly Tasks",
        frontier_only=True,
    )
    frontier_csv = out_dir / "three_router_frontiers.csv"
    frontier_df.to_csv(frontier_csv, index=False, encoding="utf-8-sig")
    three_curve_csv = out_dir / "three_router_curves.csv"
    three_curve_df.to_csv(three_curve_csv, index=False, encoding="utf-8-sig")
    budget_curve_df = _plot_budget_accuracy_comparison(
        accuracy_results_df,
        out_dir / "three_router_budget_accuracy.png",
        title="Three Router Budget-Accuracy Comparison on Unique-Answer Tasks",
    )
    budget_curve_csv = out_dir / "three_router_budget_accuracy.csv"
    budget_curve_df.to_csv(budget_curve_csv, index=False, encoding="utf-8-sig")

    summary = {
        "trace_csv": args.trace_csv,
        "subset_path": args.subset_path,
        "prices_path": args.prices_path,
        "n_rows": int(len(df)),
        "n_samples": int(df["sample_id"].astype(str).nunique()),
        "accuracy_tasks": sorted(ACCURACY_TASKS),
        "accuracy_n_samples": int(accuracy_df["sample_id"].astype(str).nunique()),
        "formal_pool": DEFAULT_FORMAL_POOL,
        "results_csv": str(results_csv),
        "pareto_png": str(out_dir / "pareto_cost_quality.png"),
        "ours_all_tasks_curve_png": str(out_dir / "ours_all_tasks_curve.png"),
        "ours_all_tasks_frontier_csv": str(ours_frontier_csv),
        "accuracy_results_csv": str(accuracy_csv),
        "three_router_png": str(out_dir / "three_router_accuracy_comparison.png"),
        "three_router_curve_csv": str(three_curve_csv),
        "three_router_frontier_png": str(out_dir / "three_router_accuracy_frontier.png"),
        "three_router_frontiers_csv": str(frontier_csv),
        "three_router_budget_accuracy_png": str(out_dir / "three_router_budget_accuracy.png"),
        "three_router_budget_accuracy_csv": str(budget_curve_csv),
    }
    (out_dir / "offline_tradeoff_meta.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[offline-tradeoff] rows={summary['n_rows']} samples={summary['n_samples']}")
    print(f"[offline-tradeoff] saved -> {results_csv}")
    print(f"[offline-tradeoff] plot -> {out_dir / 'pareto_cost_quality.png'}")
    print(f"[offline-tradeoff] ours-all -> {out_dir / 'ours_all_tasks_curve.png'}")
    print(f"[offline-tradeoff] accuracy-3way -> {out_dir / 'three_router_accuracy_comparison.png'}")
    print(f"[offline-tradeoff] budget-accuracy -> {out_dir / 'three_router_budget_accuracy.png'}")


if __name__ == "__main__":
    main()
