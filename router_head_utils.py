import re
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


ROUTER_HEAD_FEATURES: List[str] = [
    "score_base",
    "consistency_sim",
    "top1_sim",
    "neighbor_disagreement",
    "boundary_uncertainty",
    "weak_confidence",
    "fmt_bad",
    "inv_conf",
    "score_x_invconf",
    "dis_x_boundary",
    "is_slow",
    "is_fast_strong",
    "ds_gsm8k",
    "ds_mmlu",
    "ds_mbpp",
]


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, float) and np.isnan(x):
            return default
        return float(x)
    except Exception:
        return default


def is_format_compliant(text: str, eval_mode: str) -> bool:
    mode = (eval_mode or "").strip().lower()
    s = str(text or "").strip()
    if not s:
        return False
    if mode == "exact_match_number":
        return re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", s.replace(",", "")) is not None
    if mode == "exact_match_letter":
        return re.fullmatch(r"\s*[A-Da-d]\s*\.?\s*", s) is not None
    return True


def build_router_head_feature_dict(row: Dict[str, Any]) -> Dict[str, float]:
    weak_conf = _safe_float(row.get("weak_confidence"), 0.0)
    score_base = _safe_float(row.get("score_base"), -1.0)
    neighbor_disagreement = _safe_float(row.get("neighbor_disagreement"), -1.0)
    boundary_uncertainty = _safe_float(row.get("boundary_uncertainty"), -1.0)
    dataset = str(row.get("dataset", "")).strip().lower()
    fast_path = str(row.get("fast_path_decision", "")).strip().lower()
    fmt_bad = 0.0
    eval_mode = str(row.get("evaluation_mode", "")).strip().lower()
    weak_raw = str(row.get("weak_answer_raw", ""))
    if eval_mode in {"exact_match_number", "exact_match_letter"} and (not is_format_compliant(weak_raw, eval_mode)):
        fmt_bad = 1.0

    out = {
        "score_base": score_base,
        "consistency_sim": _safe_float(row.get("consistency_sim"), -1.0),
        "top1_sim": _safe_float(row.get("top1_sim"), -1.0),
        "neighbor_disagreement": neighbor_disagreement,
        "boundary_uncertainty": boundary_uncertainty,
        "weak_confidence": weak_conf,
        "fmt_bad": fmt_bad,
        "inv_conf": 1.0 - weak_conf,
        "score_x_invconf": max(0.0, score_base) * (1.0 - weak_conf),
        "dis_x_boundary": max(0.0, neighbor_disagreement) * max(0.0, boundary_uncertainty),
        "is_slow": 1.0 if fast_path == "slow" else 0.0,
        "is_fast_strong": 1.0 if fast_path == "strong" else 0.0,
        "ds_gsm8k": 1.0 if dataset == "gsm8k" else 0.0,
        "ds_mmlu": 1.0 if dataset == "mmlu" else 0.0,
        "ds_mbpp": 1.0 if dataset == "mbpp" else 0.0,
    }
    return out


def feature_dict_to_array(feat: Dict[str, float]) -> np.ndarray:
    return np.array([_safe_float(feat.get(name), -1.0) for name in ROUTER_HEAD_FEATURES], dtype=np.float32)


def build_feature_frame(rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([build_router_head_feature_dict(r) for r in rows], columns=ROUTER_HEAD_FEATURES)
