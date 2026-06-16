import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import joblib

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from health_check_models import run_health_check
from model_pool_runtime import ModelPoolRuntime

ALPHA_DEFAULT = 1.0
BETA_DEFAULT = 0.35
GAMMA_DEFAULT = 0.15
POLICY_PATH_DEFAULT = 'configs/router_policy_v3.json'
LEARNED_HEAD_FEATURES = [
    'route_token_estimate',
    'candidate_rank',
    'candidate_score',
    'candidate_quality',
    'candidate_cost_usd',
    'candidate_latency_sec',
    'candidate_is_top1',
    'is_cost_low',
    'is_cost_mid',
    'is_cost_high',
    'task_classification',
    'task_extraction',
    'task_generation',
    'task_qa',
    'task_reasoning',
    'task_summary',
    'complexity_easy',
    'complexity_medium',
    'complexity_hard',
]


def _collapsed_complexity_bucket(complexity: str) -> str:
    value = str(complexity or '').strip().lower()
    if value in {'trivial', 'simple', 'easy'}:
        return 'easy'
    if value == 'hard':
        return 'hard'
    return 'medium'


def _policy_complexity_key(complexity: str) -> str:
    value = str(complexity or '').strip().lower()
    if value in {'trivial', 'simple'}:
        return 'easy'
    return value or 'medium'


def _is_simple_reasoning_sample(features: Dict[str, Any]) -> bool:
    token_est = int(_safe_float(features.get('token_estimate'), 0.0))
    digit_count = int(_safe_float(features.get('digit_count'), 0.0))
    reasoning_markers = int(_safe_float(features.get('reasoning_markers'), 0.0))
    operation_markers = int(_safe_float(features.get('operation_markers'), 0.0))
    step_markers = int(_safe_float(features.get('step_markers'), 0.0))
    multihop_markers = int(_safe_float(features.get('multihop_markers'), 0.0))
    source_dataset = str(features.get('source_dataset', '') or '').lower()

    short_direct = (
        token_est <= 95
        and digit_count <= 4
        and reasoning_markers <= 2
        and operation_markers <= 1
        and step_markers <= 1
        and multihop_markers <= 1
    )
    compact_arith = token_est <= 70 and digit_count <= 4 and reasoning_markers <= 1 and step_markers == 0 and multihop_markers == 0
    gsm8k_friendly = source_dataset == 'gsm8k' and short_direct
    return short_direct or compact_arith or gsm8k_friendly


def load_registry() -> Dict[str, Any]:
    return json.loads(Path('configs/model_registry.json').read_text(encoding='utf-8-sig'))


def load_policy(path: str = POLICY_PATH_DEFAULT) -> Dict[str, Any]:
    policy_path = Path(path)
    if not policy_path.exists():
        return {}
    return json.loads(policy_path.read_text(encoding='utf-8-sig'))


def load_profile_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Profile summary not found: {path}')
    return pd.read_csv(path)


def load_bucketed_profiles(bucket_dir: Path) -> Dict[str, pd.DataFrame]:
    task_path = bucket_dir / 'task_profile_summary.csv'
    bucket_path = bucket_dir / 'bucket_profile_summary.csv'
    if not task_path.exists() or not bucket_path.exists():
        raise FileNotFoundError(f'Bucketed profile files not found under: {bucket_dir}')
    task_df = pd.read_csv(task_path)
    bucket_df = pd.read_csv(bucket_path)
    if 'use_bucket_profile' in bucket_df.columns:
        bucket_df['use_bucket_profile'] = bucket_df['use_bucket_profile'].astype(str).str.lower().isin({'true', '1', 'yes'})
    else:
        bucket_df['use_bucket_profile'] = False
    for col in ['task_type', 'source_dataset', 'route_complexity', 'model_id']:
        if col in bucket_df.columns:
            bucket_df[col] = bucket_df[col].astype(str).str.strip().str.lower()
        if col in task_df.columns:
            task_df[col] = task_df[col].astype(str).str.strip().str.lower()
    return {'task': task_df, 'bucket': bucket_df}


def _resolve_profile_summary(
    task_type: str,
    summary_df: pd.DataFrame,
    sample_features: Optional[Dict[str, Any]] = None,
    bucketed_profiles: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, str]:
    if not bucketed_profiles or not sample_features:
        return summary_df, 'task'
    task_key = str(task_type or '').strip().lower()
    source_key = str(sample_features.get('source_dataset', '') or '').strip().lower()
    complexity_key = str(sample_features.get('complexity', '') or '').strip().lower()
    bucket_df = bucketed_profiles.get('bucket')
    task_df = bucketed_profiles.get('task')
    if bucket_df is not None:
        bucket_rows = bucket_df[
            (bucket_df['task_type'] == task_key)
            & (bucket_df['source_dataset'] == source_key)
            & (bucket_df['route_complexity'] == complexity_key)
            & (bucket_df['use_bucket_profile'])
        ].copy()
        if not bucket_rows.empty:
            keep_cols = ['task_type', 'model_id', 'avg_cost_usd', 'avg_latency_sec', 'avg_quality', 'success_rate', 'avg_attempts']
            keep_cols = [c for c in keep_cols if c in bucket_rows.columns]
            return bucket_rows[keep_cols].copy(), 'bucket'
    if task_df is not None:
        task_rows = task_df[task_df['task_type'] == task_key].copy()
        if not task_rows.empty:
            return task_rows, 'task_fallback'
    return summary_df, 'task'


def classify_task(user_text: str) -> str:
    text = str(user_text or '').lower()
    if any(k in text for k in ['python', 'function', 'code', 'sql', 'javascript']):
        return 'codegen'
    if any(k in text for k in ['sum up', 'summary', 'abstract', 'tl;dr']):
        return 'summary'
    if any(k in text for k in ['extract', 'entity', 'json schema', 'structured output']):
        return 'extraction'
    if any(k in text for k in ['classify', 'intent', 'label', 'category']):
        return 'classification'
    if any(k in text for k in ['solve', 'math', 'reason step by step', 'calculate']):
        return 'reasoning'
    if any(k in text for k in ['story', 'novel', 'creative writing', 'poem']):
        return 'generation'
    return 'qa'


def _allowed(spec: Dict[str, Any], task_type: str, security_level: str, budget_level: str, include_codegen: bool, disabled_models: set[str] | None = None) -> bool:
    disabled_models = disabled_models or set()
    if not spec.get('enabled', False):
        return False
    if spec['model_id'] in disabled_models:
        return False
    if spec['model_id'] == 'qwen_coder' and not include_codegen:
        return False
    if security_level not in spec.get('security_scope', []):
        return False
    if task_type not in spec.get('capabilities', []) and not (task_type == 'qa' and 'reasoning' in spec.get('capabilities', [])):
        return False
    if budget_level == 'low' and spec.get('cost_tier') == 'high':
        return False
    return True


def _iter_with_progress(rows: List[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    total = len(rows)
    if tqdm is not None:
        return tqdm(rows, total=total, desc='router', unit='sample')

    def _fallback():
        for i, row in enumerate(rows, start=1):
            if i == 1 or i == total or i % 25 == 0:
                print(f'[router] {i}/{total}', file=sys.stderr, flush=True)
            yield row

    return _fallback()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == '':
            return default
        return float(value)
    except Exception:
        return default


def _normalize_latency(latency_sec: float) -> float:
    latency = max(0.0, float(latency_sec or 0.0))
    return min(3.0, latency / 20.0)


def _normalize_cost(cost_usd: float) -> float:
    cost = max(0.0, float(cost_usd or 0.0))
    return min(3.0, cost / 0.001)


def _estimate_tokens(text: str) -> int:
    return max(1, len(str(text or '')) // 4)


def _extract_sample_features(row: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    instruction = str(row.get('instruction', '') or '')
    user_input = str(row.get('input', '') or '')
    combined = f'{instruction}\n{user_input}'.strip()
    combined_lower = combined.lower()
    source_dataset = str(row.get('source_dataset', '') or '').lower()
    token_est = _estimate_tokens(combined)
    line_count = user_input.count('\n') + 1 if user_input else 0
    digit_count = sum(ch.isdigit() for ch in combined)
    upper_count = sum(ch.isupper() for ch in combined)
    punct_count = len(re.findall(r'[:;{}\[\]()`=]', combined))
    context_sections = combined.count('[')
    sentence_count = len([x for x in re.split(r'[.!?]\s+|\n', user_input) if str(x).strip()])
    constraint_markers = len(re.findall(r'\b(must|only|exactly|return|format|steps?|限制|必须|仅|只返回|格式)\b', combined_lower))
    reasoning_markers = len(
        re.findall(
            r'\b(total|remaining|left|after|before|twice|half|double|triple|each|per|ratio|average|difference|sum|altogether|more than|less than)\b',
            combined_lower,
        )
    )
    operation_markers = len(
        re.findall(
            r'\b(plus|minus|times|multiplied|divide|divided|share|split|equal|equals|percent|percentage|fraction|third|quarter)\b',
            combined_lower,
        )
    )
    step_markers = len(
        re.findall(
            r'\b(first|second|third|then|next|finally|initially|start|begins?|ends?|now)\b',
            combined_lower,
        )
    )
    multihop_markers = len(
        re.findall(
            r'\b(which|who|where|when|according to|based on|first|second|then|finally|because|therefore|同时|然后|最后|根据|因此)\b',
            combined_lower,
        )
    )
    structure_markers = len(re.findall(r'[\{\}\[\]:,"]', combined))
    quote_markers = combined.count('"') + combined.count("'")
    has_context = 'context:' in combined_lower
    has_json_signal = any(k in combined_lower for k in ['json', '{', '}', 'schema', 'fields'])
    has_code_signal = any(k in combined_lower for k in ['def ', 'class ', 'python', 'sql', 'javascript', 'function'])
    expected_output_length = str(row.get('expected_output_length', 'medium') or 'medium').lower()

    score = 0.0
    if task_type == 'classification':
        score += 0.08
        score += min(token_est / 260.0, 0.22)
        score += min(constraint_markers * 0.04, 0.12)
        score += min(multihop_markers * 0.015, 0.08)
        if line_count <= 3 and token_est <= 80:
            score -= 0.18
        if token_est <= 40 and constraint_markers == 0:
            score -= 0.08
    elif task_type == 'extraction':
        score += 0.18
        score += min(token_est / 420.0, 0.34)
        score += min(context_sections * 0.04, 0.14)
        if has_json_signal:
            score += 0.14
        score += min(structure_markers / 120.0, 0.14)
        score += min(line_count / 35.0, 0.08)
    elif task_type == 'summary':
        score += 0.22
        score += min(token_est / 1000.0, 0.36)
        score += min(sentence_count / 45.0, 0.16)
        score += min(multihop_markers * 0.015, 0.08)
        if expected_output_length == 'short':
            score -= 0.05
        if token_est >= 700:
            score += 0.1
    elif task_type == 'qa':
        score += 0.26
        score += min(token_est / 1050.0, 0.3)
        score += min(context_sections * 0.04, 0.18)
        score += 0.1 if has_context else 0.0
        score += min(multihop_markers * 0.02, 0.14)
        score += min(digit_count / 40.0, 0.08)
        if source_dataset == 'hotpotqa':
            score += 0.12
    elif task_type == 'generation':
        score += 0.2
        score += min(token_est / 360.0, 0.14)
        score += min(constraint_markers * 0.045, 0.16)
        score += min(quote_markers / 10.0, 0.08)
        if expected_output_length == 'long':
            score += 0.28
        if sentence_count >= 4:
            score += 0.08
        if token_est <= 80 and constraint_markers <= 1:
            score -= 0.06
    elif task_type == 'reasoning':
        score += 0.18
        score += min(token_est / 320.0, 0.14)
        score += min(digit_count / 16.0, 0.22)
        score += min(constraint_markers * 0.03, 0.1)
        score += min(reasoning_markers * 0.025, 0.22)
        score += min(operation_markers * 0.02, 0.12)
        score += min(step_markers * 0.025, 0.12)
        score += min(multihop_markers * 0.015, 0.1)
        if source_dataset == 'gsm8k':
            score += 0.06
        is_one_step_arith = (
            digit_count <= 4
            and token_est <= 95
            and reasoning_markers <= 2
            and step_markers <= 1
            and multihop_markers <= 1
        )
        if is_one_step_arith:
            score -= 0.22
        elif digit_count <= 2 and reasoning_markers <= 2 and token_est < 80:
            score -= 0.1
        if step_markers >= 2:
            score += 0.08
        if multihop_markers >= 2:
            score += 0.06
    elif task_type == 'codegen':
        score += 0.32
        score += min(token_est / 260.0, 0.2)
        score += min(punct_count / 28.0, 0.18)
        score += 0.18 if has_code_signal else 0.0

    if has_json_signal:
        score += 0.04
    if has_code_signal and task_type != 'codegen':
        score += 0.04

    if task_type == 'reasoning':
        if score < 0.5:
            complexity = 'simple'
        elif score < 0.76:
            complexity = 'medium'
        else:
            complexity = 'hard'
    else:
        if score < 0.34:
            complexity = 'easy'
        elif score < 0.7:
            complexity = 'medium'
        else:
            complexity = 'hard'

    return {
        'source_dataset': source_dataset,
        'token_estimate': token_est,
        'line_count': line_count,
        'sentence_count': sentence_count,
        'context_sections': context_sections,
        'constraint_markers': constraint_markers,
        'reasoning_markers': reasoning_markers,
        'operation_markers': operation_markers,
        'step_markers': step_markers,
        'multihop_markers': multihop_markers,
        'structure_markers': structure_markers,
        'digit_count': digit_count,
        'upper_count': upper_count,
        'expected_output_length': expected_output_length,
        'complexity': complexity,
        'complexity_score': round(score, 4),
        'has_context': has_context,
        'has_json_signal': has_json_signal,
        'has_code_signal': has_code_signal,
    }


def _cost_tier_bias(cost_tier: str, complexity: str, expected_output_length: str, policy: Dict[str, Any]) -> float:
    complexity_bias = policy.get('complexity_bias', {})
    output_bias = policy.get('output_length_bias', {})
    policy_key = _policy_complexity_key(complexity)
    score = _safe_float(complexity_bias.get(policy_key, {}).get(cost_tier), 0.0)
    score += _safe_float(output_bias.get(expected_output_length, {}).get(cost_tier), 0.0)
    return score


def _task_model_bias(task_type: str, model_id: str, policy: Dict[str, Any]) -> float:
    return _safe_float(policy.get('task_model_bias', {}).get(task_type, {}).get(model_id), 0.0)


def _feature_model_bias(task_type: str, model_id: str, features: Dict[str, Any], policy: Dict[str, Any]) -> float:
    score = 0.0
    if task_type == 'summary':
        if features['token_estimate'] >= 900 and model_id == 'glm_high':
            score += 0.04
        if features['token_estimate'] < 900 and model_id in {'glm_low', 'qwen35_flash'}:
            score += 0.1
    if task_type == 'qa' and features['has_context'] and model_id in {'glm_high', 'minimax_m27'}:
        score += 0.10
    if task_type == 'qa':
        is_simple_qa = (
            not features['has_context']
            and features['token_estimate'] <= 220
            and features.get('complexity') in {'easy', 'medium'}
        )
        if is_simple_qa:
            if model_id == 'glm_low':
                score += 0.22
            if model_id == 'minimax_m27':
                score += 0.12
            if model_id == 'glm_high':
                score += 0.04
            if model_id == 'qwq_plus':
                score -= 0.16
            if model_id == 'qwen35_flash':
                score -= 0.08
    if task_type == 'classification' and features['token_estimate'] <= 120 and model_id in {'glm_low', 'qwen35_flash'}:
        score += 0.14
    if task_type == 'classification':
        if model_id == 'glm_low':
            score += 0.12
        if model_id == 'qwen35_flash' and features['token_estimate'] <= 64:
            score += 0.04
        if model_id in {'glm_high', 'qwq_plus'}:
            score -= 0.12
    if task_type == 'extraction' and features['has_json_signal'] and model_id in {'glm_low', 'glm_high'}:
        score += 0.12
    if task_type == 'generation' and features['expected_output_length'] == 'long':
        if model_id in {'qwq_plus', 'minimax_m27'}:
            score += 0.2
        if model_id == 'glm_high':
            score += 0.04
        if model_id in {'glm_low', 'qwen35_flash'}:
            score -= 0.22
    if task_type == 'generation' and features['complexity'] == 'medium' and model_id in {'qwq_plus', 'minimax_m27'}:
        score += 0.08
    if task_type == 'reasoning' and features['digit_count'] >= 4 and model_id in {'qwq_plus', 'minimax_m27', 'glm_high'}:
        score += 0.14
    if task_type == 'reasoning':
        complexity = str(features.get('complexity', 'medium')).lower()
        source_dataset = str(features.get('source_dataset', '') or '').lower()
        is_simple_reasoning = complexity == 'simple' or _is_simple_reasoning_sample(features)
        if is_simple_reasoning:
            if model_id == 'qwen35_flash':
                score += 0.78
            if model_id in {'minimax_m27', 'glm_high'}:
                score += 0.08
            if model_id == 'glm_low':
                score += 0.02
            if model_id == 'qwq_plus':
                score -= 0.58
        elif complexity == 'medium':
            if model_id == 'qwen35_flash' and features.get('token_estimate', 0) <= 140:
                score += 0.18
            if model_id in {'minimax_m27', 'glm_high'}:
                score += 0.08
            if model_id == 'qwq_plus' and features.get('step_markers', 0) <= 1 and features.get('multihop_markers', 0) <= 1:
                score -= 0.06
        elif complexity == 'hard':
            if model_id == 'qwq_plus':
                score += 0.22
            if model_id == 'qwen35_flash':
                score -= 0.18
        if source_dataset == 'gsm8k' and complexity != 'hard':
            if model_id == 'qwen35_flash':
                score += 0.1
            if model_id == 'qwq_plus':
                score -= 0.12
    if task_type == 'codegen' and features['has_code_signal'] and model_id in {'qwen_coder', 'glm_high'}:
        score += 0.18
    return score


def _apply_policy_overrides(candidates: List[Dict[str, Any]], task_type: str, features: Dict[str, Any], policy: Dict[str, Any]) -> List[Dict[str, Any]]:
    adjusted: List[Dict[str, Any]] = []
    for item in candidates:
        score = _safe_float(item.get('score'), 0.0)
        score += _task_model_bias(task_type, item['model_id'], policy)
        score += _cost_tier_bias(item['cost_tier'], features['complexity'], features['expected_output_length'], policy)
        score += _feature_model_bias(task_type, item['model_id'], features, policy)
        new_item = dict(item)
        new_item['score'] = round(score, 4)
        new_item['complexity'] = features['complexity']
        new_item['token_estimate'] = features['token_estimate']
        adjusted.append(new_item)
    adjusted.sort(key=lambda x: (-x['score'], x['cost_usd'], x['latency_sec']))

    # For exact-answer tasks, prefer cheaper candidates when they are near-optimal.
    if task_type in {'classification', 'qa', 'reasoning'} and adjusted:
        best_score = max(_safe_float(x.get('score'), 0.0) for x in adjusted)
        score_margin = {
            'classification': 0.28,
            'qa': 0.10,
            'reasoning': 0.10,
        }.get(task_type, 0.08)
        quality_margin = {
            'classification': 0.20,
            'qa': 0.08,
            'reasoning': 0.08,
        }.get(task_type, 0.08)
        best_quality = max(_safe_float(x.get('quality'), 0.0) for x in adjusted)
        preferred = []
        others = []
        for item in adjusted:
            score_close = _safe_float(item.get('score'), 0.0) >= best_score - score_margin
            quality_close = _safe_float(item.get('quality'), 0.0) >= best_quality - quality_margin
            if score_close and quality_close:
                preferred.append(item)
            else:
                others.append(item)
        preferred.sort(key=lambda x: (x['cost_usd'], -_safe_float(x.get('quality'), 0.0), x['latency_sec']))
        others.sort(key=lambda x: (-x['score'], x['cost_usd'], x['latency_sec']))
        adjusted = preferred + others

    # Explicit budget-aware rule for simple/medium reasoning:
    # if qwen35_flash is accurate enough, try it first and use qwq_plus as fallback.
    if task_type == 'reasoning' and adjusted and features.get('complexity') in {'simple', 'medium'}:
        flash = next((x for x in adjusted if x.get('model_id') == 'qwen35_flash'), None)
        threshold = 0.90 if features.get('complexity') == 'medium' else 0.84
        if flash is not None and _safe_float(flash.get('quality'), 0.0) >= threshold:
            front = [flash]
            rest = [x for x in adjusted if x.get('model_id') != 'qwen35_flash']
            adjusted = front + rest
    return adjusted


def _is_empty_success(result: Dict[str, Any]) -> bool:
    if not result.get('success'):
        return False
    return not str(result.get('response_text', '') or '').strip()


def _should_block_model(result: Dict[str, Any]) -> bool:
    message = f"{result.get('error_type', '')} {result.get('error_message', '')}".lower()
    hard_markers = (
        'arrearage',
        'access denied',
        'permission',
        'invalid api key',
        'insufficient quota',
        'not support',
        'unsupported',
        'model not found',
    )
    return any(marker in message for marker in hard_markers)


def _run_preflight_or_raise(out_dir: Path, include_codegen: bool, disabled_models: set[str] | None = None) -> None:
    disabled_models = disabled_models or set()
    health_path = out_dir / 'model_health_preflight.json'
    rows = run_health_check(health_path, include_codegen=include_codegen, disabled_models=disabled_models)
    failed = [row for row in rows if (not row['success']) and row['model_id'] not in disabled_models]
    ok = len(rows) - len(failed)
    print(f'[router] preflight ok={ok}/{len(rows)} -> {health_path}')
    if failed:
        detail = ', '.join(f"{row['model_id']}:{row['error_type']}" for row in failed[:6])
        raise RuntimeError(f'Preflight failed for {len(failed)} model(s): {detail}')


def _load_existing_results(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    if not path.exists():
        return [], {}
    df = pd.read_csv(path)
    rows = df.to_dict(orient='records')
    index: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get('sample_id', '') or '').strip()
        if sample_id:
            index[sample_id] = row
    return rows, index


def _load_existing_blocked(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception:
        return {}
    return {}


def _write_router_artifacts(results: List[Dict[str, Any]], out_dir: Path, blocked_models: Dict[str, str]) -> None:
    pd.DataFrame(results).to_csv(out_dir / 'latest_router_results.csv', index=False, encoding='utf-8-sig')
    blocked_path = out_dir / 'blocked_models_runtime.json'
    blocked_path.write_text(json.dumps(blocked_models, ensure_ascii=False, indent=2), encoding='utf-8')


def recommend_model(
    task_type: str,
    budget_level: str,
    security_level: str,
    summary_df: pd.DataFrame,
    include_codegen: bool = False,
    alpha: float = ALPHA_DEFAULT,
    beta: float = BETA_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
    disabled_models: set[str] | None = None,
    policy: Optional[Dict[str, Any]] = None,
    sample_features: Optional[Dict[str, Any]] = None,
    bucketed_profiles: Optional[Dict[str, pd.DataFrame]] = None,
) -> List[Dict[str, Any]]:
    policy = policy or {}
    task_weight = policy.get('task_weight_overrides', {}).get(task_type, {})
    alpha = _safe_float(task_weight.get('alpha'), alpha)
    beta = _safe_float(task_weight.get('beta'), beta)
    gamma = _safe_float(task_weight.get('gamma'), gamma)
    registry = load_registry()['models']
    resolved_summary_df, profile_mode = _resolve_profile_summary(task_type, summary_df, sample_features=sample_features, bucketed_profiles=bucketed_profiles)
    sub = resolved_summary_df[resolved_summary_df['task_type'].astype(str).str.strip().str.lower() == str(task_type).strip().lower()].copy()
    model_metrics = {row['model_id']: row for _, row in sub.iterrows()}
    candidates: List[Dict[str, Any]] = []
    for spec in registry:
        if not _allowed(spec, task_type, security_level, budget_level, include_codegen, disabled_models=disabled_models):
            continue
        metrics = model_metrics.get(spec['model_id'])
        quality = float(metrics['avg_quality']) if metrics is not None else {'low': 0.55, 'mid': 0.68, 'high': 0.78}.get(spec['cost_tier'], 0.6)
        cost = float(metrics['avg_cost_usd']) if metrics is not None and pd.notna(metrics['avg_cost_usd']) else {'low': 0.00025, 'mid': 0.00065, 'high': 0.0012}.get(spec['cost_tier'], 0.0005)
        latency = float(metrics['avg_latency_sec']) if metrics is not None and pd.notna(metrics['avg_latency_sec']) else {'low': 1.8, 'mid': 2.5, 'high': 3.8}.get(spec['cost_tier'], 2.5)
        score = alpha * quality - beta * _normalize_cost(cost) - gamma * _normalize_latency(latency)
        candidates.append({
            'model_id': spec['model_id'],
            'provider': spec['provider'],
            'cost_tier': spec['cost_tier'],
            'quality': round(quality, 4),
            'cost_usd': round(cost, 6),
            'latency_sec': round(latency, 4),
            'score': round(score, 4),
            'profile_mode': profile_mode,
        })
    candidates.sort(key=lambda x: (-x['score'], x['cost_usd'], x['latency_sec']))
    if policy and sample_features:
        candidates = _apply_policy_overrides(candidates, task_type, sample_features, policy)
    return candidates


def _choose_best_candidate(
    runtime: ModelPoolRuntime,
    row: Dict[str, Any],
    task_type: str,
    candidates: List[Dict[str, Any]],
    blocked_models: Dict[str, str],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    prompt = runtime.build_prompt(task_type, row['instruction'], row['input'], row.get('metadata'))
    tried: List[Dict[str, Any]] = []
    final_result: Dict[str, Any] = {
        'success': False,
        'response_text': '',
        'error_type': 'NoCandidate',
        'error_message': 'No eligible candidate succeeded',
        'attempts': 0,
    }
    chosen_candidate: Optional[Dict[str, Any]] = None

    for candidate in candidates:
        model_id = candidate['model_id']
        if model_id in blocked_models:
            continue
        result = runtime.invoke(model_id, task_type, prompt, row.get('metadata'))
        if _should_block_model(result):
            blocked_models[model_id] = str(result.get('error_message', '') or result.get('error_type', ''))
        if _is_empty_success(result):
            result = dict(result)
            result['success'] = False
            result['error_type'] = 'EmptyResponse'
            result['error_message'] = 'Model returned an empty response'
        tried.append({
            'model_id': model_id,
            'success': result.get('success', False),
            'error_type': result.get('error_type', ''),
            'error_message': result.get('error_message', ''),
            'attempts': result.get('attempts', 1),
        })
        if result.get('success'):
            chosen_candidate = candidate
            final_result = result
            break
        final_result = result

    return chosen_candidate, final_result, tried


def _build_learned_head_frame(task_type: str, features: Dict[str, Any], candidates: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for rank, cand in enumerate(candidates, start=1):
        cost_tier = str(cand.get('cost_tier', '') or '').strip().lower()
        complexity = _collapsed_complexity_bucket(str(features.get('complexity', 'medium')))
        row = {
            'route_token_estimate': _safe_float(features.get('token_estimate'), 0.0),
            'candidate_rank': float(rank),
            'candidate_score': _safe_float(cand.get('score'), 0.0),
            'candidate_quality': _safe_float(cand.get('quality'), 0.0),
            'candidate_cost_usd': _safe_float(cand.get('cost_usd'), 0.0),
            'candidate_latency_sec': _safe_float(cand.get('latency_sec'), 0.0),
            'candidate_is_top1': 1.0 if rank == 1 else 0.0,
            'is_cost_low': 1.0 if cost_tier == 'low' else 0.0,
            'is_cost_mid': 1.0 if cost_tier == 'mid' else 0.0,
            'is_cost_high': 1.0 if cost_tier == 'high' else 0.0,
            'task_classification': 1.0 if task_type == 'classification' else 0.0,
            'task_extraction': 1.0 if task_type == 'extraction' else 0.0,
            'task_generation': 1.0 if task_type == 'generation' else 0.0,
            'task_qa': 1.0 if task_type == 'qa' else 0.0,
            'task_reasoning': 1.0 if task_type == 'reasoning' else 0.0,
            'task_summary': 1.0 if task_type == 'summary' else 0.0,
            'complexity_easy': 1.0 if complexity == 'easy' else 0.0,
            'complexity_medium': 1.0 if complexity == 'medium' else 0.0,
            'complexity_hard': 1.0 if complexity == 'hard' else 0.0,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=LEARNED_HEAD_FEATURES)


def _rerank_with_learned_head(
    task_type: str,
    features: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    learned_head: Any,
    enabled_tasks: set[str] | None = None,
) -> List[Dict[str, Any]]:
    if learned_head is None or not candidates:
        return candidates
    enabled_tasks = enabled_tasks or set()
    if enabled_tasks and task_type not in enabled_tasks:
        return candidates
    frame = _build_learned_head_frame(task_type, features, candidates)
    if hasattr(learned_head, 'predict_proba'):
        probs = learned_head.predict_proba(frame.to_numpy(dtype='float32'))
        scores = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else probs.ravel()
    else:
        scores = learned_head.predict(frame.to_numpy(dtype='float32'))
    reranked: List[Dict[str, Any]] = []
    for cand, learned_score in zip(candidates, scores):
        item = dict(cand)
        item['learned_score'] = round(float(learned_score), 6)
        reranked.append(item)
    reranked.sort(key=lambda x: (-_safe_float(x.get('learned_score'), 0.0), -_safe_float(x.get('score'), 0.0), x['cost_usd'], x['latency_sec']))
    return reranked


def run_router(
    input_path: Path,
    summary_path: Path,
    out_dir: Path,
    include_codegen: bool = False,
    disabled_models: set[str] | None = None,
    force_model: str = '',
    health_check: bool = True,
    policy_path: str = POLICY_PATH_DEFAULT,
    resume: bool = True,
    learned_head_path: str = '',
    learned_head_tasks: set[str] | None = None,
    bucket_profile_dir: str = '',
) -> None:
    policy = load_policy(policy_path)
    manual_disabled = {str(x).strip() for x in policy.get('manual_disabled_models', []) if str(x).strip()}
    disabled_models = set(disabled_models or set()) | manual_disabled
    runtime = ModelPoolRuntime()
    learned_head = joblib.load(learned_head_path) if learned_head_path else None
    learned_head_tasks = set(learned_head_tasks or set())
    bucketed_profiles = load_bucketed_profiles(Path(bucket_profile_dir)) if bucket_profile_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if health_check:
        _run_preflight_or_raise(out_dir, include_codegen=include_codegen, disabled_models=disabled_models)
    rows: List[Dict[str, Any]] = []
    with input_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    summary_df = load_profile_summary(summary_path)
    results_path = out_dir / 'latest_router_results.csv'
    blocked_path = out_dir / 'blocked_models_runtime.json'
    results, existing = _load_existing_results(results_path) if resume else ([], {})
    blocked_models = _load_existing_blocked(blocked_path) if resume else {}
    newly_written = 0
    for row in _iter_with_progress(rows):
        sample_id = str(row.get('sample_id', '') or '').strip()
        if resume and sample_id and sample_id in existing:
            continue
        task_type = row.get('task_type') or classify_task(row.get('instruction', '') + '\n' + row.get('input', ''))
        features = _extract_sample_features(row, task_type)
        candidates = recommend_model(
            task_type,
            row.get('budget_level', 'medium'),
            row.get('security_level', 'public'),
            summary_df,
            include_codegen=include_codegen,
            disabled_models=disabled_models | set(blocked_models.keys()),
            policy=policy,
            sample_features=features,
            bucketed_profiles=bucketed_profiles,
        )
        candidates = _rerank_with_learned_head(task_type, features, candidates, learned_head, enabled_tasks=learned_head_tasks)
        if force_model:
            forced = [c for c in candidates if c['model_id'] == force_model]
            candidates = forced if forced else candidates
        if not candidates:
            result_row = {
                'sample_id': row.get('sample_id', ''),
                'task_type': task_type,
                'budget_level': row.get('budget_level', 'medium'),
                'security_level': row.get('security_level', 'public'),
                'selected_model': '',
                'selected_provider': '',
                'selected_score': '',
                'selected_cost_usd': '',
                'selected_latency_sec': '',
                'route_top1_model': '',
                'route_complexity': features['complexity'],
                'route_token_estimate': features['token_estimate'],
                'route_fallback_used': False,
                'route_profile_mode': 'none',
                'candidate_json': json.dumps([], ensure_ascii=False),
                'tried_candidates_json': json.dumps([], ensure_ascii=False),
                'response_text': '',
                'success': False,
                'error_type': 'NoCandidate',
                'error_message': 'No eligible candidate after routing filters',
                'attempts': 0,
            }
            results.append(result_row)
            if sample_id:
                existing[sample_id] = result_row
            newly_written += 1
            _write_router_artifacts(results, out_dir, blocked_models)
            continue

        route_top1 = candidates[0]['model_id']
        chosen_candidate, final, tried = _choose_best_candidate(runtime, row, task_type, candidates, blocked_models)
        if chosen_candidate is None:
            chosen_candidate = candidates[0]
        result_row = {
            'sample_id': row.get('sample_id', ''),
            'task_type': task_type,
            'budget_level': row.get('budget_level', 'medium'),
            'security_level': row.get('security_level', 'public'),
            'selected_model': chosen_candidate['model_id'],
            'selected_provider': chosen_candidate['provider'],
            'selected_score': chosen_candidate['score'],
            'selected_cost_usd': chosen_candidate['cost_usd'],
            'selected_latency_sec': chosen_candidate['latency_sec'],
            'route_top1_model': route_top1,
            'route_complexity': features['complexity'],
            'route_token_estimate': features['token_estimate'],
            'route_fallback_used': chosen_candidate['model_id'] != route_top1,
            'route_profile_mode': str(chosen_candidate.get('profile_mode', 'task')),
            'candidate_json': json.dumps(candidates, ensure_ascii=False),
            'tried_candidates_json': json.dumps(tried, ensure_ascii=False),
            'response_text': final.get('response_text', ''),
            'success': final.get('success', False),
            'error_type': final.get('error_type', ''),
            'error_message': final.get('error_message', ''),
            'attempts': final.get('attempts', 1),
        }
        results.append(result_row)
        if sample_id:
            existing[sample_id] = result_row
        newly_written += 1
        _write_router_artifacts(results, out_dir, blocked_models)
    print(f'[router] done: wrote {len(results)} rows to {out_dir / "latest_router_results.csv"} (+{newly_written} this run)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_path', type=str, default='datasets_unified/calibration_v1.jsonl')
    parser.add_argument('--summary_path', type=str, default='artifacts_v2/profiling/profile_summary.csv')
    parser.add_argument('--out_dir', type=str, default='artifacts_v2/router')
    parser.add_argument('--include_codegen', action='store_true')
    parser.add_argument('--disable_models', type=str, default='')
    parser.add_argument('--force_model', type=str, default='')
    parser.add_argument('--skip_health_check', action='store_true')
    parser.add_argument('--policy_path', type=str, default=POLICY_PATH_DEFAULT)
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--learned_head_path', type=str, default='')
    parser.add_argument('--learned_head_tasks', type=str, default='')
    parser.add_argument('--bucket_profile_dir', type=str, default='')
    args = parser.parse_args()
    disabled_models = {m.strip() for m in args.disable_models.split(',') if m.strip()}
    learned_head_tasks = {t.strip() for t in args.learned_head_tasks.split(',') if t.strip()}
    run_router(
        Path(args.input_path),
        Path(args.summary_path),
        Path(args.out_dir),
        include_codegen=args.include_codegen,
        disabled_models=disabled_models,
        force_model=args.force_model.strip(),
        health_check=not args.skip_health_check,
        policy_path=args.policy_path,
        resume=not args.no_resume,
        learned_head_path=args.learned_head_path.strip(),
        learned_head_tasks=learned_head_tasks,
        bucket_profile_dir=args.bucket_profile_dir.strip(),
    )
