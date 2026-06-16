import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _require_datasets():
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install it with: pip install datasets"
        ) from exc
    return load_dataset


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            count += 1
    return count


def _truncate_text(text: Any, limit: int = 4000) -> str:
    s = str(text or '').strip()
    return s[:limit]


def _load_dataset_with_fallbacks(load_dataset: Any, task_type: str, candidates: List[Dict[str, Any]]) -> Any:
    last_exc: Optional[Exception] = None
    for candidate in candidates:
        dataset_name = candidate['name']
        config_name = candidate.get('config')
        try:
            print(f"[prepare] trying source={dataset_name} config={config_name} for {task_type}...")
            if config_name:
                return load_dataset(dataset_name, config_name)
            return load_dataset(dataset_name)
        except Exception as exc:
            last_exc = exc
            print(f"[prepare] source failed for {task_type}: {dataset_name} ({type(exc).__name__}: {exc})")
    if last_exc is None:
        raise RuntimeError(f'No dataset candidates configured for task={task_type}')
    raise RuntimeError(f'All dataset sources failed for task={task_type}') from last_exc


def _sample_split(items: List[Dict[str, Any]], seed: int, per_task_limit: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rng.shuffle(items)
    total = len(items)
    final_limit = min(total, per_task_limit)
    train_n = min(int(final_limit * 0.6), final_limit)
    dev_n = min(int(final_limit * 0.2), max(final_limit - train_n, 0))
    test_n = min(int(final_limit * 0.2), max(final_limit - train_n - dev_n, 0))
    for idx, item in enumerate(items[:final_limit]):
        if idx < train_n:
            item['split'] = 'train'
        elif idx < train_n + dev_n:
            item['split'] = 'dev'
        elif idx < train_n + dev_n + test_n:
            item['split'] = 'test'
        else:
            item['split'] = 'extra'
    return items[:final_limit]


def _make_row(task_type: str, source_dataset: str, idx: int, instruction: str, user_input: str, reference: Any, expected_output_length: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    row = {
        'sample_id': f'{task_type}_{source_dataset}_{idx:04d}',
        'task_type': task_type,
        'instruction': instruction,
        'input': _truncate_text(user_input),
        'reference': reference,
        'security_level': 'public',
        'budget_level': 'medium',
        'expected_output_length': expected_output_length,
        'source_dataset': source_dataset,
    }
    if extra:
        row['metadata'] = extra
    return row


def _normalize_writingprompts(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    for idx, item in enumerate(split):
        prompt = item.get('prompt') or item.get('writing_prompt') or item.get('input') or item.get('text')
        story = item.get('story') or item.get('target') or item.get('output')
        if not prompt or not story:
            continue
        rows.append(_make_row('generation', 'writingprompts', idx, '请根据提示创作一段完整内容。', str(prompt), _truncate_text(story), 'long'))
        if len(rows) >= limit:
            break
    return rows


def _normalize_xsum(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    for idx, item in enumerate(split):
        doc = item.get('document') or item.get('text') or item.get('article')
        summ = item.get('summary') or item.get('target') or item.get('highlights')
        if not doc or not summ:
            continue
        rows.append(_make_row('summary', 'xsum', idx, '请将下面文本概括为简洁摘要。', str(doc), _truncate_text(summ, 1500), 'short'))
        if len(rows) >= limit:
            break
    return rows


def _extract_entities(tokens: List[str], tags: List[Any], names: Optional[List[str]] = None) -> List[Dict[str, str]]:
    entities: List[Dict[str, str]] = []
    cur_tokens: List[str] = []
    cur_label: Optional[str] = None
    for tok, tag in zip(tokens, tags):
        tag_name = names[tag] if names and isinstance(tag, int) and 0 <= tag < len(names) else str(tag)
        if tag_name.startswith('B-'):
            if cur_tokens and cur_label:
                entities.append({'text': ' '.join(cur_tokens), 'label': cur_label})
            cur_tokens = [tok]
            cur_label = tag_name[2:]
        elif tag_name.startswith('I-') and cur_label == tag_name[2:]:
            cur_tokens.append(tok)
        elif tag_name and tag_name != 'O':
            # Few-NERD supervised uses flat class labels instead of BIO tags.
            # Merge contiguous tokens with the same non-O label into one entity span.
            if cur_tokens and cur_label == tag_name:
                cur_tokens.append(tok)
            else:
                if cur_tokens and cur_label:
                    entities.append({'text': ' '.join(cur_tokens), 'label': cur_label})
                cur_tokens = [tok]
                cur_label = tag_name
        else:
            if cur_tokens and cur_label:
                entities.append({'text': ' '.join(cur_tokens), 'label': cur_label})
            cur_tokens = []
            cur_label = None
    if cur_tokens and cur_label:
        entities.append({'text': ' '.join(cur_tokens), 'label': cur_label})
    return entities


def _normalize_few_nerd(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    tag_names = None
    try:
        tag_names = split.features['ner_tags'].feature.names
    except Exception:
        tag_names = None
    for idx, item in enumerate(split):
        tokens = item.get('tokens') or item.get('words')
        tags = item.get('ner_tags') or item.get('tags')
        if not tokens or tags is None:
            continue
        entities = _extract_entities(list(tokens), list(tags), tag_names)
        if not entities:
            continue
        rows.append(_make_row('extraction', 'few_nerd', idx, '请抽取文本中的实体及其类别，返回结构化结果。', ' '.join(tokens), entities, 'short'))
        if len(rows) >= limit:
            break
    return rows


def _normalize_hotpotqa(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    for idx, item in enumerate(split):
        question = item.get('question')
        answer = item.get('answer')
        context = item.get('context')
        if not question or not answer:
            continue
        context_text = ''
        if isinstance(context, dict):
            titles = context.get('title') or []
            sentences = context.get('sentences') or []
            chunks = []
            for title, sent_group in list(zip(titles, sentences))[:3]:
                joined = ' '.join(sent_group) if isinstance(sent_group, list) else str(sent_group)
                chunks.append(f'[{title}] {joined}')
            context_text = '\n'.join(chunks)
        prompt = f'Context:\n{context_text}\n\nQuestion: {question}' if context_text else str(question)
        rows.append(_make_row('qa', 'hotpotqa', idx, '请根据给定上下文回答问题。', prompt, _truncate_text(answer, 1000), 'medium'))
        if len(rows) >= limit:
            break
    return rows


def _normalize_clinc150(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    label_names = None
    for idx, item in enumerate(split):
        text = item.get('text') or item.get('utterance') or item.get('sentence')
        label = item.get('intent') if 'intent' in item else item.get('label')
        if not text or label is None:
            continue
        if isinstance(label, int):
            if label_names is None:
                try:
                    label_names = split.features['intent'].names
                except Exception:
                    try:
                        label_names = split.features['label'].names
                    except Exception:
                        label_names = None
            label = label_names[label] if label_names and 0 <= label < len(label_names) else label
        rows.append(_make_row('classification', 'clinc150', idx, '请判断下面用户输入属于哪类意图。', str(text), str(label), 'short'))
        if len(rows) >= limit:
            break
    return rows


def _normalize_gsm8k(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    for idx, item in enumerate(split):
        question = item.get('question')
        answer = item.get('answer')
        if not question or not answer:
            continue
        rows.append(_make_row('reasoning', 'gsm8k', idx, '请解答下面的问题，并给出最终答案。', str(question), _truncate_text(answer, 1500), 'medium'))
        if len(rows) >= limit:
            break
    return rows


def _normalize_mbpp(ds: Any, limit: int) -> List[Dict[str, Any]]:
    rows = []
    split = ds['train'] if 'train' in ds else next(iter(ds.values()))
    for idx, item in enumerate(split):
        text = item.get('text') or item.get('prompt')
        code = item.get('code') or item.get('reference_code')
        tests = item.get('test_list') or item.get('tests') or []
        if not text or not code:
            continue
        rows.append(_make_row('codegen', 'mbpp', idx, '请根据需求编写 Python 函数。', str(text), _truncate_text(code, 3000), 'medium', {'tests': tests}))
        if len(rows) >= limit:
            break
    return rows


DATASET_LOADERS = {
    'generation': {
        'sources': [
            {'name': 'euclaise/writingprompts'},
        ],
        'normalizer': _normalize_writingprompts,
    },
    'summary': {
        'sources': [
            {'name': 'EdinburghNLP/xsum'},
            {'name': 'xsum'},
            {'name': 'GEM/xsum'},
        ],
        'normalizer': _normalize_xsum,
    },
    'extraction': {
        'sources': [
            {'name': 'DFKI-SLT/few-nerd', 'config': 'supervised'},
            {'name': 'DFKI-SLT/few-nerd', 'config': 'inter'},
            {'name': 'DFKI-SLT/few-nerd', 'config': 'intra'},
        ],
        'normalizer': _normalize_few_nerd,
    },
    'qa': {
        'sources': [
            {'name': 'hotpotqa/hotpot_qa', 'config': 'distractor'},
            {'name': 'hotpot_qa', 'config': 'distractor'},
        ],
        'normalizer': _normalize_hotpotqa,
    },
    'classification': {
        'sources': [
            {'name': 'contemmcm/clinc150'},
            {'name': 'DeepPavlov/clinc150'},
        ],
        'normalizer': _normalize_clinc150,
    },
    'reasoning': {
        'sources': [
            {'name': 'openai/gsm8k', 'config': 'main'},
            {'name': 'gsm8k', 'config': 'main'},
        ],
        'normalizer': _normalize_gsm8k,
    },
    'codegen': {
        'sources': [
            {'name': 'google-research-datasets/mbpp'},
            {'name': 'mbpp'},
        ],
        'normalizer': _normalize_mbpp,
    },
}


def build_unified_datasets(out_dir: Path, seed: int, per_task_limit: int, calibration_per_task: int) -> None:
    load_dataset = _require_datasets()
    unified: Dict[str, List[Dict[str, Any]]] = {}
    calibration_rows: List[Dict[str, Any]] = []
    source_manifest: Dict[str, str] = {}

    for task_type, cfg in DATASET_LOADERS.items():
        sources = cfg['sources']
        normalizer = cfg['normalizer']
        print(f'[prepare] loading sources for {task_type}...')
        ds = _load_dataset_with_fallbacks(load_dataset, task_type, sources)
        source_manifest[task_type] = ', '.join([f"{x['name']}:{x.get('config', '')}" for x in sources])
        rows = normalizer(ds, per_task_limit)
        rows = _sample_split(rows, seed, per_task_limit)
        unified[task_type] = rows
        _write_jsonl(out_dir / f'{task_type}.jsonl', rows)
        calibration_rows.extend(rows[: min(calibration_per_task, len(rows))])
        print(f"[prepare] wrote {len(rows)} rows for {task_type}; calibration={min(calibration_per_task, len(rows))}")

    _write_jsonl(out_dir / 'calibration_v1.jsonl', calibration_rows)
    manifest = {
        'seed': seed,
        'per_task_limit': per_task_limit,
        'calibration_per_task': calibration_per_task,
        'tasks': {k: len(v) for k, v in unified.items()},
        'calibration_count': len(calibration_rows),
        'source_candidates': source_manifest,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[prepare] done')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, default='datasets_unified')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--per_task_limit', type=int, default=500)
    parser.add_argument('--calibration_per_task', type=int, default=30)
    args = parser.parse_args()
    build_unified_datasets(Path(args.out_dir), args.seed, args.per_task_limit, args.calibration_per_task)

