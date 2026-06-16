import json
import os
import random
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI


@dataclass
class ModelSpec:
    model_id: str
    provider: str
    enabled: bool
    api_key_env: str
    base_url_env: str
    model_name_env: str
    timeout_env: str
    max_tokens_env: str
    capabilities: List[str]
    cost_tier: str
    security_scope: List[str]
    default_max_tokens: int


class ModelPoolRuntime:
    def __init__(self, config_path: str = 'configs/model_registry.json') -> None:
        load_dotenv(override=True)
        raw = json.loads(Path(config_path).read_text(encoding='utf-8-sig'))
        self.default_budget = raw.get('default_budget', 'medium')
        self.max_retries = max(0, int(os.getenv('MODEL_POOL_MAX_RETRIES', '2').strip() or '2'))
        self.retry_base_sleep = max(0.1, float(os.getenv('MODEL_POOL_RETRY_BASE_SLEEP_SEC', '1.0').strip() or '1.0'))
        self.specs: Dict[str, ModelSpec] = {}
        for item in raw.get('models', []):
            spec = ModelSpec(**item)
            self.specs[spec.model_id] = spec

    def list_enabled_models(self, include_codegen: bool = False) -> List[ModelSpec]:
        out = []
        for spec in self.specs.values():
            if not spec.enabled:
                continue
            if spec.model_id == 'qwen_coder' and not include_codegen:
                continue
            out.append(spec)
        return out

    def get_spec(self, model_id: str) -> ModelSpec:
        return self.specs[model_id]

    def get_resolved_config(self, model_id: str) -> Dict[str, Any]:
        spec = self.get_spec(model_id)
        model_name = os.getenv(spec.model_name_env, '').strip()
        api_key = os.getenv(spec.api_key_env, '').strip()
        base_url = os.getenv(spec.base_url_env, '').strip()
        timeout = int(os.getenv(spec.timeout_env, str(spec.default_max_tokens or 60)).strip() or '60')
        max_tokens = int(os.getenv(spec.max_tokens_env, str(spec.default_max_tokens)).strip() or str(spec.default_max_tokens))
        return {
            'model_id': model_id,
            'provider': spec.provider,
            'model_name': model_name,
            'api_key': api_key,
            'base_url': base_url,
            'timeout': timeout,
            'max_tokens': max_tokens,
        }

    def validate_model(self, model_id: str) -> None:
        cfg = self.get_resolved_config(model_id)
        if not cfg['model_name']:
            raise ValueError(f'model_name missing for {model_id}')
        if not cfg['api_key']:
            raise ValueError(f'api_key missing for {model_id}')
        if cfg['provider'] != 'gemini_rest' and not cfg['base_url']:
            raise ValueError(f'base_url missing for {model_id}')

    def build_prompt(self, task_type: str, instruction: str, user_input: str, meta: Optional[Dict[str, Any]] = None) -> str:
        extra = ''
        if meta:
            extra = json.dumps(meta, ensure_ascii=False)
        return f'Task: {task_type}\nInstruction: {instruction}\nInput:\n{user_input}\nMetadata: {extra}\nReturn only the best possible answer.'

    def normalize_response(self, provider: str, payload: Any) -> str:
        if provider == 'gemini_rest':
            candidates = payload.get('candidates') or []
            if not candidates:
                return ''
            parts = candidates[0].get('content', {}).get('parts', [])
            return '\n'.join(str(p.get('text', '')) for p in parts if p.get('text'))
        if hasattr(payload, 'choices'):
            parts: List[str] = []
            for choice in payload.choices:
                msg = getattr(choice, 'message', None)
                if msg is not None:
                    content = getattr(msg, 'content', '')
                    if isinstance(content, str):
                        parts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get('text'):
                                parts.append(str(item['text']))
            return '\n'.join(parts).strip()
        return str(payload)

    def _collect_stream_text(self, stream: Any) -> Dict[str, Any]:
        reasoning_parts: List[str] = []
        answer_parts: List[str] = []
        usage_obj = None
        for chunk in stream:
            usage_obj = getattr(chunk, 'usage', usage_obj)
            if not getattr(chunk, 'choices', None):
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, 'reasoning_content', None)
            content = getattr(delta, 'content', None)
            if reasoning:
                reasoning_parts.append(str(reasoning))
            if content:
                answer_parts.append(str(content))
        return {
            'response_text': ''.join(answer_parts).strip() or ''.join(reasoning_parts).strip(),
            'reasoning_text': ''.join(reasoning_parts).strip(),
            'usage': usage_obj,
        }

    def estimate_cost(self, model_id: str, input_text: str, output_text_or_budget: Any = None) -> Dict[str, Any]:
        spec = self.get_spec(model_id)
        in_tokens = max(1, len(str(input_text or '')) // 4)
        if isinstance(output_text_or_budget, str):
            out_tokens = max(1, len(output_text_or_budget) // 4)
        else:
            out_tokens = 256
        tier_multiplier = {'low': 1.0, 'mid': 2.5, 'high': 4.0}.get(spec.cost_tier, 2.0)
        cost_usd = round((in_tokens + out_tokens) * 0.0000005 * tier_multiplier, 8)
        return {'estimated_input_tokens': in_tokens, 'estimated_output_tokens': out_tokens, 'estimated_cost_usd': cost_usd}

    def _invoke_openai_compat(self, cfg: Dict[str, Any], prompt: str) -> Dict[str, Any]:
        client = OpenAI(api_key=cfg['api_key'], base_url=cfg['base_url'], timeout=cfg['timeout'])
        extra_body: Dict[str, Any] = {}
        model_name = str(cfg.get('model_name', '') or '').lower()
        # GLM models default to dynamic thinking; disabling it avoids cases where
        # reasoning_content is populated but visible content is empty.
        if model_name.startswith('glm-'):
            extra_body = {'thinking': {'type': 'disabled'}}
        if 'qwq' in str(cfg['model_name']).lower():
            resp = client.chat.completions.create(
                model=cfg['model_name'],
                messages=[{'role': 'user', 'content': prompt}],
                stream=True,
                max_tokens=cfg['max_tokens'],
                extra_body=extra_body or None,
            )
            stream_payload = self._collect_stream_text(resp)
            text = stream_payload['response_text']
            usage = stream_payload.get('usage')
            return {
                'response_text': text,
                'input_tokens': getattr(usage, 'prompt_tokens', None) if usage is not None else None,
                'output_tokens': getattr(usage, 'completion_tokens', None) if usage is not None else None,
                'raw': stream_payload,
            }
        resp = client.chat.completions.create(
            model=cfg['model_name'],
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.2,
            max_tokens=cfg['max_tokens'],
            extra_body=extra_body or None,
        )
        text = self.normalize_response('openai_compat', resp)
        usage = getattr(resp, 'usage', None)
        return {
            'response_text': text,
            'input_tokens': getattr(usage, 'prompt_tokens', None),
            'output_tokens': getattr(usage, 'completion_tokens', None),
            'raw': resp,
        }

    def _invoke_gemini(self, cfg: Dict[str, Any], prompt: str) -> Dict[str, Any]:
        url = f"{cfg['base_url'].rstrip('/')}/{cfg['model_name']}:generateContent?key={cfg['api_key']}"
        body = json.dumps({
            'contents': [{'parts': [{'text': prompt}]}],
            'generationConfig': {'temperature': 0.2, 'maxOutputTokens': cfg['max_tokens']},
        }).encode('utf-8')
        req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=cfg['timeout']) as resp:
            payload = json.loads(resp.read().decode('utf-8'))
        text = self.normalize_response('gemini_rest', payload)
        usage = payload.get('usageMetadata', {})
        return {
            'response_text': text,
            'input_tokens': usage.get('promptTokenCount'),
            'output_tokens': usage.get('candidatesTokenCount'),
            'raw': payload,
        }

    def _is_retryable_error(self, exc: Exception) -> bool:
        text = f'{type(exc).__name__}: {exc}'.lower()
        markers = (
            'apiconnectionerror',
            'connection error',
            'connection reset',
            'timeout',
            'timed out',
            'temporarily unavailable',
            'server disconnected',
            'remote protocol error',
            'tls',
            'ssl',
            '429',
            '502',
            '503',
            '504',
        )
        return any(marker in text for marker in markers)

    def _format_error(self, exc: Exception) -> str:
        parts = [str(exc)]
        cause = getattr(exc, '__cause__', None)
        if cause is not None and str(cause):
            parts.append(f'cause={cause}')
        context = getattr(exc, '__context__', None)
        if context is not None and context is not cause and str(context):
            parts.append(f'context={context}')
        return ' | '.join(part for part in parts if part).strip()

    def invoke(
        self,
        model_id: str,
        task_type: str,
        prompt: str,
        meta: Optional[Dict[str, Any]] = None,
        max_tokens_override: Optional[int] = None,
        timeout_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        cfg = self.get_resolved_config(model_id)
        self.validate_model(model_id)
        if max_tokens_override is not None:
            cfg['max_tokens'] = max(1, int(max_tokens_override))
        if timeout_override is not None:
            cfg['timeout'] = max(1, int(timeout_override))
        started = time.perf_counter()
        last_exc: Optional[Exception] = None
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                if cfg['provider'] == 'gemini_rest':
                    result = self._invoke_gemini(cfg, prompt)
                else:
                    result = self._invoke_openai_compat(cfg, prompt)
                latency = time.perf_counter() - started
                cost = self.estimate_cost(model_id, prompt, result.get('response_text'))
                return {
                    'model_id': model_id,
                    'task_type': task_type,
                    'prompt_text': prompt,
                    'response_text': result.get('response_text', ''),
                    'input_tokens': result.get('input_tokens'),
                    'output_tokens': result.get('output_tokens'),
                    'latency_sec': round(latency, 4),
                    'cost_usd': cost['estimated_cost_usd'],
                    'success': True,
                    'error_type': '',
                    'error_message': '',
                    'score_raw': None,
                    'attempts': attempt,
                }
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts or not self._is_retryable_error(exc):
                    break
                sleep_s = min(12.0, self.retry_base_sleep * (2 ** (attempt - 1)) + random.uniform(0.0, 0.35))
                time.sleep(sleep_s)

        latency = time.perf_counter() - started
        assert last_exc is not None
        return {
            'model_id': model_id,
            'task_type': task_type,
            'prompt_text': prompt,
            'response_text': '',
            'input_tokens': None,
            'output_tokens': None,
            'latency_sec': round(latency, 4),
            'cost_usd': None,
            'success': False,
            'error_type': type(last_exc).__name__,
            'error_message': self._format_error(last_exc),
            'score_raw': None,
            'attempts': attempts,
        }
