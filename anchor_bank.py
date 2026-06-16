import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from llm_backends.weak_llama_cpp import WeakLlamaCpp


SUPPORTED_DATASETS = {"gsm8k", "mmlu", "webqa", "mbpp"}


def _resolve_embedding_source(emb_model_name: str, emb_model_path: str) -> str:
	path = emb_model_path.strip()
	if path:
		if os.path.isdir(path):
			return path
		print(f"[WARN] EMB_MODEL_PATH not found, fallback to cache/name: {path}")

	hf_home = os.getenv("HF_HOME", "").strip()
	if hf_home:
		hub_root = os.path.join(hf_home, "hub")
	else:
		hub_root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")

	repo_dir = os.path.join(hub_root, "models--" + emb_model_name.replace("/", "--"))
	snapshots_dir = os.path.join(repo_dir, "snapshots")
	if os.path.isdir(snapshots_dir):
		candidates = []
		for d in os.listdir(snapshots_dir):
			s = os.path.join(snapshots_dir, d)
			if not os.path.isdir(s):
				continue
			# sentence-transformers 目录常见标记文件
			if os.path.isfile(os.path.join(s, "modules.json")) or os.path.isfile(os.path.join(s, "config.json")):
				candidates.append((os.path.getmtime(s), s))
		if candidates:
			candidates.sort(reverse=True)
			return candidates[0][1]

	return emb_model_name


def _resolve_embedding_device(emb_device: str) -> str:
	wanted = (emb_device or "auto").strip().lower()
	if wanted in {"cpu", "cuda"}:
		return wanted
	if wanted != "auto":
		print(f"[WARN] Unknown emb_device={emb_device}, fallback to auto")
	try:
		import torch  # type: ignore

		if torch.cuda.is_available():
			return "cuda"
	except Exception:
		pass
	return "cpu"


class RateLimiter:
	def __init__(self, qps: float):
		self.qps = float(qps)
		self.min_interval = 1.0 / self.qps if self.qps > 0 else 0.0
		self._lock = threading.Lock()
		self._last_t = 0.0

	def wait(self) -> None:
		if self.min_interval <= 0:
			return
		with self._lock:
			now = time.time()
			sleep_s = self.min_interval - (now - self._last_t)
			if sleep_s > 0:
				time.sleep(sleep_s)
			self._last_t = time.time()


def _safe_get_content(resp) -> str:
	try:
		c = resp.choices[0].message.content
		if c is not None:
			c_text = str(c).strip()
			if c_text:
				return c_text
	except Exception:
		pass

	# Some models may place text into reasoning_content while content is empty.
	try:
		rc = resp.choices[0].message.reasoning_content
		if rc is not None:
			rc_text = str(rc).strip()
			if rc_text:
				return rc_text
	except Exception:
		pass

	try:
		c = resp.choices[0].text
		if c is not None:
			return str(c).strip()
	except Exception:
		pass

	try:
		d = resp.model_dump()
		c = d["choices"][0].get("message", {}).get("content", None)
		if c is not None:
			c_text = str(c).strip()
			if c_text:
				return c_text
		rc = d["choices"][0].get("message", {}).get("reasoning_content", None)
		if rc is not None:
			rc_text = str(rc).strip()
			if rc_text:
				return rc_text
		c = d["choices"][0].get("text", None)
		if c is not None:
			return str(c).strip()
	except Exception:
		pass

	return ""


def _safe_get_usage(resp) -> Dict[str, Optional[int]]:
	usage = {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
	try:
		u = getattr(resp, "usage", None)
		if u is not None:
			usage["prompt_tokens"] = int(getattr(u, "prompt_tokens", None)) if getattr(u, "prompt_tokens", None) is not None else None
			usage["completion_tokens"] = int(getattr(u, "completion_tokens", None)) if getattr(u, "completion_tokens", None) is not None else None
			usage["total_tokens"] = int(getattr(u, "total_tokens", None)) if getattr(u, "total_tokens", None) is not None else None
			return usage
	except Exception:
		pass

	try:
		d = resp.model_dump()
		u = d.get("usage", {}) if isinstance(d, dict) else {}
		usage["prompt_tokens"] = int(u.get("prompt_tokens")) if u.get("prompt_tokens") is not None else None
		usage["completion_tokens"] = int(u.get("completion_tokens")) if u.get("completion_tokens") is not None else None
		usage["total_tokens"] = int(u.get("total_tokens")) if u.get("total_tokens") is not None else None
	except Exception:
		pass

	return usage


def _is_non_retryable_api_error(exc: Exception) -> bool:
	status = getattr(exc, "status_code", None)
	if isinstance(status, int) and status in {400, 401, 403, 404}:
		return True
	msg = str(exc)
	if " 400 " in msg or " 401 " in msg or " 403 " in msg or " 404 " in msg:
		return True
	return False


def _is_content_filter_error(exc: Exception) -> bool:
	msg = str(exc)
	msg_low = msg.lower()
	return (
		"contentfilter" in msg_low
		or "content filter" in msg_low
		or "code': '1301'" in msg_low
		or 'code": "1301"' in msg_low
		or "敏感内容" in msg
		or "不安全" in msg
	)


def call_chat(
	client: OpenAI,
	model: str,
	prompt: str,
	temperature: float,
	max_tokens: int,
	timeout_s: float,
	limiter: Optional[RateLimiter] = None,
	retries: int = 6,
) -> Dict[str, Any]:
	last_err = None
	for attempt in range(retries):
		try:
			if limiter is not None:
				limiter.wait()

			resp = client.chat.completions.create(
				model=model,
				messages=[
					{"role": "system", "content": "You are a helpful assistant. Give the final answer clearly."},
					{"role": "user", "content": prompt},
				],
				temperature=temperature,
				max_tokens=max_tokens,
				timeout=timeout_s,
			)
			text = _safe_get_content(resp)
			if text:
				usage = _safe_get_usage(resp)
				return {
					"text": text,
					"prompt_tokens": usage.get("prompt_tokens"),
					"completion_tokens": usage.get("completion_tokens"),
					"total_tokens": usage.get("total_tokens"),
				}

			last_err = RuntimeError(f"Empty response content for model={model}")

		except Exception as exc:
			last_err = exc
			if _is_non_retryable_api_error(exc):
				break

		sleep_s = min(30, (2 ** attempt) + random.random())
		time.sleep(sleep_s)

	raise RuntimeError(f"call_chat failed after {retries} retries: {last_err}")


def call_chat_zhipu_sdk(
	api_key: str,
	model: str,
	prompt: str,
	temperature: float,
	max_tokens: int,
	timeout_s: float,
	limiter: Optional[RateLimiter] = None,
	retries: int = 6,
) -> Dict[str, Any]:
	try:
		from zai import ZhipuAiClient
	except Exception as exc:
		raise ImportError("使用 zhipu_sdk 需要先安装 zai-sdk: pip install zai-sdk") from exc

	client = ZhipuAiClient(api_key=api_key)
	last_err = None
	for attempt in range(retries):
		try:
			if limiter is not None:
				limiter.wait()

			resp = client.chat.completions.create(
				model=model,
				messages=[
					{"role": "system", "content": "You are a helpful assistant. Give the final answer clearly."},
					{"role": "user", "content": prompt},
				],
				temperature=temperature,
				max_tokens=max_tokens,
				timeout=timeout_s,
			)

			text = _safe_get_content(resp)
			if text:
				usage = _safe_get_usage(resp)
				return {
					"text": text,
					"prompt_tokens": usage.get("prompt_tokens"),
					"completion_tokens": usage.get("completion_tokens"),
					"total_tokens": usage.get("total_tokens"),
				}

			last_err = RuntimeError(f"Empty response content for model={model}")
		except Exception as exc:
			last_err = exc
			if _is_non_retryable_api_error(exc):
				break

		sleep_s = min(30, (2 ** attempt) + random.random())
		time.sleep(sleep_s)

	raise RuntimeError(f"call_chat_zhipu_sdk failed after {retries} retries: {last_err}")


def extract_last_number(text: str) -> Optional[str]:
	clean = text.replace(",", "")
	if not clean.strip():
		return None

	# Prefer explicit final-answer patterns first.
	patterns = [
		r"(?is)(?:final\s+numeric\s+answer|final\s+answer|answer)\s*[:：]\s*[$¥]?\s*(-?\d+(?:\.\d+)?)",
		r"(?is)\\boxed\{\s*(-?\d+(?:\.\d+)?)\s*\}",
		r"(?is)(?:therefore|thus|so)\s*(?:the\s+)?(?:answer\s+is)?\s*[$¥]?\s*(-?\d+(?:\.\d+)?)\s*\.?\s*$",
	]
	for p in patterns:
		ms = re.findall(p, clean)
		if ms:
			return ms[-1]

	# Then prefer the last non-empty line's last number.
	lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
	if lines:
		ms = re.findall(r"-?\d+(?:\.\d+)?", lines[-1])
		if ms:
			return ms[-1]

	# Fallback: last number in full text.
	nums = re.findall(r"-?\d+(?:\.\d+)?", clean)
	if not nums:
		return None
	return nums[-1]


def exact_match(pred: str, gold: str) -> bool:
	p = extract_last_number(pred)
	g = extract_last_number(gold)
	if p is None or g is None:
		return False
	return p == g


def normalize_text(s: str) -> str:
	return re.sub(r"\s+", " ", str(s).strip().lower())


def exact_match_text(pred: str, gold: str) -> bool:
	return normalize_text(pred) == normalize_text(gold)


def exact_match_letter(pred: str, gold: str) -> bool:
	p = normalize_text(pred)
	g = normalize_text(gold)
	pm = re.search(r"\b([a-d])\b", p)
	gm = re.search(r"\b([a-d])\b", g)
	if pm and gm:
		return pm.group(1) == gm.group(1)
	return p == g


def judge_correct(pred: str, gold: str, evaluation_mode: str) -> bool:
	mode = (evaluation_mode or "exact_match_number").strip().lower()
	if mode == "exact_match_text":
		return exact_match_text(pred, gold)
	if mode == "exact_match_letter":
		return exact_match_letter(pred, gold)
	return exact_match(pred, gold)


def extract_python_code(text: str) -> str:
	if not text:
		return ""
	blocks = re.findall(r"```python\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
	if blocks:
		return blocks[-1].strip()
	blocks = re.findall(r"```\s*(.*?)```", text, flags=re.DOTALL)
	if blocks:
		return blocks[-1].strip()
	return text.strip()


def evaluate_code_execution(pred: str, test_cases: List[str], timeout_s: float) -> Dict[str, Any]:
	if not test_cases:
		return {
			"ok": False,
			"passed": 0,
			"total": 0,
			"error": "No test_cases provided",
			"code": "",
		}

	code = extract_python_code(pred)
	if not code:
		return {
			"ok": False,
			"passed": 0,
			"total": len(test_cases),
			"error": "Empty code output",
			"code": "",
		}

	payload = json.dumps({"code": code, "test_cases": test_cases}, ensure_ascii=False)
	worker = (
		"import json, sys, traceback\n"
		"p=json.loads(sys.stdin.read())\n"
		"code=p.get('code','')\n"
		"tests=p.get('test_cases',[])\n"
		"ns={'__builtins__':__builtins__}\n"
		"out={'ok':False,'passed':0,'total':len(tests),'error':''}\n"
		"try:\n"
		"    exec(code, ns, ns)\n"
		"    passed=0\n"
		"    for t in tests:\n"
		"        exec(t, ns, ns)\n"
		"        passed += 1\n"
		"    out['passed']=passed\n"
		"    out['ok']=(passed==len(tests))\n"
		"except Exception:\n"
		"    out['error']=traceback.format_exc(limit=1).strip()\n"
		"print(json.dumps(out, ensure_ascii=False))\n"
	)

	try:
		proc = subprocess.run(
			[sys.executable, "-c", worker],
			input=payload,
			text=True,
			capture_output=True,
			timeout=max(1.0, float(timeout_s)),
		)
	except subprocess.TimeoutExpired:
		return {
			"ok": False,
			"passed": 0,
			"total": len(test_cases),
			"error": f"Code execution timeout after {timeout_s}s",
			"code": code,
		}

	stdout = (proc.stdout or "").strip()
	if not stdout:
		return {
			"ok": False,
			"passed": 0,
			"total": len(test_cases),
			"error": (proc.stderr or "No execution result returned").strip()[:500],
			"code": code,
		}

	try:
		result = json.loads(stdout.splitlines()[-1])
	except Exception:
		return {
			"ok": False,
			"passed": 0,
			"total": len(test_cases),
			"error": f"Invalid worker output: {stdout[:200]}",
			"code": code,
		}

	result["code"] = code
	return result


def compute_text_consistency(emb_model: SentenceTransformer, texts: List[str]) -> Optional[float]:
	clean = [t.strip() for t in texts if str(t).strip()]
	if len(clean) < 2:
		return None
	v = emb_model.encode(clean, normalize_embeddings=True)
	sims: List[float] = []
	for i in range(len(clean)):
		for j in range(i + 1, len(clean)):
			sims.append(float(np.dot(v[i], v[j])))
	if not sims:
		return None
	return float(np.mean(sims))


def estimate_cost_usd(
	prompt_tokens: Optional[int],
	completion_tokens: Optional[int],
	price_in_per_1k: float,
	price_out_per_1k: float,
) -> Optional[float]:
	if prompt_tokens is None and completion_tokens is None:
		return None
	p_in = int(prompt_tokens or 0)
	p_out = int(completion_tokens or 0)
	return float((p_in / 1000.0) * price_in_per_1k + (p_out / 1000.0) * price_out_per_1k)


def build_code_prompt(task_prompt: str, test_cases: List[str]) -> str:
	tests_preview = "\n".join(test_cases[:5]) if test_cases else ""
	return (
		"Write Python code that solves the task. Return ONLY executable Python code, no markdown, no explanation.\n"
		"Important: You MUST define function names exactly as required by the tests below.\n"
		"Task:\n"
		f"{task_prompt}\n\n"
		"Tests that will be executed:\n"
		f"{tests_preview}\n"
	)


def label_difficulty(strong_correct: Optional[bool], weak_correct: bool) -> Optional[int]:
	# Semi-supervised rule:
	# 1) weak correct -> easy -> y=0 (even without strong label)
	# 2) weak wrong + strong correct -> hard -> y=1
	# 3) otherwise unknown -> y=None
	if weak_correct:
		return 0
	if strong_correct is True and (not weak_correct):
		return 1
	return None


def gini_coefficient(scores: List[float]) -> float:
	if not scores:
		return 0.0
	x = np.array(scores, dtype="float32")
	total = float(np.sum(x))
	if total <= 0:
		return 0.0
	diffs = np.abs(x[:, None] - x[None, :])
	return float(np.sum(diffs) / (2.0 * len(x) * total))


def skewness(scores: List[float]) -> float:
	if not scores:
		return 0.0
	x = np.array(scores, dtype="float32")
	mean = float(np.mean(x))
	var = float(np.mean((x - mean) ** 2))
	if var <= 0:
		return 0.0
	std = var ** 0.5
	return float(np.mean((x - mean) ** 3) / (std ** 3))


def load_retrieval_scores(path: Optional[str]) -> Dict[str, List[float]]:
	if not path:
		return {}
	if not os.path.isfile(path):
		raise FileNotFoundError(f"Retrieval scores file not found: {path}")
	scores_map: Dict[str, List[float]] = {}
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			row = json.loads(line)
			rid = row.get("id")
			dataset = str(row.get("dataset", "")).strip().lower()
			scores = row.get("scores") or row.get("retrieval_scores")
			if isinstance(scores, list):
				values = [float(s) for s in scores]
				if dataset and rid is not None:
					scores_map[f"{dataset}:{rid}"] = values
				if rid is not None:
					scores_map[str(rid)] = values
	return scores_map


def _guess_dataset_from_path(path: str) -> str:
	base = os.path.basename(path).lower()
	for name in SUPPORTED_DATASETS:
		if name in base:
			return name
	return "unknown"


def load_local_dataset_jsonl(path: str, n: int, dataset_name: str) -> List[Dict[str, Any]]:
	if not os.path.isfile(path):
		raise FileNotFoundError(f"Local dataset file not found: {path}")

	rows: List[Dict[str, Any]] = []
	with open(path, "r", encoding="utf-8") as f:
		for line_idx, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				obj = json.loads(line)
			except Exception as exc:
				raise ValueError(f"Invalid JSONL at line {line_idx}: {exc}") from exc

			q = str(obj.get("prompt", obj.get("question", ""))).strip()
			g = str(obj.get("ground_truth", obj.get("answer", ""))).strip()
			if not q or not g:
				continue

			evaluation_mode = str(obj.get("evaluation_mode", "exact_match_number")).strip()
			task_type = str(obj.get("task_type", "")).strip()
			test_cases = obj.get("test_cases")
			if not isinstance(test_cases, list):
				test_cases = []

			rows.append({
				"question": q,
				"answer": g,
				"task_type": task_type,
				"evaluation_mode": evaluation_mode,
				"test_cases": test_cases,
				"dataset": dataset_name,
			})

	if not rows:
		raise ValueError(f"No valid samples found in local file: {path}")

	return rows[: min(n, len(rows))]


def _parse_datasets(text: str) -> List[str]:
	names = [x.strip().lower() for x in text.split(",") if x.strip()]
	if not names:
		raise ValueError("--datasets is empty")
	bad = [x for x in names if x not in SUPPORTED_DATASETS]
	if bad:
		raise ValueError(f"Unsupported datasets: {bad}. Supported: {sorted(SUPPORTED_DATASETS)}")
	return names


def _auto_pick_dataset_file(data_dir: str, dataset_name: str) -> str:
	pattern = os.path.join(data_dir, f"{dataset_name}_*.jsonl")
	candidates = []
	for p in glob.glob(pattern):
		m = re.search(r"_(\d+)\.jsonl$", os.path.basename(p))
		size = int(m.group(1)) if m else -1
		candidates.append((size, os.path.getmtime(p), p))
	if not candidates:
		raise FileNotFoundError(f"No local file matched: {pattern}")
	candidates.sort(reverse=True)
	return candidates[0][2]


def resolve_dataset_paths(datasets: List[str], data_dir: str, local_dataset_paths: str) -> Dict[str, str]:
	# local_dataset_paths supports:
	# 1) "gsm8k=path1,mmlu=path2"
	# 2) "path1,path2,..." aligned with --datasets order
	resolved: Dict[str, str] = {}
	text = (local_dataset_paths or "").strip()
	if text:
		parts = [x.strip() for x in text.split(",") if x.strip()]
		if parts and all("=" in p for p in parts):
			for p in parts:
				k, v = p.split("=", 1)
				k = k.strip().lower()
				v = v.strip()
				if k in datasets:
					resolved[k] = v
		else:
			if len(parts) != len(datasets):
				raise ValueError("When --local_dataset_paths is positional, its length must match --datasets")
			for name, p in zip(datasets, parts):
				resolved[name] = p

	for name in datasets:
		if name not in resolved:
			resolved[name] = _auto_pick_dataset_file(data_dir, name)
	return resolved


def _safe_bool_mean(series: pd.Series) -> Optional[float]:
	if series is None:
		return None
	valid = series.dropna()
	if len(valid) == 0:
		return None
	return float(valid.astype(bool).mean())


def build_preroute_stats(df: pd.DataFrame, datasets: List[str]) -> pd.DataFrame:
	rows: List[Dict[str, Any]] = []
	for name in datasets:
		sub = df[df["dataset"] == name].copy()
		n_samples = int(len(sub))

		weak_acc = _safe_bool_mean(sub["weak_ok"] if "weak_ok" in sub.columns else pd.Series(dtype=float))
		strong_acc = _safe_bool_mean(sub["strong_ok"] if "strong_ok" in sub.columns else pd.Series(dtype=float))

		y_ratio = None
		if "y" in sub.columns:
			y_valid = sub["y"].dropna()
			if len(y_valid) > 0:
				y_ratio = float((y_valid == 1).mean())

		is_code = sub["evaluation_mode"].astype(str).str.lower().eq("code_execution") if "evaluation_mode" in sub.columns else pd.Series(dtype=bool)
		code_sub = sub[is_code] if len(sub) > 0 else sub
		code_n = int(len(code_sub))
		weak_code_pass_rate = _safe_bool_mean(code_sub["weak_ok"] if "weak_ok" in code_sub.columns else pd.Series(dtype=float))
		strong_code_pass_rate = _safe_bool_mean(code_sub["strong_ok"] if "strong_ok" in code_sub.columns else pd.Series(dtype=float))

		consistency_mean = None
		consistency_p25 = None
		consistency_p75 = None
		if "weak_consistency_sim" in sub.columns:
			cons = pd.to_numeric(sub["weak_consistency_sim"], errors="coerce").dropna()
			if len(cons) > 0:
				consistency_mean = float(cons.mean())
				consistency_p25 = float(cons.quantile(0.25))
				consistency_p75 = float(cons.quantile(0.75))

		alpha_init = y_ratio
		rows.append({
			"dataset": name,
			"n_samples": n_samples,
			"weak_accuracy": weak_acc,
			"strong_accuracy": strong_acc,
			"y1_ratio": y_ratio,
			"alpha_init": alpha_init,
			"code_samples": code_n,
			"weak_code_pass_rate": weak_code_pass_rate,
			"strong_code_pass_rate": strong_code_pass_rate,
			"consistency_mean": consistency_mean,
			"consistency_p25": consistency_p25,
			"consistency_p75": consistency_p75,
			"weak_total_prompt_tokens": float(pd.to_numeric(sub.get("weak_prompt_tokens", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if len(sub) else 0.0,
			"weak_total_completion_tokens": float(pd.to_numeric(sub.get("weak_completion_tokens", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if len(sub) else 0.0,
			"strong_total_prompt_tokens": float(pd.to_numeric(sub.get("strong_prompt_tokens", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if len(sub) else 0.0,
			"strong_total_completion_tokens": float(pd.to_numeric(sub.get("strong_completion_tokens", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if len(sub) else 0.0,
			"weak_total_cost_usd": float(pd.to_numeric(sub.get("weak_cost_usd", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if len(sub) else 0.0,
			"strong_total_cost_usd": float(pd.to_numeric(sub.get("strong_cost_usd", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if len(sub) else 0.0,
		})

	return pd.DataFrame(rows)


def build_anchor_bank(
	datasets: List[str],
	local_dataset_paths: Dict[str, str],
	n: int,
	seed: int,
	concurrency: int,
	qps: float,
	temperature: float,
	weak_backend: str,
	weak_api_provider: str,
	weak_model: str,
	weak_model_path: str,
	weak_n_ctx: int,
	weak_n_gpu_layers: int,
	weak_n_threads: Optional[int],
	weak_temperature: float,
	weak_max_tokens: int,
	strong_api_provider: str,
	strong_model: str,
	strong_max_tokens: int,
	strong_timeout_s: float,
	retrieval_scores_path: str,
	retrieval_metric: str,
	emb_model_name: str,
	emb_model_path: str,
	emb_device: str,
	hf_offline: bool,
	code_exec_timeout_s: float,
	enable_consistency: bool,
	consistency_samples: int,
	strong_on_weak_fail_only: bool,
	weak_price_in_per_1k: float,
	weak_price_out_per_1k: float,
	strong_price_in_per_1k: float,
	strong_price_out_per_1k: float,
	artifacts_dir: str,
) -> None:
	if weak_backend == "llama_cpp" and (not weak_model_path):
		raise ValueError("weak_model_path is required when weak_backend=llama_cpp")
	if weak_backend in {"openai_compat", "zhipu_sdk"} and (not weak_model):
		raise ValueError("weak_model is required when weak_backend is API")

	base_url = os.getenv("BASE_URL", "").strip()
	api_key = os.getenv("API_KEY", "").strip()
	strong_enabled = bool(strong_model)
	weak_api_enabled = weak_backend in {"openai_compat", "zhipu_sdk"}
	weak_openai_compat = weak_api_enabled and weak_api_provider == "openai_compat"
	if strong_enabled and not api_key:
		raise ValueError("MODEL_STRONG is set but API_KEY is missing.")
	if weak_api_enabled and not api_key:
		raise ValueError("weak_backend is API but API_KEY is missing.")
	if strong_enabled and strong_api_provider == "openai_compat":
		if not base_url:
			raise ValueError("openai_compat 模式下缺少 BASE_URL。")
		if base_url == "接口地址" or (not base_url.startswith("http")):
			raise ValueError("BASE_URL 看起来是占位符或格式不正确，请在 .env 中填写真实 http(s) 接口地址。")
	if weak_openai_compat:
		if not base_url:
			raise ValueError("weak_api_provider=openai_compat 时缺少 BASE_URL。")
		if base_url == "接口地址" or (not base_url.startswith("http")):
			raise ValueError("BASE_URL 看起来是占位符或格式不正确，请在 .env 中填写真实 http(s) 接口地址。")

	random.seed(seed)
	np.random.seed(seed)

	need_openai_client = (strong_enabled and strong_api_provider == "openai_compat") or weak_openai_compat
	client = OpenAI(api_key=api_key, base_url=base_url) if need_openai_client else None
	limiter = RateLimiter(qps) if qps > 0 else None

	weak_llm = None
	if weak_backend == "llama_cpp":
		weak_llm = WeakLlamaCpp(
			model_path=weak_model_path,
			n_ctx=weak_n_ctx,
			n_threads=weak_n_threads,
			n_gpu_layers=weak_n_gpu_layers,
			temperature=weak_temperature,
			max_tokens=weak_max_tokens,
			seed=seed,
			verbose=False,
		)

	retrieval_scores_map = load_retrieval_scores(retrieval_scores_path)

	print(f"WEAK_BACKEND={weak_backend}")
	print(f"WEAK_API_PROVIDER={weak_api_provider}")
	print(f"WEAK_MODEL={weak_model}")
	print(f"WEAK_MODEL_PATH={weak_model_path}")
	print(f"WEAK_N_CTX={weak_n_ctx}")
	print(f"WEAK_N_GPU_LAYERS={weak_n_gpu_layers}")
	print(f"WEAK_N_THREADS={weak_n_threads}")
	print(f"WEAK_TEMPERATURE={weak_temperature}")
	print(f"SEED={seed}")
	if strong_enabled:
		print(f"STRONG_API_PROVIDER={strong_api_provider}")
		if strong_api_provider == "openai_compat":
			print(f"BASE_URL={base_url}")
		print(f"MODEL_STRONG={strong_model}")
	else:
		print("MODEL_STRONG is empty; strong model will be skipped.")
	print(f"RETRIEVAL_SCORES_PATH={retrieval_scores_path or 'EMPTY'}")
	print(f"RETRIEVAL_METRIC={retrieval_metric}")
	print(f"STRONG_TIMEOUT_S={strong_timeout_s}")
	print(f"CODE_EXEC_TIMEOUT_S={code_exec_timeout_s}")
	print(f"ENABLE_CONSISTENCY={enable_consistency} consistency_samples={consistency_samples}")
	print(f"EMB_DEVICE={emb_device}")
	print(f"STRONG_ON_WEAK_FAIL_ONLY={strong_on_weak_fail_only}")
	print(f"n_per_dataset={n} concurrency={concurrency} qps={qps}")

	dataset_rows: Dict[str, List[Dict[str, Any]]] = {}
	for name in datasets:
		path = local_dataset_paths[name]
		print(f"Loading local dataset JSONL [{name}]: {path}")
		rows = load_local_dataset_jsonl(path, n, name)
		dataset_rows[name] = rows

	if hf_offline:
		os.environ["HF_HUB_OFFLINE"] = "1"
		os.environ["TRANSFORMERS_OFFLINE"] = "1"

	emb_source = _resolve_embedding_source(emb_model_name, emb_model_path)
	emb_runtime_device = _resolve_embedding_device(emb_device)
	print(f"Loading embedding model on {emb_runtime_device}: {emb_source}")
	try:
		emb_model = SentenceTransformer(
			emb_source,
			device=emb_runtime_device,
			local_files_only=hf_offline,
		)
	except Exception as exc:
		raise RuntimeError(
			"Failed to load embedding model. Please ensure one of the following: "
			"(1) EMB_MODEL_PATH points to a valid local model folder, or "
			"(2) the model exists in HuggingFace cache, or "
			"(3) network is available for first-time download."
		) from exc
	dim = 384
	out_dim = dim * 2

	tasks: List[Dict[str, Any]] = []
	global_id = 0
	for name in datasets:
		rows = dataset_rows[name]
		for local_id, row in enumerate(rows):
			tasks.append({
				"global_id": global_id,
				"local_id": local_id,
				"dataset": name,
				"question": row["question"],
				"answer": row["answer"],
				"evaluation_mode": row.get("evaluation_mode", "exact_match_number"),
				"task_type": row.get("task_type", ""),
				"test_cases": row.get("test_cases", []),
			})
			global_id += 1

	# Precompute question embeddings once to avoid repeated thread-time encode overhead.
	all_questions = [str(t["question"]) for t in tasks]
	q_embeddings = emb_model.encode(
		all_questions,
		normalize_embeddings=True,
		convert_to_numpy=True,
		batch_size=64,
		show_progress_bar=True,
	).astype("float32")

	metas: List[Dict[str, Any]] = [None] * len(tasks)
	vecs: List[np.ndarray] = [None] * len(tasks)

	weak_meta = {
		"weak_backend": weak_backend,
		"weak_api_provider": weak_api_provider,
		"weak_model": weak_model,
		"weak_model_path": weak_model_path,
		"weak_n_ctx": weak_n_ctx,
		"weak_n_gpu_layers": weak_n_gpu_layers,
		"weak_n_threads": weak_n_threads,
		"weak_temperature": weak_temperature,
		"weak_max_tokens": weak_max_tokens,
		"seed": seed,
	}
	weak_lock = threading.Lock()

	from concurrent.futures import ThreadPoolExecutor, as_completed

	def process_one(item: Dict[str, Any]) -> Tuple[Dict[str, Any], np.ndarray]:
		i = int(item["global_id"])
		local_id = int(item["local_id"])
		dataset_name = str(item["dataset"])
		q = str(item["question"])
		gold = str(item["answer"])
		eval_mode = str(item["evaluation_mode"])
		task_type = str(item.get("task_type", ""))
		test_cases = item.get("test_cases") or []

		scores = retrieval_scores_map.get(f"{dataset_name}:{local_id}", retrieval_scores_map.get(str(local_id), []))
		if scores:
			if retrieval_metric == "skew":
				v_retrieval_scalar = skewness(scores)
			else:
				v_retrieval_scalar = gini_coefficient(scores)
		else:
			v_retrieval_scalar = 0.0

		v_text = q_embeddings[i]
		v_retrieval_vec = np.full((dim,), v_retrieval_scalar, dtype="float32")
		v_anchor = np.concatenate([v_text, v_retrieval_vec], axis=0).astype("float32")

		try:
			if eval_mode == "code_execution":
				weak_prompt = build_code_prompt(q, test_cases)
				strong_prompt = weak_prompt
			else:
				weak_prompt = (
					"Answer the question and output only the final answer. "
					"Do not provide steps or explanations.\n\n"
					f"{q}"
				)
				strong_prompt = weak_prompt
			weak_text = ""
			weak_prompt_tokens: Optional[int] = None
			weak_completion_tokens: Optional[int] = None
			weak_total_tokens: Optional[int] = None

			if weak_backend == "llama_cpp":
				with weak_lock:
					weak_resp = weak_llm.generate(weak_prompt)
				weak_text = weak_resp.get("text", "")
			else:
				if weak_api_provider == "zhipu_sdk":
					w = call_chat_zhipu_sdk(
						api_key=api_key,
						model=weak_model,
						prompt=weak_prompt,
						temperature=weak_temperature,
						max_tokens=weak_max_tokens,
						timeout_s=strong_timeout_s,
						limiter=limiter,
					)
				else:
					w = call_chat(
						client,
						weak_model,
						weak_prompt,
						temperature=weak_temperature,
						max_tokens=weak_max_tokens,
						timeout_s=strong_timeout_s,
						limiter=limiter,
					)
				weak_text = str(w.get("text", ""))
				weak_prompt_tokens = w.get("prompt_tokens")
				weak_completion_tokens = w.get("completion_tokens")
				weak_total_tokens = w.get("total_tokens")

			weak = weak_text
			weak_consistency_sim: Optional[float] = None
			if enable_consistency and consistency_samples >= 2 and weak_backend == "llama_cpp":
				with weak_lock:
					n_resp = weak_llm.generate_n(weak_prompt, n=consistency_samples)
				n_texts = n_resp.get("texts", []) if isinstance(n_resp, dict) else []
				weak_consistency_sim = compute_text_consistency(emb_model, n_texts)

			if eval_mode == "code_execution":
				weak_eval = evaluate_code_execution(weak, test_cases, code_exec_timeout_s)
				weak_ok = bool(weak_eval.get("ok", False))
			else:
				weak_eval = None
				weak_ok = judge_correct(weak, gold, eval_mode)

			strong_prompt_tokens: Optional[int] = None
			strong_completion_tokens: Optional[int] = None
			strong_total_tokens: Optional[int] = None
			strong_skipped = False
			if strong_enabled and (not strong_on_weak_fail_only or (weak_ok is False)):
				if strong_api_provider == "zhipu_sdk":
					s = call_chat_zhipu_sdk(
						api_key=api_key,
						model=strong_model,
						prompt=strong_prompt,
						temperature=temperature,
						max_tokens=strong_max_tokens,
						timeout_s=strong_timeout_s,
						limiter=limiter,
					)
				else:
					s = call_chat(
						client,
						strong_model,
						strong_prompt,
						temperature=temperature,
						max_tokens=strong_max_tokens,
						timeout_s=strong_timeout_s,
						limiter=limiter,
					)
				strong = str(s.get("text", ""))
				strong_prompt_tokens = s.get("prompt_tokens")
				strong_completion_tokens = s.get("completion_tokens")
				strong_total_tokens = s.get("total_tokens")
				if eval_mode == "code_execution":
					strong_eval = evaluate_code_execution(strong, test_cases, code_exec_timeout_s)
					strong_ok = bool(strong_eval.get("ok", False))
				else:
					strong_eval = None
					strong_ok = judge_correct(strong, gold, eval_mode)
			else:
				strong = ""
				strong_eval = None
				strong_ok = None
				strong_skipped = bool(strong_enabled and strong_on_weak_fail_only and weak_ok)
			y = label_difficulty(strong_ok, weak_ok)
			weak_cost_usd = estimate_cost_usd(weak_prompt_tokens, weak_completion_tokens, weak_price_in_per_1k, weak_price_out_per_1k)
			strong_cost_usd = estimate_cost_usd(strong_prompt_tokens, strong_completion_tokens, strong_price_in_per_1k, strong_price_out_per_1k)

			meta = {
				"id": i,
				"local_id": local_id,
				"dataset": dataset_name,
				"task_type": task_type,
				"question": q,
				"gold_answer": gold,
				"evaluation_mode": eval_mode,
				"weak_model": weak_meta.get("weak_model_path", ""),
				"strong_model": strong_model,
				"weak_answer": weak,
				"strong_answer": strong,
				"weak_ok": weak_ok,
				"strong_ok": strong_ok,
				"weak_prompt_tokens": weak_prompt_tokens,
				"weak_completion_tokens": weak_completion_tokens,
				"weak_total_tokens": weak_total_tokens,
				"weak_cost_usd": weak_cost_usd,
				"strong_prompt_tokens": strong_prompt_tokens,
				"strong_completion_tokens": strong_completion_tokens,
				"strong_total_tokens": strong_total_tokens,
				"strong_cost_usd": strong_cost_usd,
				"weak_consistency_sim": weak_consistency_sim,
				"y": y,
				"retrieval_metric": retrieval_metric,
				"retrieval_scalar": v_retrieval_scalar,
				"strong_skipped": strong_skipped,
				"skip_reason": "",
				"error_detail": "",
			}
			if weak_eval is not None:
				meta["weak_eval_passed"] = int(weak_eval.get("passed", 0))
				meta["weak_eval_total"] = int(weak_eval.get("total", 0))
				meta["weak_eval_error"] = str(weak_eval.get("error", ""))[:500]
			if strong_eval is not None:
				meta["strong_eval_passed"] = int(strong_eval.get("passed", 0))
				meta["strong_eval_total"] = int(strong_eval.get("total", 0))
				meta["strong_eval_error"] = str(strong_eval.get("error", ""))[:500]
			meta.update(weak_meta)
			return meta, v_anchor
		except Exception as exc:
			skip_reason = "content_filter" if _is_content_filter_error(exc) else "sample_error"
			meta = {
				"id": i,
				"local_id": local_id,
				"dataset": dataset_name,
				"task_type": task_type,
				"question": q,
				"gold_answer": gold,
				"evaluation_mode": eval_mode,
				"weak_model": weak_meta.get("weak_model_path", ""),
				"strong_model": strong_model,
				"weak_answer": "",
				"strong_answer": "",
				"weak_ok": None,
				"strong_ok": None,
				"weak_prompt_tokens": None,
				"weak_completion_tokens": None,
				"weak_total_tokens": None,
				"weak_cost_usd": 0.0,
				"strong_prompt_tokens": None,
				"strong_completion_tokens": None,
				"strong_total_tokens": None,
				"strong_cost_usd": 0.0,
				"weak_consistency_sim": None,
				"y": None,
				"retrieval_metric": retrieval_metric,
				"retrieval_scalar": v_retrieval_scalar,
				"strong_skipped": False,
				"skip_reason": skip_reason,
				"error_detail": str(exc)[:1000],
			}
			meta.update(weak_meta)
			return meta, v_anchor

	futures = []
	with ThreadPoolExecutor(max_workers=concurrency) as ex:
		for item in tasks:
			futures.append(ex.submit(process_one, item))

		for fut in tqdm(as_completed(futures), total=len(futures), desc="Building anchors"):
			meta, v = fut.result()
			metas[meta["id"]] = meta
			vecs[meta["id"]] = v

	vectors = np.stack(vecs, axis=0).astype("float32")
	faiss.normalize_L2(vectors)
	index = faiss.IndexFlatIP(out_dim)
	index.add(vectors)

	os.makedirs(artifacts_dir, exist_ok=True)
	faiss_path = os.path.join(artifacts_dir, "anchor_bank.faiss")
	report_path = os.path.join(artifacts_dir, "anchor_bank_report.csv")
	stats_csv_path = os.path.join(artifacts_dir, "anchor_bank_preroute_stats.csv")
	stats_json_path = os.path.join(artifacts_dir, "anchor_bank_preroute_stats.json")
	skipped_path = os.path.join(artifacts_dir, "anchor_bank_skipped.jsonl")

	faiss.write_index(index, faiss_path)

	per_dataset_meta_paths: Dict[str, str] = {}
	for name in datasets:
		out_path = os.path.join(artifacts_dir, f"anchor_bank_meta_{name}.jsonl")
		per_dataset_meta_paths[name] = out_path
		with open(out_path, "w", encoding="utf-8") as f:
			for a in metas:
				if a["dataset"] == name:
					f.write(json.dumps(a, ensure_ascii=False) + "\n")

	df = pd.DataFrame(metas)
	df.to_csv(report_path, index=False, encoding="utf-8-sig")
	stats_df = build_preroute_stats(df, datasets)
	stats_df.to_csv(stats_csv_path, index=False, encoding="utf-8-sig")
	with open(stats_json_path, "w", encoding="utf-8") as f:
		json.dump(stats_df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)

	skipped_count = 0
	with open(skipped_path, "w", encoding="utf-8") as f:
		for a in metas:
			if str(a.get("skip_reason", "")):
				skipped_count += 1
				f.write(json.dumps(a, ensure_ascii=False) + "\n")

	print("\nSaved:")
	print(f"- {faiss_path}")
	for name in datasets:
		print(f"- {per_dataset_meta_paths[name]}")
	print(f"- {report_path}")
	print(f"- {stats_csv_path}")
	print(f"- {stats_json_path}")
	print(f"- {skipped_path}")
	print(f"Skipped samples: {skipped_count}")
	print("\nQuick stats (y counts by dataset):")
	for name in datasets:
		s = df[df["dataset"] == name]["y"].value_counts(dropna=False)
		print(f"[{name}]")
		print(s)

	print("\nPre-route stats (for threshold init):")
	for _, row in stats_df.iterrows():
		print(
			f"[{row['dataset']}] n={int(row['n_samples'])} "
			f"weak_acc={row['weak_accuracy']} strong_acc={row['strong_accuracy']} "
			f"y1_ratio={row['y1_ratio']} alpha_init={row['alpha_init']} "
			f"code_pass_weak={row['weak_code_pass_rate']} code_pass_strong={row['strong_code_pass_rate']}"
		)


def main() -> None:
	load_dotenv()

	parser = argparse.ArgumentParser()
	parser.add_argument("--datasets", type=str, default="gsm8k,mmlu,webqa,mbpp")
	parser.add_argument("--data_dir", type=str, default=os.path.join("Database", "data_raw"))
	parser.add_argument(
		"--local_dataset_paths",
		type=str,
		default="",
	)
	parser.add_argument("--n", type=int, default=100)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--concurrency", type=int, default=4)
	parser.add_argument("--qps", type=float, default=1.5)
	parser.add_argument("--temperature", type=float, default=0.2)
	parser.add_argument("--weak_backend", type=str, default=os.getenv("WEAK_BACKEND", "llama_cpp"), choices=["llama_cpp", "openai_compat", "zhipu_sdk"])
	parser.add_argument("--weak_api_provider", type=str, default=os.getenv("WEAK_API_PROVIDER", "openai_compat"), choices=["openai_compat", "zhipu_sdk"])
	parser.add_argument("--weak_model", type=str, default=os.getenv("MODEL_WEAK", "glm-4.5-air"))
	parser.add_argument("--weak_model_path", type=str, default=os.getenv("WEAK_MODEL_PATH", ""))
	parser.add_argument("--weak_n_ctx", type=int, default=4096)
	parser.add_argument("--weak_n_gpu_layers", type=int, default=0)
	parser.add_argument("--weak_n_threads", type=int, default=None)
	parser.add_argument("--weak_temperature", type=float, default=0.5)
	parser.add_argument("--weak_max_tokens", type=int, default=512)
	parser.add_argument(
		"--strong_api_provider",
		type=str,
		default=os.getenv("STRONG_API_PROVIDER", "openai_compat"),
		choices=["openai_compat", "zhipu_sdk"],
	)
	parser.add_argument(
		"--strong_model",
		type=str,
		nargs="?",
		const="",
		default=os.getenv("MODEL_STRONG", "glm-4.6v"),
	)
	parser.add_argument("--enable_strong", action="store_true")
	parser.add_argument("--disable_strong", action="store_true")
	parser.add_argument("--strong_max_tokens", type=int, default=768)
	parser.add_argument("--strong_timeout_s", type=float, default=60.0)
	parser.add_argument("--retrieval_scores_path", type=str, default="")
	parser.add_argument("--retrieval_metric", type=str, default="gini", choices=["gini", "skew"])
	parser.add_argument("--emb_model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
	parser.add_argument("--emb_model_path", type=str, default=os.getenv("EMB_MODEL_PATH", ""))
	parser.add_argument("--emb_device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
	parser.add_argument("--hf_offline", action="store_true")
	parser.add_argument("--code_exec_timeout_s", type=float, default=8.0)
	parser.add_argument("--enable_consistency", action="store_true")
	parser.add_argument("--consistency_samples", type=int, default=2)
	parser.add_argument("--strong_on_weak_fail_only", action="store_true")
	parser.add_argument("--weak_price_in_per_1k", type=float, default=0.0)
	parser.add_argument("--weak_price_out_per_1k", type=float, default=0.0)
	parser.add_argument("--strong_price_in_per_1k", type=float, default=0.0)
	parser.add_argument("--strong_price_out_per_1k", type=float, default=0.0)
	parser.add_argument("--artifacts_dir", type=str, default="artifacts")
	args = parser.parse_args()

	datasets = _parse_datasets(args.datasets)
	paths_map = resolve_dataset_paths(datasets, args.data_dir, args.local_dataset_paths)

	strong_model = (args.strong_model or "").strip()
	if (not args.enable_strong) or args.disable_strong or strong_model.lower() in {"none", "null", "off", "false"}:
		strong_model = ""

	build_anchor_bank(
		datasets=datasets,
		local_dataset_paths=paths_map,
		n=args.n,
		seed=args.seed,
		concurrency=args.concurrency,
		qps=args.qps,
		temperature=args.temperature,
		weak_backend=args.weak_backend,
		weak_api_provider=args.weak_api_provider,
		weak_model=args.weak_model,
		weak_model_path=args.weak_model_path,
		weak_n_ctx=args.weak_n_ctx,
		weak_n_gpu_layers=args.weak_n_gpu_layers,
		weak_n_threads=args.weak_n_threads,
		weak_temperature=args.weak_temperature,
		weak_max_tokens=args.weak_max_tokens,
		strong_api_provider=args.strong_api_provider,
		strong_model=strong_model,
		strong_max_tokens=args.strong_max_tokens,
		strong_timeout_s=args.strong_timeout_s,
		retrieval_scores_path=args.retrieval_scores_path,
		retrieval_metric=args.retrieval_metric,
		emb_model_name=args.emb_model_name,
		emb_model_path=args.emb_model_path,
		emb_device=args.emb_device,
		hf_offline=args.hf_offline,
		code_exec_timeout_s=args.code_exec_timeout_s,
		enable_consistency=args.enable_consistency,
		consistency_samples=args.consistency_samples,
		strong_on_weak_fail_only=args.strong_on_weak_fail_only,
		weak_price_in_per_1k=args.weak_price_in_per_1k,
		weak_price_out_per_1k=args.weak_price_out_per_1k,
		strong_price_in_per_1k=args.strong_price_in_per_1k,
		strong_price_out_per_1k=args.strong_price_out_per_1k,
		artifacts_dir=args.artifacts_dir,
	)


if __name__ == "__main__":
	main()
