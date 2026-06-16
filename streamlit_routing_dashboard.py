import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from model_pool_runtime import ModelPoolRuntime
from router_baseline_v2 import classify_task, recommend_model

load_dotenv(override=True)

ROOT = Path(__file__).resolve().parent
PROFILE_SUMMARY = ROOT / "artifacts_v2" / "profiling_m25_merged_v1" / "profile_summary.csv"
ROUTER_RESULTS = ROOT / "artifacts_v2" / "router_eval_100_head_m25_v1" / "latest_router_results.csv"
EVAL_DATASET = ROOT / "datasets_unified" / "eval_100_per_task.jsonl"
TASK_CATALOG = ROOT / "configs" / "task_catalog.json"
MODEL_REGISTRY = ROOT / "configs" / "model_registry.json"
CHAPTER_ASSETS = ROOT / "artifacts_v2" / "chapter4_assets_v1"

TASK_ZH = {
    "classification": "意图分类",
    "extraction": "信息抽取",
    "generation": "内容生成",
    "qa": "知识问答",
    "reasoning": "逻辑推理",
    "summary": "文本摘要",
}

TASK_DESC = {
    "classification": "识别用户输入意图，当前对应 CLINC150 风格样本。",
    "extraction": "从文本中抽取结构化字段，当前对应 Few-NERD 风格样本。",
    "generation": "根据提示生成开放式内容，当前对应 WritingPrompts 样本。",
    "qa": "回答多跳知识问答，当前对应 HotpotQA 样本。",
    "reasoning": "完成数学或逻辑推理，当前对应 GSM8K 样本。",
    "summary": "为输入文本生成摘要，当前对应 XSum 样本。",
}

PROFILED_MODEL_IDS = ["qwen35_flash", "glm_low", "glm_high", "qwq_plus", "minimax_m25"]
DIRECT_MODEL_LABELS = {
    "qwen35_plus": "qwen3.5-plus",
    "deepseek_v32": "deepseek-v3.2",
    "deepseek_v31": "deepseek-v3.1",
}

DIRECT_MODEL_PREFERENCE = {
    "classification": ["deepseek_v32", "qwen35_plus", "glm_low", "qwen35_flash", "deepseek_v31"],
    "extraction": ["deepseek_v32", "qwen35_plus", "glm_low", "deepseek_v31"],
    "generation": ["deepseek_v32", "qwen35_plus", "minimax_m25", "deepseek_v31"],
    "qa": ["deepseek_v32", "qwen35_plus", "glm_high", "deepseek_v31"],
    "reasoning": ["qwq_plus", "deepseek_v32", "qwen35_plus", "deepseek_v31"],
    "summary": ["deepseek_v32", "qwen35_plus", "minimax_m25", "glm_low", "deepseek_v31"],
}


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _load_profile_df() -> pd.DataFrame:
    return _load_csv(PROFILE_SUMMARY)


def _load_results_df() -> pd.DataFrame:
    return _load_csv(ROUTER_RESULTS)


def _model_display_name(model_id: str) -> str:
    return DIRECT_MODEL_LABELS.get(model_id, model_id)


def _load_model_registry_df(enabled_only: bool = False) -> pd.DataFrame:
    data = _load_json(MODEL_REGISTRY, {"models": []})
    df = pd.DataFrame(data.get("models", []))
    if df.empty:
        return df
    if enabled_only and "enabled" in df.columns:
        df = df[df["enabled"].fillna(False)].copy()
    df["模型名称"] = df["model_id"].map(_model_display_name)
    df["接入方式"] = df["model_id"].apply(lambda x: "画像路由模型" if x in PROFILED_MODEL_IDS else "扩展直连模型")
    for col in ["capabilities", "security_scope"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x or ""))
    return df


def _demo_text(demo: Dict[str, Any]) -> str:
    parts: List[str] = []
    instruction = str(demo.get("instruction", "") or "").strip()
    if instruction:
        parts.append(f"任务要求：{instruction}")
    for key in ["input", "question", "prompt", "context", "text"]:
        value = str(demo.get(key, "") or "").strip()
        if value:
            parts.append(value)
    return "\n\n".join(parts).strip()


def _demo_label(demo: Dict[str, Any]) -> str:
    task = TASK_ZH.get(str(demo.get("task_type", "")), str(demo.get("task_type", "")))
    sample = (_demo_text(demo) or "空样例").replace("\n", " ")
    if len(sample) > 52:
        sample = sample[:52] + "..."
    return f"{task} - {sample}"


def _load_demo_rows() -> List[Dict[str, Any]]:
    if not EVAL_DATASET.exists():
        return []
    picked: List[Dict[str, Any]] = []
    seen = set()
    with EVAL_DATASET.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task = str(row.get("task_type", "")).strip()
            if task in TASK_ZH and task not in seen:
                row["merged_text"] = _demo_text(row)
                picked.append(row)
                seen.add(task)
            if len(picked) >= 6:
                break
    return picked


def _available_direct_models(runtime: ModelPoolRuntime) -> List[str]:
    preferred = PROFILED_MODEL_IDS + list(DIRECT_MODEL_LABELS.keys())
    return [model_id for model_id in preferred if model_id in runtime.specs]


def _ordered_direct_models(model_ids: List[str], task_type: str) -> List[str]:
    selected = list(dict.fromkeys(model_ids))
    preferred = DIRECT_MODEL_PREFERENCE.get(task_type, [])
    ordered = [model_id for model_id in preferred if model_id in selected]
    ordered.extend(model_id for model_id in selected if model_id not in ordered)
    return ordered


def _build_direct_prompt(task_type: str, merged_text: str) -> str:
    task_name = TASK_ZH.get(task_type, task_type)
    return (
        "你正在完成一个在线演示任务。请严格根据下面的任务类型和案例输入作答。\n"
        f"任务类型：{task_name}\n"
        "作答要求：直接给出最终回答，不要说缺少问题，不要解释无法作答，除非输入确实为空。\n"
        "案例输入：\n"
        f"{merged_text}\n"
    )


def _render_metric_row() -> None:
    profile_df = _load_profile_df()
    results_df = _load_results_df()
    model_df = _load_model_registry_df(enabled_only=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("画像模型数", len(model_df))
    c2.metric("任务类型数", 6)
    c3.metric("画像记录数", len(profile_df))
    c4.metric("在线样本数", len(results_df))


def _render_candidate_cards(candidates: List[Dict[str, Any]]) -> None:
    cols = st.columns(min(max(len(candidates), 1), 5))
    for idx, cand in enumerate(candidates[:5]):
        with cols[idx]:
            st.markdown(f"#### {_model_display_name(cand['model_id'])}")
            st.caption(f"{cand['provider']} | {cand['cost_tier']}")
            st.metric("综合分", f"{cand['score']:.4f}")
            st.write(f"质量预估：`{cand['quality']:.4f}`")
            st.write(f"成本预估：`{cand['cost_usd']:.6f} USD`")
            st.write(f"时延预估：`{cand['latency_sec']:.2f} s`")


def _run_live_route(
    runtime: ModelPoolRuntime,
    task_type: str,
    merged_text: str,
    budget_level: str,
    security_level: str,
    include_codegen: bool,
) -> Dict[str, Any]:
    profile_df = _load_profile_df()
    candidates = recommend_model(task_type, budget_level, security_level, profile_df, include_codegen=include_codegen)
    chosen = candidates[0] if candidates else None
    response = None
    if chosen:
        prompt = runtime.build_prompt(task_type, "", merged_text)
        response = runtime.invoke(chosen["model_id"], task_type, prompt)
    return {"candidates": candidates, "chosen": chosen, "response": response}


def _run_direct_models(
    runtime: ModelPoolRuntime,
    model_ids: List[str],
    task_type: str,
    merged_text: str,
) -> Dict[str, Any]:
    prompt = _build_direct_prompt(task_type, merged_text)
    tried: List[Dict[str, Any]] = []
    last_response: Optional[Dict[str, Any]] = None
    last_model = None
    for model_id in _ordered_direct_models(model_ids, task_type):
        response = runtime.invoke(model_id, task_type, prompt)
        tried.append(
            {
                "model_id": model_id,
                "success": bool(response.get("success", False)),
                "empty": not bool(str(response.get("response_text", "") or "").strip()),
                "error_type": response.get("error_type", ""),
            }
        )
        last_response = response
        last_model = model_id
        if response.get("success") and str(response.get("response_text", "") or "").strip():
            return {"chosen": {"model_id": model_id}, "response": response, "tried": tried}
    return {"chosen": {"model_id": last_model}, "response": last_response, "tried": tried}


def _render_response(response: Optional[Dict[str, Any]]) -> None:
    if not response:
        st.warning("本次调用没有返回结果。")
        return
    st.markdown("### 最终回答")
    answer_text = str(response.get("response_text", "") or "").strip()
    if answer_text:
        st.write(answer_text)
    else:
        st.warning("本次调用返回空回答，请检查接口状态或再次重试。")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("success", str(bool(response.get("success", False))))
    m2.metric("input tokens", str(response.get("input_tokens")))
    m3.metric("output tokens", str(response.get("output_tokens")))
    m4.metric("latency(s)", f"{response.get('latency_sec', 0.0):.2f}")
    st.caption(f"cost_usd={response.get('cost_usd')} | error={response.get('error_type', '')}")


def page_home() -> None:
    st.header("系统首页")
    _render_metric_row()
    st.markdown("### 系统功能概览")
    st.write(
        "本系统面向多任务大模型路由场景，围绕数据接入、任务识别、模型池管理、在线路由调用、"
        "实验图表展示以及结果日志查看开展设计。前端用于集中展示系统状态和真实调用过程，"
        "后端承接画像统计、候选模型排序以及 API 调用。"
    )
    flow = pd.DataFrame(
        [
            ["1", "案例输入", "接收演示样例或人工输入文本。"],
            ["2", "任务识别", "确定分类、抽取、生成、问答、推理或摘要任务。"],
            ["3", "候选排序", "结合画像、预算和安全等级生成模型候选列表。"],
            ["4", "模型调用", "既可以执行画像路由，也可以指定扩展模型进行直连调用。"],
            ["5", "结果回流", "记录成本、时延、词元数和最终输出，供实验分析使用。"],
        ],
        columns=["步骤", "环节", "说明"],
    )
    st.dataframe(flow, use_container_width=True, hide_index=True)


def page_route_demo() -> None:
    st.header("在线路由演示")
    demos = _load_demo_rows()
    runtime = ModelPoolRuntime()

    source = st.radio("输入方式", ["演示样例", "手动输入"], horizontal=True)
    default_task = "summary"
    default_text = ""
    if source == "演示样例" and demos:
        idx = st.selectbox("选择演示样例", range(len(demos)), format_func=lambda i: _demo_label(demos[i]))
        demo = demos[idx]
        default_task = str(demo.get("task_type", "summary"))
        default_text = str(demo.get("merged_text", "")).strip()

    task_keys = list(TASK_ZH.keys())
    task_type = st.selectbox(
        "任务类型",
        task_keys,
        index=task_keys.index(default_task) if default_task in task_keys else 0,
        format_func=lambda x: TASK_ZH.get(x, x),
    )
    auto_detect = st.checkbox("根据输入自动识别任务类型", value=False)

    call_mode = st.radio("调用方式", ["画像路由自动选择", "指定模型"], horizontal=True)
    selected_models: List[str] = []
    if call_mode == "指定模型":
        direct_models = _available_direct_models(runtime)
        default_models = [model_id for model_id in ["deepseek_v32", "qwen35_plus", "qwq_plus"] if model_id in direct_models]
        selected_models = st.multiselect(
            "选择可用模型",
            direct_models,
            default=default_models or direct_models[:1],
            format_func=_model_display_name,
        )
        st.caption("系统会在已选模型范围内完成本次调用，并展示最终返回内容。")

    budget_level = st.selectbox("预算档位", ["low", "medium", "high"], index=1)
    security_level = st.selectbox("安全等级", ["public", "internal", "restricted"], index=0)
    include_codegen = st.checkbox("启用代码增强模型", value=False)
    merged_text = st.text_area(
        "案例输入",
        value=default_text,
        height=240,
        placeholder="在这里输入完整案例内容，可以把任务要求、问题文本和补充上下文一起放进来。",
    )

    if st.button("运行在线调用", type="primary", use_container_width=True):
        content = str(merged_text or "").strip()
        if not content:
            st.warning("当前没有可调用的案例内容，请先输入或选择演示样例。")
            return
        actual_task = classify_task(content) if auto_detect else task_type
        st.success(f"识别任务类型：{TASK_ZH.get(actual_task, actual_task)}")
        st.caption(TASK_DESC.get(actual_task, ""))

        try:
            if call_mode == "指定模型":
                if not selected_models:
                    st.warning("请先选择至少一个可用模型。")
                    return
                st.markdown("### 指定调用模型")
                result = _run_direct_models(runtime, selected_models, actual_task, content)
                chosen = result.get("chosen") or {}
                chosen_model = chosen.get("model_id")
                if chosen_model:
                    st.info(f"本次调用模型：`{_model_display_name(chosen_model)}`")
                _render_response(result["response"])
                return

            result = _run_live_route(runtime, actual_task, content, budget_level, security_level, include_codegen)
        except Exception as exc:
            st.error(f"调用失败：{type(exc).__name__}: {exc}")
            return

        candidates = result["candidates"]
        if not candidates:
            st.warning("当前约束下没有可用候选模型，请检查预算档位、安全等级或配置。")
            return
        st.markdown("### 候选模型排名")
        _render_candidate_cards(candidates)

        chosen = result["chosen"]
        if chosen:
            st.markdown("### 最终命中模型")
            st.info(
                f"选择结果：`{_model_display_name(chosen['model_id'])}` | provider=`{chosen['provider']}` | "
                f"tier=`{chosen['cost_tier']}` | 综合分=`{chosen['score']:.4f}`"
            )
        _render_response(result["response"])


def page_model_pool() -> None:
    st.header("模型池管理")
    model_df = _load_model_registry_df(enabled_only=False)
    if model_df.empty:
        st.info("尚未读取到模型池配置。")
        return
    cols = ["模型名称", "model_id", "接入方式", "provider", "enabled", "cost_tier", "capabilities", "security_scope"]
    st.dataframe(model_df[[c for c in cols if c in model_df.columns]], use_container_width=True, hide_index=True)

    st.markdown("### 模型接入说明")
    st.write(
        "画像路由模型用于正式路由排序，扩展直连模型用于演示或临时接入。扩展模型不需要重新构建画像，"
        "只要在环境变量中配置对应 API Key、Base URL 和模型名称，就可以在在线路由演示中被直接调用。"
    )

    profile_df = _load_profile_df()
    if not profile_df.empty:
        st.markdown("### 分任务画像摘要")
        st.dataframe(profile_df, use_container_width=True, hide_index=True)


def page_task_manage() -> None:
    st.header("任务类型管理")
    task_catalog = _load_json(TASK_CATALOG, {"tasks": []})
    task_df = pd.DataFrame(task_catalog.get("tasks", []))
    if task_df.empty:
        task_df = pd.DataFrame({"task_type": list(TASK_ZH.keys())})
    task_df["中文名称"] = task_df["task_type"].map(TASK_ZH).fillna(task_df["task_type"])
    task_df["说明"] = task_df["task_type"].map(TASK_DESC).fillna("")
    st.dataframe(task_df, use_container_width=True, hide_index=True)


def page_experiment_assets() -> None:
    st.header("实验图表管理")
    fig1 = CHAPTER_ASSETS / "5_combined_manual_ours_strict_eagle_only.png"
    fig2 = CHAPTER_ASSETS / "6_combined_manual_ours_random_oracle.png"
    col1, col2 = st.columns(2)
    with col1:
        if fig1.exists():
            st.image(str(fig1), caption="Ours 与 Eagle 的统一预算对比图", use_container_width=True)
    with col2:
        if fig2.exists():
            st.image(str(fig2), caption="Ours、Random 与 Oracle 的统一预算对比图", use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        path = CHAPTER_ASSETS / "figure2_task_adaptation_cost.png"
        if path.exists():
            st.image(str(path), caption="分任务模型分配与平均成本分布图", use_container_width=True)
    with col4:
        path = CHAPTER_ASSETS / "ours_cost_performance_frontier.png"
        if path.exists():
            st.image(str(path), caption="Ours 成本性能前沿图", use_container_width=True)

    table = _load_csv(CHAPTER_ASSETS / "table4_budget_node_accuracy.csv")
    if not table.empty:
        st.markdown("### 预算节点准确率与最终成本")
        st.dataframe(table, use_container_width=True, hide_index=True)


def page_result_logs() -> None:
    st.header("结果日志查看")
    df = _load_results_df()
    if df.empty:
        st.info("尚未读取到在线路由结果。")
        return
    st.dataframe(df, use_container_width=True)


def page_system_config() -> None:
    st.header("系统配置")
    config_rows = [
        ["画像摘要文件", str(PROFILE_SUMMARY.relative_to(ROOT))],
        ["在线结果文件", str(ROUTER_RESULTS.relative_to(ROOT))],
        ["任务样例文件", str(EVAL_DATASET.relative_to(ROOT))],
        ["模型池配置", str(MODEL_REGISTRY.relative_to(ROOT))],
        ["第四章图表目录", str(CHAPTER_ASSETS.relative_to(ROOT))],
        ["扩展直连模型", "deepseek-v3.2、deepseek-v3.1、qwen3.5-plus"],
    ]
    st.dataframe(pd.DataFrame(config_rows, columns=["配置项", "路径/说明"]), use_container_width=True, hide_index=True)


st.set_page_config(page_title="成本性能自适应大模型路由系统", layout="wide")

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] {
        font-size: 20px;
    }
    .block-container {
        padding-top: 1.2rem;
        max-width: 1500px;
    }
    h1 { font-size: 2.85rem !important; }
    h2 { font-size: 2.3rem !important; }
    h3 { font-size: 1.8rem !important; }
    h4 { font-size: 1.45rem !important; }
    p, li, div[data-testid="stMarkdownContainer"] {
        font-size: 1.15rem;
        line-height: 1.72;
    }
    label, .stSelectbox label, .stTextArea label, .stRadio label, .stCheckbox label {
        font-size: 1.16rem !important;
        font-weight: 700 !important;
    }
    textarea, input, div[data-baseweb="select"] {
        font-size: 1.18rem !important;
        line-height: 1.65 !important;
    }
    textarea {
        min-height: 250px !important;
    }
    [data-testid="stSidebar"] {
        background: #213036;
        min-width: 255px;
    }
    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
        font-size: 1.12rem;
    }
    [data-testid="stSidebar"] h2 {
        font-size: 1.55rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 2.75rem !important;
        font-weight: 800 !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 1.2rem !important;
        font-weight: 800 !important;
    }
    button[kind="primary"] {
        font-size: 1.22rem !important;
        font-weight: 800 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## 路由管理系统")
st.sidebar.caption("成本性能自适应大模型路由")

page = st.sidebar.radio(
    "功能导航",
    ["系统首页", "在线路由演示", "模型池管理", "任务类型管理", "实验图表管理", "结果日志查看", "系统配置"],
)

st.title("成本性能自适应大模型路由系统")

if page == "系统首页":
    page_home()
elif page == "在线路由演示":
    page_route_demo()
elif page == "模型池管理":
    page_model_pool()
elif page == "任务类型管理":
    page_task_manage()
elif page == "实验图表管理":
    page_experiment_assets()
elif page == "结果日志查看":
    page_result_logs()
else:
    page_system_config()
