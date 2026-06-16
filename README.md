# LLM Multi-Model Dynamic Router

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![LLM](https://img.shields.io/badge/LLM-Routing-green)

A high-performance dynamic routing engine for Large Language Models (LLMs). This project optimizes the **Cost-Performance Pareto Frontier** by dynamically dispatching user queries to the most suitable models (e.g., strong/expensive vs. weak/affordable models) based on query complexity, historical profiling, and explicit budget constraints.

## 🌟 Key Features

*   **Dynamic Decision Routing**: Intelligent routing heads (including Baseline, Heuristic Strategy, and ML-based Learned Router) to predict whether a lightweight model can successfully answer a query, failing over to stronger models only when necessary.
*   **Anchor Bank Retrieval**: Utilizes a vector-based Anchor Bank (FAISS-backed) to map incoming user queries to historically profiled benchmark questions, enabling accurate few-shot routing predictions.
*   **Comprehensive Profiling Engine**: Robust pipelines to profile model pools (OpenAI, ZhipuAI, etc.) for generation format consistency and logical accuracy.
*   **Cost-Accuracy Tradeoff Analysis**: Built-in scripts to compute and analyze offline trade-offs, providing dynamic routing thresholds based on specific token-budget targets.
*   **Interactive Streamlit Dashboard**: A fully featured white-box dashboard (`streamlit_routing_dashboard.py`) for live monitoring, routing replay, trace inspection, and real-time comparative visualization.

## 🏗️ Architecture & Core Modules

*   `model_pool_runtime.py`: Abstracted runtime execution engine for multi-vendor LLM concurrent calling and error handling.
*   `anchor_bank.py`: Vector datastore managing embedded 'anchors' of known query-performance pairs.
*   `train_learned_router_head.py`: Trains lightweight classification heads that decide the "predictive confidence" of weak models on new queries.
*   `run_step2_online_router.py`: The main online routing pipeline that connects the anchor bank, runtime env, and decision head.

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/your-username/llm-router.git
cd llm-router

# Install dependencies (Assuming requirements.txt exists)
pip install -r requirements.txt
```

Set up your API keys in a `.env` file (the router supports standard OpenAI-compatible endpoints):
```env
OPENAI_API_KEY=sk-....
ZHIPUAI_API_KEY=....
```

### 2. Data Preparation & Profiling

```bash
# Prepare the unified dataset from raw sources
python prepare_unified_datasets.py --out_dir datasets_unified --seed 42

# Profile the available models on a calibration subset
python profile_model_pool.py --calibration_path datasets_unified/calibration_v1.jsonl --out_dir artifacts_v2/profiling
```

### 3. Run the Router

```bash
# Execute the baseline routing simulation
python router_baseline_v2.py \
    --input_path datasets_unified/calibration_v1.jsonl \
    --summary_path artifacts_v2/profiling/profile_summary.csv \
    --out_dir artifacts_v2/router
```

### 4. Launch the Dashboard

Visualize the routing behavior, cost savings, and model fallbacks interactively:

```bash
streamlit run streamlit_routing_dashboard.py
```

## 📊 Evaluation & Trade-offs

By integrating strong commercial models and fast, cost-effective models, this router can drastically reduce total token usage while maintaining an accuracy comparable to an "all-strong" routing approach. Detailed pareto-frontier statistics can be generated via `analyze_offline_tradeoffs.py`.

---
*Built for optimizing multi-model agentic workflows and dynamic LM pipelining.*
