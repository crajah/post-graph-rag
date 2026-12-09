---
layout: default
title: "Predicted vs. Actual Value Learning in post-graph-rag"
description: "Opt-in zero-LLM 3-factor utility prediction (V_hat), append-only realized outcome ledger, attribution-weighted credit backpropagation, and context-aware ranking in PostgreSQL."
---

# Predicted vs. Actual Value Learning (`v1.28.0`)

`post-graph-rag>=1.28.0` (built on `post-graph>=1.21.0`) adds a strictly opt-in **Predicted vs. Actual Value** layer for closed-loop utility learning over recommendations, research papers, tools, suppliers, or any knowledge graph target.

All flags default to `False` or `None` (`enable_value_learning=False`), so existing deployments incur zero extra tables, zero extra queries, and 100% identical baseline retrieval.

**[Back to `post-graph-rag` Overview](index.html)** · **[MCP Guide](mcp.html)** · **[GitHub](https://github.com/crajah/post-graph-rag)**

---

## How It Works (Zero LLM Calls in the Loop)

1. **Deterministic 3-factor cold-start prediction (`predict_value`):**
   Before an item has ever been experienced, `predict_value(target, kind="entity", context=...)` computes a bounded `V_hat` in `[-1, 1]` with **zero LLM calls and zero embedding calls**, combining:
   - **Source factor (`w_source=0.45`):** Earned `value_credit` and `trust` Signals on the recommending source documents or recommender entities.
   - **Concept and graph neighborhood factor (`w_concept_graph=0.35`):** Earned `value_credit` across attached Semantic Concepts and 1-to-2-hop active graph neighbors.
   - **Semantic similarity factor (`w_knn=0.20`):** `pgvector` kNN (`search_similar_with_realized_value`) over previously experienced items in the same `(realm, space, context)`.
2. **Precision-weighted blending and uncertainty:**
   Once direct outcomes exist for the target, `ValuePrediction` smoothly blends cold-start `predicted_value` (`V_hat`) with time-decayed EWMA `realized_value` (`V_realized`) into `effective_value`, returning both calibrated `uncertainty` and human-readable `attribution` shares.
3. **Closed-loop outcome recording and credit backpropagation (`record_outcome`):**
   When the user experiences the recommendation, `record_outcome(target, actual_value, scale="stars5", context=...)`:
   - Computes `V_hat` and exact `attribution` prior to recording.
   - Appends an immutable event to PostgreSQL `outcome_events` with prediction error `delta = V_actual - V_hat`.
   - Backpropagates `learning_rate * weight * share * delta` onto the attributing sources, concepts, and neighbors via `value_credit` Signals (`propagate=False`, hub-safe `exclude_shared_hubs=True`, and context-to-baseline `baseline_spillover`).
4. **Value-aware retrieval and prompt tags:**
   Opt in via `RAGConfig` or per-query `QueryParam(use_value_ranking=True, value_context="quick_solo_lunch", min_value=0.0, include_value_in_context=True)`. Prompt lines receive compact annotations such as:
   - `[value: predicted=+0.82 (unseen, unc=0.41)]`
   - `[value: realized=+0.91 (3 visits, pred=+0.78)]`

---

## Quick Start

```python
from post_graph_rag import GraphRAG, QueryParam, RAGConfig

rag = GraphRAG(RAGConfig(
    enable_signals=True,
    enable_value_learning=True,
    use_value_in_retrieval=True,
    include_value_in_context=True,
))
await rag.initialize()

# 1. Predict expected utility before trying a recommendation (0 LLM calls)
pred = await rag.predict_value("Ramen Nagi", kind="entity", context="quick_solo_lunch")
print(pred.predicted_value, pred.effective_value, pred.uncertainty, pred.attribution)

# 2. Record realized experience (supports scale="signed" | "unit" | "stars5" or implicit outcomes)
receipt = await rag.record_outcome(
    "Ramen Nagi",
    actual_value=5.0,
    scale="stars5",
    context="quick_solo_lunch",
)
print("Prediction error:", receipt.prediction_error, "Credit updates:", len(receipt.credit_updates))

# 3. Inspect immutable outcome history and learning-curve calibration stats
history = await rag.get_outcome_history("Ramen Nagi", context="quick_solo_lunch")
stats = await rag.value_calibration_stats(context="quick_solo_lunch")
print(f"MAE={stats.mae:.3f}, early={stats.early_mae:.3f}, late={stats.late_mae:.3f}")

# 4. Context-aware retrieval ranking and floor filtering
res = await rag.query(
    "Where should I grab lunch?",
    param=QueryParam(
        mode="mix",
        value_context="quick_solo_lunch",
        use_value_ranking=True,
        min_value=0.0,
        include_value_in_context=True,
    ),
)
```

---

## Verified Benchmark Results (Real PostgreSQL + `pgvector`)

Measured in `tests/test_value_rag.py` over 60 closed-loop recommendation trials across restaurants and research papers:

| Metric | Baseline | Learned `V_hat` (`v1.28.0`) |
| :--- | :--- | :--- |
| **Cold-start `predict_value()` latency** (`n=20`, 30 entities, 10 realized) | N/A | **5.43 ms median** (5.97 ms p95, **0** LLM calls, **0** embed calls) |
| **Held-out NDCG@5** | `0.1060` (vector) / `0.1071` (static signal) | **`0.9966`** |
| **Held-out Top-3 Realized Utility** | `-0.8567` (vector) / `-0.8333` (static signal) | **`+0.8833`** |
| **Learning Curve MAE (first-10 to last-10)** | `0.7568` (early) | **`0.2527`** (late, `p = 6.78e-10`; half-split `0.5435 -> 0.2865`) |
| **Context separation (unseen ramen)** | Mixed | **`+0.4797`** (`quick_solo_lunch`) vs. **`-0.5214`** (`date_night`) |
| **Cross-realm / cross-space leakage** | N/A | **`0.0%`** |

---

## Configuration & MCP Tools

- **`RAGConfig` / env vars:** `enable_value_learning` (`RAG_ENABLE_VALUE_LEARNING=0`), `use_value_in_retrieval` (`RAG_USE_VALUE_IN_RETRIEVAL=0`), `retrieval_value_weight` (`RAG_RETRIEVAL_VALUE_WEIGHT=0.25`), `retrieval_min_value` (`RAG_RETRIEVAL_MIN_VALUE`), `include_value_in_context` (`RAG_INCLUDE_VALUE_IN_CONTEXT=0`), `value_half_life_days` (`RAG_VALUE_HALF_LIFE_DAYS=180.0`), `value_learning_rate` (`RAG_VALUE_LEARNING_RATE=0.35`), `value_baseline_spillover` (`RAG_VALUE_BASELINE_SPILLOVER=0.25`).
- **`QueryParam` overrides:** `use_value_ranking`, `value_context`, `value_weight`, `min_value`, `include_value_in_context`.
- **MCP tools (`post-graph-rag-mcp>=0.2.0`):** `predict_value`, `record_outcome`, `value_calibration_stats`, plus value parameters on `recall`.
