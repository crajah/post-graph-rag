---
layout: default
title: "Probabilistic Graph Model (PGM) in post-graph-rag"
description: "Opt-in Discrete Factor Graph compilation, Dawid-Skene latent source reliability, calibrated posteriors, conflict vs. ignorance separation, and counterfactual queries in PostgreSQL."
---

# Probabilistic Graph Model (PGM) (`v1.29.0`)

`post-graph-rag>=1.29.0` (built on `post-graph>=1.22.0`) adds a strictly opt-in **Probabilistic Graph Model (PGM)** layer over the bi-temporal knowledge graph, compiling extracted triples, source documents, ontology constraints, and Continuous-Time Signals into a discrete `FactorGraph` solved by pure-Python damped Loopy Belief Propagation (zero NumPy required).

When `enable_pgm=False` (the default), zero `_pg_pgm_*` tables are created, zero PGM queries execute, and retrieval is 100% identical to baseline.

**[Back to `post-graph-rag` Overview](index.html)** · **[MCP Guide](mcp.html)** · **[GitHub](https://github.com/crajah/post-graph-rag)**

---

## What PGM Adds Above Signals and Supersession

Continuous-Time Signals give fast local `[-1, 1]` activation with decay and ripples, while supersession closes sequentially contradicted edges. Real multi-source corpora still need **global joint inference**:

1. **Dawid-Skene explaining-away without manual source labels:** Each source document carries a latent reliability variable `R_d` over discrete bins `(0.1, 0.3, 0.5, 0.7, 0.9)` coupled to its asserted facts via `SourceReliabilityFactor` and `NoisyOrFactor`. When one noisy source contradicts corroborated facts from reliable sources, BP automatically lowers `E[R_d]` for the noisy source and discounts its other uncorroborated claims.
2. **Calibrated uncertainty vs. active conflict:** Every solved fact exposes `posterior_prob`, Shannon `entropy_bits`, and `conflict_score`, cleanly separating **active contradiction** (`[p=0.50, HIGH CONFLICT, H=1.00]`) from **unverified ignorance** (`[p=0.50, unverified]`) in both structured output and LLM synthesis prompts.
3. **Ontology and Signals compilation:**
   - Bridges Continuous-Time Signals into log-odds via `beta * atanh(clip(s))`.
   - Compiles `functional_predicates` into linear `O(m)` `AtMostOneMutexFactor` cliques, `exclusive_predicate_groups` into soft pairwise mutexes, and Semantic Concept `is_a` / `disjoint_with` / `predicate_signatures` into soft implications and incompatibilities.
4. **Bi-temporal zero-leakage safety:** Lazy query-time subgraph BP (`QueryParam(use_pgm=True)`) compiles strictly from relations and source assertions visible at `as_of` and `as_believed_at`, guaranteeing zero future source or competitor leakage.
5. **Counterfactual reasoning (`query_conditional`):** Clamp any fact or source variable (`evidence={"edge:relations:42": "false"}` or `QueryParam(pgm_evidence=...)`) to run hypothetical belief propagation without mutating PostgreSQL.

---

## Quick Start

```python
from post_graph_rag import GraphRAG, QueryParam, RAGConfig

rag = GraphRAG(RAGConfig(
    enable_pgm=True,
    use_pgm_in_retrieval=True,
    include_beliefs_in_context=True,
    functional_predicates={"cfo"},
))
await rag.initialize()

# 1. Compile full space Factor Graph, solve via damped Loopy BP, and persist beliefs
report = await rag.solve_beliefs(space="default")
print(f"Converged={report.converged} in {report.elapsed_ms:.2f} ms ({report.num_variables} vars)")

# 2. Inspect inferred latent source reliability E[R_d] and highest-conflict claims
sources = await rag.get_source_reliability(space="default")
uncertain = await rag.most_uncertain_facts(limit=10, min_conflict=0.3, space="default")

# 3. Query with lazy bi-temporal-safe subgraph BP and posterior floor filtering
res = await rag.query(
    "Who is the current CFO?",
    param=QueryParam(
        mode="mix",
        use_pgm=True,
        min_posterior_prob=0.5,
        include_beliefs_in_context=True,
    ),
)

# 4. Counterfactual "what-if" query without mutating stored beliefs
cf = await rag.query_conditional(
    "Who is the CFO if the Q3 press release is false?",
    evidence={"vertex:documents:q3_press_release.txt": "0.1"},
)
```

---

## Verified Benchmark Results (Real PostgreSQL + `pgvector`)

Measured in `tests/test_pgm_rag.py` and `post-graph/tests/test_pgm.py`:

| Metric | Verified Result |
| :--- | :--- |
| **Pure-Python BP exactness vs. brute force** | `< 1e-10` max error across trees, chains, mutex, Noisy-OR, and clamped evidence |
| **Query-time subgraph BP latency** | **11.67 ms** median (150 vars / 180 factors); **1.04 s** for 20,000-var batch |
| **Dawid-Skene explaining-away (no manual `emit_source_signal`)** | Poisoned source `E[R_d] < 0.35`, clean sources `E[R_d] > 0.60`; poisoned uncorroborated posterior `< 0.35`, clean `> 0.60` |
| **Posterior calibration** | **Brier `< 0.05`**, **ECE `< 0.15`**, high-conflict vs. unverified `conflict_score` gap **`> 0.40`** |
| **Bi-temporal & multi-tenant isolation** | **`0.0%`** future leakage under `as_of`/`as_believed_at`; **`0.0%`** cross-realm/space leakage |

---

## Configuration & MCP Tools

- **`RAGConfig` / env vars:** `enable_pgm` (`RAG_ENABLE_PGM=0`), `use_pgm_in_retrieval` (`RAG_USE_PGM_IN_RETRIEVAL=0`), `include_beliefs_in_context` (`RAG_INCLUDE_BELIEFS_IN_CONTEXT=0`), `pgm_min_posterior` (`RAG_PGM_MIN_POSTERIOR`), `pgm_mutex_epsilon` (`RAG_PGM_MUTEX_EPSILON=0.01`), `pgm_damping` (`RAG_PGM_DAMPING=0.5`), `pgm_max_iter` (`RAG_PGM_MAX_ITER=30`).
- **`QueryParam` overrides:** `use_pgm`, `min_posterior_prob`, `include_beliefs_in_context`, `pgm_evidence`.
- **MCP tools (`post-graph-rag-mcp>=0.3.0`):** `solve_beliefs`, `most_uncertain_facts`, `source_reliability`, plus `use_pgm`, `min_posterior_prob`, and `include_beliefs_in_context` on `recall`.
