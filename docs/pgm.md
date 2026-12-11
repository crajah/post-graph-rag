---
layout: default
title: "Probabilistic Graph Model (PGM) in post-graph-rag"
description: "Opt-in Discrete Factor Graph compilation, Dawid-Skene latent source reliability, calibrated posteriors, conflict vs. ignorance separation, and counterfactual queries in PostgreSQL."
---

# Probabilistic Graph Model (PGM) (`v1.29.0` to `v1.31.0`)

`post-graph-rag>=1.29.0` (built on `post-graph>=1.22.0`; with domain-coupled `R_{p,d}` in `v1.30.0` and Bayesian Decision Layer integration in `v1.31.0`) adds a strictly opt-in **Probabilistic Graph Model (PGM)** layer over the bi-temporal knowledge graph, compiling extracted triples, source documents, ontology constraints, and Continuous-Time Signals into a discrete `FactorGraph` solved by pure-Python exact log-domain tree BP and damped probability-space Loopy Belief Propagation (zero NumPy required).

When `enable_pgm=False` (the default), zero `_pg_pgm_*` tables are created, zero PGM queries execute, and retrieval is 100% identical to baseline.

**[Back to `post-graph-rag` Overview](index.html)** · **[MCP (`v0.5.0`, 31 tools)](mcp.html)** · **[Decision & EVPI](decision.html)** · **[Domain Trust](domain-trust.html)** · **[Value Learning](value-learning.html)** · **[GitHub](https://github.com/crajah/post-graph-rag)**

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

## Verified Benchmark Results (Real PostgreSQL 18 + `pgvector`)

Measured on live PostgreSQL 18 across real Salesforce FaithEval pairs and poison sweeps (`evaluation/paper3_pgm_eval.py`, 0 NumPy, 0 LLM calls):

| Metric | Verified Result |
| :--- | :--- |
| **Conflict vs. unverified ignorance (`200` qid-matched FaithEval pairs)** | Jensen-Shannon distance `conflict_score`: **`AUROC = 1.0000`** (`10.45 ms`, Mann-Whitney `p = 2.82e-39`) vs. Shannon entropy `AUROC = 0.0000` (`0.974` vs. `1.000` bits) |
| **Poisoned-source truth discovery (`80` FaithEval claims, `10%-50%` poison, 0 labels)** | **`96.3%-100.0%`** overall accuracy (**`97.5%`** at `50%` poison vs. Majority `67.5%`, `TruthFinder` `70.0%`, majority-init `EM Dawid-Skene` `0.0%` symmetry flip); **`90.0%-100.0%`** minority-truth slice; Brier `0.0009-0.0307`; 10-bin ECE `0.0096-0.0294`; `E[R_clean] ~ 0.900` vs. `E[R_poison] ~ 0.100` |
| **Pure-Python tree BP exactness vs. brute force** | **`4.44e-16`** maximum absolute marginal error (IEEE-754 machine epsilon across Unary, SourceReliability, `AtMostOneMutex`, and Noisy-OR) |
| **`O(m)` `AtMostOneMutexFactor` & multi-component Loopy BP scaling** | Mutex `0.37 ms` (`m=20`) to `3.42 ms` (`m=200`); Loopy BP **`8.37 ms`** (150 vars / 180 factors) to **`1.15 s`** (20,000 vars / 24,000 factors) in pure Python |
| **Non-mutating counterfactual clamping (`30%` poison graph)** | Converged in `31` iterations with **`0.0`** max drift across all `169` persisted `_pg_pgm_beliefs` rows |
| **Domain-coupled `R_{p,d}` (`v1.30.0`, `use_domain_transfer=True`)** | Corroborated `restaurants` (`0.6722`) transfers gently to overlapping `movies` (`0.5506`) with **`0.000000`** bleed into disjoint `personal_finance` (`0.5000` prior) |
| **Bi-temporal & multi-tenant isolation** | **`0.0%`** future leakage under `as_of`/`as_believed_at`; **`0.0%`** cross-realm/space leakage |

---

## Configuration & MCP Tools

- **`RAGConfig` / env vars:** `enable_pgm` (`RAG_ENABLE_PGM=0`), `use_pgm_in_retrieval` (`RAG_USE_PGM_IN_RETRIEVAL=0`), `include_beliefs_in_context` (`RAG_INCLUDE_BELIEFS_IN_CONTEXT=0`), `pgm_min_posterior` (`RAG_PGM_MIN_POSTERIOR`), `pgm_mutex_epsilon` (`RAG_PGM_MUTEX_EPSILON=0.01`), `pgm_damping` (`RAG_PGM_DAMPING=0.5`), `pgm_max_iter` (`RAG_PGM_MAX_ITER=30`).
- **`QueryParam` overrides:** `use_pgm`, `min_posterior_prob`, `include_beliefs_in_context`, `pgm_evidence`.
- **MCP tools (`post-graph-rag-mcp v0.5.0`, 31 tools):** `solve_beliefs`, `most_uncertain_facts`, `source_reliability`, plus `use_pgm`, `min_posterior_prob`, and `include_beliefs_in_context` on `recall`.
