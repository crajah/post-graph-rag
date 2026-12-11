---
layout: default
title: "Domain-Scoped Transferable Trust & Belief-Time Hardening in post-graph-rag (v1.30.0)"
description: "Concept-DAG domain transfer, hard disjoint_with barriers, orthogonal integrity vs. competence in Value Learning, domain-coupled Dawid-Skene PGM, 29th MCP tool infer_domain_trust, and zero-leakage entity belief-time gating."
---

# Domain-Scoped Transferable Trust & Belief-Time Hardening (`v1.30.0`)

`post-graph-rag>=1.30.0` (built on `post-graph>=1.23.0`, alongside `post-graph-rag-mcp>=0.4.0`, latest `v0.5.0` with 31 tools) ships two major governance and reasoning upgrades:

1. **Domain-Scoped Transferable Trust:** Connects your stored Semantic Concept DAG, `OntologySpec.disjoint_with`, Continuous-Time Signals, Predicted vs. Actual Value Learning, and Probabilistic Graph Model (PGM) so competence transfers smoothly across related domains (for example, `restaurants -> movies`) while staying strictly blocked across disjoint high-stakes domains (for example, `restaurants -> doctors`). Strictly opt-in (`enable_domain_transfer=False` default, zero new database tables, zero overhead when disabled).
2. **Entity-Vertex Belief-Time Gating (`as_believed_at`):** Closes the remaining historical entity-channel leakage identified in Paper 2 (`arXiv:2612.14093`, Q7) by reconstructing point-in-time entity descriptions from `entities_data` snapshots strictly through `post-graph` abstractions (`10/10 -> 0/10` Boeing 10-K leaking queries, Fisher `p = 1.08e-5`, `0` extra database queries when `as_believed_at=None`).

**[Back to `post-graph-rag` Overview](index.html)** · **[MCP (`v0.5.0`, 31 tools)](mcp.html)** · **[Decision & EVPI](decision.html)** · **[Value Learning](value-learning.html)** · **[PGM](pgm.html)** · **[GitHub](https://github.com/crajah/post-graph-rag)**

---

## 1. Domain-Scoped Transferable Trust

A single scalar trust score cannot express how human and enterprise trust actually behaves. Trusting a friend's restaurant recommendations carries real signal for movies, moderate signal for travel, and zero authority for medical diagnoses.

### Automatic Concept-DAG `DomainTransferGraph`

`rag.build_domain_transfer_graph()` compiles a standalone `post_graph.DomainTransferGraph` directly from your stored Concepts and Ontology:

- **Hard `disjoint_with` barriers:** Pulled from both `concept_associations` (`relation_type="disjoint_with"`) and `OntologySpec.disjoint_with`, with automatic downward propagation to all `is_a` / `part_of` descendants. A disjoint barrier unconditionally returns `affinity = 0.0` and cannot be bypassed by embeddings or overlaps.
- **Explicit lateral overlaps:** `overlaps_with` (default `0.70`), `relates_to` (`0.50`), and `depends_on` (`0.35`), honoring explicit edge payload `affinity` / `weight` when provided.
- **Hierarchy attenuation:** `concept_hierarchy` (`is_a`, `part_of`) transfers along lowest-common-ancestor paths with configurable `domain_transfer_hierarchy_decay` (default `0.6`).
- **Conservative embedding fallback:** Concept embeddings provide thresholded cosine fallback (`domain_transfer_embedding_threshold = 0.65`) only when no barrier or explicit rule applies.
- **Stakes inheritance:** Setting `domain_stakes={"medical": "high"}` (or storing `stakes="high"` on a Concept vertex) propagates to descendants like `"doctors"`, flagging unverified competence via `high_stakes_unverified=True`.

### Orthogonal Integrity, Value Learning, and PGM Integration

- **Read-time `infer_domain_trust()`:** Evaluates baseline integrity (`signals["trust"]`) strictly orthogonally from domain competence (`signals["value_credit:<domain>"]`), combining direct domain history, lazy cross-domain transfer, and optional 2-hop asymmetric-negative endorsement walks (`trusts`, `endorsed`, `vouched_for`, `recommended_by`).
- **Value Learning (`predict_value` + `record_outcome`):** When `use_domain_transfer=True` (or `RAGConfig(enable_domain_transfer=True)`), `predict_value(..., context="movies")` pulls transferred source competence lazily at read time while `record_outcome()` writes credit strictly to the target domain (`value_baseline_spillover = 0.0` by default) and automatically damps over-optimistic transfer factors when a transferred prediction misses (`damp_empirical_affinity=True`).
- **Domain-Coupled PGM (`solve_beliefs`):** Pass `use_domain_transfer=True` (with optional `edge_domains` and `domain_coupling_strength=8.0`) to introduce per-domain latent source reliability variables `R_{p,d}` coupled via `PairwiseFactor` potentials weighted by `affinity(d1, d2)`. A source proven reliable in `restaurants` strengthens its prior in `movies` while leaving its `medical` reliability uncoupled when `disjoint_with` holds.

### Python Quick Start

```python
from post_graph_rag import GraphRAG, RAGConfig

rag = GraphRAG(RAGConfig(
    enable_signals=True,
    enable_value_learning=True,
    enable_pgm=True,
    enable_domain_transfer=True,
    domain_stakes={"medical": "high"},
))
await rag.initialize()

# Compile DomainTransferGraph automatically from stored Concepts & OntologySpec
dtg = await rag.build_domain_transfer_graph()

# Infer orthogonal integrity vs. domain competence lazily at read time
movies = await rag.infer_domain_trust("Alice", domain="movies", transfer_graph=dtg)
doctors = await rag.infer_domain_trust("Alice", domain="doctors", transfer_graph=dtg)
print("Movies competence:", movies.competence_trust, "uncertainty:", movies.uncertainty)
print("Doctors competence:", doctors.competence_trust, "unverified:", doctors.high_stakes_unverified)

# Cold-start value prediction with lazy cross-domain transfer + target-only outcome update
pred = await rag.predict_value("Oppenheimer", context="movies", use_domain_transfer=True)
receipt = await rag.record_outcome("Oppenheimer", actual_value=4.5, scale="stars5", context="movies")

# Domain-coupled Dawid-Skene belief propagation (R_{p,d})
report = await rag.solve_beliefs(use_domain_transfer=True, domain_transfer_graph=dtg)
```

### MCP Tool (`post-graph-rag-mcp>=0.4.0`, `v0.5.0` has 31 tools)

`infer_domain_trust(target, domain, kind="entity", max_hops=2, hop_decay=0.5, domain_stakes=None, space=None)` exposes the full `DomainTrustReading` dictionary (`integrity_trust`, `competence_trust`, `effective_trust`, `uncertainty`, `high_stakes_unverified`, `direct_competence`, `transferred_competence`, `multihop_competence`, and `evidence_details`) directly to Claude Code, Gemini CLI, Cursor, and VS Code.

---

## 2. Entity-Vertex Belief-Time Gating (`as_believed_at`)

Previously, `query_data(..., as_believed_at=T)` gated chunks, relations, and Concept dossiers strictly to belief time `<= T`, while entity vertices still returned their latest merged `description` (which could include facts ingested after `T` when an entity was later re-described).

`v1.30.0` closes this gap completely through `post-graph`'s append-only `entities_data` history table:

- **Zero overhead on standard queries:** When `as_believed_at=None`, zero extra queries execute and retrieval latency is unchanged.
- **Exact point-in-time reconstruction when `as_believed_at=T`:** Entities first observed strictly after `T` are excluded from retrieval; entities that existed at or before `T` are hydrated with their latest `entities_data` snapshot at `timestamp <= T` (so later description merges never leak backward into historical audits).
- **Consistent across all retrieval channels:** Applies uniformly across `local`, `global`, `hybrid`, `mix`, and `naive` modes as well as `recall_as_of` in `post-graph-rag-mcp`.

---

## 3. Verified Benchmark Results (Real PostgreSQL 18 + `pgvector`)

### Suite 3: Epinions Multi-Domain Trust & Guha (2004) (`evaluation/paper3_domain_trust_eval.py`)

Measured across `40` real multi-domain Epinions users (`400` cold-start Movies predictions, production default `embedding_threshold=0.65`), `40` real 2-hop `trust.txt` chains, and `25` cross-domain disagreement users:

| Trust Architecture | Cold-Start Movies MAE | Personal Fin. / Hardware Leak | High-Stakes Guard | 2-Hop Distrust Flips | Predict p50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Global Scalar Trust | `0.7235` | `100.0%` | `0.0%` | -- | -- |
| Guha (2004) Global `B` / `B^2` | `0.7162` | `84.5%` | `0.0%` | `40/40 (100%)` | -- |
| Embedding-Only (`tau=0.65`, no barrier) | `0.7408` | `95.0%` | `0.0%` | -- | `6.24 ms` |
| Isolated Per-Domain (no transfer) | `0.7458` | **`0.0%`** | `0.0%` | -- | `6.70 ms` |
| **`DomainTransferGraph` (`v1.31`, ours)** | `0.7423` (`p=2.19e-4` vs. Isolated) | **`0.0%`** | **`100.0%`** | **`0/40 (0%)`** | **`6.06 ms`** |

- **Empirical miss damping (`25` disagreement users):** Shrinks over-optimistic transfer affinity `0.5040 -> 0.0529` and cuts final miss MAE by **`31.1%`** (`1.0875 -> 0.7498`, Wilcoxon `p = 5.06e-6`) with `0.000000` baseline integrity drift.

### Suite 4: Five Boeing 10-K Entity Belief-Time Replay (`evaluation/paper3_entity_bitemporal_eval.py`)

| Retrieval Configuration | Future Chunks (10 Qs) | Leaking Queries (10 Qs) | Leaking Entities (80 Slots) | History DB Calls (40-Q Audit) | Latency p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Valid-Time Only (`as_believed_at=None`) | `87 / 126 (69.0%)` | `10 / 10 (100%)` | `14 / 80 (17.5%)` | `0` | `126.4 / 161.1 ms` |
| `v1.29` Bi-Temporal (un-gated entities) | `0 / 60 (0.0%)` | `10 / 10 (100%)` | `14 / 80 (17.5%)` | -- | -- |
| **`v1.31` Bi-Temporal (`entities_data` gated)** | **`0 / 60 (0.0%)`** | **`0 / 10 (0.0%)`** (`p=1.08e-5`) | **`0 / 80 (0.0%)`** | `316` | `135.5 / 154.3 ms` |

---

## Configuration Reference

| `RAGConfig` field | Environment variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `enable_domain_transfer` | `RAG_ENABLE_DOMAIN_TRANSFER` | `False` | Enable lazy Concept-DAG cross-domain transfer in `predict_value()` / `record_outcome()`. |
| `domain_transfer_embedding_threshold` | `RAG_DOMAIN_TRANSFER_EMBEDDING_THRESHOLD` | `0.65` | Minimum cosine similarity for embedding-fallback domain transfer. |
| `domain_transfer_hierarchy_decay` | `RAG_DOMAIN_TRANSFER_HIERARCHY_DECAY` | `0.6` | Per-hop attenuation along `is_a` / `part_of` concept hierarchy edges. |
| `domain_transfer_max_hops` | `RAG_DOMAIN_TRANSFER_MAX_HOPS` | `2` | Maximum interpersonal endorsement hops during `infer_domain_trust()`. |
| `domain_transfer_hop_decay` | `RAG_DOMAIN_TRANSFER_HOP_DECAY` | `0.5` | Per-hop attenuation factor for multi-hop endorsement walks. |
| `domain_stakes` | *(pass via config or call)* | `{}` | Mapping of domain name to `"low"`, `"medium"`, or `"high"` stakes (inherited by descendants). |
| `value_baseline_spillover` | `RAG_VALUE_BASELINE_SPILLOVER` | `0.0` | Target-only default (`0.0`) keeping domain competence orthogonal to baseline trust. |
