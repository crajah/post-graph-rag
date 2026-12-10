# post-graph-rag

[![CI](https://github.com/crajah/post-graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/crajah/post-graph-rag/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/post-graph-rag.svg)](https://pypi.org/project/post-graph-rag/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PostgreSQL 16+](https://img.shields.io/badge/PostgreSQL-16%20%7C%2018-blue.svg)](https://www.postgresql.org/)
[![arXiv Paper 1 (v4)](https://img.shields.io/badge/arXiv-2608.24921-b31b1b.svg)](https://arxiv.org/abs/2608.24921)
[![arXiv Paper 2](https://img.shields.io/badge/arXiv-2612.14093-b31b1b.svg)](https://arxiv.org/abs/2612.14093)

**Living, bi-temporal agent memory and Graph RAG on the PostgreSQL you already run.**

Most agent memory stacks are bolted-together museums: a vector DB, a graph DB, a cache, and static facts that never expire, never earn trust, and never fade. `post-graph-rag` replaces the entire stack with **one PostgreSQL + `pgvector` database** powered by [post-graph](https://github.com/crajah/post-graph):

- **Bi-temporal memory with deterministic supersession:** Later documents automatically close contradicted facts without LLM-dated guesswork, while preserving full `as_of` (valid time) and `as_believed_at` (audit time) history across chunks, relations, Concept dossiers, and point-in-time `entities_data` vertex snapshots (`v1.30.0`, `0.0%` historical leakage).
- **Continuous-time Signals:** Entities, relations, concepts, and raw document chunks carry exponentially decaying, bounded (`[-1, 1]`) `trust`, `salience`, `relevance`, or custom signals with bi-temporal, hub-safe ripple propagation and hard `min_signal` filtering.
- **Predicted vs. Actual Value Learning (`v1.28.0`):** Zero-LLM 3-factor cold-start utility prediction (`V_hat` in 5.4 ms median), immutable PostgreSQL `outcome_events` ledger with scale adapters (`signed`, `unit`, `stars5`), context separation, and attribution-weighted prediction-error credit backpropagation.
- **Probabilistic Graph Model (`v1.29.0`):** Pure-Python discrete Factor Graphs and damped Loopy Belief Propagation (zero NumPy required) delivering Dawid-Skene latent source reliability (`E[R_d]`), calibrated `posterior_prob` / `entropy_bits` / `conflict_score`, bi-temporal zero-leakage subgraph inference, and counterfactual `query_conditional()`.
- **Domain-Scoped Transferable Trust (`v1.30.0`):** Concept-DAG and `OntologySpec.disjoint_with` domain transfer (`build_domain_transfer_graph()`, `infer_domain_trust()`) keeping baseline integrity orthogonal to domain competence, transferring smoothly across related domains while enforcing hard `disjoint_with` and `high_stakes_unverified` barriers, coupling per-domain PGM source reliability `R_{p,d}`, and damping empirical transfer factors on prediction misses.
- **Bayesian Decision Layer & EVPI/VoI Active Verification (`v1.31.0`):** Composes PGM posteriors, Value Learning utility (with opt-in empirical-Bayes `use_empirical_bayes_prior=True`), and Domain Trust guards into Bayes-optimal `ACT` / `VERIFY` / `ABSTAIN` verdicts (`rag.decide()`), budget-constrained active verification queues ranked by net Value of Information (`rag.plan_verifications()`), and decision-annotated retrieval (`QueryParam(use_decision_policy=True)`).
- **Semantic Concept Overlay & Self-Auditing Ontology:** Acyclic concept DAGs (`is_a`, `part_of`), corpus-grounded dossiers, and PostgreSQL-persisted ontology discovery proposing functional predicates, signatures, and slot audits.
- **Production governance out of the box:** Batched `source_doc_keys` provenance (zero N+1), `UPDATE`-only zero-`DELETE` document tombstoning for least-privilege PostgreSQL roles, cosine similarity scores on retrieval, and strict `realm`/`space` multi-tenancy.
- **20-second IDE & agent memory:** [`post-graph-rag-mcp`](post-graph-rag-mcp/) ships **31 MCP tools & 6 resources** for Claude Code, Gemini CLI, Cursor, Windsurf, and VS Code with zero sidecar LLM API keys required.

No separate vector store. No graph engine to operate. One database, one backup, and ACID transactions that span your knowledge graph *and* your application tables.

---

## 🌟 Why `post-graph-rag`?

| Capability | `post-graph-rag` | Graphiti / Zep | Mem0 | LightRAG | MS GraphRAG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Storage stack** | **PostgreSQL + `pgvector` only** | Neo4j / FalkorDB | Vector DB + Graph DB | Custom / partial PG | Parquet / Vector DB |
| **Bi-temporal (`as_of` valid + `as_believed_at` audit)** | **Yes** | Yes | No | No | No |
| **Deterministic supersession (doc order + functional predicates)** | **Yes** | Partial (LLM-dated) | Overwrites / flat | No | No |
| **Continuous-time decaying Signals & hub-safe ripple** | **Yes** | No | No | No | No |
| **Predicted vs. Actual Value learning & credit assignment** | **Yes** | No | No | No | No |
| **Probabilistic Graph Model (Factor Graphs, BP, Dawid-Skene)** | **Yes** | No | No | No | No |
| **Domain-Scoped Transferable Trust (`disjoint_with`, `R_{p,d}`)** | **Yes** | No | No | No | No |
| **Bayesian Decision Layer & EVPI/VoI (`decide`, `plan_verifications`)** | **Yes** | No | No | No | No |
| **Semantic Concept DAG overlay & self-auditing ontology** | **Yes** | No | No | No | No |
| **Batched provenance & zero-`DELETE` tombstoning** | **Yes** | No | No | No | No |
| **Controlled predicate vocabulary + negation flag** | **Yes** | No | No | No | No |
| **Hierarchical community detection & summaries** | **Yes** | No | No | No | Yes |
| **ACID transactions spanning graph & app tables** | **Yes** | No | No | No | No |
| **31-tool zero-key MCP server (local Postgres + ONNX)** | **Yes** | No | No | No | No |
| **License** | **Apache 2.0** | Apache 2.0 | Apache 2.0 (OSS subset) | MIT | MIT |

---

## 📈 Benchmarks

Papers: [arXiv:2608.24921](https://arxiv.org/abs/2608.24921) (Bi-Temporal Graph RAG, v4) · [arXiv:2612.14093](https://arxiv.org/abs/2612.14093) (Living, Governed Agent Memory: Decaying Signals, Hub-Safe Retraction, Concept Overlays & Self-Auditing Ontologies) · Full methodology, ablations & harnesses: [evaluation/README.md](evaluation/README.md) · [Interactive write-up](https://crajah.github.io/post-graph-rag/).

### 1. LongMemEval: full 500-question long-horizon chat memory

All six question types, nothing sampled, compared against Zep's published numbers for Graphiti ([arXiv:2501.13956](https://arxiv.org/abs/2501.13956)):

| System | Overall | Multi-session | Temporal | Knowledge-update |
| :--- | ---: | ---: | ---: | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **94.0%** | **90.2%** | **96.2%** | **94.9%** |
| Zep/Graphiti · `gpt-4o` | 71.2% | 57.9% | 62.4% | 83.3% |
| Zep/Graphiti · `gpt-4o-mini` | 63.8% | 40.6% | 36.5% | 76.9% |
| Full-context baseline · `gpt-4o` | 60.2% | 44.3% | 45.1% | 78.2% |

*Qualifications: Zep grades with GPT-4o; this run uses a three-model majority panel excluding the answering model from its own jury; one question of 500 is excluded because neither extraction prompt could extract triples from that session. Every failing case and frozen config ships in `evaluation/longmemeval/`.*

### 2. ECT-QA: adversarial multi-quarter financial earnings calls

Sixteen quarters per company where every metric is restated every quarter and only the period separates values ([ECT-QA](https://arxiv.org/abs/2510.13590), element-wise judge protocol):

| System | Correct ↑ |
| :--- | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **80.7%** *(second model-family judge: 80.5%)* |
| TG-RAG *(published)* | 59.9% |
| LightRAG *(published)* | 40.6% |
| GraphRAG *(published)* | 40.5% |

*Incorrect elements sit at 14.4%, refusals at 4.9%, and relative-time questions produce zero incorrect elements. Measured on 78 questions across 6 companies.*

### 3. LoCoMo: full 10-conversation, 1,986-question conversational memory

All 10 conversations (**272 sessions**, all **1,986** official questions, nothing sampled) of Snap Research [LoCoMo](https://github.com/snap-research/locomo) (`locomo10.json`), evaluated on the same `gemini-3.6-flash` + `gemini-embedding-001` stack via OpenRouter with an **independent 3-model majority judge panel** (`deepseek-v4.1-flash-1017` `99.0%`, `qwen3.8-flash` `99.0%`, `openai/gpt-oss-120b` `96.6%` agreement; Gemini excluded from its own jury):

| System / Slice | N | Overall (All 5) | Cat 1–4 (Mem0 slice) | Single-Hop | Temporal | Multi-Hop | Adversarial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **post-graph-rag (`agentic_query`)** · `gemini-3.6-flash` (all 10 convs, 272 sessions) | **1,986** | **91.4%** | **90.2%** | **95.6%** | **87.5%** | **83.7%** | **95.5%** |
| **post-graph-rag (single-pass)** · `gemini-3.6-flash` (Conv 0–7, 217 sessions) | 1,586 | 86.9% | 84.6% | 91.2% | 86.3% | 70.4% | 95.0% |
| **post-graph-rag** · local Ollama `qwen3:8b` paired (4 / 8 sessions, \$0 cost) | 22 / 44 | 81.8% / 77.3% (+4.5 pts) | - | 100.0% | 60.0% / 70.0% | 80.0% / 60.0% | 100.0% / 90.0% |
| Zep / Graphiti *(published baseline range)* | 1,540 | - | 74.0%–79.4% | - | - | - | - |
| Letta *(published baseline)* | 1,540 | - | ~74.0% | - | - | - | - |
| Mem0 / Mem0-Graph *(published paper baselines)* | 1,540 | - | 66.9%–68.4% | - | - | - | - |
| Standard Vector RAG *(published baseline)* | 1,540 | - | 58.0%–61.0% | - | - | - | - |

*Qualifications: `agentic_query()` runs an iterative plan -> retrieve -> critique -> refine loop (`max_steps=3`, averaging `1.94` steps across all 1,986 QAs) over PostgreSQL + `pgvector` with `gleaning_passes=1`, LoCoMo `blip_caption` image descriptions, and exact calendar weekday headers (`Conv 0` peaked at `96.0%`, `Conv 7` at `95.0%`, `Conv 2` at `94.3%`). Third-party rows reflect published baseline paper/benchmark ranges on different models and single-LLM judges (newer specialized agentic memory systems report up to 92%–94% under their own harnesses). Full harness, judge votes, and checkpoints ship in `evaluation/locomo/`.*

### 4. Signals, Retraction, Provenance & Multi-Tenant Scale (PostgreSQL 18, \$0 API cost)

| Benchmark (`evaluation/`) | Baseline / Reference | Measured Result |
| :--- | :--- | :--- |
| **LongMemEval hard `knowledge-update`** (local `qwen3:8b`, 4 cases) | `2/4` (`50.0%`) | **`4/4` (`100.0%`, +50.0 pts, +2/-0)** with relation + chunk `min_signal=-0.2` |
| **Multi-year Boeing 10-K source retraction** (4 filings, 8 Qs) | `7/8` (`87.5%`), `75.0%` stale chunks | **`7/8` (`87.5%`), `0.0%` stale chunks**, audit intact, **`0.000000`** clear residual |
| **Signals invariants & cold-start inference** (Wikipedia graph) | `enable_signals=False` | **100%** zero-signal neutrality, **`0.0`** expired/space leak, **`0.000000`** decay error, **76.2%** inference sign accuracy |
| **Batched provenance & zero-`DELETE` tombstoning** (`v1.27.0`) | `75.0%` stale exposure | **`1.0000`** `source_doc_keys` P/R/F1 (`13/13` entities, `12/12` relations), **`0.0%`** stale leak, **`0`** SQL `DELETE`s, **`0%`** cross-space leak |
| **Multi-tenant scale & concurrency** (6 partitions, 150 chunks, 24 concurrent Qs) | 2 realms x 3 spaces | **14.62 QPS**, **`0.0%`** cross-realm/space leak, **`100.0%` Recall@5**, monotonic 3-hop ripple, **`0.000000`** retraction residual across 465 vertices |
| **Predicted vs. Actual Value learning** (`v1.28.0`, 60 closed-loop trials) | `0.1060` vector NDCG@5, `-0.8567` Top-3 utility | **5.43 ms** median cold-start `predict_value` (**0** LLM calls), **`0.9966` NDCG@5**, **`+0.8833` Top-3 utility**, MAE **`0.7568 -> 0.2527`** (`p = 6.78e-10`), **`0.0%`** tenant leak |
| **Probabilistic Graph Model & Dawid-Skene BP** (`v1.29.0`, zero NumPy) | Uncalibrated cosine / manual trust | **`11.67 ms`** median (150 vars / 180 factors), **`1.04 s`** (20k vars), **`< 1e-10`** tree exactness, **Brier `< 0.05`**, **ECE `< 0.15`**, automatic poisoned-source `E[R_d] < 0.35`, **`0.0%`** future/tenant leak |
| **Entity belief-time gating & Domain-Scoped Trust** (`v1.30.0`) | `32.5%` entity-channel belief-time leak | **`0.0%`** historical entity-channel leak via `entities_data` snapshots (`0` extra queries when `as_believed_at=None`); orthogonal integrity vs. competence with hard `disjoint_with` barriers, 2-hop asymmetric-negative walks, domain-coupled PGM `R_{p,d}`, and 29th MCP tool `infer_domain_trust` |

---

## 🚀 Core Capabilities

### ⚡ Continuous-Time Signals (Living Memory)

Built on `post-graph>=1.20.0`, every entity, relation, concept, and document chunk can carry exponentially decaying, bounded (`[-1, 1]` via `tanh` / `softsign` / `clamp`) numeric signals. All flags default to `False` (`RAG_ENABLE_SIGNALS=0`), so existing deployments see zero schema changes and 100% identical retrieval until opted in.

- **Built-in & custom channels:** `trust` (90-day half-life), `salience` (14-day half-life), `relevance` (30-day half-life), plus persistent custom `SignalSpec` channels (`save_signal_spec` / `get_signal_spec`).
- **Bi-temporal & hub-safe ripple propagation:** Ripples traverse active edges only (skipping expired `t_expired`, superseded `superseded_by`, and dormant `dormant_since` edges), flip sign across `negated=True` when permitted, honor `signal_scope="space"`, and block cross-cluster hub bleed via `exclude_entity_ids` or built-in `emit_source_signal(..., exclude_shared_hubs=True)`.
- **Full-stack modulation, hard filtering & supersession bridge:** `QueryParam(signal_channel=..., signal_weight=..., min_signal=..., include_signals_in_context=True)` reranks and hard-filters entities, relations, concepts, and raw document chunks together. Enable `auto_demote_superseded_signals=True` to automatically emit negative signals on superseded relations, and `auto_reinforce_salience=True` to strengthen frequently retrieved entities.
- **Cold-start inference & exact retraction:** `infer_entity_signal()` / `infer_relation_signal()` infer soft signals for unlabeled nodes from neighborhood evidence; `clear_source_signal()` / `clear_entity_signal()` retract cleanly to `0.000000` residual.

```python
from post_graph_rag import GraphRAG, QueryParam, RAGConfig

rag = GraphRAG(RAGConfig(
    enable_signals=True,
    use_signals_in_retrieval=True,
    retrieval_signal_channel="trust",
    retrieval_signal_weight=0.65,
    retrieval_min_signal=-0.2,
    include_signals_in_context=True,
    auto_demote_superseded_signals=True,
))
await rag.initialize()

# Demote all chunks of a stale filing and ripple onto its unique entities (protecting shared hubs)
await rag.emit_source_signal("01_Boeing_10K_FY2006.txt", "trust", -1.0, propagate=True, exclude_shared_hubs=True)
await rag.emit_source_signal("05_Boeing_10K_FY2024.txt", "trust", +1.0)

# Retrieval strips stale chunks & relations below min_signal=-0.2 while keeping 100% of audit history intact
res = await rag.query("What are Boeing's current operational risks?", QueryParam(mode="mix"))
```

### 🎯 Predicted vs. Actual Value Learning (`v1.28.0`)

Built on `post-graph>=1.21.0`, every entity, concept, relation, or document can track **predicted utility (`V_hat`) vs. realized utility (`V_realized`)** in an append-only PostgreSQL `outcome_events` ledger so agents learn which sources, concepts, and neighborhoods deliver real value per user context. Strictly opt-in (`enable_value_learning=False` default, zero extra tables or queries when off):

- **Zero-LLM 3-factor `predict_value()` (`5.43 ms` median):** Combines source earned credit and trust (`w_source=0.45`), semantic concept and 1-to-2-hop active graph neighborhood credit (`w_concept_graph=0.35`), and `pgvector` kNN over previously experienced items (`w_knn=0.20`) with precision-weighted cold-start-to-realized blending, uncertainty, and attribution breakdown.
- **Closed-loop `record_outcome()` & credit backpropagation:** Accepts `scale="signed" | "unit" | "stars5"` or implicit outcomes (`acted_on`, `cited`, `re_retrieved`, `dismissed`), appends the immutable prediction error `delta = V_actual - V_hat`, and atomically updates attributing contributors via `value_credit` Signals (`propagate=False`, `exclude_shared_hubs=True`, context-to-baseline `baseline_spillover`).
- **Context-aware retrieval & calibration stats:** Pass `QueryParam(value_context=..., use_value_ranking=True, min_value=..., include_value_in_context=True)` for value-aware ranking and prompt tags (`[value: predicted=+0.82 (unseen, unc=0.41)]` / `[value: realized=+0.91 (3 visits, pred=+0.78)]`), and track learning curves with `value_calibration_stats()`. See [docs/value-learning.md](docs/value-learning.md).

```python
rag = GraphRAG(RAGConfig(enable_signals=True, enable_value_learning=True))
await rag.initialize()

pred = await rag.predict_value("Ramen Nagi", context="quick_solo_lunch")
receipt = await rag.record_outcome("Ramen Nagi", actual_value=5.0, scale="stars5", context="quick_solo_lunch")
stats = await rag.value_calibration_stats(context="quick_solo_lunch")
```

### 🎲 Probabilistic Graph Model (`v1.29.0`)

Built on `post-graph>=1.22.0`, compiles extracted triples, latent source reliabilities (`R_d`), Continuous-Time Signals (`beta * atanh(clip(s))`), functional/exclusive predicate rules, and ontology/concept constraints into a discrete `FactorGraph` solved by pure-Python damped Loopy Belief Propagation (zero NumPy required). Strictly opt-in (`enable_pgm=False` default, zero extra tables or queries when off):

- **Dawid-Skene explaining-away without manual source ratings:** Automatically lowers latent reliability `E[R_d]` for noisy or poisoned sources that contradict corroborated evidence and discounts their uncorroborated claims.
- **Calibrated posteriors, conflict vs. ignorance separation, & bi-temporal safety:** Attaches `posterior_prob`, Shannon `entropy_bits`, and `conflict_score` to each relation (separating `[p=0.50, HIGH CONFLICT, H=1.00]` from `[p=0.50, unverified]`), with lazy query-time subgraph BP honoring `as_of` / `as_believed_at` with zero future leakage.
- **Persistence, audit, & counterfactuals:** `solve_beliefs()`, `most_uncertain_facts()`, `get_source_reliability()`, and counterfactual `query_conditional(question, evidence=...)` (plus `QueryParam(use_pgm=True, min_posterior_prob=..., include_beliefs_in_context=True, pgm_evidence=...)`). See [docs/pgm.md](docs/pgm.md).

```python
rag = GraphRAG(RAGConfig(enable_pgm=True, functional_predicates={"cfo"}))
await rag.initialize()

report = await rag.solve_beliefs(space="default")
sources = await rag.get_source_reliability(space="default")
uncertain = await rag.most_uncertain_facts(limit=10, min_conflict=0.3)
cf = await rag.query_conditional("Who is CFO if filing A is retracted?", evidence={"vertex:documents:filing_a": "0.1"})
```

### 🧭 Domain-Scoped Transferable Trust & Entity Belief-Time Hardening (`v1.30.0`)

Built on `post-graph>=1.23.0` (`enable_domain_transfer=False` default, zero new tables, zero overhead when off):

- **Concept-DAG `DomainTransferGraph` (`build_domain_transfer_graph`):** Compiles hard `disjoint_with` barriers (from `concept_associations` and `OntologySpec.disjoint_with`, with automatic downward propagation to `is_a` / `part_of` descendants), lateral overlaps (`overlaps_with`, `relates_to`, `depends_on`), hierarchy attenuation, stakes inheritance, and thresholded embedding fallback.
- **Orthogonal `infer_domain_trust()` & Value Learning:** Separates baseline personal integrity (`signals["trust"]`) from domain competence (`signals["value_credit:<domain>"]`), supports 2-hop asymmetric-negative endorsement walks, keeps `record_outcome()` target-only (`value_baseline_spillover=0.0`), damps empirical transfer factors on prediction misses, and couples per-domain PGM source reliability `R_{p,d}` in `solve_beliefs(..., use_domain_transfer=True)`.
- **Zero-leakage entity belief-time gating (`as_believed_at`):** Reconstructs point-in-time entity descriptions from `entities_data` snapshots on historical audit queries (`0.0%` leakage, `0` extra DB queries when `as_believed_at=None`). See [docs/domain-trust.md](docs/domain-trust.md).

```python
dtg = await rag.build_domain_transfer_graph(domain_stakes={"medical": "high"})
movies = await rag.infer_domain_trust("Alice", domain="movies", transfer_graph=dtg)
doctors = await rag.infer_domain_trust("Alice", domain="doctors", transfer_graph=dtg)
```

### 🧠 Semantic Concept Overlay & Self-Auditing Ontology

A pay-for-what-you-use conceptual abstraction and schema governance layer above the bi-temporal entity graph:

- **Three-layer Concept nodes (`concepts`):** Core identity and scope (`name`, `aliases`, `kind`, `definition`, `scope_in`, `scope_out`, `locked`, `depth`), zero-LLM-cost deterministic telemetry (`entity_count`, active/negated/superseded counts, transitive `document_count`, temporal span, `salience`, `dirty`), and opt-in corpus-grounded dossiers (`summary`, `key_claims`, `tensions`, `temporal_evolution`, `attributes`).
- **Typed edge overlay (5 lean edge tables):** Acyclic polyhierarchy DAG (`concept_hierarchy`: `is_a`, `part_of` enforced via `check_cycle=True`), lateral associations (`concept_associations`: `contrasts_with`, `depends_on`, `relates_to`, `disjoint_with`), and grounding links (`entity_concepts`, `relation_concepts`, `community_concepts`).
- **Bi-temporal historical safety:** Opt-in via `QueryParam(use_concepts=True)`. On `as_of` / `as_believed_at` queries, current-state dossiers are automatically suppressed so future summaries never leak into historical point-in-time audits.
- **Automatic Ontology Discovery & Auditing (`discover_ontology`, `apply_ontology`, `audit_ontology`):** Hybrid graph-statistics + LLM discovery persisted in PostgreSQL (`ontology_specs`), proposing `functional_predicates`, `predicate_aliases`, `exclusive_predicate_groups`, domain/range `predicate_signatures`, and `ConceptSlot` schemas with dry-run supersession impact previews and remediation questions.

### ⏱️ Bi-Temporal Memory, Supersession & Belief Epochs

Later documents close superseded facts deterministically from document order, without relying on an LLM to invent dates:

- **Functional predicates (`functional_predicates`):** Single-valued predicates per subject (e.g., `uses_auth`, `cfo_of`, `lives_in`). Asserting a new object automatically closes prior active positive edges for `(subject, predicate)`.
- **Exclusive predicate groups (`exclusive_predicate_groups`):** Conflicting predicates between the same `(subject, object)` pair (e.g., `{"ally_of", "rival_of"}`) close the older assertion on arrival.
- **Polarity flips & multi-epoch reverts:** Flipping `negated=False` to `negated=True` closes the prior edge; reverting (`Clerk -> BetterAuth -> Clerk`) opens a fresh belief epoch instead of mutating the retired row, keeping historical audits exact.
- **Dual time axes & bidirectional walks:** Query `as_of` (valid time), `as_believed_at` (belief/transaction time), `include_superseded`, and `direction="out" | "in" | "both"`.

### 🛡️ Production Governance: Provenance, Zero-`DELETE` Tombstoning & Multi-Tenancy

Hardened for regulated, multi-tenant, and least-privilege PostgreSQL deployments (`v1.27.0` + `post-graph>=1.20.0`):

- **Batched document provenance (`include_provenance`):** Set `QueryParam(include_provenance=True)` or `RAG_INCLUDE_PROVENANCE=1` to attach sorted, deduplicated `source_doc_keys: list[str]` to every returned entity and relation in `query_data()` via batched set-based queries (zero N+1 round trips).
- **Zero-`DELETE` document tombstoning (`tombstone_document`):** `await rag.tombstone_document(doc_key, space=..., reason=...)` retires a document using strictly `SELECT` and `UPDATE` statements (zero SQL `DELETE`), compatible with least-privilege PostgreSQL roles. Tombstoned chunks immediately vanish from vector search, mention expansion, dormancy counts, and provenance resolution while sole-source entities become dormant and audit rows remain intact.
- **Cosine distance & similarity on retrieval:** Every chunk and entity in `query_data()` exposes `"distance"` (`float | None`) and `"similarity"` (`1.0 - distance`).
- **Two-tier tenancy & billing resilience:** Hard `realm` isolation (with optional `schema_per_realm=True`), logical `space` partitions inside each realm, explicit `metadata["doc_key"]` deduplication, and fail-fast handling for HTTP `401`/`402`/`403` and exhausted rate limits.

---

## ⚡ Try It in 60 Seconds

```bash
pip install post-graph-rag
```

**Needs Python 3.11+ and PostgreSQL 16 or 18 with `pgvector`.** Point it at PostgreSQL and any OpenAI-compatible endpoint (or local Ollama at \$0 cost):

```python
from post_graph_rag import GraphRAG, RAGConfig

rag = GraphRAG(RAGConfig(
    api_base="https://your-router/v1", api_key=..., model="gemini-3.6-flash",
    embedding_model="gemini-embedding-001", embedding_dim=1536,
    db_uri="postgresql://localhost:5432/postgres", realm="my_kb",
    functional_predicates={"cfo_of"},
))
await rag.initialize()

await rag.index_document("Helena Voss is CFO of Calder Industries.", metadata={"source": "2019.txt"})
await rag.index_document("Priya Nair has been appointed CFO, succeeding Helena Voss.", metadata={"source": "2023.txt"})

answer = await rag.query("Who is the CFO of Calder Industries?")
# Priya Nair: the earlier fact is closed, not competing
```

**[→ Runnable examples](examples/)** · [Neon & Supabase 60s quickstart](examples/00_neon_supabase_quickstart.md) · [Full installation](#install) · [Configuration reference](#config)

---

## 🔌 Use in Claude, Gemini CLI, Cursor & VS Code in 20 Seconds (MCP)

[`post-graph-rag-mcp`](post-graph-rag-mcp/) exposes **29 MCP tools & 6 resources** over `stdio` and Streamable HTTP. On the interactive path, your assistant supplies triples and keywords while local ONNX embeddings (`fastembed`) run in-process: **zero sidecar LLM API keys required**.

### Zero-config local Postgres (bundles PostgreSQL 16.2 + `pgvector` via `pgserver`)

```bash
# Claude Code
claude mcp add post-graph-rag -- uvx --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp

# Gemini CLI
gemini mcp add post-graph-rag uvx -- --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

Already have PostgreSQL, Docker, [Neon, or Supabase](examples/00_neon_supabase_quickstart.md) (Python 3.11-3.14)? Drop `--python 3.12` and pass `-e POSTGRES_URI="postgresql://..."`.

### 28 Built-In MCP Tools at a Glance

| Category | Tools | What They Do |
| :--- | :--- | :--- |
| **Core Bi-Temporal Memory (8)** | `remember`, `recall`, `recall_as_of`, `trace_history`, `ingest_documents`, `changes_since`, `configure_memory_rules`, `tombstone_document` | Store/supersede facts, hybrid RRF recall with `include_provenance`, value/PGM options & similarity scores, `as_of` / `as_believed_at` audits, bidirectional lineage, idempotent folder sync, and zero-`DELETE` tombstoning. |
| **Semantic Concepts (6)** | `seed_concepts`, `build_concepts`, `list_concepts`, `inspect_concept`, `get_concept_hierarchy`, `ground_to_concept` | Induce/curate acyclic concept DAGs, inspect corpus-grounded dossiers, and ground entities/relations to concepts. |
| **Self-Auditing Ontology (4)** | `discover_ontology`, `apply_ontology`, `audit_ontology`, `get_ontology` | Propose functional predicates, aliases, signatures, and concept slots; preview supersessions; audit slot/signature gaps. |
| **Continuous-Time Signals (4)** | `emit_signal`, `clear_signal`, `get_top_by_signal`, `infer_signals` | Emit/clear decaying signals across entities, relations, concepts, documents, and sources (`target_kind="source"`), inspect rankings, and infer cold-start scores. |
| **Predicted vs. Actual Value (3)** | `predict_value`, `record_outcome`, `value_calibration_stats` | Deterministic zero-LLM 3-factor `V_hat` utility prediction, immutable outcome recording with credit backpropagation, and MAE/RMSE learning-curve inspection. |
| **Probabilistic Graph Model (3)** | `solve_beliefs`, `most_uncertain_facts`, `source_reliability` | Run damped Loopy BP over the space Factor Graph, inspect highest-entropy/conflict claims, and query inferred latent source reliability `E[R_d]`. |

**[→ Full MCP & AI Client Guide (Claude, Gemini CLI, Cursor, Windsurf, VS Code, Codex, Docker)](docs/mcp.md)** · **[MCP Package README](post-graph-rag-mcp/README.md)**

---

## 🏗️ Architecture Workflow

```mermaid
graph TD
    subgraph INDEXING ["1. Indexing & Governance"]
        A[Document + Metadata] --> B[Chunker]
        B --> C[Embedding Service]
        B --> D["LLM / AST GraphExtractor<br/>validate · glean · normalise"]
        C -->|chunk vectors| S[("PostgreSQL + pgvector<br/>via post-graph")]
        D -->|entities · triples · validity| S
        D -.->|later doc contradicts earlier| SUP["Supersession + Auto-Demote<br/>closes old edge & belief epoch"]
        SUP --> S
    end

    subgraph LAYERS ["2. Living Memory Layers (One Database)"]
        S --- L1["Base Bi-Temporal Graph<br/>documents · entities · relations · doc_mentions"]
        S --- L2["Semantic Concept Overlay & Ontology<br/>concepts · concept_hierarchy · ontology_specs"]
        S --- L3["Continuous-Time Signals & Value Ledger<br/>decaying [-1, 1] · ripple · outcome_events"]
        S --- L4["Probabilistic Graph Model & Communities<br/>_pg_pgm_* · BP beliefs · Leiden · _audit"]
    end

    subgraph RETRIEVAL ["3. Retrieval & Synthesis"]
        Q[Question] --> K[Keyword + subquery expansion]
        K --> C1["Entity vector + multi-hop walk"]
        K --> C2[Relation embedding search]
        K --> C3[Lexical / GIN FTS over relations]
        L1 & L2 & L4 --> C1 & C2 & C3
        C1 & C2 & C3 --> F["RRF fusion + Signal / Value / PGM BP rerank & filters<br/>+ batched source_doc_keys provenance"]
        L3 --> F
        F --> G["Temporal filter (as_of · as_believed_at)<br/>+ validity, signal, value & belief rendering"]
        G --> I[LLM]
        I --> J["Answer + citations + provenance + beliefs + value"]
    end
```

---

<a id="post-graph"></a>

## 🧱 The Layer Underneath: [post-graph](https://github.com/crajah/post-graph)

A standalone library if you want the property graph without the RAG. It makes PostgreSQL behave like a native graph database rather than emulating one:

- **Table-per-vertex, table-per-edge:** real foreign keys, real indexes, real constraints, queryable by anything that speaks SQL.
- **Recursive CTE traversals:** neighbors, paths, and shortest-path with cycle detection executed inside PostgreSQL.
- **Two levels of tenancy:** `realm` for hard isolation (optionally schema-per-tenant) and `space` for logical sub-grouping.
- **`pgvector` + Signals + Value Ledger + Factor Graphs:** vector search across live/historical rows, decaying signal propagation, append-only `outcome_events` with credit backpropagation, pure-Python discrete Factor Graphs and damped Loopy BP, append-only `_data` history, trigger-based `_audit` logging, and promoted JSONB columns.

[`pip install post-graph`](https://github.com/crajah/post-graph) · Apache 2.0 · Built on PostgreSQL 16 & 18.

---

## 🧪 Runnable Examples

Seven focused Python scripts plus a 60-second cloud database guide in [`examples/`](examples/):

```bash
export OPENAI_API_KEY=...  OPENAI_API_BASE=...  POSTGRES_URI=...
cd examples && python 01_quickstart.py
```

| Example | Demonstrates |
| :--- | :--- |
| [`00_neon_supabase_quickstart.md`](examples/00_neon_supabase_quickstart.md) | Free-tier Neon & Supabase setup in 60 seconds (`post-graph-rag` + `post-graph-rag-mcp`) |
| [`01_quickstart.py`](examples/01_quickstart.py) | Three documents, one question requiring cross-document synthesis |
| [`02_supersession.py`](examples/02_supersession.py) | Later filing closes an earlier fact; full history stays queryable |
| [`03_bitemporal_audit.py`](examples/03_bitemporal_audit.py) | Reproduce what the system believed before a restatement |
| [`04_multi_tenant_spaces.py`](examples/04_multi_tenant_spaces.py) | Per-tenant isolation plus deliberate cross-tenant views |
| [`05_incremental_and_deltas.py`](examples/05_incremental_and_deltas.py) | Idempotent re-indexing and database-clock change polling |
| [`06_communities_and_exploration.py`](examples/06_communities_and_exploration.py) | Recursive topic tree, corpus themes, and coverage gaps |
| [`07_retrieval_modes.py`](examples/07_retrieval_modes.py) | `local`, `global`, and `mix` retrieval on the same question |

---

<a id="install"></a>

## 📦 Installation & Quick Start

```bash
pip install post-graph-rag
# or
uv add post-graph-rag
```

**PostgreSQL `pgvector` requirement:** `pgvector` is required (`initialize()` raises `SchemaError` if absent):

```bash
# macOS
brew install pgvector
# Debian/Ubuntu (match your server version)
sudo apt install postgresql-17-pgvector
```

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

<details>
<summary><strong>Full Quick Start Python Script (Indexing + Hybrid Query)</strong></summary>

```python
import asyncio
import os
from post_graph_rag import GraphRAG, RAGConfig, DocumentMetadata

async def main():
    config = RAGConfig(
        api_base="http://localhost:4000/v1",       # OpenAI-compatible router or Ollama endpoint
        api_key=os.environ["OPENAI_API_KEY"],
        model="gemini-3.6-flash",
        embedding_model="gemini-embedding-001",
        embedding_dim=1536,                        # Must match embedding model output width
        db_uri="postgresql://user:password@localhost:5432/postgres",
        realm="enterprise_kb",
        schema_per_realm=True,
    )

    rag = GraphRAG(config)
    await rag.initialize()

    doc_text = (
        "Zeus is the king of the Olympian gods, ruling sky and thunder from Mount Olympus. "
        "He is the son of Cronus and Rhea, and married to Hera. "
        "Zeus defeated the Titans in the Titanomachy to establish his rule."
    )
    result = await rag.index_document(doc_text, metadata=DocumentMetadata(source="greek_mythology.txt"))
    print(f"Indexed document {result['document_id']}: {result['entities_extracted']} entities.")

    response = await rag.query("Who are the parents of Zeus and what did he defeat?")
    print(response["answer"])
    await rag.close()

if __name__ == "__main__":
    asyncio.run(main())
```

</details>

---

## 📚 Deep Dives & Reference

### Graph Quality, Community Summarisation & Exploration

- **Specific, validated relations & negation:** Vague connectors (`relates_to`, `associated_with`), self-loops, pronouns, and bare quantities are rejected at extraction time. Denied claims are stored with the positive predicate plus `negated=True` so traversal and synthesis never treat denials as assertions. Repeated triples increment edge `weight` instead of duplicating edges.
- **Canonical entity resolution:** Entities are unique per `(realm, space, lower(name))` with automatic alias merging (`Babbage`, `Charles Babbage`, `C. Babbage` converge on one vertex) and cross-chunk `DocumentContext` threading in `index_text()`.
- **Leiden community summarisation & exploration:** `build_communities()` clusters the graph deterministically with Leiden (`igraph` + `leidenalg`) and embeds each summary report for `global` mode. Multi-level topic trees (`community_levels > 1`), hash-only retrieval coverage telemetry (`least_explored_communities()`, `dark_entities()`), and database-clock `changes_since(watermark)` support exploration-first agents.
- **Hybrid deterministic + LLM extraction (`extraction_fn`):** Inject exact structure from an AST, LSP index, or build graph (`extraction_fn_mode="replace"` or `"merge"`) alongside LLM prose extraction, or pass a pre-built `ExtractionResult` directly to `index_document(..., extraction=...)`.
- **Per-role model routing:** Route `extraction_model`, `synthesis_model`, `community_model`, and `auxiliary_model` independently for optimal accuracy and cost.

<details>
<summary><strong>Production PostgreSQL Operations (BYO Connection, PgBouncer, RLS, Owner Role, Audit Purge)</strong></summary>

- **Bring your own connection (`connection=`):** Pass an `asyncpg.Connection`, `asyncpg.Pool`, or custom pool wrapper exposing `acquire()`. Use session-level `SET ROLE` (not `SET LOCAL ROLE`) behind per-tenant roles so non-transactional read paths see the tenant role; grant `USAGE` on both the tenant schema and the schema hosting the `vector` extension. The library never closes caller-supplied connections.
- **Behind PgBouncer / Neon / Supabase transaction poolers:** Set `RAGConfig(statement_cache_size=0, server_settings={"statement_timeout": "15000"})` (`RAG_STATEMENT_CACHE_SIZE=0`) to avoid `DuplicatePreparedStatementError`.
- **Batch writer ownership (`owner_role`):** Set `RAGConfig(owner_role="app_owner")` (`RAG_OWNER_ROLE`) so `initialize_schema()` hands ownership over via `REASSIGN OWNED` (note: database-wide).
- **Forced RLS & least-privilege query roles:** `initialize_schema()` provisions all indexes up front (including the lexical GIN index); query paths never issue DDL. Pair with `tombstone_document()` for `SELECT`/`INSERT`/`UPDATE`-only roles requiring zero SQL `DELETE` privilege.
- **Hard delete + audit purge (`delete_document_chunks`):** When full cryptographic/GDPR removal of live + audit copies is required instead of `tombstone_document()`, call `await store.delete_document_chunks(doc_key, space=space, purge_audit=True)`.
- **Document identity (`source` + `document`):** Keys are computed from `doc_key` (if explicitly set in `DocumentMetadata`) or `(source, document)` together; re-indexing replaces prior chunks cleanly when unchanged detection (`skip_unchanged_documents`) detects a diff.

</details>

<details>
<summary><strong>Observability & Metering (<code>on_usage</code> and <code>on_wire_bytes</code>)</strong></summary>

Both callbacks are synchronous, non-blocking, and zero-overhead when unset:

```python
from post_graph import WireBytesEvent
from post_graph_rag import GraphRAG, RAGConfig, RagLlmUsageEvent

def on_usage(ev: RagLlmUsageEvent) -> None:
    print(ev.op, ev.model_served, ev.prompt_tokens, ev.completion_tokens, ev.header_cost_usd)

def on_wire(ev: WireBytesEvent) -> None:
    print(ev.op, ev.tx_bytes, ev.rx_bytes, ev.rows)

rag = GraphRAG(config, on_usage=on_usage, on_wire_bytes=on_wire)
```

</details>

<a id="config"></a>

<details>
<summary><strong>⚙️ Full Configuration Reference (<code>RAGConfig</code> & Environment Variables)</strong></summary>

Environment variables are read when `RAGConfig` is constructed, not at import time.

| Option | Environment Variable | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `api_base` | `OPENAI_API_BASE` | `http://localhost:4000/v1` | Base URL for OpenAI-compatible LLM endpoint |
| `api_key` | `OPENAI_API_KEY` | `EMPTY` | API key (`EMPTY` for local Ollama/vLLM servers) |
| `model` | `RAG_MODEL` | `gemini-3.6-flash` | Default LLM for every role without an override |
| `extraction_model` | `RAG_EXTRACTION_MODEL` | `model` | Extraction, gleaning, and contradiction detection |
| `community_model` | `RAG_COMMUNITY_MODEL` | `model` | Community report synthesis |
| `auxiliary_model` | `RAG_AUXILIARY_MODEL` | `model` | Keyword extraction and query decomposition |
| `synthesis_model` | `RAG_SYNTHESIS_MODEL` | `model` | Final answer generation |
| `embedding_model` | `RAG_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model name |
| `embedding_dim` | `RAG_EMBEDDING_DIM` | `1536` | Embedding width (fixed at realm table creation) |
| `embedding_batch_size` | `RAG_EMBEDDING_BATCH_SIZE` | `64` | Inputs per embedding API batch |
| `db_uri` | `POSTGRES_URI` | `postgresql://localhost:5432/postgres` | PostgreSQL connection DSN |
| `realm` | `RAG_REALM` | `default` | Multi-tenant graph namespace |
| `space` | `RAG_SPACE` | `default` | Sub-grouping within a realm (`production`, `sandbox`, ...) |
| `schema_per_realm` | `RAG_SCHEMA_PER_REALM` | `0` | Give each realm its own PostgreSQL schema (recommended) |
| `statement_cache_size` | `RAG_STATEMENT_CACHE_SIZE` | `None` | Set `0` behind PgBouncer / Neon / Supabase transaction poolers |
| `owner_role` | `RAG_OWNER_ROLE` | `None` | Role for `REASSIGN OWNED` on schema initialization |
| `embed_relations` | `RAG_EMBED_RELATIONS` | `1` | Embed relation edges for direct similarity retrieval |
| `merge_strategy` | `RAG_MERGE_STRATEGY` | `rrf` | Channel fusion: `rrf` (3-channel RRF) or `quota` |
| `lexical_search` | `RAG_LEXICAL_SEARCH` | `1` | Enable PostgreSQL `tsvector` GIN full-text relation search |
| `max_hops` | `RAG_MAX_HOPS` | `2` | Graph traversal depth from matched entities |
| `relation_seed_quota` | `RAG_RELATION_SEED_QUOTA` | `0.5` | Similarity share when `merge_strategy="quota"` |
| `mmr_enabled` / `node_distance_rerank` | `RAG_MMR` / `RAG_NODE_DISTANCE_RERANK` | `0` / `0` | Optional post-fusion MMR and graph-distance reranking |
| `include_provenance` | `RAG_INCLUDE_PROVENANCE` | `0` | Attach batched `source_doc_keys` to `query_data()` entities & relations |
| `enable_signals` | `RAG_ENABLE_SIGNALS` | `0` | Enable continuous-time Signals schema & APIs |
| `signal_scope` | `RAG_SIGNAL_SCOPE` | `space` | Signal propagation isolation boundary (`space` or `realm`) |
| `use_signals_in_retrieval` | `RAG_USE_SIGNALS_IN_RETRIEVAL` | `0` | Apply signal modulation/filtering on hybrid retrieval |
| `retrieval_signal_channel` | `RAG_RETRIEVAL_SIGNAL_CHANNEL` | `trust` | Default channel used during retrieval modulation |
| `retrieval_signal_weight` | `RAG_RETRIEVAL_SIGNAL_WEIGHT` | `0.3` | Signal rerank weight (`[0.0, 1.0]`) |
| `retrieval_min_signal` | `RAG_RETRIEVAL_MIN_SIGNAL` | `None` | Hard threshold excluding chunks/relations/entities/concepts below score |
| `include_signals_in_context` | `RAG_INCLUDE_SIGNALS_IN_CONTEXT` | `0` | Render `[signals: ...]` annotations into synthesis prompts |
| `auto_reinforce_salience` | `RAG_AUTO_REINFORCE_SALIENCE` | `0` | Automatically reinforce `salience` on retrieved entities |
| `auto_demote_superseded_signals` | `RAG_AUTO_DEMOTE_SUPERSEDED_SIGNALS` | `0` | Emit negative signal on superseded edges automatically |
| `auto_demote_superseded_channel` / `_delta` | `RAG_AUTO_DEMOTE_SUPERSEDED_CHANNEL` / `_DELTA` | `trust` / `-0.75` | Channel and delta used when auto-demoting superseded edges |
| `enable_value_learning` | `RAG_ENABLE_VALUE_LEARNING` | `0` | Enable opt-in `outcome_events` ledger & Predicted vs. Actual Value layer |
| `use_value_in_retrieval` | `RAG_USE_VALUE_IN_RETRIEVAL` | `0` | Apply `V_hat` / `V_realized` value modulation during retrieval |
| `retrieval_value_weight` / `_min_value` | `RAG_RETRIEVAL_VALUE_WEIGHT` / `_MIN_VALUE` | `0.25` / `None` | Value modulation weight (`[0, 1]`) and optional floor (`[-1, 1]`) |
| `include_value_in_context` | `RAG_INCLUDE_VALUE_IN_CONTEXT` | `0` | Render `[value: ...]` annotations into synthesis prompts |
| `value_half_life_days` / `_learning_rate` / `_baseline_spillover` | `RAG_VALUE_HALF_LIFE_DAYS` / `_LEARNING_RATE` / `_BASELINE_SPILLOVER` | `180.0` / `0.35` / `0.25` | EWMA decay half-life, credit backpropagation step size, and context-to-baseline spillover |
| `enable_pgm` | `RAG_ENABLE_PGM` | `0` | Enable opt-in Discrete Factor Graph & Belief Propagation layer |
| `use_pgm_in_retrieval` | `RAG_USE_PGM_IN_RETRIEVAL` | `0` | Run lazy bi-temporal-safe query-time subgraph BP on retrieval |
| `include_beliefs_in_context` | `RAG_INCLUDE_BELIEFS_IN_CONTEXT` | `0` | Render `[p=..., low conflict / HIGH CONFLICT / unverified]` prompt tags |
| `pgm_min_posterior` | `RAG_PGM_MIN_POSTERIOR` | `None` | Optional posterior probability floor in `[0, 1]` when PGM is active |
| `pgm_mutex_epsilon` / `_damping` / `_max_iter` | `RAG_PGM_MUTEX_EPSILON` / `_DAMPING` / `_MAX_ITER` | `0.01` / `0.5` / `30` | Soft mutex penalty, BP message damping, and max iterations |
| `use_concepts` | `RAG_USE_CONCEPTS` | `0` | Enable Semantic Concept Overlay retrieval |
| `functional_predicates` | `RAG_FUNCTIONAL_PREDICATES` | `set()` | Single-valued predicates per subject |
| `exclusive_predicate_groups` | - | `[]` | Mutually exclusive predicate sets per `(subject, object)` |
| `contradiction_detection` | `RAG_CONTRADICTION_DETECTION` | `0` | Optional LLM check for residual contradictions |
| `include_superseded` | `RAG_INCLUDE_SUPERSEDED` | `0` | Include superseded edges in default retrieval |
| `extract_validity` | `RAG_EXTRACT_VALIDITY` | `1` | Extract `valid_from` / `valid_to` intervals |
| `failover_on_payment_required` | `RAG_FAILOVER_ON_402` | `0` | Opt-in failover on HTTP 402 (default fails fast on 401/402/403) |
| `fallback_models` / `max_retries` | `RAG_FALLBACK_MODELS` / `RAG_MAX_RETRIES` | `-` / `5` | Retry and model failover controls |
| `gleaning_passes` | `RAG_GLEANING_PASSES` | `1` | Extra "what did you miss?" extraction passes (`0` halves cost) |
| `extraction_fn` / `extraction_fn_mode` | `-` / `RAG_EXTRACTION_FN_MODE` | `None` / `replace` | Deterministic external extractor (`replace` or `merge`) |
| `predicate_vocabulary` / `predicate_aliases` | `RAG_PREDICATE_VOCABULARY` / `-` | `-` / `{}` | Controlled predicate snapping and synonym map |
| `enforce_embedding_model_match` | `RAG_ENFORCE_EMBEDDING_MODEL` | `1` | Guard against reopening a realm with a mismatched embedding model |
| `allow_embedding_fallback` | `RAG_ALLOW_EMBEDDING_FALLBACK` | `0` | Off by default (raises `EmbeddingError` rather than mixing vectors) |
| `record_retrieval_events` | `RAG_RECORD_RETRIEVAL_EVENTS` | `0` | Hash-only retrieval telemetry for coverage and retention |
| `community_levels` | `RAG_COMMUNITY_LEVELS` | `1` | Levels in recursive Leiden community hierarchy |

</details>

<details>
<summary><strong>📖 Core Python API Surface (<code>GraphRAG</code>, <code>QueryParam</code>, <code>RAGGraphStore</code>)</strong></summary>

- **Indexing & lifecycle:** `initialize()`, `index_document(text, metadata=..., space=..., context=..., extraction=...)`, `index_text(text, ...)`, `tombstone_document(doc_key, space=..., reason=...)`, `close()`.
- **Retrieval & synthesis:** `query(question, param=...)`, `agentic_query(question, param=..., max_steps=3, max_subqueries=4)` (iterative plan -> retrieve -> critique -> refine search loop with direct graph entity/mention expansion and chronological merging), `query_data(question, param=...)` (returns `entities`, `relationships`, `chunks`, `references`, with `distance`, `similarity`, and optional `source_doc_keys`).
- **Bi-temporal & governance:** `retract_relations(...)`, `active_relations_for_entities(...)`, `set_functional_predicates(...)`, `changes_since(watermark)`, `watermark()`, `document_stats()` / `documents_stats()` / `document_graph()` / `sweep_orphaned_relations()`, `apply_retention()` / `restore_archived()`.
- **Concepts & ontology:** `seed_concepts(...)`, `build_concepts(...)`, `discover_ontology(...)`, `apply_ontology(...)`, `audit_ontology(...)`.
- **Signals:** `register_signal_spec(...)`, `save_signal_spec(...)`, `get_signal_spec(...)`, `emit_entity_signal(...)`, `emit_relation_signal(...)`, `emit_concept_signal(...)`, `emit_document_signal(...)`, `emit_source_signal(..., exclude_shared_hubs=...)`, `clear_*_signal(...)`, `get_top_*_by_signal(...)`, `infer_entity_signal(...)`, `infer_relation_signal(...)`.
- **Predicted vs. Actual Value (`v1.28.0`):** `predict_value(target, kind="entity", context=...)`, `record_outcome(target, actual_value, scale="signed"|"unit"|"stars5", context=..., backpropagate=True, exclude_shared_hubs=True)`, `get_outcome_history(...)`, `value_calibration_stats(...)`.
- **Probabilistic Graph Model (`v1.29.0`):** `solve_beliefs(space=..., evidence=...)`, `most_uncertain_facts(limit=20, min_conflict=...)`, `get_source_reliability(doc_key=..., space=...)`, `query_conditional(question, evidence=..., param=...)`.
- **Key `QueryParam` fields:** `mode` (`mix` | `local` | `global` | `hybrid` | `naive` | `bypass`), `top_k`, `as_of`, `as_believed_at`, `include_superseded`, `include_provenance`, `max_hops`, `direction` (`out` | `in` | `both`), `use_concepts`, `signal_channel`, `signal_weight`, `min_signal`, `include_signals_in_context`, `use_value_ranking`, `value_context`, `value_weight`, `min_value`, `include_value_in_context`, `use_pgm`, `min_posterior_prob`, `include_beliefs_in_context`, `pgm_evidence`, `community_level`, `subqueries`, `stream`, `only_need_context`, `space`, `hl_keywords`, `ll_keywords`.
- **Errors (`RAGError` hierarchy):** `SchemaError`, `EmbeddingError`, `LLMError`, `ExtractionError`.

</details>

<details>
<summary><strong>🗄️ PostgreSQL Database Schema</strong></summary>

| Table Name | Type | Key Columns | Description |
| :--- | :--- | :--- | :--- |
| `documents` | Vertex Table | `id`, `payload`, `embedding`, `signals`* | Raw text chunks, `DocumentMetadata`, and tombstone state |
| `entities` | Vertex Table | `id`, `payload`, `embedding`, `signals`* | Canonical entities (`name`, `type`, `description`, `aliases`, dormancy) |
| `communities` | Vertex Table | `id`, `payload`, `embedding`, `signals`* | Leiden community summary reports with promoted `level` |
| `concepts` | Vertex Table | `id`, `payload`, `embedding`, `signals`* | Semantic concept overlay nodes (`depth`, `origin`, `kind`, `dirty`) |
| `ontology_specs` | Vertex Table | `id`, `payload` | Versioned ontology rules, signatures, slots, and audit history |
| `signal_specs`* | Registry Table | `name`, `spec` (`jsonb`) | Persisted custom `SignalSpec` channel definitions |
| `outcome_events`† | Ledger Table | `outcome_id`, `target_table`, `target_id`, `context`, `predicted_value`, `actual_value`, `prediction_error`, `attribution` | Opt-in append-only Predicted vs. Actual Value outcome ledger |
| `_pg_pgm_variables` / `_pg_pgm_factors` / `_pg_pgm_beliefs`‡ | PGM Tables | `var_id`, `factor_id`, `probs`, `expected_value`, `entropy_bits`, `conflict_score` | Opt-in Discrete Factor Graph definitions and converged BP marginals |
| `realm_metadata` | Vertex Table | `id`, `payload` | Realm metadata including `(embedding_model, embedding_dim)` fingerprint |
| `relations` | Edge Table | `from_id`, `to_id`, `relation_type`, `payload`, `embedding`, `signals`* | Directed triples with bi-temporal & supersession stamps |
| `doc_mentions` | Edge Table | `from_id`, `to_id`, `relation_type` | Chunk-to-entity provenance edges (also traversed by document ripples) |
| `community_members` / `community_children` | Edge Tables | `from_id`, `to_id`, `relation_type` | Leaf community membership and parent-child topic hierarchy |
| `concept_hierarchy` / `concept_associations` | Edge Tables | `from_id`, `to_id`, `relation_type`, `signals`* | Acyclic concept DAG and lateral semantic associations |
| `entity_concepts` / `relation_concepts` / `community_concepts` | Edge Tables | `from_id`, `to_id`, `relation_type`, `signals`* | Multi-layer grounding edges attaching graph layers to concepts |
| `{table}_audit` / `{table}_data` | Audit / History | `audit_id`, `action`, `changed_by`, `changed_at` | Automatic shadow audit log and append-only historical payloads |

*\* `signals` JSONB columns and `signal_specs` are provisioned only when `RAGConfig(enable_signals=True)`. † `outcome_events` is provisioned only when `RAGConfig(enable_value_learning=True)`. ‡ `_pg_pgm_*` tables are provisioned only when `RAGConfig(enable_pgm=True)`.*

</details>

---

## 🧪 Testing & Contributing

```bash
pip install -e ".[test]"
createdb postgres && psql -d postgres -c "CREATE EXTENSION IF NOT EXISTS vector;"
POSTGRES_TEST_URI="postgresql://localhost:5432/postgres" pytest tests/
POSTGRES_TEST_URI="postgresql://localhost:5432/postgres" pytest post-graph-rag-mcp/tests/
```

Every test uses an in-process fake LLM against real PostgreSQL with `pgvector` (**750+ tests passing** across core and MCP, free, offline, and deterministic). See [CONTRIBUTING.md](CONTRIBUTING.md) and [`good first issue`](https://github.com/crajah/post-graph-rag/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).

## 📚 Research Papers & Citation

- **Paper 1 (v4):** Chandan Rajah, *"post-graph-rag: A PostgreSQL-Native Bi-Temporal Graph RAG Engine with Temporal Grounding at Synthesis"*, [arXiv:2608.24921](https://arxiv.org/abs/2608.24921) (core design, extraction-time validation, bi-temporal supersession, LightRAG comparison, LongMemEval 94.0%, ECT-QA 80.7%, and full 1,986-QA LoCoMo 91.4%).
- **Paper 2:** Chandan Rajah, *"Living, Governed Agent Memory in PostgreSQL (post-graph-rag): Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies"*, [arXiv:2612.14093](https://arxiv.org/abs/2612.14093) (seven paired PostgreSQL 18 suites covering 78/78 LongMemEval knowledge-update signals, 5x Boeing 10-K hub-safe retraction and zero-DELETE tombstoning, Semantic Concept DAGs, self-auditing ontologies, and 6-partition concurrency).

## 📄 License

Apache License 2.0. See [LICENSE](LICENSE) for details.

Developed by **Chandan Rajah** (<chandan.rajah@gmail.com>).
