# post-graph-rag-mcp

[![PyPI version](https://img.shields.io/pypi/v/post-graph-rag-mcp.svg)](https://pypi.org/project/post-graph-rag-mcp/)
[![Core Engine](https://img.shields.io/pypi/v/post-graph-rag.svg?label=post-graph-rag)](https://pypi.org/project/post-graph-rag/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PostgreSQL 16+](https://img.shields.io/badge/PostgreSQL-16%20%7C%2017%20%7C%2018-blue.svg)](https://www.postgresql.org/)

**Bi-temporal Graph RAG memory for Claude Code, Cursor, Windsurf, and MCP clients — on PostgreSQL + `pgvector`.**

Standard agent memory stores only accumulate: migrate from Clerk to BetterAuth or appoint a new CFO, and cosine search keeps serving the retired decision alongside the current one. `post-graph-rag-mcp` wraps [`post-graph-rag`](https://github.com/crajah/post-graph-rag) (`94.0%` on [LongMemEval](https://arxiv.org/abs/2410.10813), `0.807` on [ECT-QA](https://arxiv.org/abs/2510.13590) — see the [core README](https://github.com/crajah/post-graph-rag#benchmarks) for benchmark qualifications; paper: [arXiv:2608.24921](https://arxiv.org/abs/2608.24921)) as a Model Context Protocol server (`stdio` and Streamable HTTP) where **later assertions deterministically close superseded ones** while keeping both **valid time** (`as_of`) and **belief time** (`as_believed_at`) queryable for audit.

No Neo4j. No separate vector database. No sidecar LLM API key required on the interactive IDE path.

---

## Install in 20 Seconds

### Tier 1 — Zero-Config Local (`uvx`, Embedded Postgres + Local ONNX Embeddings)

Bundles a private PostgreSQL 16.2 + `pgvector` 0.6.2 instance (`pgserver` in `~/.local/share/post-graph-rag-mcp/pgdata`, shared safely across multiple IDE windows via file locking) and in-process `fastembed` (`BAAI/bge-small-en-v1.5`, 384d). **Zero Docker, zero cloud signup, zero API keys.**

> **Note on `--python 3.12`:** `pgserver v0.1.4` publishes prebuilt wheels up to CPython 3.12 (`cp39–cp312`). Passing `--python 3.12` lets `uvx` fetch that wheel automatically even if your system default Python is 3.13+.

**Claude Code:**

```bash
claude mcp add post-graph-rag -- uvx --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

**Gemini CLI:**

```bash
gemini mcp add post-graph-rag uvx -- --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

**Codex CLI:**

```bash
codex mcp add post-graph-rag -- uvx --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

**Cursor / Windsurf / Claude Desktop / Gemini CLI `settings.json`** (`.cursor/mcp.json`, `~/.codeium/windsurf/mcp_config.json`, `~/Library/Application Support/Claude/claude_desktop_config.json`, or `%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "post-graph-rag": {
      "command": "uvx",
      "args": [
        "--python",
        "3.12",
        "--from",
        "post-graph-rag-mcp[embedded,local-embed]",
        "post-graph-rag-mcp"
      ]
    }
  }
}
```

**VS Code (`.vscode/mcp.json`):**

```json
{
  "servers": {
    "post-graph-rag": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--python",
        "3.12",
        "--from",
        "post-graph-rag-mcp[embedded,local-embed]",
        "post-graph-rag-mcp"
      ]
    }
  }
}
```

### Tier 2 — Existing PostgreSQL / Docker / Neon / Supabase (Python 3.11–3.14)

Point at any PostgreSQL 16–18 database with `pgvector` — no `--python` pin required. Need a free cloud database in 60 seconds? Follow the [Neon & Supabase Quickstart](https://github.com/crajah/post-graph-rag/blob/main/examples/00_neon_supabase_quickstart.md).

**Claude Code:**

```bash
claude mcp add post-graph-rag \
  -e POSTGRES_URI="postgresql://localhost:5432/postgres" \
  -- uvx --from "post-graph-rag-mcp[local-embed]" post-graph-rag-mcp
```

**Gemini CLI:**

```bash
gemini mcp add -e POSTGRES_URI="postgresql://localhost:5432/postgres" \
  post-graph-rag uvx -- --from "post-graph-rag-mcp[local-embed]" post-graph-rag-mcp
```

**Cursor / Windsurf / Claude Desktop / Gemini CLI `settings.json`:**

```json
{
  "mcpServers": {
    "post-graph-rag": {
      "command": "uvx",
      "args": [
        "--from",
        "post-graph-rag-mcp[local-embed]",
        "post-graph-rag-mcp"
      ],
      "env": {
        "POSTGRES_URI": "postgresql://localhost:5432/postgres"
      }
    }
  }
}
```

### Tier 3 — Shared Team Server (`Streamable HTTP` + Docker Compose)

Run one shared bi-temporal project memory for an entire engineering team (`pgvector/pgvector:pg17` + non-root `python:3.13-slim` Streamable HTTP container on port `8080`):

```bash
git clone https://github.com/crajah/post-graph-rag.git
cd post-graph-rag/post-graph-rag-mcp
docker compose up -d --build
```

Connect MCP clients to `http://localhost:8080/mcp`:
- **Claude Code:** `claude mcp add --transport http post-graph-rag http://localhost:8080/mcp`
- **Gemini CLI:** `gemini mcp add --transport http post-graph-rag http://localhost:8080/mcp`
- **VS Code:** `{"servers": {"post-graph-rag": {"type": "http", "url": "http://localhost:8080/mcp"}}}`

Set `OPENAI_API_KEY` (and optional `OPENAI_API_BASE` for LiteLLM, OpenRouter, vLLM, or Ollama) in the environment to enable autonomous multi-chunk graph extraction on background `ingest_documents` runs.

---

## Using the MCP (Real Session Walkthrough)

Once connected, talk to your assistant naturally — it calls the right MCP tool automatically (see the [full MCP & AI Client Guide](https://crajah.github.io/post-graph-rag/mcp.html) for detailed examples):

1. **Store a decision (`remember`):** *"Remember that `AuthService` uses `Clerk` and is deployed on `Fly.io`, effective 2026-01-15."*
2. **Supersede it later (`remember`):** *"Remember that we migrated `AuthService` from Clerk to `BetterAuth` on 2026-06-01."* Because `uses_auth` is a functional predicate, the prior `Clerk` edge is closed automatically (`superseded_by` + `t_expired`).
3. **Query current truth (`recall`):** *"What auth provider does `AuthService` use?"* → returns `BetterAuth` only; `Clerk` is excluded from current retrieval.
4. **Time-travel & audit (`recall_as_of`):** *"What auth provider did `AuthService` use in March 2026?"* (`as_of="2026-03-15"`) or *"What did we believe on 2026-05-01?"* (`as_believed_at="2026-05-01T00:00:00Z"`).
5. **Trace full lineage (`trace_history`):** *"Trace the history of `AuthService`, and show everywhere `Clerk` was used."* Walks both outbound and inbound edges (`direction="both"`).
6. **Sync ADRs / docs (`ingest_documents`):** *"Ingest `./docs/adr` in filename order."* Skips unchanged files via content hash so re-running is `O(1)`.

---

## Two Operating Modes

Inside an IDE that is already running a frontier coding model, forcing users to configure a second chat-LLM API key just to extract triples is pure friction. `post-graph-rag-mcp` avoids it cleanly:

| Capability | Mode A: Zero-Key Host-Agent Mode *(Default)* | Mode B: Autonomous Router Mode *(Set `OPENAI_API_KEY`)* |
| :--- | :--- | :--- |
| **Triple extraction on `remember`** | Host IDE model passes `triples` + `entities` directly in the tool call (`0` sidecar LLM calls) | Host triples if passed; otherwise `GraphExtractor` extracts & gleans via `RAG_EXTRACTION_MODEL` |
| **Embeddings** | Local ONNX via `fastembed` (`BAAI/bge-small-en-v1.5`, 384d, ~30 MB, offline after first pull) | Local `fastembed` by default, or `/v1/embeddings` when `MCP_EMBEDDING_BACKEND=openai` |
| **Supersession** | Functional predicates (`uses_auth`, `deployed_on`, …), exclusive predicate groups, polarity flips, and host-assisted `active_relations_on_subjects` -> `supersedes_edge_ids` | All deterministic passes **plus** optional `RAG_CONTRADICTION_DETECTION=1` LLM residual checks |
| **Retrieval (`recall` / `recall_as_of`)** | `GraphRAG.query_data()` with host keywords or deterministic lexical fallback (`0` chat-LLM calls) | Structured `query_data()` by default, or full `GraphRAG.query()` synthesis when `synthesize=True` |
| **Directory sync (`ingest_documents`)** | Client MCP sampling if supported; otherwise indexes chunk vectors + YAML frontmatter triples (`chunks_and_frontmatter`) | Full multi-chunk `GraphRAG.index_text()` with `DocumentContext` coreference threading (`llm_graph`) |

Each realm records its `(embedding_model, embedding_dim)` fingerprint in PostgreSQL (`schema_per_realm=True` by default) and raises `SchemaError` immediately if a later session attempts to mix incompatible vector spaces into an existing realm.

---

## Complete MCP Surface

### 31 Tools

**Core Bi-Temporal Memory (8):**

| Tool | Purpose |
| :--- | :--- |
| `remember` | Persist a decision, convention, or fact as an auditable passage + graph triples. Supports `functional=True` per triple, `supersedes_edge_ids` for explicit retraction, and returns `superseded_relations` plus `active_relations_on_subjects` so the IDE model catches synonym drift in zero extra LLM calls. |
| `recall` | Hybrid current-truth retrieval fusing recursive CTE graph walks, `pgvector` HNSW on chunks and relation edges, and PostgreSQL `tsvector` GIN search via Reciprocal Rank Fusion (RRF). Superseded and negated assertions are excluded automatically. Returns `distance` and `similarity` scores on chunks and entities, supports `include_provenance=True` for batched `source_doc_keys`, supports opt-in signal modulation and `min_signal` filtering, value ranking (`value_context`, `use_value_ranking`, `min_value`, `include_value_in_context`), and lazy query-time PGM belief propagation (`use_pgm`, `min_posterior_prob`, `include_beliefs_in_context`). |
| `recall_as_of` | Bi-temporal time-travel & audit query along **valid time** (`as_of="2023-06-15"`, what held in the world on that date) and/or **belief time** (`as_believed_at="2026-11-01T12:00:00Z"`, what this store knew before a later restatement arrived). Surfaces `distance` and `similarity` scores and supports `include_provenance=True` for batched `source_doc_keys`. |
| `trace_history` | Bidirectional (`direction="both"`) lineage query returning `current_relations` and `superseded_relations` in chronological order: answers both *"What auth provider does AuthService use now vs before?"* and *"Where was Clerk used?"* |
| `ingest_documents` | Idempotent Markdown / ADR directory sync (`order_by="filename" \| "mtime" \| "git_first_commit"`), sandboxed to `MCP_ALLOWED_ROOTS`, skipping unchanged files in `O(1)` via content hash. |
| `changes_since` | Database-clock watermark delta feed (`CorpusDelta`) showing entities, relations, and documents added or superseded since a prior watermark without client clock skew. |
| `configure_memory_rules` | Inspect or extend active `functional_predicates` and `exclusive_predicate_groups` (`engineering` or `general_memory` presets), and inspect graph coverage, dark entities, and document stats. |
| `tombstone_document` | Soft-tombstone a document by `doc_key` (with optional `reason` and `space`) using strictly `SELECT` and `UPDATE` (zero `DELETE`) for least-privilege PostgreSQL roles; excludes chunks from retrieval and provenance, withdraws relation sources, and refreshes entity and concept dormancy. |

**Semantic Concept Overlay (6):** `seed_concepts`, `ground_to_concept`, `build_concepts`, `list_concepts`, `inspect_concept`, `get_concept_hierarchy`.

**Ontology Governance & Auditing (4):** `get_ontology`, `discover_ontology`, `apply_ontology`, `audit_ontology`.

**Opt-In Signals (4, requires `RAG_ENABLE_SIGNALS=1`):**

| Tool | Purpose |
| :--- | :--- |
| `emit_signal` | Emit an additive decayed signal pulse on an `entity`, `concept`, `relation`, `document`, or `source` (every chunk matching a `doc_key`, `source`, or `document` title), rippling across active relations, concepts, or `doc_mentions` when `propagate=True`. |
| `clear_signal` | Retract a direct signal on an `entity`, `concept`, `relation`, `document`, or `source` back to `0.0` and ripple the exact negative delta to cancel remaining propagated influence. |
| `get_top_by_signal` | Rank `entity`, `concept`, `relation`, or `document` items in PostgreSQL by exact continuous-time decayed signal value. |
| `infer_signals` | Cold-start signal inference for unlabeled entities (single or all channels) or unconnected entity pairs from graph neighborhood evidence. |

**Opt-In Predicted vs. Actual Value (3, requires `RAG_ENABLE_VALUE_LEARNING=1`):**

| Tool | Purpose |
| :--- | :--- |
| `predict_value` | Deterministically predict expected utility `V_hat` in `[-1, 1]` (zero LLM calls) for an `entity`, `concept`, `relation`, or `document` using source credit, concept/graph neighborhood, and `pgvector` kNN over previously realized items, returning `V_hat`, `V_realized`, `effective_value`, `uncertainty`, and `attribution`. |
| `record_outcome` | Record an experienced outcome (`scale="signed" \| "unit" \| "stars5"` or implicit outcome) in the immutable `outcome_events` ledger, compute prediction error `delta = V_actual - V_hat`, and backpropagate credit with hub protection (`exclude_shared_hubs=True`). |
| `value_calibration_stats` | Inspect value prediction calibration accuracy (`mae`, `rmse`, `mean_bias`, and chronological `early_mae` vs. `late_mae` learning curves). |

**Opt-In Probabilistic Graph Model (3, requires `RAG_ENABLE_PGM=1`):**

| Tool | Purpose |
| :--- | :--- |
| `solve_beliefs` | Compile the space Factor Graph (triples, latent source reliabilities, functional/exclusive mutex constraints, and live Signals), run damped Loopy Belief Propagation, and persist converged marginals in PostgreSQL. |
| `most_uncertain_facts` | List the highest-entropy and highest-conflict persisted factual claims for human verification or conflict adjudication. |
| `source_reliability` | Inspect inferred latent reliability `E[R_d]` and uncertainty for one source document (by `doc_key`) or all sources in the space. |

**Opt-In Domain-Scoped Transferable Trust (1, requires `RAG_ENABLE_SIGNALS=1`):**

| Tool | Purpose |
| :--- | :--- |
| `infer_domain_trust` | Evaluate orthogonal baseline integrity (`signals["trust"]`) vs. domain-scoped competence (`signals["value_credit:<domain>"]`) for an `entity`, `concept`, or `document` against the stored Concept DAG, `disjoint_with` barriers, stakes guards, and bounded 2-hop endorsement walks. |

**Opt-In Bayesian Decision & Active Verification (2):**

| Tool | Purpose |
| :--- | :--- |
| `evaluate_decision` | Compose PGM beliefs, Value Learning utility, and Domain Trust guards into a Bayes-optimal `ACT` / `VERIFY` / `ABSTAIN` verdict (`expected_utility_act`, `evpi`, `net_voi`, `dominant_risk_factor`, `rationale`). |
| `plan_verifications` | Rank explicit candidates or the most uncertain persisted PGM facts by descending net Value of Information (`net_voi`) up to a verification `budget`. |

### 6 Resources

- `memory://status`: Active `realm`, `space`, embedding backend & dimension, document/entity counts, and current database watermark.
- `memory://rules`: Active preset, `functional_predicates`, `exclusive_predicate_groups`, `predicate_aliases`, and `predicate_vocabulary`.
- `memory://communities`: Hierarchical Leiden community summary tree (`get_community_tree()`).
- `memory://concepts`: Active concept taxonomy, grounding counts, and concept telemetry.
- `memory://ontology`: Persisted `OntologySpec` rules, predicate signatures, and audit metadata.
- `memory://signals`: Signals status (`enable_signals`, `signal_scope`), registered channel specs (`trust`, `salience`, `relevance`, plus custom specs), and retrieval signal config.

### 3 Prompts

- `remember-architecture-decision` — Structured workflow for capturing a design decision or migration with `functional=True` predicates and checking `active_relations_on_subjects`.
- `audit-belief-state` — Side-by-side comparison of current state (`recall`), point-in-time belief (`recall_as_of`), and full supersession lineage (`trace_history`).
- `sync-adr-folder` — Guides an IDE agent through ordered ADR / documentation ingestion (`0001-*.md` -> `0099-*.md`) so later ADRs supersede earlier ones cleanly.

---

## Built-in Supersession Presets

- **`engineering` *(default)***
  - **Functional (single-valued per subject):** `uses_auth`, `uses_database`, `uses_framework`, `uses_orm`, `uses_queue`, `uses_package_manager`, `uses_test_runner`, `uses_bundler`, `uses_linter`, `uses_styling`, `deployed_on`, `owned_by`, `current_status`, `default_model`, `primary_branch`, `api_version`, `port_is`, `located_at`, `runtime_version` (plus built-in synonym aliases such as `auth_provider -> uses_auth`, `hosted_on -> deployed_on`, `db_engine -> uses_database`).
  - **Exclusive predicate groups:** `{enabled_in, disabled_in}`, `{depends_on, removed_dependency_on}`, `{approved, deprecated, rejected}`, `{active, archived}`.
- **`general_memory`**
  - **Functional:** `lives_in`, `works_at`, `role` (`has_role`, `job_title`), `cfo` (`has_cfo`, `serves_as_cfo_of`), `ceo` (`has_ceo`, `serves_as_ceo_of`), `reports_to`, `prefers`, `current_stage`, `headquartered_in`.
  - **Exclusive predicate groups:** `{employs, formerly_employed, terminated}`, `{married_to, divorced_from}`, `{allied_with, rival_of}`, `{owns, sold}`.

Reverting a prior decision (`Clerk -> BetterAuth -> Clerk`) or flipping polarity (`negated=False -> negated=True`) creates a fresh belief epoch rather than mutating retired edges, keeping historical `as_believed_at` queries exact.

---

## Configuration & CLI Reference

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `POSTGRES_URI` | *(embedded PG on py3.12)* | PostgreSQL DSN (also reads `DATABASE_URL` or `RAG_DB_URI`). |
| `RAG_REALM` | `repo_<git-root>` | Tenant/project namespace. Auto-derived from the git repository root when unset. |
| `RAG_SPACE` | `default` | Sub-grouping space within the realm (`default`, `production`, `sandbox`, …). |
| `MCP_MEMORY_PRESET` | `engineering` | Initial rule preset (`engineering` or `general_memory`). |
| `MCP_EMBEDDING_BACKEND` | `auto` | `fastembed` (local ONNX) or `openai` (OpenAI-compatible `/v1/embeddings`). |
| `MCP_FASTEMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Local FastEmbed model (`384` dims; also supports `bge-base-en-v1.5`, `bge-m3`, etc.). |
| `MCP_ALLOWED_ROOTS` | current working dir | Path-separated list of directories `ingest_documents` is permitted to read. |
| `MCP_PGDATA_DIR` | `~/.local/share/post-graph-rag-mcp/pgdata` | Data directory for Tier-1 embedded PostgreSQL (`[embedded]`). |
| `RAG_STATEMENT_CACHE_SIZE` | *(asyncpg default)* | Set to `0` behind PgBouncer / Neon `-pooler` / Supabase transaction pooler (port `6543`). |
| `OPENAI_API_KEY` | *(unset)* | Enables Mode B autonomous LLM extraction and optional `synthesize=True` answers. |
| `OPENAI_API_BASE` | `http://localhost:4000/v1` | OpenAI-compatible router endpoint (`LiteLLM`, `OpenRouter`, `vLLM`, `Ollama`). |
| `MCP_TRANSPORT` | `stdio` | `stdio` or `streamable-http`. |
| `MCP_HOST` / `MCP_PORT` | `127.0.0.1` / `8080` | Bind address and port when running `streamable-http`. |
| `RAG_ENABLE_SIGNALS` | `0` | Set `1` to enable the opt-in Signals layer (`trust`, `salience`, `relevance`, custom channels). |
| `RAG_SIGNAL_SCOPE` | `space` | Signal ripple boundary (`space` or `realm`). |
| `RAG_USE_SIGNALS_IN_RETRIEVAL` | `0` | Set `1` to modulate and filter entities, relations, concepts, and document chunks during retrieval. |
| `RAG_RETRIEVAL_MIN_SIGNAL` | *(unset)* | Optional floor in `[-1, 1]` to filter out stale or low-trust items during retrieval. |
| `RAG_AUTO_REINFORCE_SALIENCE` | `0` | Set `1` to automatically reinforce `salience` on retrieved entities. |
| `RAG_INCLUDE_PROVENANCE` | `0` | Set `1` to attach batched `source_doc_keys` provenance to returned entities and relationships on `recall` and `recall_as_of` by default (can be overridden per call via `include_provenance`). |
| `RAG_ENABLE_VALUE_LEARNING` | `0` | Set `1` to enable the opt-in `outcome_events` ledger and Predicted vs. Actual Value tools (`predict_value`, `record_outcome`, `value_calibration_stats`). |
| `RAG_USE_VALUE_IN_RETRIEVAL` | `0` | Set `1` to modulate and filter retrieval by learned value predictions (`RAG_RETRIEVAL_VALUE_WEIGHT`, `RAG_RETRIEVAL_MIN_VALUE`, `RAG_INCLUDE_VALUE_IN_CONTEXT`). |
| `RAG_ENABLE_PGM` | `0` | Set `1` to enable the opt-in Discrete Factor Graph & Belief Propagation layer (`solve_beliefs`, `most_uncertain_facts`, `source_reliability`). |
| `RAG_USE_PGM_IN_RETRIEVAL` | `0` | Set `1` to run lazy bi-temporal-safe query-time subgraph BP on `recall` (`RAG_PGM_MIN_POSTERIOR`, `RAG_INCLUDE_BELIEFS_IN_CONTEXT`). |
| `RAG_ENABLE_DOMAIN_TRANSFER` | `0` | Set `1` to enable lazy Concept-DAG cross-domain transfer during `predict_value` / `record_outcome` (tunable via `RAG_DOMAIN_TRANSFER_EMBEDDING_THRESHOLD`, `RAG_DOMAIN_TRANSFER_HIERARCHY_DECAY`, `RAG_DOMAIN_TRANSFER_MAX_HOPS`, `RAG_DOMAIN_TRANSFER_HOP_DECAY`). |

### CLI Commands

```bash
# Pre-warm embedded PostgreSQL (Python 3.12) and FastEmbed ONNX weights, and print IDE snippets
post-graph-rag-mcp init

# End-to-end health check (PostgreSQL + pgvector, realm schema, watermark, embedding dimensions)
post-graph-rag-mcp doctor

# Run MCP server (stdio by default, or Streamable HTTP)
post-graph-rag-mcp
post-graph-rag-mcp --transport streamable-http --host 0.0.0.0 --port 8080
```

---

## License

Apache License 2.0 — see [LICENSE](https://github.com/crajah/post-graph-rag/blob/main/LICENSE).

<!-- mcp-name: io.github.crajah/post-graph-rag-mcp -->
