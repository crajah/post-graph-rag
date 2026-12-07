# post-graph-rag

[![CI](https://github.com/crajah/post-graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/crajah/post-graph-rag/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/post-graph-rag.svg)](https://pypi.org/project/post-graph-rag/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PostgreSQL 16+](https://img.shields.io/badge/PostgreSQL-16%20%7C%2018-blue.svg)](https://www.postgresql.org/)

**Graph RAG with a memory of time — on the PostgreSQL you already run.**

`post-graph-rag` extracts entities and relations with an LLM, stores them as a property graph beside `pgvector` embeddings, and answers questions by fusing vector similarity, graph traversal and full-text search. What makes it different: **a later document can close an earlier fact**, so your model stops reporting that someone is both an ally and a rival.

No separate vector store. No graph engine to operate. One database, one consistency model, one backup — and transactions that span your graph *and* your application tables.

The graph layer underneath is [post-graph](https://github.com/crajah/post-graph), also usable on its own — [more below](#post-graph).

## 📈 Benchmarks

Paper: [arXiv:2608.24921](https://arxiv.org/abs/2608.24921).

### LongMemEval: long-horizon chat memory

On the full 500-question [LongMemEval](https://arxiv.org/abs/2410.10813) set — all six question types, nothing sampled — against the numbers Zep publish for Graphiti ([arXiv:2501.13956](https://arxiv.org/abs/2501.13956)):

| | overall | multi-session | temporal | knowledge-update |
| :--- | ---: | ---: | ---: | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **94.0%** | **90.2%** | **96.2%** | **94.9%** |
| Zep/Graphiti · gpt-4o | 71.2% | 57.9% | 62.4% | 83.3% |
| Zep/Graphiti · gpt-4o-mini | 63.8% | 40.6% | 36.5% | 76.9% |
| Full-context baseline · gpt-4o | 60.2% | 44.3% | 45.1% | 78.2% |

*Qualifications, so you can weigh them yourself: Zep judge with GPT-4o, this uses a three-model majority panel with the answering model excluded from its own jury; the generation models differ in cost class and vintage in a direction that cannot be signed; one question of 500 is excluded because neither extraction prompt could turn that session into triples. The harness, frozen config and every failing case ship in the repo — see the [full write-up](https://crajah.github.io/post-graph-rag/), which also documents the improvements that were tested and rejected.*


### ECT-QA: the adversarial corpus

Chat memory is the easy register. [ECT-QA](https://arxiv.org/abs/2510.13590) is the hard one — earnings call transcripts, sixteen quarters per company, **every metric restated every quarter with only the date to tell the values apart.** A store that merely accumulates cannot answer these at all; it has four values for "gross margin" and no way to choose.

Scored under the protocol ECT-QA's own authors use — an LLM judge comparing element-wise, with a refusal counted separately from a wrong answer:

| | Correct ↑ |
| :--- | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **0.807** |
| TG-RAG *(published)* | 0.599 |
| GraphRAG *(published)* | 0.405 |
| LightRAG *(published)* | 0.406 |

A second judge from a different model family scores the same answers at 0.805 — two-tenths of a point apart, which matters more than either figure, since the usual objection to a judged rate is that it moves with the judge.

The breakdown is more useful than the total: **incorrect elements sit at 0.14**, refusals at 0.05, and relative-time questions produce no incorrect elements at all. When this system commits to a figure on this corpus, it is usually right.

*Same qualifications apply, plus two specific to this comparison: their judge model is not available on our router, and their verbatim rubric is truncated in the public HTML, so ours reproduces their described categories rather than their text. Their figures are on their corpus slice; ours is 78 questions over 6 companies. Read a few points of margin as approximate rather than decisive.*

## ⚡ Try it

```bash
pip install post-graph-rag
```

**Needs Python 3.11+ and PostgreSQL 16 or 18 with `pgvector`.** CI runs 3.11
on 16, and 3.13 on both 16 and 18 — the behaviour here lives in the database,
so each PostgreSQL version is exercised rather than assumed.

Point it at PostgreSQL with `pgvector` and any OpenAI-compatible endpoint:

```python
from post_graph_rag import GraphRAG, RAGConfig

rag = GraphRAG(RAGConfig(
    api_base="https://your-router/v1", api_key=..., model="gemini-3.6-flash",
    embedding_model="gemini-embedding-001", embedding_dim=1536,
    db_uri="postgresql://localhost:5432/postgres", realm="my_kb"))
await rag.initialize()

await rag.index_document("Helena Voss is CFO of Calder Industries.", metadata={"source": "2019.txt"})
await rag.index_document("Priya Nair has been appointed CFO, succeeding Helena Voss.", metadata={"source": "2023.txt"})

answer = await rag.query("Who is the CFO of Calder Industries?")
# Priya Nair — the earlier fact is closed, not competing
```

**[→ Runnable examples](examples/)** · [Neon & Supabase quickstart](examples/00_neon_supabase_quickstart.md) · [Full installation](#install) · [Configuration reference](#config)

---

## Use in Claude, Gemini CLI, Cursor & MCP in 20 Seconds

[`post-graph-rag-mcp`](post-graph-rag-mcp/) exposes the engine over the Model Context Protocol (`stdio` and Streamable HTTP) so coding agents retire superseded architecture decisions instead of retrieving old and new conventions together. On the interactive path, your assistant supplies triples and keywords while local ONNX embeddings (`fastembed`) run in-process — **zero sidecar LLM API keys required**.

### Add to your AI client (zero-config local Postgres)

Bundles PostgreSQL 16.2 + `pgvector` via `pgserver` (publishes wheels up to CPython 3.12, hence `--python 3.12`):

**Claude Code:**

```bash
claude mcp add post-graph-rag -- uvx --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

**Gemini CLI:**

```bash
gemini mcp add post-graph-rag uvx -- --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

**Claude Desktop / Cursor / Windsurf / Gemini CLI `settings.json`:**

```json
{
  "mcpServers": {
    "post-graph-rag": {
      "command": "uvx",
      "args": ["--python", "3.12", "--from", "post-graph-rag-mcp[embedded,local-embed]", "post-graph-rag-mcp"]
    }
  }
}
```

**VS Code (`.vscode/mcp.json`):** use `"servers"` with `"type": "stdio"` (see [full client configs](docs/mcp.md)).

### Already have PostgreSQL, Docker, [Neon, or Supabase](examples/00_neon_supabase_quickstart.md)? (Python 3.11–3.14)

Drop `--python 3.12` and pass `POSTGRES_URI`:

```bash
# Claude Code
claude mcp add post-graph-rag -e POSTGRES_URI="postgresql://..." -- uvx --from "post-graph-rag-mcp[local-embed]" post-graph-rag-mcp

# Gemini CLI
gemini mcp add -e POSTGRES_URI="postgresql://..." post-graph-rag uvx -- --from "post-graph-rag-mcp[local-embed]" post-graph-rag-mcp
```

### Using the MCP once connected

Talk to your assistant in plain English: it calls the **22 built-in MCP tools** automatically (core memory tools below, plus `tombstone_document` and 14 concept, ontology, and signals tools in [docs/mcp.md](docs/mcp.md)):

| What you ask | Tool called | What happens |
| :--- | :--- | :--- |
| *"Remember that `AuthService` uses `Clerk`."* | `remember` | Stores the passage + `(AuthService) --[uses_auth]--> (Clerk)`. |
| *"Remember we migrated `AuthService` to `BetterAuth`."* | `remember` | Closes the old `Clerk` edge automatically (`functional_predicates`). |
| *"What auth provider does `AuthService` use?"* | `recall` | Hybrid RRF retrieval returns `BetterAuth` only (superseded facts excluded). |
| *"What did we use in March? / What did we believe on May 1?"* | `recall_as_of` | Bi-temporal query by valid time (`as_of`) or belief time (`as_believed_at`). |
| *"Show `AuthService`'s auth history, and everywhere `Clerk` was used."* | `trace_history` | Bidirectional (`direction="both"`) chronological lineage. |
| *"Sync `./docs/adr` in filename order."* | `ingest_documents` | Idempotent directory sync skipping unchanged files via content hash. |
| *"What changed since yesterday?" / *"Add `uses_cache` as functional."* | `changes_since` / `configure_memory_rules` | Database-clock delta feed & live rule/coverage inspection. |

**[→ Full MCP & AI Client Guide (Claude, Gemini CLI, Cursor, Windsurf, VS Code, Codex, Docker)](docs/mcp.md)** · **[MCP Package README](post-graph-rag-mcp/README.md)**

---

<a id="post-graph"></a>

## 🧱 The layer underneath: [post-graph](https://github.com/crajah/post-graph)

A standalone library, if you want the graph without the RAG. It makes PostgreSQL behave like a graph database rather than emulating one:

- **Table-per-vertex, table-per-edge** — real foreign keys, real indexes, real constraints, so your graph is queryable by anything that speaks SQL
- **Recursive CTE traversals** — neighbours, paths and shortest-path with cycle detection, executed in the database rather than in your application
- **Two levels of tenancy** — `realm` for hard isolation (optionally schema-per-tenant), `space` for sub-grouping inside it
- **pgvector on vertices and edges**, searchable across live and historical rows
- **Append-only history and trigger-based audit logging** on every table, capturing old and new state with the acting user
- **Promoted payload columns and server-side range queries** — filter, order and bulk-delete on JSONB fields at the database, not in Python

[`pip install post-graph`](https://github.com/crajah/post-graph) · Apache 2.0 · 850 tests against real PostgreSQL

---

## 🌟 Why `post-graph-rag`?

Traditional Vector RAG systems suffer from **"chunk isolation"**—they retrieve isolated text passages based purely on semantic similarity, missing higher-level relationships and cross-document entity connections. 

`post-graph-rag` solves this by building a **dual representation** inside PostgreSQL:
1. **Unstructured Vector Passages**: Full document chunks indexed with `pgvector` HNSW embeddings.
2. **Knowledge Graph Triples**: Extracted Subject-Predicate-Object entities connected by graph edges.
3. **Structured Document Metadata**: Rich metadata tracking (`source`, `category`, `collection`, `document`, `page`, `paragraph`, `space`).
4. **Application-Level Space Sub-grouping (`space`)**: Scopes indexing and vector similarity search to application-specific environments (e.g. `production`, `sandbox`, `staging`, `user_workspace`) within `{realm}` tenant partitions.

### Architectural comparison

| Capability | `post-graph-rag` | Graphiti / Zep | Mem0 | LightRAG | MS GraphRAG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Storage stack** | **PostgreSQL + `pgvector` only** | Neo4j / FalkorDB | Vector DB + Graph DB | Custom / partial PG | Parquet / Vector DB |
| **Bi-temporal (`as_of` valid + `as_believed_at` audit)** | **Yes** | Yes | No | No | No |
| **Supersession from document order (backfill-safe)** | **Yes** | Partial (LLM-dated) | Overwrites / flat | No | No |
| **Controlled predicate vocabulary + negation flag** | **Yes** | No | No | No | No |
| **Hierarchical community detection & summaries** | **Yes** | No | No | No | Yes |
| **ACID transactions spanning graph & app tables** | **Yes** | No | No | No | No |
| **License** | **Apache 2.0** | Apache 2.0 | Apache 2.0 (OSS subset) | MIT | MIT |

### Relationship quality

Extracted relations are **context-specific**, drawn from what the text actually
states:

```
(Zeus) --[is_king_of]--> (Olympian gods)
(Zeus) --[son_of]--> (Cronus)
(Zeus) --[married_to]--> (Hera)
(Zeus) --[defeated]--> (Titans)
```

Vague connectors (`relates_to`, `associated_with`, `connected_to`, …), self-loops
and blank endpoints are rejected at extraction time. A relation that reaches the
graph always says something specific about the pair it connects, and two entities
merely appearing near each other never produces an edge.

If the LLM cannot produce usable structure, indexing raises `ExtractionError`.
Placeholder edges are never invented as a fallback: once written they are
indistinguishable from genuine extracted structure.

Relations the text explicitly *denies* are stored with the positive predicate and
`negated: true`, rather than as an inverted predicate like
`did_not_have_relationship_with`. Traversal and synthesis can then exclude them
instead of reading them as assertions.

### Entity resolution

Entities are unique per `(realm, space, lower(name))`, enforced by a unique index,
and are additionally resolved through **aliases**. Extraction records every other
surface form it sees, so `Babbage`, `Charles Babbage` and `C. Babbage` converge on
one vertex; the fuller name becomes canonical and the rest become aliases. Pronouns
and relative references (`he`, `his father`, `the company`) are rejected outright —
they cannot resolve to a stable vertex.

The same entity mentioned in many documents is one vertex, which is what allows the
graph to connect chunks that share no vocabulary.

### Chunking and document context

`index_text()` chunks a document (with overlap, so relations spanning a boundary
survive) and threads a `DocumentContext` through the chunks — title, source, and
the canonical entity names found so far. Without it, every chunk after the first is
extracted blind and its pronouns become junk vertices.

Bring your own splitter by passing `chunker=` to `GraphRAG`, or use
`index_document()` directly with your own `DocumentContext`.

```python
rag = GraphRAG(config, chunker=my_splitter)
await rag.index_text(long_text, metadata=DocumentMetadata(document="babbage.txt"))
```

### Bring your own connection

`GraphRAG` opens a pool from `config.db_uri` by default. Pass `connection=` an
asyncpg `Connection` or `Pool` and it uses yours instead, leaving ownership — and
anything you have decided about that session — with you. A **wrapper** of your own
works too: anything with an `acquire()` that is not an asyncpg `Connection` is driven
as a pool, so you can do something to each connection on the way out (see post-graph's
README). That is the shape to use behind PgBouncer in transaction mode, where a
session-level `SET ROLE` would leave a server connection wearing one tenant's role for
the next client that borrows it.

This exists for one shape in particular: a tenant per PostgreSQL schema, where no
single role may hold `USAGE` on every tenant's schema, that reach being the thing
per-tenant schemas exist to remove. A worker connects as itself and assumes a
per-tenant role for the work. A DSN cannot express that, because the role is not a
property of the connection string; it is a property of the request.

```python
async def setup(conn):                       # runs on every acquisition
    await conn.execute('SET ROLE "tenant_42"')

pool = await asyncpg.create_pool(dsn, setup=setup)
rag = GraphRAG(config, connection=pool)      # reads and writes arrive as tenant_42
```

Use a **session-level `SET ROLE`**, not `SET LOCAL ROLE`. Most read paths underneath
do not open a transaction, so a transaction-local role set outside the library never
reaches retrieval — you would get a working index and an empty recall. asyncpg's
`RESET ALL` on release keeps the session-level role from outliving the acquisition.

A single `Connection` works too: assume the role in a transaction you open and hold
for the call. post-graph nests its own transactions as savepoints, so the role
persists through them. One connection is enough because every database write here
runs on one sequential path — only embedding and extraction run concurrently.

Two things to get right:

- **Grant `USAGE` on the schema holding the `vector` extension**, as well as on the
  tenant's own schema. pgvector's type lives there, and without it every vector read
  fails with `type "vector" does not exist`, naming neither the privilege nor the
  schema that is missing. A database whose `public` carries owner-only defaults —
  what `CREATE DATABASE` leaves on PostgreSQL 15+ — gives a new role no `USAGE` on it.
- **The library never closes a connection you supplied.** `close()` closes only a pool
  it opened itself.

`SET ROLE` cannot escalate: PostgreSQL refuses a role the connecting user is not a
member of, so this grants no privilege the caller did not already hold.

#### Deleting a document, including the copies the audit trail kept

`documents` and `doc_mentions` are created audited, so every chunk is held three
times: once live, once under `new_row` from the INSERT that wrote it, and once
under `old_row` from the DELETE that removed it — with the chunk text and its
embedding in each. For a public reference shelf that is the point. For a
document somebody asked to have deleted, it is the whole of the problem.

```python
receipt = await store.delete_document_chunks(doc_key, space=space,
                                             purge_audit=True)
receipt["audit_rows_purged"]      # only present when purge_audit=True
```

Off by default, and additive in the receipt, so an existing caller — a shelf
being re-indexed, say — sees no change at all. The purge runs **after** the
deletes, because those are themselves audited and purging first would leave the
row each one writes on its way out. Entity and relation audit rows are left
alone: entities are marked dormant rather than deleted, and both are shared, so
another document in the space may have contributed the same assertion. Only
`documents` and `doc_mentions` belong to one `doc_key`.

This method is also the only place that can do it: by the time it returns, the
ids it would need are gone from the live tables.

#### Behind a connection pooler

`RAGConfig` forwards two asyncpg options to the pool it opens:

```python
RAGConfig(statement_cache_size=0,                       # RAG_STATEMENT_CACHE_SIZE
          server_settings={"statement_timeout": "15000"})
```

Set `statement_cache_size=0` behind PgBouncer in **transaction** or **statement**
pooling mode. Server connections rotate between transactions there, so asyncpg's
per-connection prepared statements collide under concurrency as
`DuplicatePreparedStatementError`. Left unset, asyncpg keeps its own default, so
nothing changes for existing callers. `server_settings` carries session startup
parameters — a `statement_timeout` a pooler would otherwise discard from the
startup packet. Both apply to a pool this store opens; with `connection=` you
configure your own.

#### When a batch writer provisions the realm

If a subordinate role is the first session to reach a realm, it creates the
tables and **owns** them — all seven, their `_data` and `_audit` companions,
every sequence and index. The owning role can then neither `ALTER` them nor let
`pg_dump` take `ACCESS SHARE`, so nightly backups fail on tables it is supposed
to own.

```python
RAGConfig(owner_role="app_owner")        # RAG_OWNER_ROLE
```

With that set, `initialize_schema()` hands everything over before it returns, so
the invariant holds however the realm got provisioned — and a realm left in that
state by an earlier release is repaired the next time the writer initialises.
`RAGGraphStore.reassign_owned_to(role)` does it once, on demand. The writer
keeps working afterwards provided it is `IN ROLE` the owner.

Off by default, and **the hand-over is database-wide, not realm-scoped** — see
post-graph's `reassign_owned_to`. A role owning objects beyond this realm hands
those over too.

#### Querying as a role that does not own the tables

The stricter version of the same deployment: the tables are created by a provisioning
role, row-level security is enabled and **forced** on them, and the role that queries
holds only `SELECT, INSERT, UPDATE` — it must *not* own them, since an owner may
`ALTER TABLE … NO FORCE ROW LEVEL SECURITY` and take the wall down.

For that, **no index is created on the query path.** `initialize_schema()` creates
every index the engine will ever need, including the lexical channel's GIN index when
`lexical_search` is on, so run it as the owning role at provisioning time. The lexical
query path still checks for that index, but by reading the catalogue — a read any role
with `USAGE` on the schema may make — and issues no DDL when it is there.

This has to be done by not issuing the statement, not by recovering from it:
`CREATE INDEX` requires ownership of the table, and PostgreSQL checks for that
*before* it evaluates `IF NOT EXISTS`. So the statement is refused to a non-owner even
when the index already exists, and nothing a deployer creates in advance can make a
lazy `CREATE` safe.

Realms provisioned by an earlier release gain the index by running
`initialize_schema()` against them again as the owner; it is idempotent. Until then a
lexical query raises a `SchemaError` that says exactly that, rather than asyncpg's
`must be owner of table relations`. Setting `lexical_search=False` retrieves without
that channel, at the cost of the one that recovers rare identifiers — statute
sections, exhibit numbers, part numbers.

`record_retrieval_events` behaves the same way: its table is created by
`initialize_schema()` when the flag is on, and the query path checks before creating.

### Community summarisation

Corpus-level questions — "what are the main themes here?" — cannot be answered by
retrieving passages, because no single passage contains the answer. After indexing,
cluster the entity graph and summarise each cluster:

```python
await rag.index_text(doc_a, metadata=DocumentMetadata(document="a.txt"))
await rag.index_text(doc_b, metadata=DocumentMetadata(document="b.txt"))

await rag.build_communities()          # clusters + one LLM report per community

res = await rag.query("What are the main themes?", param=QueryParam(mode="global"))
print(res["retrieved_communities"])
```

Each report is stored as a vertex in `communities` **with its own embedding**, so
`global` and `hybrid` retrieval find themes by similarity rather than by
enumerating relations. Membership is recorded as `community_members` edges back to
the entities, so a report is always traceable to the subgraph it came from.

Communities are derived data: `build_communities()` replaces the previous
clustering for the space rather than accumulating stale clusters. Global mode
degrades to relation ranking when none have been built, so it never hard-fails.

Detection uses Leiden (`igraph` + `leidenalg`, installed by default), falling back
to deterministic label propagation if the native build is unavailable. Both are
deterministic — a randomised partition would produce a different graph on every
indexing run. Leiden is the default because partition balance matters: on the
evaluation corpus the largest community holds 35% of the graph under label
propagation against 17% under Leiden, and a community spanning a third of the
graph summarises everything rather than a theme. Supply your own with
`community_detector=`:

```python
rag = GraphRAG(config, community_detector=my_detector)   # (nodes, edges) -> {node: community_id}
```

### Repeated relations

The same triple extracted from several chunks is one edge whose `weight`
increments, not several edges. Weight then breaks ties when ranking relations.

### Supersession, belief epochs, and bi-temporal recall (1.20.0)

Later documents close superseded facts deterministically without requiring the
extractor to invent dates:

- **Exclusive predicate groups** (`exclusive_predicate_groups`): when a new
  predicate arrives between the same `(subject, object)` pair in a declared
  group (e.g. `{"ally_of", "rival_of"}`), active conflicting edges are closed.
- **Functional predicates** (`functional_predicates`): single-valued predicates
  per subject (e.g. `uses_auth`, `cfo_of`, `lives_in`). Asserting a new object
  closes any active positive edge sharing `(subject, predicate)` with a
  different object.
- **Polarity flips & multi-epoch reverts**: flipping `negated=False` to
  `negated=True` closes the prior edge; reverting a decision (`Clerk →
  BetterAuth → Clerk`) opens a fresh belief epoch instead of mutating the
  retired edge, keeping historical `as_believed_at` audit queries exact.
- **Bi-temporal & bidirectional retrieval**: `QueryParam` supports `as_of`
  (valid time), `as_believed_at` (belief time), `include_superseded`, and
  `direction="out" | "in" | "both"` so reverse lookups (*"where was Clerk
  used?"*) traverse inbound edges as cleanly as outbound ones.

---

## 🧭 Exploration Support (1.10.0)

Three engine calls for exploration-first consumers — structure, coverage,
change — with the agent loop staying yours:

```python
# Structure: an opt-in topic tree above the flat communities
rag = GraphRAG(RAGConfig(community_levels=2))
tree = await rag.get_community_tree()

# Coverage: where has retrieval never looked? (opt-in telemetry, hash-only)
frontier = await rag.least_explored_communities(k=5)
dark = await rag.dark_entities(limit=100)

# Change: what moved since the last poll, from belief time
delta = await rag.changes_since(watermark)          # counts only, one round trip
if not delta.empty:
    detail = await rag.changes_since(watermark, summary=False)
watermark = delta.as_of
```

Hierarchy levels nest by construction (recursive supergraph clustering);
level-filtered retrieval happens inside the vector search, not as a post-hoc
trim; deltas are exactly-once under clock skew via database-clock watermarks;
and re-indexing an unchanged document yields an empty delta. `community_levels`
defaults to 1 — existing behaviour is untouched.

## 🏗️ Architecture Workflow

```mermaid
graph TD
    subgraph INDEXING ["1. Indexing"]
        A[Document + Metadata] --> B[Chunker]
        B --> C[Embedding Service]
        B --> D[LLM GraphExtractor<br/>validate · glean · normalise]
        C -->|chunk vectors| S[(PostgreSQL + pgvector<br/>via post-graph)]
        D -->|entities · triples · validity| S
        D -.->|later doc contradicts earlier| SUP[Supersession<br/>closes the old edge]
        SUP --> S
    end

    subgraph SCHEMA ["Tables in one database"]
        S --- V1[documents]
        S --- V2[entities]
        S --- V3[communities]
        S --- E1[relations<br/>valid_from/to · t_created/expired]
        S --- E2[doc_mentions]
        S --- E3[community_members / _children]
    end

    subgraph RETRIEVAL ["2. Retrieval — three channels, fused by RRF"]
        Q[Question] --> K[Keyword + subquery expansion]
        K --> C1[Entity vector search<br/>→ multi-hop traversal]
        K --> C2[Relation embedding search]
        K --> C3[Lexical / BM25 over relations]
        V2 --> C1
        E1 --> C1 & C2 & C3
        C1 & C2 & C3 --> F[RRF fusion<br/>MMR · node-distance rerank]
        V3 -->|global mode| F
        V1 -->|chunks| F
    end

    subgraph SYNTHESIS ["3. Synthesis"]
        F --> G[Temporal filter<br/>as_of · as_believed_at]
        G --> H[Prompt assembly<br/>renders each relation's validity]
        H --> I[LLM]
        I --> J[Answer + citations + triples]
    end
```

Three things in that diagram are the whole argument: **supersession** at write time, **three retrieval channels fused rather than one**, and **validity rendered into the prompt** — the last being worth +38 points on temporal reasoning on its own.

---

## 🧪 Runnable Examples

Seven Python scripts plus a 60-second cloud database guide in [`examples/`](examples/), each focused on one capability:

```bash
export OPENAI_API_KEY=...  OPENAI_API_BASE=...  POSTGRES_URI=...
cd examples && python 01_quickstart.py
```

| | shows |
| :--- | :--- |
| [`00_neon_supabase_quickstart.md`](examples/00_neon_supabase_quickstart.md) | Free-tier Neon & Supabase setup in 60 seconds (`post-graph-rag` + `post-graph-rag-mcp`) |
| [`01_quickstart.py`](examples/01_quickstart.py) | Three documents, one question that needs all three |
| [`02_supersession.py`](examples/02_supersession.py) | A later filing closes an earlier fact; history stays queryable |
| [`03_bitemporal_audit.py`](examples/03_bitemporal_audit.py) | Reproduce what the system believed before a restatement |
| [`04_multi_tenant_spaces.py`](examples/04_multi_tenant_spaces.py) | Per-tenant isolation, plus deliberate cross-tenant views |
| [`05_incremental_and_deltas.py`](examples/05_incremental_and_deltas.py) | Idempotent re-indexing and change polling |
| [`06_communities_and_exploration.py`](examples/06_communities_and_exploration.py) | Topic tree, corpus themes, coverage gaps |
| [`07_retrieval_modes.py`](examples/07_retrieval_modes.py) | `local`, `global` and `mix` retrieval, same question |

<a id="install"></a>

## 📦 Installation

Install `post-graph-rag` via `pip` or `uv`:

```bash
pip install post-graph-rag
```

Or using `uv`:

```bash
uv add post-graph-rag
```

### PostgreSQL Requirements

`pgvector` is **required**, not optional. Without it the vertex tables are created
without embedding columns and every similarity search silently returns nothing.
`initialize()` raises `SchemaError` if it is missing rather than degrading.

```bash
# macOS
brew install pgvector

# Debian/Ubuntu (match your server version)
sudo apt install postgresql-17-pgvector
```

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

---

## 🚀 Quick Start

### 1. Basic Indexing & Querying

```python
import asyncio
import os
from post_graph_rag import GraphRAG, RAGConfig, DocumentMetadata

async def main():
    # 1. Configure GraphRAG engine
    config = RAGConfig(
        api_base="http://localhost:4000/v1",       # OpenAI-compatible router endpoint
        api_key=os.environ["OPENAI_API_KEY"],     # Never hardcode credentials
        model="gemini-3.6-flash",                    # LLM model for extraction & synthesis
        embedding_model="gemini-embedding-001", # Embedding model
        embedding_dim=1536,                       # Must match the model's output width
        db_uri="postgresql://user:password@localhost:5432/postgres",
        realm="enterprise_kb",
        schema_per_realm=True                     # Give each tenant its own schema
    )

    rag = GraphRAG(config)
    
    # 2. Connect & initialize PostgreSQL graph schema
    await rag.initialize()

    # 3. Index unstructured documents
    doc_text = (
        "Zeus is the king of the Olympian gods, ruling sky and thunder from Mount Olympus. "
        "He is the son of Cronus and Rhea, and married to Hera. "
        "Zeus defeated the Titans in the Titanomachy to establish his rule."
    )
    
    result = await rag.index_document(doc_text, metadata={"source": "greek_mythology.txt"})
    print(f"Indexed document {result['document_id']}: Extracted {result['entities_extracted']} entities.")

    # 4. Perform Hybrid RAG Query
    response = await rag.query("Who are the parents of Zeus and what did he defeat?")
    
    print("\n=== SYNTHESIZED ANSWER ===")
    print(response["answer"])

    print("\n=== RETRIEVED GRAPH TRIPLES ===")
    for triple in response["retrieved_graph_triples"]:
        print(f"  - {triple}")

    # 5. Clean up
    await rag.close()

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 📋 Document Metadata (`DocumentMetadata`)

`post-graph-rag` includes structured document metadata tracking via the `DocumentMetadata` model:

```python
from post_graph_rag import DocumentMetadata

metadata = DocumentMetadata(
    source="https://mythology.org/zeus.html",  # Document origin (URL, filepath, API)
    category="greek_mythology",               # Document category/topic
    collection="olympian_deities",             # Collection namespace
    document="zeus_overview.pdf",              # Title or filename
    page=1,                                    # 1-based page number
    paragraph=2,                               # 1-based paragraph index
    space="production",                        # Sub-grouping within the realm
    extra={"author": "Homer", "year": -700}    # Custom metadata key-value pairs
)

await rag.index_document(chunk_text, metadata=metadata)
```

### Design Rationale: Optional vs. Required
- **All metadata fields are optional** with default `None`. This allows seamless indexing of raw strings, short code snippets, webhooks, or unformatted text, while offering rich structural provenance tracking when indexing multi-page PDFs or categorized enterprise documents.

### Document identity: `source` and `document` together

Re-indexing **replaces** rather than appends, so two documents that resolve to the
same key are treated as one document seen twice — the second deletes the first.

The key is built from `source` **and** `document` together, so give at least one
of them a value that is unique per document:

```python
# Correct: source identifies this document
DocumentMetadata(source="/corpus/WDC-2022-q1.json", document="WDC-2022-q1")

# Wrong: a corpus name is not a document identity
DocumentMetadata(source="ect", document="WDC-2022-q1")   # was catastrophic before 1.8.0
```

Before 1.8.0 the key preferred `source` and ignored `document` entirely, so the
second form collapsed an entire corpus onto one key. An 80-transcript run kept
five transcripts and marked 92% of its relations dormant, with no error raised —
the only visible symptom was the system declining to answer questions whose
evidence had been deleted. Since 1.8.0 both parts contribute, so the second form
is merely untidy rather than destructive.

**Upgrading:** keys computed before 1.8.0 do not match the new scheme, so
re-indexing an existing document appends a copy instead of replacing it. Rebuild
realms indexed on the old scheme.

---

<a id="config"></a>

## ⚙️ Configuration Reference (`RAGConfig`)

`RAGConfig` can be configured explicitly or automatically loaded from environment variables:

| Option | Environment Variable | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `api_base` | `OPENAI_API_BASE` | `http://localhost:4000/v1` | Base URL for OpenAI-compatible LLM endpoint |
| `api_key` | `OPENAI_API_KEY` | `EMPTY` | API key. `EMPTY` is the placeholder local servers accept |
| `model` | `RAG_MODEL` | `gemini-3.6-flash` | Default LLM for every role below that has no override |
| `extraction_model` | `RAG_EXTRACTION_MODEL` | falls back to `model` | Extraction, gleaning and contradiction detection — the index-time write path |
| `community_model` | `RAG_COMMUNITY_MODEL` | falls back to `model` | Community report synthesis |
| `auxiliary_model` | `RAG_AUXILIARY_MODEL` | falls back to `model` | Keyword extraction and query decomposition — small per-query calls |
| `synthesis_model` | `RAG_SYNTHESIS_MODEL` | falls back to `model` | Answering the question |
| `embedding_model` | `RAG_EMBEDDING_MODEL` | `gemini-embedding-001` | Model for vector embedding generation |
| `embedding_dim` | `RAG_EMBEDDING_DIM` | `1536` | Embedding width. Must match the model, and is fixed once tables exist |
| `embedding_batch_size` | `RAG_EMBEDDING_BATCH_SIZE` | `64` | Inputs per embedding request. Endpoints cap this and exceeding the cap is a non-retryable 400, so requests are split to stay under it |
| `db_uri` | `POSTGRES_URI` | `postgresql://localhost:5432/postgres` | PostgreSQL connection DSN |
| `realm` | `RAG_REALM` | `default` | Multi-tenant graph namespace |
| `space` | `RAG_SPACE` | `default` | Sub-grouping within a realm (`production`, `sandbox`, …) |
| `schema_per_realm` | `RAG_SCHEMA_PER_REALM` | `0` | Give each realm its own PostgreSQL schema. Recommended — see below |
| `statement_cache_size` | `RAG_STATEMENT_CACHE_SIZE` | `None` | Forwarded to `asyncpg`; set `0` behind PgBouncer / Neon `-pooler` / Supabase transaction pooler |
| `owner_role` | `RAG_OWNER_ROLE` | `None` | Role that `initialize_schema()` hands database objects over to via `REASSIGN OWNED` |
| `embed_relations` | `RAG_EMBED_RELATIONS` | `1` | Embed relation edges so retrieval can find them by similarity as well as by traversal. Costs one embedding call per distinct triple at index time |
| `merge_strategy` | `RAG_MERGE_STRATEGY` | `rrf` | Channel fusion strategy: `rrf` (Reciprocal Rank Fusion across traversal, relation-embedding, and lexical channels) or `quota` |
| `lexical_search` | `RAG_LEXICAL_SEARCH` | `1` | Enable PostgreSQL `tsvector` GIN full-text search as the third retrieval channel |
| `max_hops` | `RAG_MAX_HOPS` | `2` | Graph traversal depth from matched entities |
| `relation_seed_quota` | `RAG_RELATION_SEED_QUOTA` | `0.5` | Share of relation slots reserved for the similarity channel when `merge_strategy="quota"`. `0` disables it |
| `mmr_enabled` / `node_distance_rerank` | `RAG_MMR` / `RAG_NODE_DISTANCE_RERANK` | `0` / `0` | Optional post-fusion MMR diversification and graph-distance reranking |
| `allow_embedding_fallback` | `RAG_ALLOW_EMBEDDING_FALLBACK` | `0` | Use local/deterministic vectors when the embedding API fails |
| `enforce_embedding_model_match` | `RAG_ENFORCE_EMBEDDING_MODEL` | `1` | Record `(embedding_model, embedding_dim)` in `realm_metadata` and raise `SchemaError` if a realm is reopened under a different model of the same width |
| `exclusive_predicate_groups` | — | `[]` | Mutually exclusive predicate sets per `(subject, object)` pair (e.g. `[{"ally_of", "rival_of"}]`) |
| `functional_predicates` | `RAG_FUNCTIONAL_PREDICATES` | `set()` | Single-valued predicates per subject (e.g. `uses_auth`, `cfo_of`); a new object supersedes prior active edges |
| `contradiction_detection` | `RAG_CONTRADICTION_DETECTION` | `0` | Optional LLM check for residual contradictions not covered by declarative rules |
| `include_superseded` | `RAG_INCLUDE_SUPERSEDED` | `0` | Include superseded edges in default retrieval (off by default) |
| `extract_validity` | `RAG_EXTRACT_VALIDITY` | `1` | Extract `valid_from` / `valid_to` intervals when stated in text |
| `record_retrieval_events` | `RAG_RECORD_RETRIEVAL_EVENTS` | `0` | Opt-in hash-only retrieval telemetry for `coverage()`, `dark_entities()`, and `apply_retention()` |
| `community_levels` | `RAG_COMMUNITY_LEVELS` | `1` | Levels in the recursive Leiden community hierarchy (`> 1` builds a nested topic tree) |
| `fallback_models` | `RAG_FALLBACK_MODELS` | — | Comma-separated models to fail over to when the primary is rate-limited or out of credits |
| `max_retries` | `RAG_MAX_RETRIES` | `5` | Attempts per model before moving to the next |
| `gleaning_passes` | `RAG_GLEANING_PASSES` | `1` | Extra "what did you miss?" extraction passes. `0` halves LLM cost at the price of recall |
| `extraction_prompt` | — | `None` | Replace the extraction system prompt wholesale |
| `extraction_fn` | — | `None` | Supply triples from your own code instead of (or alongside) the LLM — see below |
| `extraction_fn_mode` | `RAG_EXTRACTION_FN_MODE` | `replace` | `replace` uses your function instead of the LLM; `merge` runs both and unions them |
| `validate_external_extraction` | `RAG_VALIDATE_EXTERNAL` | `1` | Put your function's records through the same gates as the LLM's |
| `entity_types` | `RAG_ENTITY_TYPES` | library defaults | Preferred entity type list |
| `predicate_vocabulary` | `RAG_PREDICATE_VOCABULARY` | — | Preferred predicates; extracted ones are snapped onto this list |
| `predicate_aliases` | — | `{}` | Explicit synonym map, e.g. `{"collaborated_with": "worked_with"}` |
| `drop_negated_relations` | `RAG_DROP_NEGATED` | `0` | Discard relations the text says do *not* hold, instead of flagging them |
| `min_relation_confidence` | `RAG_MIN_RELATION_CONFIDENCE` | `0.0` | Drop relations below this extraction confidence |
| `chunk_chars` / `chunk_overlap_chars` | `RAG_CHUNK_CHARS` / `RAG_CHUNK_OVERLAP` | `2000` / `200` | Default chunker sizing |
| `expand_chunks_via_mentions` | `RAG_EXPAND_VIA_MENTIONS` | `1` | Retrieve chunks that mention a matched entity, not only chunks matching the query vector |
| `context_entity_limit` | `RAG_CONTEXT_ENTITY_LIMIT` | `40` | Canonical names carried forward as extraction context |
| `community_min_size` | `RAG_COMMUNITY_MIN_SIZE` | `3` | Smallest cluster worth summarising |
| `community_resolution` | `RAG_COMMUNITY_RESOLUTION` | `1.0` | Higher yields more, smaller communities (Leiden only) |
| `max_communities` | `RAG_MAX_COMMUNITIES` | `64` | Cap per build; each community costs one LLM call |
| `community_report_prompt` | — | `None` | Replace the community report prompt |
| `negated_relation_weight` | `RAG_NEGATED_RELATION_WEIGHT` | `0.3` | Clustering weight for denied relations |

Environment variables are read when a `RAGConfig` is constructed, not at import time.

### External extraction (`extraction_fn`)

Some structure should never be guessed at. Imports, call edges, ownership and
deployment topology are recoverable *exactly* from an AST, an LSP index or a
build file, and asking a model to infer them is strictly worse than reading
them. `extraction_fn` lets you hand those in directly.

```python
def ast_edges(text, context=None):
    return [{"subject": "checkout_service", "predicate": "calls",
             "object": "ledger_service"}]

RAGConfig(extraction_fn=ast_edges)          # replaces the LLM
RAGConfig(extraction_fn=ast_edges, extraction_fn_mode="merge")   # runs both
```

The function takes `(text, context)` and may be sync or async. It can return an
`ExtractionResult`, a `{"entities": [...], "triples": [...]}` mapping, a bare
sequence of triples, or `None` for "nothing here". Endpoints you do not also
describe as entities become stubs, the same path the LLM's own unmatched
endpoints take — so a triples-only source still produces a traversable graph.

**`merge` is the interesting mode.** A deterministic code graph and the model's
reading of the prose around it end up in one graph, with extraction spending
its cost only on the unwritten part: rationale, causation, what a decision was
for. Each source is gated on its own way in, so an exact external record is not
held to the LLM's vocabulary and an LLM record is not let through ungated.

Your records go through the same validation as the model's by default —
pronominal and phrase-shaped names dropped, vague predicates and self-loops
rejected, predicates snapped onto the vocabulary. That is what makes
"extraction output is untrusted input" true of *every* source rather than only
of the model. Set `validate_external_extraction=False` when the source is
already exact and the vocabulary would mangle it: `calls` and `imports` from an
AST do not want snapping.

Two behaviours worth knowing. An exception from your function **fails the
chunk**, deliberately — a broken external extractor is the same event as a dead
model, and swallowing it would let an import that stopped resolving read as a
corpus with no call edges in it. And relations from your function carry the
chunk that asserted them, so deleting that document withdraws them exactly as
it would the model's.

### Model roles

One model for every call is a compromise no role actually wants, so each role
can take its own. Leave them unset and everything resolves to `model`, which is
how the library behaved before roles existed — nothing else changes.

```python
RAGConfig(
    model="gemini-3.6-flash",           # the default for anything unset
    extraction_model="MiniMax-M2.7",    # index-time: builds the graph
    synthesis_model="gemini-3.7-flash", # query-time: reads it
    auxiliary_model="gemma-4-31B-it",   # keywords and decomposition
)
```

Two reasons this is worth using. The roles have **different optima**: over one
fixed graph, four answering models separate across a 23-point band, while on
the extraction side the models do not even agree on what a good graph is — one
builds the richest (most relations, most aliases), another the most queryable
(94% predicate-vocabulary adherence but 40% fewer relations). And they have
**different economics**: extraction is one or two calls per chunk and runs
once, whereas `auxiliary` and `synthesis` run on every question for ever.

> **Be careful with `extraction_model`.** A weak model here does not fail, it
> silently degrades the graph. Anything that depends on the model doing
> something subtle simply stops happening — one tested model never once emitted
> the `negated` field, collapsing "X worked with Y" and "X never met Y" into the
> same edge, with no error anywhere. Extraction is the role to spend on.

### `schema_per_realm`

Off by default for backwards compatibility, but recommended for new deployments.
With it off, every realm shares one physical set of tables filtered by a `realm`
column — so the first realm to create `entities` fixes the embedding column width
for all of them, and a second realm with a different `embedding_dim` cannot work.

### `allow_embedding_fallback`

Off by default. Fallback vectors are not comparable with API embeddings, so mixing
them into the same table corrupts retrieval rather than degrading it. With it off,
an embedding failure raises `EmbeddingError`.

---

## 📖 API Reference

### `GraphRAG`
The main orchestrator class for indexing and querying.

- `await initialize()`: Connects to PostgreSQL and creates the graph tables (`documents`, `entities`, `relations`, `doc_mentions`, `communities`, `community_members`, `community_children`, `realm_metadata`). Raises `SchemaError` if pgvector is unavailable, an existing table's embedding width disagrees with `embedding_dim`, or (when `enforce_embedding_model_match=True`) the realm was indexed with a different embedding model.
- `await index_document(text, metadata=None, space=None, context=None, extraction=None) -> Dict[str, Any]`: Embeds the chunk, extracts entities/triples via the LLM (or accepts a caller-supplied `ExtractionResult` via `extraction=` with zero LLM calls), resolves entities by name, applies supersession rules, and writes vertices, `relations` and `doc_mentions` edges. Raises rather than writing placeholder structure if extraction fails. Returns counts plus `document_id` and `metadata`.
- `await index_text(text, metadata=None, space=None, context=None) -> List[Dict[str, Any]]`: Chunks a document with overlap, threads `DocumentContext` across batches, and indexes each chunk.
- `await query(question, param=None, top_k=None)`: Retrieves and synthesizes an answer. Returns `question`, `answer`, `mode`, `keywords`, `retrieved_documents`, `retrieved_entities`, `retrieved_graph_triples`, `references`. With `QueryParam(stream=True)` returns an async iterator of content chunks instead.
- `await query_data(question, param=None) -> Dict[str, Any]`: Structured retrieval with no synthesis — returns `entities`, `relationships`, `chunks`, `references`.
- `await retract_relations(edge_ids, superseded_by_edge_id, space=None) -> List[str]`: Explicitly closes existing relation edges (`superseded_by` + `t_expired`) for host-assisted or application-level retraction.
- `await active_relations_for_entities(entity_names, space=None, exclude_edge_ids=None, limit_per_entity=5)`: Returns active outgoing relations for the named subjects so callers can inspect live assertions before superseding them.
- `set_functional_predicates(preds: Set[str])`: Updates the active set of functional predicates at runtime.
- `await watermark(space=None)`: Returns the current database-clock watermark for `changes_since()`.
- `await apply_retention(threshold=0.1, dry_run=True, space=None)` / `await restore_archived(entity_ids, space=None)`: Importance-scored reversible archiving of low-value entities (requires `record_retrieval_events=True`).
- `await close()`: Closes database connection pools opened by the engine (caller-supplied connections are left open).

#### Per-document views (1.13.0)

For a registry or admin UI that lists documents and shows what each one put
into the graph.

- `await document_stats(doc_key, space=None) -> DocumentStats`: chunks, `chunk_bytes`, `entities_mentioned` split into `entities_current` / `entities_dormant`, `relations` contributed, and `first_indexed_at` / `last_indexed_at`. A document that was never indexed returns zeros with `found=False` rather than raising, so "indexed but empty" stays distinguishable from "not present".
- `await documents_stats(doc_keys, space=None) -> Dict[str, DocumentStats]`: the batch form, and the one to render a table with. Two SQL round trips for any number of keys — looping over `document_stats` would issue two per row.
- `await document_graph(doc_key, space=None, max_entities=500, max_relations=1000)`: the entities and relations that document contributed, for a drill-down. Capped, and the caps are reported in `truncated` / `entities_truncated` / `relations_truncated` — a silently truncated subgraph reads as a complete one.
- `await sweep_orphaned_relations(space=None) -> int`: one-shot repair for graphs written before relation provenance existed. Those relations record no sources, so no document deletion can withdraw them; this retires the ones whose endpoint entities have all gone dormant. Nothing is deleted, and it is safe to re-run.

These refuse `space="__all__"`: they resolve a caller-supplied document key, and doing that across every space would return another tenant's document under the key this one asked for.

#### Deletion and dormancy

`RAGGraphStore.delete_document_chunks(doc_key, space=None)` removes a document's chunks and mention edges. Nothing else is deleted. Entities whose last mention disappears are marked **dormant**; relations left with no contributing chunk are marked dormant too, and so are relations whose endpoint entities have all gone dormant. Dormant relations are excluded from every retrieval path, from `query`/`query_data`, and from community building — pass `include_dormant=True` to the store's read methods to see them for audit. A dormant entity or relation revives automatically if a later document brings it back.

### `QueryParam`

- `mode`: one of `mix`, `local`, `global`, `hybrid`, `naive`, `bypass`. An unknown mode raises `ValueError`.
- `top_k`, `max_total_tokens`, `max_entity_tokens`, `max_relation_tokens`, `response_type`
  - The three token budgets default to `None` — **unlimited** — as of 1.11.1: everything retrieved reaches the model. Set an integer to cap context for cost or for a model with a small window.
- `as_of`: valid-time filter (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`) — returns relations whose stated validity covers that date (undated relations always qualify).
- `as_believed_at`: belief-time ISO-8601 timestamp — reconstructs what the graph knew at that moment (`t_created <= T` and `t_expired IS NULL OR t_expired > T`).
- `include_superseded`: override `RAGConfig.include_superseded` per query (e.g. `True` for lineage/history inspection).
- `max_hops`: override `RAGConfig.max_hops` per query.
- `direction`: graph walk direction — `"out"` (default), `"in"`, or `"both"` (added in 1.20.0).
- `community_level`: restrict `global` community search to one level of the topic tree.
- `subqueries`: optional list of sub-questions to retrieve and fuse alongside the main question.
- `stream`: return an async iterator of tokens instead of a dict.
- `only_need_context`: return retrieval output without calling the LLM.
- `space`: restrict retrieval to one space; `__all__` queries across all spaces.
- `conversation_history`, `hl_keywords`, `ll_keywords`: supply keywords to skip extraction.

### Errors

All inherit from `RAGError`, so failures surface instead of degrading into
irrelevant results:

- `SchemaError` — pgvector missing, or embedding width mismatch.
- `EmbeddingError` — embedding request failed, or returned the wrong width.
- `LLMError` — completion or streaming call failed.
- `ExtractionError` — the LLM returned no usable entities or triples.

### `DocumentMetadata`
Data container for structured document metadata.

- `source: Optional[str]`: Document URL, path, or origin.
- `category: Optional[str]`: Document category or domain.
- `collection: Optional[str]`: Document collection or folder.
- `document: Optional[str]`: File title or filename.
- `page: Optional[int]`: 1-based page number.
- `paragraph: Optional[int]`: 1-based paragraph index.
- `space: Optional[str]`: Sub-grouping space to index into.
- `extra: Dict[str, Any]`: Custom user metadata.
- `to_dict() -> Dict[str, Any]`: Serializes non-None fields to dictionary representation.
- `from_dict(data: Dict[str, Any]) -> DocumentMetadata`: Deserializes dictionary data.

### `RAGGraphStore`
Database layer wrapping [`post-graph`](https://github.com/crajah/post-graph).

- `add_document(text, embedding, metadata, space=None)`: Inserts a document vertex into the `documents` table.
- `upsert_entity(name, entity_type, description, embedding, space=None)`: Upserts by canonical name within `(realm, space)`, so an entity mentioned in many documents is a single vertex. A bare `Concept` stub never overwrites a richer type or description.
- `find_entity_by_name(name, space=None)`: Resolve an entity vertex by name.
- `add_relation(from_entity, to_entity, relation_type, description, space=None, embedding=None)`: Directed relation edge.
- `add_doc_mention(doc_vertex, entity_vertex, space=None)`: Links a chunk to an entity it mentions.
- `search_similar_entities(query_vec, top_k, space=None)` / `search_similar_documents(...)`: pgvector HNSW similarity search.
- `search_similar_relations(query_vec, top_k, space=None)`: Semantic search over relation edges. Returns `[]` unless `embed_relations` is enabled.
- `get_neighbors(entity_id, space=None, include_dormant=False, direction="out")`: 1-hop relations (`"out"`, `"in"`, or `"both"`), scoped to `space`.
- `get_all_relations(limit, space=None, include_dormant=False)`: Relations with their endpoint vertices.
- `get_neighborhood(entity_id, max_hops=1, ..., direction="out")` / `get_relations_by_ids(...)` / `search_relations_text(...)`: the other relation read paths. All take `include_dormant=False`, filtered in SQL, so a retired relation cannot reach an answer through any of them.
- `supersede_conflicting(...)` / `supersede_functional(...)` / `supersede_opposite_polarity(...)` / `mark_superseded(...)` / `get_active_subject_relations(...)`: write-time supersession and active-edge inspection primitives.
- `document_stats(...)` / `documents_stats(...)` / `document_graph(...)` / `sweep_orphaned_relations(space=None)`: as described under `GraphRAG` above.

### Observability & Metering (`on_usage` and `on_wire_bytes`)

`post-graph-rag` exposes two optional synchronous callbacks with zero overhead when unset:

- **`on_usage: RagLlmUsageCallback`** (on `RAGConfig`, `LLMService`, or `GraphRAG`): receives a frozen `RagLlmUsageEvent` after every chat, structured parse, streaming completion, and embedding call — including retries (`attempt >= 1`), LiteLLM response headers (`x-litellm-response-cost`, `x-litellm-model-name`), cached/reasoning token counts, and `usage.cost`. Streaming calls request `stream_options={"include_usage": True}` automatically and fall back cleanly if the endpoint rejects it.
- **`on_wire_bytes: WireBytesCallback`** (on `RAGConfig`, `RAGGraphStore`, or `GraphRAG`, powered by `post-graph >= 1.18.1`): forwarded directly to the underlying `AsyncPostGraph` client so every graph read and write reports exact PGv3 `tx_bytes` / `rx_bytes` deltas.
- **Non-blocking contract**: both callbacks must be fast, synchronous, non-blocking callables (accumulate in memory or `queue.put_nowait`, then flush asynchronously). Passing an `async def` coroutine function raises `TypeError` immediately; runtime blocking past 10 ms logs a warning.

```python
from post_graph import WireBytesEvent
from post_graph_rag import GraphRAG, RAGConfig, RagLlmUsageEvent

def on_usage(ev: RagLlmUsageEvent) -> None:
    print(ev.op, ev.model_served, ev.prompt_tokens, ev.completion_tokens, ev.header_cost_usd)

def on_wire(ev: WireBytesEvent) -> None:
    print(ev.op, ev.tx_bytes, ev.rx_bytes, ev.rows)

rag = GraphRAG(config, on_usage=on_usage, on_wire_bytes=on_wire)
```

### Semantic Concept Overlay (`seed_concepts`, `build_concepts`, `use_concepts`)

`post-graph-rag` supports a strictly additive, pay-for-what-you-use **Semantic Concept Overlay** above the base bi-temporal graph:

- **Three-layer Concept nodes (`concepts`):** core identity and boundaries (`name`, `aliases`, `kind`, `definition`, `scope_in`, `scope_out`, `origin`, `locked`, `depth`), zero-LLM-cost deterministic telemetry (`entity_count`, active/negated/superseded relation counts, transitive `document_count`, temporal span, `salience`, `dirty`), and opt-in corpus-grounded dossiers (`summary`, `key_claims`, `tensions`, `temporal_evolution`, `attributes`).
- **Typed edge overlay (5 lean edge tables):** `concept_hierarchy` (`is_a` / `part_of`, polyhierarchy DAG enforced acyclic via `check_cycle=True`), `concept_associations` (`contrasts_with` / `depends_on` / `relates_to` with required rationale), `entity_concepts` (`instance_of` / `exemplifies` / `implements`), `relation_concepts` (`supports` / `contradicts`), and auto-refreshed `community_concepts` (`covers`).
- **Lifecycle & scoping:** Seed canonical domain ontologies via `rag.seed_concepts(...)` (with `locked=True` so induction enriches dossiers without overwriting curated definitions), run incremental 3-stage `await rag.build_concepts(synthesize_dossiers=True)` (cluster-first induction + alias dedup, vector-shortlisted grounding + DAG wiring, dirty-only dossier synthesis), and choose `concept_scope="space"` (default `(realm, space)` isolation) or `concept_scope="realm"` (realm-wide).
- **Bi-temporal safety:** Opt-in at query time via `QueryParam(use_concepts=True)` or `RAGConfig(use_concepts=True)`. On `as_of` / `as_believed_at` queries, pre-synthesized current-state dossiers are automatically suppressed so future facts never leak into historical audits; concepts act purely as a semantic bridge whose traversed evidence passes through `_valid_at` / `_known_at` filters.
- **Automatic Ontology Discovery & Auditing (`discover_ontology`, `apply_ontology`, `audit_ontology`):** Hybrid graph-statistics + LLM discovery across predicate rules (`functional_predicates`, `predicate_aliases`, `exclusive_predicate_groups`, domain/range `predicate_signatures`), taxonomy evolution (concept merges, splits, `disjoint_with`), and expected `ConceptSlot` schemas. Persisted in PostgreSQL via `post-graph` (`ontology_specs`) and auto-loaded on `initialize()`; defaults to two-step read-only proposals (`auto_apply="none" | "safe" | "all"`) and forward-only promotion (`reconcile_existing=False`) with dry-run supersession impact previews. `audit_ontology()` reports slot gaps, signature violations, disjointness violations, coverage scores, and LLM remediation questions.

### Opt-In Signals Layer (`1.25.0` to `1.26.0`)

Built on `post-graph>=1.19.0`, the Signals layer adds continuous-time, exponentially decaying, bounded (`[-1, 1]` via `tanh` / `softsign` / `clamp`) numeric signals across entities, relations, concepts, and document chunks. All flags default to `False` (`RAG_ENABLE_SIGNALS=0`), so existing deployments see zero schema changes and identical retrieval unless opted in.

- **Built-in & custom channels:** Ships three overridable channels (`trust` with 90-day half-life, `salience` with 14-day half-life, `relevance` with 30-day half-life) plus arbitrary user-defined channels (`SignalSpec`, persisted via `save_signal_spec` / `get_signal_spec`).
- **Bi-temporal & hub-safe ripple propagation:** Emitting on an entity, concept, relation, or document ripples across active edges only (automatically skipping expired `t_expired`, superseded `superseded_by`, and dormant `dormant_since` edges; flipping sign across `negated=True` when `allow_sign_inversion=True`; and honoring `signal_scope="space"` isolation). `build_rag_ripple_policy()` supports opt-in `exclude_entity_ids` (to stop cross-cluster bleed across high-degree bridge hubs), `relation_types`, `exclude_relation_types`, and `min_edge_weight`.
- **Full-stack retrieval modulation & hard filtering (`1.26.0`):** `QueryParam(signal_channel=..., signal_weight=..., min_signal=..., include_signals_in_context=True)` modulates and filters **entities, relations, concepts, and raw document chunks** together, strictly neutral (`1.0x`) when items carry no signal. `emit_source_signal()` / `clear_source_signal()` signal all chunks of a `doc_key` / `source` / `document` in one call, and `emit_document_signal(..., propagate=True)` ripples onto mentioned entities via `doc_mentions`.
- **Cold-start inference & auto-salience:** `infer_entity_signal()`, `infer_entity_signals()`, `infer_relation_signal()`, and `infer_relations_for_entity()` infer soft signals for unlabeled nodes/pairs from neighborhood evidence; `auto_reinforce_salience=True` automatically strengthens retrieved entities on access.
- **Verified locally on Ollama (`qwen3:8b` + `nomic-embed-text`, `$0.00` API cost):** 100% zero-signal rank neutrality; `0.0` leakage across expired edges and spaces; exact half-life decay and retraction residuals (`0.000000`); stale-chunk contamination dropped `75.0% -> 0.0%` on multi-year Boeing 10-K filings (`87.5%` preserved); paired LongMemEval `knowledge-update` accuracy lifted **50.0% -> 100.0% (4/4, +50 pts)**; and paired 5-category LoCoMo accuracy lifted **77.3% -> 81.8% (+4.5 pts, 100% Single-Hop, 100% Adversarial)** (see [evaluation/README.md](evaluation/README.md)).

```python
from post_graph_rag import GraphRAG, QueryParam, RAGConfig, build_rag_ripple_policy

cfg = RAGConfig(
    enable_signals=True,
    signal_scope="space",
    use_signals_in_retrieval=True,
    retrieval_signal_channel="trust",
    retrieval_signal_weight=0.65,
    retrieval_min_signal=-0.2,
    include_signals_in_context=True,
)
rag = GraphRAG(cfg)
await rag.initialize()

# Demote all chunks of a stale source document and ripple to mentioned entities
await rag.emit_source_signal("01_Boeing_10K_FY2006.txt", "trust", -1.0, propagate=True)
await rag.emit_source_signal("05_Boeing_10K_FY2024.txt", "trust", +1.0)

# Hub-safe entity ripple excluding a shared mega-hub
policy = build_rag_ripple_policy(
    kind="entity", max_hops=2, exclude_entity_ids=[boeing_hub_id], min_edge_weight=0.5
)
await rag.emit_entity_signal("737-9", "trust", +1.0, policy=policy, propagate=True)

# Retrieval automatically filters stale chunks/relations below min_signal=-0.2
res = await rag.query("What are Boeing's current operational risks?", QueryParam(mode="mix"))
```

### Batched Provenance, UPDATE-Only Tombstoning, and Vector Similarity (`1.27.0`)

Built on `post-graph>=1.20.0`, `1.27.0` hardens production governance, retrieval observability, and billing resilience:

- **Batched document provenance (`include_provenance`):** Pass `QueryParam(include_provenance=True)` or set `RAGConfig(include_provenance=True)` (`RAG_INCLUDE_PROVENANCE=1`) to attach sorted, deduplicated `source_doc_keys: list[str]` onto every entity and relationship returned by `query_data()` via batched set-based queries (no N+1 round trips).
- **Zero-`DELETE` document tombstoning (`tombstone_document`):** `await rag.tombstone_document(doc_key, space=..., reason=...)` retires a document using strictly `SELECT` and `UPDATE` statements (zero SQL `DELETE`), compatible with least-privilege PostgreSQL roles. Tombstoned chunks are excluded from vector search, mention expansion, dormancy counts, and provenance resolution while withdrawing relation sources and marking sole-source entities dormant immediately.
- **Cosine distance & similarity on retrieval (`query_data`):** Every chunk and entity returned by `query_data()` exposes `"distance"` (`float | None`) and `"similarity"` (`1.0 - distance`).
- **Explicit `doc_key` deduplication & billing fail-fast:** `index_text()` honors explicit `metadata["doc_key"]` during `skip_unchanged_documents` and re-index replacement; `LLMService` fails fast on HTTP `401`/`402`/`403` and exhausted rate limits (with opt-in `RAG_FAILOVER_ON_402=1` when fallback across providers is desired).

---

## 🗄️ PostgreSQL Database Schema

`post-graph-rag` automatically provisions and manages the following graph schema in PostgreSQL powered by `post-graph`:

| Table Name | Type | Key Columns | Description |
| :--- | :--- | :--- | :--- |
| `documents` | Vertex Table | `id`, `payload`, `embedding` (`vector`), `signals`* | Stores raw text chunks and `DocumentMetadata` payloads |
| `entities` | Vertex Table | `id`, `payload`, `embedding` (`vector`), `signals`* | Canonical entity nodes (`name`, `type`, `description`, `aliases`) |
| `communities` | Vertex Table | `id`, `payload`, `embedding` (`vector`), `signals`* | Leiden community summary reports with promoted `level` |
| `concepts` | Vertex Table | `id`, `payload`, `embedding` (`vector`), `signals`* | Semantic concept overlay nodes with promoted `depth`, `origin`, `kind`, `dirty` |
| `ontology_specs` | Vertex Table | `id`, `payload` | Versioned promoted ontology rules, predicate signatures, and audit history |
| `signal_specs`* | Registry Table | `name`, `spec` (`jsonb`) | Persisted custom `SignalSpec` channel definitions (`enable_signals=True`) |
| `realm_metadata` | Vertex Table | `id`, `payload` | Realm-level metadata including `(embedding_model, embedding_dim)` fingerprint |
| `relations` | Edge Table | `from_id`, `to_id`, `relation_type`, `payload`, `embedding`, `signals`* | Directed entity-to-entity triples with bi-temporal & supersession stamps |
| `doc_mentions` | Edge Table | `from_id`, `to_id`, `relation_type` | Directed edges connecting document chunks to mentioned entities (also traversed by `kind="document"` ripples) |
| `community_members` / `community_children` | Edge Tables | `from_id`, `to_id`, `relation_type` | Links entities to leaf communities and child communities to parent themes |
| `concept_hierarchy` / `concept_associations` | Edge Tables | `from_id`, `to_id`, `relation_type`, `signals`* | Acyclic concept DAG (`is_a`, `part_of`) and lateral semantic links (`contrasts_with`, `depends_on`, `relates_to`, `disjoint_with`) |
| `entity_concepts` / `relation_concepts` / `community_concepts` | Edge Tables | `from_id`, `to_id`, `relation_type`, `signals`* | Multi-layer grounding edges attaching entities, stance-typed relations, and communities to concepts |
| `{table}_audit` | Audit Table | `audit_id`, `action`, `changed_by`, `changed_at` | Automatic shadow audit logging for all graph mutations |
| `{table}_data` | History Table | `data_id`, `payload`, `timestamp`, `embedding` | Append-only historical records for vertices and edges |

*\* `signals` JSONB columns and `signal_specs` are provisioned only when `RAGConfig(enable_signals=True)`.*

---

## 🧪 Testing

```bash
pip install -e ".[test]"
createdb postgres && psql -d postgres -c "CREATE EXTENSION IF NOT EXISTS vector;"
POSTGRES_TEST_URI="postgresql://localhost:5432/postgres" pytest
```

DB-backed tests create a disposable schema per test realm and drop it afterwards.
They skip automatically when PostgreSQL with pgvector is not reachable.

---

## 🤝 Contributing

Bug reports, failing test cases and pull requests are all welcome.
[CONTRIBUTING.md](CONTRIBUTING.md) covers the parts that are specific to this
project rather than generic advice: what the test suite needs, what it
deliberately does not need, and the invariants worth understanding before
changing them.

Issues tagged [`good first issue`](https://github.com/crajah/post-graph-rag/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are real gaps rather than
make-work — each one names the file to look at, what "done" means, and what
you will learn from it.

Tests need PostgreSQL with `pgvector` and **no LLM credentials** — every test
uses an in-process fake, so the suite is free, offline and deterministic.

---

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

Developed by **Chandan Rajah** (<chandan.rajah@gmail.com>).
