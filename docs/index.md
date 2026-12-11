---
layout: default
title: "post-graph-rag (v1.31.0): A Knowledge Graph That Can Change Its Mind"
description: "Bi-temporal Graph RAG (v1.31.0) on PostgreSQL + pgvector: deterministic supersession, zero-leakage entity belief-time gating, Continuous-Time Signals, Semantic Concepts & Ontology, Predicted vs. Actual Value Learning, Probabilistic Graph Model (PGM), Domain-Scoped Transferable Trust, Bayesian Decision & EVPI/VoI Layer, and a 31-tool zero-key MCP server. 94.0% LongMemEval, 91.4% LoCoMo (1,986 QAs), 80.7% ECT-QA."
---

# post-graph-rag (`v1.31.0`): A Knowledge Graph That Can Change Its Mind

### Bi-temporal Graph RAG, Continuous-Time Signals, Semantic Concepts & Ontology, Predicted vs. Actual Value, Probabilistic Graph Model (PGM), Domain-Scoped Transferable Trust, Bayesian Decision / EVPI Layer, and a 31-tool MCP server on PostgreSQL + `pgvector`

**[GitHub](https://github.com/crajah/post-graph-rag)** · **[PyPI (`v1.31.0`)](https://pypi.org/project/post-graph-rag/)** · **[MCP (`v0.5.0`, 31 tools)](mcp.html)** · **[Decision & EVPI](decision.html)** · **[Domain Trust](domain-trust.html)** · **[Value Learning](value-learning.html)** · **[PGM](pgm.html)** · **[Paper 1 (arXiv:2608.24921)](https://arxiv.org/abs/2608.24921)** · **[Paper 2 (arXiv:2612.14093)](https://arxiv.org/abs/2612.14093)** · `pip install post-graph-rag` · Apache 2.0

---

### Start here

**In Claude Code, Gemini CLI, Cursor, or VS Code (MCP: 20 seconds, zero API keys, 31 tools):**

```bash
# Claude Code (bundles embedded PostgreSQL 16 + pgvector + local ONNX embeddings)
claude mcp add post-graph-rag -- uvx --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp

# Gemini CLI
gemini mcp add post-graph-rag uvx -- --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

**As a Python library (`post-graph-rag` `v1.31.0`, built on `post-graph>=1.24.0`):**

```bash
pip install post-graph-rag
createdb mydb && psql -d mydb -c "CREATE EXTENSION vector;"
```

No local Postgres? Use free-tier Neon or Supabase in 60 seconds via the [cloud quickstart](https://github.com/crajah/post-graph-rag/blob/main/examples/00_neon_supabase_quickstart.md). Then point it at any OpenAI-compatible endpoint and run [`examples/02_supersession.py`](https://github.com/crajah/post-graph-rag/tree/main/examples): three filings arrive in order, each naming a different CFO, and you get one current answer with the other two returned as prior holders rather than as competing present-tense facts. It costs a fraction of a cent and takes about a minute.

**What's new in `v1.23` to `v1.31` (all strictly opt-in, zero schema or query overhead when disabled):**
- **Unified Bayesian Decision Layer & EVPI/VoI (`v1.31.0`):** Composes PGM posteriors, Value Learning utility (with opt-in empirical-Bayes `use_empirical_bayes_prior=True`), and Domain Trust guards into Bayes-optimal `ACT` / `VERIFY` / `ABSTAIN` verdicts (`rag.decide()`), budget-constrained active verification queues (`rag.plan_verifications()`), and decision-annotated retrieval (`QueryParam(use_decision_policy=True)`). On stateful multi-session FaithEval, lifts `qwen3-8b` from `42.5% -> 87.5%` and `gemini-3.6-flash` from `47.5% -> 95.0%` (`0.0%` catastrophic errors), while EVPI lifts 30-claim active verification net utility to `+6.649` (`100%` high-stakes coverage) vs. `+2.563` (`0%`) for Shannon entropy. See **[Bayesian Decision Layer Guide](decision.html)**.
- **Domain-Scoped Transferable Trust & Entity Belief-Time Gating (`v1.30.0`):** Automatic Concept-DAG + `OntologySpec.disjoint_with` `DomainTransferGraph` (`build_domain_transfer_graph()`, `infer_domain_trust()`), orthogonal integrity vs. domain competence, 2-hop asymmetric-negative endorsement walks (`0/40` Guha distrust flips), domain-coupled PGM source reliability `R_{p,d}`, empirical damping on prediction misses (`-31.1%` miss MAE), plus point-in-time `entities_data` belief-time gating (`10/10 -> 0/10` Boeing 10-K leaking queries, `p = 1.08e-5`, `0` fast-path DB calls). See **[Domain Trust & Belief-Time Guide](domain-trust.html)**.
- **Probabilistic Graph Model (`v1.29.0`):** Pure-Python Discrete Factor Graph compiler and damped Loopy Belief Propagation (zero NumPy required; `4.44e-16` tree exactness, `10.45 ms` conflict separation at `AUROC = 1.0000`, `1.15 s` at 20,000 vars, `97.5%` truth discovery at `50%` poison), Dawid-Skene latent source reliability `E[R_d]`, Jensen-Shannon distance `conflict_score`, bi-temporal zero-leakage safety, and non-mutating counterfactual `query_conditional()` (`0.0` persisted belief drift). See **[PGM Guide](pgm.html)**.
- **Predicted vs. Actual Value Learning (`v1.28.0` + Empirical-Bayes `v1.31.0`):** Zero-LLM 3-factor cold-start utility predictor (`predict_value()` in `5.43 ms` median), immutable PostgreSQL `outcome_events` ledger, continuous-time empirical-Bayes prior shrinkage (`use_empirical_bayes_prior=True`), and attribution-weighted credit backpropagation. Cuts opposing-preference Epinions/Ciao late MAE by `33.6%` (`p = 4.83e-4`) and leads Context-Contrast NDCG@5 (`0.9032`, beating `LinUCB` at `0.8973`). See **[Value Learning Guide](value-learning.html)**.
- **Multi-Step Agentic Retrieval (`agentic_query()`):** Reaches **91.4% All-5 / 90.2% Cat 1-4** across all 10 LoCoMo conversations (`1,986` QAs, 3-judge panel, `1.94` avg steps).
- **Living Memory & Governance (`v1.23` to `v1.27`):** Continuous-Time Decaying Signals (`trust`, `salience`, `relevance`, bi-temporal ripple & `min_signal` hard filtering), Semantic Concept Overlays & Self-Auditing Ontologies, batched `source_doc_keys` provenance, and zero-`DELETE` `tombstone_document()`. [Jump to `v1.23` to `v1.31` details](#semantic-concepts-ontology-governance-signals-and-provenance-123-to-127).
- **31-Tool Zero-Key MCP Server (`post-graph-rag-mcp` `v0.5.0`):** Full MCP parity covering memory, bi-temporal queries, Signals, Concepts, Ontology, Provenance, Tombstoning, Value Learning (`predict_value`, `record_outcome`, `value_calibration_stats`), PGM (`solve_beliefs`, `most_uncertain_facts`, `source_reliability`), Domain-Scoped Transferable Trust (`infer_domain_trust`), and Bayesian Decision / EVPI (`evaluate_decision`, `plan_verifications`). See **[MCP Guide](mcp.html)**.

**[GitHub](https://github.com/crajah/post-graph-rag)** · **[Claude / Gemini / Cursor MCP Guide](mcp.html)** · **[Decision & EVPI](decision.html)** · **[Domain Trust](domain-trust.html)** · **[Value Learning](value-learning.html)** · **[Probabilistic Graph Model](pgm.html)** · **[Runnable examples](https://github.com/crajah/post-graph-rag/tree/main/examples)** · **[Paper 1 (arXiv v4)](https://arxiv.org/abs/2608.24921)** · **[Paper 2 (arXiv:2612.14093)](https://arxiv.org/abs/2612.14093)** · **[post-graph, the layer underneath](https://crajah.github.io/post-graph/)** · Apache 2.0

---

Almost every Graph RAG system treats extracted relations as **timeless assertions**.

Consider a corpus where one document says two people are allies and a later document says they became rivals. Both edges land in the graph. Neither carries a period, an ordering, or any notion that the second contradicts the first. Retrieval hands the model both as co-equal current facts, and it reports — correctly, given what it was given — that they are allies *and* rivals.

This is not an edge case. It is the normal condition of any corpus that spans time: employment histories, org charts, contracts, case law, news archives, research literature. Later documents supersede or retire earlier claims. Graphs built from them usually cannot express that.

`post-graph-rag` closes the earlier assertion instead of storing both. Indexing a trilogy of novels in publication order, it closed **13 relationships** that later books contradicted — resolving from document order alone, without the extractor supplying a single date. Run over the same corpus, LightRAG produced 1,447 relations in which those same contradictions all coexist as equally current facts, because it has no mechanism to express that one supersedes another.

There is a second, more mundane problem. Ask an LLM for relations and you get beautiful, unusable variety. LightRAG over a four-article corpus produced 421 relations carrying **460 distinct edge keywords** — more than one unique label per edge, with entries like "social contact" and "claimed influence". An unconstrained run through post-graph-rag's own extractor gave 395 predicates across 705 relations, 74% used exactly once. Both graphs are readable. Neither is queryable: `WHERE relation_type = 'worked_with'` matches nothing useful when every edge carries a bespoke label.

## What post-graph-rag is

`post-graph-rag` is an open-source Graph RAG library that runs entirely on PostgreSQL. It indexes documents by extracting entities and relations with an LLM, stores them as a property graph alongside pgvector embeddings, and answers questions by combining vector similarity with graph traversal — plus LLM-generated summaries of clustered subgraphs for corpus-level questions.

The architectural bet is that **you do not need a separate vector store or graph engine**. pgvector provides HNSW similarity search; PostgreSQL provides transactions, JSONB and foreign keys; a property graph is two tables. One database, one consistency model, one backup.

What sits on top of that substrate is aimed at the two problems above — a temporal model where a later assertion can close an earlier one, and predicate vocabularies that make relation types queryable — plus community summarisation for corpus-level questions.

To be precise about what is novel here, since the field moves quickly:

| | GraphRAG | LightRAG 1.5.6 | Graphiti / Zep | Mem0 | post-graph-rag (`v1.31`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hierarchical community detection + summaries | ✅ | ❌ | ❌ | ❌ | ✅ |
| Bi-temporal model (validity **and** belief time, `0.0%` entity leak) | ❌ | ❌ | ✅ | ❌ | ✅ |
| Supersession from document order + functional predicates | ❌ | ❌ | partial (LLM-dated) | overwrites | ✅ |
| Controlled predicate vocabulary + negation flag | ❌ | ❌ | ❌ | ❌ | ✅ |
| Continuous-Time Decaying Signals & source retraction (`v1.25`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Semantic Concept DAGs & Self-Auditing Ontology (`v1.23` to `v1.24`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Zero-`DELETE` tombstoning & batched provenance (`v1.27`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Predicted vs. Actual Value learning & credit backprop (`v1.28`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Probabilistic Graph Model: Factor Graphs, Loopy BP, Dawid-Skene (`v1.29`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Domain-Scoped Transferable Trust (`disjoint_with`, `R_{p,d}`, `v1.30`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Bayesian Decision Layer & EVPI/VoI (`decide`, `plan_verifications`, `v1.31`) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Runs on PostgreSQL + `pgvector` only | ❌ | partial | ❌ | ❌ | ✅ |
| Transaction spanning graph **and** app tables | ❌ | ❌ | ❌ | ❌ | ✅ |
| Zero-key 31-tool MCP server (embedded Postgres + ONNX) | ❌ | ❌ | ❌ | ❌ | ✅ |

Two of the foundational rows are the reason this library exists.

**Supersession from document order** is the one nothing else does. Graphiti is bi-temporal too (that is their contribution and it is a real one), but expressing that a fact ended still depends on the extractor supplying the dates. post-graph-rag infers the arrow from the order documents arrive in, which is the normal condition of real corpora: contract amendments, filing sequences, a conversation history. Thirteen relationships closed across a novel trilogy, from publication order alone, with no date anywhere in the prose.

**The controlled predicate vocabulary** is the unglamorous one, and it decides whether you have a graph or a picture of a graph. An LLM asked for relations returns 460 distinct labels across 421 edges. That is readable and unqueryable. Constrained extraction is what makes `WHERE relation_type = 'worked_with'` return rows.

Community summarisation is Microsoft GraphRAG's contribution, adopted here rather than invented. The `v1.23` to `v1.31` rows layer strictly opt-in living-memory, governance, empirical-Bayes value learning, discrete probabilistic inference, domain-scoped transferable trust, and Bayesian decision/EVPI active verification onto the exact same PostgreSQL tables (zero schema or query overhead when disabled). And the final storage and MCP rows are architectural: everything else in this table needs a second datastore, so no transaction can span your knowledge graph and the application data it describes.

This article walks through those mechanisms, along with entity resolution and concurrency. Every claim carries the measurement behind it: against LightRAG on identical corpus, model and embeddings, and against Zep's published LongMemEval numbers on the full 500-question set. Where a mechanism was measured and did not pay, that is here too — knowing which levers move a benchmark and which do not is most of the value.

---

## The numbers

[LongMemEval](https://arxiv.org/abs/2410.10813) is the hardest public test of whether a system remembers correctly across long, changing conversations. It is also the benchmark Zep publish on for Graphiti ([arXiv:2501.13956](https://arxiv.org/abs/2501.13956)) — so the comparison is against numbers their team chose to stand behind.

**Full 500-question set. All six question types. Nothing sampled.**

| | overall | multi-session | temporal | knowledge-update |
| :--- | ---: | ---: | ---: | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **94.0%** | **90.2%** | **96.2%** | **94.9%** |
| Zep/Graphiti · gpt-4o | 71.2% | 57.9% | 62.4% | 83.3% |
| Zep/Graphiti · gpt-4o-mini | 63.8% | 40.6% | 36.5% | 76.9% |
| Full-context baseline · gpt-4o | 60.2% | 44.3% | 45.1% | 78.2% |

`gemini-3.6-flash` is a small, cheap, fast model — the gpt-4o-mini tier. It beats Zep's **gpt-4o** configuration on **every one of the six categories** and by **22.8 points overall**, and the full-context gpt-4o baseline by 33.8.

The margin is widest exactly where a bi-temporal graph with supersession is supposed to earn its keep. **Temporal-reasoning: 96.2% against 62.4%.** **Multi-session: 90.2% against 57.9%** — questions whose answer is scattered across separate conversations, the category Graphiti scores lowest on. **Knowledge-update: 94.9% against 83.3%** — telling a fact that changed from the fact it replaced.

All of it on a laptop against local PostgreSQL. No separate memory service, no graph engine to operate.

Configuration behind that row: `gemini-3.6-flash` for extraction and synthesis, `gemini-embedding-001` at 1536 dimensions, RRF across the three retrieval channels, answers graded by a three-model majority panel, two repeats per question.

The same benchmark was also run twice through the harness behind this project's earlier published figure — single answer per question, panel of MiniMax-M2.7, gpt-oss-120b and DeepSeek-V3.2. It gives **81.1%** with `gemini-3.6-flash` and **80.4%** with `gemini-3.7-flash`, both ahead of Graphiti's 71.2%, with temporal-reasoning at 93.9% and 90.2%. That harness reads three to five points cooler across the board; the gap is the panel and the repeats, and it is stable across both models. All three runs are in `evaluation/longmemeval/`.

**Three qualifications, stated because you would find them anyway.** Zep judge with GPT-4o where this uses a three-model majority panel. The model comparison is uncontrolled in a direction that cannot be signed: their gpt-4o was the frontier tier of its generation, the flash models are the cheap tier of theirs, and roughly two years separate the two — a newer small model beating an older frontier one is routine, so no claim is made about which side the model gap favours. And one question of 500 is excluded, a session neither extraction prompt could turn into triples; the harness refuses to call a run reportable while that count is nonzero.

Everything needed to reproduce this ships in the repo: the harness, the frozen configuration, the judge panel, and every failing case.

### ECT-QA: earnings calls across sixteen quarters

Chat memory is the forgiving register. [ECT-QA](https://arxiv.org/abs/2510.13590) is the adversarial one — earnings call transcripts where the same financial metrics are restated every quarter and only the period separates them. Scored element-wise under the protocol ECT-QA's authors use (full breakdown and ablations [below](#earnings-calls-the-adversarial-benchmark-and-how-to-score-it)):

| ECT-QA, element-wise | Correct | Refusal | Incorrect |
| :--- | ---: | ---: | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **0.807** | 0.049 | 0.144 |
| TG-RAG *(published)* | 0.599 | — | — |
| LightRAG *(published)* | 0.406 | — | — |
| GraphRAG *(published)* | 0.405 | — | — |

A second judge from a different model family scores the same answers at **0.805**. *Same qualifications as LongMemEval apply, plus two specific to this comparison: their judge model is not available on our router, and their verbatim rubric is truncated in the public HTML so ours reproduces their described categories rather than their text; their figures are on their corpus slice while ours is 78 questions over 6 companies.*

### LoCoMo: full 10-conversation benchmark (`1,986` QAs)

Across all 10 conversations (`272` sessions, all `1,986` official questions across all 5 categories, nothing sampled), evaluated on `google/gemini-3.6-flash` + `gemini-embedding-001` with an independent 3-model majority judge panel (`deepseek-v4.1-flash-1017` `99.0%`, `qwen3.8-flash` `99.0%`, `openai/gpt-oss-120b` `96.6%` agreement; Gemini excluded from its own jury), multi-step `agentic_query()` (`1.94` avg steps) reaches **91.4% All-5** (**90.2% Cat 1 to 4**):

| System / Slice | N | Overall (All 5) | Cat 1 to 4 (Mem0 slice) | Single-Hop | Temporal | Multi-Hop | Adversarial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **post-graph-rag (`agentic_query`)** · `gemini-3.6-flash` (all 10 convs, 272 sessions) | **1,986** | **91.4%** | **90.2%** | **95.6%** | **87.5%** | **83.7%** | **95.5%** |
| **post-graph-rag (single-pass)** · `gemini-3.6-flash` (Conv 0 to 7, 217 sessions) | 1,586 | 86.9% | 84.6% | 91.2% | 86.3% | 70.4% | 95.0% |
| Zep / Graphiti *(published baseline range)* | 1,540 | - | 74.0% to 79.4% | - | - | - | - |
| Letta *(published baseline)* | 1,540 | - | ~74.0% | - | - | - | - |
| Mem0 / Mem0-Graph *(published paper baselines)* | 1,540 | - | 66.9% to 68.4% | - | - | - | - |
| Standard Vector RAG *(published baseline)* | 1,540 | - | 58.0% to 61.0% | - | - | - | - |

*Open-Domain (Cat 3) on `agentic_query()` is `70.8%`. Full harness, judge votes, and checkpoints ship in `evaluation/locomo/`.*

### Decision-Theoretic Memory Stack (`v1.28` to `v1.31`): Five Audited PostgreSQL 18 Suites

All four opt-in decision-theoretic layers (`post-graph==1.24.0`, `post-graph-rag==1.31.0`) are evaluated directly on live PostgreSQL 18 + `pgvector` across real public datasets (Epinions, Ciao, Salesforce FaithEval across 10 QA benchmarks, and five Boeing SEC 10-K filings) against `LinUCB`, `TruthFinder`, `EM Dawid-Skene`, and Guha et al. (2004) in `evaluation/paper3_*.py`:

| Suite / Subsystem | Dataset & Scale | Headline Verified Results (Live PostgreSQL 18) |
| :--- | :--- | :--- |
| **Suite 1: Outcome Value Learning + EB Prior (`v1.28`/`v1.31`)** · [guide](value-learning.html) | Epinions + Ciao (`1,000` stream + `20` opposing-preference users, 0 LLM calls) | Empirical-Bayes `prior_mean` cuts general overall MAE `0.6609 -> 0.5967` (beating flat Signals `0.6084`, `p = 2.66e-5`); cuts opposing-preference late MAE by **`33.6%`** (`0.7130 -> 0.4733`, `p = 4.83e-4`) and leads Context-Contrast NDCG@5 (**`0.9032`** vs. `LinUCB` `0.8973`). Cold-start `predict_value()` median `5.43 ms`. |
| **Suite 2: Discrete Factor Graphs & Dawid-Skene BP (`v1.29`)** · [guide](pgm.html) | Salesforce FaithEval (`200` qid pairs + `80`-claim poison sweep `10%-50%`, 0 NumPy) | Jensen-Shannon distance `conflict_score` separates active contradiction from ignorance at **`AUROC = 1.0000`** (`10.45 ms`, `p = 2.82e-39`) where Shannon entropy scores `0.0000`; holds **`96.3%-100%`** accuracy (`97.5%` at `50%` poison vs. Majority `67.5%`, TruthFinder `70.0%`); tree exactness **`4.44e-16`**, linear scaling `8.37 ms` (150 vars) to **`1.15 s`** (20k vars); counterfactual clamping **`0.0`** drift across 169 persisted rows. |
| **Suite 3: Domain-Scoped Transferable Trust (`v1.30`)** · [guide](domain-trust.html) | Epinions multi-domain (`40` users, `400` cold-start Movies + `40` 2-hop `trust.txt` chains) | Cuts high-stakes cross-barrier leakage from `84.5%-100%` (Global / Guha / unconstrained embeddings at `tau = 0.65`) to **`0.0%`** with **`100.0%`** high-stakes guard catch rate, **`0/40`** 2-hop distrust sign flips (vs. `40/40` Guha `B^2`), domain-coupled PGM `R_{p,d}` (`0.000000` disjoint bleed), and **`31.1%`** miss-damping MAE cut (`p = 5.06e-6`). |
| **Suite 4: Entity Belief-Time Gating (`v1.30`)** · [guide](domain-trust.html) | Five Boeing SEC 10-K filings (`FY2006-FY2024`, 10 Q7 historical queries + 40-Q audit) | Point-in-time `entities_data` reconstruction eliminates entity belief-time leakage completely (**`10/10 -> 0/10`** leaking queries, `14/80 -> 0/80` slots, Fisher `p = 1.08e-5`), with **`0`** extra history DB calls on standard `as_believed_at=None` queries and `+9.12 ms` p50 on gated audits. |
| **Suite 5: Bayesian Decision Layer & EVPI/VoI (`v1.31`)** · [guide](decision.html) | Dual-scale FaithEval (`qwen3-8b` + `gemini-3.6-flash`) + 30-claim EVPI budget curve | Stateful multi-session accuracy jumps `42.5% -> 87.5%` (`qwen3-8b`, `p = 5.06e-5`) and `47.5% -> 95.0%` (`gemini-3.6-flash`, `p = 2.89e-5`) with **`0.0%`** catastrophic errors on both scales; exact truncated-normal EVPI raises 30-claim net utility to **`+6.649`** (**`100%`** high-stakes coverage at `k = 10`) vs. `+2.563` (`0%`) for Shannon entropy. |

---
## What you can build with it

The temporal model is not a feature looking for a use case. These are the shapes it exists for:

**Agent memory that does not contradict itself.** An assistant that has talked to a user for six months has been told the same thing several ways, and the later telling usually wins. post-graph-rag closes the earlier assertion instead of retrieving both — which is why multi-session is its strongest category rather than its weakest.

**Anything with an as-of question.** Employment histories, org charts, contracts, policy versions, case law, pricing. "Who owned this in March?" and "what did we believe in March?" are different questions, and both are answerable because every relation carries validity time *and* belief time.

**Financial and regulatory corpora.** Sixteen quarters of earnings calls restate the same metrics with different values. Without a date on every fact, a figure is indistinguishable from fifteen others. With one, the quarter *is* the key.

**Anywhere the graph must live beside your data.** One PostgreSQL instance means a transaction can span your graph and your application tables — something no external graph engine can offer, at any price.

```python
from post_graph_rag import GraphRAG, RAGConfig, DocumentMetadata

rag = GraphRAG(RAGConfig(realm="my_app", schema_per_realm=True))
await rag.initialize()

await rag.index_document(text, metadata=DocumentMetadata(
    source="/corpus/2024-q1.txt", document="2024-q1"))

answer = await rag.query("What changed since last quarter?")
```

`createdb`, `CREATE EXTENSION vector`, `pip install post-graph-rag`. That is the whole dependency list — plus any OpenAI-compatible endpoint, including a local one. Don't run PostgreSQL locally? See the [60-second Neon & Supabase quickstart](https://github.com/crajah/post-graph-rag/blob/main/examples/00_neon_supabase_quickstart.md).

### Use in Claude, Gemini CLI, Cursor & MCP (`post-graph-rag-mcp` `v0.5.0`, 31 tools)

[`post-graph-rag-mcp`](mcp.html) (`v0.5.0`, 31 tools) packages the full engine (bi-temporal memory, entity belief-time gating, Continuous-Time Signals, Semantic Concepts, Self-Auditing Ontology, Provenance, Tombstoning, Empirical-Bayes Value Learning, PGM, Domain-Scoped Transferable Trust, and Bayesian Decision / EVPI) as a Model Context Protocol server (`stdio` and Streamable HTTP) with local ONNX embeddings (`fastembed`) and an optional embedded PostgreSQL 16 + `pgvector` bundle (`[embedded,local-embed]` on Python 3.12), requiring zero external services and zero sidecar LLM API keys on the interactive path:

```bash
# Claude Code (zero-config embedded Postgres + local embeddings)
claude mcp add post-graph-rag -- uvx --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp

# Gemini CLI (zero-config embedded Postgres + local embeddings)
gemini mcp add post-graph-rag uvx -- --python 3.12 --from "post-graph-rag-mcp[embedded,local-embed]" post-graph-rag-mcp
```

For **Claude Desktop**, **Cursor**, **Windsurf**, **VS Code** (`.vscode/mcp.json`), **Codex CLI**, external PostgreSQL / Neon / Supabase, shared Docker Compose HTTP deployment, and a full reference of all **31 MCP tools** (Core Memory, Concepts, Ontology, Signals, Value Learning, Probabilistic Graph Model, Domain-Scoped Transferable Trust, and Bayesian Decision / EVPI), **6 resources**, and **3 prompts**, see the **[MCP & AI Client Guide](mcp.html)**.

---

## Where the status quo sits

Two open-source systems define the current landscape.

**Microsoft GraphRAG** introduced the pattern most implementations now follow: LLM-driven entity and relation extraction, hierarchical community detection over the entity graph, and per-community summaries that answer corpus-level questions. Its indexing pipeline writes Parquet tables; vector stores are pluggable via a factory pattern, but the graph itself is not — there is no graph-storage seam to swap out.

**LightRAG** is the lighter, faster descendant. It introduced dual-level retrieval (low-level entity keywords, high-level thematic keywords) and, importantly, a genuine four-way storage abstraction: KV, vector, graph and document-status, each pluggable, with PostgreSQL, Neo4j, Milvus and others available as backends.

Both are good systems. Three structural gaps recur across them and across most Graph RAG code in the wild.

**Storage fragmentation.** Your graph, your embeddings and your application data live in different systems with different consistency models. A failed write can leave the graph and the vectors describing different worlds, and nothing detects it.

**Edge labels that cannot be queried.** LLM-extracted relation labels are free text. Measured on a real corpus, LightRAG produced 460 distinct edge keywords across 421 relations — *more than one label per edge on average* — with entries like "social contact" and "claimed influence". These describe an edge in prose. They do not support `WHERE relation_type = 'worked_with'`.

**No temporal model.** Relations are timeless assertions. Neither system carries validity intervals or any notion of one assertion superseding another. LightRAG does support document deletion and re-indexing (`adelete_by_doc_id`, `adelete_by_entity`), so corpora can be updated — but an updated corpus still yields a graph in which contradictory facts coexist as equals.

The architectural bet here is that PostgreSQL already solves the first problem, and that the other two are tractable given a transactional substrate.

---

## The single-datastore argument

pgvector provides HNSW approximate nearest-neighbour search. PostgreSQL provides transactions, foreign keys, JSONB and mature operational tooling. A property graph is two tables — vertices and edges — with a JSONB payload column.

Putting all three in one database buys you a single consistency model, one backup, one connection pool, and the ability to write a graph vertex and its embedding in the same transaction. The underlying storage layer, **[post-graph](https://github.com/crajah/post-graph)**, adds schema-per-tenant realms, sub-tenant "spaces", shadow audit tables recording every mutation with old and new row images, and append-only history tables — it is a graph database on PostgreSQL in its own right, written up separately in *[Introducing post-graph](https://crajah.github.io/post-graph/)*.

The cost is that you inherit PostgreSQL's write semantics, which turns out to matter for concurrency. More on that below.

A minimal end-to-end example — index a document, then ask a question that requires the graph:

```python
from post_graph_rag import GraphRAG, RAGConfig, DocumentMetadata, QueryParam

rag = GraphRAG(RAGConfig(
    model="gemini-3.6-flash",
    embedding_model="gemini-embedding-001",
    embedding_dim=1536,
    realm="research_kb",
    schema_per_realm=True,
))
await rag.initialize()
await rag.index_text(text, metadata=DocumentMetadata(document="babbage.txt"))

res = await rag.query("Who built the Analytical Engine?",
                      param=QueryParam(mode="mix", top_k=5))

print(res["answer"])                    # synthesised, with inline citations
print(res["retrieved_graph_triples"])   # the edges that supported it
```

`index_text` chunks with overlap, extracts entities and relations, embeds everything, applies supersession rules, and writes vertices and edges. `query` fuses three retrieval channels via Reciprocal Rank Fusion (RRF) — entity-seeded multi-hop traversal (default `max_hops=2`), direct relation-embedding search, and PostgreSQL `tsvector` full-text search — combines them with supporting chunks, renders each relation's validity interval, and synthesises an answer. The rest of this article is about why each of those steps is harder than it looks.

---

## Entity resolution: the difference between a graph and a list

This is the single highest-leverage component, and the hardest to verify from the outside.

A naive extraction pipeline creates a vertex per mention. The consequence is subtle: everything still works, queries still return results, and the graph is quietly useless for its intended purpose. "Charles Babbage" extracted from document A and "Charles Babbage" extracted from document B become two disconnected vertices. Cross-document traversal — the entire justification for building a graph — cannot happen.

The first fix is resolution by canonical name within a `(realm, space)` scope, enforced by a unique index on `lower(payload->>'name')`. That handles exact repeats.

It does not handle real prose, where the same entity appears as `Babbage`, `Mr. Babbage`, `Charles Babbage` and `he`. So extraction is additionally asked to return **aliases** — every other surface form it observed:

```
Charles Babbage   aliases: ["Babbage", "Mr. Babbage"]
Ada Lovelace      aliases: ["Ada", "Ada Byron", "Augusta Ada King",
                            "Countess of Lovelace", "Lovelace"]
```

Resolution then tries canonical name first, then alias lookup against a JSONB array. Two policy decisions matter:

**The fuller name wins.** If `Babbage` is indexed before `Charles Babbage`, the vertex is promoted and the shorter form demoted to an alias. Order of ingestion does not determine the canonical name.

**A placeholder never overwrites specificity.** Triple endpoints that extraction did not return as full entities are created as bare `Concept` stubs. Without a guard, a stub silently degrades a properly typed entity recorded earlier.

Measured effect on a four-article corpus: standalone short-form vertices (`Babbage`, `Lovelace`, `Ada`, `Countess of Lovelace`) went from 6 to 0, and entities carrying aliases rose from 47 to 268 depending on the model.

Two categories of non-entity are rejected outright. **Pronominal references** — `he`, `his father`, `the company` — cannot resolve to a stable vertex; `his father` appeared as a real vertex in two documents before this was added. **Bare conjunctions** — `Ada Lovelace and Charles Babbage` — are two entities and a relation, not one entity.

A rule considered and deliberately made opt-in: rejecting possessive phrases like `Babbage's father`. On real prose the same pattern also catches `Ampère's force law` and `Menabrea's paper`, which are legitimately named things. Roughly half its hits were false positives, so it ships off by default.

---

## Predicate vocabularies: making edges queryable

Ask an LLM for relations and you get expressive, unusable variety. On one corpus, extraction produced **395 distinct predicates across 705 relations** — 74% used exactly once. Every edge is nearly unique. You can read that graph; you cannot query it.

Three mechanisms address this in layers.

**Normalisation.** Case, separators and leading tense auxiliaries are stripped, so `was_appointed_knight_of` and `appointed_knight_of` collapse to one predicate rather than two.

**A controlled vocabulary.** Supplying a preferred predicate list steers the model at extraction time and snaps morphological variants afterwards.

**An explicit synonym map** for wordings that differ genuinely rather than morphologically.

```python
RAGConfig(
    predicate_vocabulary=["created", "designed", "built", "worked_with",
                          "influenced", "studied_under", "member_of"],
    predicate_aliases={"collaborated_with": "worked_with",
                       "developed": "created"},
)
```

Measured on the same corpus: **395 → 44 distinct predicates across 417 relations, with 94% vocabulary adherence**, and a distribution with a genuine head — `located_in`(38), `worked_with`(36), `studied`(34). Before, the most common predicate appeared 6 times.

One subtlety worth stating because it is a trap: **the alias map must never collapse an inverse onto its converse.** Mapping `educated_by` onto `taught` reverses edge direction and manufactures false facts. Inverses get their own canonical predicate (`studied_under`), which limits how aggressively any vocabulary can compress.

A long tail of single-use predicates survives by design. `funded`, `lived_at`, `co_authored` are genuinely distinct relations that a 35-term vocabulary does not cover. Forcing them onto vocabulary terms would destroy information.

---

## Extraction quality: four smaller interventions

**Gleaning.** Single-pass extraction under-recalls on dense text. A follow-up prompt listing what was already found and asking only for what was missed raised relation counts roughly 40%. This mirrors GraphRAG's approach and costs one additional LLM call per chunk.

**Document context.** Each chunk is extracted with the document title, source and the canonical entity names discovered so far. Without it, every chunk after the first is extracted blind and its pronouns become junk vertices — this is where `his father` came from.

**Negation as a flag, not a predicate.** Models will happily emit `did_not_have_relationship_with` as a predicate. Traversal then treats a denial as a connection, and synthesis reads it as an assertion. Extraction instead uses the positive predicate with `negated: true`, and retrieval renders it explicitly as `NOT`.

**Relation provenance.** Each relation records the chunks that asserted it, and `weight` counts *distinct contributors* rather than write count. Without this, re-indexing a document three times produced `weight: 3` — making a single source look independently corroborated, which then fed ranking.

---

## Community summarisation

Some questions have no answer in any passage. "What are the main themes across this corpus?" is a property of the whole graph.

Following GraphRAG, the entity graph is clustered and each cluster summarised by an LLM. The implementation detail that matters here: **each report is stored as a vertex with its own embedding**, and membership edges link it back to its constituent entities. Global retrieval therefore finds themes by vector similarity rather than by enumerating relations, and every theme is traceable to the subgraph that produced it.

```python
await rag.build_communities()
res = await rag.query("What are the main themes?",
                      param=QueryParam(mode="global"))
```

**Clustering algorithm dominates output quality.** Measured on the same 428-entity graph:

| Detector | Largest community | Share of graph |
| :--- | ---: | ---: |
| Label propagation | 150 entities | 35% |
| Leiden, resolution 1.0 | 93 entities | 21% |
| Leiden, resolution 2.0 | 74 entities | **17%** |

A community holding a third of the graph is not a theme; its summary is a summary of everything. Leiden therefore ships as a core dependency, with a deterministic label-propagation fallback for platforms where the native `igraph` build is unavailable. Determinism is load-bearing — a randomised partition produces a different graph on every indexing run.

**Ranking reports needs care.** Ranking purely by embedding distance answers "what are the main themes?" from a niche corner of the graph, because a narrow cluster's summary sits closer to a short, broad query precisely *because* it covers less ground. Ranking now blends similarity with the report's self-assessed importance and log-scaled size.

Those signals are combined on absolute scales rather than min-max normalised across candidates. Normalising is the tempting choice and it misranks: over a handful of candidates, min-max stretches a 0.04 cosine gap into the full range, so a negligible similarity edge dominates everything else. Absolute scales — `1 − distance`, `rating / 10`, `log1p(size)` — keep a decisive similarity margin decisive and a trivial one trivial.

---

## Concurrency, and what must not be parallel

Indexing was initially 6.4× slower than LightRAG on identical input because chunks were processed strictly sequentially. Indexing is almost entirely network-bound, so this was pure waste.

Each chunk now splits into a **prepare** phase — extraction, gleaning, embeddings, touching no database state — and a **write** phase. Prepare runs concurrently in bounded batches; writes are applied in order.

The serialisation is deliberate and worth dwelling on, because it is the cost of the transactional substrate. Entity resolution is a read-modify-write against a uniqueness index: read the existing entity, merge aliases and descriptions, write back. Concurrent writers race and can split entities that should have merged — reintroducing exactly the defect the resolution logic exists to prevent. Since writes cost microseconds against local PostgreSQL while LLM calls cost seconds, serialising them is nearly free.

Coreference context is threaded at **batch granularity**: a chunk sees entities discovered by all earlier batches, but not by its batch-mates. Full per-chunk threading is inherently sequential; this is an explicit trade, recoverable by setting concurrency to 1.

Result: **12.7 minutes → 3.7 minutes** on the same corpus, producing an equivalent graph (523 vs 488 entities, 671 vs 705 relations, 24 vs 26 orphans).

---

## Temporal evolution

Corpora change. Documents get revised. Later documents supersede earlier claims. Two characters are allies in one book and enemies in the next.

**Re-indexing.** Documents carry a stable key (combining `source` and `document`) and each chunk a content hash. Re-indexing skips unchanged content, replaces changed content, and deletes removed documents — rather than appending a second copy, which previously duplicated chunks and inflated relation weight.

**Dormancy.** Entities orphaned by a deleted document are marked `dormant_since` rather than deleted, excluded from retrieval and community rebuilds, and revived if a later document mentions them. Deleting them would discard exactly the history the audit trail exists to preserve.

**Supersession.** Three deterministic write-time mechanisms close earlier edges from document order alone, without asking the extractor for dates:

```python
RAGConfig(
    # Mutually exclusive predicates between the same (subject, object) pair
    exclusive_predicate_groups=[{"friend_of", "enemy_of", "rival_of"}],
    # Single-valued predicates per subject: a new object closes the prior one (1.20.0)
    functional_predicates={"uses_auth", "cfo_of", "lives_in"},
)
```

- **Exclusive predicate groups** close an earlier edge between the same `(subject, object)` pair when a conflicting predicate arrives (`friend_of` → `enemy_of`).
- **Functional predicates** (`1.20.0`) close any active positive edge sharing `(subject, predicate)` when a new object arrives (`AuthService uses_auth Clerk` → `AuthService uses_auth BetterAuth`), without needing to enumerate pairwise opposites.
- **Polarity flips & belief epochs** (`1.20.0`): flipping a relation's polarity (`negated=False` → `negated=True`) closes the prior edge, and reverting a prior choice (`Clerk → BetterAuth → Clerk`) creates a fresh belief epoch rather than mutating the closed edge — keeping historical `as_believed_at` audit queries exact.

The superseded edge is hidden from retrieval by default and recoverable with `include_superseded=True`. The design choice that matters: **this resolves from document order, not from extracted dates.** Asking a model to reliably state when a relationship began is asking for precisely the thing models do least reliably — see the next section.

Tested on a genuinely temporal corpus: the d'Artagnan trilogy, three novels following the same characters across roughly forty years, indexed in publication order. From 350 chunks producing 1,377 entities and 3,976 relations, **13 relationships were closed by a later assertion** — among them an `ally_of` edge between d'Artagnan and Aramis, closed once a later volume recasts them as opponents, and Rochefort's `friend_of` link to the Cardinal, closed as his allegiance shifts.

Two findings worth carrying over to your own corpus. First, this worked with **no dates whatsoever** from the extractor on those pairs; publication order alone was sufficient — which is precisely why the design does not depend on models extracting dates. Second, density matters more than volume: an earlier run over the same novels sampled at roughly 5% fired zero times, because no entity pair was described twice. Supersession has nothing to act on until a relationship is mentioned more than once.

**Bi-temporal queries and bidirectional walks:**

```python
QueryParam(as_of="1825")                                # valid time: what held in 1825
QueryParam(as_believed_at="2026-03-01T00:00:00+00:00")  # belief time: what the graph knew then
QueryParam(direction="both")                            # walk inbound and outbound edges (1.20.0)
```

The critical semantic: a relation with **no** stated period matches every `as_of` date. Silence about when a fact held means it held throughout — so a corpus that never mentions dates is entirely unaffected by as-of filtering. On a 701-relation corpus, 685 relations carried no stated period and `as_of` filtering correctly left them all in place.

---

## Multi-hop retrieval, and why depth is dangerous without ordering

One hop answers *what is said about X*. It cannot answer *how did X come to cause Y*, because the edges that carry that chain sit between X's neighbours and are never adjacent to X at all.

```python
RAGConfig(max_hops=2)                  # default since 1.4.0
QueryParam(max_hops=3)                 # per query
```

The filters travel *into* the walk rather than being applied to its result — `relation_types`, `as_of`, superseded-edge exclusion and space scoping all constrain every step. That distinction is not cosmetic. Filtering afterwards still lets a path travel *through* a closed or out-of-period edge to reach something that then presents as current context; the offending edge disappears from the output while the conclusion it enabled remains. Constraining each step means those paths are never walked.

Measured on the Boeing filings — relations retrieved per question, and how many mention a term from the question:

| Question | 1 hop | 2 hops | 3 hops |
| :--- | ---: | ---: | ---: |
| Deferred production costs arc | 7 (100% on-topic) | 30 (47%) | 202 (10%) |
| **What turned cash flow negative** | 13 (77%) | 20 (60%) | 59 (39%) |
| 737 ↔ cash flow over time | 32 (91%) | 125 (48%) | 435 (23%) |
| FAA role across filings | 31 (74%) | 73 (52%) | 307 (18%) |

**Precision collapses while absolute signal rises.** Three hops reaches three times as many on-topic relations and ten times as much noise. Recall alone is therefore the wrong thing to optimise — reaching more relations is trivial, reaching more *relevant* ones is the claim, which is why the table reports both.

**Depth pays exactly where the question is a chain.** *What caused Boeing's cash flow to turn negative* is the one question a single hop could not answer; it returned "the documents do not contain a direct statement specifically addressing" it. At three hops the same query answers directly, connecting the $11.3bn revenue decline, the January 2024 grounding of the 737-9 and the fixed-price development charges into one causal account. The other three questions answered at every depth.

**Ordering is what makes depth safe, and the intuitive choice does not survive it.** Ranking newest-asserted-first is right at one hop and misleading beyond it: assertion time across a corpus is close to arbitrary, so a three-hop edge that happened to be indexed last would displace an adjacent one the moment the relation token budget truncated. Ranking nearest-hop first, and only then newest-first within a hop, fixes it. The effect is visible in the results — two and three hops frequently synthesise *identical* answers, because the budget keeps the same nearest relations either way. Depth costs more; it no longer degrades.

Fan-out is the risk being managed here. Three hops from one well-connected Boeing entity reaches **over 25,000 edges**, which is noise rather than context, so `max_relation_edges` caps what any single matched entity may contribute.

The default is 2. Questions about a single entity are better served by 1, where precision is highest and the walk is cheapest.

---

## Retrieving relations by embedding, not only by traversal

Everything above ranks relations that traversal already reached. That framing hides an assumption worth testing: that the relations worth having are reachable from a matched entity at all.

They are not always. A relation whose endpoints are named generically — a charge, a programme, a line item that the filing never christens — sits in the graph and is never walked to, because nothing in the question matches its endpoints. No hop budget reaches it and no ranking recovers it.

That distinction is testable, so it was tested. Re-ranking the entire multi-hop candidate set by direct query similarity — a strictly better ranker over the same candidates — moved the on-topic share of retrieved relations from **67.8% to 67.5%**. Nothing. The bottleneck was never the ordering.

Generating candidates a second way is what pays. Relations carry their own embeddings, so they can be searched directly rather than walked to:

```python
RAGConfig(embed_relations=True,        # default since 1.5.0
          relation_seed_quota=0.5)     # share of slots for the similarity channel
```

| On-topic share of relations reaching the prompt | quota 0.0 | 0.5 | 1.0 |
| :--- | ---: | ---: | ---: |
| gpt-oss-120b | 49% | **69%** | 73% |
| MiniMax-M2.7 | 66% | **88%** | 98% |

Quota 0.0 is traversal alone, the behaviour before this change; 0.5 is the shipped default, in bold; 1.0 gives the similarity channel first claim on every slot.

The two channels are interleaved to a quota rather than pooled and ranked together, and that is not a stylistic choice. Pooling both candidate sets and sorting by a single similarity score does not split the difference — it hands *every* slot to the relation channel, because that channel is ranked by the very quantity being sorted on. Measured: a pooled ranking reproduced the relation channel's output exactly, on all four questions.

### Measuring the quota through the shipped path

Setting that quota needed a number, and where the number is measured decides whether it means anything.

Scoring retrieved relations by keyword overlap with the question rewards topical resemblance — which is precisely what embedding similarity maximises. The metric was therefore rewarding the channel under test. It ranked quota 1.0 above 0.5 on both models, and it would have said so regardless.

The tie-break was a blind comparison on answers instead: generate an answer at each setting through the shipped query path, then have judge models pick the better one. Three controls, each of which earned its place:

- **Blind.** The judge sees the question and two answers labelled A and B, and is told nothing about how either was retrieved.
- **No self-grading.** No judge model grades prose its own model wrote.
- **Order-swapped.** Every pair is graded twice with the labels swapped. A win counts only if the judge picks the same answer both ways.

That third control removed **18 of 50 judgements**, more than a third — 7 of 20 on one graph and 11 of 30 on the other — including a stretch where one judge answered "A" to everything put in front of it. A single-pass evaluation would have counted every one of those as a result.

What survived did not crown a winner. The two graphs pointed opposite ways overall. Split by question shape, they agree:

| Question shape | quota 0.5 | quota 1.0 |
| :--- | ---: | ---: |
| Entity — *what role did the FAA play* | **8** | 4 |
| Thematic — *what caused cash flow to turn negative* | **7** | 4 |
| Chain — *how did regulatory action translate into financial consequences* | 2 | **6** |

Traversal-weighted retrieval leads where the question names its subject or a theme. Similarity-weighted retrieval leads on chain questions, and led 5–0 on the weaker of the two graphs — traversal to depth accumulates noise faster when extraction is poorer, so the slots are better spent elsewhere.

The judges' written reasons explain why no single setting wins. Both directions are argued on identical grounds — concrete figures present, extraneous material absent — with 0.5 praised for "detailing concrete earnings charges and programs ($3.5B for 777X, $580M for 767)" in one comparison and 1.0 praised for "citing concrete examples like the $148 million Spirit litigation charge" in another. The criterion is stable; which setting satisfies it depends on the graph.

So it ships as a documented knob defaulting to 0.5, with the harness that produced this table in the repository. Turning the channel on at all is the unambiguous win — the 49%→73% and 66%→98% columns are not close. Where exactly to set the dial is a property of your corpus, and it is measurable in an afternoon.

---

## LongMemEval: the full benchmark, against Zep's published numbers

The mechanisms above are the design. This is the part that tests it against someone else's data, scored by someone else's method, on the benchmark Zep publish for Graphiti — the fairest available comparison for a temporally-aware graph.

On the full 500-question oracle set, all six question types, post-graph-rag with `gemini-3.6-flash` scores **94.0%**. Zep report **71.2%** with gpt-4o and **63.8%** with gpt-4o-mini; their full-context gpt-4o baseline is 60.2%.

| question type | n | post-graph-rag (flash) | Zep (gpt-4o) | Zep (gpt-4o-mini) |
| :--- | ---: | ---: | ---: | ---: |
| single-session-user | 70 | **95.7%** | 92.9% | 81.4% |
| single-session-assistant | 55 | **100.0%** | 80.4% | 81.8% |
| knowledge-update | 78 | **94.9%** | 83.3% | 76.9% |
| **multi-session** | 133 | **90.2%** | 57.9% | 40.6% |
| **temporal-reasoning** | 133 | **96.2%** | 62.4% | 36.5% |
| single-session-preference | 30 | **83.3%** | 56.7% | 30.0% |
| **overall** | 499 | **94.0%** | 71.2% | 63.8% |

A flash-class model beats the strongest published Graphiti configuration on **all six categories** and by 22.8 points overall. The two widest margins are the two that a temporal graph exists to serve: **temporal-reasoning +33.8** and **multi-session +32.3**.

These figures replace the 85.8% reported earlier, and the difference is worth being plain about: context assembly was discarding passages the retriever had already found, so the engine was answering with evidence it never saw. Every model gained five to nine points once that was fixed — `gemini-3.7-flash` 84.2 → 93.5, `gpt-oss-120b` 80.0 → 89.2, `gemma-4-26b` 75.3 → 80.7 — measured on the same graphs, questions and judges.

Harness and panel move the absolute figure by three to five points and do so consistently across models. The mechanism below moves it by twelve to fifteen, under every one of the three.

The single largest contributor is [temporal grounding in the prompt](#temporal-grounding-in-the-prompt-the-single-largest-lever) — carrying each relation's validity period through to the point where the answer is written.

The comparison is not perfectly controlled, and the differences run in both directions: Zep judge with GPT-4o where this uses a three-model panel (MiniMax-M2.7, gpt-oss-120b, DeepSeek-V3.2, majority vote), and the generation models differ in both cost class and vintage — their gpt-4o against flash models two years its junior — in a direction that cannot be signed. One question of 500 is excluded — a session both extraction prompts refused to extract — and the harness marks the run non-reportable until that count is zero, so it is stated here rather than absorbed.

### Temporal grounding in the prompt: the single largest lever

Every relation carries `valid_from` and, where the prose supports it, `valid_to` — extracted from the text, normalised, promoted to generated columns and indexed. Carrying those dates through to the prompt is what turns that stored structure into answers:

```
- (me) --[joined (weight=2)]--> (Book Lovers Unite) [from 2023-05-10]: joined the group
```

The questions this serves are the ones whose answer *is* an ordering or an interval — which of two things came first, how long between them. Both endpoints can sit in the graph, correctly dated, and stay unusable unless the dates are in front of the model at the moment it answers.

Ablated paired over all 500 instances — one graph per instance, indexed once, four answering models reading it, this the only difference between arms:

| question type | n | before | after | delta | better | worse |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **temporal-reasoning** | 133 | 0.496 | **0.881** | **+38.4** | 69 | 9 |
| **knowledge-update** | 78 | 0.663 | **0.827** | **+16.3** | 30 | 7 |
| single-session-preference | 30 | 0.567 | 0.633 | +6.7 | 6 | 2 |
| multi-session | 133 | 0.641 | 0.673 | +3.2 | 22 | 23 |
| single-session-user | 70 | 0.939 | 0.961 | +2.1 | 3 | 2 |
| single-session-assistant | 55 | 0.868 | 0.877 | +0.9 | 2 | 2 |
| **overall (mean of 4 readers)** | 499 | 0.668 | **0.813** | **+14.5** | | |

The single-session categories barely move. That is the check that matters: a general uplift from more verbose context would have lifted those too, and multi-session's 22-better-against-23-worse is visibly noise. What moved is what needed dates. On `gemini-3.6-flash`, temporal-reasoning went 0.519 → 0.932 with **55 instances better and none worse**.

**This locates where temporal capability is actually won.** Two index-side candidates aimed at the same categories — contradiction detection, and broadening extraction to mundane dated actions — moved nothing. Both sought to put *more* temporal structure into the graph. The mechanism that pays sits on the read side, and by a wide margin: what a temporally-aware system needs is less about extracting more dates than about carrying the dates it has all the way through to synthesis. Worth treating the render path as part of your temporal design rather than as formatting.

The effect is specific to corpora whose dates live in metadata rather than prose. On the earnings-call benchmark below, where every transcript states its own quarter in the indexed text, the same grounding moves one or two questions — the model was never short of period information there.

### How the number was reached, and what that guards against

The configuration was frozen before the full run, after development against a 120-instance stratified sample on one seed. That discipline exists because the same code had already produced 75% on a favourable 20-instance draw — temporal-reasoning scored 81% on that sample and 52.6% on the full set, before the renderer fix above. Sampling variance at small n is not a rounding concern; it is the difference between "beats Zep" and "does not".

Development was equally instructive for what it rejected. Four candidate improvements were tested on the dev seed; two survived. An answer-side rule resolving conflicting records to the most recent statement lifted knowledge-update by twenty points and survived. Wider retrieval (`top_k` 32) survived. A refinement distinguishing updates from accumulating preferences regressed the dev score and was dropped. Query decomposition for two-event questions — mechanistically the best-motivated of the four, built as a general engine feature — cost 6.7 points on the dev seed and was dropped from the configuration while remaining in the library, off by default. A held-out seed then showed the dev results themselves swung ±15–35 points per category at 12–31 instances per type, which is why the reported figure comes from the full set and nothing smaller.

The remaining deficit is concentrated and diagnosed: knowledge-update failures retrieve both the old and the new value and present the conflict — supersession not firing at indexing when the two statements extract into different entity-pair shapes — and temporal-reasoning failures hold one endpoint of an interval with the other never extracted with a resolvable date. Both point at indexing, not prompting.

Both indexing-side fixes were subsequently built and dev-tested, and neither survived — but the failure taught something worth more than either fix. Enabling LLM contradiction detection and broadening extraction to mundane dated actions are unrelated changes, yet they produced near-identical category swings: knowledge-update down 16–21 points, preference up 18, in both. That is not two features failing the same way; it is re-indexing itself reshuffling categories by more than any effect being hunted, on a benchmark where each instance's graph is rebuilt per run. The paired-ablation principle above — re-indexing per arm measures the extractor, not the feature — applies to its own follow-up work: indexing-side changes cannot be evaluated at 120 instances, and the honest cost of testing one is repeats per configuration or the full set per candidate. Both candidates were index-side. The category they targeted turned out to be won on the read side instead, by temporal grounding in the prompt: temporal-reasoning 0.496 → 0.881 and knowledge-update 0.663 → 0.827, measured paired against the same graphs. The re-index noise described above is real regardless, and it remains the reason index-side changes are expensive to evaluate honestly.

### Three features adapted from Graphiti

Three retrieval features are adapted from Graphiti's design, all shipping off by default: **MMR** diversification of the merged candidates, **node-distance reranking**, and **LLM contradiction detection** to complement the declarative supersession above. Measured paired on a 20-instance slice — each instance indexed once, every variant answering from that identical graph:

| | accuracy | delta |
| :--- | ---: | ---: |
| baseline | 60% | — |
| MMR | 65% | +5 |
| **node distance** | **70%** | **+10** |

Contradiction detection changes what is written rather than what is read, so it gets its own re-indexed baseline: 75% against 70%. These ablations are relative comparisons on a small paired sample; the absolute numbers are not comparable to the full-benchmark table above.

### Pairing is what makes those numbers mean anything

Measured the obvious way, with a fresh index per variant, node-distance reranking scored −5. The same code scores +10 once every variant reads the same graph. The repeats explain it: they agreed in 80 of 80 cells, so with the graph held fixed the system is deterministic, and all the movement lives in extraction. A run that re-indexes per arm is measuring the extractor rather than the feature.

The same baseline has scored 75%, 70% and 60% on identical code and identical instances, purely from re-indexing. At 20 instances, effects of this size are promising rather than established — the sign test on node distance gives p = 0.31, and separating them cleanly needs 100–200 instances. All three point the same way, and each addresses a specific gap: MMR because RRF fuses three channels that correlate and a restatement costs a slot at top_k of eight; node distance because the relation-embedding and lexical channels report `hops=1` for everything, never having walked; and optional LLM contradiction detection for open-ended semantic conflicts outside declarative rules (note that single-valued subject updates such as "lives in Paris" becoming "lives in Berlin" are now handled deterministically with zero LLM calls via `functional_predicates` as of `1.20.0`).

---

## Evaluation against LightRAG

LongMemEval measures answers. This measures the graph underneath them — density, resolution, and whether contradictions can be expressed at all — against the closest comparable library, on three corpora deliberately different in register: four Wikipedia articles (~66k chars), the d'Artagnan trilogy (~645k chars of 19th-century narrative prose), and five Boeing 10-K filings (~587k chars of financial disclosure). Same model (MiniMax-M2.7), same embedding model, same gleaning depth, equivalent chunk sizing, and — for the trilogy — the two libraries run **sequentially** so neither contends for the LLM endpoint.

Register turns out to matter more than corpus size — it shifts the speed gap, the density gap and the extraction failure modes, and each corpus below is chosen to show a different one.

### Encyclopedic prose

| | post-graph-rag | LightRAG 1.5.6 |
| :--- | ---: | ---: |
| Characters indexed | 66,345 | 75,751 |
| Indexing time | 3.7 min | **2.0 min** |
| Entities per 10k chars | **78.8** | 59.4 |
| Relations per 10k chars | **101.1** | 55.6 |
| Distinct edge labels | **380** | 460 |
| Labels ÷ relations | **57%** | 109% |
| Query latency (mix / global) | **8.2s / 3.1s** | 10.1s / 6.1s |

LightRAG indexes roughly 2× faster. It parallelises across documents as well as chunks, and its in-process graph store has no transactional constraint to honour — a real advantage of that design, not an accident.

post-graph-rag produces a denser graph: 33% more entities and 82% more relations per unit of text.

### Narrative prose, where facts change

The trilogy is the harder and more interesting corpus: three novels, ~645k characters, the same characters across forty years, with alliances that genuinely reverse.

| | post-graph-rag | LightRAG 1.5.6 |
| :--- | ---: | ---: |
| Indexing time | 33.2 min | **24.3 min** |
| Entities | **1,377** | 1,246 |
| Relations | **3,976** | 1,447 |
| Relations per entity | **2.9** | 1.2 |
| Distinct edge labels | 2,287 | 1,923 |
| Labels ÷ relations | **58%** | 133% |
| Entities carrying aliases | **729** | not modelled |
| **Relationships superseded** | **13** | **0** — unsupported |

Three things change on this register.

**The speed gap narrows**, from 2.1× to 1.37×. Long prose has fewer of the short, easily-parallelised documents that favour LightRAG's across-document concurrency.

**The density gap widens sharply**: 2.9 relations per entity against 1.2. Gleaning earns more on narrative text, where relationships are stated obliquely across paragraphs rather than declared outright.

**Edge labelling degrades further for free-text keywords.** LightRAG reaches **133%** — more than one unique label per relation, meaning on average *every edge carries its own label*. Novelistic phrasing is more varied than encyclopedic phrasing, so the distance between free text and normalised predicates grows exactly where you would least want it to.

And the row that has no counterpart: **13 relationships closed by a later book**, against a system with no way to express supersession at all. LightRAG's 1,447 relations contain the same contradictions, all sitting as equally current facts.

**Two methodological notes.** LightRAG's first Wikipedia run failed 3 of 4 documents on provider credit exhaustion and produced 113 entities in 34 seconds — which would have supported a "22× faster" claim from an entirely broken run. Its first trilogy run died the same way. Both completed only after the retry budget was raised; the successful trilogy run absorbed **261** HTTP 402 responses. Any benchmark that does not verify completion is not a benchmark, and on a key-rotating router a generous retry budget matters more than a fallback model list.

### Financial filings, where time is the whole question

The third corpus is the one where the temporal model earns its keep, and the one that stresses extraction hardest.

Five Boeing 10-K filings — Management's Discussion and Analysis only, 586,775 characters — chosen to span four operational cycles rather than sampled evenly, so relationships genuinely reverse between documents: the 777 boom in FY2006, the 787 supply-chain and battery crisis in FY2012, record free cash flow in FY2018, the 737 MAX grounding and negative cash flow in FY2020, and the quality and regulatory freeze in FY2024.

Annual filings are an unusually direct temporal corpus. The same line items recur every year while their significance inverts, and the filing says so in prose rather than in a dated field. The test question writes itself: *trace how deferred production costs evolve from a minor line item to the central driver of corporate cash burn.*

| | post-graph-rag | LightRAG 1.5.6 |
| :--- | ---: | ---: |
| Entities | **3,078** | 2,832 |
| Relations | **4,830** | 3,147 |
| Relations per entity | **1.6** | 1.1 |
| Labels ÷ relations | **46%** | 77% |
| Relations with stated validity | **845** | not modelled |
| **Relationships superseded** | **8** | **0** — unsupported |

No indexing time appears in that table, deliberately. Both runs shared an LLM router with other work, so no wall-clock figure from this corpus is uncontended, and publishing one would be inventing precision. The trilogy timings above *were* run sequentially and do stand.

**The two systems answer the headline question differently in kind.** LightRAG returns a correct, well-written and entirely *timeless* account of what deferred production costs are and how the accounting works. post-graph-rag returns the trajectory, because the retrieved relations carry periods — and as-of filtering behaves accordingly: relation counts grow 22 → 24 → 25 across 2006 → 2024, and

```
(777X deferred production costs) --[reduced_by]--> (777X program)  [2020-12-31..open]
```

surfaces only when the question is asked as of 2024. A definition versus an arc. That distinction is the entire argument for modelling time in the graph rather than hoping the language model infers it from retrieved text, and no amount of retrieval tuning on an atemporal graph produces it.

The same asymmetry runs through the table. 845 relations carry a validity period lifted from prose that contains no dated field anywhere, and eight assertions were closed by a later filing. LightRAG's 3,147 relations contain the same reversals — the 737 generating cash in 2018 and consuming it in 2020 — sitting side by side as equally current facts, because there is no construct available to express that one superseded the other.

**Financial prose is the adversarial register for graph extraction**, and this is a finding about the genre rather than about either library. Encyclopedic and narrative text yield naturally canonical entities: people, places, works. Filings do not. Language models nominalise them, minting document-specific compound entities that can never recur:

```
Boeing Commercial Airplanes revenue increase
Boeing Company Q4 2005 net loss
737 programme production impacts
```

Each of those becomes a vertex, and each appears in exactly one filing. The graph fragments: a query for "cash flow" is smeared across dozens of hyper-specific vertices instead of landing on a few well-populated ones. Supersession starves for the same reason, since it fires only when one entity pair is characterised twice.

The correction is a single rule in the extraction prompt — emit the stable entity that could be named again in a *different* document, and put the movement, period and magnitude in the relation instead. `Boeing Commercial Airplanes`, not `Boeing Commercial Airplanes revenue increase`. The effect on retrieval, measured as relations returned per question:

| Question | before | after |
| :--- | ---: | ---: |
| Deferred production costs arc | 9 | 8 |
| What turned cash flow negative | **2** | **13** |
| 737 ↔ cash flow over time | **5** | **44** |
| FAA role across filings | 19 | **31** |

Recall rose between 2× and 9×, and supersession from 5 to 8. Worth stating plainly: before that rule, the two questions retrieving fewest relations were answered *"not directly addressed"*, while LightRAG answered both substantively. Retrieval recall, not generation, was the constraint — and a corpus of this register is what makes that distinction visible.

A methodological note worth more than the fix. The metric chosen in advance to judge the change — the share of entity pairs carrying exactly one edge — did not move at all: 89.0% to 88.8%. Everything else improved regardless. Granularity did improve, and that is what lifted retrieval, by giving the query embedding a few dense vertices to land on. But pair recurrence turns out to be governed by the topical breadth of filings rather than by naming, because most subject-object pairs in a 10-K genuinely occur once however clean the names are. A plausible proxy metric, chosen before the evidence, would have condemned a change that worked.

Three narrower guards now sit in the extractor, all of them invisible on narrative text: entity names are length-capped, because a filing occasionally returns an entire table row as a name and the unique index behind entity resolution rejects it at 2,704 bytes; bare quantities such as `$18.4 billion` are refused as vertices, since a figure is the *value* of a relation rather than a thing that holds relations; and embedding requests state `encoding_format` explicitly, because the OpenAI SDK otherwise negotiates base64 and gateways fronting non-OpenAI providers reject the parameter outright, failing every embedding call and producing a silent empty graph.

**One caveat on vocabulary.** The `finance` preset supplies 32 predicates and 8 exclusivity groups, and every group member was emitted, so the controlled vocabulary works as designed. But labels sit at 46% of relation count here against the ~11% reached on biography — still well ahead of LightRAG's 77% on the same corpus, though the gap narrows. Filings discuss a far wider range of topics than a Wikipedia article, and 32 terms cover the reversals without covering the tail. Expect to extend the vocabulary per domain rather than inherit one.

---

## Earnings calls: the adversarial benchmark, and how to score it

The ECT-QA harness is the hardest register here — sixteen quarters of earnings calls per company, where the same metric is restated every quarter and only the date separates the values. Getting a trustworthy number out of it required three decisions, each of which generalises well beyond this corpus.

**Document keys must be composite.** A corpus of sixteen quarters per company is a stress test of identity: every transcript has to resolve to its own key, because a matching key means *re-index* and therefore replacement. `document_key()` combines source and title, since on a corpus where the same speakers discuss the same metrics sixteen times, either part alone is insufficient. Realms indexed before 1.8.0 should be rebuilt, as their keys no longer match.

**Score figures deterministically, not with a judge panel.** Asked for gross margin in each quarter of 2022, the system answered 33.9%, 33.6%, 31.7% and 32% against a gold of 33.9%, 33.6%, 31.7%, 32.3% — three exact, the fourth within 0.3 points. A three-model judge panel failed the whole answer. Tolerance-based numeric F1, rescoring the identical answers, takes the run from 0.162 to 0.221. Where gold admits an exact comparison, a deterministic metric is the better instrument by six points.

Cosine similarity was the obvious replacement and was rejected on measurement: gold is a bare list of figures while the system replies in prose, so whole-text embedding is dominated by length. Correct answers averaged 0.643 and refusals 0.509 — 0.13 apart, with no threshold between them. Figure matching separated the same rows 0.770 against 0.144. Cosine remains the fallback for questions whose gold carries no figure.

**Answer prompts should invite partial answers under a partial-credit metric.** An earlier prompt ended *"if the facts do not support an answer, say exactly: unanswerable"*, which the model read as requiring completeness — refusing 46 of 60 questions, several while quoting figures it had already retrieved. Under F1 a partial answer earns partial credit, so the wording was discarding points the metric would have awarded. Rewritten to ask for partial answers, refusals fell from 46 of 60 to 4, and mean numeric F1 rose from 0.191 to 0.448. `top_k` also moved from 12 to 48, since gold answers need a mean of 5.5 figures and up to 32 — usually one per quarter across sixteen quarters, which twelve chunks cannot cover however well they are ranked.

A fourth change followed from watching what the third cost. Encouraging partial answers helped multi-period questions and hurt single-period ones — the model volunteered neighbouring quarters where exactly one figure was wanted, and precision in the F1 charged it for them. Adding scope discipline — answer the periods asked and no others, and when no period is named answer for the most recent the facts cover — recovered that without giving back the gain.

| | accuracy | mean numeric F1 | refused |
| :--- | ---: | ---: | ---: |
| judge panel, original prompt | 0.162 | — | 75% |
| numeric F1, same answers | 0.221 | 0.191 | 75% |
| + extraction split, `top_k` 48, partial answers | 0.324 | 0.447 | 7% |
| **+ scope discipline** | **0.353** | **0.451** | 10% |

Figure matching needs one refinement to be trustworthy, and it matters in both directions. Counting every number in the text as a figure cuts both ways: a prose answer citing "fiscal 2023-q2 [1]" bled precision on chronology it never asserted as a value — single-time questions containing their gold figures scored 0.38–0.59 against a 0.60 threshold, reading as a category at zero — while gold answers stating a year alongside each figure handed out free recall matches, inflating multi-time. Chronology and citation markers are therefore excluded from figure matching, and questions whose gold *is* a period ("Q1 2022") get period-token matching of their own rather than falling through to cosine. Every figure in the table above is measured under that refined metric.

Two further scoring corrections followed, and both were larger than the first.

**Superlative questions were being scored against the model's own reasoning.** "In which quarter was the margin highest?" has a one-quarter gold answer — but answering it well means naming the window searched and the quarters compared, and period matching counted every one of those against precision. Thirteen answers that named the correct quarter scored 0.25–0.50 and were marked wrong. Classifying all 46 failures of that run: **twenty contained the full gold answer.** Extracting the answer a reply *asserts* — the practice FinQA, ConvFinQA and TAT-QA all follow — before scoring it moves the set from 0.41 to 0.58 with no regressions, and a fresh run reads **0.72**.

**And the benchmark's own authors score it differently.** ECT-QA comes from TG-RAG, who use an LLM judge comparing element-wise and report three rates summing to one per query — Correct, Refusal, Incorrect. That is a fairer instrument for this material: three of four quarters right scores 0.75 rather than zero, and a refusal is not counted as a wrong answer. Scored that way, post-graph-rag reads **0.807 Correct** against their published **0.599**, with GraphRAG at 0.405 and LightRAG at 0.406. A second judge from a different model family reads 0.805 on the same answers — two-tenths of a point apart, which matters more than either number, because the standing objection to a judged rate is that it moves with the judge.

| ECT-QA, element-wise | Correct | Refusal | Incorrect |
| :--- | ---: | ---: | ---: |
| **post-graph-rag** · `gemini-3.6-flash` | **0.807** | 0.049 | 0.144 |
| TG-RAG (published) | 0.599 | — | — |
| GraphRAG (published) | 0.405 | — | — |
| LightRAG (published) | 0.406 | — | — |

The shape is as useful as the total. Incorrect elements sit at 0.14, refusals at 0.05, and relative-time questions produce no incorrect elements at all: when this system commits to a figure on this corpus, it is usually right.

Getting here took one more correction, and it was ours rather than the metric's. An earlier version of these numbers showed refusals at 0.17, which read as a retrieval-coverage limit. It was not. One of the six companies had never been indexed into the realm — its transcripts were in the corpus, the indexing had failed in an earlier session, and every run since had reused that realm and asked ten questions of an empty database. The system declined all ten, correctly. The harness now counts documents per company before asking anything and refuses to run against a realm that is missing one.

**Cross-company, previously the unexplained category, is resolved.** It had read 0.100 and survived three falsified hypotheses — retrieval coverage, refusal wording, and tighter validity windows. (On the validity-window test, closing quarterly windows raised closed intervals from **27 of 3,061 relations (1%) to 1,843 of 3,453 (53%)** on a denser graph, yet left the pre-fix cross-company score in the same 0.000–0.100 band; the prompt improvement was kept because modelling quarters accurately is right on its own merits.) A fourth idea — scatter-gather retrieval, querying each company separately and merging — was also built, measured, and made it *worse*, so it is reported here as falsified rather than quietly dropped. Once context assembly and company-name gold scoring were fixed, cross-company jumped to **0.500 strict and 0.675 element-wise**.

**The contrast with LongMemEval is the finding worth carrying away.** The same idea — make temporal structure visible — moved one benchmark 14.5 points and the other by zero. Rendering dates that already existed was transformative; adding dates that did not exist bought nothing. On a corpus where every transcript already states its own quarter in the indexed text, the model was never short of period information.

---

## Model sensitivity is larger than library differences

Holding corpus, settings and library fixed, and varying only the extraction model:

| | Llama-3.3-70B | DeepSeek-V3.2 | MiniMax-M2.7 | gemma-4-31B |
| :--- | ---: | ---: | ---: | ---: |
| Relations | 449 | 599 | **705** | 417 |
| Entities carrying aliases | 47 | 139 | **268** | 120 |
| Negated relations captured | **0** | 21 | 7 | 14 |
| Distinct predicates | 240 | 279 | 395 | **44** |
| Relations on vocabulary | 44% | 41% | 33% | **94%** |

The spread is the point. MiniMax builds the richest graph; gemma builds the most *queryable* one — 94% vocabulary adherence against 33%, an order of magnitude tighter predicate set, for 40% fewer relations. Density and queryability are separate goods, and post-graph-rag is built to be steered toward either: the vocabulary, gleaning depth and exclusivity groups are configuration, not assumptions baked into the pipeline. A system that hard-codes free-text edge labels cannot make this trade at all — whatever the model hands back is what the graph gets.

The `negated` column is the important one. **Llama-3.3-70B never populated that field once across an entire corpus**, silently collapsing "X worked with Y" and "X never met Y" into the same edge.

This generalises beyond one library: **any capability that depends on a model doing something subtle degrades silently on weaker models.** Alias merging only works if the model emits aliases. Validity intervals only work if it extracts dates. The machinery was byte-identical across all four columns; only the input differed. If you put an optional field in an extraction schema, measure whether your model actually fills it — nothing else will tell you.

---

## Why the write path fails loudly, by design

In a probabilistic pipeline the expensive failures are the ones that still return a result. A graph can be quietly wrong at write time and only reveal it as a plausible, confident answer at read time, weeks later. Three invariants exist specifically to prevent that, and each is worth adopting whatever you build on.

**Never write structure you cannot defend.** There is no heuristic extraction fallback. If the model is unreachable, indexing raises rather than substituting a cheaper rule — chaining adjacent capitalised words into `(Mount) --relates_to--> (Olympus)` would return a healthy-looking `triples_extracted: 8` while permanently degrading the graph, and stored edges of that kind are indistinguishable from genuine structure forever after.

**Corroboration counts distinct contributors.** Relation `weight` feeds ranking, so it counts the distinct chunks that asserted a relation rather than write events. Re-indexing the same document three times leaves `weight: 1`, because one source presenting as three independent ones is a ranking signal that lies.

**Embeddings must be deterministic across processes.** The local fallback embedder is seeded explicitly rather than using Python's per-process-salted `hash()`, so the same text yields the same vector after a restart and anything indexed stays retrievable.

The common thread: every degradation path either raises or is measurable, and the distinction that matters operationally is that *skipping one bad chunk is recovery, skipping every chunk is an outage*.

---

## Exploration support (1.10.0): structure, coverage, change

Exploration-first systems — the kind that decide *what to look at next* rather
than answer a given question — need three things from a corpus substrate, and
1.10.0 exposes each as one engine call. No agent loop enters the library; what
explores stays the consumer's.

**A topic tree.** `community_levels > 1` builds a hierarchy above the flat
clusters by recursive supergraph clustering — one node per cluster, edge
weights summed across the cut, re-clustered per level. Recursion is what
guarantees nesting; a resolution ladder over the original graph carries no
such guarantee, and a non-nested hierarchy poisons every drill-down. Parent
reports are summarised from child *reports*, which caps the LLM cost at
roughly the cluster count per level, and a parent is as important as its most
important child. The default is 1 — exactly the previous behaviour, asserted
by a test.

```python
tree = await rag.get_community_tree()
themes = await rag.query(q, param=QueryParam(mode="global", community_level=1))
```

Level-restricted retrieval filters *inside* the vector search (post-graph
1.4.0's predicate pushdown), so a level-filtered top-k is a genuine top-k
rather than a post-filtered remainder that can come back empty.

**Coverage.** Opt-in telemetry (`record_retrieval_events`, off by default)
records which entities and communities each query touched — the query itself
is stored only as a hash. On top of it:

```python
frontier = await rag.least_explored_communities(k=5)   # breadth-first pick
dark = await rag.dark_entities(limit=100)              # never-retrieved corpus
await rag.purge_retrieval_events(before=cutoff)        # retention
```

Telemetry is the one declared exception to fail-loud: read-side bookkeeping
must never fail the query it describes, so a failed event write logs and is
swallowed — and a test poisons the write path to prove the query survives.

**Change.** `changes_since(T)` answers "what moved" from belief time: new
relations, superseded relations with the superseding id, new, dormant and
revived entities, new documents, and a communities-stale flag. The default
`summary=True` transfers counts only, so a poller pays one cheap round trip
per tick. Watermarks come from the database clock, making the poll chain
exactly-once under clock skew — and re-indexing an unchanged document yields
an empty delta, which turns the idempotence claim into an assertion.

```python
delta = await rag.changes_since(watermark)             # counts only
if not delta.empty:
    detail = await rag.changes_since(watermark, summary=False)
watermark = delta.as_of
```

Together these compose into exactly the loop an autonomous explorer runs —
pick the least-covered region of the tree, investigate, poll for change —
with the engine supplying structure, coverage and change, and nothing else.

---

## Production architecture (`1.11` – `1.20`)

Everything above covers the core graph, temporal model, and retrieval evaluations. Between `1.11.0` and `1.20.0`, the library hardened the operational surface required to run in real multi-tenant applications and AI coding assistants:

- **Hybrid deterministic + LLM extraction (`1.12.0`, `1.20.0`):** Pass `extraction_fn=` (`replace` or `merge` mode) to inject exact structure from an AST, LSP index, or build graph alongside LLM-extracted prose, or pass a pre-built `ExtractionResult` directly to `index_document(..., extraction=...)` for zero-LLM-key ingestion.
- **Per-role model routing (`1.13.0`):** Configure `extraction_model`, `synthesis_model`, `auxiliary_model`, and `community_model` independently so you spend on extraction quality while keeping per-query keyword/synthesis calls fast and cheap.
- **Reversible archiving & per-document admin views (`1.11.1`, `1.13.0`):** `apply_retention(threshold=0.1, dry_run=True)` and `restore_archived()` demote low-value entities without deleting history; `document_stats()`, `documents_stats()`, `document_graph()`, and `sweep_orphaned_relations()` expose per-document provenance in constant SQL round trips.
- **Multi-tenant PostgreSQL & RLS hardening (`1.16.0` – `1.19.0`):** Bring your own `asyncpg` connection, pool, or duck-typed `acquire()` wrapper (`connection=`) for per-tenant `SET ROLE` behind PgBouncer (`statement_cache_size=0`); hand back objects provisioned by batch writers (`owner_role` / `reassign_owned_to`); run **zero DDL on the query path** so non-owner roles under forced row-level security can retrieve cleanly; and remove shadow `_audit` copies alongside live deletes with `delete_document_chunks(..., purge_audit=True)`.
- **Belief epochs, functional predicates, bidirectional walks & MCP (`1.20.0`):** `functional_predicates` (`RAG_FUNCTIONAL_PREDICATES`), polarity-flip supersession, multi-epoch `A → B → A` reverts, `retract_relations()`, `active_relations_for_entities()`, `QueryParam.direction="both"`, embedding model fingerprinting in `realm_metadata` (`enforce_embedding_model_match`), and the **[`post-graph-rag-mcp`](mcp.html)** server for Claude Code, Claude Desktop, Gemini CLI, Cursor, Windsurf, VS Code, and Codex CLI.

---

## Semantic concepts, ontology governance, signals, and provenance (`1.23` to `1.27`)

Between `1.23.0` and `1.27.0`, four strictly opt-in and production-hardening layers landed above the bi-temporal graph while preserving 100% backward compatibility when disabled:

- **Semantic Concept Overlay (`1.23.0`):** Acyclic concept DAGs (`is_a`, `part_of`), lateral associations (`contrasts_with`, `depends_on`, `relates_to`, `disjoint_with`), deterministic concept telemetry, and corpus-grounded dossiers (`seed_concepts`, `build_concepts`, `QueryParam(use_concepts=True)`). Historical `as_of` / `as_believed_at` queries automatically suppress pre-synthesized current-state dossiers so future summaries never leak into point-in-time audits.
- **Automatic Ontology Discovery & Auditing (`1.24.0`):** Hybrid graph-statistics + LLM discovery (`discover_ontology`, `apply_ontology`, `audit_ontology`) persisted in PostgreSQL (`ontology_specs`), proposing `functional_predicates`, `predicate_aliases`, `exclusive_predicate_groups`, domain/range `predicate_signatures`, and `ConceptSlot` schemas with dry-run supersession previews.
- **Opt-In Signals Layer (`1.25.0` to `1.26.0`):** Continuous-time, exponentially decaying bounded signals (`[-1, 1]`) built on `post-graph>=1.19.0`. Ships built-in `trust` (90d), `salience` (14d), and `relevance` (30d) channels plus custom `SignalSpec` channels, bi-temporal/dormant-safe ripple propagation (never crossing expired or superseded edges, inverting sign across `negated=True` when permitted, and supporting `exclude_entity_ids`, `relation_types`, and `min_edge_weight` hub/edge filters), cold-start neighborhood inference (`infer_entity_signal`, `infer_relation_signal`), source-level document signals (`emit_source_signal`, `clear_source_signal`, `doc_mentions` ripple), and full-stack retrieval reranking plus `min_signal` hard filtering across entities, relations, concepts, and raw document chunks.
- **Provenance, `UPDATE`-Only Tombstoning, and Vector Similarity (`1.27.0`):** Built on `post-graph>=1.20.0`, adds opt-in batched `source_doc_keys` provenance (`include_provenance`), zero-`DELETE` `tombstone_document()` for least-privilege PostgreSQL roles, cosine `distance`/`similarity` fields on `query_data()` chunks and entities, explicit `doc_key` deduplication, and `401`/`402`/`403` fail-fast handling.

Paired local evaluations on Ollama (`qwen3:8b` + `nomic-embed-text`, `$0.00` API cost, identical graph per instance):

| Evaluation (local `qwen3:8b`, paired) | Baseline (`enable_signals=False`) | Signals (`v1.25` to `v1.27`) |
| :--- | :--- | :--- |
| Zero-signal neutrality (4 Wikipedia queries) | reference | **100%** entity & relation order match |
| Ripple safety, retraction, continuous decay | N/A | **`0.0`** expired-edge & space leak, **`0.000000`** clear residual & decay error |
| Multi-year Boeing 10-K source retraction (4 filings, 8 Qs) | `7/8` (`87.5%`), **`75.0%`** stale chunks | **`7/8` (`87.5%`), `0.0%` stale chunks**, audit preserved, `0.000000` clear residual |
| LongMemEval `knowledge-update` (8 instances, relation-only) | `6/8` (`75.0%`) | **`7/8` (`87.5%`, `+12.5 pts`, `+1/-0`)** with `min_signal=-0.2` |
| LongMemEval `knowledge-update` (4 hard instances, relation + chunk) | `2/4` (`50.0%`) | **`4/4` (`100.0%`, `+50.0 pts`, `+2/-0`)** with `emit_source_signal` + `min_signal=-0.2` |
| LoCoMo 5-category paired benchmark (4 sessions, 22 official QAs) | `17/22` (`77.3%`) | **`18/22` (`81.8%`, `+4.5 pts`, `+1/-0`)**; **100% Single-Hop**, **100% Adversarial** |
| LoCoMo 5-category paired benchmark (8 sessions, 44 official QAs, local `qwen3:8b`) | `32/44` (`72.7%`) | **`34/44` (`77.3%`, `+4.5 pts`, `+4/-2`)**; **100% Single-Hop**, `+10 pts` Multi-Hop & Temporal |
| LoCoMo single-pass (`google/gemini-3.6-flash`, 3-judge panel, Conv 0–7, `1,586` QAs) | **`86.9%` All-5** (`84.6%` Cat 1–4) | Paired Conv 0–5 (`1,157` QAs): `86.5%` base / `86.0%` salience (**`96.3%`** Adversarial `+1.5 pts`); **91.2%** Single-Hop, **86.3%** Temporal |
| LoCoMo full 10-conv `agentic_query()` (`google/gemini-3.6-flash`, 3-judge panel, ALL `1,986` QAs) | **`91.4%` All-5** (`90.2%` Cat 1–4) | **95.6%** Single-Hop, **95.5%** Adversarial, **87.5%** Temporal, **83.7%** Multi-Hop, **70.8%** Open-Domain (`1.94` avg steps, `99.0%` judge agreement) |
| `v1.27.0` batched provenance & zero-`DELETE` tombstoning (`5` invariants) | `75.0%` stale chunks | **`1.0000`** `source_doc_keys` P/R/F1, **`0.0%`** stale leak, **`0`** SQL `DELETE`s, **`0%`** cross-space leak |
| Multi-tenant scale & concurrency (`6` partitions, `150` chunks, `24` concurrent Qs) | N/A | **`14.62 QPS`**, **`0.0%`** cross-realm/space leak, **`100.0%` Recall@5**, **`0.000000`** retraction residual |

The empirical lesson matches our earlier temporal-rendering finding: on smaller readers, **hard filtering (`min_signal`) across both relations and raw document chunks** matters far more than soft reranking alone, because leaving contradicted older passages in the prompt still distracts the answering model.

---

## Decision-Theoretic Agent Memory (`1.28` to `1.31`)

Four strictly opt-in decision-theoretic layers build directly on `post-graph>=1.24.0` and Continuous-Time Signals while keeping zero schema changes, zero raw SQL in any Paper 3 RAG layer, and zero query overhead when disabled:

- **Predicted vs. Actual Value Learning + Empirical-Bayes Prior (`1.28.0` / `1.31.0`):** Deterministic zero-LLM 3-factor cold-start predictor (`predict_value()`), immutable PostgreSQL `outcome_events` ledger with scale adapters (`signed`, `unit`, `stars5`), continuous-time hierarchical empirical-Bayes prior shrinkage (`use_empirical_bayes_prior=True`, `get_outcome_prior_mean()`), and attribution-weighted prediction-error credit backpropagation (`record_outcome()`). On real Epinions + Ciao streams, cuts opposing-preference late MAE by **`33.6%`** (`p = 4.83e-4`) and leads Context-Contrast NDCG@5 (**`0.9032`** vs. `LinUCB` `0.8973`). See **[Value Learning Guide](value-learning.html)**.
- **Probabilistic Graph Model (`1.29.0`):** Pure-Python Discrete Factor Graph compiler and damped Loopy Belief Propagation (zero NumPy required; `4.44e-16` tree exactness vs. brute force, `8.37 ms` at 150 vars to `1.15 s` at 20,000 vars). Infers Dawid-Skene latent source reliabilities `E[R_d]` without manual trust edits (`97.5%` truth discovery at `50%` poison), separates active contradiction from unverified ignorance via Jensen-Shannon distance `conflict_score` (`AUROC = 1.0000`, `10.45 ms`), enforces bi-temporal zero-leakage safety, and runs non-mutating counterfactual `query_conditional()` (`0.0` persisted belief drift). See **[Probabilistic Graph Model Guide](pgm.html)**.
- **Domain-Scoped Transferable Trust & Entity Belief-Time Gating (`1.30.0`):** Zero-new-table read-time `DomainTransferGraph` keeping baseline integrity (`signals["trust"]`) strictly orthogonal to domain competence (`value_credit:<domain>`), enforcing ancestor-inherited `disjoint_with` barriers (`0.0%` high-stakes leakage vs. `84.5%-100%` baselines), asymmetric-negative 2-hop endorsement walks (`0/40` Guha distrust flips), domain-coupled PGM `R_{p,d}`, and empirical miss damping (`-31.1%` miss MAE), alongside point-in-time `entities_data` belief-time snapshots (`10/10 -> 0/10` Boeing 10-K leaking queries, `p = 1.08e-5`, `0` fast-path overhead). See **[Domain Trust & Belief-Time Guide](domain-trust.html)**.
- **Unified Bayesian Decision Layer & Exact EVPI/VoI (`1.31.0`):** Composes PGM posteriors, Value Learning utility, and Domain Trust stakes guards into closed-form `EU(ACT)` and exact truncated-normal `EVPI` (`rag.decide()`, `rag.plan_verifications()`, `QueryParam(use_decision_policy=True)`). Lifts stateful multi-session FaithEval accuracy to **`87.5%`** (`qwen3-8b`) and **`95.0%`** (`gemini-3.6-flash`, `p = 2.89e-5`) with **`0.0%`** catastrophic errors, while EVPI lifts 30-claim active verification net utility to **`+6.649`** (`100%` high-stakes coverage) vs. `+2.563` (`0%`) for Shannon entropy. See **[Bayesian Decision Layer Guide](decision.html)**.

```python
from post_graph_rag import GraphRAG, QueryParam, RAGConfig

rag = GraphRAG(RAGConfig(
    enable_signals=True,
    enable_value_learning=True,
    enable_pgm=True,
    enable_domain_transfer=True,
    use_empirical_bayes_prior=True,
    use_decision_policy=True,
    functional_predicates={"cfo"},
    domain_stakes={"medical": "high", "personal_finance": "high"},
))
await rag.initialize()

# Value Learning + Empirical-Bayes prior (v1.28 / v1.31)
pred = await rag.predict_value("Ramen Nagi", kind="entity", context="quick_solo_lunch")
receipt = await rag.record_outcome("Ramen Nagi", actual_value=5.0, scale="stars5", context="quick_solo_lunch")
stats = await rag.value_calibration_stats(context="quick_solo_lunch")

# Probabilistic Graph Model + Domain-Coupled R_{p,d} (v1.29 / v1.30)
dtg = await rag.build_domain_transfer_graph()
report = await rag.solve_beliefs(space="default", use_domain_transfer=True, domain_transfer_graph=dtg)
uncertain = await rag.most_uncertain_facts(limit=10, min_conflict=0.3, space="default")
cf = await rag.query_conditional(
    "Who is the CFO if the Q3 press release is false?",
    evidence={"vertex:documents:q3_press_release.txt": "0.1"},
)

# Domain-Scoped Transferable Trust (v1.30)
trust = await rag.infer_domain_trust("Alice", domain="medical", transfer_graph=dtg)

# Unified Bayesian Decision Layer & EVPI Active Verification (v1.31)
verdict = await rag.decide("Dr_Smith", kind="entity", domain="medical", stakes="high")
probes = await rag.plan_verifications(budget=5)
```

---

## Limitations

**Community hierarchy quality is unevaluated.** Multi-level communities exist as of 1.10.0 (opt-in), resolving the long-standing single-level limitation structurally — but whether hierarchical reports *answer better* than the flat layer has not yet been measured, which is why `community_levels` still defaults to 1. The paired evaluation gate is on the roadmap.

**Entity resolution is name and alias based.** There is no embedding-space clustering of near-duplicates, so `Science Museum` and `London Science Museum` remain distinct. Canonical-name and alias matching covers the common cases; near-duplicate clustering is the obvious next increment.

**Honorific-heavy prose stretches it further.** `M. d'Artagnan the younger`, `Monsieur d'Artagnan` and `D'Artagnan` remained distinct vertices across the trilogy, and periphrases like "the son of Henry IV" for Louis XIII are not resolved at all. 729 of 1,377 entities did carry aliases, so the mechanism works on that register — it is not exhaustive there. No system in this comparison models aliases at all, so this is a limit of an existing advantage rather than a missing capability.

**Extraction quality is register-sensitive, and a domain vocabulary is worth budgeting for.** Filings provoke nominalisation — `Boeing Commercial Airplanes revenue increase` as a vertex — which fragments retrieval until the extraction prompt is constrained. Predicate adherence moves with register too. With a vocabulary supplied, the distinct-label ratio is ~11% on biography but 46% on 10-Ks — a 32-term finance preset covers the reversals without covering the topical tail. Both still sit well below free-text edge keywords on the same corpora (109% and 77%), but the margin is far wider on encyclopedic text, and a vocabulary tuned per domain is what closes it.

**The retrieval quota is a knob, not a solved value.** Adding the relation-similarity channel is unambiguous — the on-topic share rises sharply on both models tested. How much of the context budget it should claim is not: on two graphs built from the same corpus by different extraction models, the blind comparison pointed in opposite directions overall, and only agreed once split by question shape. Two models and ten questions is a small basis for a default. The harness ships so the value can be measured per corpus rather than inherited.

**Supersession needs corpus density to fire.** `exclusive_predicate_groups` fires when the same ordered entity pair is characterised twice with conflicting predicates; `functional_predicates` (1.20.0) fires when the same `(subject, predicate)` receives a new object. On a sparse 5% sample of each novel, pairs never recurred and the mechanism sat idle; at full density it fired 13 times. A corpus that mentions each relationship exactly once has nothing to supersede — though it also has no contradiction to get wrong.

**Indexing is slower than LightRAG's, and deliberately so.** Graph writes are serialised because entity resolution is a read-modify-write against a uniqueness index, and concurrent writers split the entities that resolution exists to merge. That serialisation is what makes `Babbage` and `Charles Babbage` reliably converge — the density advantage in every table above depends on it. The gap is register-dependent, narrowing from 2× on short encyclopedic documents to 1.37× on long prose, and parallelising across documents would close much of the remainder without touching the write path.

---

## Try it

```bash
pip install post-graph-rag
createdb mydb && psql -d mydb -c "CREATE EXTENSION vector;"
```

The repository ships the full evaluation harness used for every number above:

```bash
python evaluation/fetch_corpus.py --series dumas --out evaluation/dumas
python evaluation/temporal_eval.py --corpus evaluation/dumas --realm dumas_kb \
    --model MiniMax-M2.7 --max-chunks 0 --max-concurrent-chunks 6
```

Or, for the financial corpus — a decade of SEC filings fetched straight from EDGAR:

```bash
python evaluation/fetch_sec.py --company boeing --out evaluation/sec_boeing
python evaluation/temporal_eval.py --corpus evaluation/sec_boeing \
    --realm boeing_kb --preset finance --model MiniMax-M2.7 \
    --max-chunks 0 --synthesise
```

That reports supersessions, validity intervals, dormant entities and as-of retrieval on a corpus whose facts genuinely change. Alongside it: corpus fetching, indexing with configurable models and vocabularies, a graph analysis report covering cross-document resolution and predicate distribution, a realm-diffing tool, the blind A/B judge used to set the retrieval quota, and the LightRAG comparison script. Every table here is reproducible rather than asserted.

The architecture and evaluation methodology are written up across a three-paper trilogy: [Paper 1 (arXiv:2608.24921)](https://arxiv.org/abs/2608.24921) (v4 covers core bi-temporal design, extraction-time gates, deterministic supersession, LightRAG comparison, LongMemEval, ECT-QA, and the full 1,986-QA LoCoMo agentic evaluation), [Paper 2 (arXiv:2612.14093)](https://arxiv.org/abs/2612.14093) (*Living, Governed Agent Memory in PostgreSQL*: seven paired PostgreSQL 18 ablations covering continuous-time decaying signals, Boeing 10-K hub-safe retraction and zero-`DELETE` tombstoning, Semantic Concept DAGs, self-auditing ontologies, and multi-tenant partition concurrency), and **Paper 3** (*Decision-Theoretic Agent Memory in PostgreSQL*, arXiv preprint pending: five PostgreSQL 18 evaluation suites on Epinions, Ciao, Salesforce FaithEval, and Boeing 10-Ks covering empirical-Bayes outcome value learning, pure-Python factor-graph BP & Dawid-Skene truth discovery, domain-scoped transferable trust, entity belief-time hardening, and exact EVPI/VoI active verification).

**[GitHub](https://github.com/crajah/post-graph-rag)** · **[PyPI (`post-graph-rag` `v1.31.0`)](https://pypi.org/project/post-graph-rag/)** · **[PyPI (`post-graph-rag-mcp` `v0.5.0`, 31 tools)](https://pypi.org/project/post-graph-rag-mcp/)** · **[MCP Guide](mcp.html)** · **[Decision & EVPI](decision.html)** · **[Domain Trust](domain-trust.html)** · **[Value Learning](value-learning.html)** · **[PGM](pgm.html)** · **[post-graph (`v1.24.0`)](https://crajah.github.io/post-graph/)**

Apache 2.0 licensed, built on PostgreSQL and pgvector, with multi-tenant realms, audit tables and append-only history — because a knowledge graph you cannot isolate, roll back or explain is not one you can put into production.

If there is one idea worth taking away independent of this library: **a graph whose edges are free text and whose superseded facts stay active forever is a graph you can read but not query.** Both are fixable, and neither fix requires the model to do anything it is unreliable at.
