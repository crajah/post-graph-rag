"""Configuration dataclass for post-graph-rag."""
import functools
import inspect
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set


def _validate_sync_callback(cb: Any, name: str) -> None:
    """Reject non-callables and ``async def`` coroutine callbacks at registration."""
    if cb is None:
        return
    if not callable(cb):
        raise TypeError(f"{name} must be a synchronous callable or None, got {type(cb).__name__}")
    fn = cb
    while isinstance(fn, functools.partial):
        fn = fn.func
    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(type(fn).__call__):
        raise TypeError(
            f"{name} must be a synchronous, non-blocking callable (not an async coroutine "
            f"function); accumulate in-memory (e.g. ContextVar or queue.put_nowait) and "
            f"flush asynchronously."
        )

# Placeholder accepted by local OpenAI-compatible servers (vLLM, LiteLLM, Ollama)
# that do not authenticate. Real deployments set OPENAI_API_KEY.
_LOCAL_API_KEY_PLACEHOLDER = "EMPTY"


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class RAGConfig:
    """Runtime configuration.

    Every default is resolved via ``default_factory`` so the environment is read
    when a config is constructed rather than when this module is first imported.
    """

    api_base: str = field(default_factory=lambda: _env("OPENAI_API_BASE", "http://localhost:4000/v1"))
    api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", _LOCAL_API_KEY_PLACEHOLDER))
    model: str = field(default_factory=lambda: _env("RAG_MODEL", "gemini-3.6-flash"))
    embedding_model: str = field(default_factory=lambda: _env("RAG_EMBEDDING_MODEL", "gemini-embedding-001"))

    # Per-role model overrides. Each is None by default, meaning "use `model`",
    # so an existing configuration keeps its single-model behaviour exactly.
    #
    # One model for every call is a compromise no role actually wants. The
    # roles have different optima, and the difference is measured rather than
    # assumed: over one fixed graph, four answering models separate across a
    # 23-point band, while on the extraction side the models do not even agree
    # on what a good graph is -- one builds the richest (most relations, most
    # aliases), another the most queryable (94% predicate-vocabulary adherence
    # but 40% fewer relations). The volumes differ by an order of magnitude
    # too: extraction is one or two calls per chunk and runs once, whereas the
    # query-time roles run on every question for ever.
    #
    # WARNING on `extraction_model` specifically: a weak model here does not
    # fail, it silently degrades the graph. Features that depend on the model
    # doing something subtle simply stop happening -- one tested model never
    # once emitted the `negated` field, collapsing "X worked with Y" and
    # "X never met Y" into the same edge, with no error anywhere.
    extraction_model: Optional[str] = field(
        default_factory=lambda: _env("RAG_EXTRACTION_MODEL", "") or None
    )
    community_model: Optional[str] = field(
        default_factory=lambda: _env("RAG_COMMUNITY_MODEL", "") or None
    )
    concept_model: Optional[str] = field(
        default_factory=lambda: _env("RAG_CONCEPT_MODEL", "") or None
    )
    auxiliary_model: Optional[str] = field(
        default_factory=lambda: _env("RAG_AUXILIARY_MODEL", "") or None
    )
    synthesis_model: Optional[str] = field(
        default_factory=lambda: _env("RAG_SYNTHESIS_MODEL", "") or None
    )
    embedding_dim: int = field(default_factory=lambda: int(_env("RAG_EMBEDDING_DIM", "1536")))
    # Inputs per embedding request. Endpoints cap this, and exceeding the cap
    # is a 400 rather than a retryable error, so an unbatched request simply
    # fails: a chunk yielding more entities than the cap took its whole
    # passage down with it. 64 is the common limit; raise it if your endpoint
    # allows more, since fewer round trips is the only reason this is batched.
    embedding_batch_size: int = field(
        default_factory=lambda: int(_env("RAG_EMBEDDING_BATCH_SIZE", "64"))
    )
    # Hops to walk out from a matched entity during retrieval. 1 answers "what is
    # said about X"; chain questions need the edges between X's neighbours, which
    # are never adjacent to X. Above 1, fan-out grows fast on a dense graph, so
    # max_relation_edges caps what a single entity may contribute.
    max_hops: int = field(default_factory=lambda: int(_env("RAG_MAX_HOPS", "2")))
    max_relation_edges: int = field(default_factory=lambda: int(_env("RAG_MAX_RELATION_EDGES", "200")))
    # Share of relation slots reserved for relations found by searching relation
    # embeddings directly, rather than by traversing from a matched entity.
    # Requires ``embed_relations``.
    #
    # This is a quota rather than a merged ranking because pooling both candidate
    # sets and sorting by one score does not split the difference — the relation
    # channel takes every slot. Measured: a pooled ranking reproduced the relation
    # channel's results exactly on all four evaluation questions.
    #
    # Turning the channel on at all is the decisive part. Mean on-topic share of
    # the relations reaching the prompt, five Boeing 10-K filings:
    #
    #                    quota 0.0   0.5    1.0
    #   gpt-oss-120b        49%      69%    73%
    #   MiniMax-M2.7        66%      88%    98%
    #
    # That scoring counts keyword overlap, which correlates with the similarity
    # the relation channel ranks by, so it cannot be trusted to order 0.5 against
    # 1.0. A blind comparison settles those two instead: same questions, answers
    # generated at each setting, graded by judges that did not write them, every
    # pair graded twice with the labels swapped so a positionally-biased judge
    # yields no result rather than a wrong one. Wins over ten questions on two
    # graphs (order-dependent judgements discarded):
    #
    #                    entity   thematic   chain
    #   quota 0.5           8         7        2
    #   quota 1.0           4         4        6
    #
    # 0.5 leads where the question names its subject or a theme, which is most
    # questions. 1.0 leads on chain questions ("how did X translate into Y"),
    # and did so 5-0 on the weaker of the two graphs — traversal to depth
    # collects noise faster when extraction is poorer, so slots are better spent
    # on similarity there.
    #
    # The two graphs pointed opposite ways overall, and the judges' reasons show
    # why that is not noise: both settings are argued on the same grounds, so
    # what varies is which one happened to put more anchored specifics in the
    # prompt. That is a property of the graph, not of the quota. 0.5 is the
    # default as the setting that leads on the commonest question shapes; raise
    # it toward 1.0 for chain-heavy corpora or poorer extraction, and measure
    # with evaluation/blind_quota_judge.py rather than guessing.
    # How the retrieval channels are combined. "rrf" fuses them by reciprocal
    # rank, which needs no share constant and lets a third channel contribute
    # without re-tuning; "quota" is the earlier fixed-share interleave, kept
    # because it is what every earlier measurement in evaluation/README.md was
    # taken against.
    #
    # Measured through query_data itself on five Boeing 10-K filings, mean
    # on-topic share of the 25 relations reaching the prompt:
    #
    #   quota   81%      rrf   92%      (rrf wins 3 of 4 questions)
    #
    # An offline harness that rebuilt the channels by hand reported 59% for the
    # quota, and was wrong: it did not reproduce the entity seeding and
    # hop-ordered filtering the real path applies, so it understated the
    # baseline by more than 20 points. Only the figures above come from the
    # shipped retrieval path, and they are the ones to trust.
    #
    # An ablation on that same harness still stands as a *relative* result: the
    # lexical channel added to a quota changed nothing at all, because a quota
    # interleaves traversal against one seeded list and appended lexical results
    # sit behind entries the token budget already truncates. RRF is what makes a
    # third channel reachable, which is the reason this defaults to it.
    #
    # rrf loses on one of the four — the FAA question, 100% to 84%. That names a
    # well-connected entity traversal already covers completely, so fusion can
    # only dilute. A corpus of such questions is the case for "quota".
    merge_strategy: str = field(
        default_factory=lambda: _env("RAG_MERGE_STRATEGY", "rrf"))
    # Lexical (full-text) retrieval over relations, the third channel. Costs a
    # GIN index, created by initialize_schema when this is on.
    lexical_search: bool = field(
        default_factory=lambda: _env("RAG_LEXICAL_SEARCH", "1").lower() in ("1", "true", "yes"))
    lexical_top_k: int = field(default_factory=lambda: int(_env("RAG_LEXICAL_TOP_K", "50")))
    relation_seed_quota: float = field(
        default_factory=lambda: float(_env("RAG_RELATION_SEED_QUOTA", "0.5")))

    # Coverage telemetry: one small event row per query recording which
    # entities and communities retrieval touched (query text is never stored,
    # only its hash). Off by default -- it adds a write to every query -- and
    # best-effort by declared exception: a failed event write must never fail
    # the query it describes.
    record_retrieval_events: bool = field(
        default_factory=lambda: _env("RAG_RECORD_RETRIEVAL_EVENTS", "0").lower()
        in ("1", "true", "yes"))

    # Validity dates are extracted, stored and indexed, and were then dropped at
    # render time -- the model never saw them, so ordering and duration
    # questions were unanswerable from a graph that held the answer. On
    # LongMemEval temporal-reasoning, 58% of ordering and 51% of duration
    # questions failed with every reader. Off only to reproduce that baseline.
    render_relation_validity: bool = field(
        default_factory=lambda: _env("RAG_RENDER_VALIDITY", "1").lower()
        in ("1", "true", "yes"))

    # --- Reranking, applied after the channels are merged ---------------------
    # RRF fuses the channels but says nothing about redundancy, and the channels
    # correlate: traversal and relation-embedding search routinely return the
    # same fact worded differently, and both feed a top_k of a handful. MMR
    # trades a little relevance for coverage, keeping a candidate only if it
    # adds something the already-selected ones do not.
    mmr_enabled: bool = field(
        default_factory=lambda: _env("RAG_MMR", "0").lower() in ("1", "true", "yes"))
    # 1.0 is pure relevance (MMR off in effect), 0.0 pure diversity. Above ~0.8
    # the penalty rarely changes the order; below ~0.4 it starts promoting
    # unrelated relations over the ones that answer the question.
    mmr_lambda: float = field(default_factory=lambda: float(_env("RAG_MMR_LAMBDA", "0.7")))

    # Rank by graph distance from the entities the question matched. The
    # traversal channel already carries true hop counts; the relation-embedding
    # and lexical channels do not, because they never walked to what they found.
    # This resolves a real distance for those, so a fact three hops from
    # anything the question mentioned stops outranking one sitting on it.
    node_distance_rerank: bool = field(
        default_factory=lambda: _env("RAG_NODE_DISTANCE_RERANK", "0").lower() in ("1", "true", "yes"))

    # --- Contradiction detection ---------------------------------------------
    # `exclusive_predicate_groups` only fires when the conflicting pair was
    # declared in advance, so an unforeseen contradiction reaches retrieval with
    # both sides looking current. This asks the model, but only about the
    # residue the declarative pass did not resolve — the cheap deterministic
    # path stays first and the model never sees what it already handled.
    # Off by default: it costs an LLM call per new relation that has candidates.
    contradiction_detection: bool = field(
        default_factory=lambda: _env("RAG_CONTRADICTION_DETECTION", "0").lower() in ("1", "true", "yes"))
    # Existing relations offered to the model per new relation. Beyond a dozen
    # or so the prompt dilutes and the judgement gets worse, not better.
    contradiction_candidates: int = field(
        default_factory=lambda: int(_env("RAG_CONTRADICTION_CANDIDATES", "8")))
    # Sent explicitly because the OpenAI SDK otherwise negotiates 'base64' on its
    # own, and gateways fronting non-OpenAI providers (litellm -> Vertex AI) reject
    # the parameter outright, failing every embedding call. 'float' is the API
    # default and the portable choice; set None to let the SDK decide.
    embedding_encoding_format: Optional[str] = field(
        default_factory=lambda: _env("RAG_EMBEDDING_ENCODING_FORMAT", "float") or None)
    db_uri: str = field(default_factory=lambda: _env("POSTGRES_URI", "postgresql://localhost:5432/postgres"))

    # Connection pool size per client. The default of 10 is right for one client
    # but wrong for many: an evaluation running 24 instances concurrently opens
    # 24 pools, and 240 connections exceeds a stock max_connections of 100. The
    # failure is TooManyConnectionsError partway through a long run, so the size
    # is exposed rather than left to be discovered.
    pool_min_size: int = field(default_factory=lambda: int(_env("RAG_POOL_MIN_SIZE", "10")))
    pool_max_size: int = field(default_factory=lambda: int(_env("RAG_POOL_MAX_SIZE", "10")))

    # Passed to asyncpg when this store opens its own pool. Set 0 behind
    # PgBouncer in transaction or statement pooling mode: server connections
    # rotate between transactions there, so asyncpg's per-connection prepared
    # statements collide under concurrency as DuplicatePreparedStatementError.
    # None leaves asyncpg's own default of 100 alone, so existing callers see
    # no change.
    statement_cache_size: Optional[int] = field(
        default_factory=lambda: (
            int(v) if (v := _env("RAG_STATEMENT_CACHE_SIZE", "")) != "" else None
        )
    )
    # Session startup parameters forwarded to asyncpg.create_pool, e.g.
    # {"statement_timeout": "15000"} when connecting straight to PostgreSQL.
    # A plain field with no environment variable behind it: a mapping has no
    # sensible reading of a bare string, and the ones here are all scalars.
    server_settings: Optional[Dict[str, str]] = None

    # The role that should own what this store creates. When set,
    # initialize_schema hands everything over before it returns, so a batch
    # writer that happens to provision a realm first cannot leave the owner
    # locked out of its own tables. Off by default, and read the method's
    # docstring before turning it on: the hand-over is database-wide.
    owner_role: Optional[str] = field(
        default_factory=lambda: _env("RAG_OWNER_ROLE", "") or None)

    realm: str = field(default_factory=lambda: _env("RAG_REALM", "default"))
    space: str = field(default_factory=lambda: _env("RAG_SPACE", "default"))

    # Models to try, in order, when `model` fails with a retryable error
    # (rate limits, exhausted credits, upstream 5xx). Routers fronting several
    # providers commonly exhaust one account's credits mid-run while other
    # models stay available, which otherwise aborts a long indexing job.
    fallback_models: List[str] = field(
        default_factory=lambda: [
            m.strip() for m in _env("RAG_FALLBACK_MODELS", "").split(",") if m.strip()
        ]
    )
    # Attempts per model before moving to the next one.
    max_retries: int = field(default_factory=lambda: int(_env("RAG_MAX_RETRIES", "5")))
    retry_backoff_secs: float = field(default_factory=lambda: float(_env("RAG_RETRY_BACKOFF", "2.0")))
    # Wall-clock ceiling for a single call including all retries and failovers.
    # Without it, retries x models x backoff means a sustained outage burns
    # enormous time per call before giving up — a 12-community build spent 38
    # minutes retrying to produce nothing. Retrying is for transient blips; a
    # sustained outage should surface quickly.
    retry_deadline_secs: float = field(
        default_factory=lambda: float(_env("RAG_RETRY_DEADLINE", "120"))
    )

    # ----------------------------------------------------------- extraction
    # Extra passes asking the model what it missed. Single-pass extraction
    # under-recalls on dense text; each pass costs one more LLM call per chunk.
    gleaning_passes: int = field(default_factory=lambda: int(_env("RAG_GLEANING_PASSES", "1")))

    # Override the extraction system prompt wholesale. None uses the built-in
    # prompt, rendered from `entity_types` and `predicate_vocabulary`.
    # Structure from somewhere other than the LLM. Set to a callable taking
    # (text, DocumentContext|None) and returning triples -- an ExtractionResult,
    # a {"entities": [...], "triples": [...]} mapping, a bare sequence of
    # triples, or None for "nothing here". Sync or async both work.
    #
    # The motivating case is structure that should never have been guessed at.
    # Imports, call edges, ownership and deployment topology are recoverable
    # exactly from an AST, an LSP index or a build file, and asking a model to
    # infer them is strictly worse than reading them. Extraction earns its cost
    # on the unwritten part -- rationale, causation, what a decision was for.
    extraction_fn: Optional[Callable[..., Any]] = None
    # "replace" uses the function instead of the LLM. "merge" runs both and
    # unions them, which is how a deterministic code graph and an LLM's reading
    # of the prose around it end up in one graph.
    extraction_fn_mode: str = field(
        default_factory=lambda: _env("RAG_EXTRACTION_FN_MODE", "replace")
    )
    # Put externally supplied records through the same gates as the LLM's:
    # pronominal and phrase-shaped names dropped, vague predicates and
    # self-loops rejected, predicates snapped onto the vocabulary. Turn it off
    # when the source is already exact and the vocabulary would mangle it --
    # `calls` and `imports` from an AST do not want snapping.
    validate_external_extraction: bool = field(
        default_factory=lambda: _env("RAG_VALIDATE_EXTERNAL", "1").lower() in ("1", "true", "yes")
    )
    extraction_prompt: Optional[str] = None

    # Preferred entity types. Empty uses the library defaults.
    entity_types: List[str] = field(
        default_factory=lambda: [t.strip() for t in _env("RAG_ENTITY_TYPES", "").split(",") if t.strip()]
    )

    # Preferred predicates. When set, the model is steered onto this list and
    # extracted predicates are snapped to it where they clearly match. Empty
    # leaves predicates free-form, which maximises fidelity but produces a
    # vocabulary too sparse to query by relation type.
    predicate_vocabulary: List[str] = field(
        default_factory=lambda: [p.strip() for p in _env("RAG_PREDICATE_VOCABULARY", "").split(",") if p.strip()]
    )
    # Explicit synonym map applied after normalisation, e.g. {"collaborated_with": "worked_with"}.
    predicate_aliases: Dict[str, str] = field(default_factory=dict)

    # Drop relations the text asserts do NOT hold, instead of storing them with
    # negated=true. Off by default: the negation is itself information.
    drop_negated_relations: bool = field(
        default_factory=lambda: _env("RAG_DROP_NEGATED", "0").lower() in ("1", "true", "yes")
    )
    # Reject possessive role phrases ("Babbage's father") as entities. Off by
    # default: on real prose the same rule also rejects legitimate named things
    # such as "Ampere's force law", so about half its hits are false positives.
    reject_possessive_entities: bool = field(
        default_factory=lambda: _env("RAG_REJECT_POSSESSIVE_ENTITIES", "0").lower() in ("1", "true", "yes")
    )

    # Discard relations the model is less sure about than this.
    min_relation_confidence: float = field(
        default_factory=lambda: float(_env("RAG_MIN_RELATION_CONFIDENCE", "0.0"))
    )

    # Chunk sizing used by GraphRAG.index_text and the default chunker.
    chunk_chars: int = field(default_factory=lambda: int(_env("RAG_CHUNK_CHARS", "2000")))
    chunk_overlap_chars: int = field(default_factory=lambda: int(_env("RAG_CHUNK_OVERLAP", "200")))

    # Chunks whose LLM and embedding calls run concurrently. Indexing is almost
    # entirely network-bound, so this is the dominant lever on wall-clock time.
    # Chunks are processed in batches of this size: within a batch they run in
    # parallel, and each batch sees the entities discovered by earlier batches,
    # so coreference context is threaded at batch granularity rather than lost.
    # Set to 1 for strict sequential indexing and per-chunk context.
    max_concurrent_chunks: int = field(
        default_factory=lambda: int(_env("RAG_MAX_CONCURRENT_CHUNKS", "4"))
    )

    # Cap on canonical entity names passed back into extraction as context.
    context_entity_limit: int = field(default_factory=lambda: int(_env("RAG_CONTEXT_ENTITY_LIMIT", "40")))

    # Pull in chunks that mention a retrieved entity, not just chunks that match
    # the query vector directly. This is what makes entity hits surface their
    # supporting passages across documents.
    expand_chunks_via_mentions: bool = field(
        default_factory=lambda: _env("RAG_EXPAND_VIA_MENTIONS", "1").lower() in ("1", "true", "yes")
    )

    # ------------------------------------------------------------- temporal
    # Predicates that cannot hold simultaneously between the same pair. When a
    # newer assertion lands in the same group, the older one is closed rather
    # than stored alongside it — otherwise "Alice friend_of Bob" and "Alice
    # enemy_of Bob" both read as currently true.
    # Example: [{"friend_of", "enemy_of"}, {"employed_by", "former_employer"}]
    # Resolution needs no dates from the model, only document order.
    exclusive_predicate_groups: List[Set[str]] = field(default_factory=list)

    # Single-valued predicates per subject: when a new positive assertion lands
    # with a different object, active positive edges sharing the normalized
    # predicate on that subject are superseded automatically (e.g. "uses_auth",
    # "deployed_on", "port_is"). Objects of functional predicates also bypass
    # bare-quantity rejection during extraction validation so scalar values
    # such as ports or versions survive while prose currency guards stay intact.
    functional_predicates: Set[str] = field(
        default_factory=lambda: {
            p.strip() for p in _env("RAG_FUNCTIONAL_PREDICATES", "").split(",") if p.strip()
        }
    )

    # Include relations that a later assertion has superseded. Off by default:
    # the history is kept, but a superseded fact should not be presented as
    # current unless explicitly asked for.
    # Decompose multi-aspect questions into per-aspect subqueries before
    # retrieval. A question comparing two things embeds as one vector that
    # resembles neither, so the second aspect's facts sit below the similarity
    # cutoff however large top_k is. Off by default: single-aspect corpora pay
    # an extra LLM call for nothing.
    auto_decompose: bool = field(
        default_factory=lambda: _env("RAG_AUTO_DECOMPOSE", "0").lower() in ("1", "true", "yes")
    )
    include_superseded: bool = field(
        default_factory=lambda: _env("RAG_INCLUDE_SUPERSEDED", "0").lower() in ("1", "true", "yes")
    )

    # Extract validity intervals when the text states them. Relations without a
    # stated period carry no validity and are treated as always valid, so a
    # corpus that never mentions dates behaves exactly as it does without this.
    extract_validity: bool = field(
        default_factory=lambda: _env("RAG_EXTRACT_VALIDITY", "1").lower() in ("1", "true", "yes")
    )

    # Re-indexing a document whose content is unchanged is a no-op. Turn off to
    # force re-extraction, e.g. after changing the extraction prompt.
    skip_unchanged_documents: bool = field(
        default_factory=lambda: _env("RAG_SKIP_UNCHANGED", "1").lower() in ("1", "true", "yes")
    )

    # Entities whose last mentioning document is removed are marked dormant
    # rather than deleted, and excluded from retrieval and community rebuilds.
    # Deleting them would discard history that the audit trail is designed to keep.
    exclude_dormant_entities: bool = field(
        default_factory=lambda: _env("RAG_EXCLUDE_DORMANT", "1").lower() in ("1", "true", "yes")
    )

    # --------------------------------------------------------- communities
    # Corpus-level questions ("what are the main themes?") are answered from
    # summaries of clustered subgraphs, not from individual passages.
    # Smallest cluster worth summarising. Pairs and singletons produce reports
    # that say nothing their members' own descriptions do not.
    community_min_size: int = field(default_factory=lambda: int(_env("RAG_COMMUNITY_MIN_SIZE", "3")))
    # Levels of the community hierarchy. 1 is today's single-level behaviour
    # and the default, so the hierarchy is opt-in. Above 1, each level
    # re-clusters the supergraph of the level below -- recursion is what
    # guarantees nesting, which independent runs at different resolutions do
    # not -- and its reports are summarised from child REPORTS, not raw
    # relations, which is what caps the cost growth.
    community_levels: int = field(default_factory=lambda: int(_env("RAG_COMMUNITY_LEVELS", "1")))
    # Higher values yield more, smaller communities (Leiden only).
    community_resolution: float = field(default_factory=lambda: float(_env("RAG_COMMUNITY_RESOLUTION", "1.0")))
    # Cap on communities summarised per build; each costs one LLM call.
    max_communities: int = field(default_factory=lambda: int(_env("RAG_MAX_COMMUNITIES", "64")))
    # Override the community report prompt.
    community_report_prompt: Optional[str] = None

    # How community reports are ranked for global retrieval. Pure similarity
    # lets a small, tightly-worded niche cluster outrank the central theme on a
    # broad question ("what are the main themes?"), because a narrow cluster's
    # summary can sit closer to a short query than a broad one's. Blending in
    # the report's own importance rating and its size corrects for that.
    # Weights are relative; set importance and size to 0.0 for pure similarity.
    community_weight_similarity: float = field(
        default_factory=lambda: float(_env("RAG_COMMUNITY_W_SIMILARITY", "1.0"))
    )
    community_weight_importance: float = field(
        default_factory=lambda: float(_env("RAG_COMMUNITY_W_IMPORTANCE", "0.25"))
    )
    community_weight_size: float = field(
        default_factory=lambda: float(_env("RAG_COMMUNITY_W_SIZE", "0.15"))
    )
    # Candidates fetched before re-ranking, as a multiple of top_k.
    community_candidate_multiplier: int = field(
        default_factory=lambda: int(_env("RAG_COMMUNITY_CANDIDATE_MULTIPLIER", "3"))
    )
    # Weight assigned to a denied relation when clustering. Negated relations
    # still connect their endpoints topically, but less strongly.
    negated_relation_weight: float = field(
        default_factory=lambda: float(_env("RAG_NEGATED_RELATION_WEIGHT", "0.3"))
    )

    # Give each realm its own PostgreSQL schema instead of sharing one set of
    # tables filtered by a realm column. Off by default for backwards
    # compatibility, but recommended: with shared tables the first realm to
    # create `entities` fixes the embedding column width for every other realm.
    schema_per_realm: bool = field(
        default_factory=lambda: _env("RAG_SCHEMA_PER_REALM", "0").lower() in ("1", "true", "yes")
    )

    # Give relation edges their own embeddings so they can be retrieved by
    # similarity as well as by traversing out from a matched entity.
    #
    # On by default because traversal alone is the binding constraint on what
    # reaches the prompt: a relation whose endpoints are not near a matched
    # entity is unreachable at any hop budget, and no amount of re-ranking
    # recovers it. Measured on five Boeing 10-K filings, adding the relation
    # channel lifted the on-topic share of retrieved relations from 49% to 73%
    # (gpt-oss-120b) and 66% to 98% (MiniMax-M2.7). See relation_seed_quota,
    # which allocates slots between the two channels.
    #
    # The cost is one extra embedding call per distinct triple at index time,
    # and a vector column plus HNSW index on the relations table. Set to 0 on a
    # corpus where indexing cost dominates and questions name their entities
    # plainly, since traversal alone reaches those.
    embed_relations: bool = field(
        default_factory=lambda: _env("RAG_EMBED_RELATIONS", "1").lower() in ("1", "true", "yes")
    )

    # When the embedding API is unreachable, fall back to a local/deterministic
    # vector instead of raising. Off by default: fallback vectors are not
    # comparable with API embeddings, so mixing them silently breaks retrieval.
    allow_embedding_fallback: bool = field(
        default_factory=lambda: _env("RAG_ALLOW_EMBEDDING_FALLBACK", "0").lower() in ("1", "true", "yes")
    )

    # Record the embedding model name in realm_metadata on initialize_schema()
    # and raise SchemaError if a realm is reopened under a different embedding
    # model of the same vector width (e.g. two distinct 384-d models whose
    # cosine spaces are incompatible, which _verify_vector_columns cannot catch).
    enforce_embedding_model_match: bool = field(
        default_factory=lambda: _env("RAG_ENFORCE_EMBEDDING_MODEL", "1").lower() in ("1", "true", "yes")
    )

    # Optional synchronous observability callbacks. Both default to None and
    # impose zero overhead when unset.
    #   on_usage(event: RagLlmUsageEvent) -> None
    #   on_wire_bytes(event: WireBytesEvent) -> None
    on_usage: Optional[Callable[..., None]] = field(default=None, repr=False, compare=False)
    on_wire_bytes: Optional[Callable[..., None]] = field(default=None, repr=False, compare=False)
    track_wire_bytes: bool = False

    # Semantic concept overlay settings. Concepts are strictly additive and
    # opt-in at retrieval time until paired benchmarks validate enabling by default.
    concept_scope: str = field(
        default_factory=lambda: _env("RAG_CONCEPT_SCOPE", "space").strip().lower() or "space"
    )
    use_concepts: bool = field(
        default_factory=lambda: _env("RAG_USE_CONCEPTS", "0").lower() in ("1", "true", "yes")
    )
    auto_ground_on_index: bool = field(
        default_factory=lambda: _env("RAG_AUTO_GROUND_ON_INDEX", "0").lower() in ("1", "true", "yes")
    )
    concept_min_confidence: float = field(
        default_factory=lambda: float(_env("RAG_CONCEPT_MIN_CONFIDENCE", "0.6"))
    )
    concept_min_evidence: int = field(
        default_factory=lambda: int(_env("RAG_CONCEPT_MIN_EVIDENCE", "2"))
    )
    concept_dedup_threshold: float = field(
        default_factory=lambda: float(_env("RAG_CONCEPT_DEDUP_THRESHOLD", "0.88"))
    )
    concept_cluster_threshold: float = field(
        default_factory=lambda: float(_env("RAG_CONCEPT_CLUSTER_THRESHOLD", "0.72"))
    )
    concept_max_depth: int = field(
        default_factory=lambda: int(_env("RAG_CONCEPT_MAX_DEPTH", "3"))
    )
    max_concepts: int = field(
        default_factory=lambda: int(_env("RAG_MAX_CONCEPTS", "100"))
    )
    concept_candidate_k: int = field(
        default_factory=lambda: int(_env("RAG_CONCEPT_CANDIDATE_K", "6"))
    )

    # Automatic ontology discovery & auditing settings. Deterministic promoted
    # rules (functional_predicates, exclusive_predicate_groups, predicate_aliases)
    # activate automatically once persisted; LLM extraction prompt steering is
    # gated behind ontology_guide_extraction (default False).
    ontology_guide_extraction: bool = field(
        default_factory=lambda: _env("RAG_ONTOLOGY_GUIDE_EXTRACTION", "0").lower() in ("1", "true", "yes")
    )
    ontology_min_confidence: float = field(
        default_factory=lambda: float(_env("RAG_ONTOLOGY_MIN_CONFIDENCE", "0.7"))
    )
    ontology_merge_overlap_threshold: float = field(
        default_factory=lambda: float(_env("RAG_ONTOLOGY_MERGE_OVERLAP", "0.80"))
    )
    ontology_split_min_items: int = field(
        default_factory=lambda: int(_env("RAG_ONTOLOGY_SPLIT_MIN_ITEMS", "6"))
    )
    ontology_slot_min_fill_rate: float = field(
        default_factory=lambda: float(_env("RAG_ONTOLOGY_SLOT_MIN_FILL_RATE", "0.50"))
    )

    # Opt-in Signals layer over post-graph>=1.19.0. All flags default to False
    # so existing deployments see zero schema changes, zero extra queries, and
    # identical retrieval behavior unless opted in.
    enable_signals: bool = field(
        default_factory=lambda: _env("RAG_ENABLE_SIGNALS", "0").lower() in ("1", "true", "yes")
    )
    signal_scope: str = field(
        default_factory=lambda: _env("RAG_SIGNAL_SCOPE", "space").strip().lower() or "space"
    )
    use_signals_in_retrieval: bool = field(
        default_factory=lambda: _env("RAG_USE_SIGNALS_IN_RETRIEVAL", "0").lower()
        in ("1", "true", "yes")
    )
    retrieval_signal_channel: str = field(
        default_factory=lambda: _env("RAG_RETRIEVAL_SIGNAL_CHANNEL", "trust").strip() or "trust"
    )
    retrieval_signal_weight: float = field(
        default_factory=lambda: float(_env("RAG_RETRIEVAL_SIGNAL_WEIGHT", "0.25"))
    )
    retrieval_min_signal: Optional[float] = field(
        default_factory=lambda: (
            float(_env("RAG_RETRIEVAL_MIN_SIGNAL", ""))
            if _env("RAG_RETRIEVAL_MIN_SIGNAL", "").strip()
            else None
        )
    )
    include_signals_in_context: bool = field(
        default_factory=lambda: _env("RAG_INCLUDE_SIGNALS_IN_CONTEXT", "0").lower()
        in ("1", "true", "yes")
    )
    auto_reinforce_salience: bool = field(
        default_factory=lambda: _env("RAG_AUTO_REINFORCE_SALIENCE", "0").lower()
        in ("1", "true", "yes")
    )
    auto_reinforce_salience_delta: float = field(
        default_factory=lambda: float(_env("RAG_AUTO_REINFORCE_SALIENCE_DELTA", "0.15"))
    )
    auto_demote_superseded_signals: bool = field(
        default_factory=lambda: _env("RAG_AUTO_DEMOTE_SUPERSEDED_SIGNALS", "0").lower()
        in ("1", "true", "yes")
    )
    auto_demote_superseded_channel: str = field(
        default_factory=lambda: _env("RAG_AUTO_DEMOTE_SUPERSEDED_CHANNEL", "trust").strip()
        or "trust"
    )
    auto_demote_superseded_delta: float = field(
        default_factory=lambda: float(_env("RAG_AUTO_DEMOTE_SUPERSEDED_DELTA", "-0.75"))
    )

    # Fatal auth/billing handling for LLMService. HTTP 402 / budget exhaustion
    # never retries the same model; set True only when fallback_models route to
    # distinct billing keys/providers.
    failover_on_payment_required: bool = field(
        default_factory=lambda: _env("RAG_FAILOVER_ON_402", "0").lower() in ("1", "true", "yes")
    )

    # Attach batched document provenance (`source_doc_keys: list[str]`) to
    # entities and relationships returned by query_data().
    include_provenance: bool = field(
        default_factory=lambda: _env("RAG_INCLUDE_PROVENANCE", "0").lower() in ("1", "true", "yes")
    )

    # Opt-in Predicted vs. Actual Value layer over post-graph outcome ledger.
    # All flags default to False so existing deployments see zero extra tables,
    # zero extra columns, zero extra queries, and 100% identical retrieval.
    enable_value_learning: bool = field(
        default_factory=lambda: _env("RAG_ENABLE_VALUE_LEARNING", "0").lower()
        in ("1", "true", "yes")
    )
    use_value_in_retrieval: bool = field(
        default_factory=lambda: _env("RAG_USE_VALUE_IN_RETRIEVAL", "0").lower()
        in ("1", "true", "yes")
    )
    retrieval_value_weight: float = field(
        default_factory=lambda: float(_env("RAG_RETRIEVAL_VALUE_WEIGHT", "0.25"))
    )
    retrieval_min_value: Optional[float] = field(
        default_factory=lambda: (
            float(_env("RAG_RETRIEVAL_MIN_VALUE", ""))
            if _env("RAG_RETRIEVAL_MIN_VALUE", "").strip()
            else None
        )
    )
    include_value_in_context: bool = field(
        default_factory=lambda: _env("RAG_INCLUDE_VALUE_IN_CONTEXT", "0").lower()
        in ("1", "true", "yes")
    )
    value_half_life_days: float = field(
        default_factory=lambda: float(_env("RAG_VALUE_HALF_LIFE_DAYS", "180.0"))
    )
    value_learning_rate: float = field(
        default_factory=lambda: float(_env("RAG_VALUE_LEARNING_RATE", "0.35"))
    )
    value_baseline_spillover: float = field(
        default_factory=lambda: float(_env("RAG_VALUE_BASELINE_SPILLOVER", "0.25"))
    )

    # Opt-in Probabilistic Graph Model (PGM) layer over post-graph Factor Graphs.
    # Strictly disabled by default (enable_pgm=False) for zero extra tables,
    # zero extra queries, and 100% identical baseline retrieval.
    enable_pgm: bool = field(
        default_factory=lambda: _env("RAG_ENABLE_PGM", "0").lower() in ("1", "true", "yes")
    )
    use_pgm_in_retrieval: bool = field(
        default_factory=lambda: _env("RAG_USE_PGM_IN_RETRIEVAL", "0").lower()
        in ("1", "true", "yes")
    )
    include_beliefs_in_context: bool = field(
        default_factory=lambda: _env("RAG_INCLUDE_BELIEFS_IN_CONTEXT", "0").lower()
        in ("1", "true", "yes")
    )
    pgm_min_posterior: Optional[float] = field(
        default_factory=lambda: (
            float(_env("RAG_PGM_MIN_POSTERIOR", ""))
            if _env("RAG_PGM_MIN_POSTERIOR", "").strip()
            else None
        )
    )
    pgm_mutex_epsilon: float = field(
        default_factory=lambda: float(_env("RAG_PGM_MUTEX_EPSILON", "0.01"))
    )
    pgm_damping: float = field(
        default_factory=lambda: float(_env("RAG_PGM_DAMPING", "0.5"))
    )
    pgm_max_iter: int = field(
        default_factory=lambda: int(_env("RAG_PGM_MAX_ITER", "30"))
    )

    # Opt-in Domain-Scoped Transferable Trust over Concept DAG + OntologySpec.
    # Strictly disabled by default (enable_domain_transfer=False) so existing
    # Value Learning, Signals, PGM, and retrieval remain bit-for-bit unchanged.
    enable_domain_transfer: bool = field(
        default_factory=lambda: _env("RAG_ENABLE_DOMAIN_TRANSFER", "0").lower()
        in ("1", "true", "yes")
    )
    domain_transfer_embedding_threshold: float = field(
        default_factory=lambda: float(_env("RAG_DOMAIN_TRANSFER_EMBEDDING_THRESHOLD", "0.65"))
    )
    domain_transfer_hierarchy_decay: float = field(
        default_factory=lambda: float(_env("RAG_DOMAIN_TRANSFER_HIERARCHY_DECAY", "0.6"))
    )
    domain_transfer_max_hops: int = field(
        default_factory=lambda: int(_env("RAG_DOMAIN_TRANSFER_MAX_HOPS", "2"))
    )
    domain_transfer_hop_decay: float = field(
        default_factory=lambda: float(_env("RAG_DOMAIN_TRANSFER_HOP_DECAY", "0.5"))
    )
    domain_stakes: Dict[str, str] = field(default_factory=dict)

    # Opt-in Empirical-Bayes outcome prior and Bayesian Decision Layer.
    # Both default to False so existing deployments pay zero extra queries and
    # observe identical baseline retrieval behavior unless opted in.
    use_empirical_bayes_prior: bool = field(
        default_factory=lambda: _env("RAG_VALUE_EMPIRICAL_BAYES_PRIOR", "0").lower()
        in ("1", "true", "yes")
    )
    use_decision_policy: bool = field(
        default_factory=lambda: _env("RAG_USE_DECISION_POLICY", "0").lower()
        in ("1", "true", "yes")
    )

    def __post_init__(self) -> None:
        _validate_sync_callback(self.on_usage, "on_usage")
        _validate_sync_callback(self.on_wire_bytes, "on_wire_bytes")
        self.concept_scope = (self.concept_scope or "space").strip().lower() or "space"
        self.signal_scope = (self.signal_scope or "space").strip().lower() or "space"

    # Which config field serves which LLM call. Grouped by shared profile
    # rather than by call site: extraction, gleaning and contradiction
    # detection are all index-time structured writes, while keywords and query
    # decomposition are both small per-query calls whose only real cost is
    # latency.
    MODEL_ROLES = {
        "extraction": "extraction_model",
        "community": "community_model",
        "concept": "concept_model",
        "auxiliary": "auxiliary_model",
        "synthesis": "synthesis_model",
    }

    def model_for(self, role: Optional[str] = None) -> str:
        """The model serving *role*, falling back to ``model``.

        ``role=None`` returns ``model``, which is what an uninstrumented caller
        gets and what every caller got before roles existed.

        ``role="concept"`` falls back to ``community_model`` and then ``model``
        when ``concept_model`` is unset.

        An unknown role raises rather than silently falling back: a typo at a
        call site would otherwise route that role to the default model for ever
        and look like it was working.
        """
        if role is None:
            return self.model
        try:
            attr = self.MODEL_ROLES[role]
        except KeyError:
            raise ValueError(
                f"Unknown model role {role!r}. "
                f"Known roles: {', '.join(sorted(self.MODEL_ROLES))}."
            ) from None
        if role == "concept":
            return self.concept_model or self.community_model or self.model
        return getattr(self, attr) or self.model

